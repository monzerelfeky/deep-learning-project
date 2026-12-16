"""
Run one tuning method for Scratch CNN V3 or ResNet18.

    python -m src.training.tune --config configs/tuning_v3.yaml --strategy grid
    python -m src.training.tune --config configs/tuning_v3.yaml --strategy grid --repeat-best

Methods: grid, random, optuna (V3 only) and current, which trains the settings used now.

Every trial is a short training run, scored on the validation set. The test set is never
scored. After each trial a row is added to <output_dir>/<strategy>_trials.csv, and the
scores of every epoch go to <output_dir>/histories/.

--repeat-best trains the method's best settings again with new seeds and writes
<strategy>_repeats.csv. The spread of those scores shows how much of a result is luck.
"""

import argparse
import csv
import gc
import shutil
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.training.tuning import load_tuning_config, run_tuning

SMOKE_EPOCHS = 2
SMOKE_BATCHES = 2
SMOKE_TRIALS = 2


def train_v3(config, parameters, seed, run_name, work_dir, epochs, num_workers,
             max_batches=None, epoch_callback=None):
    """Train Scratch CNN V3 once. Parameter names are keys of its config, e.g. optimizer.lr."""
    from src.training import train_scratch_v3

    overrides = {
        **config["training"].get("overrides", {}),
        **parameters,
        "seed": seed,
        "output_dir": work_dir.as_posix(),
        "data.num_workers": num_workers,
        "train.epochs": epochs,
        "train.evaluate_test": False,
        "train.resume": False,
        "tracking.experiment": config["experiment"]["name"],
    }
    arguments = ["--config", config["training"]["base_config"], "--run-name", run_name]
    if max_batches is not None:
        arguments += ["--max-batches", str(max_batches)]
    arguments += ["--set", *(f"{key}={value}" for key, value in overrides.items())]

    result = train_scratch_v3.main(arguments, epoch_callback=epoch_callback)
    history = result["history"]
    best_row = history[result["best_epoch"] - 1]
    weights = max(("", "ema_"), key=lambda prefix: best_row[f"{prefix}val_macro_f1"])

    return {
        "val_macro_f1": result["best_val_macro_f1"],
        "val_accuracy": best_row[f"{weights}val_accuracy"],
        "best_epoch": result["best_epoch"],
        "history": history,
    }


def resnet18_config(config, parameters, seed, work_dir, num_workers):
    """The enhanced ResNet18 config with one trial's settings filled in."""
    with open(config["training"]["base_config"], encoding="utf-8") as file:
        trial_config = yaml.safe_load(file)

    trial_config["project"].update(seed=seed, image_size=config["data"]["image_size"])
    trial_config["data"]["num_workers"] = num_workers

    scale = parameters["lr_scale"]
    settings = trial_config["experiments"]["finetune"]
    settings["weight_decay"] = parameters["weight_decay"]
    settings["layer_learning_rates"] = {
        layer: float(rate) * scale for layer, rate in settings["layer_learning_rates"].items()
    }
    for name in ("head_learning_rate", "backbone_learning_rate"):
        settings[name] = float(settings[name]) * scale

    trial_config["output"] = {
        "history_dir": (work_dir / "history").as_posix(),
        "checkpoint_dir": (work_dir / "checkpoints").as_posix(),
        "mlflow_experiment": config["experiment"]["name"],
    }
    return trial_config


def train_resnet18(config, parameters, seed, run_name, work_dir, epochs, num_workers,
                   max_batches=None, epoch_callback=None):
    """Train the enhanced ResNet18 once. lr_scale multiplies every layer's learning rate."""
    from src.training import train_resnet18_enhanced

    if epoch_callback is not None:
        raise ValueError("ResNet18 trials can't be stopped early, so Optuna supports V3 only.")

    config_path = work_dir / "config.yaml"
    with open(config_path, "w", encoding="utf-8") as file:
        yaml.safe_dump(resnet18_config(config, parameters, seed, work_dir, num_workers), file)

    arguments = ["--config", str(config_path), "--mode", "finetune",
                 "--run-name", run_name, "--epochs", str(epochs)]
    if max_batches is not None:
        arguments += ["--max-train-batches", str(max_batches),
                      "--max-val-batches", str(max_batches)]

    summary = train_resnet18_enhanced.main(arguments)
    history = pd.read_csv(summary["history_csv"])

    return {
        "val_macro_f1": summary["best_val_macro_f1"],
        "val_accuracy": summary["val_accuracy_at_best_f1"],
        "best_epoch": int(history.loc[history["val_macro_f1"].idxmax(), "epoch"]),
        "history": history.to_dict("records"),
    }


TRAINERS = {
    "ScratchCNNEncoderV3": train_v3,
    "ResNet18Encoder": train_resnet18,
}


class TrialRunner:
    """Train one model per call, time it, and add its scores to a results table."""

    def __init__(self, config, name, table_path, num_workers=None, smoke=False):
        if table_path.exists():
            raise FileExistsError(
                f"{table_path} already has results. Move or delete it to run this again."
            )

        self.config = config
        self.name = name
        self.table_path = table_path
        self.num_workers = config["data"]["num_workers"] if num_workers is None else num_workers
        self.epochs = SMOKE_EPOCHS if smoke else config["training"]["epochs"]
        self.max_batches = SMOKE_BATCHES if smoke else None
        self.train = TRAINERS[config["model"]["architecture"]]
        self.work_root = Path("checkpoints/tuning") / table_path.parent.name
        self.history_dir = table_path.parent / "histories"
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self.count = 0

    def __call__(self, parameters, seed=None, epoch_callback=None):
        self.count += 1
        seed = self.config["experiment"]["seed"] if seed is None else seed
        run_name = f"{self.name}_{self.count:02d}"
        work_dir = self.work_root / run_name

        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True)
        print(f"\n=== {run_name} | seed {seed} | {parameters}", flush=True)

        started = time.perf_counter()
        result = self.train(
            self.config, parameters, seed, run_name, work_dir, self.epochs,
            self.num_workers, self.max_batches, epoch_callback,
        )
        seconds = time.perf_counter() - started

        history = result.pop("history")
        pd.DataFrame(history).to_csv(self.history_dir / f"{run_name}.csv", index=False)

        row = {
            "run": run_name,
            "trial": self.count,
            "seed": seed,
            **parameters,
            **result,
            "epochs_run": len(history),
            "stopped_early": len(history) < self.epochs,
            "seconds": round(seconds, 1),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        }
        self.add_row(row)

        # Weights of short runs are never used again
        shutil.rmtree(work_dir, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return result

    def add_row(self, row):
        is_new = not self.table_path.exists()
        with open(self.table_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if is_new:
                writer.writeheader()
            writer.writerow(row)


def parameter_names(config, strategy):
    return [name for name in config["tuning"]["strategies"][strategy] if name != "n_iter"]


def best_settings(config, strategy, table_path):
    """Settings of the method's best trial. Trials that were stopped early can't win."""
    trials = pd.read_csv(table_path)
    finished = trials[~trials["stopped_early"]]
    best = finished.loc[finished[config["tuning"]["metric"]].idxmax()]
    return {name: float(best[name]) for name in parameter_names(config, strategy)}


def search(config, config_path, strategy, runner, output_dir, smoke=False):
    """Run every trial of one method."""
    if strategy != "optuna":
        run_tuning(runner, strategy=strategy, config_path=config_path,
                   max_trials=SMOKE_TRIALS if smoke else None)
        return

    from src.training.optuna_search import StopSecondTrial, run_optuna

    tuning = config["tuning"]
    space = {name: tuning["strategies"]["optuna"][name]
             for name in parameter_names(config, "optuna")}
    run_optuna(
        runner, space,
        n_trials=SMOKE_TRIALS if smoke else tuning["strategies"]["optuna"]["n_iter"],
        metric=tuning["metric"],
        seed=config["experiment"]["seed"],
        last_epoch=runner.epochs,
        storage_path=output_dir / "optuna.db",
        study_name=config["experiment"]["name"],
        pruner=StopSecondTrial() if smoke else None,
        **tuning["optuna"],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/tuning_v3.yaml")
    parser.add_argument("--strategy", required=True,
                        help="a method from the config: grid, random, optuna or current")
    parser.add_argument("--repeat-best", action="store_true",
                        help="train the method's best settings again with new seeds")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--smoke", action="store_true",
                        help="quick check: two trials of two tiny epochs, in a separate folder")
    args = parser.parse_args(argv)

    config = load_tuning_config(args.config)
    if args.strategy not in config["tuning"]["strategies"]:
        parser.error(f"{args.config} has no strategy '{args.strategy}'")

    output_dir = Path(config["experiment"]["output_dir"])
    if args.smoke:
        output_dir = output_dir.with_name(f"{output_dir.name}_smoke")

    trials_path = output_dir / f"{args.strategy}_trials.csv"
    table_path = output_dir / f"{args.strategy}_repeats.csv" if args.repeat_best else trials_path
    name = f"{args.strategy}_repeat" if args.repeat_best else args.strategy
    runner = TrialRunner(config, name, table_path, args.num_workers, args.smoke)

    if args.repeat_best:
        settings = best_settings(config, args.strategy, trials_path)
        for seed in config["tuning"]["repeat_seeds"]:
            runner(settings, seed=seed)
    else:
        search(config, args.config, args.strategy, runner, output_dir, args.smoke)

    table = pd.read_csv(table_path)
    print(f"\n{table.to_string(index=False)}\n\nSaved: {table_path}")
    return table


if __name__ == "__main__":
    main()
