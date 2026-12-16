"""Tests for the tuning command, with tiny models and random images (no data, no GPU)."""

import time

import pandas as pd
import pytest
import torch
import yaml

from src.models.classifier import BirdClassifier
from src.models.transfer import ResNet18Encoder
from src.training import train_resnet18_enhanced, train_scratch_v3, tune
from src.training.tuning import load_tuning_config

V3_CONFIG = "configs/tuning_v3.yaml"
RESNET_CONFIG = "configs/tuning_resnet18.yaml"


class CountingLoader(list):
    """List of batches that counts how often it is read."""

    reads = 0

    def __iter__(self):
        self.reads += 1
        return super().__iter__()


def make_loaders(classes):
    def loader(batches):
        return CountingLoader(
            (torch.randn(4, 3, 32, 32), torch.randint(0, classes, (4,))) for _ in range(batches)
        )
    return loader(2), loader(1), loader(1)


@pytest.fixture
def v3_config(tmp_path, monkeypatch):
    """The real V3 tuning config with a tiny model, few epochs and no MLflow."""
    loaders = []

    def create(**_):
        torch.manual_seed(0)
        loaders.append(make_loaders(classes=5))
        return loaders[-1]

    monkeypatch.setattr(train_scratch_v3, "create_dataloaders", create)

    config = load_tuning_config(V3_CONFIG)
    config["experiment"]["output_dir"] = (tmp_path / "results").as_posix()
    config["training"]["epochs"] = 4
    config["training"]["overrides"].update({
        "num_classes": 5, "model.widths": [8, 8, 8, 8], "model.depths": [1, 1, 1, 1],
        "model.stem_width": 8, "tracking.enabled": False,
    })
    config["tuning"]["repeat_seeds"] = [43, 44]
    config["tuning"]["optuna"] = {"startup_trials": 2, "first_prune_epoch": 2}
    path = tmp_path / "tuning.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path, tmp_path / "results", loaders


def run(path, *arguments):
    return tune.main(["--config", str(path), "--num-workers", "0", *arguments])


def test_grid_trains_every_combination_and_never_reads_the_test_set(v3_config):
    path, results, loaders = v3_config

    table = run(path, "--strategy", "grid")

    assert len(table) == 8
    assert len(table[["optimizer.lr", "optimizer.weight_decay",
                      "regularization.mix_prob"]].drop_duplicates()) == 8
    assert (table["epochs_run"] == 4).all() and not table["stopped_early"].any()
    assert (table["seconds"] > 0).all() and (table["seed"] == 42).all()
    assert all(test_loader.reads == 0 for _, _, test_loader in loaders)

    for _, row in table.iterrows():
        history = pd.read_csv(results / "histories" / f"{row['run']}.csv")
        best = history[["val_macro_f1", "ema_val_macro_f1"]].max(axis=1)
        assert row["val_macro_f1"] == pytest.approx(best.max())
        assert row["best_epoch"] == history.loc[best.idxmax(), "epoch"]


def test_repeats_train_the_best_settings_with_new_seeds(v3_config, monkeypatch):
    """A fake trainer with known scores: the trial closest to a learning rate of 0.05 wins."""
    path, results, _ = v3_config
    calls = []

    def fake_trainer(config, parameters, seed, *_):
        calls.append((parameters, seed))
        time.sleep(0.2)
        score = 1 - abs(parameters["optimizer.lr"] - 0.05)
        return {"val_macro_f1": score, "val_accuracy": score, "best_epoch": 4,
                "history": [{"epoch": epoch, "val_macro_f1": score} for epoch in range(1, 5)]}

    monkeypatch.setitem(tune.TRAINERS, "ScratchCNNEncoderV3", fake_trainer)
    trials = run(path, "--strategy", "random")
    searched = [parameters for parameters, _ in calls]
    calls.clear()

    repeats = run(path, "--strategy", "random", "--repeat-best")

    best = min(searched, key=lambda parameters: abs(parameters["optimizer.lr"] - 0.05))
    assert calls == [(best, 43), (best, 44)]
    assert list(repeats["seed"]) == [43, 44]
    assert trials["val_macro_f1"].nunique() == 8
    assert trials["seconds"].between(0.2, 2).all()
    assert len(pd.read_csv(results / "random_trials.csv")) == 8


def test_v3_scores_come_from_the_better_of_raw_and_ema_weights(v3_config, monkeypatch, tmp_path):
    # (macro-F1, accuracy) of the raw weights, then the EMA weights, for each epoch
    scores = iter([(0.1, 0.11), (0.3, 0.31), (0.5, 0.51), (0.4, 0.41),
                   (0.2, 0.21), (0.7, 0.71), (0.6, 0.61), (0.1, 0.12)])

    def fake_summary(*_):
        macro_f1, accuracy = next(scores, (0.0, 0.0))  # zeros for the final evaluation
        return {"loss": 1.0, "accuracy": accuracy, "top5_accuracy": 1.0, "macro_f1": macro_f1,
                "macro_precision": 0.0, "macro_recall": 0.0}

    monkeypatch.setattr(train_scratch_v3, "summarize", fake_summary)
    seen = []
    config = load_tuning_config(v3_config[0])
    result = tune.train_v3(config, {"optimizer.lr": 0.05}, 42, "scores", tmp_path, epochs=4,
                           num_workers=0, epoch_callback=lambda epoch, score: seen.append(score))

    assert seen == [0.3, 0.5, 0.7, 0.6]
    assert (result["val_macro_f1"], result["val_accuracy"], result["best_epoch"]) == (0.7, 0.71, 3)


def test_a_trial_that_was_stopped_early_cannot_win(tmp_path):
    config = load_tuning_config(RESNET_CONFIG)
    path = tmp_path / "grid_trials.csv"
    pd.DataFrame({
        "lr_scale": [1.5, 3.0], "weight_decay": [0.0003, 0.003],
        "val_macro_f1": [0.4, 0.9], "stopped_early": [False, True],
    }).to_csv(path, index=False)

    assert tune.best_settings(config, "grid", path) == {"lr_scale": 1.5, "weight_decay": 0.0003}


def test_results_are_never_overwritten(v3_config):
    path, *_ = v3_config
    run(path, "--strategy", "current")

    with pytest.raises(FileExistsError):
        run(path, "--strategy", "current")


def test_smoke_run_covers_early_stopping_and_keeps_real_results_apart(v3_config):
    path, results, _ = v3_config

    table = run(path, "--strategy", "optuna", "--smoke")

    assert list(table["stopped_early"]) == [False, True]
    assert list(table["epochs_run"]) == [2, 1]
    assert (results.parent / "results_smoke" / "optuna_trials.csv").exists()
    assert not results.exists()


def test_a_stopped_v3_run_keeps_its_history_and_is_marked_as_killed(v3_config, monkeypatch, tmp_path):
    ended = []
    monkeypatch.setattr(train_scratch_v3.Tracker, "end",
                        lambda self, status="FINISHED": ended.append(status))
    seen = []

    def stop_after_two(epoch, score):
        seen.append((epoch, score))
        return epoch == 2

    config = load_tuning_config(v3_config[0])
    result = tune.train_v3(config, {"optimizer.lr": 0.05}, 42, "stopped", tmp_path / "work",
                           epochs=4, num_workers=0, epoch_callback=stop_after_two)

    assert [epoch for epoch, _ in seen] == [1, 2]
    assert len(result["history"]) == 2
    assert result["val_macro_f1"] == pytest.approx(max(score for _, score in seen))
    assert ended == ["KILLED"]
    assert not (tmp_path / "work" / "stopped" / "final_metrics.json").exists()


def test_a_callback_that_never_stops_does_not_change_v3_training(v3_config, tmp_path):
    config = load_tuning_config(v3_config[0])

    def train(name, callback):
        result = tune.train_v3(config, {"optimizer.lr": 0.05}, 42, name, tmp_path / name,
                               epochs=3, num_workers=0, epoch_callback=callback)
        return [{k: v for k, v in row.items() if k != "epoch_seconds"}
                for row in result["history"]]

    assert train("with_callback", lambda epoch, score: False) == train("without_callback", None)


def test_short_v3_runs_use_the_shortened_schedule(v3_config, tmp_path):
    config = load_tuning_config(V3_CONFIG)
    tiny = load_tuning_config(v3_config[0])["training"]["overrides"]
    config["training"]["overrides"] = {**tiny, **config["training"]["overrides"]}

    tune.train_v3(config, {"optimizer.lr": 0.1}, 43, "check", tmp_path, epochs=1, num_workers=0)

    saved = yaml.safe_load((tmp_path / "check" / "config.yaml").read_text(encoding="utf-8"))
    assert saved["seed"] == 43 and saved["optimizer"]["lr"] == 0.1
    assert saved["train"]["warmup_epochs"] == 2
    assert saved["regularization"]["mix_off_last_epochs"] == 1
    assert saved["train"]["evaluate_test"] is False and saved["train"]["resume"] is False
    assert saved["data"]["augmentation"] == "strong"


def test_resnet18_optimizer_uses_the_scaled_learning_rates(tmp_path):
    config = load_tuning_config(RESNET_CONFIG)
    trial = tune.resnet18_config(config, {"lr_scale": 3.0, "weight_decay": 0.003},
                                 seed=44, work_dir=tmp_path, num_workers=4)
    settings = trial["experiments"]["finetune"]
    model = BirdClassifier(encoder=ResNet18Encoder(pretrained=False), num_classes=200)

    optimizer = train_resnet18_enhanced.build_enhanced_optimizer(model, settings)

    rates = [group["lr"] for group in optimizer.param_groups]
    assert rates == pytest.approx([1.5e-5, 3e-5, 6e-5, 1.5e-4, 3e-4, 1.5e-3])
    assert all(group["weight_decay"] == 0.003 for group in optimizer.param_groups)
    assert trial["project"]["seed"] == 44 and trial["project"]["image_size"] == 224
    assert settings["progressive"] is True


def test_current_settings_match_the_configs_in_use():
    """The reference runs must train exactly what the team uses now."""
    v3 = load_tuning_config(V3_CONFIG)
    in_use = train_scratch_v3.load_config(v3["training"]["base_config"])
    for name, (value,) in v3["tuning"]["strategies"]["current"].items():
        section, key = name.split(".")
        assert in_use[section][key] == value

    resnet = load_tuning_config(RESNET_CONFIG)
    with open(resnet["training"]["base_config"], encoding="utf-8") as file:
        settings = yaml.safe_load(file)["experiments"]["finetune"]
    current = resnet["tuning"]["strategies"]["current"]
    assert current == {"lr_scale": [1.0], "weight_decay": [settings["weight_decay"]]}


def test_resnet18_trials_run_one_after_another(tmp_path, monkeypatch):
    """The real ResNet18 trainer, with random weights and images."""
    loaders = []

    def create(**options):
        loaders.append((options, make_loaders(classes=200)))
        return loaders[-1][1]

    monkeypatch.setattr("src.data.dataloaders.create_dataloaders", create)
    monkeypatch.setattr(train_resnet18_enhanced, "ResNet18Encoder",
                        lambda pretrained, freeze_backbone: ResNet18Encoder(pretrained=False))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(train_resnet18_enhanced.mlflow, "log_artifact", lambda *a, **k: None)

    # (loss, accuracy, macro-F1) for two epochs of two trials
    validation = iter([(2.0, 0.31, 0.3), (2.0, 0.21, 0.2), (2.0, 0.41, 0.4), (2.0, 0.51, 0.5)])
    monkeypatch.setattr(train_resnet18_enhanced, "validate_one_epoch_limited",
                        lambda **_: next(validation))

    config = load_tuning_config(RESNET_CONFIG)
    config["experiment"]["output_dir"] = (tmp_path / "results").as_posix()
    path = tmp_path / "tuning.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    table = run(path, "--strategy", "random", "--smoke")

    assert list(table["trial"]) == [1, 2]
    assert list(table["val_macro_f1"]) == [0.3, 0.5]
    assert list(table["val_accuracy"]) == [0.31, 0.51]
    assert list(table["best_epoch"]) == [1, 2]
    assert (table["epochs_run"] == 2).all() and not table["stopped_early"].any()
    assert table["lr_scale"].between(0.5, 4.0).all()
    assert all(options["image_size"] == 224 for options, _ in loaders)
    assert all(test_loader.reads == 0 for _, (_, _, test_loader) in loaders)
