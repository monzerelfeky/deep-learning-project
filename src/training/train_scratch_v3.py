"""
Train the Scratch CNN V3 (SE-ResNet-18-D, no pretrained weights) on CUB-200-2011.

Usage:
    python -m src.training.train_scratch_v3 --config configs/scratch_v3.yaml
    python -m src.training.train_scratch_v3 --config configs/scratch_v3.yaml \
        --set train.epochs=40 model.activation=silu --run-name ablation_silu

What changed from V2 and why (details: docs/scratch_cnn_experiments.md):
* batch size 4 -> 64: BatchNorm statistics from 4 images are noise, which
  made V2's validation loss jump between 6 and 9.8 while training loss fell.
* 20 -> 200 epochs with linear warmup + cosine decay, SGD + Nesterov.
* label smoothing, Mixup/CutMix, strong augmentation, stochastic depth,
  dropout and weight-EMA: regularisation for ~27 images per class.
* mixed precision (AMP) + channels_last + persistent DataLoader workers
  make the 200-epoch schedule fit in about an hour on a laptop RTX 3060.

Every run is logged to MLflow (params, per-epoch metrics, artefacts) and
writes a CSV history, a best checkpoint and a final test-metrics JSON.

Set train.evaluate_test=false for experiments and tuning: the run then
never reads the test set and reports validation results only.
"""

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from src.data.dataloaders import create_dataloaders
from src.evaluation.metrics import compute_metrics
from src.models.classifier import BirdClassifier
from src.models.scratch_cnn_v3 import ScratchCNNEncoderV3
from src.training.ema import ModelEMA
from src.training.mixing import MixConfig, MixupCutmix


ARCHITECTURE = "ScratchCNNEncoderV3"


# ---------------------------------------------------------------- config

def load_config(path, overrides=()):
    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    for item in overrides:
        key, _, raw_value = item.partition("=")
        if not _:
            raise ValueError(f"Override must look like key=value: {item}")
        node = config
        *parents, leaf = key.split(".")
        for parent in parents:
            node = node.setdefault(parent, {})
        node[leaf] = yaml.safe_load(raw_value)

    return config


def build_model(config):
    """Build BirdClassifier(ScratchCNNEncoderV3) from the 'model' section."""
    model_cfg = config["model"]
    encoder = ScratchCNNEncoderV3(
        widths=tuple(model_cfg["widths"]),
        depths=tuple(model_cfg["depths"]),
        activation=model_cfg["activation"],
        use_se=model_cfg["use_se"],
        drop_path_rate=model_cfg["drop_path_rate"],
        stem_width=model_cfg.get("stem_width", 32),
    )
    return BirdClassifier(
        encoder=encoder,
        num_classes=config["num_classes"],
        dropout=model_cfg["dropout"],
    )


def load_trained_model(checkpoint_path, device="cpu"):
    """Rebuild a V3 classifier from a checkpoint saved by this script."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint


# ---------------------------------------------------------------- helpers

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parameter_groups(model, weight_decay):
    """No weight decay on BatchNorm parameters and biases (Bag of Tricks)."""
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim <= 1:
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def build_optimizer(model, optim_cfg):
    groups = parameter_groups(model, optim_cfg["weight_decay"])
    name = optim_cfg["name"].lower()
    if name == "sgd":
        return torch.optim.SGD(
            groups, lr=optim_cfg["lr"], momentum=optim_cfg.get("momentum", 0.9),
            nesterov=optim_cfg.get("nesterov", True),
        )
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=optim_cfg["lr"])
    raise ValueError(f"Unsupported optimizer: {optim_cfg['name']}")


def lr_at(step, total_steps, warmup_steps, base_lr, min_lr):
    """Linear warmup, then cosine decay to min_lr (per optimisation step)."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def predict(model, loader, device, channels_last=False, hflip_tta=False):
    """
    Return (logits [N, C], labels [N]) for a whole loader.

    With hflip_tta=True, return (logits, labels, tta_logits) where
    tta_logits averages the original and horizontally flipped image,
    computed in the same pass over the data.
    """
    model.eval()
    all_logits, all_labels, all_tta = [], [], []
    for images, labels in loader:
        images = images.to(device, dtype=torch.float32, non_blocking=True)
        if channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(images).float()
            if hflip_tta:
                flipped = model(torch.flip(images, dims=[3])).float()
                all_tta.append((0.5 * (logits + flipped)).cpu())
        all_logits.append(logits.cpu())
        all_labels.append(labels)
    if hflip_tta:
        return torch.cat(all_logits), torch.cat(all_labels), torch.cat(all_tta)
    return torch.cat(all_logits), torch.cat(all_labels)


def cache_batches(loader, device):
    """Materialise a deterministic loader as a list of on-device batches."""
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    return [(images.to(device, dtype=dtype), labels) for images, labels in loader]


def summarize(logits, labels, num_classes):
    """Loss, top-1/top-5 accuracy and macro metrics from logits."""
    loss = nn.functional.cross_entropy(logits, labels).item()
    predictions = logits.argmax(dim=1)
    top5 = logits.topk(5, dim=1).indices.eq(labels[:, None]).any(dim=1).float().mean().item()
    metrics = compute_metrics(labels.numpy(), predictions.numpy(), num_classes=num_classes)
    return {
        "loss": loss,
        "accuracy": metrics["accuracy"],
        "top5_accuracy": top5,
        "macro_f1": metrics["macro_f1"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
    }


def flatten(config, prefix=""):
    flat = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, prefix=f"{name}."))
        else:
            flat[name] = value
    return flat


def read_history(path):
    """Read history.csv back as numbers, including epochs from before a resume."""
    with open(path, newline="", encoding="utf-8") as file:
        return [
            {key: int(value) if key == "epoch" else float(value)
             for key, value in row.items() if value != ""}
            for row in csv.DictReader(file)
        ]


class Tracker:
    """MLflow logging through the team's ExperimentTracker; never fatal."""

    def __init__(self, config, run_name):
        self.tracker = None
        tracking_cfg = config.get("tracking", {})
        if not tracking_cfg.get("enabled", True):
            return
        try:
            from src.utils.tracking import ExperimentTracker

            self.tracker = ExperimentTracker(
                experiment_name=tracking_cfg.get("experiment", "cub200-scratch-cnn-v3"),
                tracking_uri=tracking_cfg.get("uri", "sqlite:///mlflow.db"),
            )
            self.tracker.start_run(run_name=run_name)
            self.tracker.log_params(flatten(config))
        except Exception as error:  # tracking must never stop training
            print(f"[tracking disabled] {error}")
            self.tracker = None

    def metrics(self, values, step=None):
        if self.tracker:
            self.tracker.log_metrics(values, step=step)

    def artifact(self, path):
        if self.tracker and Path(path).exists():
            self.tracker.log_artifact(path)

    def end(self, status="FINISHED"):
        if self.tracker:
            self.tracker.end_run(status=status)


# ---------------------------------------------------------------- training

def train_one_epoch(model, loader, optimizer, scaler, criterion, mixer, ema,
                    device, schedule, step, channels_last, max_batches=None):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0

    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        for group in optimizer.param_groups:
            group["lr"] = schedule(step)

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        images, targets, dominant = mixer(images, labels)
        if channels_last:
            images = images.contiguous(memory_format=torch.channels_last)

        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits.float(), targets)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()

        if ema is not None:
            ema.update(model)

        batch = labels.shape[0]
        total_loss += loss.item() * batch
        correct += (logits.argmax(dim=1) == dominant).sum().item()
        seen += batch
        step += 1

    return total_loss / max(1, seen), correct / max(1, seen), step


def main(argv=None, epoch_callback=None):
    """
    Train one model and return its results.

    epoch_callback(epoch, val_macro_f1) is called after every epoch with the
    score used for model selection (the better of the raw and EMA weights).
    If it returns True, training stops there without a final evaluation.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--config", default="configs/scratch_v3.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. train.epochs=40")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--max-batches", type=int, default=None,
                        help="limit batches per epoch (smoke test)")
    args = parser.parse_args(argv)

    config = load_config(args.config, args.set)
    run_name = args.run_name or config.get("run_name", "scratch_v3")

    data_cfg, train_cfg = config["data"], config["train"]
    reg_cfg, optim_cfg = config["regularization"], config["optimizer"]

    output_dir = Path(config["output_dir"]) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.csv"
    best_path = output_dir / "best_model.pt"
    last_path = output_dir / "last_model.pt"

    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    channels_last = bool(train_cfg.get("channels_last", False))

    with open(output_dir / "config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    train_loader, val_loader, test_loader = create_dataloaders(
        model_type="scratch_cnn",
        batch_size=data_cfg["batch_size"],
        image_size=data_cfg["image_size"],
        num_workers=data_cfg["num_workers"],
        seed=config["seed"],
        augmentation=data_cfg["augmentation"],
        pin_memory=bool(data_cfg.get("pin_memory", False)),
        persistent_workers=True,
        drop_last_train=True,
        eval_num_workers=0,
    )

    # Decode the 598 validation images once and keep them on the GPU:
    # the model and its EMA are evaluated every epoch at no data cost.
    print("Caching the validation set ...", flush=True)
    val_batches = cache_batches(val_loader, device)

    model = build_model(config).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | parameters: {num_params:,} | run: {run_name}")

    optimizer = build_optimizer(model, optim_cfg)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=reg_cfg["label_smoothing"])
    mix_config = MixConfig(
        mixup_alpha=reg_cfg["mixup_alpha"],
        cutmix_alpha=reg_cfg["cutmix_alpha"],
        prob=reg_cfg["mix_prob"],
        switch_prob=reg_cfg["mix_switch_prob"],
    )
    mixer = MixupCutmix(mix_config, config["num_classes"], seed=config["seed"])
    no_mixer = MixupCutmix(MixConfig(prob=0.0), config["num_classes"])
    ema = ModelEMA(model, decay=reg_cfg["ema_decay"]) if reg_cfg.get("ema", True) else None

    epochs = train_cfg["epochs"]
    steps_per_epoch = len(train_loader)
    if args.max_batches:
        steps_per_epoch = min(steps_per_epoch, args.max_batches)
    total_steps = epochs * steps_per_epoch
    warmup_steps = train_cfg["warmup_epochs"] * steps_per_epoch

    def schedule(step):
        return lr_at(step, total_steps, warmup_steps, optim_cfg["lr"], optim_cfg["min_lr"])

    # Mixing makes the last epochs' training distribution differ from test;
    # turning it off at the end lets the model settle on clean images.
    mix_off_epoch = epochs - reg_cfg.get("mix_off_last_epochs", 0)

    start_epoch, step = 1, 0
    best = {"macro_f1": -1.0, "epoch": 0, "source": None}
    stopped_early = False

    if last_path.exists() and train_cfg.get("resume", True):
        state = torch.load(last_path, map_location=device, weights_only=False)
        if state["config"] != config:
            raise ValueError(
                f"{last_path} was trained with a different config; "
                "use a new --run-name or delete the old run."
            )
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        if ema is not None:
            ema.load_state_dict(state["ema_state_dict"])
        mixer.rng = state["mixer_rng"]
        start_epoch, step, best = state["epoch"] + 1, state["step"], state["best"]
        print(f"Resumed from epoch {state['epoch']} (best macro-F1 {best['macro_f1']:.4f})")
    elif history_path.exists():
        history_path.unlink()

    tracker = Tracker(config, run_name)
    tracker.metrics({"num_parameters": num_params})
    fields = [
        "epoch", "lr", "train_loss", "train_accuracy",
        "val_loss", "val_accuracy", "val_top5_accuracy", "val_macro_f1",
        "ema_val_loss", "ema_val_accuracy", "ema_val_macro_f1", "epoch_seconds",
    ]

    try:
        for epoch in range(start_epoch, epochs + 1):
            started = time.time()
            epoch_mixer = mixer if epoch <= mix_off_epoch else no_mixer

            train_loss, train_acc, step = train_one_epoch(
                model, train_loader, optimizer, scaler, criterion, epoch_mixer,
                ema, device, schedule, step, channels_last, args.max_batches,
            )

            val = summarize(*predict(model, val_batches, device, channels_last), config["num_classes"])
            row = {
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val["loss"],
                "val_accuracy": val["accuracy"],
                "val_top5_accuracy": val["top5_accuracy"],
                "val_macro_f1": val["macro_f1"],
            }

            candidates = {"model": (val, model)}
            if ema is not None:
                ema_val = summarize(*predict(ema.module, val_batches, device, channels_last),
                                    config["num_classes"])
                row.update({
                    "ema_val_loss": ema_val["loss"],
                    "ema_val_accuracy": ema_val["accuracy"],
                    "ema_val_macro_f1": ema_val["macro_f1"],
                })
                candidates["ema"] = (ema_val, ema.module)

            row["epoch_seconds"] = time.time() - started

            # Model selection on validation macro-F1 (team-wide metric)
            source, (metrics, network) = max(candidates.items(), key=lambda kv: kv[1][0]["macro_f1"])
            if metrics["macro_f1"] > best["macro_f1"]:
                best = {"macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
                        "epoch": epoch, "source": source}
                torch.save({
                    "architecture": ARCHITECTURE,
                    "epoch": epoch,
                    "weights_source": source,
                    "model_state_dict": network.state_dict(),
                    "val_metrics": metrics,
                    "config": config,
                }, best_path)

            with open(history_path, "a", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                if file.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)

            tracker.metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)

            torch.save({
                "epoch": epoch, "step": step, "best": best, "config": config,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "ema_state_dict": ema.state_dict() if ema is not None else None,
                "mixer_rng": mixer.rng,
            }, last_path)

            ema_text = (f" | EMA acc {row['ema_val_accuracy']:.2%} F1 {row['ema_val_macro_f1']:.4f}"
                        if ema is not None else "")
            print(
                f"[{epoch:3d}/{epochs}] lr {row['lr']:.4f} | train loss {train_loss:.3f} "
                f"acc {train_acc:.2%} | val loss {val['loss']:.3f} acc {val['accuracy']:.2%} "
                f"F1 {val['macro_f1']:.4f}{ema_text} | {row['epoch_seconds']:.0f}s",
                flush=True,
            )

            if epoch_callback is not None and epoch_callback(epoch, metrics["macro_f1"]):
                stopped_early = True
                break

        if stopped_early:
            print(f"Stopped early after epoch {epoch}")
            tracker.artifact(history_path)
            tracker.end(status="KILLED")
            return {"best_val_macro_f1": best["macro_f1"], "best_epoch": best["epoch"],
                    "history": read_history(history_path)}

        # ------------------------------------------------ final evaluation
        print(f"\nBest: epoch {best['epoch']} ({best['source']} weights), "
              f"val macro-F1 {best['macro_f1']:.4f}")
        best_model, _ = load_trained_model(best_path, device)
        if channels_last:
            best_model = best_model.to(memory_format=torch.channels_last)

        results = {"best_epoch": best["epoch"], "weights_source": best["source"],
                   "num_parameters": num_params}
        del val_batches
        evaluate_test = train_cfg.get("evaluate_test", True)
        splits = [("val", val_loader)]
        if evaluate_test:
            splits.append(("test", test_loader))
        for split, loader in splits:
            logits, labels, tta_logits = predict(best_model, loader, device, channels_last, hflip_tta=True)
            torch.save({"logits": logits, "tta_logits": tta_logits, "labels": labels},
                       output_dir / f"{split}_predictions.pt")
            for key, values in ((split, logits), (f"{split}_tta", tta_logits)):
                results[key] = summarize(values, labels, config["num_classes"])
                print(f"{key:9s}: acc {results[key]['accuracy']:.2%} | "
                      f"top-5 {results[key]['top5_accuracy']:.2%} | "
                      f"macro-F1 {results[key]['macro_f1']:.4f}")

        results_path = output_dir / "final_metrics.json"
        with open(results_path, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)

        tracker.metrics({f"final_{split}_{name}": value
                         for split, values in results.items() if isinstance(values, dict)
                         for name, value in values.items()})
        for path in (history_path, results_path, output_dir / "config.yaml"):
            tracker.artifact(path)
        tracker.end()

    except BaseException:
        tracker.end(status="FAILED")
        raise

    if not evaluate_test:
        return {"best_val_macro_f1": best["macro_f1"], "best_epoch": best["epoch"],
                "history": read_history(history_path)}

    return results


if __name__ == "__main__":
    main()
