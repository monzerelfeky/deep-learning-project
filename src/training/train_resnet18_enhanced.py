"""Train frozen-feature or fine-tuned ResNet18 on CUB-200-2011.

Examples (run from the repository root):
    python -m src.training.train_resnet18 --mode frozen
    python -m src.training.train_resnet18 --mode finetune

A short pipeline smoke test (not a meaningful experiment):
    python -m src.training.train_resnet18 --mode frozen --epochs 1 \
        --max-train-batches 2 --max-val-batches 2 --run-name frozen_smoke --no-pretrained
"""

from __future__ import annotations

import math
import argparse
import csv
import json
import random
from contextlib import nullcontext
from pathlib import Path
import os

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from src.models.classifier import BirdClassifier
from src.models.transfer import ResNet18Encoder

try:
    import mlflow
except ImportError:  # CSV/checkpoint logging still works without optional local setup.
    mlflow = None


from src.training.enhanced_training import (
    train_one_epoch_enhanced
)

def get_lr_multiplier(
    epoch,
    stage_start,
    stage_end,
    warmup_epochs=2,
    min_factor=0.05,
):

    stage_epoch = epoch - stage_start

    stage_length = stage_end - stage_start + 1

    if stage_epoch < warmup_epochs:

        return (stage_epoch + 1) / warmup_epochs

    progress = (
        (stage_epoch - warmup_epochs)
        / max(1, stage_length - warmup_epochs - 1)
    )

    progress = min(max(progress, 0.0), 1.0)

    return min_factor + (
        (1 - min_factor)
        * 0.5
        * (1 + math.cos(math.pi * progress))
    )

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/transfer_enhanced.yaml")
    parser.add_argument("--mode", choices=("frozen", "finetune"), required=True)
    parser.add_argument("--run-name", default=None,
                        help="Unique run name; defaults to the selected mode.")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override configured epoch count.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override configured batch size.")
    parser.add_argument("--max-train-batches", type=int, default=None,
                        help="Optional training batches per epoch, for smoke tests only.")
    parser.add_argument("--max-val-batches", type=int, default=None,
                        help="Optional validation batches per epoch, for smoke tests only.")
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Do not download ImageNet weights; for smoke tests only.")
    return parser.parse_args(argv)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_one_epoch_limited(model, loader, criterion, device, max_batches=None):
    """Validation matching the metric definition, optionally batch-limited."""
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be a positive integer or None.")

    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(
            tqdm(loader, desc="Validation", leave=False)
        ):
            if max_batches is not None and batch_idx >= max_batches:
                break
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            predictions = logits.argmax(dim=1)
            count = labels.size(0)
            running_loss += loss.item() * count
            correct += (predictions == labels).sum().item()
            total += count
            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    if total == 0:
        raise RuntimeError("Validation processed no samples; check the DataLoader.")

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(200)),
        average="macro",
        zero_division=0,
    )
    return running_loss / total, correct / total, macro_f1


def _mlflow_context(run_name: str, experiment_name: str):
    if mlflow is None:
        print("MLflow is not installed; metrics will still be saved to CSV and checkpoints.")
        return nullcontext()
    tracking_uri = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "sqlite:///mlflow.db",
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return mlflow.start_run(run_name=run_name)

def build_enhanced_optimizer(
    model,
    experiment,
):

    backbone = model.encoder.backbone

    rates = experiment["layer_learning_rates"]

    parameter_groups = [
        {
            "params": backbone[:4].parameters(),
            "lr": float(rates["stem"]),
        },
        {
            "params": backbone[4].parameters(),
            "lr": float(rates["layer1"]),
        },
        {
            "params": backbone[5].parameters(),
            "lr": float(rates["layer2"]),
        },
        {
            "params": backbone[6].parameters(),
            "lr": float(rates["layer3"]),
        },
        {
            "params": backbone[7].parameters(),
            "lr": float(rates["layer4"]),
        },
        {
            "params": model.classifier.parameters(),
            "lr": float(rates["head"]),
        },
    ]

    return AdamW(
        parameter_groups,
        weight_decay=float(
            experiment.get("weight_decay", 0.0005)
        ),
    )


def main(argv=None) -> dict:
    """
    Train one model and return its summary.

    The optional "output" section of the config changes where results go:
    history_dir, checkpoint_dir and mlflow_experiment.
    """
    args = parse_args(argv)
    config_path = Path(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        full_config = yaml.safe_load(file)

    project = full_config["project"]
    data_config = full_config["data"]
    experiment = full_config["experiments"][args.mode]
    output = full_config.get("output", {})

    seed = int(project.get("seed", 42))
    epochs = args.epochs if args.epochs is not None else int(experiment["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(data_config["batch_size"])
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive integers.")
    for name, value in (("max_train_batches", args.max_train_batches),
                        ("max_val_batches", args.max_val_batches)):
        if value is not None and value < 1:
            raise ValueError(f"{name} must be a positive integer or omitted.")

    run_name = args.run_name or f"resnet18_enhanced_{args.mode}"
    pretrained = bool(experiment.get("pretrained", True)) and not args.no_pretrained and args.init_checkpoint is None
    freeze_backbone = args.mode == "frozen"
    image_size = int(project.get("image_size", 224))
    num_classes = int(project.get("num_classes", 200))
    backbone_lr = float(experiment["backbone_learning_rate"])
    head_lr = float(experiment["head_learning_rate"])
    weight_decay = float(experiment.get("weight_decay", 0.0001))
    seed_everything(seed)

    # Import dataset/training helpers only after argparse has handled --help.
    from src.data.dataloaders import create_dataloaders
    from src.training.train_scratch import train_one_epoch, save_epoch_metrics

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Run: {run_name} | mode={args.mode} | device={device}")
    print(f"Pretrained ImageNet weights: {pretrained}")
    print(f"Batch size: {batch_size} | epochs: {epochs} | seed: {seed}")

    # Shared team split and model-specific ImageNet normalization.
    train_loader, val_loader, _ = create_dataloaders(
        model_type=data_config.get("model_type", "resnet18"),
        batch_size=batch_size,
        image_size=image_size,
        num_workers=int(data_config.get("num_workers", 0)),
        split_path=data_config.get("split_config"),
        seed=seed,
        random_erasing_p=float(
            experiment.get("random_erasing_p", 0.0)
        ),
        use_bbox=bool(experiment.get("use_bbox", False)),
        bbox_path=experiment.get("bbox_path"),
        bbox_margin=float(experiment.get("bbox_margin", 0.15)),
    )

    encoder = ResNet18Encoder(
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    )
    encoder.freeze_bn_stats = bool(
        experiment.get("freeze_bn_stats", True)
    )
    model = BirdClassifier(
    encoder=encoder,
    num_classes=num_classes,
    dropout=float(experiment.get("dropout", 0.0)),
    ).to(device)

    if args.init_checkpoint is not None:
        checkpoint = torch.load(args.init_checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])

    if freeze_backbone:
        optimizer = AdamW(
            model.classifier.parameters(),
            lr=head_lr,
            weight_decay=weight_decay,
        )
    else:
        optimizer = build_enhanced_optimizer(
            model,
            experiment,
        )

    scheduler = None
    if freeze_backbone:
        settings = experiment.get("scheduler", {})
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=float(settings.get("factor", 0.5)), patience=int(settings.get("patience", 3)), min_lr=float(settings.get("min_lr", 1e-6)))

    from torchvision.transforms import v2
    choices = []
    if float(experiment.get("mixup_alpha", 0)) > 0:
        choices.append(v2.MixUp(alpha=float(experiment["mixup_alpha"]), num_classes=num_classes))
    if float(experiment.get("cutmix_alpha", 0)) > 0:
        choices.append(v2.CutMix(alpha=float(experiment["cutmix_alpha"]), num_classes=num_classes))
    batch_augmentation = v2.RandomChoice(choices) if choices else None
    progressive = bool(experiment.get("progressive", True)) and args.init_checkpoint is None
    if args.init_checkpoint is not None and not freeze_backbone:
        for group in optimizer.param_groups:
            group["lr"] *= float(experiment.get("resume_lr_factor", 0.25))

    base_lrs = [
        group["lr"]
        for group in optimizer.param_groups
    ]    

    
    criterion = nn.CrossEntropyLoss(
    label_smoothing=float(
        experiment.get("label_smoothing", 0.0)
    )
)

    checkpoint_dir = Path(output.get("checkpoint_dir", "checkpoints/resnet18")) / run_name
    best_path = checkpoint_dir / "best_model.pt"
    last_path = checkpoint_dir / "last_model.pt"
    history_path = Path(output.get("history_dir", "outputs/training")) / f"{run_name}.csv"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    # Avoid accidentally mixing metrics from a previous run with new settings.
    if best_path.exists() or last_path.exists() or history_path.exists():
        raise FileExistsError(
            f"Artifacts already exist for run '{run_name}'. Choose a new --run-name."
        )

    run_config = {
        "architecture": "ResNet18Encoder",
        "mode": args.mode,
        "pretrained_imagenet": pretrained,
        "freeze_backbone": freeze_backbone,
        "num_classes": num_classes,
        "image_size": image_size,
        "batch_size": batch_size,
        "epochs": epochs,
        "head_learning_rate": head_lr,
        "backbone_learning_rate": backbone_lr,
        "weight_decay": weight_decay,
        "seed": seed,
        "optimizer": "AdamW",
        "selection_metric": "val_macro_f1",
        "max_train_batches": args.max_train_batches,
        "max_val_batches": args.max_val_batches,
    }

    run_config.update({"experiment_settings": experiment, "actual_base_lrs": base_lrs, "progressive": progressive and not freeze_backbone, "scheduler": "plateau" if freeze_backbone else "stage_cosine", "amp": device.type == "cuda", "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None, "num_workers": int(data_config.get("num_workers", 0)), "split_config": data_config.get("split_config")})

    with _mlflow_context(
        run_name, output.get("mlflow_experiment", "cub200-resnet18-transfer-learning")
    ):
        if mlflow is not None:
            mlflow.log_params({key: str(value) for key, value in run_config.items()})
            mlflow.log_param("best_checkpoint_path", str(best_path))

        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=device.type == "cuda",
        )
        best_f1 = -1.0

        epochs_without_improvement = 0

        patience = int(
            experiment.get("early_stopping_patience", 10)
        )

        previous_stage = None
        best_accuracy = 0.0
        for epoch in range(1, epochs + 1):
            if freeze_backbone:
                stage = 0
            elif not progressive:
                stage = 3
            else:
                stage = 0 if epoch <= 5 else 1 if epoch <= 10 else 2 if epoch <= 20 else 3
            if stage != previous_stage:
                model.encoder.set_trainable_stage(stage)
                epochs_without_improvement = 0
                previous_stage = stage
            if not freeze_backbone:
                ranges = {0: (1, 5), 1: (6, 10), 2: (11, 20), 3: (21, epochs)}
                start, end = ranges[stage] if progressive else (1, epochs)
                multiplier = get_lr_multiplier(epoch, start, min(end, epochs))
                for group, base_lr in zip(optimizer.param_groups, base_lrs):
                    group["lr"] = base_lr * multiplier
            print(f"Stage {stage} | trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
            print(f"\nEpoch {epoch}/{epochs}")
            train_loss, train_accuracy = train_one_epoch_enhanced(
                model=model,
                train_loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                scaler=scaler,
                max_batches=args.max_train_batches,
                batch_augmentation=batch_augmentation,
            )
            val_loss, val_accuracy, val_f1 = validate_one_epoch_limited(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                max_batches=args.max_val_batches,
            )
            
            current_lrs = [group["lr"] for group in optimizer.param_groups]

            print(
                f"Train loss={train_loss:.4f}, accuracy={train_accuracy:.4f} | "
                f"Val loss={val_loss:.4f}, accuracy={val_accuracy:.4f}, "
                f"macro-F1={val_f1:.4f} | LR={current_lrs}"
            )

            is_best = val_f1 > best_f1

            if is_best:

                best_f1 = val_f1
                best_accuracy = val_accuracy

                epochs_without_improvement = 0

            else:

                epochs_without_improvement += 1

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_val_macro_f1": best_f1,
                "config": run_config,
                "val_accuracy": val_accuracy,
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
            }
            if is_best:
                torch.save(checkpoint, best_path)
            torch.save(checkpoint, last_path)

            save_epoch_metrics(
                csv_path=history_path,
                epoch=epoch,
                train_loss=train_loss,
                train_accuracy=train_accuracy,
                val_loss=val_loss,
                val_accuracy=val_accuracy,
                val_f1=val_f1,
            )
            if mlflow is not None:
                mlflow.log_metrics(
                    {
                        "train_loss": train_loss,
                        "train_accuracy": train_accuracy,
                        "val_loss": val_loss,
                        "val_accuracy": val_accuracy,
                        "val_macro_f1": val_f1,
                        "best_val_macro_f1": best_f1,
                        "learning_rate_backbone": current_lrs[0] if not freeze_backbone else 0.0,
                        "learning_rate_head": current_lrs[-1],
                        "stage": stage,
                        **{f"lr_group_{i}": lr for i, lr in enumerate(current_lrs)},
                    },
                    step=epoch,
                )

            if scheduler is not None:
                scheduler.step(val_loss)

            if (
                stage == 3
                and epochs_without_improvement >= patience
            ):

                print(
                    f"Early stopping triggered at epoch {epoch}"
                )
                break    

        if mlflow is not None:
            mlflow.log_artifact(str(history_path), artifact_path="history")

    summary = {
        "run_name": run_name,
        "mode": args.mode,
        "best_val_macro_f1": best_f1,
        "val_accuracy_at_best_f1": best_accuracy,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "history_csv": str(history_path),
        "config": run_config,
    }
    summary_path = history_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nTraining complete.")
    print(f"Best validation macro-F1: {best_f1:.4f}")
    print(f"Best checkpoint: {best_path}")
    print(f"Epoch history: {history_path}")
    print(f"Summary: {summary_path}")

    return summary


if __name__ == "__main__":
    main()
