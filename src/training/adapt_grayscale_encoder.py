"""EXP-11: Mixed RGB and grayscale encoder adaptation."""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.data import splitting
from src.data.colorization_dataset import ColorizationDataset

from src.data.color_space import (
    IMAGENET_MEAN,
    IMAGENET_STD,
)

from src.evaluation.evaluate_grayscale_classifier import (
    load_classifier,
    evaluate_resolution,
)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mix_inputs(rgb, gray, probability=0.5):
    """Randomly select RGB or grayscale for each image."""

    if not 0 <= probability <= 1:
        raise ValueError("Probability must be between 0 and 1.")

    if rgb.shape != gray.shape:
        raise ValueError("Input shapes must match.")

    mask = torch.rand(
        rgb.shape[0], 1, 1, 1,
        device=rgb.device,
    ) < probability

    return torch.where(mask, gray, rgb)


def normalize_rgb(rgb):

    mean = rgb.new_tensor(
        IMAGENET_MEAN
    ).view(1, 3, 1, 1)

    std = rgb.new_tensor(
        IMAGENET_STD
    ).view(1, 3, 1, 1)

    return (rgb - mean) / std


def configure_model(model, stage=1):

    model.encoder.set_trainable_stage(stage)
    model.encoder.freeze_bn_stats = True

    for parameter in model.classifier.parameters():
        parameter.requires_grad_(True)

    return model


def prepare_data(image_size, limit=None):

    dataset = splitting.load_cub_dataset("train")

    config = splitting.load_data_config()

    train_ids, val_ids = splitting.load_split_indices(
        dataset
    )

    exclusions = [
        item["file_name"]
        for item in config["exclusions"]["train_leakage"]
    ]

    train_ids, val_ids, _ = splitting.apply_exclusions(
        dataset,
        train_ids,
        val_ids,
        exclusions,
    )

    if len(train_ids) != 5393 or len(val_ids) != 598:
        raise ValueError("Unexpected partition sizes.")

    if set(train_ids).intersection(val_ids):
        raise ValueError("Training and validation overlap.")

    train_data = ColorizationDataset(
        dataset.select(train_ids),
        image_size=image_size,
        is_training=True,
    )

    val_data = dataset.select(val_ids)

    if limit is not None:
        train_data = Subset(
            train_data,
            range(min(limit, len(train_data))),
        )

        val_data = val_data.select(
            range(min(limit, len(val_data)))
        )

    return train_data, val_data


def train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    probability,
    scaler,
):

    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    use_amp = device.type == "cuda"

    for batch in tqdm(loader, desc="Training"):

        rgb = batch["rgb"].to(device)
        gray = batch["encoder_input"].to(device)
        labels = batch["label"].to(device)

        rgb = normalize_rgb(rgb)

        inputs = mix_inputs(
            rgb,
            gray,
            probability,
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp,
        ):

            logits = model(inputs)
            loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss.")

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * labels.size(0)

        total_correct += (
            logits.argmax(dim=1) == labels
        ).sum().item()

        total_samples += labels.size(0)

    return {
        "train_loss": total_loss / total_samples,
        "train_accuracy": total_correct / total_samples,
    }


def evaluate(model, val_data, args, device):

    model.eval()

    results = evaluate_resolution(
        model=model,
        dataset=val_data,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.workers,
        device=device,
    )

    metrics = {}

    for result in results:

        mode = result["input"]

        for key in (
            "accuracy",
            "macro_f1",
            "top5_accuracy",
        ):

            metrics[f"{mode}_{key}"] = float(result[key])

    return metrics


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "checkpoints/resnet18/"
            "resnet18_enhanced_strong_regularization/"
            "best_model.pt"
        ),
    )

    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=2)

    parser.add_argument(
        "--gray-probability",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--stage",
        type=int,
        choices=[1, 2, 3],
        default=1,
    )

    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive.")

    if args.epochs < 1 or args.patience < 1:
        parser.error("Epochs and patience must be positive.")

    if not 0 <= args.gray_probability <= 1:
        parser.error("Invalid grayscale probability.")

    set_seed(args.seed)

    device = torch.device(args.device)

    checkpoint_dir = (
        Path("checkpoints/grayscale_adaptation")
        / args.run_name
    )

    output_dir = (
        Path("outputs/grayscale_adaptation")
        / args.run_name
    )

    if checkpoint_dir.exists() or output_dir.exists():
        raise FileExistsError(
            "Run already exists. Choose a unique run name."
        )

    model = load_classifier(
        args.checkpoint,
        device,
    )

    model = configure_model(model, args.stage)

    train_data, val_data = prepare_data(
        args.image_size,
        args.limit,
    )

    checkpoint_dir.mkdir(parents=True)
    output_dir.mkdir(parents=True)

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    encoder_parameters = [
        p for p in model.encoder.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_parameters,
                "lr": args.encoder_lr,
            },
            {
                "params": model.classifier.parameters(),
                "lr": args.head_lr,
            },
        ],
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=2,
        factor=0.5,
    )

    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda",
    )

    print("Device:", device)
    print("Training images:", len(train_data))
    print("Validation images:", len(val_data))

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
    )

    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

    import mlflow

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("CUB_Grayscale_Adaptation")

    config = vars(args).copy()
    config["checkpoint"] = str(args.checkpoint)

    history = []

    with mlflow.start_run(run_name=args.run_name) as run:

        mlflow.log_params(config)

        print("\nEvaluating original classifier...")

        baseline = evaluate(
            model,
            val_data,
            args,
            device,
        )

        print(json.dumps(baseline, indent=2))

        mlflow.log_metrics(baseline, step=0)

        best_accuracy = baseline["grayscale_accuracy"]
        best_epoch = 0
        bad_epochs = 0

        def save_checkpoint(filename, epoch, metrics):

            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "config": config,
                "metrics": metrics,
                "best_accuracy": best_accuracy,
                "best_epoch": best_epoch,
                "bad_epochs": bad_epochs,
                "history": history,
                "mlflow_run_id": run.info.run_id,
            }

            path = checkpoint_dir / filename
            temporary = path.with_suffix(".tmp")

            torch.save(state, temporary)
            temporary.replace(path)

        # Retain the original model if adaptation fails to improve.
        save_checkpoint("best_model.pt", 0, baseline)

        for epoch in range(1, args.epochs + 1):

            training = train_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
                args.gray_probability,
                scaler,
            )

            validation = evaluate(
                model,
                val_data,
                args,
                device,
            )

            metrics = {
                **training,
                **validation,
                "encoder_lr": optimizer.param_groups[0]["lr"],
                "head_lr": optimizer.param_groups[1]["lr"],
            }

            history.append({
                "epoch": epoch,
                **metrics,
            })

            mlflow.log_metrics(metrics, step=epoch)

            gray_accuracy = validation["grayscale_accuracy"]

            scheduler.step(gray_accuracy)

            if gray_accuracy > best_accuracy:

                best_accuracy = gray_accuracy
                best_epoch = epoch
                bad_epochs = 0

                save_checkpoint(
                    "best_model.pt",
                    epoch,
                    metrics,
                )

                print("New best grayscale model saved.")

            else:
                bad_epochs += 1

            save_checkpoint(
                "latest_model.pt",
                epoch,
                metrics,
            )

            print(
                f"Epoch {epoch}/{args.epochs} | "
                f"Loss: {training['train_loss']:.4f} | "
                f"RGB: {validation['rgb_accuracy']:.2%} | "
                f"Gray: {gray_accuracy:.2%} | "
                f"Best: {best_accuracy:.2%} | "
                f"Patience: {bad_epochs}/{args.patience}",
                flush=True,
            )

            (output_dir / "history.json").write_text(
                json.dumps(history, indent=2)
            )

            if bad_epochs >= args.patience:
                print("Early stopping triggered.")
                break

        summary = {
            "run_name": args.run_name,
            "baseline": baseline,
            "best_grayscale_accuracy": best_accuracy,
            "best_epoch": best_epoch,
            "completed_epochs": len(history),
            "smoke_test": args.limit is not None,
            "config": config,
        }

        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2)
        )

        mlflow.log_artifacts(str(output_dir))

        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()