"""Command-line training for ResNet18 U-Net colorization."""

import argparse
import csv
import json
import os
import random
import time

from pathlib import Path

import numpy as np
import torch
import yaml
import mlflow

from src.data.colorization_dataloaders import (
    create_colorization_dataloaders,
)

from src.models.colorization import ResNet18UNet

from src.training.colorization_losses import (
    ColorizationLoss,
)

from src.training.colorization_training import (
    create_optimizer,
    evaluate_grayscale_baseline,
    get_encoder_stage,
    run_epoch,
)

from src.visualization.colorization_plots import (
    visualize_predictions,
    create_diverse_visualization_batch,
)


def parse_args():

    parser = argparse.ArgumentParser(
        description="Train ResNet18 U-Net colorization"
    )

    parser.add_argument(
        "--config",
        default="configs/colorization.yaml",
    )

    parser.add_argument(
        "--chroma-alpha",
        type=float,
        help="Strength of ground-truth chroma weighting.",
    )

    parser.add_argument(
        "--run-name",
        required=True,
    )

    parser.add_argument(
        "--mode",
        choices=[
            "frozen",
            "progressive",
            "finetune",
        ],
    )

    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--num-workers", type=int)

    parser.add_argument(
        "--encoder-checkpoint",
        type=str,
    )

    parser.add_argument(
        "--init-checkpoint",
        type=str,
        help="Initialize from trained colorization weights.",
    )

    parser.add_argument(
        "--resume",
        type=str,
        help="Resume a previous colorization training run.",
    )

    parser.add_argument(
        "--perceptual-weight",
        type=float,
    )

    parser.add_argument(
        "--ssim-weight",
        type=float,
    )

    parser.add_argument(
        "--decoder-lr",
        type=float,
    )

    parser.add_argument(
        "--encoder-lr",
        type=float,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
    )

    parser.add_argument(
        "--max-val-batches",
        type=int,
    )

    parser.add_argument(
        "--no-amp",
        action="store_true",
    )

    return parser.parse_args()


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(args):

    with open(
        args.config,
        "r",
        encoding="utf-8",
    ) as file:

        config = yaml.safe_load(file)

    overrides = {
        "data": {
            "batch_size": args.batch_size,
            "image_size": args.image_size,
            "num_workers": args.num_workers,
        },
        "model": {
            "encoder_checkpoint": args.encoder_checkpoint,
        },
        "training": {
            "mode": args.mode,
            "epochs": args.epochs,
            "decoder_lr": args.decoder_lr,
            "encoder_lr": args.encoder_lr,
        },
        "loss": {
            "perceptual_weight": args.perceptual_weight,
            "ssim_weight": args.ssim_weight,
            "chroma_alpha": args.chroma_alpha,
        },
    }

    for section, values in overrides.items():

        for key, value in values.items():

            if value is not None:
                config[section][key] = value

    if args.no_amp:
        config["training"]["mixed_precision"] = False

    return config


def resolve_device(name):

    if name == "auto":

        return torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    if name == "cuda" and not torch.cuda.is_available():

        raise RuntimeError("CUDA is unavailable.")

    return torch.device(name)


def save_json(data, path):

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(data, file, indent=2)


def save_history(history, path):

    if not history:
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys()),
        )

        writer.writeheader()
        writer.writerows(history)


def save_checkpoint(state, path):

    path = Path(path)

    temporary = path.with_suffix(".tmp")

    torch.save(state, temporary)

    temporary.replace(path)


def flatten_config(config, prefix=""):

    result = {}

    for key, value in config.items():

        name = (
            f"{prefix}.{key}"
            if prefix else str(key)
        )

        if isinstance(value, dict):

            result.update(
                flatten_config(value, name)
            )

        else:

            result[name] = value

    return result


def main():

    args = parse_args()

    if args.resume and args.init_checkpoint:

        raise ValueError(
            "Use --resume or --init-checkpoint, not both."
        )

    config = load_config(args)

    data_cfg = config["data"]
    train_cfg = config["training"]
    loss_cfg = config["loss"]

    seed = config["seed"]

    set_seed(seed)

    device = resolve_device(args.device)

    use_amp = (
        train_cfg["mixed_precision"]
        and device.type == "cuda"
    )

    checkpoint_dir = (
        Path(config["output"]["checkpoint_dir"])
        / args.run_name
    )

    results_dir = (
        Path(config["output"]["results_dir"])
        / args.run_name
    )

    if (
        (checkpoint_dir / "latest_model.pt").exists()
        and not args.resume
    ):
        raise FileExistsError(
            "Run already exists. Choose another run name "
            "or use --resume."
        )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_json(
        config,
        results_dir / "resolved_config.json",
    )

    print("Device:", device)
    print("Mixed precision:", use_amp)
    print("Run name:", args.run_name)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    train_loader, val_loader, test_loader = (
        create_colorization_dataloaders(
            image_size=data_cfg["image_size"],
            batch_size=data_cfg["batch_size"],
            num_workers=data_cfg["num_workers"],
            seed=seed,
            train_augmentation=data_cfg[
                "train_augmentation"
            ],
            pin_memory=device.type == "cuda",
            persistent_workers=(
                data_cfg["num_workers"] > 0
            ),
        )
    )

    print("\nDataset sizes:")

    print("Train:", len(train_loader.dataset))
    print("Validation:", len(val_loader.dataset))
    print("Test:", len(test_loader.dataset))

    model = ResNet18UNet(
        checkpoint_path=config["model"][
            "encoder_checkpoint"
        ],
        freeze_encoder=True,
    ).to(device)

    if args.init_checkpoint:

        initial = torch.load(
            args.init_checkpoint,
            map_location="cpu",
            weights_only=True,
        )

        model.load_state_dict(
            initial["model_state_dict"],
            strict=True,
        )

        print(
            "Initialized colorization weights:",
            args.init_checkpoint,
        )

    criterion = ColorizationLoss(
        **loss_cfg
    ).to(device)

    optimizer = create_optimizer(
        model,
        decoder_lr=train_cfg["decoder_lr"],
        encoder_lr=train_cfg["encoder_lr"],
        weight_decay=train_cfg["weight_decay"],
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=config["scheduler"]["factor"],
            patience=config["scheduler"]["patience"],
            min_lr=config["scheduler"]["min_lr"],
        )
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )

    start_epoch = 1
    best_psnr = float("-inf")
    best_epoch = 0
    bad_epochs = 0
    previous_stage = None
    history = []
    mlflow_run_id = None

    if args.resume:

        checkpoint = torch.load(
            args.resume,
            map_location="cpu",
            weights_only=True,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1

        best_psnr = checkpoint["best_psnr"]
        best_epoch = checkpoint["best_epoch"]
        bad_epochs = checkpoint["bad_epochs"]

        previous_stage = checkpoint["encoder_stage"]
        history = checkpoint["history"]

        mlflow_run_id = checkpoint.get(
            "mlflow_run_id"
        )

        print("Resuming from epoch:", start_epoch)

    # Required by newer MLflow versions when using
    # the legacy local file-based tracking store.
    os.environ.setdefault(
        "MLFLOW_ALLOW_FILE_STORE",
        "true",
    )

    mlflow.set_tracking_uri(
        config["tracking"]["tracking_uri"]
    )

    mlflow.set_experiment(
        config["tracking"]["experiment_name"]
    )

    with mlflow.start_run(
        run_name=args.run_name,
        run_id=mlflow_run_id,
    ) as active_run:

        if not args.resume:

            mlflow.log_params(
                flatten_config(config)
            )

            mlflow.log_param(
                "max_train_batches",
                args.max_train_batches,
            )

            mlflow.log_param(
                "max_val_batches",
                args.max_val_batches,
            )

            mlflow.log_param(
                "init_checkpoint",
                args.init_checkpoint,
            )

        mlflow.log_artifact(
            str(results_dir / "resolved_config.json")
        )

        print("\nEvaluating grayscale baseline...")

        baseline = evaluate_grayscale_baseline(
            val_loader,
            device,
            max_batches=args.max_val_batches,
        )

        save_json(
            baseline,
            results_dir / "grayscale_baseline.json",
        )

        mlflow.log_metrics({
            f"baseline_{key}": value
            for key, value in baseline.items()
        })

        print("Grayscale baseline:", baseline)

        visualization_batch = create_diverse_visualization_batch(
            val_loader.dataset,
            num_samples=12,
            seed=seed,
        )

        for epoch in range(
            start_epoch,
            train_cfg["epochs"] + 1,
        ):

            started = time.perf_counter()

            stage = get_encoder_stage(
                epoch,
                train_cfg["mode"],
                train_cfg["progressive_stages"],
            )

            model.set_encoder_stage(stage)

            if stage != previous_stage:

                bad_epochs = 0
                previous_stage = stage

                # Give the newly unfrozen stage
                # time to adapt before LR reduction.
                scheduler.num_bad_epochs = 0

            trainable = sum(
                p.numel()
                for p in model.parameters()
                if p.requires_grad
            )

            print(
                f"\nEpoch {epoch}/{train_cfg['epochs']}"
                f" | Stage {stage}"
                f" | Trainable: {trainable:,}"
            )

            train_metrics = run_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                device=device,
                optimizer=optimizer,
                scaler=scaler,
                mixed_precision=use_amp,
                gradient_clip=train_cfg["gradient_clip"],
                max_batches=args.max_train_batches,
                compute_metrics=False,
            )

            val_metrics = run_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                mixed_precision=use_amp,
                max_batches=args.max_val_batches,
                compute_metrics=True,
            )

            val_psnr = val_metrics["psnr"]

            scheduler.step(val_psnr)

            elapsed = time.perf_counter() - started

            row = {
                "epoch": epoch,
                "encoder_stage": stage,
                "trainable_parameters": trainable,
                "encoder_lr": optimizer.param_groups[0]["lr"],
                "decoder_lr": optimizer.param_groups[1]["lr"],
                "epoch_seconds": elapsed,
            }

            row.update({
                f"train_{key}": value
                for key, value in train_metrics.items()
            })

            row.update({
                f"val_{key}": value
                for key, value in val_metrics.items()
            })

            history.append(row)

            save_history(
                history,
                results_dir / "history.csv",
            )

            mlflow.log_metrics(
                {
                    key: value
                    for key, value in row.items()
                    if key != "epoch"
                },
                step=epoch,
            )

            print(
                f"Train loss: {train_metrics['loss_total']:.5f}"
                f" | Val loss: {val_metrics['loss_total']:.5f}"
                f" | PSNR: {val_psnr:.3f} dB"
                f" | SSIM: {val_metrics['ssim']:.4f}"
                f" | MAE: {val_metrics['mae']:.5f}"
                f" | Chroma MAE: {val_metrics['chroma_mae']:.4f}"
                f" | Chroma ratio: {val_metrics['chroma_ratio']:.4f}"
                f" | Time: {elapsed:.1f}s"
            )

            improved = val_psnr > best_psnr

            significant_improvement = (
                val_psnr >
                best_psnr + train_cfg["min_delta"]
            )

            if significant_improvement:
                bad_epochs = 0
            else:
                bad_epochs += 1

            if improved:

                best_psnr = val_psnr
                best_epoch = epoch

            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "encoder_stage": stage,
                "best_psnr": best_psnr,
                "best_epoch": best_epoch,
                "bad_epochs": bad_epochs,
                "val_metrics": val_metrics,
                "config": config,
                "history": history,
                "mlflow_run_id": active_run.info.run_id,
            }

            save_checkpoint(
                state,
                checkpoint_dir / "latest_model.pt",
            )

            if improved:

                save_checkpoint(
                    state,
                    checkpoint_dir / "best_model.pt",
                )

                save_json(
                    {
                        "epoch": best_epoch,
                        **val_metrics,
                    },
                    results_dir / "best_metrics.json",
                )

                visualize_predictions(
                    model=model,
                    batch=visualization_batch,
                    device=device,
                    output_path=(
                        results_dir / "best_predictions.png"
                    ),
                    num_samples=12,
                )

                print("New best model saved.")

            print(
                f"Best PSNR: {best_psnr:.3f}"
                f" | Best epoch: {best_epoch}"
                f" | Patience: {bad_epochs}/{train_cfg['patience']}"
            )

            final_stage_reached = (
                train_cfg["mode"] != "progressive"
                or stage == max(
                    train_cfg["progressive_stages"].values()
                )
            )

            if (
                bad_epochs >= train_cfg["patience"]
                and final_stage_reached
            ):

                print("Early stopping triggered.")
                break

        summary = {
            "run_name": args.run_name,
            "best_epoch": best_epoch,
            "best_val_psnr": best_psnr,
            "completed_epochs": len(history),
            "mode": train_cfg["mode"],
            "smoke_test": (
                args.max_train_batches is not None
                or args.max_val_batches is not None
            ),
        }

        save_json(
            summary,
            results_dir / "summary.json",
        )

        mlflow.log_metrics({
            "best_val_psnr": best_psnr,
            "best_epoch": best_epoch,
        })

        mlflow.log_artifacts(
            str(results_dir)
        )

        print("\nTraining completed.")
        print(json.dumps(summary, indent=2))
        print("Checkpoints:", checkpoint_dir)
        print("Results:", results_dir)


if __name__ == "__main__":
    main()