"""CLI for training probabilistic LAB colorization models."""

import argparse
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

from src.models.colorization_bins import (
    ResNet18ColorBinUNet,
)

from src.training.color_bin_losses import (
    ColorBinLoss,
)

from src.training.color_bin_training import (
    run_color_bin_epoch,
)

from src.training.colorization_training import (
    create_optimizer,
    get_encoder_stage,
    evaluate_grayscale_baseline,
)

from src.visualization.colorization_plots import (
    create_diverse_visualization_batch,
    visualize_color_bin_predictions,
)


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/colorization_bins.yaml",
    )

    parser.add_argument(
        "--run-name",
        required=True,
    )

    parser.add_argument(
        "--mode",
        choices=["frozen", "progressive", "finetune"],
    )

    parser.add_argument("--epochs", type=int)

    parser.add_argument("--batch-size", type=int)

    parser.add_argument("--image-size", type=int)

    parser.add_argument("--num-workers", type=int)

    parser.add_argument("--decoder-lr", type=float)

    parser.add_argument("--encoder-lr", type=float)

    parser.add_argument("--temperature", type=float)

    parser.add_argument("--encoder-checkpoint")

    parser.add_argument("--weights-path")

    parser.add_argument(
        "--rebalancing",
        choices=["on", "off"],
    )

    parser.add_argument("--init-checkpoint")

    parser.add_argument("--resume")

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


def load_config(args):

    with open(
        args.config,
        encoding="utf-8",
    ) as f:
        config = yaml.safe_load(f)

    overrides = [
        ("training", "mode", args.mode),
        ("training", "epochs", args.epochs),
        ("training", "decoder_lr", args.decoder_lr),
        ("training", "encoder_lr", args.encoder_lr),
        ("data", "batch_size", args.batch_size),
        ("data", "image_size", args.image_size),
        ("data", "num_workers", args.num_workers),
        ("model", "temperature", args.temperature),
        (
            "model",
            "encoder_checkpoint",
            args.encoder_checkpoint,
        ),
        ("loss", "weights_path", args.weights_path),
    ]

    for section, key, value in overrides:

        if value is not None:
            config[section][key] = value

    if args.rebalancing is not None:

        config["loss"]["rebalancing"] = (
            args.rebalancing == "on"
        )

    if args.no_amp:
        config["training"]["mixed_precision"] = False

    if args.resume and args.init_checkpoint:
        raise ValueError(
            "Cannot use --resume and --init-checkpoint together."
        )

    return config


def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name):

    if name == "auto":

        return torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    return torch.device(name)


def atomic_save(state, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(".tmp")

    torch.save(state, temporary_path)

    os.replace(temporary_path, path)


def save_json(data, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            allow_nan=False,
        )


def validate_color_prior(config, smoke_run=False):
    """Check that rebalancing weights match training resolution."""

    if not config["loss"]["rebalancing"]:
        return

    weights_path = Path(
        config["loss"]["weights_path"]
    )

    summary_path = (
        weights_path.parent / "summary.json"
    )

    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)

    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)

    with open(
        summary_path,
        encoding="utf-8",
    ) as f:

        summary = json.load(f)

    image_size = config["data"]["image_size"]

    prediction_size = (image_size + 3) // 4

    if not smoke_run:

        if summary.get("image_size") != image_size:
            raise ValueError(
                "Color prior image size does not match training."
            )

        if summary.get("prediction_size") != prediction_size:
            raise ValueError(
                "Color prior prediction size does not match training."
            )

        if summary.get("processed_images") != 5393:
            raise ValueError(
                "Expected the complete 5393-image training prior."
            )

    weights = np.load(
        weights_path,
        allow_pickle=False,
    )

    if weights.shape != (313,):
        raise ValueError(
            "Expected 313 rebalancing weights."
        )

    print(
        "Color weights:",
        f"min={weights.min():.4f}",
        f"max={weights.max():.4f}",
    )


def main():

    args = parse_args()

    config = load_config(args)

    set_seed(config["seed"])

    device = resolve_device(args.device)

    training = config["training"]
    data = config["data"]
    loss_config = config["loss"]

    smoke_run = (
        args.max_train_batches is not None
        or args.max_val_batches is not None
    )

    validate_color_prior(
        config,
        smoke_run=smoke_run,
    )

    checkpoint_dir = (
        Path(config["output"]["checkpoint_dir"])
        / args.run_name
    )

    results_dir = (
        Path(config["output"]["results_dir"])
        / args.run_name
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    latest_path = checkpoint_dir / "latest.pt"

    if latest_path.exists() and not args.resume:

        raise FileExistsError(
            "Run already exists. Use --resume "
            "or choose a new run name."
        )

    print("Device:", device)

    print(
        "Rare-color rebalancing:",
        loss_config["rebalancing"],
    )

    print(
        "Temperature:",
        config["model"]["temperature"],
    )

    train_loader, val_loader, _ = (
        create_colorization_dataloaders(
            image_size=data["image_size"],
            batch_size=data["batch_size"],
            num_workers=data["num_workers"],
            seed=config["seed"],
            train_augmentation=data["train_augmentation"],
            pin_memory=device.type == "cuda",
            persistent_workers=data["num_workers"] > 0,
        )
    )

    model = ResNet18ColorBinUNet(
        checkpoint_path=config["model"]["encoder_checkpoint"],
        freeze_encoder=True,
    ).to(device)

    if args.init_checkpoint:

        checkpoint = torch.load(
            args.init_checkpoint,
            map_location="cpu",
            weights_only=True,
        )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

    criterion = ColorBinLoss(
        weights_path=(
            loss_config["weights_path"]
            if loss_config["rebalancing"]
            else None
        ),
    ).to(device)

    optimizer = create_optimizer(
        model,
        decoder_lr=training["decoder_lr"],
        encoder_lr=training["encoder_lr"],
        weight_decay=training["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config["scheduler"]["factor"],
        patience=config["scheduler"]["patience"],
        min_lr=config["scheduler"]["min_lr"],
    )

    use_amp = (
        training["mixed_precision"]
        and device.type == "cuda"
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )

    history = []

    best_metrics = {
        "psnr": float("-inf"),
        "delta_e": float("inf"),
        "chroma_mae": float("inf"),
    }

    best_epochs = {}

    best_early_stop = float("inf")

    bad_epochs = 0

    start_epoch = 1

    previous_stage = None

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

        history = checkpoint["history"]

        best_metrics = checkpoint["best_metrics"]

        best_epochs = checkpoint["best_epochs"]

        best_early_stop = checkpoint["best_early_stop"]

        bad_epochs = checkpoint["bad_epochs"]

        previous_stage = checkpoint["encoder_stage"]

        mlflow_run_id = checkpoint["mlflow_run_id"]

        start_epoch = checkpoint["epoch"] + 1

    if start_epoch > training["epochs"]:

        raise ValueError(
            "Configured epochs must exceed "
            "the last completed epoch."
        )

    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

    mlflow.set_tracking_uri(
        config["tracking"]["tracking_uri"]
    )

    mlflow.set_experiment(
        config["tracking"]["experiment_name"]
    )

    if mlflow_run_id:

        active_run = mlflow.start_run(
            run_id=mlflow_run_id
        )

    else:

        active_run = mlflow.start_run(
            run_name=args.run_name
        )

    with active_run as run:

        mlflow_run_id = run.info.run_id

        if not args.resume:

            for section, values in config.items():

                if isinstance(values, dict):

                    for key, value in values.items():

                        mlflow.log_param(
                            f"{section}.{key}",
                            str(value),
                        )

                else:

                    mlflow.log_param(
                        section,
                        values,
                    )

            mlflow.log_param(
                "smoke_run",
                smoke_run,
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
                "device",
                str(device),
            )

            mlflow.log_param(
                "num_color_bins",
                model.color_bins.num_bins,
            )

            baseline = evaluate_grayscale_baseline(
                val_loader,
                device,
                max_batches=args.max_val_batches,
            )

            mlflow.log_metrics({
                f"baseline_{key}": float(value)
                for key, value in baseline.items()
            })

            save_json(
                baseline,
                results_dir / "grayscale_baseline.json",
            )

        visual_batch = create_diverse_visualization_batch(
            val_loader.dataset,
            num_samples=12,
            seed=config["seed"],
        )

        for epoch in range(
            start_epoch,
            training["epochs"] + 1,
        ):

            started = time.time()

            stage = get_encoder_stage(
                epoch,
                training["mode"],
                training["progressive_stages"],
            )

            model.set_encoder_stage(stage)

            if stage != previous_stage:

                bad_epochs = 0

                scheduler.num_bad_epochs = 0

                previous_stage = stage

            train_metrics = run_color_bin_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                device=device,
                optimizer=optimizer,
                scaler=scaler,
                mixed_precision=use_amp,
                gradient_clip=training["gradient_clip"],
                temperature=config["model"]["temperature"],
                max_batches=args.max_train_batches,
                compute_metrics=False,
            )

            val_metrics = run_color_bin_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                mixed_precision=use_amp,
                temperature=config["model"]["temperature"],
                max_batches=args.max_val_batches,
                compute_metrics=True,
            )

            delta_e = val_metrics["delta_e"]

            scheduler.step(delta_e)

            improved = []

            for metric in best_metrics:

                current = val_metrics[metric]

                is_better = (
                    current > best_metrics[metric]
                    if metric == "psnr"
                    else current < best_metrics[metric]
                )

                if is_better:

                    best_metrics[metric] = current

                    best_epochs[metric] = epoch

                    improved.append(metric)

            if (
                delta_e
                < best_early_stop - training["min_delta"]
            ):

                best_early_stop = delta_e

                bad_epochs = 0

            else:

                bad_epochs += 1

            elapsed = time.time() - started

            trainable_params = sum(
                p.numel()
                for p in model.parameters()
                if p.requires_grad
            )

            logged_metrics = {
                **{
                    f"train_{key}": value
                    for key, value in train_metrics.items()
                },
                **{
                    f"val_{key}": value
                    for key, value in val_metrics.items()
                },
                "encoder_stage": stage,
                "trainable_parameters": trainable_params,
                "encoder_lr": optimizer.param_groups[0]["lr"],
                "decoder_lr": optimizer.param_groups[1]["lr"],
                "epoch_seconds": elapsed,
            }

            mlflow.log_metrics(
                logged_metrics,
                step=epoch,
            )

            history.append({
                "epoch": epoch,
                **logged_metrics,
            })

            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "encoder_stage": stage,
                "best_metrics": best_metrics,
                "best_epochs": best_epochs,
                "best_early_stop": best_early_stop,
                "bad_epochs": bad_epochs,
                "val_metrics": val_metrics,
                "config": config,
                "history": history,
                "mlflow_run_id": mlflow_run_id,
            }

            for metric in improved:

                atomic_save(
                    state,
                    checkpoint_dir / f"best_{metric}.pt",
                )

            if "delta_e" in improved:

                visualize_color_bin_predictions(
                    model,
                    visual_batch,
                    device,
                    results_dir / "best_predictions.png",
                    temperature=config["model"]["temperature"],
                    num_samples=12,
                )

            atomic_save(
                state,
                latest_path,
            )

            save_json(
                history,
                results_dir / "history.json",
            )

            print(
                f"Epoch {epoch:02d}/{training['epochs']} | "
                f"Train CE: {train_metrics['loss_total']:.4f} | "
                f"Val CE: {val_metrics['loss_total']:.4f} | "
                f"PSNR: {val_metrics['psnr']:.4f} | "
                f"Delta E: {delta_e:.4f} | "
                f"Chroma MAE: {val_metrics['chroma_mae']:.4f} | "
                f"Patience: {bad_epochs}/{training['patience']} | "
                f"Time: {elapsed:.1f}s"
            )

            final_stage_epoch = max(
                int(key)
                for key in training["progressive_stages"]
            )

            allow_early_stop = (
                training["mode"] != "progressive"
                or epoch >= final_stage_epoch
            )

            if (
                allow_early_stop
                and bad_epochs >= training["patience"]
            ):

                print("Early stopping triggered.")

                break

        summary = {
            "run_name": args.run_name,
            "smoke_run": smoke_run,
            "epochs_completed": history[-1]["epoch"],
            "best_metrics": best_metrics,
            "best_epochs": best_epochs,
            "primary_metric": "delta_e",
            "config": config,
            "mlflow_run_id": mlflow_run_id,
        }

        save_json(
            summary,
            results_dir / "summary.json",
        )

        mlflow.log_artifacts(
            str(results_dir),
            artifact_path="results",
        )

        print(
            json.dumps(
                summary,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()