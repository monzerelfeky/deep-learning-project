"""Validation of regression and color-bin colorization ensembles."""

import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision.utils import save_image

from src.models.colorization import ResNet18UNet
from src.models.colorization_bins import ResNet18ColorBinUNet
from src.models.transfer import ResNet18Encoder

from src.data.color_space import normalized_lab_to_rgb

from src.evaluation.colorization_metrics import (
    compute_colorization_metrics,
)

from src.evaluation.tune_color_bins import (
    validation_data,
    rank,
)


def blend_ab(regression_ab, bins_ab, alpha):
    """Combine normalized AB predictions."""

    if not 0 <= alpha <= 1:
        raise ValueError("Alpha must be between zero and one.")

    if regression_ab.shape != bins_ab.shape:
        raise ValueError("AB predictions must have matching shapes.")

    return alpha * regression_ab + (1 - alpha) * bins_ab


def load_model(model_class, checkpoint_path, device):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    encoder = ResNet18Encoder(
        pretrained=False,
        freeze_backbone=False,
    )

    model = model_class(encoder=encoder)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device).eval()

    return (
        model,
        checkpoint["epoch"],
        checkpoint["config"]["data"]["image_size"],
    )


def plot_results(rows, output_dir):

    metrics = [
        "psnr",
        "delta_e",
        "ssim",
        "mae",
        "chroma_mae",
        "chroma_ratio",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    alphas = [row["alpha"] for row in rows]

    for ax, metric in zip(axes.flat, metrics):

        values = [row[metric] for row in rows]

        ax.plot(
            alphas,
            values,
            marker="o",
            linewidth=2,
        )

        ax.set_title(metric.replace("_", " ").upper())
        ax.set_xlabel("Regression weight")
        ax.set_xticks(alphas)
        ax.grid(alpha=0.3)

    fig.suptitle("EXP-10 Hybrid Colorization Ensemble")

    plt.tight_layout()
    plt.savefig(output_dir / "ensemble_metrics.png", dpi=150)
    plt.close(fig)


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--regression-checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--bins-checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument("--temperature", type=float, default=0.38)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-mlflow", action="store_true")

    args = parser.parse_args()

    if args.temperature <= 0:
        parser.error("Temperature must be positive.")

    if args.limit is not None and not 1 <= args.limit <= 598:
        parser.error("Limit must be between 1 and 598.")

    device = args.device

    output_dir = (
        Path("outputs/colorization_ensemble")
        / datetime.now().strftime("EXP_10_%Y%m%d_%H%M%S_%f")
    )

    output_dir.mkdir(parents=True)

    regression, reg_epoch, reg_size = load_model(
        ResNet18UNet,
        args.regression_checkpoint,
        device,
    )

    bins, bin_epoch, bin_size = load_model(
        ResNet18ColorBinUNet,
        args.bins_checkpoint,
        device,
    )

    if reg_size != bin_size and args.limit is None:
        raise ValueError("Full evaluation requires matching resolutions.")

    image_size = reg_size

    print("Regression epoch:", reg_epoch)
    print("Color-bin epoch:", bin_epoch)
    print("Temperature:", args.temperature)
    print("Resolution:", image_size)

    dataset = validation_data(image_size, args.limit)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
    )

    alphas = [i / 10 for i in range(11)]

    totals = {alpha: {} for alpha in alphas}

    pictures = []
    count = 0

    sample_ids = set(
        range(0, len(dataset), max(1, len(dataset) // 10))
    )

    for batch in loader:

        x = batch["encoder_input"].to(device)
        light = batch["l"].to(device)
        target = batch["rgb"].to(device)

        # One forward pass per model.
        regression_ab = regression(x)
        logits = bins(x)

        bins_ab = bins.color_bins.decode(
            logits.float(),
            temperature=args.temperature,
            output_size=light.shape[-2:],
        )

        indices = [
            i for i in range(len(x))
            if count + i in sample_ids
        ]

        columns = []

        if indices:
            gray = normalized_lab_to_rgb(
                light[indices],
                torch.zeros_like(regression_ab[indices]),
            )

            columns.append(gray)

        for alpha in alphas:

            combined_ab = blend_ab(
                regression_ab,
                bins_ab,
                alpha,
            )

            prediction = normalized_lab_to_rgb(
                light,
                combined_ab,
            )

            metrics = compute_colorization_metrics(
                prediction,
                target,
            )

            for key, values in metrics.items():

                totals[alpha][key] = (
                    totals[alpha].get(key, 0.0)
                    + values.double().sum()
                )

            if indices and alpha in (0.0, 0.3, 0.5, 0.7, 1.0):
                columns.append(prediction[indices])

        if indices:

            columns.append(target[indices])

            pictures.append(
                torch.stack(columns, dim=1).cpu()
            )

        count += len(x)

        print(
            f"Evaluated {count}/{len(dataset)}",
            flush=True,
        )

    if count != len(dataset) or count == 0:
        raise RuntimeError("Incomplete evaluation.")

    rows = []

    for alpha in alphas:

        row = {
            "alpha": alpha,
            "bins_weight": 1 - alpha,
        }

        for key, total in totals[alpha].items():
            row[key] = total.item() / count

        rows.append(row)

    best = None if args.limit else min(rows, key=rank)

    report = {
        "experiment": "EXP-10",
        "regression_checkpoint": str(args.regression_checkpoint),
        "bins_checkpoint": str(args.bins_checkpoint),
        "regression_epoch": reg_epoch,
        "bins_epoch": bin_epoch,
        "temperature": args.temperature,
        "samples": count,
        "split": "validation",
        "smoke_test": args.limit is not None,
        "results": rows,
        "recommended": best,
    }

    with open(output_dir / "results.json", "w") as f:
        json.dump(report, f, indent=4, allow_nan=False)

    with open(
        output_dir / "metrics.csv",
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    plot_results(rows, output_dir)

    save_image(
        torch.cat(pictures).flatten(0, 1),
        output_dir / "comparison.png",
        nrow=7,
        padding=4,
        pad_value=1,
    )

    print("\nEnsemble comparison")

    for row in rows:
        print(
            f"Alpha={row['alpha']:.1f} | "
            f"PSNR={row['psnr']:.4f} | "
            f"Delta E={row['delta_e']:.4f} | "
            f"SSIM={row['ssim']:.5f}"
        )

    print("\nRecommended:", best)
    print("Saved to:", output_dir)

    if not args.no_mlflow:

        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

        import mlflow

        mlflow.set_tracking_uri("file:./mlruns")
        mlflow.set_experiment("CUB_Colorization_Ensemble")

        with mlflow.start_run(run_name="EXP_10_ensemble"):

            mlflow.log_params({
                key: value
                for key, value in report.items()
                if key not in ("results", "recommended")
            })

            for step, row in enumerate(rows):
                mlflow.log_metrics(row, step=step)

            mlflow.log_artifacts(str(output_dir))


if __name__ == "__main__":
    main()