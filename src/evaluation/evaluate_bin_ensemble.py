"""EXP-08B: Weighted and unweighted color-bin ensemble."""

import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from torch.utils.data import DataLoader
from torchvision.utils import save_image

from src.models.colorization_bins import ResNet18ColorBinUNet
from src.data.color_space import normalized_lab_to_rgb

from src.evaluation.colorization_metrics import (
    compute_colorization_metrics,
)

from src.evaluation.tune_color_bins import (
    validation_data,
    rank,
)

from src.evaluation.evaluate_colorization_ensemble import (
    load_model,
)


BETAS = [
    0.00, 0.025, 0.05, 0.075,
    0.10, 0.125, 0.15, 0.175,
    0.20, 0.25, 0.30, 0.40,
    0.50, 1.00,
]


def blend_bins(unweighted_ab, weighted_ab, beta):

    if not 0 <= beta <= 1:
        raise ValueError("Beta must be between 0 and 1.")

    if unweighted_ab.shape != weighted_ab.shape:
        raise ValueError("Prediction shapes must match.")

    return (
        (1.0 - beta) * unweighted_ab
        + beta * weighted_ab
    )


@torch.inference_mode()
def predict_bins(model, x, temperature, output_size):

    if temperature <= 0:
        raise ValueError("Temperature must be positive.")

    logits = model(x)

    return model.color_bins.decode(
        logits.float(),
        temperature=temperature,
        output_size=output_size,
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

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    betas = [row["beta"] for row in rows]

    for ax, metric in zip(axes.flat, metrics):

        values = [row[metric] for row in rows]

        ax.plot(
            betas,
            values,
            marker="o",
            linewidth=2,
            color="#2563EB",
        )

        ax.axhline(
            values[0],
            linestyle="--",
            color="gray",
            label="EXP-08 baseline",
        )

        if metric == "chroma_ratio":
            ax.axhline(
                1.0,
                color="green",
                linestyle=":",
                label="Target ratio",
            )

        ax.set_xlabel("Weighted model contribution")
        ax.set_title(metric.replace("_", " ").upper())
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("EXP-08B Color-Bin Ensemble")

    plt.tight_layout()

    plt.savefig(
        output_dir / "ensemble_curves.png",
        dpi=150,
    )

    plt.close(fig)


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--unweighted",
        type=Path,
        default=Path(
            "checkpoints/colorization_bins/"
            "COL_EXP_07A_bins_unweighted/best_delta_e.pt"
        ),
    )

    parser.add_argument(
        "--weighted",
        type=Path,
        default=Path(
            "checkpoints/colorization_bins/"
            "COL_EXP_07B_bins_weighted/best_delta_e.pt"
        ),
    )

    parser.add_argument("--temp-a", type=float, default=0.75)
    parser.add_argument("--temp-b", type=float, default=0.75)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit", type=int)

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
    )

    parser.add_argument("--no-mlflow", action="store_true")

    args = parser.parse_args()

    if args.limit is not None and not 1 <= args.limit <= 598:
        parser.error("Invalid validation limit.")

    if args.temp_a <= 0 or args.temp_b <= 0:
        parser.error("Temperatures must be positive.")

    if args.limit is None:
        if args.unweighted.resolve() == args.weighted.resolve():
            parser.error("Full evaluation requires distinct models.")

        for path, expected in [
            (args.unweighted, False),
            (args.weighted, True),
        ]:
            state = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )

            if state["config"]["loss"]["rebalancing"] != expected:
                raise ValueError(
                    f"Unexpected rebalancing configuration: {path}"
                )

            del state

    output_dir = (
        Path("outputs/colorization_bin_ensemble")
        / datetime.now().strftime("EXP_08B_%Y%m%d_%H%M%S_%f")
    )

    output_dir.mkdir(parents=True)

    model_a, epoch_a, size_a = load_model(
        ResNet18ColorBinUNet,
        args.unweighted,
        args.device,
    )

    model_b, epoch_b, size_b = load_model(
        ResNet18ColorBinUNet,
        args.weighted,
        args.device,
    )

    if size_a != size_b:
        raise ValueError("Model resolutions must match.")

    print("Unweighted epoch:", epoch_a)
    print("Weighted epoch:", epoch_b)
    print("Temperature A:", args.temp_a)
    print("Temperature B:", args.temp_b)
    print("Resolution:", size_a)
    print("Combinations:", len(BETAS))

    dataset = validation_data(size_a, args.limit)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=args.device == "cuda",
    )

    totals = {beta: {} for beta in BETAS}

    pictures = []
    count = 0

    example_ids = set(
        range(0, len(dataset), max(1, len(dataset) // 10))
    )

    visual_betas = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]

    for batch in loader:

        x = batch["encoder_input"].to(args.device)
        light = batch["l"].to(args.device)
        target = batch["rgb"].to(args.device)

        # Only two model forward passes per batch.
        ab_a = predict_bins(
            model_a,
            x,
            args.temp_a,
            light.shape[-2:],
        )

        ab_b = predict_bins(
            model_b,
            x,
            args.temp_b,
            light.shape[-2:],
        )

        indices = [
            i for i in range(len(x))
            if count + i in example_ids
        ]

        columns = []

        if indices:

            gray = normalized_lab_to_rgb(
                light[indices],
                torch.zeros_like(ab_a[indices]),
            )

            columns.append(gray)

        for beta in BETAS:

            combined_ab = blend_bins(
                ab_a,
                ab_b,
                beta,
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

                totals[beta][key] = (
                    totals[beta].get(key, 0.0)
                    + values.double().sum()
                )

            if indices and beta in visual_betas:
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

    for beta in BETAS:

        row = {
            "beta": beta,
            "unweighted_weight": 1 - beta,
            "weighted_weight": beta,
        }

        for key, total in totals[beta].items():
            row[key] = total.item() / count

        rows.append(row)

    baseline = rows[0]

    for row in rows:

        row["delta_e_gain"] = (
            baseline["delta_e"] - row["delta_e"]
        )

        row["psnr_gain"] = (
            row["psnr"] - baseline["psnr"]
        )

    best = None if args.limit else min(rows, key=rank)

    report = {
        "experiment": "EXP-08B",
        "unweighted_checkpoint": str(args.unweighted),
        "weighted_checkpoint": str(args.weighted),
        "epoch_a": epoch_a,
        "epoch_b": epoch_b,
        "temperature_a": args.temp_a,
        "temperature_b": args.temp_b,
        "samples": count,
        "image_size": size_a,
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
        nrow=len(visual_betas) + 2,
        padding=4,
        pad_value=1,
    )

    print("\nEXP-08B RESULTS")

    for row in rows:

        print(
            f"Beta={row['beta']:.3f} | "
            f"PSNR={row['psnr']:.4f} | "
            f"Delta E={row['delta_e']:.4f} | "
            f"SSIM={row['ssim']:.5f} | "
            f"Chroma ratio={row['chroma_ratio']:.4f}"
        )

    print("\nRecommended configuration:")
    print(json.dumps(best, indent=4))

    print("\nResults saved to:", output_dir)

    if not args.no_mlflow:

        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

        import mlflow

        mlflow.set_tracking_uri("file:./mlruns")
        mlflow.set_experiment("CUB_Color_Bin_Ensemble")

        with mlflow.start_run(run_name="EXP_08B"):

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