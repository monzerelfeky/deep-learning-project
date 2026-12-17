"""Estimate LAB color frequencies using training images only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from tqdm import tqdm

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.data.color_bins import LABColorBins

from src.data.color_rebalancing import (
    compute_color_prior,
    compute_rebalancing_weights,
    accumulate_soft_counts,
)

from src.data.colorization_dataset import (
    ColorizationDataset,
)

from src.data.splitting import load_partitions

from src.data.color_space import normalized_lab_to_rgb


def save_visualizations(
    centers,
    prior,
    weights,
    output_dir,
):

    centers = centers.cpu()
    prior = prior.cpu()
    weights = weights.cpu()

    # Display representative colors at L=65.
    l = torch.full(
        (313, 1, 1, 1),
        0.65,
    )

    ab = (
        centers.reshape(313, 2, 1, 1)
        / 128.0
    )

    colors = normalized_lab_to_rgb(
        l,
        ab,
    ).reshape(313, 3).numpy()

    centers = centers.numpy()
    prior = prior.numpy()
    weights = weights.numpy()

    # Figure 1: LAB color vocabulary.
    fig, ax = plt.subplots(
        figsize=(10, 8),
    )

    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        c=colors,
        s=110,
        edgecolors="black",
        linewidths=0.3,
    )

    ax.set_xlabel("LAB A channel")
    ax.set_ylabel("LAB B channel")
    ax.set_title("313 LAB Color Bins")
    ax.set_aspect("equal")

    fig.tight_layout()

    fig.savefig(
        output_dir / "color_vocabulary.png",
        dpi=180,
    )

    plt.close(fig)

    # Figure 2: Training color frequencies.
    fig, ax = plt.subplots(
        figsize=(10, 8),
    )

    scatter = ax.scatter(
        centers[:, 0],
        centers[:, 1],
        c=np.log10(prior + 1e-12),
        s=110,
        cmap="viridis",
    )

    fig.colorbar(
        scatter,
        ax=ax,
        label="Log10 color probability",
    )

    ax.set_xlabel("LAB A channel")
    ax.set_ylabel("LAB B channel")
    ax.set_title("CUB Training Color Distribution")
    ax.set_aspect("equal")

    fig.tight_layout()

    fig.savefig(
        output_dir / "color_distribution.png",
        dpi=180,
    )

    plt.close(fig)

    # Figure 3: Rebalancing weights.
    fig, ax = plt.subplots(
        figsize=(10, 8),
    )

    scatter = ax.scatter(
        centers[:, 0],
        centers[:, 1],
        c=weights,
        s=110,
        cmap="plasma",
    )

    fig.colorbar(
        scatter,
        ax=ax,
        label="Rebalancing weight",
    )

    ax.set_xlabel("LAB A channel")
    ax.set_ylabel("LAB B channel")
    ax.set_title("Rare-Color Rebalancing Weights")
    ax.set_aspect("equal")

    fig.tight_layout()

    fig.savefig(
        output_dir / "color_weights.png",
        dpi=180,
    )

    plt.close(fig)

    # Figure 4: Most common colors.
    order = np.argsort(prior)[::-1][:20]

    fig, ax = plt.subplots(
        figsize=(13, 6),
    )

    ax.bar(
        np.arange(20),
        prior[order] * 100,
        color=colors[order],
        edgecolor="black",
    )

    ax.set_xticks(np.arange(20))

    ax.set_xticklabels(
        [
            f"({int(centers[i, 0])},"
            f"{int(centers[i, 1])})"
            for i in order
        ],
        rotation=45,
        ha="right",
    )

    ax.set_ylabel("Training color probability (%)")
    ax.set_title("20 Most Common Training Color Bins")

    fig.tight_layout()

    fig.savefig(
        output_dir / "most_common_colors.png",
        dpi=180,
    )

    plt.close(fig)


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--prediction-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--uniform-mix",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/colorization/color_prior",
    )

    args = parser.parse_args()

    device = torch.device(
        (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
        if args.device == "auto"
        else args.device
    )

    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Device: {device}")

    partitions = load_partitions(None, None)

    dataset = ColorizationDataset(
        partitions["train"],
        image_size=args.image_size,
        is_training=False,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    bins = LABColorBins().to(device)

    counts = torch.zeros(
        bins.num_bins,
        dtype=torch.float64,
        device=device,
    )

    processed_images = 0
    processed_pixels = 0

    print(f"Training images: {len(dataset)}")
    print(f"Color bins: {bins.num_bins}")

    for batch_index, batch in enumerate(
        tqdm(loader, desc="Estimating color prior")
    ):

        if (
            args.max_batches is not None
            and batch_index >= args.max_batches
        ):
            break

        ab = batch["ab"].to(device)

        ab = F.interpolate(
            ab,
            size=(
                args.prediction_size,
                args.prediction_size,
            ),
            mode="area",
        )

        indices, weights = bins.encode(ab)

        accumulate_soft_counts(
            counts,
            indices,
            weights,
        )

        processed_images += ab.shape[0]

        processed_pixels += (
            ab.shape[0]
            * ab.shape[2]
            * ab.shape[3]
        )

    if processed_images == 0:
        raise RuntimeError("No images processed.")

    prior = compute_color_prior(counts)

    rebalancing_weights = (
        compute_rebalancing_weights(
            prior,
            uniform_mix=args.uniform_mix,
        )
    )

    prior = prior.cpu()
    counts = counts.cpu()
    rebalancing_weights = (
        rebalancing_weights.cpu()
    )

    np.save(
        output_dir / "color_counts.npy",
        counts.numpy(),
    )

    np.save(
        output_dir / "color_prior.npy",
        prior.numpy(),
    )

    np.save(
        output_dir / "color_weights.npy",
        rebalancing_weights.numpy(),
    )

    top10 = prior.topk(10).indices

    centers = bins.centers.cpu()

    summary = {
        "split": "train",
        "complete_training_split": (
            processed_images == len(dataset)
        ),
        "image_size": args.image_size,
        "prediction_size": args.prediction_size,
        "processed_images": processed_images,
        "processed_pixels": processed_pixels,
        "soft_count_sum": counts.sum().item(),
        "num_bins": bins.num_bins,
        "neighbors": bins.neighbors,
        "sigma": bins.sigma,
        "uniform_mix": args.uniform_mix,
        "prior_sum": prior.sum().item(),
        "observed_bins": int(
            (counts > 0).sum().item()
        ),
        "min_weight": (
            rebalancing_weights.min().item()
        ),
        "max_weight": (
            rebalancing_weights.max().item()
        ),
        "expected_weight": (
            prior * rebalancing_weights
        ).sum().item(),
        "top10_probability": (
            prior[top10].sum().item()
        ),
        "most_common_bins": [
            {
                "index": int(i),
                "a": centers[i, 0].item(),
                "b": centers[i, 1].item(),
                "probability": prior[i].item(),
                "weight": (
                    rebalancing_weights[i].item()
                ),
            }
            for i in top10
        ],
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    save_visualizations(
        centers,
        prior,
        rebalancing_weights,
        output_dir,
    )

    print("\nColor distribution summary:")

    print(json.dumps(summary, indent=2))

    print(f"\nSaved results to: {output_dir}")


if __name__ == "__main__":
    main()