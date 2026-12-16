"""Visualization utilities for colorization datasets."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.data.color_space import normalized_lab_to_rgb


def visualize_colorization_samples(
    batch,
    output_path,
    num_samples=6,
):

    count = min(
        num_samples,
        batch["rgb"].shape[0],
    )

    fig, axes = plt.subplots(
        count,
        3,
        figsize=(10, count * 3),
        squeeze=False,
    )

    for i in range(count):

        l = batch["l"][i].detach().cpu()
        ab = batch["ab"][i].detach().cpu()
        rgb = batch["rgb"][i].detach().cpu()

        grayscale = normalized_lab_to_rgb(
            l,
            torch.zeros_like(ab),
        )

        reconstructed = normalized_lab_to_rgb(
            l,
            ab,
        )

        images = [
            grayscale,
            rgb,
            reconstructed,
        ]

        titles = [
            "Grayscale input",
            "Original RGB",
            "LAB reconstruction",
        ]

        for j, (image, title) in enumerate(
            zip(images, titles)
        ):

            axes[i, j].imshow(
                image.permute(1, 2, 0)
                .clamp(0, 1)
                .numpy()
            )

            axes[i, j].set_title(title)
            axes[i, j].axis("off")

    plt.tight_layout()

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved visualization: {output_path}")