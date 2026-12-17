"""Visualization utilities for colorization datasets."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.data.color_space import normalized_lab_to_rgb
from torch.utils.data import default_collate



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


def create_diverse_visualization_batch(
    dataset,
    num_samples=12,
    seed=42,
):
    """Select a reproducible sample of distinct bird classes."""

    generator = torch.Generator().manual_seed(seed)

    indices = torch.randperm(
        len(dataset),
        generator=generator,
    ).tolist()

    selected = []
    seen_labels = set()

    for index in indices:
        sample = dataset[index]
        label = int(sample["label"])

        if label in seen_labels:
            continue

        selected.append(sample)
        seen_labels.add(label)

        if len(selected) >= num_samples:
            break

    if not selected:
        raise RuntimeError(
            "No visualization samples selected."
        )

    return default_collate(selected)

@torch.no_grad()
def visualize_predictions(
    model,
    batch,
    device,
    output_path,
    num_samples=6,
):

    was_training = model.training
    model.eval()

    count = min(
        num_samples,
        batch["rgb"].shape[0],
    )

    l = batch["l"][:count].to(device)
    rgb = batch["rgb"][:count].cpu()

    encoder_input = (
        batch["encoder_input"][:count].to(device)
    )

    predicted_ab = model(encoder_input)

    predicted_rgb = normalized_lab_to_rgb(
        l.float(),
        predicted_ab.float(),
    ).cpu()

    grayscale = normalized_lab_to_rgb(
        l,
        torch.zeros_like(predicted_ab).float(),
    ).cpu()

    fig, axes = plt.subplots(
        count,
        3,
        figsize=(10, count * 3),
        squeeze=False,
    )

    for i in range(count):

        images = [
            grayscale[i],
            predicted_rgb[i],
            rgb[i],
        ]

        titles = [
            "Grayscale input",
            "Predicted colorization",
            "Ground truth",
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

    model.train(was_training)


@torch.no_grad()
def visualize_color_bin_predictions(
    model,
    batch,
    device,
    output_path,
    temperature=0.38,
    num_samples=12,
):
    """Visualize grayscale, color-bin prediction and target."""

    from pathlib import Path
    import matplotlib.pyplot as plt

    was_training = model.training

    model.eval()

    try:

        l = batch["l"][:num_samples].to(device)

        target_rgb = (
            batch["rgb"][:num_samples]
            .detach()
            .cpu()
        )

        predicted_rgb = model.colorize(
            l,
            temperature=temperature,
        ).detach().cpu()

        l = l.detach().cpu()

        count = l.shape[0]

        fig, axes = plt.subplots(
            count,
            3,
            figsize=(9, count * 2.7),
            squeeze=False,
        )

        for i in range(count):

            axes[i, 0].imshow(
                l[i, 0],
                cmap="gray",
                vmin=0,
                vmax=1,
            )

            axes[i, 1].imshow(
                predicted_rgb[i].permute(1, 2, 0)
            )

            axes[i, 2].imshow(
                target_rgb[i].permute(1, 2, 0)
            )

            for ax in axes[i]:
                ax.axis("off")

        axes[0, 0].set_title("Grayscale")

        axes[0, 1].set_title(
            f"Prediction (T={temperature})"
        )

        axes[0, 2].set_title("Ground truth")

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.tight_layout()

        fig.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight",
        )

        plt.close(fig)

    finally:

        model.train(was_training)    