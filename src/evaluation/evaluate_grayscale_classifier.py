"""Evaluate bird classification on RGB and grayscale inputs."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from tqdm import tqdm

from src.models.transfer import ResNet18Encoder
from src.models.classifier import BirdClassifier

from src.data.splitting import load_partitions
from src.data.colorization_dataset import ColorizationDataset

from src.data.color_space import (
    IMAGENET_MEAN,
    IMAGENET_STD,
)


DEFAULT_CHECKPOINT = (
    "checkpoints/resnet18/"
    "resnet18_enhanced_strong_regularization/"
    "best_model.pt"
)


def load_classifier(checkpoint_path, device):

    encoder = ResNet18Encoder(
        pretrained=False,
        freeze_backbone=False,
    )

    model = BirdClassifier(
        encoder=encoder,
        num_classes=200,
        dropout=0.4,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    return model


@torch.inference_mode()
def evaluate_resolution(
    model,
    dataset,
    image_size,
    batch_size,
    num_workers,
    device,
):

    val_dataset = ColorizationDataset(
        dataset,
        image_size=image_size,
        is_training=False,
    )

    loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    mean = torch.tensor(
        IMAGENET_MEAN,
        device=device,
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD,
        device=device,
    ).view(1, 3, 1, 1)

    labels = []
    predictions = {
        "rgb": [],
        "grayscale": [],
    }

    top5_correct = {
        "rgb": 0,
        "grayscale": 0,
    }

    for batch in tqdm(
        loader,
        desc=f"Evaluating {image_size}x{image_size}",
    ):

        rgb = batch["rgb"].to(device)
        gray = batch["encoder_input"].to(device)
        target = batch["label"].to(device)

        rgb_input = (rgb - mean) / std

        inputs = {
            "rgb": rgb_input,
            "grayscale": gray,
        }

        labels.extend(target.cpu().tolist())

        for mode, images in inputs.items():

            logits = model(images)

            predicted = logits.argmax(dim=1)

            predictions[mode].extend(
                predicted.cpu().tolist()
            )

            top5 = logits.topk(
                5,
                dim=1,
            ).indices

            top5_correct[mode] += (
                top5 == target.unsqueeze(1)
            ).any(dim=1).sum().item()

    results = []

    for mode in inputs:

        predicted = predictions[mode]

        correct = sum(
            p == y
            for p, y in zip(predicted, labels)
        )

        results.append({
            "input": mode,
            "image_size": image_size,
            "samples": len(labels),
            "correct": correct,
            "accuracy": correct / len(labels),
            "macro_f1": f1_score(
                labels,
                predicted,
                average="macro",
                labels=list(range(200)),
                zero_division=0,
            ),
            "top5_accuracy": (
                top5_correct[mode] / len(labels)
            ),
        })

    return results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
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
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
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

    print(f"Device: {device}")

    model = load_classifier(
        args.checkpoint,
        device,
    )

    partitions = load_partitions(None, None)

    validation = partitions["val"]

    print(
        f"Validation samples: {len(validation)}"
    )

    all_results = []

    for image_size in [256, 384]:

        results = evaluate_resolution(
            model=model,
            dataset=validation,
            image_size=image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )

        all_results.extend(results)

    output_dir = Path(
        "outputs/colorization/grayscale_classifier"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_dir / "results.json"

    output_path.write_text(
        json.dumps(all_results, indent=2),
        encoding="utf-8",
    )

    print("\nClassification results")
    print("-" * 75)

    print(
        f"{'Input':<12}"
        f"{'Resolution':<14}"
        f"{'Accuracy':<14}"
        f"{'Macro-F1':<14}"
        f"{'Top-5':<14}"
    )

    for result in all_results:

        print(
            f"{result['input']:<12}"
            f"{result['image_size']:<14}"
            f"{result['accuracy'] * 100:<13.2f}%"
            f"{result['macro_f1'] * 100:<13.2f}%"
            f"{result['top5_accuracy'] * 100:<13.2f}%"
        )

    print("\nGrayscale accuracy drop:")

    for size in [256, 384]:

        rgb = next(
            r for r in all_results
            if r["image_size"] == size
            and r["input"] == "rgb"
        )

        gray = next(
            r for r in all_results
            if r["image_size"] == size
            and r["input"] == "grayscale"
        )

        drop = (
            rgb["accuracy"] - gray["accuracy"]
        ) * 100

        print(
            f"{size}x{size}: "
            f"{drop:.2f} percentage points"
        )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()