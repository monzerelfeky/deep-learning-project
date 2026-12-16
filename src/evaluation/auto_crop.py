"""
Classify birds with an automatic crop: look, find the bird, zoom in, look again.

One full-photo ResNet18 does everything, and no human-drawn box is used.
Boxes are only read to measure how well the bird was found.

    python -m src.evaluation.auto_crop --split val
    python -m src.evaluation.auto_crop --split test   # once, with the frozen settings

Writes <split>_metrics.json and <split>_predictions.csv to outputs/auto_crop/.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.data.bounding_boxes import crop_square, load_bounding_boxes
from src.data.localization import find_bird_box
from src.data.splitting import load_partitions
from src.data.transforms import ToRGB, get_normalization, get_transforms
from src.evaluation.metrics import compute_metrics
from src.models.classifier import BirdClassifier
from src.models.transfer import ResNet18Encoder

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "auto_crop.yaml"
OUTPUT_DIR = REPO_ROOT / "outputs" / "auto_crop"
VIEWS = ("full_photo", "bird_crop", "auto_crop")


def load_settings(path=CONFIG_PATH):
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_resnet18(checkpoint_path, device="cpu"):
    """Load an enhanced ResNet18 checkpoint in eval mode. Relative paths start at the repo root."""
    path = REPO_ROOT / checkpoint_path
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = BirdClassifier(
        encoder=ResNet18Encoder(pretrained=False),
        num_classes=config["num_classes"],
        dropout=config["experiment_settings"].get("dropout", 0.0),
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    return model.to(device).eval()


def prepare_views(model, image, settings):
    """Return (full photo tensor, zoomed-in tensor, bird box) for one PIL photo."""
    size = settings["image_size"]
    image = image.convert("RGB")
    box = find_bird_box(model, image, settings["threshold"], size)
    zoom = transforms.Compose([
        ToRGB(),
        transforms.Resize((size, size), interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(*get_normalization("resnet18")),
    ])

    return (
        get_transforms("resnet18", image_size=size)(image),
        zoom(crop_square(image, box, settings["margin"])),
        box,
    )


@torch.inference_mode()
def predict_photos(model, photos, settings, batch_size=32):
    """
    Classify an iterable of PIL photos.

    Returns a dict of arrays: 'full_photo', 'bird_crop' and 'auto_crop'
    probabilities [N, classes], and 'boxes' [N, 4]. 'auto_crop' is the
    weighted average of the other two, and the method's final answer.
    """
    device = next(model.parameters()).device
    weight = settings["full_photo_weight"]
    results = {"full_photo": [], "bird_crop": [], "boxes": []}
    views = []

    def flush():
        full, zoomed, boxes = zip(*views)
        for name, batch in (("full_photo", full), ("bird_crop", zoomed)):
            logits = model(torch.stack(batch).to(device))
            results[name].append(logits.softmax(dim=1).cpu().numpy())
        results["boxes"].append(np.array(boxes))
        views.clear()

    for photo in photos:
        views.append(prepare_views(model, photo, settings))
        if len(views) == batch_size:
            flush()
    if views:
        flush()

    results = {name: np.concatenate(parts) for name, parts in results.items()}
    results["auto_crop"] = (
        weight * results["full_photo"] + (1 - weight) * results["bird_crop"]
    )
    return results


def box_iou(first, second):
    """Overlap of two (x, y, width, height) boxes: 0 = apart, 1 = identical."""
    overlap = 1.0
    for axis in (0, 1):
        start = max(first[axis], second[axis])
        end = min(first[axis] + first[axis + 2], second[axis] + second[axis + 2])
        overlap *= max(0.0, end - start)
    return overlap / (first[2] * first[3] + second[2] * second[3] - overlap)


def paired_difference(before, after, samples=10_000, seed=0):
    """
    Accuracy change in points on the same photos, with a 95% bootstrap interval.

    before and after are boolean arrays: was each photo classified correctly?
    """
    change = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([
        rng.choice(change, size=len(change)).mean() for _ in range(samples)
    ])
    low, high = np.quantile(means, [0.025, 0.975])

    return {
        "points": round(100 * float(change.mean()), 2),
        "interval_95": [round(100 * float(low), 2), round(100 * float(high), 2)],
        "photos_fixed": int((change > 0).sum()),
        "photos_broken": int((change < 0).sum()),
    }


def summarize(probabilities, labels):
    """Headline metrics for one set of probabilities."""
    metrics = compute_metrics(labels, probabilities.argmax(axis=1), probabilities.shape[1])
    top5 = np.argsort(-probabilities, axis=1)[:, :5]
    return {
        "accuracy": metrics["accuracy"],
        "top5_accuracy": float((top5 == np.asarray(labels)[:, None]).any(axis=1).mean()),
        "macro_f1": metrics["macro_f1"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
    }


def build_report(results, labels, human_boxes):
    """Metrics of each view, the paired gain of the automatic crop, and how well it found the birds."""
    correct = {
        name: results[name].argmax(axis=1) == labels for name in ("full_photo", "auto_crop")
    }
    overlaps = [box_iou(box, human) for box, human in zip(results["boxes"], human_boxes)]
    return {
        **{name: summarize(results[name], labels) for name in VIEWS},
        "auto_crop_vs_full_photo": paired_difference(correct["full_photo"], correct["auto_crop"]),
        "mean_overlap_with_human_box": round(float(np.mean(overlaps)), 3),
    }, overlaps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args(argv)

    # The settings and the output folder are fixed on purpose: with options for
    # them, the test set could be scored again or used for tuning
    metrics_path = OUTPUT_DIR / f"{args.split}_metrics.json"
    table_path = OUTPUT_DIR / f"{args.split}_predictions.csv"
    if args.split == "test" and (metrics_path.exists() or table_path.exists()):
        raise SystemExit(f"The test set was already scored, see {OUTPUT_DIR}")

    settings = load_settings()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_resnet18(settings["checkpoint"], device)
    dataset = load_partitions()[args.split]
    labels, names = np.array(dataset["label"]), list(dataset["file_name"])

    results = predict_photos(model, (dataset[i]["image"] for i in range(len(dataset))), settings)
    human_boxes = load_bounding_boxes("configs/cub_bounding_boxes.json")
    metrics, overlaps = build_report(results, labels, [human_boxes[name] for name in names])

    report = {
        "split": args.split,
        "photos": len(labels),
        "settings": settings,
        "checkpoint_sha256": hashlib.sha256(
            (REPO_ROOT / settings["checkpoint"]).read_bytes()
        ).hexdigest(),
        **metrics,
    }
    table = pd.DataFrame({
        "file_name": names,
        "label": labels,
        **{f"{name}_prediction": results[name].argmax(axis=1) for name in VIEWS},
        **{f"box_{key}": results["boxes"][:, i].round(1) for i, key in enumerate("xywh")},
        "overlap_with_human_box": np.round(overlaps, 3),
    })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False)
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
