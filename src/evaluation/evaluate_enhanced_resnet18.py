"""Export test predictions and metrics for the standalone enhanced ResNet18."""

import argparse
import csv
import json
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.data.dataset import CUBDataset, load_cub_dataset
from src.evaluation.metrics import compute_metrics
from src.evaluation.tta import TTATransform
from src.models.classifier import BirdClassifier
from src.models.transfer import ResNet18Encoder
from src.visualization.enhanced_resnet18_plots import save_diagnostics


@torch.inference_mode()
def evaluate(checkpoint_path, output, device, batch_size):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = BirdClassifier(
        encoder=ResNet18Encoder(pretrained=False),
        num_classes=config["num_classes"],
        dropout=config["experiment_settings"]["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    records = load_cub_dataset("test")
    if len(records) != 5794:
        raise ValueError(f"Expected 5794 official test images, found {len(records)}")
    dataset = CUBDataset(
        records, transform=TTATransform(384).standard_transform,
        return_file_name=True,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    rows = []
    for batch_index, (images, labels, filenames) in enumerate(loader, start=1):
        scores, top5 = model(images.to(device)).softmax(dim=1).topk(5)
        for name, label, indices, confidence in zip(
            filenames, labels.tolist(), top5.tolist(), scores[:, 0].tolist()
        ):
            rows.append((name, label, indices[0], confidence, label in indices))
        if batch_index % 32 == 0 or batch_index == len(loader):
            print(f"Evaluated {len(rows)}/{len(records)} images", flush=True)

    _, labels, predictions, _, top5_hits = zip(*rows)
    details = compute_metrics(labels, predictions, num_classes=config["num_classes"])
    metrics = {key: value for key, value in details.items() if isinstance(value, float)}
    metrics.update(
        split="official_test", checkpoint=str(checkpoint_path), total_samples=len(rows),
        correct_predictions=sum(a == b for a, b in zip(labels, predictions)),
        top5_accuracy=sum(top5_hits) / len(rows),
        weighted_f1=f1_score(labels, predictions, average="weighted", zero_division=0),
    )
    class_names = records.features["label"].names
    output.mkdir(parents=True, exist_ok=False)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("file_name", "label", "prediction", "confidence", "top5_hit"))
        writer.writerows(rows)
    (output / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_diagnostics(details, class_names, output)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/final_evaluation/enhanced_resnet18"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.out, args.device, args.batch_size)


if __name__ == "__main__":
    main()
