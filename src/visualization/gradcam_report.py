"""
Grad-CAM explanations for any trained classifier (spec 5.6).

Two modes:

    # one photo: where the model looks for its first and second guess
    python -m src.visualization.gradcam_report --image bird.jpg --checkpoint <best_model.pt>

    # a split: correct predictions next to the most confident mistakes, with the
    # map for the predicted class and for the true class side by side
    python -m src.visualization.gradcam_report --split val --num-correct 3 --num-wrong 3

Wrong cases are the most confident mistakes, because those are the ones a
confident-looking model gets wrong and the most informative to explain.
Writes a PNG figure and a JSON file with every case shown.
"""

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.transforms import get_normalization
from src.inference.classifier import DEFAULT_CHECKPOINT, Classifier, open_rgb
from src.visualization.gradcam import GradCAM, overlay_heatmap


def to_display(tensor, model_type):
    """Normalized CHW tensor -> HWC float image in [0, 1]."""
    mean, std = (np.asarray(v, dtype=np.float32)[:, None, None] for v in get_normalization(model_type))
    image = tensor.detach().cpu().float().numpy() * std + mean
    return np.clip(np.moveaxis(image, 0, -1), 0, 1)


def cams_for(gradcam, tensor, classes):
    """Grad-CAM maps of one image for several target classes."""
    batch = tensor.unsqueeze(0).repeat(len(classes), 1, 1, 1)
    return gradcam.generate(batch, target_classes=list(classes))["heatmaps"].numpy()


def _panel(ax, image, title, heatmap=None, color="black"):
    ax.imshow(image if heatmap is None else overlay_heatmap(image, heatmap, alpha=0.45))
    ax.set_title(title, fontsize=9, color=color)
    ax.axis("off")


def explain_image(classifier: Classifier, image_path, out_path, top_k=2):
    tensor = classifier.transform(open_rgb(image_path))
    probs = classifier.probabilities([open_rgb(image_path)])[0]
    scores, labels = probs.topk(top_k)
    display = to_display(tensor, classifier.model_type)

    with GradCAM(classifier.model, classifier.model.encoder.gradcam_layer) as gradcam:
        maps = cams_for(gradcam, tensor.to(classifier.device), labels.tolist())

    fig, axes = plt.subplots(1, top_k + 1, figsize=(3.6 * (top_k + 1), 3.9))
    _panel(axes[0], display, Path(image_path).name)
    for rank, (ax, label, score, heatmap) in enumerate(zip(axes[1:], labels, scores, maps), start=1):
        _panel(ax, display, f"#{rank} {classifier.names[label]} ({score:.1%})", heatmap)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return [{"rank": r, "species": classifier.names[l], "probability": float(s)}
            for r, (l, s) in enumerate(zip(labels.tolist(), scores.tolist()), start=1)]


@torch.inference_mode()
def _split_predictions(classifier, loader):
    rows = []
    for images, labels, file_names in loader:  # val/test loaders are not shuffled
        probs = classifier.model(images.to(classifier.device)).float().softmax(dim=1).cpu()
        confidence, predicted = probs.max(dim=1)
        for i in range(len(labels)):
            rows.append({"index": len(rows), "file": file_names[i], "true": int(labels[i]), "pred": int(predicted[i]),
                         "confidence": float(confidence[i]), "true_prob": float(probs[i, labels[i]])})
    return rows


def explain_split(classifier: Classifier, split, out_dir, num_correct=3, num_wrong=3, seed=42):
    from src.data.dataloaders import create_dataloaders

    loaders = create_dataloaders(model_type=classifier.model_type, batch_size=32,
                                 image_size=classifier.image_size, num_workers=0,
                                 return_file_name=True, train_augmentation=False)
    loader = {"val": loaders[1], "test": loaders[2]}[split]
    rows = _split_predictions(classifier, loader)

    correct = [r for r in rows if r["true"] == r["pred"]]
    wrong = sorted((r for r in rows if r["true"] != r["pred"]), key=lambda r: -r["confidence"])
    chosen = random.Random(seed).sample(correct, min(num_correct, len(correct))) + wrong[:num_wrong]
    accuracy = len(correct) / len(rows)

    fig, axes = plt.subplots(len(chosen), 3, figsize=(10.5, 3.5 * len(chosen)), squeeze=False)
    with GradCAM(classifier.model, classifier.model.encoder.gradcam_layer) as gradcam:
        for row, case in zip(axes, chosen):
            tensor = loader.dataset[case["index"]][0]
            display = to_display(tensor, classifier.model_type)
            maps = cams_for(gradcam, tensor.to(classifier.device), [case["pred"], case["true"]])
            ok = case["pred"] == case["true"]
            color = "#1b7f3b" if ok else "#b42318"
            _panel(row[0], display, f"{'Correct' if ok else 'Wrong'}: {classifier.names[case['true']]}",
                   color=color)
            _panel(row[1], display, f"Predicted: {classifier.names[case['pred']]} ({case['confidence']:.1%})",
                   maps[0], color=color)
            _panel(row[2], display, f"True class: {classifier.names[case['true']]} ({case['true_prob']:.1%})",
                   maps[1])
            case.update(true_name=classifier.names[case["true"]], pred_name=classifier.names[case["pred"]],
                        correct=ok)
    fig.suptitle(f"Grad-CAM, {classifier.architecture}, {split} split "
                 f"(accuracy {accuracy:.1%}, {len(rows)} images)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.985))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"gradcam_{classifier.architecture.lower()}_{split}"
    fig.savefig(out_dir / f"{stem}.png", dpi=130)
    plt.close(fig)
    summary = {"checkpoint": classifier.checkpoint_path, "split": split, "images": len(rows),
               "accuracy": accuracy, "cases": chosen}
    (out_dir / f"{stem}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Grad-CAM explanations for a trained classifier.")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", nargs="+", help="explain these photos")
    source.add_argument("--split", choices=("val", "test"), default="val",
                        help="explain correct and wrong cases of a split (default: val)")
    parser.add_argument("--num-correct", type=int, default=3)
    parser.add_argument("--num-wrong", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=2, help="--image mode: classes to explain")
    parser.add_argument("--out", default="outputs/gradcam")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    classifier = Classifier(args.checkpoint, args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.image:
        for image in args.image:
            out_path = out_dir / f"gradcam_{Path(image).stem}.png"
            ranked = explain_image(classifier, image, out_path, top_k=args.top_k)
            print(f"{image}: " + ", ".join(f"{r['species']} {r['probability']:.1%}" for r in ranked)
                  + f" -> {out_path}")
        return None
    summary = explain_split(classifier, args.split, out_dir, args.num_correct, args.num_wrong, args.seed)
    print(f"{summary['split']} accuracy {summary['accuracy']:.2%} on {summary['images']} images; "
          f"figure and cases in {out_dir}")
    return summary


if __name__ == "__main__":
    main()
