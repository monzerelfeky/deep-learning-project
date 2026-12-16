"""
Figures and tables for the Scratch CNN V3 run.

    python -m src.visualization.scratch_v3_report \
        --run-dir checkpoints/scratch_cnn_v3/scratch_v3_final

Writes to outputs/figures/scratch_v3/:
  training_curves.png   loss / accuracy / macro-F1 / learning rate per epoch
  model_comparison.png  best validation accuracy: V1, V2, tuned V2, V3, ResNet18
  gradcam_correct.png   Grad-CAM on correct test predictions
  gradcam_wrong.png     Grad-CAM on wrong test predictions
  confused_pairs.csv    most frequent test confusions (true -> predicted)
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

# Reference categorical palette (dataviz skill): slot 1 blue, slot 2 orange
BLUE, ORANGE = "#257de0", "#f47230"
GRAY, TEXT, TEXT_2 = "#b8b8b8", "#191919", "#666666"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "lines.linewidth": 2, "font.size": 10,
})

# Previous Phase 1 results on the same validation split (best epoch)
BASELINES = [
    ("Scratch V1\n(4 conv, bs 4)", "outputs/training/scratch_cnn_experiment_01.csv", "val_accuracy"),
    ("Scratch V2\n(residual, bs 4)", "outputs/training/scratch_cnn_experiment_02.csv", "val_accuracy"),
    ("ResNet18 frozen\n(ImageNet)", "outputs/training/resnet18_frozen_20ep.csv", "val_accuracy"),
    ("ResNet18 fine-tuned\n(ImageNet)", "outputs/training/resnet18_finetune_20ep.csv", "val_accuracy"),
]
TUNED_V2_VAL_ACC = ("Scratch V2 tuned\n(grid search, bs 8)", 0.2090)  # outputs/comparison/combined_results.csv


def plot_training_curves(history, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    epochs = history["epoch"]

    ax = axes[0, 0]
    ax.plot(epochs, history["train_loss"], color=BLUE, label="train (mixed, smoothed targets)")
    ax.plot(epochs, history["val_loss"], color=ORANGE, label="validation")
    ax.set_title("Cross-entropy loss", loc="left")
    ax.set_xlabel("epoch")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    ax.plot(epochs, history["val_accuracy"] * 100, color=BLUE, label="model weights")
    ax.plot(epochs, history["ema_val_accuracy"] * 100, color=ORANGE, label="EMA weights")
    ax.plot(epochs, history["train_accuracy"] * 100, color=GRAY, linewidth=1.5,
            label="train (augmented)")
    ax.set_title("Accuracy (%)", loc="left")
    ax.set_xlabel("epoch")
    ax.legend(frameon=False)

    ax = axes[1, 0]
    ax.plot(epochs, history["val_macro_f1"], color=BLUE, label="model weights")
    ax.plot(epochs, history["ema_val_macro_f1"], color=ORANGE, label="EMA weights")
    best = history["ema_val_macro_f1"].combine(history["val_macro_f1"], max)
    best_epoch = int(history.loc[best.idxmax(), "epoch"])
    ax.axvline(best_epoch, color=TEXT_2, linewidth=1, linestyle=":")
    ax.annotate(f"best {best.max():.3f}\n(epoch {best_epoch})", (best_epoch, best.max()),
                xytext=(-150, -90), textcoords="offset points", color=TEXT_2,
                arrowprops={"arrowstyle": "-", "color": TEXT_2, "linewidth": 0.8})
    ax.set_title("Validation macro-F1", loc="left")
    ax.set_xlabel("epoch")
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1, 1]
    ax.plot(epochs, history["lr"], color=BLUE)
    ax.set_title("Learning rate (warmup + cosine)", loc="left")
    ax.set_xlabel("epoch")

    fig.suptitle("Scratch CNN V3 (SE-ResNet-18-D) - CUB-200-2011", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(v3_val_acc, path):
    names, values = [], []
    for name, csv_path, column in BASELINES[:2]:
        names.append(name)
        values.append(pd.read_csv(csv_path)[column].max())
    names.append(TUNED_V2_VAL_ACC[0])
    values.append(TUNED_V2_VAL_ACC[1])
    names.append("Scratch V3\n(this work)")
    values.append(v3_val_acc)
    for name, csv_path, column in BASELINES[2:]:
        if Path(csv_path).exists():
            names.append(name)
            values.append(pd.read_csv(csv_path)[column].max())

    colors = [BLUE if "V3" in name else GRAY for name in names]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    bars = ax.bar(names, np.array(values) * 100, color=colors, width=0.6,
                  edgecolor="white", linewidth=2)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{value:.1%}", ha="center", color=TEXT)
    ax.axvline(len(names) - 2.5, color=TEXT_2, linewidth=1, linestyle=":")
    ax.text(len(names) - 2.45, max(values) * 100 + 5, "pretrained on ImageNet ->",
            color=TEXT_2, va="top")
    ax.set_ylabel("best validation accuracy (%)")
    ax.set_ylim(0, max(values) * 100 + 10)
    ax.grid(axis="x", visible=False)
    ax.set_title("Same split (598 validation images), 200 classes", loc="left", color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def class_names():
    from src.data.splitting import load_partitions

    partitions = load_partitions()
    return partitions, partitions["test"].features["label"].names


def confused_pairs(predictions, names, path, top=15):
    labels = predictions["labels"].numpy()
    predicted = predictions["tta_logits"].argmax(dim=1).numpy()
    wrong = labels != predicted
    pairs = pd.DataFrame({"true": labels[wrong], "predicted": predicted[wrong]})
    table = (pairs.value_counts().rename("count").reset_index().head(top))
    table["true"] = table["true"].map(lambda i: names[i])
    table["predicted"] = table["predicted"].map(lambda i: names[i])
    table.to_csv(path, index=False)
    return table


def plot_gradcam(model, dataset, indices, names, title, path, device):
    from src.data.transforms import CNN_MEAN, CNN_STD
    from src.visualization.gradcam import GradCAM, overlay_heatmap

    mean, std = torch.tensor(CNN_MEAN)[:, None, None], torch.tensor(CNN_STD)[:, None, None]
    fig, axes = plt.subplots(2, len(indices), figsize=(3 * len(indices), 6.6))

    with GradCAM(model, model.encoder.gradcam_layer) as cam:
        for column, index in enumerate(indices):
            image, label = dataset[index]
            result = cam.generate(image[None].to(device))
            heatmap = result["heatmaps"][0].detach().cpu().numpy()
            predicted = int(result["predictions"][0])
            rgb = (image * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

            axes[0, column].imshow(rgb)
            axes[0, column].set_title(f"true: {names[label]}", fontsize=8)
            axes[1, column].imshow(overlay_heatmap(rgb, heatmap))
            axes[1, column].set_title(f"pred: {names[predicted]}", fontsize=8,
                                      color=TEXT if predicted == label else "#dc3c3d")
            for row in range(2):
                axes[row, column].axis("off")

    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Scratch CNN V3 figures")
    parser.add_argument("--run-dir", default="checkpoints/scratch_cnn_v3/scratch_v3_final")
    parser.add_argument("--out", default="outputs/figures/scratch_v3")
    parser.add_argument("--num-gradcam", type=int, default=6)
    args = parser.parse_args(argv)

    run_dir, out = Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    history = pd.read_csv(run_dir / "history.csv")
    plot_training_curves(history, out / "training_curves.png")

    metrics = json.loads((run_dir / "final_metrics.json").read_text())
    plot_comparison(metrics["val"]["accuracy"], out / "model_comparison.png")

    from src.data.dataloaders import create_datasets
    from src.training.train_scratch_v3 import load_trained_model

    partitions, names = class_names()
    predictions = torch.load(run_dir / "test_predictions.pt", weights_only=False)
    print(confused_pairs(predictions, names, out / "confused_pairs.csv").to_string(index=False))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_trained_model(run_dir / "best_model.pt", device)
    _, _, test_dataset = create_datasets(partitions=partitions)

    # Most confident correct and most confident wrong predictions
    probabilities = predictions["logits"].softmax(dim=1)
    confidence, predicted = probabilities.max(dim=1)
    correct = predicted == predictions["labels"]
    order = torch.argsort(confidence, descending=True)
    correct_ids = [int(i) for i in order if correct[i]][: args.num_gradcam]
    wrong_ids = [int(i) for i in order if not correct[i]][: args.num_gradcam]

    plot_gradcam(model, test_dataset, correct_ids, names,
                 "Grad-CAM, Scratch CNN V3: confident correct test predictions",
                 out / "gradcam_correct.png", device)
    plot_gradcam(model, test_dataset, wrong_ids, names,
                 "Grad-CAM, Scratch CNN V3: confident wrong test predictions",
                 out / "gradcam_wrong.png", device)
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()
