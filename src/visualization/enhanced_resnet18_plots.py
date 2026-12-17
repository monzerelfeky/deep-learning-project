"""Save full confusion matrices and per-class scores for enhanced ResNet18."""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.plots import plot_class_f1


def save_diagnostics(details, names, output):
    for key, label in (
        ("confusion_matrix", "Test images"),
        ("normalized_confusion_matrix", "Fraction of true class"),
    ):
        matrix = details[key]
        np.savetxt(output / f"{key}.csv", matrix, delimiter=",", fmt="%.8g")
        figure, axis = plt.subplots(figsize=(9, 8), layout="constrained")
        heatmap = axis.imshow(matrix, interpolation="nearest")
        figure.colorbar(heatmap, ax=axis, label=label)
        axis.set(title="Enhanced ResNet18 · official test", xlabel="Predicted class ID",
                 ylabel="True class ID")
        figure.savefig(output / f"{key}.png", dpi=180)
        plt.close(figure)

    with (output / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("class_id", "class_name", "support", "precision", "recall", "f1"))
        for row in zip(
            range(len(names)), names, details["confusion_matrix"].sum(axis=1),
            details["per_class_precision"], details["per_class_recall"], details["per_class_f1"],
        ):
            writer.writerow(row)
    figure = plot_class_f1(details["per_class_f1"], names, save_path=output / "per_class_f1.png")
    plt.close(figure)
