"""
Explain where the ResNet18 classifier goes wrong, with and without the automatic crop.

    python -m src.evaluation.auto_crop --split val   # first: saves the predictions
    python -m src.evaluation.error_analysis

Explores validation photos only. The single exception is a check made afterwards:
if the automatic crop was scored on the test set, its gain by bird size is
recomputed from the saved test predictions. No model runs on test photos.
Writes summary.json, tables and figures to outputs/error_analysis/.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.data.bounding_boxes import load_bounding_boxes  # noqa: E402
from src.data.eda import save_fig  # noqa: E402
from src.evaluation.auto_crop import load_resnet18, load_settings, paired_difference, predict_photos  # noqa: E402

METHODS = {"full_photo": "full photo", "auto_crop": "full photo + automatic crop"}
SIZE_NAMES = ["smallest quarter", "second quarter", "third quarter", "largest quarter"]
OVERLAP_BINS = [-0.001, 0.25, 0.5, 0.75, 1.0]


def wilson_interval(correct, total, z=1.96):
    """95% confidence interval of a proportion; stays sensible for small groups."""
    share = correct / total
    center = (share + z * z / (2 * total)) / (1 + z * z / total)
    margin = z / (1 + z * z / total) * math.sqrt(
        share * (1 - share) / total + z * z / (4 * total * total)
    )
    return center - margin, center + margin


def bird_group(species):
    """'Black throated Blue Warbler' -> 'Warbler': the last word names the kind of bird."""
    return species.split()[-1].capitalize()


def add_photo_facts(predictions, species, photo_sizes, human_boxes):
    """Add species, bird group, bird size and right/wrong columns to the predictions."""
    df = predictions.copy()
    df["species"] = [species[i] for i in df.label]
    df["group"] = df.species.map(bird_group)
    boxes = np.array([human_boxes[name] for name in df.file_name])
    areas = np.array([width * height for width, height in photo_sizes])
    df["bird_share"] = boxes[:, 2] * boxes[:, 3] / areas
    df["size_quarter"] = pd.qcut(df.bird_share, 4, labels=SIZE_NAMES)
    for method in METHODS:
        predicted = [species[i] for i in df[f"{method}_prediction"]]
        df[f"{method}_species"] = predicted
        df[f"{method}_correct"] = df[f"{method}_prediction"] == df.label
        df[f"{method}_same_group"] = [bird_group(name) for name in predicted] == df.group
    return df


def accuracy_by(df, column):
    """Accuracy of both methods per value of a column, with 95% intervals."""
    rows = []
    for value, part in df.groupby(column, observed=True):
        for method in METHODS:
            correct = int(part[f"{method}_correct"].sum())
            low, high = wilson_interval(correct, len(part))
            rows.append({
                column: str(value), "method": method, "photos": len(part), "correct": correct,
                "accuracy_%": round(100 * correct / len(part), 1),
                "low_%": round(100 * low, 1), "high_%": round(100 * high, 1),
            })
    return pd.DataFrame(rows)


def gain_by_size(df, split):
    """Gain of the automatic crop per bird-size quarter, on the same photos, with a 95% interval."""
    rows = []
    for quarter, part in df.groupby("size_quarter", observed=True):
        gain = paired_difference(part.full_photo_correct, part.auto_crop_correct)
        rows.append({
            "split": split, "size_quarter": quarter, "photos": len(part),
            "full_photo_%": round(100 * part.full_photo_correct.mean(), 1),
            "auto_crop_%": round(100 * part.auto_crop_correct.mean(), 1),
            "gain_points": gain["points"], "low": gain["interval_95"][0], "high": gain["interval_95"][1],
        })
    return pd.DataFrame(rows)


def group_table(df):
    """Errors per bird group, and how many stay inside the group (look-alikes)."""
    rows = []
    for group, part in df.groupby("group"):
        row = {"group": group, "photos": len(part), "species": part.species.nunique()}
        for method in METHODS:
            wrong = part[~part[f"{method}_correct"]]
            row[f"{method}_errors"] = len(wrong)
            row[f"{method}_errors_within_group"] = int(wrong[f"{method}_same_group"].sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["full_photo_errors", "photos"], ascending=[False, True], ignore_index=True
    )


def confused_pairs(df, method="auto_crop"):
    """Pairs of species that get mixed up, in either direction, most frequent first."""
    wrong = df[~df[f"{method}_correct"]]
    pairs = [tuple(sorted(pair)) for pair in zip(wrong.species, wrong[f"{method}_species"])]
    counts = pd.Series(pairs, dtype=object).value_counts()
    return pd.DataFrame({
        "species_a": [pair[0] for pair in counts.index],
        "species_b": [pair[1] for pair in counts.index],
        "errors": counts.to_numpy(),
    })


def plot_accuracy(table, column, path, title):
    """Grouped bars with 95% intervals."""
    labels = list(dict.fromkeys(table[column]))
    fig, ax = plt.subplots(figsize=(8, 4))
    for offset, (method, name) in enumerate(METHODS.items()):
        part = table[table.method == method]
        x = np.arange(len(labels)) + 0.38 * offset - 0.19
        bars = ax.bar(x, part["accuracy_%"], width=0.36, label=name, color=("#9db7d5", "#1f5fa8")[offset])
        ax.errorbar(x, part["accuracy_%"], fmt="none", ecolor="0.25", capsize=3, lw=1,
                    yerr=[part["accuracy_%"] - part["low_%"], part["high_%"] - part["accuracy_%"]])
        ax.bar_label(bars, labels=[f"{v:.0f}%" for v in part["accuracy_%"]], label_type="center",
                     color=("black", "white")[offset])
    counts = table[table.method == "full_photo"]["photos"]
    ax.set_xticks(range(len(labels)), [f"{label}\n({n} photos)" for label, n in zip(labels, counts)])
    ax.set(ylim=(0, 100), ylabel="validation accuracy (%)", title=title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    save_fig(fig, path)


def plot_confusions(df, pairs, validation, train, path, limit=6):
    """Each wrongly classified photo next to a training photo of the species it was taken for."""
    wrong = df[~df.auto_crop_correct]
    train_labels = np.array(train["label"])
    fig, axes = plt.subplots(2, limit, figsize=(2.6 * limit, 5.6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for column, pair in zip(range(limit), pairs.itertuples()):
        names = {pair.species_a, pair.species_b}
        row = next(r for r in wrong.itertuples() if {r.species, r.auto_crop_species} == names)
        similar = int(np.flatnonzero(train_labels == row.auto_crop_prediction)[0])
        axes[0][column].imshow(validation[int(row.Index)]["image"].convert("RGB"))
        axes[0][column].set_title(f"really: {row.species}", fontsize=8)
        axes[1][column].imshow(train[similar]["image"].convert("RGB"))
        axes[1][column].set_title(f"model said: {row.auto_crop_species}", fontsize=8)
    fig.suptitle("Most frequent mix-ups. Top: the misread photo. Bottom: a training photo of the predicted species")
    save_fig(fig, path)


def gray_accuracy(validation, labels):
    """Accuracy on the same photos with their color removed."""
    settings = load_settings()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = predict_photos(
        load_resnet18(settings["checkpoint"], device),
        (validation[i]["image"].convert("L") for i in range(len(validation))),
        settings,
    )
    return {
        method: round(100 * float((results[method].argmax(axis=1) == labels).mean()), 1)
        for method in METHODS
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--predictions", default="outputs/auto_crop", help="folder with the auto_crop results")
    parser.add_argument("--out", default="outputs/error_analysis")
    args = parser.parse_args(argv)

    from src.data.splitting import load_partitions

    parts = load_partitions()
    train, validation = parts["train"], parts["val"]
    human_boxes = load_bounding_boxes("configs/cub_bounding_boxes.json")

    def facts(split):
        dataset = parts[split]
        predictions = pd.read_csv(Path(args.predictions) / f"{split}_predictions.csv")
        if list(predictions.file_name) != list(dataset["file_name"]):
            raise SystemExit(f"The saved predictions do not belong to the {split} photos.")
        sizes = [dataset[i]["image"].size for i in range(len(dataset))]
        return add_photo_facts(predictions, dataset.features["label"].names, sizes, human_boxes)

    df = facts("val")
    gains = gain_by_size(df, "val")
    if (Path(args.predictions) / "test_predictions.csv").exists():
        gains = pd.concat([gains, gain_by_size(facts("test"), "test")])
    df["overlap"] = pd.cut(df.overlap_with_human_box, OVERLAP_BINS,
                           labels=["under 0.25", "0.25-0.5", "0.5-0.75", "over 0.75"])
    by_size, by_overlap = accuracy_by(df, "size_quarter"), accuracy_by(df, "overlap")
    groups, pairs = group_table(df), confused_pairs(df)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("accuracy_by_bird_size", by_size), ("gain_by_bird_size", gains), ("accuracy_by_crop_overlap", by_overlap),
                        ("errors_by_group", groups), ("confused_pairs", pairs)):
        table.to_csv(out / f"{name}.csv", index=False)
    plot_accuracy(by_size, "size_quarter", out / "accuracy_by_bird_size.png",
                  "Accuracy by how much of the photo the bird fills")
    plot_confusions(df, pairs, validation, train, out / "confused_species.png")

    summary = {"photos": len(df), "split": "val"}
    for method in METHODS:
        wrong = df[~df[f"{method}_correct"]]
        summary[method] = {
            "accuracy_%": round(100 * float(df[f"{method}_correct"].mean()), 1),
            "errors": len(wrong),
            "errors_within_the_same_bird_group": int(wrong[f"{method}_same_group"].sum()),
        }
    for method, accuracy in gray_accuracy(validation, df.label.to_numpy()).items():
        summary[method]["accuracy_without_color_%"] = accuracy
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    for table in (by_size, gains, by_overlap, groups.head(8), pairs.head(8)):
        print(table.to_string(index=False), "\n")


if __name__ == "__main__":
    main()
