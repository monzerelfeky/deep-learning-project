"""
Figures and tables for Task 2.2 (captioning).

    python -m src.visualization.caption_plots \
        --runs checkpoints/captioning/transformer_scratch_v3 checkpoints/captioning/lstm_scratch_v3 \
        --attention-run checkpoints/captioning/lstm_scratch_v3

Writes to outputs/captioning/figures/:
  training_curves.png      loss and validation CIDEr-D / BLEU-4 per epoch, one line per run
  decoding_strategies.png  greedy vs beam search on validation, per run
  examples_<run>.png       test images with generated and reference captions
                           (best, median and worst by per-image CIDEr-D, not hand-picked)
  attention_<run>.png      LSTM attention map for every generated word
  comparison.csv/.md       test metrics of every run
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Reference categorical palette (dataviz skill), fixed order
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT_2, BAD = "#191919", "#666666", "#dc3c3d"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "lines.linewidth": 2, "font.size": 10,
})

METRICS = [("bleu1", "BLEU-1"), ("bleu4", "BLEU-4"), ("meteor", "METEOR"), ("rouge_l", "ROUGE-L"),
           ("cider", "CIDEr-D"), ("unique_pct", "unique %"), ("novel_pct", "novel %"),
           ("vocab_used", "words used"), ("mean_length", "mean length")]


def run_label(run_dir: Path) -> str:
    return run_dir.name.replace("_", " ")


def plot_training_curves(runs, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for color, run in zip(PALETTE, runs):
        history = pd.read_csv(run / "history.csv")
        label = run_label(run)
        axes[0].plot(history["epoch"], history["train_loss"], color=color, label=f"{label} (train)")
        axes[0].plot(history["epoch"], history["val_loss"], color=color, linestyle="--",
                     label=f"{label} (val)")
        axes[1].plot(history["epoch"], history["val_cider"], color=color, label=label)
        axes[2].plot(history["epoch"], history["val_bleu4"], color=color, label=label)
        best = history["val_cider"].idxmax()
        axes[1].scatter(history.loc[best, "epoch"], history.loc[best, "val_cider"], color=color,
                        s=64, zorder=3, edgecolor="white", linewidth=2)

    titles = ["Cross-entropy (label-smoothed)", "Validation CIDEr-D (greedy) - selection metric",
              "Validation BLEU-4 (greedy)"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left")
        ax.set_xlabel("epoch")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_decoding(runs, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for metric, ax, title in (("cider", axes[0], "CIDEr-D"), ("bleu4", axes[1], "BLEU-4"),
                              ("unique_pct", axes[2], "unique captions (%)")):
        width = 0.8 / len(runs)
        for i, (color, run) in enumerate(zip(PALETTE, runs)):
            rows = json.loads((run / "val_decoding_strategies.json").read_text())
            x = np.arange(len(rows)) + (i - (len(runs) - 1) / 2) * width
            ax.bar(x, [r[metric] for r in rows], width=width, color=color, label=run_label(run),
                   edgecolor="white", linewidth=2)
            ax.set_xticks(np.arange(len(rows)), [r["strategy"] for r in rows], rotation=15)
        ax.set_title(f"Validation {title}", loc="left")
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(runs), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def comparison_table(runs, out_dir):
    rows = []
    for run in runs:
        results = json.loads((run / "final_metrics.json").read_text())
        if "test" not in results:
            continue
        row = {"run": run.name, "decoder": results["decoder"], "decoding": results["decoding"]["name"],
               "best_epoch": results["best_epoch"], "params": results["num_parameters"]}
        row.update({label: results["test"].get(key) for key, label in METRICS})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "comparison.csv", index=False)
    (out_dir / "comparison.md").write_text(markdown_table(table), encoding="utf-8")
    return table


def markdown_table(table: pd.DataFrame) -> str:
    def cell(value):
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def per_image_cider(predictions):
    from pycocoevalcap.cider.cider import Cider

    gts = {i: p["references"] for i, p in enumerate(predictions)}
    res = {i: [p["generated"] or "<empty>"] for i, p in enumerate(predictions)}
    return np.asarray(Cider().compute_score(gts, res)[1])


def plot_examples(run, test_split, path, per_group=3):
    predictions = json.loads((run / "test_predictions.json").read_text())
    scores = per_image_cider(predictions)
    order = np.argsort(scores)
    middle = len(order) // 2
    groups = [("best", order[::-1][:per_group]),
              ("median", order[middle - per_group // 2: middle - per_group // 2 + per_group]),
              ("worst", order[:per_group])]

    fig, axes = plt.subplots(len(groups), per_group, figsize=(5.2 * per_group, 5.6 * len(groups)))
    for row, (group, indices) in enumerate(groups):
        for col, index in enumerate(indices):
            ax = axes[row, col]
            item = predictions[int(index)]
            ax.imshow(test_split[int(index)]["image"].convert("RGB"))
            ax.axis("off")
            refs = "\n".join(f"- {r}" for r in item["references"][:2])
            ax.set_title(f"{group} | CIDEr-D {scores[index]:.2f}\nGEN: {item['generated']}\nREF:\n{refs}",
                         fontsize=8, loc="left", wrap=True,
                         color=BAD if group == "worst" else TEXT)
    fig.suptitle(f"Test captions, {run_label(run)}", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_attention(run, test_split, path, indices=(0, 1)):
    import torch.nn.functional as F

    from src.inference.captioner import Captioner

    captioner = Captioner.from_checkpoint(run / "best_model.pt")
    figures = []
    for index in indices:
        image = test_split[int(index)]["image"].convert("RGB")
        words, maps = captioner.caption_with_attention(image)
        figures.append((image, words, maps))

    columns = 6
    rows = sum(-(-(len(w) + 1) // columns) for _, w, _ in figures)
    fig, axes = plt.subplots(rows, columns, figsize=(2.4 * columns, 2.6 * rows))
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")

    row = 0
    for image, words, maps in figures:
        side = min(image.size)
        image = image.crop(((image.width - side) // 2, (image.height - side) // 2,
                            (image.width + side) // 2, (image.height + side) // 2)).resize((224, 224))
        cells = [("image", None)] + list(zip(words, maps))
        for i, (word, attention) in enumerate(cells):
            ax = axes[row + i // columns, i % columns]
            ax.imshow(image)
            if attention is not None:
                heat = F.interpolate(attention[None, None], size=(224, 224), mode="bilinear",
                                     align_corners=False)[0, 0].numpy()
                ax.imshow(heat, cmap="jet", alpha=0.45)
            ax.set_title(word, fontsize=10)
        row += -(-len(cells) // columns)

    fig.suptitle(f"Where the LSTM looks for each word ({run_label(run)})", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Captioning figures")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--attention-run", default=None, help="an LSTM run for attention maps")
    parser.add_argument("--out", default="outputs/captioning/figures")
    args = parser.parse_args(argv)

    runs = [Path(r) for r in args.runs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    plot_training_curves(runs, out / "training_curves.png")
    plot_decoding(runs, out / "decoding_strategies.png")
    print(comparison_table(runs, out).to_string(index=False))

    from src.data.splitting import load_partitions

    test_split = load_partitions()["test"]
    for run in runs:
        if (run / "test_predictions.json").exists():
            plot_examples(run, test_split, out / f"examples_{run.name}.png")
    if args.attention_run:
        run = Path(args.attention_run)
        plot_attention(run, test_split, out / f"attention_{run.name}.png")
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()
