"""
Compare the tuning methods using the tables written by src.training.tune.

    python -m src.training.compare_tuning --config configs/tuning_v3.yaml

Writes to the config's output_dir:
  comparison.csv        one row per method: best score, number of trials, time taken, repeats
  comparison.json       which differences are larger than luck, how each setting relates to the
                        score, and the early-stopping check
  search_progress.png   best score so far, by trial and by minutes
  repeats.png           the best settings of each method, run again with new seeds
  settings_effect.png   score of every trial against each setting
  full_run.png          current and tuned settings over a full training run, if the config has full_runs

Rule, fixed before the runs: two methods differ only if the averages of their repeats are
further apart than 2 x pooled standard deviation x sqrt(2 / repeats). The saved Tukey p-values are
stricter, because they account for comparing many pairs. They are extra information, not the rule.
"""

import argparse
import itertools
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import tukey_hsd  # noqa: E402

from src.training.tune import parameter_names  # noqa: E402
from src.training.tuning import is_range, load_tuning_config  # noqa: E402

METHODS = {  # strategy: (label, color)
    "grid": ("Grid search", "#257de0"),
    "random": ("Random search", "#f47230"),
    "optuna": ("Optuna", "#00b894"),
    "current": ("Current settings", "#8a8a8a"),
}
SETTING_LABELS = {
    "optimizer.lr": "Learning rate",
    "optimizer.weight_decay": "Weight decay",
    "regularization.mix_prob": "Share of batches with Mixup/CutMix",
    "lr_scale": "Learning rate multiplier",
    "weight_decay": "Weight decay",
}
TEXT, TEXT_2 = "#191919", "#666666"
STYLE = {
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "lines.linewidth": 2, "font.size": 10, "savefig.dpi": 150, "savefig.bbox": "tight",
}


def load_tables(output_dir, kind):
    """{strategy: table} for every method that has a <strategy>_<kind>.csv file."""
    paths = {name: output_dir / f"{name}_{kind}.csv" for name in METHODS}
    return {name: pd.read_csv(path) for name, path in paths.items() if path.exists()}


def selection_scores(history):
    """Score of each epoch used for model selection: the better of the raw and EMA weights."""
    columns = [name for name in ("val_macro_f1", "ema_val_macro_f1") if name in history]
    return history[columns].max(axis=1).to_numpy()


def summarize_method(trials, repeats, parameters, metric="val_macro_f1"):
    """One row of the comparison table. Trials that were stopped early can't be the best."""
    finished = trials[~trials["stopped_early"]]
    best = finished.loc[finished[metric].idxmax()]
    minutes = trials["seconds"] / 60

    row = {
        "trials": len(trials),
        "stopped_early": int(trials["stopped_early"].sum()),
        "best_val_macro_f1": best[metric],
        "best_val_accuracy": best["val_accuracy"],
        "best_trial": int(best["trial"]),
        "minutes_total": minutes.sum(),
        "minutes_until_best": minutes[trials["trial"] <= best["trial"]].sum(),
        **{f"best {name}": best[name] for name in parameters},
    }
    if repeats is not None:
        row.update(repeats=len(repeats), repeat_mean=repeats[metric].mean(),
                   repeat_sd=repeats[metric].std(ddof=1))
    return row


def compare_repeats(repeats, metric="val_macro_f1"):
    """Apply the fixed rule to every pair of methods."""
    scores = {name: table[metric].to_numpy() for name, table in repeats.items()}
    counts = {len(values) for values in scores.values()}
    if len(scores) < 2 or len(counts) != 1:
        raise ValueError("The rule needs at least two methods with equally many repeats.")

    pooled_sd = math.sqrt(np.mean([values.var(ddof=1) for values in scores.values()]))
    threshold = 2 * pooled_sd * math.sqrt(2 / counts.pop())

    p_values = tukey_hsd(*scores.values()).pvalue
    names = list(scores)

    pairs = []
    for first, second in itertools.combinations(scores, 2):
        difference = scores[first].mean() - scores[second].mean()
        winner = first if difference > 0 else second
        pairs.append({
            "first": first,
            "second": second,
            "difference": difference,
            "result": winner if abs(difference) > threshold else "no clear winner",
            "tukey_p_value": float(p_values[names.index(first), names.index(second)]),
        })

    return {
        "pooled_sd": pooled_sd,
        "smallest_difference_that_counts": threshold,
        "pairs": pairs,
        "highest_repeat_mean": max(scores, key=lambda name: scores[name].mean()),
    }


def correlate_settings(trials, parameters, metric="val_macro_f1"):
    """Rank correlation of each setting with the score, over the finished trials of all searches."""
    searches = pd.concat([table for name, table in trials.items() if name != "current"])
    finished = searches[~searches["stopped_early"]]
    return {
        "trials": len(finished),
        **{name: finished[name].corr(finished[metric], method="spearman") for name in parameters},
    }


def would_stop(histories, startup_trials, first_prune_epoch):
    """
    Trials that Optuna's median rule would have stopped before their last epoch.

    histories: one array of scores per trial, in the order the trials ran.
    Returns {trial index: epoch}, with trials counted from 0.
    """
    stopped = {}
    for index, scores in enumerate(histories):
        finished = [histories[i] for i in range(index) if i not in stopped]
        if len(finished) < startup_trials:
            continue
        for epoch in range(first_prune_epoch, len(scores)):
            if scores[:epoch].max() < np.median([other[epoch - 1] for other in finished]):
                stopped[index] = epoch
                break
    return stopped


def check_early_stopping(output_dir, trials, startup_trials, first_prune_epoch):
    """Would early stopping have thrown away good trials? Uses methods that ran in full."""
    report = {}
    for name in ("grid", "random"):
        if name not in trials:
            continue
        runs = list(trials[name]["run"])
        histories = [selection_scores(pd.read_csv(output_dir / "histories" / f"{run}.csv"))
                     for run in runs]
        ranks = trials[name]["val_macro_f1"].rank(ascending=False, method="min").astype(int)
        early = pd.Series([scores[:first_prune_epoch].max() for scores in histories])
        stopped = would_stop(histories, startup_trials, first_prune_epoch)
        report[name] = {
            "would_stop": [{"run": runs[i], "epoch": epoch, "final_rank": int(ranks[i])}
                           for i, epoch in stopped.items()],
            "would_lose_the_best_trial": any(ranks[i] == 1 for i in stopped),
            f"rank_correlation_epoch_{first_prune_epoch}_vs_final": early.corr(
                trials[name]["val_macro_f1"], method="spearman"),
        }
    return report


# ---------------------------------------------------------------- figures

def plot_progress(trials, path):
    """Best score so far, against the number of trials and against time."""
    searches = {name: table for name, table in trials.items() if name != "current"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)

    for name, table in searches.items():
        label, color = METHODS[name]
        best = table["val_macro_f1"].where(~table["stopped_early"]).cummax().ffill()
        minutes = table["seconds"].cumsum() / 60
        for ax, x in zip(axes, (table["trial"], minutes)):
            ax.step(x, best, where="post", color=color, label=label)
            ax.plot(x, best, "o", color=color, markersize=6, markeredgecolor="white")

    if "current" in trials:
        label, color = METHODS["current"]
        for ax in axes:
            ax.axhline(trials["current"]["val_macro_f1"].iloc[0], color=color,
                       linestyle="--", linewidth=1.5, label=f"{label} (one run)", zorder=1)

    axes[0].set(xlabel="Trials finished", ylabel="Best validation macro-F1 so far",
                title="By number of trials")
    axes[0].set_xticks(range(1, max(len(table) for table in searches.values()) + 1))
    axes[1].set(xlabel="Minutes of training", title="By time")
    axes[1].set_xlim(left=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.96),
               ncol=len(labels))
    fig.savefig(path)
    plt.close(fig)


def plot_repeats(trials, repeats, path, parameters):
    """Each method's best settings: the score that won the search, and the repeats."""
    names = [name for name in METHODS if name in repeats]
    fig, ax = plt.subplots(figsize=(8.5, 0.75 * len(names) + 1.6))

    for y, name in enumerate(names):
        label, color = METHODS[name]
        scores = repeats[name]["val_macro_f1"]
        best = summarize_method(trials[name], None, parameters)["best_val_macro_f1"]
        ax.plot([scores.mean()] * 2, [y - 0.24, y + 0.24], color=TEXT, linewidth=2,
                label="Average of the repeats" if y == 0 else None, zorder=2)
        spread = np.linspace(-0.1, 0.1, len(scores))  # so equal scores don't hide each other
        ax.scatter(scores, y + spread, s=60, color=color, edgecolor="white", zorder=3)
        ax.scatter(best, y, s=60, facecolor="white", edgecolor=color, linewidth=1.8, zorder=3)
        ax.annotate(f"{scores.mean():.3f}", (scores.mean(), y - 0.27), ha="center",
                    va="bottom", fontsize=9)

    ax.scatter([], [], s=60, color=TEXT_2, label="Repeat with a new seed")
    ax.scatter([], [], s=60, facecolor="white", edgecolor=TEXT_2, linewidth=1.8,
               label="First run (seed 42)")
    ax.set_yticks(range(len(names)), [METHODS[name][0] for name in names], color=TEXT)
    ax.set_ylim(len(names) - 0.5, -0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Validation macro-F1")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.savefig(path)
    plt.close(fig)


def plot_settings(config, trials, parameters, path):
    """Score of every trial against each setting."""
    fig, axes = plt.subplots(1, len(parameters), figsize=(4.4 * len(parameters), 4),
                             sharey=True, squeeze=False)
    searches = {name: table for name, table in trials.items() if name != "current"}
    ranges = config["tuning"]["strategies"]["random"]

    for ax, parameter in zip(axes[0], parameters):
        for name, table in searches.items():
            label, color = METHODS[name]
            stopped = table["stopped_early"]
            ax.scatter(table[parameter][~stopped], table["val_macro_f1"][~stopped], s=55,
                       color=color, edgecolor="white", label=label, zorder=3)
            ax.scatter(table[parameter][stopped], table["val_macro_f1"][stopped], s=45,
                       facecolor="white", edgecolor=color, linewidth=1.6, zorder=3)
        if is_range(ranges[parameter]) and ranges[parameter].get("scale") == "log":
            low, high = ranges[parameter]["low"], ranges[parameter]["high"]
            ticks = [tick for tick in (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.08,
                                       0.12, 0.5, 1, 2, 4) if low <= tick <= high]
            ax.set_xscale("log")
            ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
            ax.minorticks_off()
        ax.set_xlabel(SETTING_LABELS.get(parameter, parameter))

    axes[0][0].set_ylabel("Validation macro-F1")
    handles, labels = axes[0][0].get_legend_handles_labels()
    if any(table["stopped_early"].any() for table in searches.values()):
        handles.append(axes[0][0].scatter([], [], s=45, facecolor="white", edgecolor=TEXT_2,
                                          linewidth=1.6))
        labels.append("Stopped early")
    fig.legend(handles, labels, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.9),
               ncol=len(labels))
    fig.savefig(path)
    plt.close(fig)


def plot_full_runs(runs, trial_epochs, path):
    """Validation accuracy (EMA weights) of the current and the tuned settings, epoch by epoch."""
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.axvline(trial_epochs, color=TEXT_2, linewidth=1, linestyle=":", zorder=1)
    ax.annotate(f"A tuning trial ends here (epoch {trial_epochs})", (trial_epochs, 1),
                xycoords=("data", "axes fraction"), xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=9, color=TEXT_2)

    for name, label, color in (("current", "Current settings", METHODS["current"][1]),
                               ("tuned", "Tuned settings (from Optuna)", METHODS["optuna"][1])):
        history = pd.read_csv(runs[name])
        ax.plot(history["epoch"], 100 * history["ema_val_accuracy"], color=color, label=label)

    ax.set(xlabel="Epoch", ylabel="Validation accuracy (%)")
    ax.set_xlim(0, len(history))
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/tuning_v3.yaml")
    args = parser.parse_args(argv)

    config = load_tuning_config(args.config)
    output_dir = Path(config["experiment"]["output_dir"])
    parameters = parameter_names(config, "grid")
    trials = load_tables(output_dir, "trials")
    if not trials:
        raise SystemExit(f"No results in {output_dir}. Run src.training.tune first.")

    expected = len(config["tuning"]["repeat_seeds"])
    repeats = {name: table for name, table in load_tables(output_dir, "repeats").items()
               if name in trials and len(table) == expected}
    left_out = [name for name in trials if name not in repeats]
    if left_out:
        print(f"Warning: left out of the repeat comparison, because they don't have all "
              f"{expected} repeats: {', '.join(left_out)}")

    table = pd.DataFrame(
        {name: summarize_method(trials[name], repeats.get(name), parameters) for name in trials}
    ).T.rename_axis("method")
    table.to_csv(output_dir / "comparison.csv")

    report = {"left_out_of_repeat_comparison": left_out}
    if len(repeats) > 1:
        report["repeats"] = compare_repeats(repeats)
    report["rank_correlation_with_score"] = correlate_settings(trials, parameters)
    if "optuna" in config["tuning"]:
        report["early_stopping_check"] = check_early_stopping(
            output_dir, trials, **config["tuning"]["optuna"])
    (output_dir / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    with plt.rc_context(STYLE):
        plot_progress(trials, output_dir / "search_progress.png")
        plot_settings(config, trials, parameters, output_dir / "settings_effect.png")
        if repeats:
            plot_repeats(trials, repeats, output_dir / "repeats.png", parameters)
        if "full_runs" in config:
            plot_full_runs(config["full_runs"], config["training"]["epochs"],
                           output_dir / "full_run.png")

    print(table.T.to_string())
    print(json.dumps(report, indent=2))
    return table, report


if __name__ == "__main__":
    main()
