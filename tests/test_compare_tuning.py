"""Tests for the comparison of tuning methods, on small tables with known answers."""

import json
import math

import numpy as np
import pandas as pd
import pytest
import yaml

from src.training import compare_tuning
from src.training.compare_tuning import (
    compare_repeats, correlate_settings, summarize_method, would_stop,
)

PARAMETERS = ["optimizer.lr", "optimizer.weight_decay", "regularization.mix_prob"]


def make_trials(scores, name="grid", stopped=(), seconds=60.0):
    count = len(scores)
    return pd.DataFrame({
        "run": [f"{name}_{i:02d}" for i in range(1, count + 1)],
        "trial": range(1, count + 1),
        "seed": 42,
        "optimizer.lr": np.geomspace(0.02, 0.12, count),
        "optimizer.weight_decay": np.geomspace(0.0001, 0.001, count),
        "regularization.mix_prob": np.linspace(0.2, 0.8, count),
        "val_macro_f1": scores,
        "val_accuracy": [score + 0.01 for score in scores],
        "best_epoch": 25,
        "epochs_run": [12 if i in stopped else 25 for i in range(1, count + 1)],
        "stopped_early": [i in stopped for i in range(1, count + 1)],
        "seconds": seconds,
        "device": "Tesla T4",
    })


def make_repeats(*scores):
    return pd.DataFrame({"val_macro_f1": scores})


def test_summary_reports_score_trials_and_time():
    trials = make_trials([0.30, 0.40, 0.99, 0.35], stopped=[3])

    row = summarize_method(trials, make_repeats(0.36, 0.38, 0.40), PARAMETERS)

    assert row["best_val_macro_f1"] == 0.40 and row["best_trial"] == 2
    assert row["trials"] == 4 and row["stopped_early"] == 1
    assert row["minutes_total"] == pytest.approx(4)
    assert row["minutes_until_best"] == pytest.approx(2)
    assert row["best optimizer.lr"] == trials["optimizer.lr"][1]
    assert row["repeat_mean"] == pytest.approx(0.38) and row["repeat_sd"] == pytest.approx(0.02)


def test_small_differences_are_no_clear_winner():
    # Every standard deviation is 0.01, so the limit is 2 x 0.01 x sqrt(2/3) = 0.0163
    result = compare_repeats({
        "grid": make_repeats(0.39, 0.40, 0.41),
        "random": make_repeats(0.40, 0.41, 0.42),
        "current": make_repeats(0.36, 0.37, 0.38),
    })

    assert result["smallest_difference_that_counts"] == pytest.approx(0.02 * math.sqrt(2 / 3))
    assert {(p["first"], p["second"]): p["result"] for p in result["pairs"]} == {
        ("grid", "random"): "no clear winner",
        ("grid", "current"): "grid",
        ("random", "current"): "random",
    }
    assert result["highest_repeat_mean"] == "random"


def test_tukey_p_value_is_stricter_than_the_rule_for_a_narrow_win():
    result = compare_repeats({
        "grid": make_repeats(0.390, 0.400, 0.410),
        "random": make_repeats(0.407, 0.417, 0.427),  # 0.017 higher, just over the limit of 0.0163
        "current": make_repeats(0.290, 0.300, 0.310),
    })
    narrow, clear = result["pairs"][0], result["pairs"][1]

    assert narrow["result"] == "random" and narrow["tukey_p_value"] > 0.05
    assert clear["result"] == "grid" and clear["tukey_p_value"] < 0.001


def test_setting_correlations_skip_stopped_trials_and_the_current_settings():
    trials = {
        "grid": make_trials([0.1, 0.2, 0.3, 0.0], stopped=[4]),
        "current": make_trials([0.9], name="current"),
    }
    result = correlate_settings(trials, PARAMETERS)

    assert result["trials"] == 3
    assert result["optimizer.lr"] == pytest.approx(1)


def test_methods_need_the_same_number_of_repeats():
    with pytest.raises(ValueError):
        compare_repeats({"grid": make_repeats(0.1, 0.2), "random": make_repeats(0.1, 0.2, 0.3)})


def test_would_stop_matches_optuna_itself():
    """Replay random histories through the real pruner and compare every decision."""
    from src.training.optuna_search import run_optuna

    rng = np.random.default_rng(0)
    histories = [np.cumsum(rng.uniform(0, 0.03, 25)) for _ in range(12)]
    epochs_run = []

    def evaluator(parameters, epoch_callback):
        scores = histories[len(epochs_run)]
        epochs_run.append(0)
        for epoch, score in enumerate(scores, start=1):
            epochs_run[-1] = epoch
            if epoch_callback(epoch, score):
                break
        return {"val_macro_f1": scores.max()}

    run_optuna(evaluator, {"x": [1, 2]}, n_trials=12, metric="val_macro_f1",
               startup_trials=4, first_prune_epoch=12, last_epoch=25)

    stopped = would_stop(histories, startup_trials=4, first_prune_epoch=12)
    assert 0 < len(stopped) < 8
    assert epochs_run == [stopped.get(index, 25) for index in range(12)]


def test_a_trial_below_the_median_only_at_the_end_is_not_stopped():
    steady = np.full(25, 0.3)
    late = np.full(25, 0.3)
    late[-1] = 0.5
    assert would_stop([late] * 4 + [steady], startup_trials=4, first_prune_epoch=12) == {}


def write_results(tmp_path):
    """A results folder for all methods, with made-up scores."""
    config = yaml.safe_load(open("configs/tuning_v3.yaml", encoding="utf-8"))
    config["experiment"]["output_dir"] = tmp_path.as_posix()
    path = tmp_path / "tuning.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    rng = np.random.default_rng(1)
    (tmp_path / "histories").mkdir()
    for name, count in (("current", 1), ("grid", 8), ("random", 8), ("optuna", 8)):
        table = make_trials(rng.uniform(0.3, 0.45, count), name, stopped=[6] if name == "optuna" else [])
        table.to_csv(tmp_path / f"{name}_trials.csv", index=False)
        make_repeats(*rng.uniform(0.35, 0.42, 3)).to_csv(tmp_path / f"{name}_repeats.csv", index=False)
        for run, score in zip(table["run"], table["val_macro_f1"]):
            curve = np.linspace(0, score, 25)
            pd.DataFrame({"epoch": range(1, 26), "val_macro_f1": curve * 0.9,
                          "ema_val_macro_f1": curve}).to_csv(
                tmp_path / "histories" / f"{run}.csv", index=False)
    return path


def test_a_method_without_all_its_repeats_is_left_out(tmp_path, capsys):
    path = write_results(tmp_path)
    make_repeats(0.9, 0.9).to_csv(tmp_path / "random_repeats.csv", index=False)
    (tmp_path / "optuna_repeats.csv").unlink()

    _, report = compare_tuning.main(["--config", str(path)])

    assert report["left_out_of_repeat_comparison"] == ["random", "optuna"]
    assert len(report["repeats"]["pairs"]) == 1
    assert report["repeats"]["highest_repeat_mean"] in ("grid", "current")
    assert "random, optuna" in capsys.readouterr().out


def test_command_writes_every_table_and_figure(tmp_path):
    path = write_results(tmp_path)

    table, report = compare_tuning.main(["--config", str(path)])

    assert list(table.index) == ["grid", "random", "optuna", "current"]
    assert report["early_stopping_check"]["grid"]["rank_correlation_epoch_12_vs_final"] == pytest.approx(1)
    assert len(report["repeats"]["pairs"]) == 6
    assert report["left_out_of_repeat_comparison"] == []
    saved = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert saved["repeats"]["highest_repeat_mean"] == report["repeats"]["highest_repeat_mean"]
    for name in ("comparison.csv", "search_progress.png", "repeats.png", "settings_effect.png",
                 "full_run.png"):
        assert (tmp_path / name).stat().st_size > 0
