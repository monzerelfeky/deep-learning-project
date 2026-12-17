"""Tests for the Optuna search on a toy objective (no data, no training)."""

import optuna
import pytest
from optuna.trial import TrialState

from src.training.optuna_search import run_optuna

SPACE = {
    "learning_rate": {"low": 0.02, "high": 0.12, "scale": "log"},
    "mix_prob": {"low": 0.2, "high": 0.8},
    "optimizer": ["sgd", "adamw"],
}


def score(parameters):
    return 1 - abs(parameters["learning_rate"] - 0.05) - abs(parameters["mix_prob"] - 0.4)


def toy_evaluator(parameters, epoch_callback):
    return {"val_macro_f1": score(parameters)}


def search(evaluator=toy_evaluator, n_trials=8, **options):
    return run_optuna(evaluator, SPACE, n_trials=n_trials, metric="val_macro_f1", **options)


def test_values_stay_in_range_and_repeat_with_the_same_seed():
    first, second = search(seed=42), search(seed=42)

    assert [t.params for t in first.trials] == [t.params for t in second.trials]
    assert len(first.trials) == 8
    for trial in first.trials:
        assert 0.02 <= trial.params["learning_rate"] <= 0.12
        assert 0.2 <= trial.params["mix_prob"] <= 0.8
        assert trial.params["optimizer"] in ("sgd", "adamw")


def test_only_the_first_trials_are_random():
    guided = [t.params for t in search(startup_trials=4).trials]
    all_random = [t.params for t in search(startup_trials=100).trials]

    assert guided[:4] == all_random[:4]
    assert all(a != b for a, b in zip(guided[4:], all_random[4:]))


def test_bad_trials_stop_early_but_not_before_the_first_prune_epoch():
    """Trials 1-4 all score 0.5; later ones score 0.1, so they are below the median."""
    epochs_run = []

    def evaluator(parameters, epoch_callback):
        value = 0.5 if len(epochs_run) < 4 else 0.1
        epochs_run.append(0)
        for epoch in range(1, 26):
            epochs_run[-1] = epoch
            if epoch_callback(epoch, value):
                break
        return {"val_macro_f1": value}

    study = search(evaluator, n_trials=6, startup_trials=4, first_prune_epoch=12)

    assert epochs_run == [25, 25, 25, 25, 12, 12]
    assert [t.state for t in study.trials] == [TrialState.COMPLETE] * 4 + [TrialState.PRUNED] * 2
    assert study.best_value == 0.5


def test_a_trial_that_reaches_the_last_epoch_counts_as_finished():
    """Trial 5 falls below the median only at epoch 25, where stopping saves nothing."""
    count = 0

    def evaluator(parameters, epoch_callback):
        nonlocal count
        count += 1
        for epoch in range(1, 26):
            value = 0.5 if epoch == 25 and count < 5 else 0.3
            if epoch_callback(epoch, value):
                break
        return {"val_macro_f1": value}

    study = search(evaluator, n_trials=5, startup_trials=4, first_prune_epoch=12, last_epoch=25)

    assert study.trials[4].state == TrialState.COMPLETE


def test_invalid_ranges_are_rejected():
    space = {"learning_rate": {"low": 0.1, "high": 0.01, "scale": "log"}}
    with pytest.raises(ValueError):
        run_optuna(toy_evaluator, space, n_trials=1, metric="val_macro_f1")


def test_results_are_saved_for_the_optuna_dashboard(tmp_path):
    path = tmp_path / "new_folder" / "optuna.db"
    search(n_trials=2, storage_path=path, study_name="toy")

    loaded = optuna.load_study(study_name="toy", storage=f"sqlite:///{path.as_posix()}")
    assert len(loaded.trials) == 2
