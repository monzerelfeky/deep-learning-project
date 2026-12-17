"""
Optuna search: like random search, but it learns from the trials so far.

* Sampler (TPE): the first startup_trials are random. After that, each trial
  uses values that resemble the better trials more than the worse ones.
* Pruner (median rule): from first_prune_epoch on, a trial stops early if its best
  score so far is below the median score of the finished trials at that epoch.
  It starts once startup_trials trials have finished.
"""

from pathlib import Path

import optuna

from src.training.tuning import check_range, is_range


class StopSecondTrial(optuna.pruners.BasePruner):
    """Always stops trial 2, so a quick check covers early stopping too."""

    def prune(self, study, trial):
        return trial.number == 1


def suggest_parameters(trial, space):
    """Ask Optuna for one value per hyperparameter."""
    parameters = {}

    for name, values in space.items():
        if is_range(values):
            check_range(name, values)
            parameters[name] = trial.suggest_float(
                name, values["low"], values["high"],
                log=values.get("scale", "linear") == "log",
            )
        else:
            parameters[name] = trial.suggest_categorical(name, values)

    return parameters


def run_optuna(evaluator, space, n_trials, metric, seed=42, startup_trials=4,
               first_prune_epoch=12, last_epoch=None, storage_path=None,
               study_name="optuna", pruner=None):
    """
    Maximize a metric over a search space and return the finished Optuna study.

    evaluator(parameters, epoch_callback) trains one model and returns its metrics.
    It must call epoch_callback(epoch, score) after each epoch and stop if that
    returns True. A trial that reaches last_epoch always counts as finished.
    """
    if pruner is None:
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=startup_trials,
            n_warmup_steps=first_prune_epoch,
        )

    storage = None
    if storage_path is not None:
        Path(storage_path).parent.mkdir(parents=True, exist_ok=True)
        storage = f"sqlite:///{Path(storage_path).as_posix()}"

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=startup_trials),
        pruner=pruner,
        storage=storage,
        study_name=study_name,
    )

    def objective(trial):
        stopped = False

        def epoch_callback(epoch, score):
            nonlocal stopped
            trial.report(score, step=epoch)
            stopped = epoch != last_epoch and trial.should_prune()
            return stopped

        metrics = evaluator(suggest_parameters(trial, space), epoch_callback=epoch_callback)

        if stopped:
            raise optuna.TrialPruned()

        return metrics[metric]

    study.optimize(objective, n_trials=n_trials)
    return study
