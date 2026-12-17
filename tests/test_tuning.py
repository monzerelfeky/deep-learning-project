
import pytest

from src.training.tuning import (
    load_tuning_config,
    generate_candidates,
    run_tuning,
)


@pytest.fixture
def config():
    return {
        "experiment": {"seed": 42},
        "tuning": {
            "metric": "val_macro_f1",
            "mode": "maximize",
            "strategies": {
                "grid": {
                    "learning_rate": [0.001, 0.0003],
                    "batch_size": [8],
                },
                "random": {
                    "n_iter": 2,
                    "learning_rate": [0.001, 0.0003, 0.0001],
                    "batch_size": [8],
                },
            },
        },
        "training": {},
        "model": {},
        "data": {},
    }


def test_generate_grid_candidates(config):
    candidates = generate_candidates(config, strategy="grid")

    assert len(candidates) == 2
    assert candidates[0]["learning_rate"] == 0.001
    assert candidates[1]["learning_rate"] == 0.0003


def test_generate_random_candidates(config):
    candidates = generate_candidates(config, strategy="random")

    assert len(candidates) == 2


def test_max_trials_limits_candidates(config):
    candidates = generate_candidates(
        config,
        strategy="grid",
        max_trials=1,
    )

    assert len(candidates) == 1


def test_run_tuning_selects_best_trial(config, tmp_path):
    config_path = tmp_path / "tuning.yaml"

    import yaml

    with open(config_path, "w") as file:
        yaml.safe_dump(config, file)

    def evaluator(params):
        scores = {
            0.001: 0.70,
            0.0003: 0.90,
        }

        return {"val_macro_f1": scores[params["learning_rate"]]}

    results = run_tuning(
        evaluator=evaluator,
        strategy="grid",
        config_path=str(config_path),
    )

    assert len(results["results"]) == 2
    assert results["best_score"] == 0.90
    assert results["best_params"]["learning_rate"] == 0.0003


def test_run_tuning_selects_lowest_metric(tmp_path):
    import yaml

    config = {
        "experiment": {"seed": 42},
        "tuning": {
            "metric": "val_loss",
            "mode": "minimize",
            "strategies": {
                "grid": {"learning_rate": [0.001, 0.0003]},
            },
        },
        "training": {},
        "model": {},
        "data": {},
    }

    config_path = tmp_path / "tuning.yaml"

    with open(config_path, "w") as file:
        yaml.safe_dump(config, file)

    def evaluator(params):
        return {
            "val_loss": 2.0 if params["learning_rate"] == 0.001 else 1.0
        }

    results = run_tuning(
        evaluator=evaluator,
        strategy="grid",
        config_path=str(config_path),
    )

    assert results["best_score"] == 1.0
    assert results["best_params"]["learning_rate"] == 0.0003


def range_config(**options):
    return {
        "experiment": {"seed": 42},
        "tuning": {"strategies": {"random": {
            "n_iter": 50,
            "learning_rate": {"low": 0.0001, "high": 0.1, "scale": "log"},
            "mix_prob": {"low": 0.2, "high": 0.8},
            "optimizer": ["sgd", "adamw"],
            **options,
        }}},
    }


def test_random_search_draws_new_values_from_a_range():
    candidates = generate_candidates(range_config(), "random")

    assert len(candidates) == 50
    assert len({c["learning_rate"] for c in candidates}) == 50
    assert all(0.0001 <= c["learning_rate"] <= 0.1 for c in candidates)
    assert all(0.2 <= c["mix_prob"] <= 0.8 for c in candidates)
    assert {c["optimizer"] for c in candidates} == {"sgd", "adamw"}

    # A log scale gives small and large values equal chances: about half are below 0.003
    assert 15 <= sum(c["learning_rate"] < 0.00316 for c in candidates) <= 35


def test_random_ranges_repeat_with_the_same_seed():
    config = range_config()
    candidates = generate_candidates(config, "random")

    assert generate_candidates(config, "random") == candidates
    assert generate_candidates(config, "random", max_trials=3) == candidates[:3]

    config["experiment"]["seed"] = 43
    assert generate_candidates(config, "random") != candidates


@pytest.mark.parametrize("values", [
    {"low": 0.1, "high": 0.01},
    {"low": 0, "high": 1, "scale": "log"},
    {"low": 0.1, "high": 1, "scale": "cubic"},
    {"low": "1e-4", "high": 1},
    {"low": 0.1},
])
def test_invalid_ranges_are_rejected(values):
    with pytest.raises(ValueError):
        generate_candidates(range_config(learning_rate=values), "random")


def test_grid_search_rejects_ranges():
    config = range_config()
    config["tuning"]["strategies"]["grid"] = {"mix_prob": {"low": 0.2, "high": 0.8}}
    with pytest.raises(ValueError):
        generate_candidates(config, "grid")


def test_first_tuning_config_still_gives_the_recorded_trials():
    """configs/tuning.yaml produced outputs/results/random_results.csv."""
    config = load_tuning_config("configs/tuning.yaml")

    trials = generate_candidates(config, "random")

    assert len(generate_candidates(config, "grid")) == 12
    assert [(t["learning_rate"], t["weight_decay"], t["use_augmentation"]) for t in trials] == [
        (0.0001, 0.0001, False), (0.001, 0.0, True), (0.001, 0.0, False), (0.0003, 0.0, False),
    ]
