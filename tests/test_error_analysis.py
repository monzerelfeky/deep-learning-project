"""Offline tests for the error analysis and the two EDA steps about crops and policies."""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.data.eda import (
    bird_kept_by_crop,
    black_share,
    center_square,
    color_mix,
    color_shift,
)
from src.evaluation.error_analysis import (
    accuracy_by,
    add_photo_facts,
    bird_group,
    confused_pairs,
    gain_by_size,
    group_table,
    wilson_interval,
)

SPECIES = ["Least Flycatcher", "Acadian Flycatcher", "Herring Gull", "California Gull"]


@pytest.fixture
def facts():
    """Eight photos: two Flycatcher mix-ups, and one gull taken for a flycatcher."""
    predictions = pd.DataFrame({
        "file_name": [f"{i}.jpg" for i in range(8)],
        "label":                 [0, 0, 1, 1, 2, 2, 3, 3],
        "full_photo_prediction": [1, 0, 0, 1, 0, 2, 3, 3],
        "auto_crop_prediction":  [1, 0, 0, 1, 2, 2, 3, 3],
    })
    boxes = {f"{i}.jpg": [0, 0, 10 * (i + 1), 10] for i in range(8)}
    return add_photo_facts(predictions, SPECIES, [(100, 100)] * 8, boxes)


def test_wilson_interval_matches_a_published_value():
    low, high = wilson_interval(8, 10)
    assert (low, high) == pytest.approx((0.490, 0.943), abs=0.001)


def test_bird_group_is_the_last_word():
    assert bird_group("Black throated Blue Warbler") == "Warbler"


def test_photo_facts(facts):
    assert facts.bird_share.tolist() == pytest.approx([0.01 * (i + 1) for i in range(8)])
    assert facts.size_quarter.tolist()[0] == "smallest quarter"
    assert facts.size_quarter.tolist()[-1] == "largest quarter"
    assert facts.full_photo_correct.sum() == 5
    assert facts.auto_crop_correct.sum() == 6


def test_accuracy_by_size(facts):
    table = accuracy_by(facts, "size_quarter").set_index(["size_quarter", "method"])

    assert table.loc[("smallest quarter", "full_photo"), "accuracy_%"] == 50
    assert table.loc[("third quarter", "full_photo"), "accuracy_%"] == 50
    assert table.loc[("third quarter", "auto_crop"), "accuracy_%"] == 100


def test_gain_by_size(facts):
    table = gain_by_size(facts, "val").set_index("size_quarter")

    assert table.loc["smallest quarter", "gain_points"] == 0
    assert table.loc["third quarter", "gain_points"] == 50
    assert table.photos.sum() == 8


def test_group_table_separates_look_alikes_from_other_errors(facts):
    table = group_table(facts).set_index("group")

    assert table.loc["Flycatcher", "full_photo_errors"] == 2
    assert table.loc["Flycatcher", "full_photo_errors_within_group"] == 2
    assert table.loc["Gull", "full_photo_errors"] == 1
    assert table.loc["Gull", "full_photo_errors_within_group"] == 0
    assert table.loc["Gull", "auto_crop_errors"] == 0


def test_confused_pairs_count_both_directions(facts):
    pairs = confused_pairs(facts, "full_photo")

    assert pairs.iloc[0].tolist() == ["Acadian Flycatcher", "Least Flycatcher", 2]


def test_center_square_of_a_window():
    assert center_square((10, 0, 50, 100)) == (10, 30, 40, 40)


def test_the_second_center_crop_cuts_a_wide_bird():
    kept = bird_kept_by_crop([(500, 375)], [(50, 150, 400, 80)]).iloc[0]

    assert kept["box crop, then center crop"] < 0.4
    assert kept["square crop around the box"] > 0.99
    assert kept["full photo, center crop"] > 0.9


def test_black_share_per_policy():
    torch.manual_seed(0)

    assert black_share("bird_safe", draws=50).max() == 0
    assert 0.02 < black_share("basic", draws=50).mean() < 0.1
    assert black_share("strong", draws=200).max() > 0.1


def test_color_mix_ignores_black_fill_and_brightness():
    pixels = np.zeros((10, 10, 3))
    pixels[:5] = (200, 100, 100)

    assert color_mix(pixels) == pytest.approx([50, 25, 25])
    assert color_mix(pixels / 2) == pytest.approx([50, 25, 25])
    assert color_mix(np.zeros((2, 2, 3))) == pytest.approx([100 / 3] * 3)


def test_strong_changes_colors_much_more_than_bird_safe():
    torch.manual_seed(0)
    noise = np.random.default_rng(0).integers(0, 256, (6, 6, 3))
    yellow = np.array([[[230, 200, 40]]])
    photo = Image.fromarray((0.3 * noise + 0.7 * yellow).astype(np.uint8)).resize((64, 64))

    strong, safe = (color_shift(policy, [photo] * 150).max() for policy in ("strong", "bird_safe"))

    assert strong > 2 * safe
