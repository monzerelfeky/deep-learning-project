"""Offline tests for the automatic bird crop (no dataset, no checkpoint)."""

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from src.data.bounding_boxes import crop_square
from src.data.localization import box_from_activation, find_bird_box
from src.evaluation import auto_crop


SETTINGS = {"image_size": 64, "threshold": 0.2, "margin": 0.15, "full_photo_weight": 0.5}
PHOTO_SIZES = [(500, 375), (375, 500), (300, 300), (121, 60), (40, 30)]


class BrightSpotEncoder(nn.Module):
    """The feature map is the photo's brightness on a coarse grid."""

    def forward_features(self, x):
        return nn.functional.avg_pool2d(x - x.amin(), 8)


class BrightSpotModel(nn.Module):
    """Stand-in classifier that "sees" a bird wherever the photo is bright."""

    def __init__(self):
        super().__init__()
        self.encoder = BrightSpotEncoder()
        self.head = nn.Linear(3, 5)

    def forward(self, x):
        return self.head(self.encoder.forward_features(x).mean(dim=(2, 3)))


def photo_with_bird(size, bird):
    """Black photo with a white rectangle (x, y, width, height)."""
    image = Image.new("RGB", size)
    x, y, width, height = bird
    image.paste((255, 255, 255), (x, y, x + width, y + height))
    return image


def test_the_box_covers_the_largest_region_only():
    activation = np.zeros((4, 8))
    activation[1:3, 2:5] = 1.0
    activation[0, 7] = 1.0  # a small distraction

    assert box_from_activation(activation, (800, 400), 0.2) == (200, 100, 300, 200)


def test_a_flat_activation_returns_the_whole_photo():
    assert box_from_activation(np.ones((3, 3)), (90, 60), 0.2) == (0, 0, 90, 60)


@pytest.mark.parametrize("threshold", [0, -0.1, 1.1])
def test_invalid_threshold_is_rejected(threshold):
    with pytest.raises(ValueError, match="threshold"):
        box_from_activation(np.eye(3), (90, 60), threshold)


def test_find_bird_box_finds_a_bright_bird():
    bird = (320, 80, 100, 100)
    box = find_bird_box(BrightSpotModel(), photo_with_bird((500, 375), bird), image_size=128)

    assert auto_crop.box_iou(box, bird) > 0.5


@pytest.mark.parametrize("size", PHOTO_SIZES)
@pytest.mark.parametrize("mode", ["RGB", "L"])
def test_find_bird_box_is_valid_for_any_photo(size, mode):
    noise = np.random.default_rng(0).integers(0, 256, (size[1], size[0]), dtype=np.uint8)
    x, y, width, height = find_bird_box(
        BrightSpotModel(), Image.fromarray(noise).convert(mode), image_size=64
    )

    assert x >= 0 and y >= 0 and width > 0 and height > 0
    assert x + width <= size[0] + 1e-6 and y + height <= size[1] + 1e-6


@pytest.mark.parametrize("size, bird", [
    ((500, 375), (200, 150, 80, 40)),    # middle
    ((500, 375), (0, 0, 60, 90)),        # corner: the square shifts inward
    ((500, 375), (430, 300, 70, 75)),    # opposite corner
    ((375, 500), (10, 20, 350, 120)),    # nearly as wide as the photo
    ((500, 375), (0, 0, 500, 375)),      # fills the photo
])
def test_crop_square_keeps_the_whole_bird(size, bird):
    white_pixels = np.asarray(photo_with_bird(size, bird)).sum()
    crop = crop_square(photo_with_bird(size, bird), bird, margin=0.15)

    assert np.asarray(crop).sum() == white_pixels
    if max(bird[2:]) * 1.3 <= min(size):
        assert abs(crop.width - crop.height) <= 1


@pytest.mark.parametrize("bbox, margin", [
    ((0, 0, 0, 10), 0.1), ((0, 0, float("nan"), 10), 0.1), ((0, 0, 10, 10), -0.1),
])
def test_crop_square_rejects_invalid_input(bbox, margin):
    with pytest.raises(ValueError):
        crop_square(Image.new("RGB", (50, 50)), bbox, margin)


def test_predict_photos_averages_both_views():
    torch.manual_seed(0)
    photos = [photo_with_bird(size, (5, 5, 20, 15)) for size in PHOTO_SIZES]

    results = auto_crop.predict_photos(BrightSpotModel().eval(), photos, SETTINGS, batch_size=2)

    assert results["auto_crop"].shape == (5, 5)
    assert results["boxes"].shape == (5, 4)
    np.testing.assert_allclose(results["auto_crop"].sum(axis=1), 1, rtol=1e-5)
    np.testing.assert_allclose(
        results["auto_crop"], (results["full_photo"] + results["bird_crop"]) / 2
    )


def test_box_iou():
    assert auto_crop.box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert auto_crop.box_iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0
    assert auto_crop.box_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3)


def test_paired_difference_counts_changed_photos():
    before = np.array([True, True, False, False, False] * 20)
    after = np.array([True, False, True, True, False] * 20)

    result = auto_crop.paired_difference(before, after, samples=500)

    assert result["points"] == 20
    assert (result["photos_fixed"], result["photos_broken"]) == (40, 20)
    assert result["interval_95"][0] < 20 < result["interval_95"][1]


def test_the_test_set_is_scored_only_once(tmp_path):
    (tmp_path / "test_metrics.json").write_text("{}")

    with pytest.raises(SystemExit, match="already scored"):
        auto_crop.main(["--split", "test", "--out", str(tmp_path)])


def test_frozen_settings():
    settings = auto_crop.load_settings()

    assert (settings["threshold"], settings["margin"], settings["full_photo_weight"]) == (0.2, 0.15, 0.5)
    assert "resnet18_enhanced_strong_regularization" in settings["checkpoint"]
