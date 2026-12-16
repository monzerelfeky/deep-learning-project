"""Offline tests for the automatic bird crop (no dataset, no checkpoint)."""

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from src.data.bounding_boxes import crop_square
from src.data.localization import box_from_activation, find_bird_box
from src.data.transforms import get_normalization, get_transforms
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


def test_the_zoomed_view_is_the_square_crop_around_the_found_bird():
    model = BrightSpotModel()
    photo = photo_with_bird((500, 375), (320, 80, 100, 100))

    full, zoomed, box = auto_crop.prepare_views(model, photo, SETTINGS)

    assert box == find_bird_box(model, photo, SETTINGS["threshold"], SETTINGS["image_size"])
    crop = crop_square(photo, box, SETTINGS["margin"]).resize((64, 64), Image.BILINEAR)
    mean, std = (torch.tensor(v)[:, None, None] for v in get_normalization("resnet18"))
    expected = torch.from_numpy(np.array(crop)).permute(2, 0, 1) / 255
    torch.testing.assert_close(zoomed * std + mean, expected, atol=0.01, rtol=0)
    torch.testing.assert_close(full, get_transforms("resnet18", image_size=64)(photo))


def test_predict_photos_returns_each_view_and_their_weighted_average():
    torch.manual_seed(0)
    model = BrightSpotModel().eval()
    photos = [photo_with_bird(size, (5, 5, 20, 15)) for size in PHOTO_SIZES]

    results = auto_crop.predict_photos(
        model, photos, {**SETTINGS, "full_photo_weight": 0.75}, batch_size=2
    )

    assert results["boxes"].shape == (5, 4)
    for i, photo in enumerate(photos):
        full, zoomed, _ = auto_crop.prepare_views(model, photo, SETTINGS)
        with torch.inference_mode():
            first, second = model(torch.stack([full, zoomed])).softmax(dim=1).numpy()
        np.testing.assert_allclose(results["full_photo"][i], first, rtol=1e-4)
        np.testing.assert_allclose(results["bird_crop"][i], second, rtol=1e-4)
        np.testing.assert_allclose(results["auto_crop"][i], 0.75 * first + 0.25 * second, rtol=1e-4)


def test_box_iou():
    assert auto_crop.box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert auto_crop.box_iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0
    assert auto_crop.box_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3)


def test_paired_difference():
    before = np.array([True, True, False, False, False] * 20)
    after = np.array([True, False, True, True, False] * 20)

    result = auto_crop.paired_difference(before, after)

    assert result["points"] == 20
    assert (result["photos_fixed"], result["photos_broken"]) == (40, 20)
    # Normal approximation: 20 +- 1.96 * 100 * sqrt((0.6 - 0.2 ** 2) / 100)
    assert result["interval_95"] == pytest.approx([5.3, 34.7], abs=1.5)


def test_paired_difference_is_zero_wide_without_changes():
    answers = np.array([True, False] * 50)

    assert auto_crop.paired_difference(answers, answers)["interval_95"] == [0, 0]


def test_report_counts_a_gain_as_positive():
    right, wrong = np.array([0.9, 0.1]), np.array([0.2, 0.8])
    results = {
        "full_photo": np.stack([right, wrong, wrong, wrong]),
        "bird_crop": np.stack([right, right, right, wrong]),
        "auto_crop": np.stack([right, right, right, wrong]),
        "boxes": np.array([[0, 0, 10, 10]] * 4),
    }
    labels = np.zeros(4, dtype=int)

    report, overlaps = auto_crop.build_report(results, labels, [(0, 0, 10, 10)] * 2 + [(5, 0, 10, 10)] * 2)

    assert report["full_photo"]["accuracy"] == 0.25
    assert report["auto_crop"]["accuracy"] == 0.75
    assert report["auto_crop_vs_full_photo"]["points"] == 50
    assert report["auto_crop_vs_full_photo"]["photos_fixed"] == 2
    assert overlaps == pytest.approx([1, 1, 1 / 3, 1 / 3])


@pytest.mark.parametrize("existing", ["test_metrics.json", "test_predictions.csv"])
def test_the_test_set_is_scored_only_once(monkeypatch, tmp_path, existing):
    def must_not_run(*args, **kwargs):
        raise AssertionError("The guard let a second test run through")

    monkeypatch.setattr(auto_crop, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(auto_crop, "load_resnet18", must_not_run)
    monkeypatch.setattr(auto_crop, "load_partitions", must_not_run)
    (tmp_path / existing).write_text("")

    with pytest.raises(SystemExit, match="already scored"):
        auto_crop.main(["--split", "test"])


def test_frozen_settings():
    assert auto_crop.load_settings() == {
        "checkpoint": "checkpoints/resnet18/resnet18_enhanced_strong_regularization/best_model.pt",
        "image_size": 384,
        "threshold": 0.2,
        "margin": 0.15,
        "full_photo_weight": 0.5,
    }
