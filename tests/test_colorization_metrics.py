import pytest
import torch

from src.evaluation.colorization_metrics import (
    compute_colorization_metrics,
    ColorizationMetricTracker,
)


def test_identical_images():

    rgb = torch.rand(2, 3, 32, 32)

    metrics = compute_colorization_metrics(
        rgb,
        rgb,
    )

    assert metrics["mae"].max() < 1e-6
    assert metrics["mse"].max() < 1e-6
    assert metrics["psnr"].min() >= 99
    assert metrics["ssim"].min() > 0.999
    assert metrics["delta_e"].max() < 1e-5


def test_different_images():

    prediction = torch.zeros(2, 3, 32, 32)
    target = torch.ones(2, 3, 32, 32)

    metrics = compute_colorization_metrics(
        prediction,
        target,
    )

    assert torch.allclose(
        metrics["mae"],
        torch.ones(2),
    )

    assert torch.allclose(
        metrics["mse"],
        torch.ones(2),
    )

    assert metrics["psnr"].abs().max() < 1e-6
    assert metrics["ssim"].max() < 0.01
    assert metrics["delta_e"].min() > 90


def test_metric_shapes():

    prediction = torch.rand(4, 3, 32, 32)
    target = torch.rand(4, 3, 32, 32)

    metrics = compute_colorization_metrics(
        prediction,
        target,
    )

    for values in metrics.values():

        assert values.shape == (4,)
        assert torch.isfinite(values).all()


def test_tracker_weighted_average():

    prediction = torch.rand(5, 3, 32, 32)
    target = torch.rand(5, 3, 32, 32)

    tracker = ColorizationMetricTracker()

    tracker.update(
        prediction[:3],
        target[:3],
    )

    tracker.update(
        prediction[3:],
        target[3:],
    )

    expected = compute_colorization_metrics(
        prediction,
        target,
    )

    actual = tracker.compute()

    assert tracker.count == 5

    for name, values in expected.items():

        assert actual[name] == pytest.approx(
            values.mean().item(),
            abs=1e-5,
        )


def test_empty_tracker():

    tracker = ColorizationMetricTracker()

    with pytest.raises(RuntimeError):

        tracker.compute()