import pytest
import torch
import torch.nn.functional as F

from src.training.colorization_losses import (
    ColorizationLoss,
    chroma_weighted_l1,
)

from src.evaluation.colorization_metrics import (
    compute_colorization_metrics,
)


def test_alpha_zero_matches_original_l1():
    prediction = torch.rand(2, 2, 16, 16)
    target = torch.rand_like(prediction)

    actual = chroma_weighted_l1(
        prediction,
        target,
        alpha=0.0,
    )

    expected = F.l1_loss(prediction, target)

    assert torch.allclose(actual, expected)


def test_identical_prediction_has_zero_loss():
    target = torch.rand(2, 2, 16, 16)

    loss = chroma_weighted_l1(
        target,
        target,
        alpha=5.0,
    )

    assert loss.item() == 0.0


def test_colorful_pixels_receive_higher_weight():
    target = torch.zeros(1, 2, 1, 2)
    target[:, 0, 0, 1] = 0.8

    neutral_error = target.clone()
    neutral_error[:, 0, 0, 0] += 0.1

    colorful_error = target.clone()
    colorful_error[:, 0, 0, 1] += 0.1

    neutral_loss = chroma_weighted_l1(
        neutral_error,
        target,
        alpha=5.0,
    )

    colorful_loss = chroma_weighted_l1(
        colorful_error,
        target,
        alpha=5.0,
    )

    assert colorful_loss > neutral_loss


def test_chroma_loss_supports_backpropagation():
    prediction = torch.rand(
        2, 2, 16, 16,
        requires_grad=True,
    )

    target = torch.rand_like(prediction)

    loss = chroma_weighted_l1(
        prediction,
        target,
        alpha=5.0,
    )

    loss.backward()

    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad.abs().sum() > 0


def test_negative_alpha_is_rejected():
    with pytest.raises(ValueError):
        ColorizationLoss(chroma_alpha=-1.0)


def test_combined_loss_uses_weighted_l1():
    prediction = torch.zeros(2, 2, 16, 16)
    target = torch.rand_like(prediction)
    l = torch.rand(2, 1, 16, 16)

    criterion = ColorizationLoss(
        chroma_alpha=5.0,
    )

    losses = criterion(prediction, target, l)

    assert torch.allclose(
        losses["total"],
        losses["chroma_l1"],
    )

    assert torch.allclose(
        losses["l1"],
        F.l1_loss(prediction, target),
    )


def test_identical_images_have_correct_chroma():
    rgb = torch.rand(2, 3, 16, 16)

    metrics = compute_colorization_metrics(
        rgb,
        rgb,
    )

    assert torch.allclose(
        metrics["chroma_mae"],
        torch.zeros(2),
        atol=1e-5,
    )

    assert torch.allclose(
        metrics["chroma_ratio"],
        torch.ones(2),
        atol=1e-5,
    )


def test_grayscale_has_lower_chroma_ratio():
    target = torch.zeros(1, 3, 16, 16)
    target[:, 0] = 1.0

    prediction = torch.full_like(target, 0.5)

    metrics = compute_colorization_metrics(
        prediction,
        target,
    )

    assert metrics["chroma_ratio"].item() < 1.0
    assert metrics["chroma_mae"].item() > 0