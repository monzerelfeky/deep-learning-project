import pytest
import torch

from src.training.colorization_losses import (
    ColorizationLoss,
)


def make_inputs():

    l = torch.rand(2, 1, 32, 32)

    ab = torch.rand(2, 2, 32, 32) * 0.4 - 0.2

    return l, ab


def test_identical_l1():

    l, ab = make_inputs()

    criterion = ColorizationLoss()

    losses = criterion(ab, ab, l)

    assert losses["total"].item() == 0


def test_positive_l1():

    l, ab = make_inputs()

    criterion = ColorizationLoss()

    losses = criterion(
        torch.zeros_like(ab),
        ab,
        l,
    )

    assert losses["total"].item() > 0


def test_l1_backward():

    l, ab = make_inputs()

    prediction = torch.zeros_like(
        ab,
        requires_grad=True,
    )

    criterion = ColorizationLoss()

    losses = criterion(
        prediction,
        ab,
        l,
    )

    losses["total"].backward()

    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_ssim_identical():

    l, ab = make_inputs()

    criterion = ColorizationLoss(
        l1_weight=1.0,
        ssim_weight=0.1,
    )

    losses = criterion(ab, ab, l)

    assert losses["total"].item() < 1e-5


def test_combined_loss_backward():

    l, ab = make_inputs()

    prediction = torch.zeros_like(
        ab,
        requires_grad=True,
    )

    criterion = ColorizationLoss(
        l1_weight=1.0,
        perceptual_weight=0.1,
        ssim_weight=0.1,
        perceptual_pretrained=False,
    )

    losses = criterion(
        prediction,
        ab,
        l,
    )

    losses["total"].backward()

    assert torch.isfinite(losses["total"])
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()

    assert all(
        p.grad is None
        for p in criterion.perceptual.parameters()
    )


def test_invalid_weights():

    with pytest.raises(ValueError):

        ColorizationLoss(
            l1_weight=0,
            perceptual_weight=0,
            ssim_weight=0,
        )