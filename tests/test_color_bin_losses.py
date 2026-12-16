import math

import pytest
import torch
import torch.nn.functional as F

from src.data.color_bins import (
    LABColorBins,
    prepare_color_bin_targets,
)

from src.training.color_bin_losses import (
    ColorBinLoss,
)


def test_uniform_prediction():

    criterion = ColorBinLoss()

    logits = torch.zeros(1, 313, 4, 4)

    indices = torch.zeros(
        1, 1, 4, 4,
        dtype=torch.long,
    )

    weights = torch.ones(1, 1, 4, 4)

    losses = criterion(
        logits,
        indices,
        weights,
    )

    assert losses["total"].item() == pytest.approx(
        math.log(313),
        abs=1e-5,
    )


def test_confident_correct_prediction():

    criterion = ColorBinLoss()

    logits = torch.full(
        (1, 313, 4, 4),
        -20.0,
    )

    logits[:, 100] = 20.0

    indices = torch.full(
        (1, 1, 4, 4),
        100,
        dtype=torch.long,
    )

    weights = torch.ones(1, 1, 4, 4)

    losses = criterion(
        logits,
        indices,
        weights,
    )

    assert losses["total"].item() < 1e-5


def test_weighted_loss():

    class_weights = torch.ones(313)

    class_weights[100] = 5.0

    criterion = ColorBinLoss(
        class_weights=class_weights
    )

    logits = torch.zeros(1, 313, 4, 4)

    indices = torch.full(
        (1, 1, 4, 4),
        100,
        dtype=torch.long,
    )

    weights = torch.ones(1, 1, 4, 4)

    losses = criterion(
        logits,
        indices,
        weights,
    )

    assert losses["total"].item() == pytest.approx(
        5.0 * math.log(313),
        abs=1e-4,
    )


def test_unweighted_matches_dense_ce():

    criterion = ColorBinLoss()

    logits = torch.randn(2, 313, 8, 8)

    bins = LABColorBins()

    ab = torch.rand(2, 2, 8, 8) - 0.5

    indices, weights = bins.encode(ab)

    dense_targets = torch.zeros_like(logits)

    dense_targets.scatter_add_(
        1,
        indices,
        weights,
    )

    expected = -(
        dense_targets
        * F.log_softmax(logits, dim=1)
    ).sum(dim=1).mean()

    actual = criterion(
        logits,
        indices,
        weights,
    )["total"]

    assert torch.allclose(
        actual,
        expected,
        atol=1e-6,
    )


def test_soft_target_backpropagation():

    criterion = ColorBinLoss()

    bins = LABColorBins()

    logits = torch.randn(
        2, 313, 8, 8,
        requires_grad=True,
    )

    ab = torch.rand(2, 2, 8, 8) - 0.5

    indices, weights = bins.encode(ab)

    loss = criterion(
        logits,
        indices,
        weights,
    )["total"]

    loss.backward()

    assert logits.grad is not None

    assert torch.isfinite(logits.grad).all()

    assert logits.grad.abs().sum() > 0


def test_target_preparation():

    bins = LABColorBins()

    ab = torch.rand(2, 2, 256, 256) - 0.5

    indices, weights = prepare_color_bin_targets(
        ab,
        bins,
        output_size=(64, 64),
    )

    assert indices.shape == (2, 5, 64, 64)

    assert weights.shape == (2, 5, 64, 64)

    assert torch.allclose(
        weights.sum(dim=1),
        torch.ones(2, 64, 64),
        atol=1e-6,
    )


def test_invalid_class_weights():

    with pytest.raises(ValueError):

        ColorBinLoss(
            class_weights=torch.ones(200)
        )


def test_negative_class_weights():

    weights = torch.ones(313)

    weights[0] = -1

    with pytest.raises(ValueError):

        ColorBinLoss(
            class_weights=weights
        )


def test_invalid_target_resolution():

    criterion = ColorBinLoss()

    logits = torch.zeros(1, 313, 8, 8)

    indices = torch.zeros(
        1, 5, 4, 4,
        dtype=torch.long,
    )

    weights = torch.ones(1, 5, 4, 4) / 5

    with pytest.raises(ValueError):

        criterion(
            logits,
            indices,
            weights,
        )