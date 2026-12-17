import pytest
import torch

from src.evaluation.evaluate_bin_ensemble import (
    blend_bins,
    predict_bins,
    BETAS,
)


def test_unweighted_only():

    a = torch.randn(2, 2, 32, 32)
    b = torch.randn_like(a)

    result = blend_bins(a, b, 0.0)

    assert torch.allclose(result, a)


def test_weighted_only():

    a = torch.randn(2, 2, 32, 32)
    b = torch.randn_like(a)

    result = blend_bins(a, b, 1.0)

    assert torch.allclose(result, b)


def test_equal_blending():

    a = torch.ones(1, 2, 16, 16)
    b = torch.zeros_like(a)

    result = blend_bins(a, b, 0.5)

    assert torch.allclose(result, a * 0.5)


def test_small_weighted_contribution():

    a = torch.zeros(1, 2, 16, 16)
    b = torch.ones_like(a)

    result = blend_bins(a, b, 0.1)

    assert torch.allclose(result, b * 0.1)


def test_identical_predictions():

    a = torch.randn(2, 2, 32, 32)

    for beta in BETAS:
        result = blend_bins(a, a, beta)
        assert torch.allclose(result, a, atol=1e-6)


def test_invalid_beta():

    a = torch.randn(1, 2, 16, 16)

    with pytest.raises(ValueError):
        blend_bins(a, a, -0.1)

    with pytest.raises(ValueError):
        blend_bins(a, a, 1.1)


def test_invalid_shape():

    a = torch.randn(1, 2, 16, 16)
    b = torch.randn(1, 2, 32, 32)

    with pytest.raises(ValueError):
        blend_bins(a, b, 0.5)


def test_invalid_temperature():

    with pytest.raises(ValueError):
        predict_bins(None, None, 0, (32, 32))


def test_beta_configuration():

    assert len(BETAS) == 14
    assert BETAS == sorted(set(BETAS))
    assert BETAS[0] == 0.0
    assert BETAS[-1] == 1.0