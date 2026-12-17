import pytest
import torch

from src.evaluation.evaluate_colorization_ensemble import blend_ab


def test_regression_only():

    a = torch.randn(2, 2, 32, 32)
    b = torch.randn_like(a)

    result = blend_ab(a, b, 1.0)

    assert torch.allclose(result, a)


def test_bins_only():

    a = torch.randn(2, 2, 32, 32)
    b = torch.randn_like(a)

    result = blend_ab(a, b, 0.0)

    assert torch.allclose(result, b)


def test_equal_weights():

    a = torch.ones(1, 2, 16, 16)
    b = torch.zeros_like(a)

    result = blend_ab(a, b, 0.5)

    assert torch.allclose(result, a * 0.5)


def test_custom_weights():

    a = torch.ones(1, 2, 16, 16)
    b = torch.zeros_like(a)

    result = blend_ab(a, b, 0.7)

    assert torch.allclose(result, a * 0.7)


def test_output_shape():

    a = torch.randn(4, 2, 64, 64)
    b = torch.randn_like(a)

    result = blend_ab(a, b, 0.3)

    assert result.shape == a.shape


def test_invalid_alpha():

    a = torch.randn(1, 2, 16, 16)

    with pytest.raises(ValueError):
        blend_ab(a, a, 1.5)

    with pytest.raises(ValueError):
        blend_ab(a, a, -0.1)


def test_invalid_shape():

    a = torch.randn(1, 2, 16, 16)
    b = torch.randn(1, 2, 32, 32)

    with pytest.raises(ValueError):
        blend_ab(a, b, 0.5)