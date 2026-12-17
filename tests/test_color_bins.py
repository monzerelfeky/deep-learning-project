import pytest
import torch

from src.data.color_bins import LABColorBins


def test_load_color_bins():

    bins = LABColorBins()

    assert bins.centers.shape == (313, 2)
    assert bins.num_bins == 313


def test_encoding_shape():

    bins = LABColorBins()

    ab = torch.zeros(2, 2, 16, 16)

    indices, weights = bins.encode(ab)

    assert indices.shape == (2, 5, 16, 16)
    assert weights.shape == (2, 5, 16, 16)


def test_encoding_weights_sum_to_one():

    bins = LABColorBins()

    ab = torch.rand(2, 2, 8, 8) - 0.5

    indices, weights = bins.encode(ab)

    assert torch.allclose(
        weights.sum(dim=1),
        torch.ones(2, 8, 8),
        atol=1e-6,
    )

    assert indices.min() >= 0
    assert indices.max() < 313


def test_nearest_color_center():

    bins = LABColorBins()

    index = 100

    ab = (
        bins.centers[index]
        .reshape(1, 2, 1, 1)
        / 128.0
    )

    indices, weights = bins.encode(ab)

    assert indices[0, 0, 0, 0] == index


def test_decoding_shape():

    bins = LABColorBins()

    logits = torch.randn(2, 313, 16, 16)

    ab = bins.decode(
        logits,
        output_size=(64, 64),
    )

    assert ab.shape == (2, 2, 64, 64)
    assert torch.isfinite(ab).all()


def test_confident_prediction():

    bins = LABColorBins()

    index = 100

    logits = torch.full(
        (1, 313, 4, 4),
        -20.0,
    )

    logits[:, index] = 20.0

    ab = bins.decode(logits)

    expected = (
        bins.centers[index]
        .reshape(1, 2, 1, 1)
        / 128.0
    ).expand_as(ab)

    assert torch.allclose(
        ab,
        expected,
        atol=1e-5,
    )


def test_decoding_backpropagation():

    bins = LABColorBins()

    logits = torch.randn(
        1, 313, 8, 8,
        requires_grad=True,
    )

    ab = bins.decode(logits)

    loss = ab.square().mean()

    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_target_reconstruction():

    bins = LABColorBins()

    ab = torch.zeros(2, 2, 8, 8)

    indices, weights = bins.encode(ab)

    reconstructed = bins.reconstruct_targets(
        indices,
        weights,
    )

    assert reconstructed.shape == ab.shape

    assert (
        reconstructed - ab
    ).abs().mean() < 0.05


def test_invalid_temperature():

    bins = LABColorBins()

    logits = torch.zeros(1, 313, 4, 4)

    with pytest.raises(ValueError):

        bins.decode(
            logits,
            temperature=0,
        )


def test_invalid_input_shape():

    bins = LABColorBins()

    with pytest.raises(ValueError):

        bins.encode(
            torch.zeros(1, 3, 8, 8)
        )