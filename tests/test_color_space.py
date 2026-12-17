import torch

from src.data.color_space import (
    rgb_to_normalized_lab,
    normalized_lab_to_rgb,
    prepare_encoder_input,
)


def test_single_image_shapes():
    rgb = torch.rand(3, 64, 64)

    l, ab = rgb_to_normalized_lab(rgb)

    assert l.shape == (1, 64, 64)
    assert ab.shape == (2, 64, 64)


def test_batch_shapes():
    rgb = torch.rand(4, 3, 64, 64)

    l, ab = rgb_to_normalized_lab(rgb)

    assert l.shape == (4, 1, 64, 64)
    assert ab.shape == (4, 2, 64, 64)


def test_normalized_ranges():
    rgb = torch.rand(4, 3, 64, 64)

    l, ab = rgb_to_normalized_lab(rgb)

    assert l.min() >= -1e-5
    assert l.max() <= 1.00001

    assert ab.min() >= -1.0
    assert ab.max() <= 1.0


def test_rgb_round_trip():
    rgb = torch.rand(4, 3, 64, 64)

    l, ab = rgb_to_normalized_lab(rgb)

    reconstructed = normalized_lab_to_rgb(l, ab)

    assert reconstructed.shape == rgb.shape

    error = (rgb - reconstructed).abs().mean()

    assert error.item() < 1e-4


def test_encoder_input_single():
    l = torch.rand(1, 64, 64)

    encoder_input = prepare_encoder_input(l)

    assert encoder_input.shape == (3, 64, 64)
    assert torch.isfinite(encoder_input).all()


def test_encoder_input_batch():
    l = torch.rand(4, 1, 64, 64)

    encoder_input = prepare_encoder_input(l)

    assert encoder_input.shape == (4, 3, 64, 64)
    assert torch.isfinite(encoder_input).all()


def test_differentiable_reconstruction():
    l = torch.full((2, 1, 32, 32), 0.5)

    ab = torch.zeros(
        2, 2, 32, 32,
        requires_grad=True,
    )

    rgb = normalized_lab_to_rgb(l, ab)

    loss = rgb.mean()
    loss.backward()

    assert ab.grad is not None
    assert torch.isfinite(ab.grad).all()
    assert ab.grad.abs().sum() > 0