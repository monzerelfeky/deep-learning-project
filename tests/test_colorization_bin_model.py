import pytest
import torch

from src.models.transfer import ResNet18Encoder

from src.models.colorization_bins import (
    ResNet18ColorBinUNet,
)


@pytest.fixture
def model():

    encoder = ResNet18Encoder(
        pretrained=False,
        freeze_backbone=False,
    )

    return ResNet18ColorBinUNet(
        encoder=encoder,
        freeze_encoder=True,
    )


def test_color_bin_output_shape(model):

    x = torch.randn(2, 3, 128, 128)

    logits = model(x)

    assert logits.shape == (2, 313, 32, 32)


def test_full_resolution_output(model):

    x = torch.randn(1, 3, 256, 256)

    logits = model(x)

    assert logits.shape == (1, 313, 64, 64)


def test_finite_logits(model):

    x = torch.randn(1, 3, 64, 64)

    logits = model(x)

    assert torch.isfinite(logits).all()


def test_encoder_frozen(model):

    assert all(
        not p.requires_grad
        for p in model.encoder.parameters()
    )


def test_decoder_trainable(model):

    assert all(
        p.requires_grad
        for p in model.head.parameters()
    )


def test_frozen_encoder_eval_mode(model):

    model.train()

    assert not model.encoder.backbone.training


def test_color_bin_decoder_backward(model):

    x = torch.randn(1, 3, 64, 64)

    logits = model(x)

    loss = logits.square().mean()

    loss.backward()

    assert model.head.weight.grad is not None

    assert torch.isfinite(
        model.head.weight.grad
    ).all()

    assert all(
        p.grad is None
        for p in model.encoder.parameters()
    )


def test_ab_prediction(model):

    x = torch.randn(1, 3, 128, 128)

    ab = model.predict_ab(x)

    assert ab.shape == (1, 2, 128, 128)

    assert torch.isfinite(ab).all()


def test_rgb_colorization(model):

    l = torch.rand(1, 1, 128, 128)

    rgb = model.colorize(l)

    assert rgb.shape == (1, 3, 128, 128)

    assert rgb.min() >= 0
    assert rgb.max() <= 1


def test_progressive_unfreezing(model):

    model.set_encoder_stage(1)

    trainable = sum(
        p.numel()
        for p in model.encoder.parameters()
        if p.requires_grad
    )

    assert trainable == 8393728


def test_odd_input_dimensions(model):

    l = torch.rand(1, 1, 127, 131)

    rgb = model.colorize(l)

    assert rgb.shape == (1, 3, 127, 131)