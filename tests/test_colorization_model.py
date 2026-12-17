import torch

from src.models.transfer import ResNet18Encoder
from src.models.colorization import ResNet18UNet


def make_model(frozen=True):

    encoder = ResNet18Encoder(
        pretrained=False,
        freeze_backbone=frozen,
    )

    return ResNet18UNet(
        encoder=encoder,
        freeze_encoder=frozen,
    )


def test_output_shape():

    model = make_model()
    model.eval()

    x = torch.rand(2, 3, 64, 64)

    with torch.no_grad():
        output = model(x)

    assert output.shape == (2, 2, 64, 64)


def test_output_range():

    model = make_model()
    model.eval()

    x = torch.rand(1, 3, 64, 64)

    with torch.no_grad():
        output = model(x)

    assert torch.isfinite(output).all()
    assert output.min() >= -1
    assert output.max() <= 1


def test_encoder_frozen():

    model = make_model(frozen=True)

    assert not any(
        p.requires_grad
        for p in model.encoder.parameters()
    )


def test_decoder_trainable():

    model = make_model()

    assert all(
        p.requires_grad
        for p in model.decoder1.parameters()
    )


def test_frozen_batchnorm():

    model = make_model(frozen=True)

    model.train()

    for module in model.encoder.modules():

        if isinstance(module, torch.nn.BatchNorm2d):

            assert not module.training


def test_progressive_unfreezing():

    model = make_model()

    counts = []

    for stage in range(4):

        model.set_encoder_stage(stage)

        counts.append(
            sum(
                p.numel()
                for p in model.encoder.parameters()
                if p.requires_grad
            )
        )

    assert counts[0] == 0

    assert (
        counts[0]
        < counts[1]
        < counts[2]
        < counts[3]
    )


def test_decoder_backward():

    model = make_model(frozen=True)

    x = torch.rand(2, 3, 64, 64)

    prediction = model(x)

    target = torch.rand_like(prediction)

    loss = (
        prediction - target
    ).abs().mean()

    loss.backward()

    assert model.output_head[0].weight.grad is not None

    assert all(
        p.grad is None
        for p in model.encoder.parameters()
    )


def test_rgb_colorization():

    model = make_model()
    model.eval()

    l = torch.rand(2, 1, 64, 64)

    with torch.no_grad():
        rgb = model.colorize(l)

    assert rgb.shape == (2, 3, 64, 64)

    assert torch.isfinite(rgb).all()
    assert rgb.min() >= 0
    assert rgb.max() <= 1


def test_odd_input_dimensions():

    model = make_model()
    model.eval()

    x = torch.rand(1, 3, 65, 79)

    with torch.no_grad():
        output = model(x)

    assert output.shape == (1, 2, 65, 79)