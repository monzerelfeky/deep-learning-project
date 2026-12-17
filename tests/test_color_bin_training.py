import pytest
import torch

from src.models.transfer import ResNet18Encoder

from src.models.colorization_bins import (
    ResNet18ColorBinUNet,
)

from src.training.color_bin_losses import (
    ColorBinLoss,
)

from src.training.color_bin_training import (
    compute_bin_accuracy,
    run_color_bin_epoch,
)

from src.data.color_space import (
    rgb_to_normalized_lab,
    prepare_encoder_input,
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


@pytest.fixture
def loader():

    rgb = torch.rand(2, 3, 64, 64)

    l, ab = rgb_to_normalized_lab(rgb)

    return [{
        "rgb": rgb,
        "l": l,
        "ab": ab,
        "encoder_input": prepare_encoder_input(l),
    }]


def test_bin_accuracy_perfect():

    logits = torch.zeros(1, 313, 4, 4)

    logits[:, 100] = 10

    targets = torch.full(
        (1, 5, 4, 4),
        100,
        dtype=torch.long,
    )

    top1, top5, total = compute_bin_accuracy(
        logits,
        targets,
    )

    assert top1 == total
    assert top5 == total


def test_bin_accuracy_incorrect():

    logits = torch.zeros(1, 313, 4, 4)

    logits[:, 10] = 10

    targets = torch.full(
        (1, 5, 4, 4),
        100,
        dtype=torch.long,
    )

    top1, _, total = compute_bin_accuracy(
        logits,
        targets,
    )

    assert top1 == 0
    assert total == 16


def test_training_epoch(model, loader):

    criterion = ColorBinLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0003,
    )

    before = model.head.weight.detach().clone()

    metrics = run_color_bin_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        device="cpu",
        optimizer=optimizer,
        compute_metrics=False,
    )

    assert metrics["loss_total"] > 0

    assert metrics["samples"] == 2

    assert not torch.equal(
        before,
        model.head.weight.detach(),
    )


def test_encoder_remains_unchanged(model, loader):

    criterion = ColorBinLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0003,
    )

    before = next(
        model.encoder.parameters()
    ).detach().clone()

    run_color_bin_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        device="cpu",
        optimizer=optimizer,
        compute_metrics=False,
    )

    after = next(
        model.encoder.parameters()
    ).detach()

    assert torch.equal(before, after)


def test_validation_metrics(model, loader):

    metrics = run_color_bin_epoch(
        model=model,
        loader=loader,
        criterion=ColorBinLoss(),
        device="cpu",
        compute_metrics=True,
    )

    for key in [
        "psnr",
        "ssim",
        "mae",
        "delta_e",
        "chroma_mae",
        "chroma_ratio",
        "bin_top1_accuracy",
        "bin_top5_accuracy",
    ]:

        assert key in metrics

    assert metrics["psnr"] > 0


def test_weighted_training(model, loader):

    weights = torch.linspace(
        0.1,
        5.0,
        313,
    )

    criterion = ColorBinLoss(
        class_weights=weights,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0003,
    )

    metrics = run_color_bin_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        device="cpu",
        optimizer=optimizer,
        compute_metrics=False,
    )

    assert metrics["loss_total"] > 0

    assert metrics["mean_pixel_weight"] > 0


def test_empty_loader(model):

    with pytest.raises(RuntimeError):

        run_color_bin_epoch(
            model=model,
            loader=[],
            criterion=ColorBinLoss(),
            device="cpu",
            compute_metrics=False,
        )