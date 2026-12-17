import pytest
import torch

from torch.utils.data import DataLoader

from src.data.color_space import (
    rgb_to_normalized_lab,
    prepare_encoder_input,
)

from src.models.transfer import ResNet18Encoder
from src.models.colorization import ResNet18UNet

from src.training.colorization_losses import (
    ColorizationLoss,
)

from src.training.colorization_training import (
    create_optimizer,
    get_encoder_stage,
    run_epoch,
    evaluate_grayscale_baseline,
)


def make_model():

    encoder = ResNet18Encoder(
        pretrained=False,
        freeze_backbone=True,
    )

    return ResNet18UNet(
        encoder=encoder,
        freeze_encoder=True,
    )


def make_loader():

    samples = []

    for _ in range(4):

        rgb = torch.rand(3, 64, 64)

        l, ab = rgb_to_normalized_lab(rgb)

        samples.append({
            "rgb": rgb,
            "l": l,
            "ab": ab,
            "encoder_input": prepare_encoder_input(l),
        })

    return DataLoader(
        samples,
        batch_size=2,
        shuffle=False,
    )


def make_optimizer(model):

    return create_optimizer(
        model,
        decoder_lr=3e-4,
        encoder_lr=1e-5,
        weight_decay=1e-4,
    )


def test_frozen_stage():

    assert get_encoder_stage(
        20,
        "frozen",
        {1: 0, 6: 1},
    ) == 0


def test_progressive_stages():

    stages = {
        1: 0,
        6: 1,
        11: 2,
        16: 3,
    }

    assert get_encoder_stage(1, "progressive", stages) == 0
    assert get_encoder_stage(6, "progressive", stages) == 1
    assert get_encoder_stage(11, "progressive", stages) == 2
    assert get_encoder_stage(16, "progressive", stages) == 3


def test_finetune_stage():

    assert get_encoder_stage(
        1,
        "finetune",
        {},
    ) == 3


def test_optimizer_groups():

    model = make_model()

    optimizer = make_optimizer(model)

    assert len(optimizer.param_groups) == 2

    assert optimizer.param_groups[0]["lr"] == 1e-5
    assert optimizer.param_groups[1]["lr"] == 3e-4


def test_training_updates_decoder():

    model = make_model()

    optimizer = make_optimizer(model)

    criterion = ColorizationLoss()

    before = (
        model.output_head[0].weight
        .detach().clone()
    )

    results = run_epoch(
        model=model,
        loader=make_loader(),
        criterion=criterion,
        device=torch.device("cpu"),
        optimizer=optimizer,
        max_batches=1,
        compute_metrics=False,
    )

    after = (
        model.output_head[0].weight
        .detach()
    )

    assert not torch.equal(before, after)

    assert results["loss_total"] >= 0


def test_frozen_encoder_unchanged():

    model = make_model()

    optimizer = make_optimizer(model)

    before = next(
        model.encoder.parameters()
    ).detach().clone()

    run_epoch(
        model=model,
        loader=make_loader(),
        criterion=ColorizationLoss(),
        device=torch.device("cpu"),
        optimizer=optimizer,
        max_batches=1,
        compute_metrics=False,
    )

    after = next(
        model.encoder.parameters()
    ).detach()

    assert torch.equal(before, after)


def test_validation_metrics():

    model = make_model()

    results = run_epoch(
        model=model,
        loader=make_loader(),
        criterion=ColorizationLoss(),
        device=torch.device("cpu"),
        max_batches=1,
    )

    for name in [
        "mae",
        "mse",
        "psnr",
        "ssim",
        "delta_e",
    ]:

        assert name in results

        assert torch.isfinite(
            torch.tensor(results[name])
        )


def test_grayscale_baseline():

    results = evaluate_grayscale_baseline(
        make_loader(),
        torch.device("cpu"),
        max_batches=1,
    )

    assert results["mae"] >= 0
    assert results["psnr"] > 0


def test_unfrozen_encoder_updates():

    model = make_model()

    optimizer = make_optimizer(model)

    model.set_encoder_stage(1)

    parameter = next(
        model.encoder.backbone[7].parameters()
    )

    before = parameter.detach().clone()

    run_epoch(
        model=model,
        loader=make_loader(),
        criterion=ColorizationLoss(),
        device=torch.device("cpu"),
        optimizer=optimizer,
        max_batches=1,
        compute_metrics=False,
    )

    assert not torch.equal(
        before,
        parameter.detach(),
    )


def test_invalid_mode():

    with pytest.raises(ValueError):

        get_encoder_stage(
            1,
            "invalid",
            {},
        )