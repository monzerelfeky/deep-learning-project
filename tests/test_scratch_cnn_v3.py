"""Offline unit tests for the Scratch CNN V3 encoder and its training utilities."""

import json
import math

import pytest
import torch
from PIL import Image
from torch import nn

from src.data.transforms import get_transforms
from src.models.classifier import BirdClassifier
from src.models.encoder import BaseEncoder
from src.models.scratch_cnn_v3 import ScratchCNNEncoderV3
from src.training import train_scratch_v3
from src.training.ema import ModelEMA
from src.training.mixing import MixConfig, MixupCutmix
from src.training.train_scratch_v3 import (
    build_model,
    load_config,
    lr_at,
    parameter_groups,
)


CONFIG_PATH = "configs/scratch_v3.yaml"


@pytest.fixture(scope="module")
def encoder():
    torch.manual_seed(0)
    return ScratchCNNEncoderV3().eval()


def test_encoder_contract_and_shapes(encoder):
    images = torch.randn(2, 3, 224, 224)

    assert isinstance(encoder, BaseEncoder)
    assert encoder.out_dim == 512
    # Same shapes as ResNet18Encoder, so Phase 2 decoders can swap them
    assert encoder.forward_features(images).shape == (2, 512, 7, 7)
    assert encoder(images).shape == (2, 512)
    assert isinstance(encoder.gradcam_layer, nn.Conv2d)


def test_pyramid_returns_every_stage(encoder):
    images = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        pyramid = encoder.forward_pyramid(images)
        features = encoder.forward_features(images)

    assert [tuple(f.shape[1:]) for f in pyramid] == [
        (64, 56, 56), (128, 28, 28), (256, 14, 14), (512, 7, 7),
    ]
    # The deepest pyramid level is exactly the encoder's feature map
    torch.testing.assert_close(pyramid[-1], features)


def test_residual_branches_start_at_identity(encoder):
    # Zero-initialised last BN: every block starts as an identity mapping
    for stage in encoder.stages:
        for block in stage:
            assert torch.count_nonzero(block.bn2.weight) == 0


@pytest.mark.parametrize("activation", ["relu", "silu", "gelu"])
def test_activation_is_configurable(activation):
    model = BirdClassifier(ScratchCNNEncoderV3(activation=activation), num_classes=200)
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 200)


def test_unknown_activation_is_rejected():
    with pytest.raises(ValueError):
        ScratchCNNEncoderV3(activation="tanhh")


def test_training_step_updates_encoder():
    torch.manual_seed(0)
    model = BirdClassifier(ScratchCNNEncoderV3(), num_classes=200, dropout=0.2).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    first_conv = model.encoder.stem[0]
    before = first_conv.weight.detach().clone()

    loss = nn.functional.cross_entropy(
        model(torch.randn(4, 3, 64, 64)), torch.randint(0, 200, (4,))
    )
    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss)
    assert not torch.equal(before, first_conv.weight)


def test_classifier_without_dropout_keeps_old_state_dict_keys():
    model = BirdClassifier(ScratchCNNEncoderV3(), num_classes=200)
    assert not any(key.startswith("dropout") for key in model.state_dict())


def test_mixing_produces_valid_soft_targets():
    mixer = MixupCutmix(MixConfig(prob=1.0), num_classes=10, seed=0)
    images = torch.randn(8, 3, 32, 32)
    labels = torch.randint(0, 10, (8,))

    for _ in range(10):
        mixed, targets, dominant = mixer(images, labels)
        assert mixed.shape == images.shape
        assert targets.shape == (8, 10)
        torch.testing.assert_close(targets.sum(dim=1), torch.ones(8))
        assert dominant.shape == labels.shape


def test_mixing_disabled_returns_one_hot():
    mixer = MixupCutmix(MixConfig(prob=0.0), num_classes=10)
    images = torch.randn(4, 3, 8, 8)
    labels = torch.tensor([0, 1, 2, 3])

    mixed, targets, dominant = mixer(images, labels)

    assert torch.equal(mixed, images)
    assert torch.equal(targets.argmax(dim=1), labels)
    assert torch.equal(dominant, labels)


def test_ema_tracks_the_model():
    model = nn.Linear(4, 2)
    ema = ModelEMA(model, decay=0.5, warmup=False)

    with torch.no_grad():
        model.weight.add_(1.0)
    ema.update(model)

    expected = model.weight - 0.5
    torch.testing.assert_close(ema.module.weight, expected)
    assert not any(p.requires_grad for p in ema.module.parameters())


def test_lr_schedule_warmup_and_cosine():
    base, low = 0.1, 0.0
    assert lr_at(0, 100, 10, base, low) == pytest.approx(0.01)
    assert lr_at(9, 100, 10, base, low) == pytest.approx(base)
    assert lr_at(55, 100, 10, base, low) == pytest.approx(0.05)
    assert lr_at(100, 100, 10, base, low) == pytest.approx(low, abs=1e-12)


def test_no_weight_decay_on_norm_and_bias():
    model = BirdClassifier(ScratchCNNEncoderV3(), num_classes=200)
    decay, no_decay = parameter_groups(model, 5e-4)

    assert all(p.ndim > 1 for p in decay["params"])
    assert all(p.ndim <= 1 for p in no_decay["params"])
    assert no_decay["weight_decay"] == 0.0


def test_config_builds_model_and_accepts_overrides():
    config = load_config(CONFIG_PATH, ["model.activation=silu", "train.epochs=3"])

    assert config["model"]["activation"] == "silu"
    assert config["train"]["epochs"] == 3
    assert build_model(config)(torch.randn(1, 3, 64, 64)).shape == (1, 200)


def test_strong_augmentation_output():
    torch.manual_seed(0)
    transform = get_transforms(is_training=True, augmentation="strong")
    image = Image.new("RGB", (500, 375), color=(120, 80, 40))

    output = transform(image)

    assert output.shape == (3, 224, 224)
    assert torch.isfinite(output).all()


def test_unknown_augmentation_is_rejected():
    with pytest.raises(ValueError):
        get_transforms(is_training=True, augmentation="extreme")


def test_basic_policy_is_unchanged_default():
    default = repr(get_transforms(is_training=True))
    basic = repr(get_transforms(is_training=True, augmentation="basic"))
    assert default == basic
    assert "TrivialAugmentWide" not in basic


class CountingLoader(list):
    """List of batches that counts how often it is read."""

    reads = 0

    def __iter__(self):
        self.reads += 1
        return super().__iter__()


@pytest.fixture
def run_tiny_training(monkeypatch, tmp_path):
    """Run the real main() for a tiny model on random batches."""

    def make_loader(batches):
        return CountingLoader(
            (torch.randn(4, 3, 32, 32), torch.randint(0, 5, (4,))) for _ in range(batches)
        )

    def run(*overrides):
        torch.manual_seed(0)
        loaders = [make_loader(2), make_loader(1), make_loader(1)]
        monkeypatch.setattr(train_scratch_v3, "create_dataloaders", lambda **_: loaders)
        result = train_scratch_v3.main([
            "--config", CONFIG_PATH, "--run-name", "tiny", "--set",
            f"output_dir={tmp_path.as_posix()}", "num_classes=5", "model.widths=[8,8,8,8]",
            "model.depths=[1,1,1,1]", "model.stem_width=8", "train.warmup_epochs=1",
            "tracking.enabled=false", *overrides,
        ])
        return result, loaders[2], tmp_path / "tiny"

    return run


def test_evaluate_test_false_never_reads_the_test_set(run_tiny_training):
    result, test_loader, run_dir = run_tiny_training("train.epochs=2", "train.evaluate_test=false")

    assert test_loader.reads == 0
    assert not (run_dir / "test_predictions.pt").exists()
    assert (run_dir / "val_predictions.pt").exists()
    assert "test" not in json.loads((run_dir / "final_metrics.json").read_text(encoding="utf-8"))

    assert set(result) == {"best_val_macro_f1", "best_epoch", "history"}
    assert [row["epoch"] for row in result["history"]] == [1, 2]
    best_row = result["history"][result["best_epoch"] - 1]
    assert result["best_val_macro_f1"] == pytest.approx(
        max(best_row["val_macro_f1"], best_row["ema_val_macro_f1"])
    )

    # Running the same command again resumes the finished run and keeps its history
    resumed, _, _ = run_tiny_training("train.epochs=2", "train.evaluate_test=false")
    assert [row["epoch"] for row in resumed["history"]] == [1, 2]


def test_the_test_set_is_scored_by_default(run_tiny_training):
    result, test_loader, run_dir = run_tiny_training("train.epochs=1")

    assert test_loader.reads == 1
    assert (run_dir / "test_predictions.pt").exists()
    assert {"val", "test", "best_epoch"} <= set(result)
