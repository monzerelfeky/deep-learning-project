"""Unit tests for the unified CLI (src/cli.py) and the shared classifier loader."""

import importlib.util

import pytest
import torch

from src import cli
from src.models.loading import class_names, load_classifier


def test_every_route_points_to_an_existing_module():
    for route in cli.ROUTES.values():
        assert importlib.util.find_spec(route.module) is not None, route.module


@pytest.mark.parametrize("argv, module", [
    (["train", "--task", "classification"], "src.training.train_resnet18_enhanced"),
    (["train", "--task", "cls", "--model", "scratch"], "src.training.train_scratch_v3"),
    (["train", "--task", "color", "--model", "bins"], "src.training.train_colorization_bins"),
    (["train", "--task", "colorization"], "src.training.train_colorization"),
    (["train", "--task", "caption"], "src.training.train_captioning"),
    (["evaluate", "--task", "captioning"], "src.evaluation.evaluate_captioning"),
    (["evaluate", "--task", "cls"], "src.evaluation.evaluate_enhanced_resnet18"),
    (["evaluate", "--task", "cls", "--model", "all"], "src.evaluation.run_evaluation"),
    (["predict", "--task", "classify", "--image", "b.jpg"], "src.inference.classifier"),
    (["predict", "--task", "caption", "--image", "b.jpg"], "src.inference.captioner"),
    (["gradcam", "--split", "val"], "src.visualization.gradcam_report"),
    (["tune", "--strategy", "grid"], "src.training.tune"),
])
def test_dry_run_selects_the_module(argv, module, capsys):
    route, _ = cli.main(argv + ["--dry-run"])
    assert route.module == module
    assert capsys.readouterr().out.startswith(f"python -m {module}")


def test_defaults_are_added_but_never_override_the_user():
    _, argv = cli.main(["predict", "--task", "caption", "--image", "b.jpg", "--dry-run"])
    assert argv[argv.index("--checkpoint") + 1] == cli.FINAL["captioner"]

    _, argv = cli.main(["predict", "--task", "caption", "--image", "b.jpg", "--checkpoint", "mine.pt",
                        "--dry-run"])
    assert argv.count("--checkpoint") == 1 and "mine.pt" in argv

    _, argv = cli.main(["train", "--task", "cls", "--mode=frozen", "--dry-run"])
    assert "--mode=frozen" in argv and "finetune" not in argv


def test_unknown_options_pass_through_in_order():
    _, argv = cli.main(["train", "--task", "caption", "--set", "decoder.type=lstm", "--run-name", "x",
                        "--dry-run"])
    assert argv == ["--set", "decoder.type=lstm", "--run-name", "x"]


def test_help_goes_to_the_module_without_defaults():
    _, argv = cli.main(["predict", "--task", "caption", "--help", "--dry-run"])
    assert argv == ["--help"]


def test_colorization_gets_a_mode_and_an_output_path():
    _, argv = cli.main(["predict", "--task", "color", "--image", "photos/gray.png", "--dry-run"])
    assert argv[0] == "infer"
    assert argv[argv.index("--out") + 1].replace("\\", "/") == "photos/gray_colorized.png"

    _, argv = cli.main(["evaluate", "--task", "color", "--dry-run"])
    assert argv[0] == "test" and argv[argv.index("--out") + 1].startswith("outputs/colorization/test_")


def test_bad_input_gives_a_clear_error():
    with pytest.raises(SystemExit, match="needs --task"):
        cli.main(["predict", "--image", "b.jpg", "--dry-run"])
    with pytest.raises(SystemExit, match="must be one of"):
        cli.main(["train", "--task", "cls", "--model", "vgg", "--dry-run"])


def test_routes_and_help_print(capsys):
    cli.main(["routes"])
    cli.main([])
    out = capsys.readouterr().out
    assert "src.inference.classifier" in out and "usage" in out


def test_class_names_match_the_label_space():
    names = class_names()
    assert len(names) == 200 and len(set(names)) == 200
    assert names[0] == "Black footed Albatross"


def test_load_classifier_rejects_missing_and_non_classifier_checkpoints(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_classifier(tmp_path / "missing.pt")
    path = tmp_path / "caption.pt"
    torch.save({"task": "captioning", "model_state_dict": {}}, path)
    with pytest.raises(ValueError, match="captioning checkpoint"):
        load_classifier(path)


def test_load_classifier_rebuilds_a_resnet18_checkpoint(tmp_path):
    from src.models.classifier import BirdClassifier
    from src.models.transfer import ResNet18Encoder

    model = BirdClassifier(ResNet18Encoder(pretrained=False), num_classes=200, dropout=0.4)
    path = tmp_path / "resnet.pt"
    torch.save({"model_state_dict": model.state_dict(),
                "config": {"image_size": 384, "num_classes": 200,
                           "experiment_settings": {"dropout": 0.4}}}, path)
    loaded = load_classifier(path)
    assert (loaded.model_type, loaded.image_size, loaded.architecture) == ("resnet18", 384, "ResNet18Encoder")
    assert not loaded.model.training
    with torch.no_grad():
        assert loaded.model(torch.zeros(1, 3, 64, 64)).shape == (1, 200)
