"""
Rebuild a trained classifier from its checkpoint, whatever trainer wrote it.

One place that knows the checkpoint formats, so inference, Grad-CAM and
evaluation never guess architectures or input sizes on their own:

- Scratch CNN V3 (train_scratch_v3.py): ``architecture`` key + full config.
- ResNet18 (train_resnet18.py / train_resnet18_enhanced.py): state keys
  ``encoder.backbone.*``; dropout and image size in the config.
- Scratch CNN V1/V2 and older ResNet18 runs: resolved by
  ``run_evaluation.build_model_for_checkpoint``.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch
from torch import nn

CLASS_NAMES_PATH = Path(__file__).resolve().parents[2] / "configs" / "class_names.json"


@dataclass
class LoadedClassifier:
    model: nn.Module       # eval mode, on CPU
    model_type: str        # "resnet18" or "scratch_cnn": selects the input normalization
    image_size: int
    architecture: str


def class_names() -> List[str]:
    """The 200 CUB species names, in label order (exported from the dataset)."""
    with open(CLASS_NAMES_PATH, encoding="utf-8") as file:
        return json.load(file)


def load_classifier(checkpoint_path) -> LoadedClassifier:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("task") in {"captioning", "colorization"}:
        raise ValueError(f"{checkpoint_path} is a {checkpoint['task']} checkpoint, not a classifier.")

    config = checkpoint.get("config") or {}
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
    if state is None:
        raise ValueError(f"{checkpoint_path} has no model_state_dict.")

    if checkpoint.get("architecture") == "ScratchCNNEncoderV3":
        from src.training.train_scratch_v3 import build_model

        model = build_model(config)
        model.load_state_dict(state, strict=True)
        image_size = config.get("data", {}).get("image_size", 224)
        loaded = LoadedClassifier(model, "scratch_cnn", image_size, "ScratchCNNEncoderV3")
    elif any(key.startswith("encoder.backbone.") for key in state):
        from src.models.classifier import BirdClassifier
        from src.models.transfer import ResNet18Encoder

        settings = config.get("experiment_settings", {})
        model = BirdClassifier(ResNet18Encoder(pretrained=False, freeze_backbone=False),
                               num_classes=config.get("num_classes", 200),
                               dropout=settings.get("dropout", 0.0))
        model.load_state_dict(state, strict=True)
        loaded = LoadedClassifier(model, "resnet18", config.get("image_size", 224), "ResNet18Encoder")
    else:
        from src.evaluation.run_evaluation import build_model_for_checkpoint

        model, model_type = build_model_for_checkpoint("checkpoint", checkpoint, checkpoint_path)
        loaded = LoadedClassifier(model, model_type, 224, type(model.encoder).__name__)

    loaded.model.eval()
    return loaded
