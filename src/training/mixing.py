"""
Batch-level label-mixing augmentation: Mixup and CutMix.

Mixup (Zhang et al., 2018) blends two images and their labels.
CutMix (Yun et al., 2019) pastes a rectangle of one image into another
and mixes the labels by the pasted area. Both act as strong regularisers
for networks trained from scratch on small datasets: the network can no
longer memorise single images and its predictions become better
calibrated (the V2 model was over-confident on wrong predictions).

The mixer returns soft targets ([B, num_classes] probabilities), which
nn.CrossEntropyLoss accepts directly (label smoothing still applies).
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class MixConfig:
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 1.0
    prob: float = 0.8           # probability a batch is mixed at all
    switch_prob: float = 0.5    # P(CutMix) when both are enabled

    @property
    def enabled(self) -> bool:
        return self.prob > 0 and (self.mixup_alpha > 0 or self.cutmix_alpha > 0)


def _rand_bbox(height: int, width: int, lam: float, rng: np.random.Generator):
    """Random box whose area is (1 - lam) of the image."""
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h, cut_w = int(height * cut_ratio), int(width * cut_ratio)
    cy, cx = rng.integers(height), rng.integers(width)
    y1, y2 = np.clip(cy - cut_h // 2, 0, height), np.clip(cy + cut_h // 2, 0, height)
    x1, x2 = np.clip(cx - cut_w // 2, 0, width), np.clip(cx + cut_w // 2, 0, width)
    return int(y1), int(y2), int(x1), int(x2)


class MixupCutmix:
    """Apply Mixup or CutMix to a batch and build soft targets."""

    def __init__(self, config: MixConfig, num_classes: int, seed: int = 0):
        self.config = config
        self.num_classes = num_classes
        self.rng = np.random.default_rng(seed)

    def __call__(self, images: torch.Tensor, labels: torch.Tensor):
        """
        Returns (mixed_images, soft_targets, dominant_labels).

        dominant_labels is the label with the larger share, used only
        to report an approximate training accuracy.
        """
        targets = F.one_hot(labels, self.num_classes).float()
        cfg = self.config

        if not cfg.enabled or self.rng.random() > cfg.prob:
            return images, targets, labels

        use_cutmix = cfg.cutmix_alpha > 0 and (
            cfg.mixup_alpha <= 0 or self.rng.random() < cfg.switch_prob
        )

        permutation = torch.randperm(images.shape[0], device=images.device)

        if use_cutmix:
            lam = float(self.rng.beta(cfg.cutmix_alpha, cfg.cutmix_alpha))
            y1, y2, x1, x2 = _rand_bbox(images.shape[2], images.shape[3], lam, self.rng)
            images = images.clone()
            images[:, :, y1:y2, x1:x2] = images[permutation, :, y1:y2, x1:x2]
            # Correct lam for the clipped box
            lam = 1.0 - (y2 - y1) * (x2 - x1) / (images.shape[2] * images.shape[3])
        else:
            lam = float(self.rng.beta(cfg.mixup_alpha, cfg.mixup_alpha))
            images = lam * images + (1.0 - lam) * images[permutation]

        targets = lam * targets + (1.0 - lam) * targets[permutation]
        dominant = labels if lam >= 0.5 else labels[permutation]

        return images, targets, dominant
