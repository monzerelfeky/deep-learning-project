"""Loss functions for image colorization."""

import torch
from torch import nn
import torch.nn.functional as F

import kornia

from torchvision.models import (
    vgg16,
    VGG16_Weights,
)

from src.data.color_space import normalized_lab_to_rgb


class PerceptualLoss(nn.Module):
    """Frozen VGG16 feature reconstruction loss."""

    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            VGG16_Weights.IMAGENET1K_V1
            if pretrained else None
        )

        self.features = vgg16(
            weights=weights
        ).features[:16]

        self.features.requires_grad_(False)
        self.features.eval()

        self.feature_layers = {3, 8, 15}

        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1),
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1),
        )

    def train(self, mode=True):

        super().train(mode)

        self.features.eval()

        return self

    def forward(self, prediction, target):

        prediction = (
            prediction - self.mean
        ) / self.std

        target = (
            target - self.mean
        ) / self.std

        loss = prediction.new_zeros(())

        for index, layer in enumerate(self.features):

            prediction = layer(prediction)

            with torch.no_grad():
                target = layer(target)

            if index in self.feature_layers:

                loss = loss + F.l1_loss(
                    prediction,
                    target,
                )

        return loss / len(self.feature_layers)


class ColorizationLoss(nn.Module):
    """Weighted combination of colorization losses."""

    def __init__(
        self,
        l1_weight=1.0,
        perceptual_weight=0.0,
        ssim_weight=0.0,
        perceptual_pretrained=True,
    ):
        super().__init__()

        weights = [
            l1_weight,
            perceptual_weight,
            ssim_weight,
        ]

        if any(w < 0 for w in weights):
            raise ValueError(
                "Loss weights must be non-negative."
            )

        if sum(weights) == 0:
            raise ValueError(
                "At least one loss must be enabled."
            )

        self.l1_weight = l1_weight
        self.perceptual_weight = perceptual_weight
        self.ssim_weight = ssim_weight

        self.perceptual = None

        if perceptual_weight > 0:

            self.perceptual = PerceptualLoss(
                pretrained=perceptual_pretrained,
            )

    def forward(
        self,
        predicted_ab,
        target_ab,
        l,
        target_rgb=None,
    ):

        predicted_ab = predicted_ab.float()
        target_ab = target_ab.float()
        l = l.float()

        l1 = F.l1_loss(
            predicted_ab,
            target_ab,
        )

        perceptual = l1.new_zeros(())
        ssim = l1.new_zeros(())

        if (
            self.perceptual_weight > 0
            or self.ssim_weight > 0
        ):

            predicted_rgb = normalized_lab_to_rgb(
                l,
                predicted_ab,
            )

            if target_rgb is None:

                target_rgb = normalized_lab_to_rgb(
                    l,
                    target_ab,
                )

            target_rgb = target_rgb.float()

            if self.perceptual_weight > 0:

                perceptual = self.perceptual(
                    predicted_rgb,
                    target_rgb,
                )

            if self.ssim_weight > 0:

                ssim = kornia.losses.ssim_loss(
                    predicted_rgb,
                    target_rgb,
                    window_size=11,
                    max_val=1.0,
                    reduction="mean",
                )

        total = (
            self.l1_weight * l1
            + self.perceptual_weight * perceptual
            + self.ssim_weight * ssim
        )

        return {
            "total": total,
            "l1": l1,
            "perceptual": perceptual,
            "ssim": ssim,
        }