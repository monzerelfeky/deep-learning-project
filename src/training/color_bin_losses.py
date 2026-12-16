"""Sparse soft cross-entropy for LAB color-bin prediction."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class ColorBinLoss(nn.Module):
    """Color classification with optional rare-color rebalancing."""

    def __init__(
        self,
        weights_path=None,
        class_weights=None,
    ):
        super().__init__()

        if weights_path is not None and class_weights is not None:
            raise ValueError(
                "Provide weights_path or class_weights, not both."
            )

        if weights_path is not None:

            weights_path = Path(weights_path)

            if not weights_path.is_file():
                raise FileNotFoundError(weights_path)

            class_weights = np.load(
                weights_path,
                allow_pickle=False,
            )

        if class_weights is None:
            class_weights = torch.ones(313)

        class_weights = torch.as_tensor(
            class_weights,
            dtype=torch.float32,
        )

        if class_weights.shape != (313,):
            raise ValueError(
                "Expected 313 class weights."
            )

        if not torch.isfinite(class_weights).all():
            raise ValueError(
                "Class weights must be finite."
            )

        if (class_weights <= 0).any():
            raise ValueError(
                "Class weights must be positive."
            )

        self.register_buffer(
            "class_weights",
            class_weights,
        )

    def forward(
        self,
        logits,
        target_indices,
        target_weights,
    ):
        """
        logits:
            [B, 313, H, W]

        target_indices:
            [B, K, H, W]

        target_weights:
            [B, K, H, W]
        """

        if logits.ndim != 4 or logits.shape[1] != 313:
            raise ValueError(
                "Expected logits [B, 313, H, W]."
            )

        if target_indices.shape != target_weights.shape:
            raise ValueError(
                "Target indices and weights must match."
            )

        if target_indices.ndim != 4:
            raise ValueError(
                "Expected targets [B, K, H, W]."
            )

        if (
            target_indices.shape[0] != logits.shape[0]
            or target_indices.shape[-2:] != logits.shape[-2:]
        ):
            raise ValueError(
                "Target and prediction dimensions must match."
            )

        target_indices = target_indices.long()

        target_weights = target_weights.float()

        # Compute in float32 for numerical stability.
        log_probabilities = F.log_softmax(
            logits.float(),
            dim=1,
        )

        # Gather only the five relevant target bins.
        selected_log_probabilities = (
            log_probabilities.gather(
                dim=1,
                index=target_indices,
            )
        )

        # Standard sparse soft cross-entropy.
        pixel_ce = -(
            target_weights
            * selected_log_probabilities
        ).sum(dim=1)

        # Rebalance each spatial location according
        # to its nearest ground-truth color bin.
        nearest_bins = target_indices[:, 0]

        pixel_weights = self.class_weights[
            nearest_bins
        ]

        weighted_pixel_ce = (
            pixel_weights * pixel_ce
        )

        total_loss = weighted_pixel_ce.mean()

        return {
            "total": total_loss,
            "ce": pixel_ce.mean(),
            "weighted_ce": total_loss,
            "mean_pixel_weight": pixel_weights.mean(),
        }