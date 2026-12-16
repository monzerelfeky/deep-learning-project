"""LAB color quantization and probability-based decoding."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BINS_PATH = (
    REPO_ROOT
    / "assets"
    / "colorization"
    / "pts_in_hull.npy"
)

AB_SCALE = 128.0


class LABColorBins(nn.Module):
    """Encode LAB colors into discrete bins and decode probabilities."""

    def __init__(
        self,
        bins_path=DEFAULT_BINS_PATH,
        neighbors=5,
        sigma=5.0,
    ):
        super().__init__()

        centers = np.load(
            bins_path,
            allow_pickle=False,
        )

        if centers.shape != (313, 2):
            raise ValueError(
                f"Expected 313 color bins, got {centers.shape}"
            )

        if not np.isfinite(centers).all():
            raise ValueError("Color bins must be finite.")

        if not 1 <= neighbors <= 313:
            raise ValueError("Invalid number of neighbors.")

        if sigma <= 0:
            raise ValueError("Sigma must be positive.")

        self.register_buffer(
            "centers",
            torch.tensor(
                centers,
                dtype=torch.float32,
            ),
        )

        self.neighbors = neighbors
        self.sigma = sigma

    @property
    def num_bins(self):
        return self.centers.shape[0]

    @torch.no_grad()
    def encode(self, ab, chunk_size=8192):
        """
        Convert normalized AB channels into sparse soft targets.

        Input:
            ab: [B, 2, H, W]

        Returns:
            indices: [B, K, H, W]
            weights: [B, K, H, W]
        """

        if ab.ndim != 4 or ab.shape[1] != 2:
            raise ValueError(
                "Expected AB tensor [B, 2, H, W]."
            )

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        batch_size, _, height, width = ab.shape

        pixels = (
            ab.float()
            .permute(0, 2, 3, 1)
            .reshape(-1, 2)
            * AB_SCALE
        )

        all_indices = []
        all_weights = []

        for chunk in pixels.split(chunk_size):

            distances = torch.cdist(
                chunk,
                self.centers.float(),
            ).square()

            nearest_distances, indices = (
                distances.topk(
                    self.neighbors,
                    dim=1,
                    largest=False,
                )
            )

            weights = torch.softmax(
                -nearest_distances
                / (2.0 * self.sigma ** 2),
                dim=1,
            )

            all_indices.append(indices)
            all_weights.append(weights)

        indices = torch.cat(all_indices, dim=0)

        weights = torch.cat(all_weights, dim=0)

        indices = indices.reshape(
            batch_size,
            height,
            width,
            self.neighbors,
        ).permute(0, 3, 1, 2).contiguous()

        weights = weights.reshape(
            batch_size,
            height,
            width,
            self.neighbors,
        ).permute(0, 3, 1, 2).contiguous()

        return indices, weights

    def decode(
        self,
        logits,
        temperature=0.38,
        output_size=None,
    ):
        """
        Decode color-bin logits into normalized AB channels.

        Input:
            logits: [B, 313, H, W]

        Output:
            ab: [B, 2, H, W]
        """

        if temperature <= 0:
            raise ValueError(
                "Temperature must be positive."
            )

        if (
            logits.ndim != 4
            or logits.shape[1] != self.num_bins
        ):
            raise ValueError(
                "Expected logits [B, 313, H, W]."
            )

        probabilities = torch.softmax(
            logits.float() / temperature,
            dim=1,
        )

        normalized_centers = (
            self.centers.float() / AB_SCALE
        )

        ab = torch.einsum(
            "bqhw,qc->bchw",
            probabilities,
            normalized_centers,
        )

        if output_size is not None:

            ab = F.interpolate(
                ab,
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )

        return ab

    @torch.no_grad()
    def reconstruct_targets(
        self,
        indices,
        weights,
    ):
        """Reconstruct AB channels from sparse soft targets."""

        colors = self.centers[indices]

        reconstructed = (
            colors * weights.unsqueeze(-1)
        ).sum(dim=1)

        return (
            reconstructed.permute(0, 3, 1, 2)
            / AB_SCALE
        )

@torch.no_grad()
def prepare_color_bin_targets(
    ab,
    color_bins,
    output_size,
):
    """Downsample normalized AB and create sparse targets."""

    if ab.ndim != 4 or ab.shape[1] != 2:
        raise ValueError(
            "Expected AB tensor [B, 2, H, W]."
        )

    ab_downsampled = F.interpolate(
        ab.float(),
        size=output_size,
        mode="area",
    )

    indices, weights = color_bins.encode(
        ab_downsampled
    )

    return indices, weights    