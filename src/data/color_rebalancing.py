"""Color-frequency estimation and rare-color rebalancing."""

import torch


def compute_color_prior(counts):
    """Normalize accumulated soft color counts."""

    counts = torch.as_tensor(
        counts,
        dtype=torch.float64,
    )

    if counts.shape != (313,):
        raise ValueError("Expected 313 color counts.")

    if not torch.isfinite(counts).all():
        raise ValueError("Counts must be finite.")

    if (counts < 0).any():
        raise ValueError("Counts must be non-negative.")

    if counts.sum() <= 0:
        raise ValueError("Color counts cannot be empty.")

    return counts / counts.sum()


def compute_rebalancing_weights(
    prior,
    uniform_mix=0.5,
):
    """
    Compute inverse-frequency color weights.

    Normalize weights so that their expected value
    under the original color prior equals one.
    """

    if not 0 < uniform_mix <= 1:
        raise ValueError(
            "uniform_mix must be in (0, 1]."
        )

    prior = compute_color_prior(prior)

    num_bins = prior.numel()

    uniform = torch.full_like(
        prior,
        1.0 / num_bins,
    )

    mixed_prior = (
        (1.0 - uniform_mix) * prior
        + uniform_mix * uniform
    )

    weights = 1.0 / mixed_prior

    weights = weights / (
        prior * weights
    ).sum()

    return weights.float()


@torch.no_grad()
def accumulate_soft_counts(
    counts,
    indices,
    weights,
):
    """Accumulate sparse soft-target color frequencies."""

    if indices.shape != weights.shape:
        raise ValueError(
            "Indices and weights must have equal shapes."
        )

    counts.scatter_add_(
        0,
        indices.reshape(-1).long(),
        weights.reshape(-1).to(counts.dtype),
    )

    return counts