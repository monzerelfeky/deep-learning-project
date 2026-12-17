import pytest
import torch

from src.data.color_rebalancing import (
    compute_color_prior,
    compute_rebalancing_weights,
    accumulate_soft_counts,
)


def test_prior_normalization():

    counts = torch.arange(
        1, 314,
        dtype=torch.float64,
    )

    prior = compute_color_prior(counts)

    assert prior.shape == (313,)
    assert prior.sum().item() == pytest.approx(1.0)


def test_uniform_prior_has_equal_weights():

    prior = torch.ones(313) / 313

    weights = compute_rebalancing_weights(prior)

    assert torch.allclose(
        weights,
        torch.ones(313),
        atol=1e-6,
    )


def test_rare_colors_receive_larger_weights():

    counts = torch.ones(313)

    counts[0] = 1000

    prior = compute_color_prior(counts)

    weights = compute_rebalancing_weights(prior)

    assert weights[1] > weights[0]


def test_expected_weight_equals_one():

    prior = compute_color_prior(
        torch.arange(1, 314)
    )

    weights = compute_rebalancing_weights(prior)

    expected = (prior * weights).sum()

    assert expected.item() == pytest.approx(
        1.0,
        abs=1e-6,
    )


def test_unseen_colors_have_finite_weights():

    counts = torch.zeros(313)

    counts[0] = 100

    prior = compute_color_prior(counts)

    weights = compute_rebalancing_weights(prior)

    assert torch.isfinite(weights).all()


def test_empty_counts_rejected():

    with pytest.raises(ValueError):

        compute_color_prior(
            torch.zeros(313)
        )


def test_soft_count_accumulation():

    counts = torch.zeros(
        313,
        dtype=torch.float64,
    )

    indices = torch.tensor([0, 1, 1, 2])

    weights = torch.tensor(
        [0.5, 0.5, 0.25, 0.75]
    )

    accumulate_soft_counts(
        counts,
        indices,
        weights,
    )

    assert counts[0].item() == 0.5
    assert counts[1].item() == 0.75
    assert counts[2].item() == 0.75
    assert counts.sum().item() == 2.0


def test_invalid_uniform_mix():

    prior = torch.ones(313) / 313

    with pytest.raises(ValueError):

        compute_rebalancing_weights(
            prior,
            uniform_mix=0,
        )