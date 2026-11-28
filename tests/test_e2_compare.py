import numpy as np
import pytest

from e2.compare import action_variance, interval, seed_inputs, seed_interval, weighted_mean
from e2.scenarios import enumerate_scenarios


def test_weighted_population_means_and_paired_action_variance():
    # Each atom has two independent action replicates. The scenario weights,
    # not the equal number of simulation draws, determine the estimand.
    weights = np.array([0.75, 0.25])
    values = np.array([[[0.0], [2.0]], [[4.0], [8.0]]])
    assert weighted_mean(values.mean(axis=1), weights).item() == pytest.approx(2.25)
    assert action_variance(values, weights).item() == pytest.approx(0.8125)
    assert action_variance(values - values, weights).item() == 0


def test_rng_streams_replay_and_are_independent_by_block_and_seed():
    scenarios = enumerate_scenarios()
    first = seed_inputs(scenarios, 0, 0, 128, 2)
    repeated = seed_inputs(scenarios, 0, 0, 128, 2)
    for a, b in zip(first, repeated):
        np.testing.assert_array_equal(a, b)
    assert first[1].shape == (128, 4, 3)
    assert first[2].shape == (208, 2, 4, 3)
    assert not np.array_equal(first[2], seed_inputs(scenarios, 0, 1, 128, 2)[2])
    assert not np.array_equal(first[2], seed_inputs(scenarios, 1, 0, 128, 2)[2])
    # Evaluation does not depend on the reference batch size; its stream is separate.
    np.testing.assert_array_equal(first[2], seed_inputs(scenarios, 0, 0, 64, 2)[2])


def test_mc_intervals_do_not_mix_training_seed_uncertainty():
    blocks = np.array([0.9, 1.0, 1.1, 1.0])
    result = interval(blocks)
    assert result["mean"] == 1
    assert result["mc_se"] == pytest.approx(blocks.std(ddof=1) / 2)
    assert result["mc_four_look_low"] < result["mc95_low"]
    assert result["mc_four_look_high"] > result["mc95_high"]
    exact = interval([1, 1, 1], exact=True)
    assert exact["mc_se"] == exact["mc95_halfwidth"] == 0
    seed = seed_interval([-2, -1, 0, 1, 2])
    assert seed["mean"] == 0
    assert seed["training_seed_sd"] == pytest.approx(np.sqrt(2.5))
    assert "mc_se" not in seed
