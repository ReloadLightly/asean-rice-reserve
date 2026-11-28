"""E2 changes inference and controls, never the E1 physical experiment."""

import numpy as np
import pytest
import torch

from e2.engine import BlindPolicy, CheckpointPolicy, VectorEnv, fit_blind, inverse_cdf, rollout
from e2.scenarios import enumerate_scenarios
from e2.exact_spot import exact_spot_expectation
from rice_reserve.env import Config, RiceReserveEnv, make_scenario


@pytest.mark.parametrize("treatment", ["spot", "advance"])
def test_vectorized_transitions_exactly_match_e1(treatment):
    scenarios = enumerate_scenarios()
    cfg = Config()
    vector = VectorEnv(cfg, treatment, scenarios)
    envs = [RiceReserveEnv(cfg, treatment, record_trace=False) for _ in scenarios]
    observations = [e.reset(seed=s["seed"], options={"scenario": s})[0] for e, s in zip(envs, scenarios)]
    rng = np.random.default_rng(2401)
    for stage in range(4):
        masks, views = vector.masks(), vector.observations()
        for b, obs in enumerate(observations):
            for i, name in enumerate(cfg.countries):
                np.testing.assert_array_equal(masks[b, i], obs[name]["action_mask"])
                np.testing.assert_array_equal(views[b, i], obs[name]["observation"])
        probabilities = masks / masks.sum(2, keepdims=True)
        actions = inverse_cdf(probabilities, rng.random((len(scenarios), 3)))
        vector.step(actions)
        observations = [e.step(dict(zip(cfg.countries, a.tolist())))[0] for e, a in zip(envs, actions)]
        for b, e in enumerate(envs):
            np.testing.assert_array_equal(vector.inventory[b], e.inventory)
            np.testing.assert_array_equal(vector.commitments[b], e.commitments)
    for b, e in enumerate(envs):
        for metric, values in vector.metrics.items():
            np.testing.assert_allclose(values[b], e.metrics[metric], atol=1e-12, rtol=0)


def test_inverse_cdf_code_order_zero_mass_and_boundaries():
    p = np.array([[0, .25, 0, .75, 0]] * 4)
    assert inverse_cdf(p, np.array([0, .249999, .25, .999999])).tolist() == [1, 1, 3, 3]
    with pytest.raises(ValueError):
        inverse_cdf(p, np.ones(4))


def test_archived_probabilities_and_actions_match_original_policy():
    policy = CheckpointPolicy("results/main/advance/seed_0/checkpoint.pt")
    scenarios = [make_scenario(123 + i) for i in range(32)]
    vector = VectorEnv(policy.config, "advance", scenarios)
    envs = [RiceReserveEnv(policy.config, "advance", record_trace=False) for _ in scenarios]
    obs = [e.reset(options={"scenario": s})[0] for e, s in zip(envs, scenarios)]
    rng = np.random.default_rng(16)
    for stage in range(4):
        p = policy.probabilities(vector.observations(), vector.masks(), stage)
        for i, name in enumerate(policy.agents):
            with torch.no_grad():
                expected_probabilities = policy.policy.models[name].distribution(
                    torch.as_tensor(np.stack([o[name]["observation"] for o in obs])),
                    torch.as_tensor(np.stack([o[name]["action_mask"] for o in obs])),
                ).probs.numpy().astype(float)
            expected_probabilities /= expected_probabilities.sum(1, keepdims=True)
            np.testing.assert_allclose(p[:, i], expected_probabilities, atol=1e-7, rtol=2e-6)
        expected = policy.policy.batch_actions(obs)
        np.testing.assert_array_equal(p.argmax(2), [[a[c] for c in policy.agents] for a in expected])
        # Follow sampled actions so this checks observations off the argmax path.
        actions = inverse_cdf(p, rng.random((32, 3)))
        vector.step(actions)
        obs = [e.step(dict(zip(policy.agents, a.tolist())))[0] for e, a in zip(envs, actions)]
    for b, e in enumerate(envs):
        for key, values in vector.metrics.items():
            np.testing.assert_allclose(values[b], e.metrics[key], rtol=0, atol=1e-12)


def test_blind_uses_probability_means_and_ignores_economic_information(tmp_path):
    class ObservablePolicy:
        config, treatment = Config(), "advance"

        def probabilities(self, observations, masks, stage):
            scores = masks.astype(float)
            # Forecast influences the test actor, while a legal mask does not.
            scores[:, :, 0] *= 1 + observations[:, :, 4] * 3
            return scores / scores.sum(2, keepdims=True)

    scenarios = [make_scenario(i) for i in range(40)]
    uniforms = np.random.default_rng(99).random((40, 4, 3))
    actor = ObservablePolicy()
    reference = rollout(actor, scenarios, uniforms, record=True)
    blind = fit_blind(actor, scenarios, uniforms)
    expected = reference["probabilities"][:, 0, 0].mean(0)
    np.testing.assert_allclose(blind.table[0][0][31]["probabilities"], expected)
    views = np.zeros((2, 36)); views[1] = 99
    p = blind.country_probabilities(0, 0, views, np.ones((2, 5), dtype=bool))
    np.testing.assert_array_equal(p[0], p[1])
    blind.save(tmp_path / "blind.json")
    restored = BlindPolicy.load(tmp_path / "blind.json")
    np.testing.assert_array_equal(restored.country_probabilities(0, 0, views,
                                  np.ones((2, 5), dtype=bool)), p)


def test_unseen_mask_fallback_and_coverage():
    means = np.tile([.1, .2, .3, .4, 0.0], (4, 3, 1))
    blind = BlindPolicy(Config(), "advance", [[{} for _ in range(3)] for _ in range(4)], means)
    masks = np.array([[1, 0, 1, 0, 0], [0, 0, 0, 0, 1]], dtype=bool)
    p = blind.country_probabilities(0, 3, np.zeros((2, 36)), masks)
    np.testing.assert_allclose(p[0], [.25, 0, .75, 0, 0])
    np.testing.assert_array_equal(p[1], [0, 0, 0, 0, 1])
    report = blind.coverage_report()
    assert report["evaluation_visits"] == report["fallback_visits"] == 2
    assert report["uniform_fallback_visits"] == 1
    assert blind.counts.shape == (4, 3, 32)
    assert blind.is_unseen(np.tile(masks[None, 0:1], (2, 3, 1)), 3).all()
    blind.reset_coverage()
    assert blind.coverage_report()["evaluation_visits"] == 0


def test_exact_spot_marginalization_matches_hand_calculation():
    class FixedPair:
        config = Config(stocks=(4, 0), normal_harvest=(0, 0), demand=(2, 2))
        treatment, num_actions = "spot", 3

        def probabilities(self, observations, masks, stage):
            p = np.zeros_like(masks, dtype=float)
            p[:, :, 0] = 1
            if stage == 2:
                p[:, 0, :2] = .5  # Seller offers2 with probability1/2.
            else:
                accept = masks[:, 1, 1]
                p[accept, 1, 0] = .75
                p[accept, 1, 1] = .25  # Buyer accepts with probability1/4.
            return p

    scenario = {"seed": 0, "losses": [0, 0], "forecasts": [0, 0], "weight": 1}
    result = exact_spot_expectation(FixedPair(), [scenario])
    # Trade probability1/8; otherwise buyer misses2. Conditional trade national
    # losses are seller -2, buyer2.2; without trade they are 0,20.
    assert result["regional_unmet"] == pytest.approx(1.75)
    assert result["loss_by_country"] == pytest.approx([-.25, 17.775])
    assert result["regional_loss"] == pytest.approx(17.525)
    assert result["maximum_probability_mass_error"] < 1e-12
