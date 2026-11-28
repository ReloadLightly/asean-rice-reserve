"""Natural E3 histories preserve frozen actors, information and sampled rewards."""

import numpy as np
import pytest

from e3.histories import (COUNTRIES, FrozenLineup, NaturalTrainingSampler, TrainingBatch,
                          build_panel, natural_scenarios)
from rice_reserve.env import RiceReserveEnv


def test_exact_natural_support_and_ordered_lineup_assignment():
    scenarios = natural_scenarios()
    assert len(scenarios) == 208
    assert np.isclose(sum(s["weight"] for s in scenarios), 1)
    assert np.isclose(sum(s["weight"] for s in scenarios if s["regime"] == "localized"), .5)
    assert FrozenLineup(1, "02", "advance").actor_seeds == (0, 0, 2)
    assert FrozenLineup(1, "20", "advance").actor_seeds == (2, 0, 0)
    assert FrozenLineup(0, "44", "spot").actor_seeds == (0, 4, 4)


@pytest.mark.parametrize("treatment,lineup", [("spot", "00"), ("advance", "02")])
def test_prefix_and_simultaneous_partner_moves_are_archived_argmax(treatment, lineup):
    focal = 1
    panel = build_panel(focal, lineup, treatment)
    policy = FrozenLineup(focal, lineup, treatment)
    assert len(panel) == 208 and np.isclose(sum(h.weight for h in panel), 1)
    for index in (0, 73, 207):
        history = panel[index]
        env = RiceReserveEnv(treatment=treatment, record_trace=False)
        observations, _ = env.reset(seed=history.scenario["seed"], options={"scenario": history.scenario})
        for recorded in history.prefix:
            actual = policy.actions(observations)
            assert tuple(actual.values()) == recorded
            observations = env.step(actual)[0]
        assert tuple(policy.actions(observations).values()) == history.fixed_final_actions
        np.testing.assert_array_equal(env.observe(history.country)["observation"], history.observation)
        assert history.archived_action == history.fixed_final_actions[focal]
        assert history.covered == (env.inventory[focal] + env.commitments[:, focal].sum()
                                   - env.commitments[focal].sum() >= env.config.demand[focal])


def test_training_draws_replay_exactly_and_return_only_chosen_national_rewards():
    sampler = NaturalTrainingSampler(0)
    seed = np.random.SeedSequence([20261128, 3, 0, 2, 0, 17])
    first, second = sampler.sample(32, seed=seed), sampler.sample(32, seed=seed)
    np.testing.assert_array_equal(first.observations, second.observations)
    np.testing.assert_array_equal(first.masks, second.masks)
    actions = np.array([np.flatnonzero(mask)[-1] for mask in first.masks])
    rewards = first.settle(actions)
    reference = TrainingBatch(second._histories, 0, check_invariants=True).settle(actions)
    np.testing.assert_allclose(rewards, reference, atol=1e-12, rtol=0)
    assert rewards.shape == (32,)
    with pytest.raises(RuntimeError, match="already"):
        first.settle(actions)


def test_sampled_settlement_accounts_for_simultaneously_accepted_outgoing_offers():
    # Search the prescribed natural histories, not an injected artificial move.
    selected = None
    for focal in (1, 2, 0):
        for treatment in ("spot", "advance"):
            for history in build_panel(focal, "00", treatment):
                env = history.instantiate(check_invariants=False)
                accepted_outgoing = False
                for buyer in range(3):
                    if buyer == focal or env.offers[focal, buyer] == 0:
                        continue
                    bit = env.partners[buyer].index(focal)
                    accepted_outgoing |= bool(history.fixed_final_actions[buyer] & (1 << bit))
                if accepted_outgoing:
                    selected = history
                    break
            if selected is not None:
                break
        if selected is not None:
            break
    assert selected is not None
    legal = np.flatnonzero(selected.mask)
    batch = TrainingBatch(tuple(selected for _ in legal), selected.focal)
    rewards = batch.settle(legal)
    for action, reward in zip(legal, rewards):
        env = selected.instantiate()
        _, original_rewards, _, _, _ = env.step(selected.joint_actions(action))
        assert reward == pytest.approx(original_rewards[COUNTRIES[selected.focal]], abs=1e-12)
        assert env.metrics["sale_receipts_by_country"][selected.focal] > 0
