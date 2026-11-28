"""The E3 reference obeys the focal actor's information boundary."""

from types import SimpleNamespace

import numpy as np
import pytest

from e3.evaluate import (METRICS, challenge_weights, metric_vector,
                         observational_reference, policy_outcomes, summarize)
from e2.decision import decision_state
from rice_reserve.env import RiceReserveEnv


def history(observation, mask=(1, 1, 0, 0, 0), covered=False, regime="localized"):
    return SimpleNamespace(observation=np.asarray(observation, dtype=np.float32),
                           mask=np.asarray(mask, dtype=bool), covered=covered,
                           scenario={"regime": regime})


def losses_payoffs(rows):
    result = np.zeros((len(rows), 5, len(METRICS)))
    result[:, :, 0] = rows
    return result


def test_reference_averages_hidden_states_before_minimizing():
    histories = [history([1, 2]), history([1, 2])]
    payoffs = losses_payoffs([[0, 4, 0, 0, 0], [10, 0, 0, 0, 0]])
    weights = np.array([.25, .75])
    ref = observational_reference(histories, payoffs, weights)
    np.testing.assert_allclose(ref.action_losses[:, :2], [[7.5, 1], [7.5, 1]])
    assert ref.optimal_actions[:, 1].all()
    assert (ref.group_ids == 0).all()
    assert np.average(ref.outcomes[:, 0], weights=weights) == 1
    # A hidden-state oracle would achieve zero; it is not attainable here.
    assert np.average(np.min(payoffs[:, :2, 0], axis=1), weights=weights) == 0
    policy = policy_outcomes(histories, payoffs, ref, [0, 0])
    np.testing.assert_allclose(policy["regret"], 6.5)
    with pytest.raises(ValueError, match="identical observations"):
        policy_outcomes(histories, payoffs, ref, [0, 1])


def test_national_ties_get_full_credit_and_reference_mixes_partner_outcomes():
    histories = [history([1])]
    payoffs = losses_payoffs([[2, 2, 0, 0, 0]])
    payoffs[0, 0, 1] = 7
    payoffs[0, 1, 1] = 3
    ref = observational_reference(histories, payoffs, np.array([1.]))
    assert ref.optimal_actions[0, :2].all()
    assert not ref.consequential[0]
    assert ref.outcomes[0, 1] == 5
    assert policy_outcomes(histories, payoffs, ref, [0])["optimal"][0] == 1
    assert policy_outcomes(histories, payoffs, ref, [1])["optimal"][0] == 1
    assert policy_outcomes(histories, payoffs, ref)["buy"][0] == .5


def test_challenge_is_nonforced_observable_stratum_reweighting():
    histories = [history([0], covered=True), history([1], covered=False),
                 history([2], mask=(1, 0, 0, 0, 0), covered=False)]
    balanced, available = challenge_weights(histories, np.array([.1, .3, .6]))
    np.testing.assert_allclose(balanced, [.5, .5, 0])
    assert available == {"covered_nonforced_natural_mass": .1,
                         "short_nonforced_natural_mass": .3, "available": True}
    absent, available = challenge_weights(histories[:1], np.array([1.]))
    assert absent is None and not available["available"]


def test_statistics_condition_weights_and_do_not_count_forced_passes_as_success():
    histories = [history([0], covered=True), history([1], covered=False),
                 history([2], mask=(1, 0, 0, 0, 0), regime="correlated")]
    payoffs = losses_payoffs([[0, 2, 0, 0, 0], [10, 0, 0, 0, 0], [7, 0, 0, 0, 0]])
    weights = np.array([.1, .3, .6])
    ref = observational_reference(histories, payoffs, weights)
    policy = policy_outcomes(histories, payoffs, ref, [0, 0, 0])
    archived = payoffs[:, 0]
    stats = summarize(histories, weights, ref, policy, archived, np.ones(3, bool))
    assert stats["nonforced_frequency"] == pytest.approx(.4)
    assert stats["optimal_rate_consequential"] == pytest.approx(.25)
    assert stats["conditional_regret"] == pytest.approx(3)
    assert stats["conditional_regret_nonforced"] == pytest.approx(7.5)
    assert stats["buy_if_short_nonforced"] == 0
    assert stats["decline_if_covered_nonforced"] == 1
    assert stats["own_loss"] - np.average(ref.outcomes[:, 0], weights=weights) == pytest.approx(3)
    conditioned = summarize(histories, weights, ref, policy, archived, [1, 1, 0])
    assert conditioned["conditioning_mass"] == pytest.approx(.4)
    assert conditioned["conditional_regret"] == pytest.approx(7.5)


def test_original_environment_hand_checks_buy_when_short_decline_when_covered():
    histories, payoffs = [], []
    for preimports, expected in ((0, [40, 22.2, 22.2, 4.4]),
                                 (4, [4.4, 6.6, 6.6, 8.8])):
        env, obs = decision_state(6, preimports)
        h = history(obs["Indonesia"]["observation"],
                    mask=obs["Indonesia"]["action_mask"], covered=bool(preimports))
        histories.append(h)
        matrix = np.full((5, len(METRICS)), np.nan)
        for action in range(4):
            env, _ = decision_state(6, preimports)
            env.step({"Indonesia": action, "Philippines": 0, "Thailand": 0})
            matrix[action] = metric_vector(env.metrics, 0)
        np.testing.assert_allclose(matrix[:4, 0], expected, atol=1e-12)
        payoffs.append(matrix)
    ref = observational_reference(histories, np.array(payoffs), np.array([.5, .5]))
    np.testing.assert_array_equal(np.argmax(ref.optimal_actions, axis=1), [3, 0])


def test_actual_hidden_simultaneous_export_requires_observational_reference():
    # Indonesia's outgoing offer is fixed. Its buyer's simultaneous acceptance
    # is hidden from the focal final observation, yet changes Indonesia's need.
    def state():
        env = RiceReserveEnv(treatment="spot", record_trace=False)
        scenario = {"seed": 123, "regime": "localized", "losses": [0, 6, 0],
                    "forecasts": [0, 1, 0]}
        env.reset(seed=123, options={"scenario": scenario})
        env.step({name: 0 for name in env.agents})
        env.step({name: 0 for name in env.agents})
        env.step({"Indonesia": env.encode_offer(0, 1, 4),
                  "Philippines": env.encode_offer(1, 0, 2),
                  "Thailand": env.encode_offer(2, 0, 2)})
        return env
    histories, payoffs = [], []
    for partner_acceptance in (0, 1):
        env = state()
        obs = env.observe("Indonesia")
        histories.append(history(obs["observation"], obs["action_mask"], covered=True))
        matrix = np.full((5, len(METRICS)), np.nan)
        for action in range(4):
            env = state()
            env.step({"Indonesia": action, "Philippines": partner_acceptance, "Thailand": 0})
            matrix[action] = metric_vector(env.metrics, 0)
        payoffs.append(matrix)
    payoffs = np.array(payoffs)
    np.testing.assert_allclose(payoffs[:, :4, 0], [[0, 2.2, 2.2, 4.4], [16, -1.8, -1.8, .4]])
    ref = observational_reference(histories, payoffs, np.array([.5, .5]))
    assert (ref.group_ids == 0).all()
    np.testing.assert_array_equal(ref.optimal_actions[0], [False, True, True, False, False])
    assert np.average(ref.outcomes[:, 0]) == pytest.approx(.2)
    assert np.average(np.nanmin(payoffs[:, :, 0], axis=1)) == pytest.approx(-.9)
