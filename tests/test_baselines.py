import numpy as np
import pytest

from rice_reserve.baselines import SelfInsurance, ThresholdPolicy, planner_metrics
from rice_reserve.env import Config, RiceReserveEnv, make_scenario


def run(policy, scenario, treatment="advance", config=None):
    env = RiceReserveEnv(config, treatment, record_trace=False)
    obs, _ = env.reset(options={"scenario": scenario})
    while env.agents:
        obs, *_ = env.step(policy.actions(obs))
    return env


def test_self_insurance_has_no_trades():
    scenario = {"losses": [6, 0, 0], "forecasts": [1, 0, 0]}
    env = run(SelfInsurance(), scenario)
    assert env.metrics["unmet_by_country"] == [4, 0, 0]
    assert env.metrics["shipment_total"] == 0
    assert env.metrics["regional_loss"] == 40


def test_threshold_posterior_and_private_forecasts():
    policy = ThresholdPolicy(Config(), "advance", -4)
    assert policy.hit_prior == pytest.approx(7 / 12)
    assert policy._hit_posterior(1) == pytest.approx(21 / 26)
    assert policy._hit_posterior(0) == pytest.approx(7 / 22)
    env = RiceReserveEnv()
    obs_a, _ = env.reset(options={"scenario": {"losses": [6, 0, 0],
                                               "forecasts": [0, 0, 0]}})
    action_a = policy.action("Indonesia", obs_a["Indonesia"])
    obs_b, _ = env.reset(options={"scenario": {"losses": [0, 6, 10],
                                               "forecasts": [0, 1, 1]}})
    np.testing.assert_array_equal(obs_a["Indonesia"]["observation"],
                                  obs_b["Indonesia"]["observation"])
    assert policy.action("Indonesia", obs_b["Indonesia"]) == action_a


def test_acceptance_uses_individual_cost_and_can_decline():
    # At the spot stage Indonesia has two spare kt. Philippines needs two kt.
    # Accepting the fixed partner's offer costs 2.2, avoiding shortage loss 20.
    cfg = Config(stocks=(4, 0), normal_harvest=(0, 0), demand=(2, 2))
    policy = ThresholdPolicy(cfg, "spot", 0)
    env = RiceReserveEnv(cfg, "spot")
    obs, _ = env.reset(options={"scenario": {"losses": [0, 0], "forecasts": [0, 0]}})
    for _ in range(2):
        obs, *_ = env.step(SelfInsurance().actions(obs))
    assert policy.action("Indonesia", obs["Indonesia"]) == env.encode_offer(0, 1, 2)
    obs, *_ = env.step(policy.actions(obs))
    assert policy.action("Philippines", obs["Philippines"]) == 1
    obs, *_ = env.step(policy.actions(obs))
    assert env.metrics["unmet_by_country"] == [0, 0]
    assert env.metrics["domestic_cost_by_country"] == pytest.approx([-2, 2.2])

    # When the prospective buyer already has enough rice, it rejects the same
    # physically feasible offer, because unneeded rice has no salvage value.
    cfg = Config(stocks=(4, 2), normal_harvest=(0, 0), demand=(2, 2))
    env = RiceReserveEnv(cfg, "spot")
    policy = ThresholdPolicy(cfg, "spot", 0)
    obs, _ = env.reset(options={"scenario": {"losses": [0, 0], "forecasts": [0, 0]}})
    for _ in range(2):
        obs, *_ = env.step(SelfInsurance().actions(obs))
    obs, *_ = env.step({"Indonesia": env.encode_offer(0, 1, 2), "Philippines": 0})
    assert policy.action("Philippines", obs["Philippines"]) == 0


def test_two_country_planner_analytic_optimum():
    cfg = Config(stocks=(4, 0), normal_harvest=(0, 0), demand=(2, 2))
    result = planner_metrics(cfg, {"losses": [0, 0]})
    assert result["deliveries"] == [[0, 2], [0, 0]]
    assert result["regional_unmet"] == 0
    assert result["regional_loss"] == pytest.approx(0.2)
    assert result["remaining_by_country"] == [0, 0]


def test_planner_lot_constraints_and_deterministic_tie_break():
    # A has 3 kt to spare but can only ship even lots; C and B each need 2 kt.
    # Shipping 4 reduces net shortage by 3, though A then misses one kt.
    # Equal regional shortage plans are resolved by minimum shipped volume,
    # then the lexicographic (A->B, A->C, B->A, ...) flow vector.
    cfg = Config(stocks=(5, 0, 0), normal_harvest=(0, 0, 0), demand=(2, 2, 2))
    result = planner_metrics(cfg, {"losses": [0, 0, 0]})
    assert result["deliveries"] == [[0, 2, 2], [0, 0, 0], [0, 0, 0]]
    assert result["unmet_by_country"] == [1, 0, 0]
    assert result["regional_loss"] == pytest.approx(10.4)

    cfg = Config(stocks=(4, 0, 0), normal_harvest=(0, 0, 0), demand=(2, 2, 2))
    result = planner_metrics(cfg, {"losses": [0, 0, 0]})
    assert result["deliveries"] == [[0, 0, 2], [0, 0, 0], [0, 0, 0]]


@pytest.mark.parametrize("treatment", ["spot", "advance"])
@pytest.mark.parametrize("threshold", [-4, -2, 0, 2, 4])
def test_rule_feasibility_and_planner_bound(treatment, threshold):
    cfg = Config()
    rule = ThresholdPolicy(cfg, treatment, threshold)
    for seed in range(12):
        scenario = make_scenario(seed)
        env = run(rule, scenario, treatment, cfg)
        env.assert_invariants()
        planner = planner_metrics(cfg, scenario)
        flows = np.asarray(planner["deliveries"])
        supply = np.asarray(cfg.stocks) + np.asarray(cfg.normal_harvest) - scenario["losses"]
        assert (flows.sum(axis=1) <= cfg.export_capacity).all()
        assert (flows.sum(axis=0) <= cfg.import_capacity).all()
        assert (flows.sum(axis=1) <= supply).all()
        assert np.all(flows % 2 == 0)
        assert planner["regional_loss"] <= env.metrics["regional_loss"] + 1e-8
        assert sum(planner["remaining_by_country"]) + sum(
            planner["consumed_by_country"]) == pytest.approx(supply.sum())


def test_planner_does_not_see_private_forecast():
    cfg = Config()
    a = planner_metrics(cfg, {"losses": [6, 10, 0], "forecasts": [0, 0, 0]})
    b = planner_metrics(cfg, {"losses": [6, 10, 0], "forecasts": [1, 1, 1]})
    assert a == b
