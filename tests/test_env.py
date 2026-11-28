"""Accounting, causal timing, deterministic replay, and solved decisions."""

import json
from pathlib import Path

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from rice_reserve.env import Config, RiceReserveEnv, make_scenario


def scenario(losses, forecasts=None):
    return {"seed": 0, "regime": "fixed", "losses": losses,
            "forecasts": forecasts or [0] * len(losses)}


def noops(env):
    return {a: 0 for a in env.agents}


def action(env, country, code):
    result = noops(env)
    result[env.possible_agents[country]] = code
    return result


def test_default_inputs_match_sourced_earmark_scale_and_synthetic_table():
    data = json.loads((Path(__file__).parents[1] / "data/country_inputs.json").read_text())
    cfg = Config()
    rows = data["countries"]
    assert cfg.countries == tuple(row["name"] for row in rows)
    assert cfg.stocks == tuple(row["initial_stock_kt"] for row in rows)
    assert cfg.stocks == tuple(row["source_earmark_tonnes"] / 1000 for row in rows)
    assert cfg.demand == tuple(row["demand_kt"] for row in rows)
    assert cfg.normal_harvest == tuple(row["normal_harvest_kt"] for row in rows)


def test_pettingzoo_api():
    parallel_api_test(RiceReserveEnv(record_trace=False), num_cycles=30)


@pytest.mark.parametrize("treatment", ["spot", "advance"])
def test_conservation_random_legal_actions(treatment):
    rng = np.random.default_rng(1)
    env = RiceReserveEnv(treatment=treatment)
    for seed in range(100):
        observations, _ = env.reset(seed=seed)
        while env.agents:
            actions = {a: int(rng.choice(np.flatnonzero(observations[a]["action_mask"])))
                       for a in env.agents}
            observations, _, _, _, _ = env.step(actions)
            env.assert_invariants()
        assert np.isclose(sum(env.config.stocks) + env.harvested.sum(),
                          sum(env.metrics["consumed_by_country"]) + env.inventory.sum())
        np.testing.assert_allclose(env.commitments, env.deliveries)
        assert env.metrics["regional_domestic_cost"] == pytest.approx(
            env.config.freight * env.metrics["shipment_total"])
        for record in env.trace:
            assert np.all(np.asarray(record["inventory"]) >= 0)
            assert np.all(np.asarray(record["reserved"]) <= record["inventory"])


def test_binding_contract_settles_even_when_exporter_is_short():
    env = RiceReserveEnv()
    env.reset(options={"scenario": scenario([10, 0, 0])})
    env.step(action(env, 0, env.encode_offer(0, 1, 4)))
    env.step(action(env, 1, 1))  # First partner of Philippines is Indonesia.
    assert env.reserved.tolist() == [4, 0, 0]
    assert env.inventory.tolist() == [14, 24, 27]
    env.step(noops(env))
    env.step(noops(env))
    assert env.deliveries[0, 1] == 4
    assert env.metrics["unmet_by_country"][0] == 12
    assert env.metrics["sale_receipts_by_country"][0] == 4


def test_no_double_promise_and_competing_partners():
    cfg = Config(stocks=(4, 0, 0), normal_harvest=(0, 0, 0), demand=(0, 4, 4))
    env = RiceReserveEnv(cfg)
    env.reset(options={"scenario": scenario([0, 0, 0])})
    env.step(action(env, 0, env.encode_offer(0, 1, 4)))
    env.step(action(env, 1, 1))
    assert env.reserved[0] == 4
    assert env.action_mask(0).tolist() == [1, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="Illegal"):
        env.step(action(env, 0, env.encode_offer(0, 2, 2)))
    env.step(noops(env))
    env.step(noops(env))
    assert env.metrics["unmet_by_country"] == [0, 0, 4]


def test_shipments_have_equal_timing_and_arrive_before_consumption():
    env = RiceReserveEnv()
    env.reset(options={"scenario": scenario([0, 0, 0])})
    env.step(action(env, 0, env.encode_offer(0, 1, 2)))
    env.step(action(env, 1, 1))
    env.step(action(env, 0, env.encode_offer(0, 2, 2)))
    env.step(action(env, 2, 1))
    assert {s["market"] for s in env.shipments} == {"advance", "spot"}
    assert all(s["dispatch_time"] == 2 and s["arrival_time"] == 3
               for s in env.shipments)
    times = [r["time"] for r in env.trace]
    assert times == sorted(times)
    assert [r["event"] for r in env.trace][-1] == "consumption"
    assert any(r["in_transit"] > 0 for r in env.trace)


def test_pre_observations_and_masks_do_not_leak_future_or_partner_forecasts():
    envs = [RiceReserveEnv(), RiceReserveEnv()]
    envs[0].reset(options={"scenario": scenario([0, 0, 10], [1, 0, 0])})
    envs[1].reset(options={"scenario": scenario([10, 6, 0], [1, 1, 1])})
    for phase in (0, 1):
        for key in ("observation", "action_mask"):
            np.testing.assert_array_equal(envs[0].observe("Indonesia")[key],
                                          envs[1].observe("Indonesia")[key])
        for env in envs:
            env.step(noops(env))
    assert not np.array_equal(envs[0].observe("Indonesia")["observation"],
                              envs[1].observe("Indonesia")["observation"])


def test_offers_only_visible_to_the_recipient():
    env = RiceReserveEnv()
    env.reset(options={"scenario": scenario([0, 0, 0])})
    env.step(action(env, 0, env.encode_offer(0, 1, 4)))
    indices = [env.observation_feature_names.index(f"incoming_offer_{a}")
               for a in env.possible_agents]
    assert env.observe("Philippines")["observation"][indices].sum() > 0
    assert env.observe("Thailand")["observation"][indices].sum() == 0


def test_deterministic_replay():
    def run(check=True):
        env = RiceReserveEnv(check_invariants=check)
        obs, _ = env.reset(seed=51)
        while env.agents:
            acts = {a: int(np.flatnonzero(obs[a]["action_mask"])[-1]) for a in env.agents}
            obs, _, _, _, _ = env.step(acts)
        return env.scenario, env.trace, env.metrics
    assert run() == run()
    assert run() == run(False)
    assert make_scenario(42) == make_scenario(42)


def test_spot_treatment_disables_only_advance_actions():
    env = RiceReserveEnv(treatment="spot")
    env.reset(seed=4)
    for _ in range(2):
        assert all(np.count_nonzero(env.action_mask(a)) == 1 for a in env.agents)
        env.step(noops(env))
    assert all(np.count_nonzero(env.action_mask(a)) > 1 for a in env.agents)


def test_inbound_capacity_requires_selecting_between_offers():
    env = RiceReserveEnv(Config(import_capacity=4))
    env.reset(options={"scenario": scenario([0, 0, 0])})
    actions = noops(env)
    actions["Indonesia"] = env.encode_offer(0, 2, 4)
    actions["Philippines"] = env.encode_offer(1, 2, 4)
    env.step(actions)
    assert env.action_mask("Thailand").tolist() == [1, 1, 1, 0, 0]


def test_two_country_backward_induction_fixed_seller():
    """Fixed seller offers 2 at spot: buyer's exact best response is accept.

    Buyer loss(decline)=10*2=20; loss(accept)=2*(1+0.1)=2.2.
    Seller consumes 2 and receives 2, so its loss is -2. Declining advance
    offers has no consequence under this fixed seller policy.
    """
    cfg = Config(stocks=(4, 0), normal_harvest=(0, 0), demand=(2, 2))
    outcomes = {}
    for accept in (0, 1):
        env = RiceReserveEnv(cfg, treatment="spot")
        env.reset(options={"scenario": scenario([0, 0])})
        env.step(noops(env))
        env.step(noops(env))
        env.step(action(env, 0, env.encode_offer(0, 1, 2)))
        env.step(action(env, 1, accept))
        outcomes[accept] = env.metrics["loss_by_country"]
    assert outcomes[0] == [0, 20]
    assert outcomes[1] == [-2, 2.2]
    assert min(outcomes, key=lambda a: outcomes[a][1]) == 1


def test_two_country_precommitment_backward_induction_with_harvest_risk():
    """A fixed buyer accepts; uncertain seller chooses whether to commit.

    Initial stock 4, demand 4; harvest is 0 or 4 with equal probability.
    Fixed buyer declines spot offers. Committing 2 has loss 18 in the bad
    harvest and -2 in the good harvest, expected loss 8. No commitment has
    loss 0 in both states. Therefore the seller declines the pre-contract.
    This verifies voluntary decline despite a possible regional shortage gain.
    """
    cfg = Config(stocks=(4, 0), normal_harvest=(4, 0), demand=(4, 2))
    expected_loss = {}
    for quantity in (0, 2, 4):
        losses = []
        for harvest_loss in (0, 4):
            env = RiceReserveEnv(cfg)
            env.reset(options={"scenario": scenario([harvest_loss, 0])})
            offer = 0 if quantity == 0 else env.encode_offer(0, 1, quantity)
            env.step(action(env, 0, offer))
            env.step(action(env, 1, int(quantity > 0)))
            env.step(noops(env))
            env.step(noops(env))
            losses.append(env.metrics["loss_by_country"][0])
        expected_loss[quantity] = np.mean(losses)
    assert expected_loss == {0: 0, 2: 8, 4: 16}
    assert min(expected_loss, key=expected_loss.get) == 0
