"""E4 stocks, delivery timing, national accounting and information boundaries."""

from dataclasses import replace
import random

import pytest

from e4.env import Config, Env, Scenario


def run(scenario, actions, regime="standby", extra_delay=0, check=True):
    env = Env(regime, extra_delay, scenario, record_trace=True, check_invariants=check)
    for action in actions:
        env.step(action)
    assert env.done
    return env


def test_all_inventory_classes_and_stock_conservation():
    rng = random.Random(12)
    for regime in ("commercial", "standby"):
        for delay in (0, 7, 21, 42):
            for _ in range(30):
                env = Env(regime, delay, Scenario.sample(rng), record_trace=True)
                while not env.done:
                    env.step(rng.choice(env.legal_actions))
                    env.assert_invariants()
                assert all(s["status"] == "received" for s in env.shipments)
                assert env.vn_sold == env.vn_exported
                assert env.external_sold == env.external_exported
                assert env.ph_ordered == env.ph_received
                assert env.rewards["PH"] == -env.metrics["ph_loss"]
                assert env.rewards["VN"] == env.metrics["vn_reward"]


def test_signing_is_not_purchase_and_unused_reservations_release_before_listing():
    s = Scenario(1, 1, 0, 3, 2, 5)
    env = Env("standby", 42, s)
    env.step(2)
    env.step(1)
    assert env.signed == 2 and env.vn_free == 1
    assert env.shipments == [] and env.ph_purchase_cost == 0
    env.step(0)
    env.step(0)
    assert env.ph_remaining == 0
    env.step(0)
    assert env.signed == 0 and env.released == 2 and env.vn_free == 3
    assert env.legal_actions == (0, 1, 2)
    env.step(0)
    env.step(0)
    assert env.metrics["vn_domestic_shortage_tonnes"] == 0
    assert env.metrics["vn_storage_cost"] == 50_000
    assert env.metrics["ph_loss"] == 0


def test_called_stock_cannot_be_relisted_and_procurement_cap_combines_channels():
    env = Env("standby", 21, Scenario(0, 3, 1, 2, 2, 9))
    for action in (2, 1, 0, 0, 2):
        env.step(action)
    assert env.vn_free == 0 and env.legal_actions == (0,)
    env.step(0)
    assert env.legal_actions == (0, 1)
    with pytest.raises(ValueError):
        env.step(2)
    env.step(1)
    assert env.metrics["vn_domestic_shortage_tonnes"] == 10_000
    assert env.metrics["ph_ordered_tonnes"] == 15_000


def test_sold_stock_stays_locked_before_departure():
    env = Env("commercial", 42, Scenario(0, 3, 1, 3, 2, 9))
    for action in (0, 0, 2, 2):
        env.step(action)
    assert env.day == 7 and env.vn_stock == 3 and env.vn_free == 1
    assert env.vn_sold == 2 and env.vn_exported == 0
    assert env.shipments[0]["status"] == "sold"
    env.step(0)
    env.step(0)
    env.step(0)
    assert env.vn_consumed == 1 and env.vn_shortage == 1
    assert env.shipments[0]["dispatch_day"] == 43
    assert env.shipments[0]["arrival_day"] == 52


def test_vietnam_fills_first_external_supply_is_finite_and_listings_expire():
    env = Env("commercial", 7, Scenario(0, 3, 1, 3, 1, 5))
    for action in (0, 0, 2, 3):
        env.step(action)
    assert [(s["origin"], s["lots"]) for s in env.shipments] == [("VN", 2), ("external", 1)]
    assert env.external_free == 2 and env.listed == 0
    env.step(0)
    env.step(0)
    assert env.legal_actions == (0, 1, 2)
    env.step(0)
    assert env.metrics["vn_receipts"] == 4_800_000
    assert env.metrics["ph_purchase_cost"] == 7_500_000


def test_hand_calculated_backlog_deadline_and_terminal_costs():
    s = Scenario(0, 1, 1, 2, 1, 5)
    none = run(s, [0, 0, 0, 0, 0, 0, 0], regime="commercial")
    assert none.metrics["ph_tonne_days"] == 5000 * 63
    assert none.metrics["ph_loss"] == 5000 * (63 * 12 + 700 + 800)
    # Day7 ordinary order, dispatch29, arrival34: 27 backlog days and a missed deadline.
    delayed = run(s, [0, 0, 0, 0, 0, 0, 1], regime="commercial", extra_delay=21)
    assert delayed.metrics["ph_tonne_days"] == 5000 * 27
    assert delayed.metrics["ph_deadline_shortage_tonnes"] == 5000
    assert delayed.metrics["ph_terminal_shortage_tonnes"] == 0
    assert delayed.metrics["ph_loss"] == 5000 * (500 + 27 * 12 + 700)


def test_standby_and_ordinary_share_physical_transit_and_price():
    s = Scenario(0, 1, 1, 2, 1, 9)
    standby = run(s, [1, 1, 0, 0, 1, 0, 0], extra_delay=0)
    ordinary = run(s, [0, 0, 0, 0, 0, 1, 1], regime="commercial", extra_delay=0)
    assert standby.shipments[0]["dispatch_day"] == ordinary.shipments[0]["dispatch_day"] == 8
    assert standby.shipments[0]["arrival_day"] == ordinary.shipments[0]["arrival_day"] == 17
    assert standby.metrics["ph_purchase_cost"] == ordinary.metrics["ph_purchase_cost"] == 2_500_000
    assert standby.metrics["ph_tonne_days"] == ordinary.metrics["ph_tonne_days"] == 50_000
    assert standby.metrics["vn_reward"] == ordinary.metrics["vn_reward"] - 25_000


def test_external_and_vietnam_ordinary_transit_are_identical():
    s = Scenario(0, 3, 1, 3, 1, 5)
    env = run(s, [0, 0, 1, 3, 0, 0, 0], regime="commercial", extra_delay=7)
    assert {p["dispatch_day"] for p in env.shipments} == {8}
    assert {p["arrival_day"] for p in env.shipments} == {13}
    assert env.metrics["ph_tonne_days"] == 15_000 * 6


def test_deadline_is_measured_after_same_day_arrivals():
    # This boundary fixture changes dispatch handling to two days, putting an
    # ordinary day7 purchase exactly on day21; the experiment itself uses one.
    env = Env("commercial", 7, Scenario(0, 1, 0, 2, 1, 5),
              config=Config(base_dispatch_days=2), record_trace=True)
    for action in (0, 0, 0, 0, 0, 0, 1):
        env.step(action)
    assert env.shipments[0]["arrival_day"] == 21
    assert env.metrics["ph_deadline_shortage_tonnes"] == 0
    assert env.metrics["ph_tonne_days"] == 5000 * 14
    events = [e["event"] for e in env.trace if e["day"] == 21]
    assert events.index("arrival") < events.index("consumption") < events.index("deadline")


def test_future_shocks_and_private_counterpart_state_never_enter_observations():
    left = Scenario(0, 1, 1, 2, 1, 5)
    right = Scenario(1, 3, 0, 2, 2, 5)
    a, b = Env(scenario=left), Env(scenario=right)
    assert a.observe() == b.observe() and a.state_key() == b.state_key()  # VN day0.
    a.step(1)
    b.step(1)
    # For PH, varying its unrevealed requirement and all private VN inputs is invisible.
    c = Env(scenario=left)
    d = Env(scenario=replace(left, ph_requirement=3, vn_stock=3, vn_claim=2))
    c.step(1)
    d.step(1)
    assert c.observe() == d.observe() and c.state_key() == d.state_key()
    for action in (0, 0, 0):
        c.step(action)
        d.step(action)
    assert c.observe()["requirement_lots"] == 1
    assert d.observe()["requirement_lots"] == 3
    assert "claim_lots" not in c.observe()


def test_private_pipelines_include_real_amount_and_eta_without_future_information():
    env = Env("commercial", 21, Scenario(0, 3, 1, 2, 2, 9))
    for action in (0, 0, 1, 2):
        env.step(action)
    obs = env.observe()
    assert obs["pipeline"] == [
        {"lots": 1, "eta": 31, "dispatch_day": 22, "status": "sold", "channel": "ordinary", "origin": "VN"},
        {"lots": 1, "eta": 31, "dispatch_day": 22, "status": "sold", "channel": "ordinary", "origin": "external"}]
    env.step(0)
    assert len(env.observe()["pipeline"]) == 1  # VN sees only its own outgoing order.
    assert "warning" not in env.observe() and "requirement_lots" not in env.observe()


def test_replay_is_deterministic_and_fast_mode_has_identical_physics():
    rng = random.Random(3)
    scenario = Scenario.sample(rng)
    first = Env("standby", 42, scenario, record_trace=True)
    actions = []
    while not first.done:
        actions.append(rng.choice(first.legal_actions))
        first.step(actions[-1])
    second = run(scenario, actions, extra_delay=42, check=False)
    assert first.trace == second.trace
    assert first.metrics == second.metrics
    assert first.rewards == second.rewards
    assert Scenario.sample(random.Random(99)) == Scenario.sample(random.Random(99))
