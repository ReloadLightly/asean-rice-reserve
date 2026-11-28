"""Independent E4 accounting, observation boundaries and paired uncertainty."""
from copy import deepcopy
from dataclasses import asdict
import math

import pytest

from e4.env import Env, Scenario
from e4.verify import demand_account, verify_aggregates, verify_trace


def trace(actions, regime="standby", delay=0, scenario=None):
    env = Env(regime=regime, extra_delay=delay,
              scenario=scenario or Scenario(0,1,0,3,1,5), record_trace=True)
    decisions = []
    for action in actions:
        decisions.append(dict(day=env.day,stage=env.stage,actor=env.actor,
                              observation=env.observe(),action=action))
        env.step(action)
    m = dict(env.metrics)
    m.update(offered=int(actions[0]>0), signed=int(actions[1]>0), called=int(actions[4]>0),
             ph_pre_order_tonnes=5000*actions[3], ph_post_order_tonnes=5000*actions[6],
             ph_pre_ordered=int(actions[3]>0),ph_post_ordered=int(actions[6]>0),
             vn_net_proceeds=m["vn_receipts"]-m["vn_export_cost"]-m["vn_storage_cost"])
    return dict(config=asdict(env.config),scenario=asdict(env.scenario),regime=regime,
                extra_delay=delay,decisions=decisions,events=env.trace,metrics=m,rewards=env.rewards)


def test_three_day_wait_is_three_thousand_tonne_days_and_deadline_uses_arrivals():
    answer = demand_account(0,1000,[(10,1000)],claim_day=7,deadline=10,horizon=70)
    assert answer["tonne_days"] == 3000
    assert answer["deadline_unmet_tonnes"] == answer["terminal_unmet_tonnes"] == 0
    assert answer["consumption_events"] == [(10,1000)]


def test_unordered_need_still_accrues_waiting_and_two_shortage_penalties():
    row = trace([0]*7,regime="commercial")
    result = verify_trace(row)
    assert result["ph_tonne_days"] == 5000*63
    assert result["ph_deadline_shortage_tonnes"] == result["ph_terminal_shortage_tonnes"] == 5000
    assert result["ph_loss"] == 5000*(63*12+700+800)


def test_equivalent_calls_and_commercial_orders_arrive_identically_at_equal_speed():
    standby = trace([1,1,0,0,1,0,0])
    commercial = trace([0,0,0,0,0,1,1],regime="commercial")
    left, right = verify_trace(standby), verify_trace(commercial)
    dates = lambda record: [(x["day"],x["lots"]) for x in record["events"] if x["event"] == "arrival"]
    assert dates(standby) == dates(commercial) == [(13,1)]
    assert left["ph_tonne_days"] == right["ph_tonne_days"] == 30000
    assert left["ph_loss"] == right["ph_loss"]
    # Equal shipping does not erase the explicitly modeled standby carrying cost.
    assert right["vn_reward"]-left["vn_reward"] == 25000


def test_binding_stock_is_unavailable_domestically_and_uncalled_stock_is_released():
    scenario = Scenario(0,3,1,2,2,5)
    bound = verify_trace(trace([2,1,0,0,2,0,0],scenario=scenario))
    assert bound["vn_domestic_shortage_tonnes"] == 10000
    assert bound["vn_net_proceeds"] == 750000
    assert bound["vn_reward"] == -8250000
    released = verify_trace(trace([2,1,0,0,0,0,0],scenario=scenario))
    assert released["vn_released_tonnes"] == 10000
    assert released["vn_domestic_shortage_tonnes"] == 0
    assert released["vn_reward"] == -50000


@pytest.mark.parametrize("change", ("arrival","shipment_quantity","reward","hidden_observation","waiting_interval"))
def test_verifier_rejects_tampered_primitives_payoffs_and_information(change):
    row = deepcopy(trace([1,1,0,0,1,0,0]))
    if change == "arrival":
        next(x for x in row["events"] if x["event"] == "arrival")["day"] += 1
    elif change == "shipment_quantity":
        next(x for x in row["events"] if x["event"] == "sale")["lots"] += 1
    elif change == "reward":
        row["rewards"]["PH"] += 1
    elif change == "hidden_observation":
        row["decisions"][1]["observation"]["requirement_lots"] = 1
    else:
        next(x for x in row["events"] if x["event"] == "backlog_interval")["start_day"] += 1
    with pytest.raises(AssertionError):
        verify_trace(row)


def test_paired_scenario_error_uses_draw_multiplicity_after_averaging_training_seeds():
    cases = []
    for seed,commercial,standby in ((0,[1,3],[2,1]),(1,[2,2],[5,1])):
        for arm,values in (("commercial",commercial),("standby",standby)):
            for sid,weight,value in zip(("a","b"),(1,3),values):
                cases.append(dict(method="learned",seed=seed,extra_delay=0,regime=arm,
                                  scenario_id=sid,multiplicity=weight,quantity=value))
    by_seed = [dict(method="learned",seed=0,extra_delay=0,metric="quantity",commercial=2.5,standby=1.25,difference=-1.25),
               dict(method="learned",seed=1,extra_delay=0,metric="quantity",commercial=2,standby=2,difference=0)]
    half = 12.706204736432095*.625
    summary = [dict(method="learned",extra_delay=0,metric="quantity",commercial=2.25,standby=1.625,
                    difference=-.625,seed_sd=1.25/math.sqrt(2),t95_low=-.625-half,
                    t95_high=-.625+half,scenario_se=.875)]
    result = verify_aggregates(cases,by_seed,summary,("quantity",),{})
    assert result["held_out_draws"] == 4 and result["unique_scenarios"] == 2
    summary[0]["scenario_se"] = 0
    with pytest.raises(AssertionError,match="scenario_se"):
        verify_aggregates(cases,by_seed,summary,("quantity",),{})
