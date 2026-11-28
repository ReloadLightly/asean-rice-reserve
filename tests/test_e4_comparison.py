"""Preserve paired uncertainty and the comparator's ordering information."""
import csv

import pytest

from e4.report import summarize


def test_seed_and_scenario_variation_use_different_units(tmp_path):
    # Both learners face exactly the same two shock types in proportions 1:3.
    cases = []
    for seed, effects in enumerate(((4, 0), (0, 0))):
        for i, mult in enumerate((1, 3)):
            for regime in ("commercial","standby"):
                cases.append(dict(method="learned", seed=seed, extra_delay=0,
                                  regime=regime, scenario_id=i, multiplicity=mult,
                                  wait=effects[i] if regime == "standby" else 0))
    summary, = summarize(tmp_path, cases, ("wait",), {})
    assert summary["difference"] == .5
    assert summary["seed_sd"] == pytest.approx(.5**.5)  # paired seed means 1 and 0
    assert summary["scenario_se"] == pytest.approx(.5)  # seed-averaged draws 2,0,0,0
    assert summary["t95_low"] < 0 < summary["t95_high"]
    with (tmp_path / "by_seed.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 2


def test_fast_call_replaces_only_late_arrivals_in_ordering_rule():
    from e4.evaluate import stock_rule
    obs = dict(stage="ph_call7", day=7, extra_delay=21, transit=5, legal_actions=(0,1,2),
               remaining_need_lots=2, pipeline=[{"lots":2, "eta":27}])
    assert stock_rule(obs) == 2
    obs["pipeline"][0]["eta"] = 13
    assert stock_rule(obs) == 0
    obs.update(stage="ph_order7", pipeline=[{"lots":2, "eta":27}])
    assert stock_rule(obs) == 0
