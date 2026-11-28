"""Tests of original-draw weighting and action-selected descriptive contrasts."""
import copy
import csv

import pytest

from e4.subgroups import METRICS, paired_called_seasons, paired_subgroups, summarize


@pytest.fixture
def panels():
    # A occurs twice; B/C once. These are original draws, not four unique cases.
    scenarios = [dict(draw=i, scenario_id=sid, ph_stock=stock, ph_requirement=need,
                      vn_stock=vn, vn_claim=claim)
                 for i, (sid, stock, need, vn, claim) in enumerate([
                     ("a", 1, 1, 2, 2), ("a", 1, 1, 2, 2),
                     ("b", 1, 1, 3, 1), ("c", 0, 3, 3, 2)])]
    cases = []
    for seed in (0, 1):
        for sid, count in (("a", 2), ("b", 1), ("c", 1)):
            called = (seed == 0 and sid == "a") or sid == "b"
            loss_change = {("a", 0): -20, ("b", 0): -40, ("b", 1): 100}.get((sid, seed), 0)
            reward_change = {("a", 0): 5, ("b", 0): -4, ("b", 1): 7}.get((sid, seed), 0)
            for regime in ("commercial", "standby"):
                row = dict(method="learned", seed=seed, extra_delay=21, scenario_id=sid,
                           multiplicity=count, regime=regime)
                row.update({column: 200 for column in METRICS.values()})
                row["called"] = int(regime == "standby" and called)
                if regime == "standby":
                    row["ph_loss"] += loss_change
                    row["ph_tonne_days"] += loss_change
                    row["vn_reward"] += reward_change
                cases.append(row)
    return cases, scenarios


def test_called_pool_weights_each_seed_and_original_draw_equally(panels):
    rows = paired_called_seasons(*panels)
    all_row = next(row for row in rows if row["vn_opening_surplus_lots"] == "all")
    # Seed 0 has three calls, seed 1 one. Pool their four original seed/draws;
    # an equal average of the two conditional seed means would incorrectly be 110/3.
    assert all_row["n_seeds"] == 2
    assert all_row["evaluated_seed_draws"] == 8
    assert all_row["called_count"] == 4
    assert all_row["called_share"] == .5
    assert all_row["difference_ph_loss"] == 5
    assert all_row["difference_ph_tonne_days"] == 5
    assert all_row["difference_vn_reward"] == 13 / 4
    assert all_row["both_improve_count"] == 2
    assert all_row["both_improve_share"] == .5
    strata = [row for row in rows if row["vn_opening_surplus_lots"] != "all"]
    for field in ("evaluated_seed_draws", "called_count", "both_improve_count"):
        assert sum(row[field] for row in strata) == all_row[field]
    zero = next(row for row in strata if row["vn_opening_surplus_lots"] == 0)
    assert zero["called_share"] == .5
    assert zero["difference_ph_loss"] == -20


def test_no_calls_have_blank_conditional_means_and_strict_improvement(panels):
    cases, scenarios = panels
    rows = paired_called_seasons(cases, scenarios)
    no_calls = next(row for row in rows if row["vn_opening_surplus_lots"] == 1)
    assert no_calls["evaluated_seed_draws"] == 2
    assert no_calls["called_count"] == no_calls["both_improve_count"] == 0
    assert no_calls["called_share"] == 0
    assert no_calls["difference_ph_loss"] is None
    assert no_calls["both_improve_share"] is None
    # Equal Vietnamese reward is not a strict improvement, despite lower PH loss.
    for row in cases:
        if row["regime"] == "standby" and row["scenario_id"] == "a":
            row["vn_reward"] = 200
    assert paired_called_seasons(cases, scenarios)[0]["both_improve_count"] == 0


def test_exogenous_subgroups_keep_equal_seed_means_and_natural_panel_counts(panels):
    rows = paired_subgroups(*panels)
    selected = [r for r in rows if r["stratum"] == "ph_net_need_lots"
                and r["stratum_lots"] == 0 and r["metric"] == "ph_loss"]
    assert [r["difference"] for r in selected] == pytest.approx([-80 / 3, 100 / 3, 10 / 3])
    assert all(r["natural_draws"] == 3 and r["total_draws"] == 4
               and r["natural_fraction"] == .75 for r in selected)
    assert selected[-1]["n_seeds"] == 2
    empty = next(r for r in rows if r["stratum"] == "ph_net_need_lots"
                 and r["stratum_lots"] == 2)
    assert empty["natural_fraction"] == 0 and empty["difference"] is None


def test_bad_pairing_and_wrong_multiplicity_are_rejected(panels):
    cases, scenarios = panels
    for broken in (cases[:-1], cases + [cases[0]]):
        with pytest.raises(ValueError):
            paired_called_seasons(broken, scenarios)
    broken = copy.deepcopy(cases)
    broken[0]["multiplicity"] = 1
    with pytest.raises(ValueError, match="multiplicity"):
        paired_called_seasons(broken, scenarios)


def test_command_writer_creates_separate_tables(panels, tmp_path):
    for name, table in zip(("cases", "scenarios"), panels):
        with (tmp_path / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)
    summarize(tmp_path)
    with (tmp_path / "called_seasons.csv").open() as handle:
        called = list(csv.DictReader(handle))
    assert len(called) == 4
    assert called[0]["called_count"] == "4"
    assert next(r for r in called if r["vn_opening_surplus_lots"] == "1")["difference_ph_loss"] == ""
    with (tmp_path / "subgroups.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 126
