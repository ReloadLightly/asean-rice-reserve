import json

import pytest

from rice_reserve.env import Config
from rice_reserve.experiment import scenario_panel, select_episode, summarize
from rice_reserve.verify import _check_aggregates, _check_panel, _selection_from_rows


def _small_rows():
    rows = []
    metrics = ["regional_unmet", "regional_loss", "regional_domestic_cost", "shipment_total", "advance_total"]
    metrics += [f"{f}_{c}" for f in ("unmet", "cost", "loss") for c in Config().countries]
    for seed in (0, 1):
        for treatment in ("spot", "advance"):
            for path, regime in ((100, "localized"), (200, "correlated")):
                row = {k: 0.0 for k in metrics}
                row.update(algorithm="ppo", treatment=treatment, training_seed=seed,
                           scenario_seed=path, regime=regime, actions="[0, 0, 0]")
                # Known seed differences 1 and 3, so the paired mean is 2.
                row["regional_unmet"] = 5 + (2 * seed + 1 if treatment == "advance" else 0)
                rows.append(row)
    return rows


def test_disjoint_regime_stratified_panels():
    validation = scenario_panel(3, "validation")
    evaluation = scenario_panel(3, "evaluation")
    assert not {s["seed"] for s in validation} & {s["seed"] for s in evaluation}
    assert [s["regime"] for s in evaluation] == ["localized"] * 3 + ["correlated"] * 3
    assert evaluation == scenario_panel(3, "evaluation")


def test_missing_or_duplicate_policy_pair_rejected():
    scenarios = scenario_panel(1)
    rows = []
    policies = [("ppo", t, 0) for t in ("spot", "advance")]
    policies += [("threshold", t, -1) for t in ("spot", "advance")]
    policies += [("self_insurance", "spot", -1), ("planner", "physical_bound", -1)]
    for algorithm, treatment, seed in policies:
        for scenario in scenarios:
            rows.append({"algorithm": algorithm, "treatment": treatment, "training_seed": seed,
                         "scenario_seed": scenario["seed"], "regime": scenario["regime"]})
    assert len(_check_panel(rows, scenarios, [0])) == 12
    with pytest.raises(AssertionError, match="Incomplete paired"):
        _check_panel(rows[:-1], scenarios, [0])
    with pytest.raises(AssertionError, match="Duplicate evaluation"):
        _check_panel(rows + [rows[0]], scenarios, [0])


def test_descriptive_episode_selection_and_ties():
    rows = _small_rows()
    assert select_episode(rows) == _selection_from_rows(rows, 0) == (100, "first_episode")
    for row in rows:
        if row["treatment"] == "advance":
            row["actions"] = "[1, 0, 0]"
    assert select_episode(rows) == _selection_from_rows(rows, 0) == (100, "first_different_actions")
    for row in rows:
        if row["treatment"] == "advance":
            row["advance_total"] = 2
    assert select_episode(rows) == _selection_from_rows(rows, 0) == (
        100, "median_absolute_difference_among_promises")


def test_paired_means_uncertainty_and_corruption_detection(tmp_path):
    rows = _small_rows()
    summarize(rows, tmp_path, [0, 1])
    assert _check_aggregates(tmp_path, rows, [0, 1]) == (6, 42)
    path = tmp_path / "summary.json"
    saved = json.loads(path.read_text())
    regional = next(r for r in saved["paired"] if r["regime"] == "all" and r["metric"] == "regional_unmet")
    assert regional["mean_difference"] == 2
    assert regional["seed_differences"] == [1, 3]
    assert regional["seed_t95"][0] < 0 < regional["seed_t95"][1]
    regional["mean_difference"] = -2
    path.write_text(json.dumps(saved))
    with pytest.raises(AssertionError, match="Paired mean"):
        _check_aggregates(tmp_path, rows, [0, 1])
