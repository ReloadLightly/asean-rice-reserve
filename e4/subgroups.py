"""Describe paired E4 outcomes within exogenous opening-stock/need strata.

Run after the main evaluation::

    python -m e4.subgroups --output results/e4

The input panel retains its natural sampled frequencies: a unique scenario's
``multiplicity`` counts repeated held-out draws, not additional independent
training seeds. Each seed row is a within-stratum paired mean. ``level=mean``
rows average those estimates equally across available training seeds; the rule
has one seed (-1). All differences are standby minus commercial. Counts on mean
rows still describe the shared scenario panel, not a panel multiplied by seeds.

This supplementary descriptive table does not identify why a treatment works,
does not reweight the subgroup distribution, and does not perform subgroup
significance tests. The two stratifications overlap and must not be added.
Amounts are tonnes or tonne-days as named; costs, proceeds and rewards are USD.
``call_rate`` is the fraction of seasons with a positive call (not conditional
on signing). Empty strata have zero natural fraction and blank outcome means.

``called_seasons.csv`` separately selects matched seasons in which standby made
a positive call. It pools each training seed and original held-out draw equally,
then conditions on the call. Its denominator is evaluated seed-by-draw pairs;
it does not average seed-specific conditional means with different call counts.
Selection depends on the deployed policy's action, so these conditional paired
differences do not identify a causal effect of calling. ``both_improve_count``
counts strictly lower Philippine loss AND strictly higher Vietnamese reward.
Conditional means and improvement shares are blank if there are no calls.
"""

import argparse
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path


METRICS = {
    "ph_tonne_days": "ph_tonne_days",
    "vn_domestic_shortage_tonnes": "vn_domestic_shortage_tonnes",
    "vn_net_proceeds": "vn_net_proceeds",
    "vn_reward": "vn_reward",
    "ph_loss": "ph_loss",
    "call_rate": "called",
}
STRATA = {
    "ph_net_need_lots": ("ph_requirement", "ph_stock", range(4)),
    "vn_opening_surplus_lots": ("vn_stock", "vn_claim", range(3)),
}
REGIMES = {"commercial", "standby"}


def read_csv(path):
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty input table: {path}")
    return rows


def _validated_pairs(cases, scenarios):
    """Match every treatment case to its counterpart and original panel weight."""
    panel = {}
    frequency = Counter()
    draws = set()
    for row in scenarios:
        draw = int(row["draw"])
        if draw in draws:
            raise ValueError(f"Repeated held-out draw number: {draw}")
        draws.add(draw)
        scenario_id = row["scenario_id"]
        primitive = {k: v for k, v in row.items() if k not in {"draw", "scenario_id"}}
        if scenario_id in panel and primitive != panel[scenario_id]:
            raise ValueError(f"Scenario ID has inconsistent primitives: {scenario_id}")
        panel[scenario_id] = primitive
        frequency[scenario_id] += 1
    if not panel:
        raise ValueError("The held-out scenario panel is empty")

    assignments = {}
    for scenario_id, scenario in panel.items():
        assignments[scenario_id] = {}
        for name, (positive, negative, levels) in STRATA.items():
            value = int(scenario[positive]) - int(scenario[negative])
            if value not in levels:
                raise ValueError(f"Unexpected {name}={value} in {scenario_id}")
            assignments[scenario_id][name] = value

    pairs = defaultdict(dict)
    for row in cases:
        scenario_id = row["scenario_id"]
        if scenario_id not in panel:
            raise ValueError(f"Case references an unknown scenario: {scenario_id}")
        multiplicity = int(row["multiplicity"])
        if multiplicity != frequency[scenario_id]:
            raise ValueError(f"Case multiplicity differs from scenario panel: {scenario_id}")
        regime = row["regime"]
        if regime not in REGIMES:
            raise ValueError(f"Unknown regime: {regime}")
        key = (row["method"], int(row["seed"]), int(row["extra_delay"]), scenario_id)
        if regime in pairs[key]:
            raise ValueError(f"Duplicate regime case: {key}, {regime}")
        values = {metric: float(row[column]) for metric, column in METRICS.items()}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"Non-finite outcome in {key}, {regime}")
        if values["call_rate"] not in (0.0, 1.0):
            raise ValueError(f"Call incidence must be zero or one: {key}, {regime}")
        pairs[key][regime] = values

    contexts = defaultdict(dict)
    for (method, seed, delay, scenario_id), arms in pairs.items():
        if set(arms) != REGIMES:
            raise ValueError(f"Unpaired case: {(method, seed, delay, scenario_id)}")
        contexts[method, seed, delay][scenario_id] = arms
    if not contexts:
        raise ValueError("No paired outcome cases")
    for context, states in contexts.items():
        if set(states) != set(panel):
            raise ValueError(f"Context does not contain the full shared panel: {context}")
    return contexts, frequency, assignments


def paired_subgroups(cases, scenarios):
    """Return a validated long-form table without reading simulation internals."""
    contexts, frequency, assignments = _validated_pairs(cases, scenarios)

    rows = []
    mean_groups = defaultdict(list)
    total_draws = sum(frequency.values())
    for (method, seed, delay), states in sorted(contexts.items()):
        for stratum, (_, _, levels) in STRATA.items():
            for level in levels:
                ids = [sid for sid in frequency if assignments[sid][stratum] == level]
                natural_draws = sum(frequency[sid] for sid in ids)
                for metric in METRICS:
                    estimates = dict(commercial=None, standby=None, difference=None)
                    if natural_draws:
                        for regime in ("commercial", "standby"):
                            estimates[regime] = math.fsum(
                                frequency[sid] * states[sid][regime][metric] for sid in ids
                            ) / natural_draws
                        estimates["difference"] = math.fsum(
                            frequency[sid] * (states[sid]["standby"][metric]
                                              - states[sid]["commercial"][metric])
                            for sid in ids
                        ) / natural_draws
                    row = dict(
                        method=method, extra_delay=delay, stratum=stratum,
                        stratum_lots=level, level="seed", seed=seed, n_seeds=1,
                        natural_draws=natural_draws, total_draws=total_draws,
                        natural_fraction=natural_draws / total_draws,
                        metric=metric, **estimates,
                    )
                    rows.append(row)
                    mean_groups[method, delay, stratum, level, metric].append(row)

    for repeated in mean_groups.values():
        row = dict(repeated[0], level="mean", seed="mean", n_seeds=len(repeated))
        for field in ("commercial", "standby", "difference"):
            values = [r[field] for r in repeated]
            row[field] = (None if values[0] is None
                          else math.fsum(values) / len(values))
        rows.append(row)
    return rows


def paired_called_seasons(cases, scenarios):
    """Describe action-selected calls after matching full regime outcomes.

    Each pair contributes its scenario multiplicity once per seed. Within each
    declared method/delay/surplus group, conditional differences divide by the
    total called seed-by-draw count. The table contains no seed-conditional
    reweighting and makes no causal attribution to the call itself.
    """
    contexts, frequency, assignments = _validated_pairs(cases, scenarios)
    methods = defaultdict(dict)
    for (method, seed, delay), states in contexts.items():
        methods[method, delay][seed] = states
    rows = []
    for (method, delay), seeds in sorted(methods.items()):
        for surplus in ("all", 0, 1, 2):
            ids = [sid for sid in frequency if surplus == "all"
                   or assignments[sid]["vn_opening_surplus_lots"] == surplus]
            evaluated = len(seeds) * sum(frequency[sid] for sid in ids)
            selected = [(frequency[sid], states[sid])
                        for states in seeds.values() for sid in ids
                        if states[sid]["standby"]["call_rate"] > 0]
            called = sum(weight for weight, _ in selected)
            both_improve = sum(weight for weight, arms in selected
                               if arms["standby"]["ph_loss"] < arms["commercial"]["ph_loss"]
                               and arms["standby"]["vn_reward"] > arms["commercial"]["vn_reward"])
            row = dict(method=method, extra_delay=delay, vn_opening_surplus_lots=surplus,
                       n_seeds=len(seeds), evaluated_seed_draws=evaluated,
                       called_count=called, called_share=called / evaluated if evaluated else None)
            for metric in METRICS:
                if metric == "call_rate":
                    continue
                row[f"difference_{metric}"] = (math.fsum(
                    weight * (arms["standby"][metric] - arms["commercial"][metric])
                    for weight, arms in selected
                ) / called if called else None)
            row.update(both_improve_count=both_improve,
                       both_improve_share=both_improve / called if called else None)
            rows.append(row)
    return rows


def summarize(output):
    """Read completed evaluation CSVs and write both supplementary tables."""
    output = Path(output)
    cases, scenarios = read_csv(output / "cases.csv"), read_csv(output / "scenarios.csv")
    rows = paired_subgroups(cases, scenarios)
    called_rows = paired_called_seasons(cases, scenarios)
    for filename, table in (("subgroups.csv", rows), ("called_seasons.csv", called_rows)):
        with (output / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e4"),
                        help="Completed evaluation directory containing cases.csv and scenarios.csv")
    args = parser.parse_args()
    rows = summarize(args.output)
    print(f"Wrote {len(rows)} descriptive rows to {args.output / 'subgroups.csv'} "
          f"and the action-selected table to {args.output / 'called_seasons.csv'}")


if __name__ == "__main__":
    main()
