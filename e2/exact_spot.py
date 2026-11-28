"""Exact population expectation for the archived spot-only categorical policies.

Before the shock, both decisions are forced passes. At spot time, independent
actors select offers, followed by independent acceptances conditional on those
offers. Enumerate every joint offer and legal acceptance with its product
probability, then integrate over all 208 weighted shock/forecast atoms. This is
a secondary arithmetic check of the sampled E2 levels, not a replacement for
the predeclared primary learned-minus-control comparison.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import time

import numpy as np

from e2.engine import BlindPolicy, CheckpointPolicy, VectorEnv
from e2.scenarios import enumerate_scenarios


def exact_spot_expectation(policy, scenarios=None):
    """Return exact weighted scalar/country metrics, given a fixed policy table."""
    if policy.treatment != "spot":
        raise ValueError("This exact marginalization is for spot-only policies")
    scenarios = enumerate_scenarios() if scenarios is None else scenarios
    n = len(policy.config.countries)
    offer_actions = np.asarray(list(product(range(policy.num_actions), repeat=n)), dtype=np.int64)
    acceptance_actions = np.asarray(list(product(range(2**(n-1)), repeat=n)), dtype=np.int64)
    offer_count = len(offer_actions)
    keys = ("regional_unmet", "regional_loss", "regional_domestic_cost", "shipment_total",
            "unmet_by_country", "loss_by_country", "domestic_cost_by_country")
    expectation = None
    terminal_branches = 0
    max_mass_error = 0.0
    for scenario in scenarios:
        env = VectorEnv(policy.config, "spot", [scenario])
        env.step(np.zeros((1, n), dtype=np.int64))
        env.step(np.zeros((1, n), dtype=np.int64))
        offer_probabilities = policy.probabilities(env.observations(), env.masks(), 2)[0]
        offer_weights = np.prod(offer_probabilities[np.arange(n)[None, :], offer_actions], axis=1)
        # Skip only literal zero probability; do not truncate rare legal actions.
        offered = offer_actions[offer_weights > 0]
        offer_weights = offer_weights[offer_weights > 0]
        if not len(offered):
            raise AssertionError("No positive-probability offer profile")
        offered_env = VectorEnv(policy.config, "spot", [scenario] * len(offered))
        empty = np.zeros_like(offered)
        offered_env.step(empty)
        offered_env.step(empty)
        offered_env.step(offered)
        acceptance_probabilities = policy.probabilities(offered_env.observations(), offered_env.masks(), 3)
        acceptance_weights = np.ones((len(offered), len(acceptance_actions)))
        for country in range(n):
            acceptance_weights *= acceptance_probabilities[:, country, acceptance_actions[:, country]]
        weights = offer_weights[:, None] * acceptance_weights
        mass_error = abs(float(weights.sum()) - 1)
        max_mass_error = max(max_mass_error, mass_error)
        if mass_error > 1e-10:
            raise AssertionError(f"Branch probability mass is {weights.sum()}")
        offer_index, acceptance_index = np.nonzero(weights > 0)
        branch_weights = weights[offer_index, acceptance_index]
        final_env = VectorEnv(policy.config, "spot", [scenario] * len(branch_weights))
        empty = np.zeros((len(branch_weights), n), dtype=np.int64)
        final_env.step(empty)
        final_env.step(empty)
        final_env.step(offered[offer_index])
        final_env.step(acceptance_actions[acceptance_index])
        terminal_branches += len(branch_weights)
        if expectation is None:
            expectation = {key: np.zeros(np.asarray(final_env.metrics[key]).shape[1:]) for key in keys}
        for key in keys:
            expectation[key] += float(scenario["weight"]) * np.tensordot(
                branch_weights, final_env.metrics[key], axes=(0, 0))
    mass = sum(float(s["weight"]) for s in scenarios)
    if abs(mass - 1) > 1e-12:
        raise ValueError(f"Scenario weights must sum to one, got {mass}")
    return {**{key: value.tolist() for key, value in expectation.items()},
            "scenario_atoms": len(scenarios), "joint_offer_profiles": offer_count,
            "positive_terminal_branches": terminal_branches,
            "maximum_probability_mass_error": max_mass_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=Path("results/main"))
    parser.add_argument("--output", type=Path, default=Path("results/e2/exact_spot.csv"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--blind", type=Path, help="Optionally evaluate one saved fixed spot control instead")
    args = parser.parse_args()
    started = time.perf_counter()
    rows, inputs = [], {}
    for seed in ([None] if args.blind else args.seeds):
        path = args.blind or args.checkpoints / "spot" / f"seed_{seed}" / "checkpoint.pt"
        policy = BlindPolicy.load(path) if args.blind else CheckpointPolicy(path)
        result = exact_spot_expectation(policy)
        row = {"variant": "mask_only" if args.blind else "learned_sampling",
               "training_seed": seed if seed is not None else policy.metadata.get("training_seed", -1)}
        for key, value in result.items():
            if isinstance(value, list):
                for name, x in zip(policy.config.countries, value):
                    row[f"{key}_{name}"] = x
            else:
                row[key] = value
        rows.append(row)
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"Exact spot seed {seed}: unmet={result['regional_unmet']:.12f}; "
              f"max mass error={result['maximum_probability_mass_error']:.2g}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    root = Path(__file__).resolve().parents[1]
    manifest = {"method": "Complete joint-offer and legal-acceptance probability marginalization",
                "scope": "Secondary exact spot-only level check; no sampling or primary-estimand change",
                "seconds": time.perf_counter() - started, "input_sha256": inputs,
                "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (Path(__file__).resolve(), root / "e2/engine.py",
                                            root / "e2/scenarios.py", root / "rice_reserve/env.py")}}
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
