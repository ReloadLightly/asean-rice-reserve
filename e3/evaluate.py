"""Exact observable-information evaluation of E3 final acceptance policies.

Every feasible action is settled in the original environment. The attainable
reference minimizes expected national loss *after* hidden histories with the
same observation and mask have been integrated. It never chooses a separate
action for an unobserved partner move. Natural and balanced-challenge weights
each define their own conditional reference.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np

from rice_reserve.env import Config


TOLERANCE = 1e-9
LINEUPS = ("00", "22", "02", "20", "33", "44")
COUNTRIES = Config().countries
METRICS = ("own_loss", "regional_unmet", "regional_loss", "accepted_kt") + tuple(
    f"{field}_{country}" for field in ("unmet", "loss", "domestic_cost")
    for country in COUNTRIES)


def observable_key(history):
    """Only the actor's complete observed vector and legal codes identify a cell."""
    observation = np.asarray(history.observation, dtype=np.float32)
    mask = np.asarray(history.mask, dtype=np.bool_)
    return observation.tobytes(), mask.tobytes()


def metric_vector(metrics, focal):
    values = [metrics["loss_by_country"][focal], metrics["regional_unmet"],
              metrics["regional_loss"],
              np.asarray(metrics["spot_agreements"])[:, focal].sum()]
    for field in ("unmet_by_country", "loss_by_country", "domestic_cost_by_country"):
        values.extend(metrics[field])
    return np.asarray(values, dtype=np.float64)


def settle_panel(histories, focal):
    """Enumerate all final legal actions; no vectorized accounting shortcut."""
    payoffs = np.full((len(histories), 5, len(METRICS)), np.nan)
    for i, history in enumerate(histories):
        for action in np.flatnonzero(history.mask):
            payoffs[i, action] = metric_vector(
                history.settle(int(action), check_invariants=True), focal)
    return payoffs


def challenge_weights(histories, natural_weights):
    """Balance observable initial coverage only among histories with a choice."""
    nonforced = np.array([np.count_nonzero(h.mask) > 1 for h in histories])
    covered = np.array([bool(h.covered) for h in histories])
    covered_mass = float(natural_weights[nonforced & covered].sum())
    short_mass = float(natural_weights[nonforced & ~covered].sum())
    availability = {"covered_nonforced_natural_mass": covered_mass,
                    "short_nonforced_natural_mass": short_mass,
                    "available": bool(covered_mass > 0 and short_mass > 0)}
    if not availability["available"]:
        return None, availability
    weights = np.zeros(len(histories))
    weights[nonforced & covered] = natural_weights[nonforced & covered] / (2 * covered_mass)
    weights[nonforced & ~covered] = natural_weights[nonforced & ~covered] / (2 * short_mass)
    np.testing.assert_allclose(weights.sum(), 1, atol=1e-13)
    return weights, availability


@dataclass
class Reference:
    group_ids: np.ndarray
    action_losses: np.ndarray
    optimum: np.ndarray
    optimal_actions: np.ndarray
    consequential: np.ndarray
    outcomes: np.ndarray
    group_rows: list[dict]


def observational_reference(histories, payoffs, weights):
    """Integrate hidden histories before optimization; retain every tied optimum.

    A reference outcome at an individual hidden history averages over the same
    tied actions selected by its observable cell. Consequently it cannot choose
    among national-loss ties using hidden state or regional consequences.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("Reference requires nonnegative normalized panel weights")
    groups = {}
    for i, history in enumerate(histories):
        if weights[i] > 0:
            groups.setdefault(observable_key(history), []).append(i)
    n = len(histories)
    group_ids = np.full(n, -1, dtype=int)
    losses = np.full((n, 5), np.nan)
    optimum = np.full(n, np.nan)
    optimal = np.zeros((n, 5), dtype=bool)
    consequential = np.zeros(n, dtype=bool)
    outcomes = np.full((n, len(METRICS)), np.nan)
    rows = []
    for group_id, indices in enumerate(groups.values()):
        idx = np.asarray(indices)
        legal = np.flatnonzero(histories[indices[0]].mask)
        mass = weights[idx].sum()
        q = np.average(payoffs[idx][:, legal, 0], axis=0, weights=weights[idx])
        if not np.all(np.isfinite(q)):
            raise ValueError("A legal final action has a nonfinite national loss")
        best = float(q.min())
        winners = legal[np.abs(q - best) <= TOLERANCE]
        gap = float(q.max() - best)
        group_ids[idx] = group_id
        losses[np.ix_(idx, legal)] = q
        optimum[idx] = best
        optimal[np.ix_(idx, winners)] = True
        consequential[idx] = gap > TOLERANCE
        outcomes[idx] = payoffs[idx][:, winners].mean(axis=1)
        for action, loss in zip(legal, q):
            rows.append({"group_id": group_id, "group_mass": float(mass),
                         "histories": len(indices), "mask": "".join(
                             str(int(x)) for x in histories[indices[0]].mask),
                         "observation_sha256": hashlib.sha256(
                             observable_key(histories[indices[0]])[0]).hexdigest(),
                         "action": int(action), "conditional_own_loss": float(loss),
                         "minimum_conditional_own_loss": best,
                         "best_worst_gap": gap,
                         "optimal": bool(action in winners),
                         "optimal_actions": "|".join(map(str, winners)),
                         "consequential": bool(gap > TOLERANCE)})
    return Reference(group_ids, losses, optimum, optimal, consequential, outcomes, rows)


def policy_outcomes(histories, payoffs, reference, actions=None):
    """Construct outcomes and information-conditional regret for one controller."""
    active = reference.group_ids >= 0
    n = len(histories)
    if actions is None:
        buy = np.zeros(n)
        buy[active] = (reference.optimal_actions[active, 1:].sum(axis=1)
                       / reference.optimal_actions[active].sum(axis=1))
        return {"outcomes": reference.outcomes.copy(), "regret": np.zeros(n),
                "optimal": np.ones(n), "buy": buy, "actions": np.full(n, -1)}
    actions = np.asarray(actions, dtype=int)
    if actions.shape != (n,):
        raise ValueError("One action per history is required")
    groups = {}
    for i, history in enumerate(histories):
        if not 0 <= actions[i] < 5 or not history.mask[actions[i]]:
            raise ValueError(f"Illegal final action {actions[i]} in history {i}")
        key = observable_key(history)
        if key in groups and groups[key] != actions[i]:
            raise ValueError("Controller distinguishes histories with identical observations and masks")
        groups[key] = actions[i]
    chosen = payoffs[np.arange(n), actions]
    regret = reference.action_losses[np.arange(n), actions] - reference.optimum
    if np.any(regret[active] < -TOLERANCE):
        raise AssertionError("Observable reference regret cannot be negative")
    return {"outcomes": chosen, "regret": regret,
            "optimal": reference.optimal_actions[np.arange(n), actions].astype(float),
            "buy": (actions != 0).astype(float), "actions": actions}


def conditional_mean(values, weights, selection):
    selected = np.asarray(selection, dtype=bool) & (weights > 0)
    mass = weights[selected].sum()
    return float(np.average(np.asarray(values)[selected], weights=weights[selected])) if mass else None


def summarize(histories, weights, reference, policy, archived, selection):
    """Normalize every reported statistic to the requested regime's panel mass."""
    selection = np.asarray(selection, dtype=bool) & (weights > 0)
    mass = float(weights[selection].sum())
    if not mass:
        return None
    nonforced = np.array([np.count_nonzero(h.mask) > 1 for h in histories])
    covered = np.array([bool(h.covered) for h in histories])
    consequential = reference.consequential
    avg = lambda values, condition=selection: conditional_mean(values, weights, condition)
    result = {"conditioning_mass": mass, "histories": int(selection.sum()),
              "observation_groups": len(set(reference.group_ids[selection])),
              "nonforced_frequency": avg(nonforced),
              "consequential_frequency": avg(consequential),
              "optimal_rate_consequential": avg(policy["optimal"], selection & consequential),
              "conditional_regret": avg(policy["regret"]),
              "conditional_regret_nonforced": avg(policy["regret"], selection & nonforced),
              "conditional_regret_consequential": avg(policy["regret"], selection & consequential),
              "buy_if_short_nonforced": avg(policy["buy"], selection & nonforced & ~covered),
              "decline_if_covered_nonforced": avg(1 - policy["buy"], selection & nonforced & covered),
              "short_nonforced_mass": float(weights[selection & nonforced & ~covered].sum() / mass),
              "covered_nonforced_mass": float(weights[selection & nonforced & covered].sum() / mass)}
    for j, metric in enumerate(METRICS):
        result[metric] = avg(policy["outcomes"][:, j])
        result["delta_archived_" + metric] = avg(policy["outcomes"][:, j] - archived[:, j])
    return result


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class DecisionWriter:
    """Stream per-atom records without retaining a large dictionary collection."""

    def __init__(self, path):
        self.path = path
        self.temporary = path.with_suffix(path.suffix + ".tmp")
        self.binary = self.temporary.open("wb")
        self.compressed = gzip.GzipFile(filename="", fileobj=self.binary, mode="wb", mtime=0)
        self.text = io.TextIOWrapper(self.compressed, newline="")
        self.writer = None
        self.count = 0

    def append(self, row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.text, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.count += 1

    def close(self):
        self.text.close()
        self.binary.close()
        self.temporary.replace(self.path)


def evaluate(output, training=None, archive=Path("results/main"), seeds=range(5), expected_updates=512):
    # Imports remain local so reference tests need no checkpoints or training code.
    from e3.histories import build_panel
    from e3.train import load_decision_policy, read_checkpoint

    started = time.monotonic()
    output, archive = Path(output), Path(archive)
    training = Path(training) if training is not None else output / "training"
    seeds = list(seeds)
    output.mkdir(parents=True, exist_ok=True)
    evaluation, references, availability = [], [], []
    decisions = DecisionWriter(output / "decisions.csv.gz")
    checkpoint_hashes = {}
    settled_actions = 0
    panel_count = 0
    for focal, country in enumerate(COUNTRIES):
        policies = []
        for seed in seeds:
            path = training / f"seed_{seed}" / f"country_{focal}" / "checkpoint.pt"
            checkpoint_hashes[str(path)] = sha(path)
            checkpoint = read_checkpoint(path)
            if (checkpoint["completed_updates"] != expected_updates
                    or checkpoint["interactions_per_variant"] != expected_updates * 128
                    or checkpoint["settings"]["batch_size"] != 128):
                raise ValueError(f"Checkpoint has not reached the declared training budget: {path}")
            for source, signature in checkpoint["source_sha256"].items():
                if sha(source) != signature:
                    raise ValueError(f"Training source changed since checkpoint creation: {source}")
            for variant in ("informed", "mask_only"):
                policy = load_decision_policy(path, variant=variant)
                if policy.focal != focal or policy.training_seed != seed:
                    raise ValueError(f"Checkpoint identity differs from its path: {path}")
                policies.append((variant, seed, policy))
        for lineup in LINEUPS:
            exposure = "familiar" if lineup in ("00", "22") else (
                "recombined" if lineup in ("02", "20") else "held_out")
            for treatment in ("spot", "advance"):
                histories = build_panel(focal=focal, lineup=lineup, treatment=treatment,
                                        e1_results=archive)
                if len(histories) != 208:
                    raise ValueError("Every natural panel must cover the complete 208-atom support")
                natural = np.array([h.weight for h in histories])
                np.testing.assert_allclose(natural.sum(), 1, atol=1e-13)
                payoffs = settle_panel(histories, focal)
                settled_actions += sum(np.count_nonzero(h.mask) for h in histories)
                panel_count += 1
                observations = np.stack([h.observation for h in histories])
                masks = np.stack([h.mask for h in histories])
                archived_actions = np.array([h.archived_action for h in histories])
                archived = payoffs[np.arange(len(histories)), archived_actions]
                controllers = [("archived", -1, archived_actions), ("reference", -1, None)]
                controllers += [(variant, seed, policy.actions(observations, masks))
                                for variant, seed, policy in policies]
                context = {"focal": focal, "focal_country": country, "lineup": lineup,
                           "exposure": exposure, "treatment": treatment}
                balanced, available = challenge_weights(histories, natural)
                availability.append({**context, **available})
                for distribution, weights in (("natural", natural), ("challenge", balanced)):
                    if weights is None:
                        continue
                    reference = observational_reference(histories, payoffs, weights)
                    references.extend({**context, "distribution": distribution, **row}
                                      for row in reference.group_rows)
                    for variant, seed, actions in controllers:
                        identity = {"controller": variant, "training_seed": seed, **context,
                                    "distribution": distribution}
                        policy = policy_outcomes(histories, payoffs, reference, actions)
                        for regime in ("all", "localized", "correlated"):
                            selection = np.array([regime == "all" or h.scenario["regime"] == regime
                                                  for h in histories])
                            summary = summarize(histories, weights, reference, policy,
                                                archived, selection)
                            if summary is not None:
                                evaluation.append({**identity, "regime": regime, **summary})
                        for i in np.flatnonzero(weights):
                            h = histories[i]
                            row = {**identity, "scenario_seed": h.scenario["seed"],
                                   "regime": h.scenario["regime"], "weight": float(weights[i]),
                                   "natural_weight": float(natural[i]),
                                   "group_id": int(reference.group_ids[i]),
                                   "covered": bool(h.covered),
                                   "nonforced": bool(np.count_nonzero(h.mask) > 1),
                                   "consequential": bool(reference.consequential[i]),
                                   "mask": "".join(str(int(x)) for x in h.mask),
                                   "action": int(policy["actions"][i]),
                                   "archived_action": int(archived_actions[i]),
                                   "optimal_actions": "|".join(map(str,
                                       np.flatnonzero(reference.optimal_actions[i]))),
                                   "conditional_regret": float(policy["regret"][i]),
                                   "optimal_probability": float(policy["optimal"][i]),
                                   "buy_probability": float(policy["buy"][i]),
                                   "minimum_conditional_own_loss": float(reference.optimum[i])}
                            row.update(zip(METRICS, policy["outcomes"][i].tolist()))
                            decisions.append(row)
                print(f"Evaluated {country} {lineup} {treatment}: {settled_actions} legal continuations", flush=True)
    decisions.close()
    files = {"evaluation.csv": evaluation,
             "observational_reference.csv": references,
             "challenge_availability.csv": availability}
    for name, rows in files.items():
        write_csv(output / name, rows)
    dependencies = ["e3/PROTOCOL.md", "e3/evaluate.py", "e3/histories.py", "e3/train.py",
                    "e2/engine.py", "e2/scenarios.py", "rice_reserve/env.py", "rice_reserve/learning.py"]
    archived_paths = sorted(archive.glob("*/seed_*/checkpoint.pt"))
    if len(archived_paths) != 10:
        raise ValueError("Expected the ten unchanged E1 archived checkpoints")
    manifest = {"protocol_commit": "d9b033d", "training_seeds": list(seeds),
                "panels": panel_count, "natural_histories": panel_count * 208,
                "expected_training_updates": expected_updates,
                "settled_legal_continuations": int(settled_actions),
                "row_counts": {**{name: len(rows) for name, rows in files.items()},
                               "decisions.csv.gz": decisions.count},
                "challenge_available_panels": sum(row["available"] for row in availability),
                "optimality_absolute_tolerance": TOLERANCE,
                "evaluation_scenario_or_action_monte_carlo_error": False,
                "reference_information": "complete focal observation and exact action mask; conditional averaging before optimization",
                "reference_ties": "uniform among all national-loss optima within absolute tolerance",
                "regime_summary": "condition the full-panel observable reference on regime; do not reoptimize with extra information",
                "elapsed_seconds": time.monotonic() - started,
                "source_hashes": {p: sha(p) for p in dependencies},
                "training_checkpoint_hashes": checkpoint_hashes,
                "archived_checkpoint_hashes": {str(p): sha(p) for p in archived_paths},
                "outputs_sha256": {name: sha(output / name)
                                   for name in (*files, "decisions.csv.gz")}}
    (output / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("panels", "settled_legal_continuations",
                                              "challenge_available_panels", "elapsed_seconds")}), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e3"))
    parser.add_argument("--training", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("results/main"))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--expected-updates", type=int, default=512,
                        help="Budget gate; override only for a separately labeled engineering run")
    args = parser.parse_args()
    evaluate(args.output, args.training, args.archive, args.seeds, args.expected_updates)


if __name__ == "__main__":
    main()
