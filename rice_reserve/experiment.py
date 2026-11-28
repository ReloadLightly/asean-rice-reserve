"""Disjoint validation, paired held-out evaluation, and transparent artifacts."""

from __future__ import annotations

import csv
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from scipy.stats import t as student_t

from rice_reserve.env import Config, RiceReserveEnv, make_scenario


COUNTRY_FIELDS = {
    "unmet": "unmet_by_country", "cost": "domestic_cost_by_country",
    "loss": "loss_by_country", "purchases": "purchase_cost_by_country",
    "receipts": "sale_receipts_by_country", "freight": "freight_cost_by_country",
}
SCALAR_FIELDS = ["regional_unmet", "regional_loss", "regional_domestic_cost",
                 "shipment_total", "advance_total"]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty table")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_hashes():
    paths = sorted(Path("rice_reserve").glob("*.py")) + [
        Path("pyproject.toml"), Path("docs/protocol.md"), Path("data/country_inputs.json")]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.exists()}


def scenario_panel(per_regime, split="evaluation"):
    if split not in ("validation", "evaluation"):
        raise ValueError(split)
    base = 1_000_000_000 if split == "validation" else 2_000_000_000
    return [make_scenario(base + 100_000_000 * r + i, regime=regime)
            for r, regime in enumerate(("localized", "correlated"))
            for i in range(per_regime)]


def flatten_metrics(metrics, config):
    row = {key: metrics[key] for key in SCALAR_FIELDS}
    for field, source in COUNTRY_FIELDS.items():
        for i, country in enumerate(config.countries):
            row[f"{field}_{country}"] = metrics[source][i]
    for field in ("commitments", "deliveries", "spot_agreements"):
        for i, seller in enumerate(config.countries):
            for j, buyer in enumerate(config.countries):
                if i != j:
                    row[f"{field}_{seller}_to_{buyer}"] = metrics[field][i][j]
    return row


def rollout(policy, scenario, treatment, config=None, trace=False):
    env = RiceReserveEnv(config=config, treatment=treatment, record_trace=trace)
    observations, _ = env.reset(seed=scenario["seed"], options={"scenario": scenario})
    decisions = []
    while env.agents:
        actions = policy.actions(observations)
        decisions.append({"phase": env.phase, "actions": actions,
                          **({"observations": {
                              a: {k: v.tolist() for k, v in obs.items()}
                              for a, obs in observations.items()}} if trace else {})})
        observations, _, _, _, _ = env.step(actions)
    return {"scenario": scenario, "treatment": treatment, "metrics": env.metrics,
            "decisions": decisions, "events": env.trace,
            "observation_feature_names": env.observation_feature_names}


def evaluate_policy(policy, scenarios, treatment, config, algorithm, training_seed=-1):
    """Batch policy inference, but preserve one independent ledger per season."""
    rows = []
    for offset in range(0, len(scenarios), 128):
        batch = scenarios[offset:offset + 128]
        envs = [RiceReserveEnv(config=config, treatment=treatment, record_trace=False)
                for _ in batch]
        obs = [env.reset(seed=s["seed"], options={"scenario": s})[0]
               for env, s in zip(envs, batch)]
        decisions = [[] for _ in batch]
        for _ in range(4):
            actions = (policy.batch_actions(obs) if hasattr(policy, "batch_actions")
                       else [policy.actions(o) for o in obs])
            for i, (env, act) in enumerate(zip(envs, actions)):
                decisions[i].extend(int(act[a]) for a in config.countries)
                obs[i] = env.step(act)[0]
        for env, scenario, acts in zip(envs, batch, decisions):
            rows.append({"algorithm": algorithm, "treatment": treatment,
                         "training_seed": training_seed, "scenario_seed": scenario["seed"],
                         "regime": scenario["regime"], "actions": json.dumps(acts),
                         **flatten_metrics(env.metrics, config)})
    return rows


def tune_threshold(config, scenarios, output):
    from rice_reserve.baselines import ThresholdPolicy
    rows, chosen = [], {}
    for treatment in ("spot", "advance"):
        candidates = []
        for threshold in (-4, -2, 0, 2, 4):
            policy = ThresholdPolicy(config, treatment, threshold)
            result = evaluate_policy(policy, scenarios, treatment, config, "threshold")
            loss = float(np.mean([r["regional_loss"] for r in result]))
            rows.append({"treatment": treatment, "threshold": threshold,
                         "validation_loss": loss,
                         "validation_unmet": float(np.mean([r["regional_unmet"] for r in result]))})
            candidates.append((loss, -threshold, threshold))
        chosen[treatment] = min(candidates)[2]
    write_csv(Path(output) / "tuning.csv", rows)
    write_json(Path(output) / "tuned_thresholds.json", chosen)
    return chosen


def summarize(rows, output, seeds, bootstrap_reps=2000):
    """Paired training-seed t intervals and paired two-way panel bootstrap."""
    metrics = ["regional_unmet", "regional_loss", "regional_domestic_cost",
               "shipment_total", "advance_total"] + [
        f"{field}_{c}" for field in ("unmet", "cost", "loss") for c in Config().countries]
    summaries = []
    for algorithm, treatment in sorted({(r["algorithm"], r["treatment"]) for r in rows}):
        for regime in ("all", "localized", "correlated"):
            subset = [r for r in rows if r["algorithm"] == algorithm and
                      r["treatment"] == treatment and (regime == "all" or r["regime"] == regime)]
            summaries.append({"algorithm": algorithm, "treatment": treatment,
                              "regime": regime, "records": len(subset),
                              **{key: float(np.mean([r[key] for r in subset])) for key in metrics}})
    write_csv(Path(output) / "summary.csv", summaries)
    paired_rows, estimates = [], []
    ppo = [r for r in rows if r["algorithm"] == "ppo"]
    lookup = {(r["training_seed"], r["treatment"], r["scenario_seed"]): r for r in ppo}
    rng = np.random.default_rng(8675309)
    for regime in ("all", "localized", "correlated"):
        scenarios = sorted({r["scenario_seed"] for r in ppo
                            if regime == "all" or r["regime"] == regime})
        differences = np.array([[[lookup[s, "advance", p][k] - lookup[s, "spot", p][k]
                                  for k in metrics] for p in scenarios] for s in seeds])
        means = differences.mean(axis=1)
        for seed, values in zip(seeds, means):
            paired_rows.append({"training_seed": seed, "regime": regime,
                                **dict(zip(metrics, values.tolist()))})
        # Stratify the shared scenario draw, so the mixture remains exactly 50/50.
        groups = [np.array([i for i, p in enumerate(scenarios)
                            if lookup[seeds[0], "spot", p]["regime"] == label])
                  for label in ("localized", "correlated")]
        boot = np.zeros((bootstrap_reps, len(metrics)))
        for b in range(bootstrap_reps):
            si = rng.integers(0, len(seeds), size=len(seeds))
            pi = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups if len(g)])
            boot[b] = differences[si[:, None], pi[None, :]].mean(axis=(0, 1))
        for j, key in enumerate(metrics):
            mean = float(means[:, j].mean())
            sd = float(means[:, j].std(ddof=1)) if len(seeds) > 1 else None
            half = float(student_t.ppf(.975, len(seeds) - 1) * sd / np.sqrt(len(seeds))) if sd is not None else None
            estimates.append({"regime": regime, "metric": key, "mean_difference": mean,
                              "seed_sd": sd, "seed_t95": [mean - half, mean + half] if half is not None else None,
                              "two_way_bootstrap95": np.quantile(boot[:, j], [.025, .975]).tolist(),
                              "seed_differences": means[:, j].tolist()})
    write_csv(Path(output) / "paired_differences.csv", paired_rows)
    write_json(Path(output) / "summary.json", {"means": summaries, "paired": estimates,
               "bootstrap_replicates": bootstrap_reps, "difference": "advance minus spot"})
    return estimates


def select_episode(rows, seed=0):
    """Descriptive rule fixed in docs/protocol.md before final evaluation."""
    lookup = {(r["treatment"], r["scenario_seed"]): r for r in rows
              if r["algorithm"] == "ppo" and r["training_seed"] == seed}
    scenarios = sorted(p for t, p in lookup if t == "advance")
    promised = [p for p in scenarios if lookup["advance", p]["advance_total"] > 0]
    if promised:
        differences = {p: abs(lookup["advance", p]["regional_unmet"] -
                              lookup["spot", p]["regional_unmet"]) for p in promised}
        median = float(np.median(list(differences.values())))
        return min(promised, key=lambda p: (abs(differences[p] - median), p)), "median_absolute_difference_among_promises"
    changed = [p for p in scenarios if lookup["advance", p]["actions"] != lookup["spot", p]["actions"]]
    return (changed or scenarios)[0], "first_different_actions" if changed else "first_episode"


def behavior_summary(rows, scenarios, config):
    """Descriptive networks and paired harms; these do not select policies."""
    ppo = [r for r in rows if r["algorithm"] == "ppo"]
    lookup = {(r["training_seed"], r["treatment"], r["scenario_seed"]): r for r in ppo}
    scenario_lookup = {s["seed"]: s for s in scenarios}
    result = []
    for regime in ("all", "localized", "correlated"):
        advance = [r for r in ppo if r["treatment"] == "advance" and
                   (regime == "all" or r["regime"] == regime)]
        spot = [lookup[r["training_seed"], "spot", r["scenario_seed"]] for r in advance]
        network_fields = [k for k in advance[0] if k.startswith(("commitments_", "deliveries_"))]
        record = {"regime": regime,
                  "promise_episode_fraction": float(np.mean([r["advance_total"] > 0 for r in advance])),
                  "advance_network_means_kt": {k: float(np.mean([r[k] for r in advance])) for k in network_fields},
                  "spot_delivery_means_kt": {k: float(np.mean([r[k] for r in spot])) for k in network_fields if k.startswith("deliveries_")},
                  "country": {}}
        for i, country in enumerate(config.countries):
            losses = [a[f"loss_{country}"] - s[f"loss_{country}"] for a, s in zip(advance, spot)]
            unmet = [a[f"unmet_{country}"] - s[f"unmet_{country}"] for a, s in zip(advance, spot)]
            seller_columns = [f"commitments_{country}_to_{b}" for b in config.countries if b != country]
            promised = [a for a in advance if sum(a[k] for k in seller_columns) > 0]
            record["country"][country] = {
                "fraction_with_higher_loss_than_spot": float(np.mean(np.asarray(losses) > 1e-8)),
                "fraction_with_higher_unmet_than_spot": float(np.mean(np.asarray(unmet) > 1e-8)),
                "promise_seller_episode_fraction": len(promised) / len(advance),
                "warning_fraction_among_seller_promises": (float(np.mean([
                    scenario_lookup[a["scenario_seed"]]["forecasts"][i] for a in promised])) if promised else None),
                "realized_shock_fraction_among_seller_promises": (float(np.mean([
                    scenario_lookup[a["scenario_seed"]]["losses"][i] > 0 for a in promised])) if promised else None),
            }
        result.append(record)
    return result


def evaluate_experiment(output, seeds, eval_per_regime=512, validation_per_regime=128,
                        expected_updates=400, expected_batch_size=128):
    from rice_reserve.baselines import SelfInsurance, ThresholdPolicy, planner_metrics
    from rice_reserve.learning import load_policy
    started = time.perf_counter()
    output = Path(output)
    config = Config()
    for seed in seeds:
        for treatment in ("spot", "advance"):
            run = json.loads((output / treatment / f"seed_{seed}" / "run.json").read_text())
            if (run["completed_updates"], run["batch_size"], run["completed_episodes"]) != (
                    expected_updates, expected_batch_size, expected_updates * expected_batch_size):
                raise ValueError(f"Incomplete or mismatched training budget: {treatment}, seed {seed}")
            if run["environment_config"] != json.loads(json.dumps(asdict(config))):
                raise ValueError("Evaluation configuration differs from trained environment")
    validation = scenario_panel(validation_per_regime, "validation")
    scenarios = scenario_panel(eval_per_regime, "evaluation")
    write_json(output / "scenarios.json", {"validation": validation, "evaluation": scenarios})
    chosen = tune_threshold(config, validation, output)
    rows = []
    for seed in seeds:
        for treatment in ("spot", "advance"):
            policy = load_policy(output / treatment / f"seed_{seed}" / "checkpoint.pt")
            rows += evaluate_policy(policy, scenarios, treatment, config, "ppo", seed)
            print(f"Evaluated PPO {treatment} seed {seed}", flush=True)
    rows += evaluate_policy(SelfInsurance(), scenarios, "spot", config, "self_insurance")
    for treatment in ("spot", "advance"):
        rows += evaluate_policy(ThresholdPolicy(config, treatment, chosen[treatment]),
                                scenarios, treatment, config, "threshold")
    for scenario in scenarios:
        rows.append({"algorithm": "planner", "treatment": "physical_bound", "training_seed": -1,
                     "scenario_seed": scenario["seed"], "regime": scenario["regime"], "actions": "[]",
                     **flatten_metrics(planner_metrics(config, scenario), config)})
    write_csv(output / "evaluation.csv", rows)
    estimates = summarize(rows, output, seeds)
    write_json(output / "behavior.json", behavior_summary(rows, scenarios, config))
    selected, rule = select_episode(rows, seeds[0])
    scenario = next(s for s in scenarios if s["seed"] == selected)
    episodes = {t: rollout(load_policy(output / t / f"seed_{seeds[0]}" / "checkpoint.pt"),
                            scenario, t, config, trace=True) for t in ("spot", "advance")}
    write_json(output / "episode.json", {"selection_rule": rule, "training_seed": seeds[0], **episodes})
    manifest = {
        "completed": True, "training_seeds": seeds, "configuration": asdict(config),
        "expected_updates": expected_updates, "expected_batch_size": expected_batch_size,
        "total_training_seasons": len(seeds) * 2 * expected_updates * expected_batch_size,
        "validation_per_regime": validation_per_regime, "evaluation_per_regime": eval_per_regime,
        "raw_evaluation_records": len(rows), "selected_scenario_seed": selected,
        "selection_rule": rule, "evaluation_seconds": time.perf_counter() - started,
        "python": platform.python_version(), "platform": platform.platform(),
        "dependencies": {p: importlib.metadata.version(p) for p in
                         ("numpy", "torch", "gymnasium", "pettingzoo", "scipy", "matplotlib")},
        "source_hashes": source_hashes(),
        "base_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inference": "deterministic masked argmax; final checkpoints; no test-based selection",
        "uncertainty": "Paired seed t95 conditional on panel; stratified paired two-way bootstrap95, 2000 reps",
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps(next(x for x in estimates if x["regime"] == "all" and x["metric"] == "regional_unmet")), flush=True)
    return manifest
