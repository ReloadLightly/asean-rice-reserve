"""Audit committed results against source, saved policies, and raw observations."""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import t as student_t

from .env import Config, RiceReserveEnv, make_scenario


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _close(actual, expected, label):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    _require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
             and np.allclose(a, b, atol=1e-8, rtol=1e-10),
             f"{label}: saved {actual!r}, recomputed {expected!r}")


def _normalized(value):
    return json.loads(json.dumps(value))


def _read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _read_evaluation(path):
    rows = _read_csv(path)
    text_columns = {"algorithm", "treatment", "regime", "actions"}
    integer_columns = {"training_seed", "scenario_seed"}
    return [{k: (v if k in text_columns else int(v) if k in integer_columns else float(v))
             for k, v in row.items()} for row in rows]


def _check_panel(rows, scenarios, seeds):
    """Require exactly one record per predeclared policy and shared shock path."""
    _require(len(set(seeds)) == len(seeds) and seeds, "Training seeds must be unique and nonempty")
    scenario_by_seed = {s["seed"]: s for s in scenarios}
    _require(len(scenario_by_seed) == len(scenarios), "Duplicate evaluation scenario seed")
    expected_policies = {( "ppo", t, s) for s in seeds for t in ("spot", "advance")}
    expected_policies |= {("threshold", t, -1) for t in ("spot", "advance")}
    expected_policies |= {("self_insurance", "spot", -1), ("planner", "physical_bound", -1)}
    expected = {(*policy, s) for policy in expected_policies for s in scenario_by_seed}
    lookup = {}
    for row in rows:
        key = tuple(row[k] for k in ("algorithm", "treatment", "training_seed", "scenario_seed"))
        _require(key not in lookup, f"Duplicate evaluation record {key}")
        _require(row["scenario_seed"] in scenario_by_seed, f"Unknown scenario in {key}")
        _require(row["regime"] == scenario_by_seed[row["scenario_seed"]]["regime"],
                 f"Incorrect shock regime in {key}")
        lookup[key] = row
    _require(set(lookup) == expected,
             f"Incomplete paired evaluation panel: missing {len(expected - set(lookup))}, "
             f"unexpected {len(set(lookup) - expected)} records")
    return lookup


def _selection_from_rows(rows, seed):
    """Reimplement the declared descriptive selection without using select_episode."""
    paired = {}
    for row in rows:
        if row["algorithm"] == "ppo" and row["training_seed"] == seed:
            paired.setdefault(row["scenario_seed"], {})[row["treatment"]] = row
    ordered = sorted(paired)
    promises = [p for p in ordered if paired[p]["advance"]["advance_total"] > 0]
    if promises:
        effect = {p: abs(paired[p]["advance"]["regional_unmet"]
                         - paired[p]["spot"]["regional_unmet"]) for p in promises}
        median = float(np.median(list(effect.values())))
        return min(promises, key=lambda p: (abs(effect[p] - median), p)), \
            "median_absolute_difference_among_promises"
    changed = [p for p in ordered if paired[p]["advance"]["actions"] != paired[p]["spot"]["actions"]]
    return ((changed[0], "first_different_actions") if changed
            else (ordered[0], "first_episode"))


def _check_aggregates(output, rows, seeds):
    summaries = _read_csv(output / "summary.csv")
    saved_json = json.loads((output / "summary.json").read_text())
    _require(saved_json["difference"] == "advance minus spot", "Wrong treatment difference sign")
    metadata = {"algorithm", "treatment", "regime", "records"}
    metrics = [k for k in summaries[0] if k not in metadata]
    expected_groups = {(r["algorithm"], r["treatment"], regime)
                       for r in rows for regime in ("all", "localized", "correlated")}
    seen = set()
    for saved, json_row in zip(summaries, saved_json["means"]):
        key = tuple(saved[k] for k in ("algorithm", "treatment", "regime"))
        _require(key not in seen, f"Duplicate summary {key}")
        seen.add(key)
        subset = [r for r in rows if r["algorithm"] == key[0] and r["treatment"] == key[1]
                  and (key[2] == "all" or r["regime"] == key[2])]
        _require(int(saved["records"]) == len(subset), f"Summary count {key}")
        for field in ("algorithm", "treatment", "regime"):
            _require(saved[field] == json_row[field], f"CSV/JSON summary mismatch {key}")
        _close(json_row["records"], len(subset), f"JSON record count {key}")
        for metric in metrics:
            mean = sum(r[metric] for r in subset) / len(subset)
            _close(float(saved[metric]), mean, f"Summary {key} {metric}")
            _close(json_row[metric], mean, f"JSON summary {key} {metric}")
    _require(seen == expected_groups and len(summaries) == len(saved_json["means"]),
             "Incomplete summary table")

    ppo = {(r["training_seed"], r["treatment"], r["scenario_seed"]): r
           for r in rows if r["algorithm"] == "ppo"}
    paired_csv = {(int(r["training_seed"]), r["regime"]): r
                  for r in _read_csv(output / "paired_differences.csv")}
    _require(len(paired_csv) == 3 * len(seeds), "Incomplete paired difference table")
    estimates = {(r["regime"], r["metric"]): r for r in saved_json["paired"]}
    _require(len(estimates) == 3 * len(metrics), "Incomplete uncertainty estimates")
    rng = np.random.default_rng(8675309)
    repetitions = saved_json["bootstrap_replicates"]
    _require(repetitions == 2000, "Bootstrap replicates differ from protocol")
    for regime in ("all", "localized", "correlated"):
        paths = sorted({p for (s, t, p), r in ppo.items()
                        if regime == "all" or r["regime"] == regime})
        panel = np.empty((len(seeds), len(paths), len(metrics)))
        for i, s in enumerate(seeds):
            for j, p in enumerate(paths):
                for k, metric in enumerate(metrics):
                    panel[i, j, k] = ppo[s, "advance", p][metric] - ppo[s, "spot", p][metric]
        seed_means = panel.mean(axis=1)
        for i, s in enumerate(seeds):
            for k, metric in enumerate(metrics):
                _close(float(paired_csv[s, regime][metric]), seed_means[i, k],
                       f"Paired seed mean {s} {regime} {metric}")
        groups = [[j for j, p in enumerate(paths) if ppo[seeds[0], "spot", p]["regime"] == g]
                  for g in ("localized", "correlated")]
        bootstrap = np.empty((repetitions, len(metrics)))
        for b in range(repetitions):
            selected_seeds = rng.integers(0, len(seeds), len(seeds))
            selected_paths = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups if g])
            bootstrap[b] = panel[selected_seeds[:, None], selected_paths[None, :]].mean(axis=(0, 1))
        for k, metric in enumerate(metrics):
            saved = estimates[regime, metric]
            values = seed_means[:, k]
            _close(saved["seed_differences"], values, f"Paired vector {regime} {metric}")
            _close(saved["mean_difference"], values.mean(), f"Paired mean {regime} {metric}")
            if len(seeds) > 1:
                sd = values.std(ddof=1)
                half = student_t.ppf(0.975, len(seeds) - 1) * sd / np.sqrt(len(seeds))
                _close(saved["seed_sd"], sd, f"Seed SD {regime} {metric}")
                _close(saved["seed_t95"], [values.mean() - half, values.mean() + half],
                       f"t interval {regime} {metric}")
            else:
                _require(saved["seed_sd"] is None and saved["seed_t95"] is None,
                         "A single seed cannot supply a seed t interval")
            _close(saved["two_way_bootstrap95"], np.quantile(bootstrap[:, k], [.025, .975]),
                   f"Bootstrap interval {regime} {metric}")
    return len(summaries), len(estimates)


def _replay_panel(policy, scenarios, treatment, config):
    """Use a different batching layout from evaluation and audit every ledger."""
    from .experiment import flatten_metrics
    for offset in range(0, len(scenarios), 97):
        batch = scenarios[offset:offset + 97]
        envs = [RiceReserveEnv(config, treatment, record_trace=False, check_invariants=True)
                for _ in batch]
        observations = [e.reset(seed=s["seed"], options={"scenario": s})[0]
                        for e, s in zip(envs, batch)]
        actions_taken = [[] for _ in batch]
        for _ in range(4):
            actions = (policy.batch_actions(observations) if hasattr(policy, "batch_actions")
                       else [policy.actions(o) for o in observations])
            for i, (env, action) in enumerate(zip(envs, actions)):
                actions_taken[i].extend(int(action[a]) for a in config.countries)
                observations[i] = env.step(action)[0]
        for env, scenario, actions in zip(envs, batch, actions_taken):
            _require(not env.agents, "Replay episode failed to terminate")
            env.assert_invariants()
            yield scenario["seed"], actions, flatten_metrics(env.metrics, config)


def verify_results(results_path):
    """Fail on any changed input/result; fully rerun held-out inference locally.

    This does not rerun training. It checks saved optimizer/update history and
    parameters, reproduces every final policy decision and all baseline outcomes,
    independently recalculates tables and uncertainty, and checks the full matched
    episode trace. The resulting certificate excludes its own file from hashes.
    """
    from .baselines import SelfInsurance, ThresholdPolicy, planner_metrics
    from .experiment import behavior_summary, flatten_metrics, rollout, write_json
    from .learning import PPO_SETTINGS, _read_checkpoint, load_policy, training_scenario_seed

    started = time.perf_counter()
    output = Path(results_path)
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((output / "manifest.json").read_text())
    _require(manifest["completed"], "Evaluation manifest is incomplete")
    for filename, digest in manifest["source_hashes"].items():
        path = root / filename
        _require(path.is_file(), f"Missing source {filename}")
        _require(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                 f"Source differs from evaluated version: {filename}")
    expected_sources = {str(p.relative_to(root)) for p in (root / "rice_reserve").glob("*.py")}
    _require(expected_sources <= set(manifest["source_hashes"]),
             "Evaluation manifest predates current Python files; rerun evaluation")

    config = Config(**manifest["configuration"])
    schema = RiceReserveEnv(config, record_trace=False)
    country_data = json.loads((root / "data/country_inputs.json").read_text())["countries"]
    _require([c["name"] for c in country_data] == list(config.countries), "Country input ordering differs")
    for i, c in enumerate(country_data):
        for source_field, values in (("initial_stock_kt", config.stocks), ("demand_kt", config.demand),
                                     ("normal_harvest_kt", config.normal_harvest)):
            _close(c[source_field], values[i], f"Country input {c['name']} {source_field}")
        _close(c["source_earmark_tonnes"] / 1000, config.stocks[i], "Earmark unit conversion")
    panels = json.loads((output / "scenarios.json").read_text())
    for split, base in (("validation", 1_000_000_000), ("evaluation", 2_000_000_000)):
        expected_count = manifest[f"{split}_per_regime"]
        expected_ids = {base + r * 100_000_000 + i for r in range(2) for i in range(expected_count)}
        _require({s["seed"] for s in panels[split]} == expected_ids
                 and len(panels[split]) == 2 * expected_count, f"Incorrect {split} scenario panel")
        for scenario in panels[split]:
            _require(scenario == make_scenario(scenario["seed"], len(config.countries), scenario["regime"]),
                     f"Scenario does not replay from seed {scenario['seed']}")
    validation_ids = {s["seed"] for s in panels["validation"]}
    evaluation_ids = {s["seed"] for s in panels["evaluation"]}
    _require(not validation_ids & evaluation_ids, "Validation/evaluation seed overlap")

    rows = _read_evaluation(output / "evaluation.csv")
    seeds = manifest["training_seeds"]
    lookup = _check_panel(rows, panels["evaluation"], seeds)
    _require(len(rows) == manifest["raw_evaluation_records"], "Manifest evaluation count differs")
    policies, training_records = {}, []
    for seed in seeds:
        initial_hash = None
        for treatment in ("spot", "advance"):
            directory = output / treatment / f"seed_{seed}"
            checkpoint = _read_checkpoint(directory / "checkpoint.pt")
            run = json.loads((directory / "run.json").read_text())
            metadata = {k: v for k, v in checkpoint.items()
                        if k not in {"model_states", "optimizer_states", "torch_rng_state", "history"}}
            _require(run == _normalized(metadata), f"run.json differs from checkpoint: {directory}")
            _require(run["training_seed"] == seed and run["treatment"] == treatment, "Checkpoint identity")
            _require(run["environment_config"] == _normalized(asdict(config)), "Checkpoint configuration")
            _require(run["ppo_settings"] == PPO_SETTINGS, "Checkpoint PPO settings differ from source")
            _require(run["observation_features"] == schema.observation_feature_names
                     and run["observation_size"] == len(schema.observation_feature_names)
                     and run["action_size"] == schema.num_actions
                     and run["agents"] == list(config.countries), "Checkpoint observation/action schema differs")
            for filename, digest in run["source_hashes"].items():
                _require(hashlib.sha256((root / "rice_reserve" / filename).read_bytes()).hexdigest() == digest,
                         f"Training source changed: {filename}")
            updates, episodes, batch_size = (run[k] for k in ("completed_updates", "completed_episodes", "batch_size"))
            _require(updates > 0 and episodes == updates * batch_size, "Invalid completed training counts")
            _require(updates == manifest["expected_updates"]
                     and batch_size == manifest["expected_batch_size"],
                     f"Checkpoint has not completed the intended budget: {directory}")
            history = checkpoint["history"]
            history_csv = _read_csv(directory / "training.csv")
            _require(len(history) == len(history_csv) == updates, "Incomplete training history")
            for index, (saved, csv_row) in enumerate(zip(history, history_csv), start=1):
                _require(saved["update"] == index and saved["episodes"] == index * batch_size,
                         "Discontinuous training history")
                for key, value in saved.items():
                    _close(float(csv_row[key]), value, f"Training CSV {directory} update {index} {key}")
            for optimizer in checkpoint["optimizer_states"].values():
                for state in optimizer["state"].values():
                    _close(state["step"].item(), updates * run["ppo_settings"]["epochs"], "Optimizer update cursor")
            first, last = training_scenario_seed(seed, 0), training_scenario_seed(seed, episodes - 1)
            _require(not any(first <= s <= last for s in validation_ids | evaluation_ids), "Training split overlap")
            policy = load_policy(directory / "checkpoint.pt")
            digest = hashlib.sha256()
            for agent in policy.agents:
                for parameter in policy.models[agent].parameters():
                    values = parameter.detach().cpu().numpy()
                    _require(np.isfinite(values).all(), "Nonfinite saved parameters")
                    digest.update(values.tobytes())
            _require(digest.hexdigest() == run["final_parameter_hash"], "Saved parameter fingerprint mismatch")
            _require(run["final_parameter_hash"] != run["initial_parameter_hash"], "Policy parameters never changed")
            if initial_hash is not None:
                _require(initial_hash == run["initial_parameter_hash"], "Paired treatments had different initialization")
            initial_hash = run["initial_parameter_hash"]
            policies[seed, treatment] = policy
            training_records.append({"seed": seed, "treatment": treatment, "updates": updates,
                                     "episodes": episodes, "first_scenario_seed": first,
                                     "last_scenario_seed": last, "parameter_sha256": digest.hexdigest()})
    _require(sum(r["episodes"] for r in training_records) == manifest["total_training_seasons"],
             "Total training season budget differs from completed runs")

    def compare_rows(algorithm, treatment, seed, policy):
        for path, actions, metrics in _replay_panel(policy, panels["evaluation"], treatment, config):
            row = lookup[algorithm, treatment, seed, path]
            _require(json.loads(row["actions"]) == actions, f"Action replay differs: {algorithm}/{treatment}/{seed}/{path}")
            for key, value in metrics.items():
                _close(row[key], value, f"Metric replay {algorithm}/{treatment}/{seed}/{path}/{key}")

    for (seed, treatment), policy in policies.items():
        compare_rows("ppo", treatment, seed, policy)
        print(f"Verified every held-out PPO decision: {treatment} seed {seed}", flush=True)
    compare_rows("self_insurance", "spot", -1, SelfInsurance())
    tuned = json.loads((output / "tuned_thresholds.json").read_text())
    tuning_rows = _read_csv(output / "tuning.csv")
    _require(len(tuning_rows) == 10, "Threshold tuning table must have ten candidates")
    for treatment in ("spot", "advance"):
        candidates = []
        for threshold in (-4, -2, 0, 2, 4):
            outcomes = list(_replay_panel(ThresholdPolicy(config, treatment, threshold),
                                          panels["validation"], treatment, config))
            loss = np.mean([r[2]["regional_loss"] for r in outcomes])
            unmet = np.mean([r[2]["regional_unmet"] for r in outcomes])
            saved = [r for r in tuning_rows if r["treatment"] == treatment and float(r["threshold"]) == threshold]
            _require(len(saved) == 1, f"Missing/duplicate threshold candidate {treatment}/{threshold}")
            _close(float(saved[0]["validation_loss"]), loss, "Validation loss")
            _close(float(saved[0]["validation_unmet"]), unmet, "Validation shortage")
            candidates.append((loss, -threshold, threshold))
        _require(tuned[treatment] == min(candidates)[2], f"Threshold was not selected on validation: {treatment}")
        compare_rows("threshold", treatment, -1, ThresholdPolicy(config, treatment, tuned[treatment]))
    for scenario in panels["evaluation"]:
        row = lookup["planner", "physical_bound", -1, scenario["seed"]]
        _require(json.loads(row["actions"]) == [], "Planner should not claim decentralized actions")
        for key, value in flatten_metrics(planner_metrics(config, scenario), config).items():
            _close(row[key], value, f"Planner replay {scenario['seed']} {key}")
    summary_count, interval_count = _check_aggregates(output, rows, seeds)
    _require(json.loads((output / "behavior.json").read_text()) ==
             behavior_summary(rows, panels["evaluation"], config), "Behavior summary differs from raw records")
    selected_path, rule = _selection_from_rows(rows, seeds[0])
    _require(selected_path == manifest["selected_scenario_seed"] and rule == manifest["selection_rule"],
             "Illustrative episode violates the declared selection rule")
    episode = json.loads((output / "episode.json").read_text())
    _require(episode["training_seed"] == seeds[0] and episode["selection_rule"] == rule, "Episode selection metadata")
    scenario = next(s for s in panels["evaluation"] if s["seed"] == selected_path)
    for treatment in ("spot", "advance"):
        replay = rollout(policies[seeds[0], treatment], scenario, treatment, config, trace=True)
        _require(replay == episode[treatment], f"Complete selected trace does not replay exactly: {treatment}")
        row = lookup["ppo", treatment, seeds[0], selected_path]
        for key, value in flatten_metrics(replay["metrics"], config).items():
            _close(row[key], value, f"Selected trace/CSV {treatment}/{key}")

    artifacts = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(output.rglob("*")) if p.is_file() and p.name != "verification.json"}
    result = {"verified": True, "verified_utc": datetime.now(timezone.utc).isoformat(),
              "seconds": time.perf_counter() - started, "evaluation_records_recomputed": len(rows),
              "validation_records_recomputed": 10 * len(panels["validation"]),
              "trained_policy_collections": len(policies), "training_records": training_records,
              "summary_groups_recomputed": summary_count, "uncertainty_estimates_recomputed": interval_count,
              "selected_scenario_seed": selected_path, "complete_traces_replayed": 2,
              "source_hashes": manifest["source_hashes"], "artifact_sha256": artifacts,
              "scope": "Full held-out inference and validation retuning; exact saved trace replay; "
                       "independent aggregation and uncertainty recomputation; checkpoint and source audit. "
                       "Training itself is not rerun."}
    write_json(output / "verification.json", result)
    print(f"Verified {len(rows)} held-out records and both complete selected traces.", flush=True)
    return result
