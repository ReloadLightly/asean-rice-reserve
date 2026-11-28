"""Paired exact-support comparison of archived actors and independent mask controls.

Run ``python -m e2.compare --output results/e2`` after the E2 protocol is recorded.
No training, checkpoint selection, or favorable-effect stopping occurs here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import t as student_t

from e2.scenarios import enumerate_scenarios, save_support


SEEDS = (0, 1, 2, 3, 4)
TREATMENTS = ("spot", "advance")
VARIANTS = ("argmax", "learned", "blind")
CONTRASTS = (("learned_minus_blind", 1, 2), ("argmax_minus_learned", 0, 1),
             ("argmax_minus_blind", 0, 2))
COUNTRIES = ("Indonesia", "Philippines", "Thailand")
PHASES = ("pre_offer", "pre_accept", "spot_offer", "spot_accept")
METRICS = ("regional_unmet", "regional_loss", "regional_domestic_cost", "shipment_total",
           "advance_total") + tuple(f"{kind}_{c}" for kind in ("unmet", "loss", "cost") for c in COUNTRIES)
LOOKS = (16, 32, 64, 128)
REFERENCE_EPISODES = 8192
ACTION_REPLICATES = 32
TARGET_HALFWIDTH_KT = 0.002
RNG_ENTROPY = 20261128


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError("No table rows")
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def seed_inputs(scenarios, training_seed, block, reference_episodes, action_replicates):
    """Protocol-defined PCG64 streams, coupled across variants and treatments."""
    weights = np.asarray([s["weight"] for s in scenarios])
    reference_rng = np.random.default_rng(np.random.SeedSequence(
        [RNG_ENTROPY, 0, training_seed, block]))
    indices = reference_rng.choice(len(scenarios), size=reference_episodes, p=weights)
    reference_uniforms = reference_rng.random((reference_episodes, 4, 3))
    evaluation_rng = np.random.default_rng(np.random.SeedSequence(
        [RNG_ENTROPY, 1, training_seed, block]))
    evaluation_uniforms = evaluation_rng.random((len(scenarios), action_replicates, 4, 3))
    return indices, reference_uniforms, evaluation_uniforms


def metric_matrix(result):
    metrics = result["metrics"]
    columns = [np.asarray(metrics[k]) for k in METRICS[:5]]
    for field in ("unmet_by_country", "loss_by_country", "domestic_cost_by_country"):
        columns.extend(np.asarray(metrics[field])[:, i] for i in range(3))
    values = np.column_stack(columns)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite rollout metric")
    return values


def weighted_mean(values, weights):
    """Integrate atom means, preserving all remaining outcome dimensions."""
    return np.tensordot(weights, values, axes=(0, 0))


def action_variance(values, weights):
    """Conditional variance of a stratified mean, from independent action draws.

    ``values`` has shape [atom, action replicate, metric]. For paired contrasts,
    pass trajectory-level differences formed using the common action uniforms.
    """
    replicates = values.shape[1]
    if replicates < 2:
        raise ValueError("At least two action replicates are needed")
    return weighted_mean(values.var(axis=1, ddof=1) / replicates, weights ** 2)


def interval(values, exact=False):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if exact:
        se, half, adjusted = 0.0, 0.0, 0.0
    elif len(values) >= 2:
        se = float(values.std(ddof=1) / np.sqrt(len(values)))
        half = float(student_t.ppf(.975, len(values) - 1) * se)
        adjusted = float(student_t.ppf(1 - .05 / (2 * len(LOOKS)), len(values) - 1) * se)
    else:
        raise ValueError("At least two independent MC blocks are required")
    return {"mean": mean, "mc_se": se, "mc95_low": mean - half, "mc95_high": mean + half,
            "mc95_halfwidth": half, "mc_four_look_low": mean - adjusted,
            "mc_four_look_high": mean + adjusted}


def seed_interval(values):
    """Descriptive training-seed uncertainty, distinct from Monte Carlo error."""
    values = np.asarray(values, dtype=float)
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    half = float(student_t.ppf(.975, len(values) - 1) * sd / np.sqrt(len(values)))
    return {"mean": mean, "training_seed_sd": sd, "seed_t95_low": mean - half,
            "seed_t95_high": mean + half, "seed_values": json.dumps(values.tolist())}


def _fingerprints(root):
    source_paths = ["e2/compare.py", "e2/engine.py", "e2/scenarios.py", "e2/PROTOCOL.md",
                    "rice_reserve/env.py", "rice_reserve/learning.py"]
    return {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in source_paths}


def _mask_codes(masks):
    return np.sum(np.asarray(masks, dtype=np.int64) * (1 << np.arange(5)), axis=-1)


def coverage_update(state, result, blind, weights_per_episode, seed_index, treatment_index, variant_index):
    codes = _mask_codes(result["masks"])
    for stage in range(4):
        for country in range(3):
            cell_codes = codes[:, stage, country]
            target = (seed_index, treatment_index, variant_index, stage, country)
            state["mask_visits"][target] += np.bincount(cell_codes, minlength=32)
            state["mask_mass"][target] += np.bincount(cell_codes, weights=weights_per_episode, minlength=32)
            unseen = blind.counts[stage, country, cell_codes] == 0
            state["fallback_mass"][target] += float(weights_per_episode[unseen].sum())
            state["fallback_visits"][target] += int(unseen.sum())


def _save_state(output, state, manifest):
    # Cursor, metadata and numeric sufficient statistics share one atomic file.
    # The human-readable manifest can then be reconstructed after interruption.
    write_npz(output / "accumulator.npz", completed_blocks=np.array(manifest["completed_blocks"]),
              manifest_json=np.array(json.dumps(manifest)), **state)


def _new_state(max_blocks, atoms):
    return {
        "levels": np.zeros((max_blocks, 5, 2, 3, len(METRICS))),
        "conditional_action_variance": np.zeros((max_blocks, 5, 2, 3, len(METRICS))),
        "tv": np.zeros((max_blocks, 5, 2, 4, 3)),
        "atom_sums": np.zeros((5, 2, 3, atoms, len(METRICS))),
        "mask_visits": np.zeros((5, 2, 3, 4, 3, 32), dtype=np.int64),
        "mask_mass": np.zeros((5, 2, 3, 4, 3, 32)),
        "fallback_mass": np.zeros((5, 2, 3, 4, 3)),
        "fallback_visits": np.zeros((5, 2, 3, 4, 3), dtype=np.int64),
        "reference_counts": np.zeros((max_blocks, 5, 2, 4, 3, 32), dtype=np.int64),
    }


def _export(output, state, blocks, manifest, scenarios):
    levels = state["levels"][:blocks]
    rows, summaries, contrasts, pooled, institution, info, coverage = [], [], [], [], [], [], []
    for si, seed in enumerate(SEEDS):
        for ti, treatment in enumerate(TREATMENTS):
            for vi, variant in enumerate(VARIANTS):
                for block in range(blocks):
                    rows.append({"training_seed": seed, "treatment": treatment, "variant": variant,
                                 "block": block, **dict(zip(METRICS, levels[block, si, ti, vi].tolist()))})
                for mi, metric in enumerate(METRICS):
                    summaries.append({"training_seed": seed, "treatment": treatment, "variant": variant,
                                      "metric": metric, "blocks": blocks,
                                      **interval(levels[:, si, ti, vi, mi], exact=vi == 0)})
            for ci, (label, left, right) in enumerate(CONTRASTS):
                for mi, metric in enumerate(METRICS):
                    values = levels[:, si, ti, left, mi] - levels[:, si, ti, right, mi]
                    total_variance = float(values.var(ddof=1))
                    conditional = float(state["conditional_action_variance"][:blocks, si, ti, ci, mi].mean())
                    contrasts.append({"training_seed": seed, "treatment": treatment, "contrast": label,
                                      "metric": metric, "blocks": blocks, **interval(values),
                                      "action_mc_se_component": float(np.sqrt(conditional / blocks)),
                                      "calibration_mc_se_component": float(np.sqrt(max(0, total_variance - conditional) / blocks)),
                                      "untruncated_calibration_block_variance": total_variance - conditional})
            for stage, phase in enumerate(PHASES):
                for ci, country in enumerate(COUNTRIES):
                    info.append({"training_seed": seed, "treatment": treatment, "phase": phase,
                                 "country": country, "diagnostic": "learned_occupancy_TV_to_same_mask_control",
                                 "blocks": blocks, **interval(state["tv"][:blocks, si, ti, stage, ci])})
                    for vi, variant in enumerate(VARIANTS):
                        for code in range(32):
                            visits = int(state["mask_visits"][si, ti, vi, stage, ci, code])
                            if not visits:
                                continue
                            reference_counts = state["reference_counts"][:blocks, si, ti, stage, ci, code]
                            coverage.append({"training_seed": seed, "treatment": treatment, "variant": variant,
                                             "phase": phase, "country": country, "mask_code": code,
                                             "evaluation_visits": visits,
                                             "population_visit_probability": float(state["mask_mass"][si, ti, vi, stage, ci, code] / blocks),
                                             "reference_count_min": int(reference_counts.min()),
                                             "reference_count_mean": float(reference_counts.mean()),
                                             "reference_zero_fraction": float(np.mean(reference_counts == 0)),
                                             "phase_country_fallback_probability": float(state["fallback_mass"][si, ti, vi, stage, ci] / blocks),
                                             "phase_country_fallback_visits": int(state["fallback_visits"][si, ti, vi, stage, ci])})
    for ti, treatment in enumerate(TREATMENTS):
        quantities = [(variant, levels[:, :, ti, vi]) for vi, variant in enumerate(VARIANTS)]
        quantities += [(label, levels[:, :, ti, left] - levels[:, :, ti, right])
                       for label, left, right in CONTRASTS]
        for label, values in quantities:
            for mi, metric in enumerate(METRICS):
                seed_means = values[:, :, mi].mean(axis=0)
                record = {"treatment": treatment, "quantity": label, "metric": metric,
                          "training_seeds": len(SEEDS), "blocks": blocks, **seed_interval(seed_means)}
                record.update({"fixed_checkpoints_" + k: v for k, v in interval(
                    values[:, :, mi].mean(axis=1), exact=label == "argmax").items() if k != "mean"})
                pooled.append(record)
    for vi, variant in enumerate(VARIANTS):
        differences = levels[:, :, 1, vi] - levels[:, :, 0, vi]
        for mi, metric in enumerate(METRICS):
            for si, seed in enumerate(SEEDS):
                institution.append({"variant": variant, "metric": metric, "training_seed": seed,
                                    "contrast": "advance_minus_spot", "blocks": blocks,
                                    **interval(differences[:, si, mi], exact=vi == 0)})
            pooled.append({"treatment": "advance_minus_spot", "quantity": variant, "metric": metric,
                           "training_seeds": len(SEEDS), "blocks": blocks,
                           **seed_interval(differences[:, :, mi].mean(axis=0)),
                           **{"fixed_checkpoints_" + k: v for k, v in interval(
                               differences[:, :, mi].mean(axis=1), exact=vi == 0).items() if k != "mean"}})
    for name, values in (("block_metrics.csv", rows), ("checkpoint_summary.csv", summaries),
                         ("checkpoint_contrasts.csv", contrasts), ("seed_summary.csv", pooled),
                         ("institution_contrasts.csv", institution), ("information_use.csv", info),
                         ("coverage.csv", coverage)):
        write_csv(output / name, values)
    write_npz(output / "atom_means.npz", means=state["atom_sums"] / blocks,
              weights=np.asarray([s["weight"] for s in scenarios]),
              metric_names=np.asarray(METRICS), training_seeds=np.asarray(SEEDS),
              treatments=np.asarray(TREATMENTS), variants=np.asarray(VARIANTS))
    write_json(output / "summary.json", {
        "blocks": blocks, "primary_contrast": "learned_minus_blind", "primary_metric": "regional_unmet",
        "primary_checkpoints": [r for r in contrasts if r["contrast"] == "learned_minus_blind"
                                and r["metric"] == "regional_unmet"],
        "primary_training_seed_summaries": [r for r in pooled if r["quantity"] == "learned_minus_blind"
                                            and r["metric"] == "regional_unmet"],
        "uncertainty": {
            "mc": "Independent reference-fit plus stratified action-evaluation blocks, conditional on archived checkpoints.",
            "seed": "Descriptive t interval across five archived training-seed means; separate from Monte Carlo error.",
            "look_adjustment": "Bonferroni across four planned precision looks, per contrast; not a simultaneous interval across checkpoints.",
            "variance_decomposition": "Diagnostic: empirical block variance minus mean within-atom action variance; negative calibration component truncated only for the component SE.",
            "control_estimand": f"Average performance over independent {manifest['settings']['reference_episodes_per_fit']}-episode reference fits, not a single pooled fitted policy.",
            "scenarios": "Exact weighted 208-atom population; there is no sampled-shock-panel uncertainty.",
        }, "status": manifest["status"],
    })


def _finalize(output, state, completed, manifest, scenarios):
    """Idempotent finalization, including recovery after an interrupted export."""
    _export(output, state, completed, manifest, scenarios)
    names = ["support.csv", "accumulator.npz", "block_metrics.csv", "checkpoint_summary.csv",
             "checkpoint_contrasts.csv", "seed_summary.csv", "institution_contrasts.csv",
             "information_use.csv", "coverage.csv", "atom_means.npz", "summary.json"]
    names += [f"controls/{treatment}_seed_{seed}_block_{block:03d}.json"
              for block in range(completed) for seed in SEEDS for treatment in TREATMENTS]
    manifest["outputs_sha256"] = {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                                 for name in names}
    write_json(output / "run_manifest.json", manifest)
    return manifest


def run(output=Path("results/e2"), resume=False, engineering=False):
    from e2.engine import CheckpointPolicy, fit_blind, rollout

    started = time.perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "controls").mkdir(exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    if not (root / "e2/PROTOCOL.md").is_file():
        raise RuntimeError("Record the E2 protocol before sampling archived policies")
    scenarios = enumerate_scenarios()
    weights = np.asarray([s["weight"] for s in scenarios])
    if len(scenarios) != 208 or not np.isclose(weights.sum(), 1):
        raise RuntimeError("Expected exact 208-atom support of mass one")
    reference_episodes = 128 if engineering else REFERENCE_EPISODES
    action_replicates = 2 if engineering else ACTION_REPLICATES
    looks = (2,) if engineering else LOOKS
    max_blocks = looks[-1]
    checkpoint_paths = {(seed, treatment): root / "results/main" / treatment / f"seed_{seed}/checkpoint.pt"
                        for seed in SEEDS for treatment in TREATMENTS}
    checkpoint_hashes = {f"{t}_{s}": hashlib.sha256(p.read_bytes()).hexdigest()
                         for (s, t), p in checkpoint_paths.items()}
    sources = _fingerprints(root)
    settings = {"mode": "engineering" if engineering else "protocol",
                "reference_episodes_per_fit": reference_episodes, "action_replicates_per_atom": action_replicates,
                "looks": list(looks), "mc_halfwidth_target_kt": TARGET_HALFWIDTH_KT,
                "training_seeds": list(SEEDS), "source_sha256": sources,
                "checkpoint_sha256": checkpoint_hashes, "rng_entropy": RNG_ENTROPY}
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists() and not resume:
        raise FileExistsError(f"{manifest_path} exists: use --resume or a fresh --output")
    completed, elapsed_before, precision_looks = 0, 0.0, []
    state = _new_state(max_blocks, len(scenarios))
    if resume:
        saved = json.loads(manifest_path.read_text())
        if saved["settings"] != settings:
            raise ValueError("Resume settings, protocol, source, or archived checkpoints differ")
        with np.load(output / "accumulator.npz", allow_pickle=False) as arrays:
            completed = int(arrays["completed_blocks"])
            state = {k: arrays[k].copy() for k in state}
            saved = json.loads(str(arrays["manifest_json"]))
        if saved["settings"] != settings or saved["completed_blocks"] != completed:
            raise ValueError("Atomic accumulator metadata differs from requested run")
        elapsed_before = saved["elapsed_seconds"]
        precision_looks = saved["precision_looks"]
        if saved["status"] in ("precision_reached", "cap_reached", "engineering_complete"):
            print(f"Finalizing completed run: {output} ({saved['status']})", flush=True)
            return _finalize(output, state, completed, saved, scenarios)
    save_support(output / "support.csv")
    policies = {key: CheckpointPolicy(path) for key, path in checkpoint_paths.items()}
    exact = {}
    for key, policy in policies.items():
        exact[key] = rollout(policy, scenarios, np.zeros((len(scenarios), 4, 3)), mode="argmax", record=True)
    evaluation_scenarios = [s for s in scenarios for _ in range(action_replicates)]
    weights_per_episode = np.repeat(weights / action_replicates, action_replicates)
    manifest = {"settings": settings, "status": "running", "completed_blocks": completed,
                "precision_looks": precision_looks, "elapsed_seconds": elapsed_before}
    if not resume:
        _save_state(output, state, manifest)
        write_json(manifest_path, manifest)

    for block in range(completed, max_blocks):
        for si, seed in enumerate(SEEDS):
            indices, reference_uniforms, evaluation_uniforms = seed_inputs(
                scenarios, seed, block, reference_episodes, action_replicates)
            reference_scenarios = [scenarios[i] for i in indices]
            uniforms = evaluation_uniforms.reshape(-1, 4, 3)
            for ti, treatment in enumerate(TREATMENTS):
                policy = policies[seed, treatment]
                blind = fit_blind(policy, reference_scenarios, reference_uniforms)
                payload = blind.to_dict()
                payload["metadata"] = {"treatment": treatment, "training_seed": seed, "block": block,
                                       "reference_episodes": reference_episodes,
                                       "reference_seed_sequence": [RNG_ENTROPY, 0, seed, block],
                                       "checkpoint_sha256": checkpoint_hashes[f"{treatment}_{seed}"]}
                write_json(output / "controls" / f"{treatment}_seed_{seed}_block_{block:03d}.json", payload)
                state["reference_counts"][block, si, ti] = blind.counts
                learned_result = rollout(policy, evaluation_scenarios, uniforms, mode="sample",
                                         record=True, diagnostic_policy=blind)
                blind_result = rollout(blind, evaluation_scenarios, uniforms, mode="sample", record=True)
                argmax_values = metric_matrix(exact[seed, treatment])
                learned_values = metric_matrix(learned_result).reshape(len(scenarios), action_replicates, -1)
                blind_values = metric_matrix(blind_result).reshape(len(scenarios), action_replicates, -1)
                sampled_values = [np.repeat(argmax_values[:, None, :], action_replicates, axis=1),
                                  learned_values, blind_values]
                for vi, values in enumerate(sampled_values):
                    atom_means = values.mean(axis=1)
                    state["levels"][block, si, ti, vi] = weighted_mean(atom_means, weights)
                    state["atom_sums"][si, ti, vi] += atom_means
                for ci, (_, left, right) in enumerate(CONTRASTS):
                    state["conditional_action_variance"][block, si, ti, ci] = action_variance(
                        sampled_values[left] - sampled_values[right], weights)
                state["tv"][block, si, ti] = weighted_mean(
                    learned_result["tv"].reshape(len(scenarios), action_replicates, 4, 3).mean(axis=1), weights)
                for vi, result in enumerate((exact[seed, treatment], learned_result, blind_result)):
                    coverage_update(state, result, blind, weights if vi == 0 else weights_per_episode,
                                    si, ti, vi)
        completed = block + 1
        manifest.update(completed_blocks=completed, elapsed_seconds=elapsed_before + time.perf_counter() - started,
                        reference_episodes_completed=completed * len(SEEDS) * 2 * reference_episodes,
                        stochastic_evaluation_episodes_completed=completed * len(SEEDS) * 2 * 2 * len(scenarios) * action_replicates,
                        exact_argmax_episodes=len(SEEDS) * 2 * len(scenarios))
        if completed in looks:
            differences = state["levels"][:completed, :, :, 1, 0] - state["levels"][:completed, :, :, 2, 0]
            halfwidths = np.array([[interval(differences[:, si, ti])["mc95_halfwidth"]
                                   for ti in range(2)] for si in range(5)])
            reached = bool(np.all(halfwidths <= TARGET_HALFWIDTH_KT))
            precision_looks.append({"blocks": completed, "all_targets_reached": reached,
                                    "maximum_halfwidth_kt": float(halfwidths.max()),
                                    "checkpoint_halfwidths_kt": {f"{t}_{s}": float(halfwidths[si, ti])
                                                               for si, s in enumerate(SEEDS)
                                                               for ti, t in enumerate(TREATMENTS)}})
            manifest["precision_looks"] = precision_looks
            if engineering:
                manifest["status"] = "engineering_complete"
            elif reached:
                manifest["status"] = "precision_reached"
            elif completed == max_blocks:
                manifest["status"] = "cap_reached"
        _save_state(output, state, manifest)
        write_json(manifest_path, manifest)
        print(f"E2 block {completed}/{max_blocks} complete; elapsed {manifest['elapsed_seconds']:.1f}s; "
              f"status {manifest['status']}", flush=True)
        if completed in looks:
            _export(output, state, completed, manifest, scenarios)
        if manifest["status"] != "running":
            break
    return _finalize(output, state, completed, manifest, scenarios)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e2"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--engineering", action="store_true", help="Two small diagnostic blocks; never scientific results")
    arguments = parser.parse_args()
    run(arguments.output, arguments.resume, arguments.engineering)
