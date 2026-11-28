"""Predeclared same-mask Indonesia decisions, evaluated in the frozen E1 engine.

The 2 x 2 design changes Indonesia's harvest loss (6 or 10 kt) and legally
signed pre-imports (0 or 4 kt). Both suppliers make the same feasible 2 kt spot
offer. Every decision has the same four legal acceptance actions. We enumerate
their continuations exactly, then integrate the archived categorical policy and
each independently fitted mask-only control against those outcomes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
import torch

from rice_reserve.env import Config, RiceReserveEnv
from rice_reserve.learning import load_policy


STATES = ((6, 0), (6, 4), (10, 0), (10, 4))
ACTION_NAMES = ("Decline", "Philippines only", "Thailand only", "Both")
QUANTITIES = np.array([0.0, 2.0, 2.0, 4.0, 0.0])
EXPECTED_OWN_LOSS = ((40, 22.2, 22.2, 4.4), (4.4, 6.6, 6.6, 8.8),
                     (80, 62.2, 62.2, 44.4), (44.4, 26.6, 26.6, 8.8))
EXPECTED_REGIONAL_UNMET = ((4, 3, 2, 1), (1, 3, 2, 4), (8, 7, 6, 5), (5, 5, 4, 4))
MEASURES = ("accepted_kt", "own_loss", "own_cost", "own_unmet_kt", "regional_unmet_kt",
            "regional_loss", "optimal_action_probability", "accept_both_probability")


def state_name(harvest_loss, preimports):
    return f"loss{harvest_loss}_pre{preimports}"


def decision_state(harvest_loss: int, preimports: int, trace=False):
    """Reach the final decision using legal actions; never patch hidden state."""
    if (harvest_loss, preimports) not in STATES:
        raise ValueError("Only the four protocol states are defined")
    env = RiceReserveEnv(treatment="advance", record_trace=trace)
    index = STATES.index((harvest_loss, preimports))
    scenario = {"seed": 3_000_000_000 + index, "regime": "localized",
                "losses": [harvest_loss, 0, 0], "forecasts": [1, 0, 0]}
    env.reset(seed=scenario["seed"], options={"scenario": scenario})
    pre_offer = {a: 0 for a in env.agents}
    if preimports:
        for seller in (1, 2):
            pre_offer[env.possible_agents[seller]] = env.encode_offer(seller, 0, 2)
    env.step(pre_offer)
    env.step({"Indonesia": 3 if preimports else 0, "Philippines": 0, "Thailand": 0})
    spot_offer = {"Indonesia": 0}
    for seller in (1, 2):
        spot_offer[env.possible_agents[seller]] = env.encode_offer(seller, 0, 2)
    observations, _, _, _, _ = env.step(spot_offer)
    np.testing.assert_array_equal(observations["Indonesia"]["action_mask"], [1, 1, 1, 1, 0])
    assert env.stage == 3
    return env, observations


def enumerate_decisions():
    """Return the normal-engine state and all four physical continuations."""
    states = []
    for index, (harvest_loss, preimports) in enumerate(STATES):
        env, observations = decision_state(harvest_loss, preimports, trace=True)
        payoffs = []
        for action in range(4):
            continuation, _ = decision_state(harvest_loss, preimports)
            continuation.step({"Indonesia": action, "Philippines": 0, "Thailand": 0})
            metrics = continuation.metrics
            payoffs.append({"action": action, "name": ACTION_NAMES[action],
                            "accepted_kt": float(QUANTITIES[action]),
                            "own_loss": metrics["loss_by_country"][0],
                            "own_cost": metrics["domestic_cost_by_country"][0],
                            "own_unmet_kt": metrics["unmet_by_country"][0],
                            "regional_unmet_kt": metrics["regional_unmet"],
                            "regional_loss": metrics["regional_loss"],
                            "unmet_by_country": metrics["unmet_by_country"],
                            "deliveries": metrics["deliveries"]})
        np.testing.assert_allclose([p["own_loss"] for p in payoffs], EXPECTED_OWN_LOSS[index])
        np.testing.assert_allclose([p["regional_unmet_kt"] for p in payoffs],
                                   EXPECTED_REGIONAL_UNMET[index])
        states.append({"state": state_name(harvest_loss, preimports),
                       "harvest_loss": harvest_loss, "preimports": preimports,
                       "scenario": env.scenario, "inventory": env.inventory.tolist(),
                       "commitments": env.commitments.tolist(),
                       "observation": observations["Indonesia"]["observation"].tolist(),
                       "action_mask": observations["Indonesia"]["action_mask"].tolist(),
                       "feature_names": env.observation_feature_names,
                       "optimal_action": int(np.argmin([p["own_loss"] for p in payoffs])),
                       "payoffs": payoffs, "construction_events": env.trace})
    # Pre-contract counterfactuals preserve current physical inventories and the
    # complete feasible action set. Promises have not dispatched or arrived yet.
    for left, right in ((0, 1), (2, 3)):
        assert states[left]["inventory"] == states[right]["inventory"]
        assert states[left]["action_mask"] == states[right]["action_mask"]
    return states


def _expectation(probabilities, state):
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (5,) or not np.isclose(probabilities.sum(), 1):
        raise ValueError("Expected a normalized five-action policy")
    if probabilities[4] != 0 or np.any(probabilities < 0):
        raise ValueError("Policy assigns mass to an illegal action")
    out = {key: float(sum(probabilities[p["action"]] * p[key] for p in state["payoffs"]))
           for key in MEASURES[:6]}
    out["optimal_action_probability"] = float(probabilities[state["optimal_action"]])
    out["accept_both_probability"] = float(probabilities[3])
    out.update({f"p_{a}": float(p) for a, p in enumerate(probabilities)})
    out["argmax_action"] = int(np.argmax(probabilities))
    out["argmax_own_loss"] = state["payoffs"][out["argmax_action"]]["own_loss"]
    out["argmax_regional_unmet_kt"] = state["payoffs"][out["argmax_action"]]["regional_unmet_kt"]
    return out


def _interval(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return None
    half = student_t.ppf(.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values))
    return [float(np.mean(values) - half), float(np.mean(values) + half)]


def _write_csv(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summary(rows, seeds, blocks):
    lookup = {(r["controller"], r["training_seed"], r["reference_block"], r["state"]): r
              for r in rows}
    states = [state_name(*s) for s in STATES]
    effects = []
    for state in [*states, "equal_weight_four_states"]:
        chosen = states if state == "equal_weight_four_states" else [state]
        for metric in MEASURES:
            per_seed = [float(np.mean([
                lookup["learned", seed, -1, s][metric] -
                np.mean([lookup["blind", seed, b, s][metric] for b in blocks])
                for s in chosen])) for seed in seeds]
            per_block = [float(np.mean([
                lookup["learned", seed, -1, s][metric] - lookup["blind", seed, b, s][metric]
                for seed in seeds for s in chosen])) for b in blocks]
            effects.append({"state": state, "metric": metric,
                            "learned_mean": float(np.mean([
                                lookup["learned", seed, -1, s][metric]
                                for seed in seeds for s in chosen])),
                            "blind_mean": float(np.mean([
                                lookup["blind", seed, b, s][metric]
                                for seed in seeds for b in blocks for s in chosen])),
                            "difference": float(np.mean(per_seed)),
                            "seed_differences": per_seed,
                            "reference_block_differences": per_block,
                            "reference_mc_t95": _interval(per_block),
                            "across_seed_t95": _interval(per_seed)})
    contrasts = []
    for name, before, after in (
            ("commitment_response_at_loss6", "loss6_pre0", "loss6_pre4"),
            ("scarcity_response_with_pre4", "loss6_pre4", "loss10_pre4")):
        for seed in seeds:
            for controller, ref_blocks in (("learned", [-1]), ("blind", blocks)):
                for block in ref_blocks:
                    left = lookup[controller, seed, block, before]
                    right = lookup[controller, seed, block, after]
                    contrasts.append({"contrast": name, "training_seed": seed,
                                      "controller": controller, "reference_block": block,
                                      "before_state": before, "after_state": after,
                                      **{f"delta_{m}": right[m] - left[m]
                                         for m in ("accepted_kt", "accept_both_probability")}})
    return effects, contrasts


def run_decision_analysis(output=Path("results/e2"), controls=None,
                          e1_results=Path("results/main"), figure_output=Path("figures")):
    """Evaluate frozen policies and each saved reference fit, without retraining."""
    from e2.engine import BlindPolicy

    output, e1_results = Path(output), Path(e1_results)
    controls = Path(controls) if controls is not None else output / "controls"
    output.mkdir(parents=True, exist_ok=True)
    states = enumerate_decisions()
    seeds = list(range(5))
    observations = np.asarray([s["observation"] for s in states], dtype=np.float32)
    masks = np.asarray([s["action_mask"] for s in states], dtype=bool)
    rows, control_metadata, checkpoint_hashes = [], [], {}
    common_blocks = None
    for seed in seeds:
        checkpoint = e1_results / "advance" / f"seed_{seed}" / "checkpoint.pt"
        checkpoint_hashes[str(checkpoint)] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        policy = load_policy(checkpoint)
        if json.dumps(policy.config.to_dict(), sort_keys=True) != json.dumps(Config().to_dict(), sort_keys=True):
            raise ValueError("Targeted decisions require the archived default E1 configuration")
        with torch.no_grad():
            probs = policy.models["Indonesia"].distribution(
                torch.as_tensor(observations), torch.as_tensor(masks)).probs.numpy().astype(float)
        # Match the E2 engine: convert archived float32 output to float64 before
        # normalizing and calculating exact expectations.
        probs /= probs.sum(axis=1, keepdims=True)
        for state, probability in zip(states, probs):
            rows.append({"controller": "learned", "training_seed": seed, "reference_block": -1,
                         "state": state["state"], "harvest_loss": state["harvest_loss"],
                         "preimports": state["preimports"], **_expectation(probability, state)})
        files = sorted(controls.glob(f"advance_seed_{seed}_block_*.json"))
        if not files:
            raise FileNotFoundError(f"No independent controls for advance seed {seed} under {controls}")
        seed_blocks = []
        for path in files:
            payload = json.loads(path.read_text())
            metadata = payload["metadata"]
            block = int(metadata["block"])
            if metadata["treatment"] != "advance" or int(metadata["training_seed"]) != seed:
                raise ValueError(f"Mislabeled reference fit: {path}")
            if metadata["checkpoint_sha256"] != checkpoint_hashes[str(checkpoint)]:
                raise ValueError(f"Reference fit uses a different checkpoint: {path}")
            seed_blocks.append(block)
            blind = BlindPolicy.from_dict(payload)
            probability = blind.country_probabilities(0, 3, observations, masks)
            for p in probability[1:]:
                np.testing.assert_array_equal(probability[0], p)
            cell = blind.table[3][0].get(15)
            # JSON keys may be strings, while live tables conventionally use int.
            if cell is None:
                cell = blind.table[3][0].get("15")
            control_metadata.append({"training_seed": seed, "block": block,
                                     "file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                     "reference_episodes": int(metadata["reference_episodes"]),
                                     "reference_seed_sequence": metadata["reference_seed_sequence"],
                                     "mask15_count": 0 if cell is None else int(cell["count"]),
                                     "mask15_weight": 0.0 if cell is None else float(cell["weight"]),
                                     "fallback": cell is None})
            for state, p in zip(states, probability):
                rows.append({"controller": "blind", "training_seed": seed, "reference_block": block,
                             "state": state["state"], "harvest_loss": state["harvest_loss"],
                             "preimports": state["preimports"], **_expectation(p, state)})
        if len(seed_blocks) != len(set(seed_blocks)):
            raise ValueError("Duplicate independent reference blocks")
        if common_blocks is None:
            common_blocks = sorted(seed_blocks)
        elif sorted(seed_blocks) != common_blocks:
            raise ValueError("All five checkpoints need the same completed reference blocks")
    effects, contrasts = _summary(rows, seeds, common_blocks)
    _write_csv(output / "decision.csv", rows)
    _write_csv(output / "decision_contrasts.csv", contrasts)
    payload = {"protocol": "e2/PROTOCOL.md", "protocol_commit": "b43440b",
               "design": "Four constructed legal E1 states, fixed supplier offers, exact final-step enumeration",
               "training_seeds": seeds, "reference_blocks": common_blocks,
               "checkpoint_sha256": checkpoint_hashes, "states": states,
               "controls": control_metadata, "effects": effects,
               "uncertainty": "Exact policy expectations; reference_mc_t95 varies independent reference fits only. Across_seed_t95 is descriptive variation across five archived policies.",
               "scope": "Constructed same-mask decisions; equal state weights are a probe, not the natural E1 scenario distribution."}
    (output / "decision.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    if figure_output is not None:
        make_decision_figure(payload, rows, contrasts, Path(figure_output))
    return payload


def make_decision_figure(summary, rows, contrasts, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from rice_reserve.figures import _style, BACKGROUND, PANEL, BLUE, CYAN, TEXT, MUTED, GRID

    output.mkdir(parents=True, exist_ok=True)
    seeds = summary["training_seeds"]
    blocks = summary["reference_blocks"]
    fallback_seeds = {c["training_seed"] for c in summary["controls"] if c["fallback"]}
    state_ids = [state_name(*s) for s in STATES]
    labels = ["6 kt loss · no pre-import", "6 kt loss · 4 kt pre-import",
              "10 kt loss · no pre-import", "10 kt loss · 4 kt pre-import"]
    short_labels = ["Loss 6 · pre 0", "Loss 6 · pre 4", "Loss 10 · pre 0", "Loss 10 · pre 4"]
    with plt.rc_context(_style()):
        fig = plt.figure(figsize=(16, 10.5))
        grid = fig.add_gridspec(2, 6, hspace=.62, wspace=1.1)
        ax = fig.add_subplot(grid[0, :4])
        matrix = np.full((4, 11), np.nan)
        for i, state in enumerate(state_ids):
            for j, seed in enumerate(seeds):
                for controller, column in (("learned", j), ("blind", j + 6)):
                    matrix[i, column] = np.mean([r["accept_both_probability"] for r in rows
                                                if r["state"] == state and r["training_seed"] == seed
                                                and r["controller"] == controller])
        cmap = LinearSegmentedColormap.from_list("rice_blue", [BACKGROUND, "#16476f", BLUE, "#e4f6ff"])
        cmap.set_bad(PANEL)
        image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(4):
            for j in range(11):
                if np.isfinite(matrix[i, j]):
                    ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", fontsize=9.5,
                            color=BACKGROUND if matrix[i, j] > .6 else TEXT)
        ax.set_xticks(list(range(5)) + list(range(6, 11)),
                      [f"S{s}" for s in seeds] + [f"S{s}{'†' if s in fallback_seeds else ''}" for s in seeds])
        ax.set_yticks(range(4), labels)
        ax.tick_params(length=0)
        ax.set_title("A  Probability of accepting both spot offers", loc="left", pad=38)
        ax.text(2, -.82, "Archived learned policy", ha="center", va="center", color=BLUE, fontsize=11)
        ax.text(8, -.82, "Mask-only control", ha="center", va="center", color=CYAN, fontsize=11)
        colorbar = fig.colorbar(image, ax=ax, orientation="horizontal", fraction=.06, pad=.16,
                               ticks=[0, .25, .5, .75, 1])
        colorbar.set_label("Probability · S0–S4 identify independent training seeds", fontsize=10)

        ax = fig.add_subplot(grid[0, 4:])
        names = ("commitment_response_at_loss6", "scarcity_response_with_pre4")
        for y, name in enumerate(names):
            vals = [1000 * next(r["delta_accepted_kt"] for r in contrasts if r["controller"] == "learned"
                                and r["training_seed"] == seed and r["contrast"] == name) for seed in seeds]
            ax.scatter(vals[1:], y + np.linspace(-.12, .12, len(vals))[1:], s=32, color=MUTED, alpha=.8)
            ax.scatter(vals[0], y - .12, s=52, marker="s", color=BLUE, zorder=4)
            ax.scatter(np.mean(vals), y, s=65, marker="D", color=TEXT, zorder=4)
        ax.axvline(0, color=CYAN, ls="--", lw=1.4)
        ax.set_yticks([0, 1], ["Add 4 kt promise\n(loss 6)", "Loss 6 → 10 kt\n(4 kt promised)"])
        ax.set_ylim(1.5, -.5)
        ax.grid(axis="x")
        ax.set_xlabel("Change in expected spot imports (tonnes)")
        ax.set_title("B  Same-mask responses", loc="left", pad=38)
        ax.text(0, 1.03, "Useful directions:\n← more promised rice; greater scarcity →", transform=ax.transAxes,
                fontsize=9.5, color=MUTED, linespacing=1.5)
        ax.text(0, -.27, "Mask-only response is exactly zero in both contrasts.",
                transform=ax.transAxes, color=CYAN, fontsize=9.5)

        for panel, metric, title, xlabel in (
                (grid[1, :3], "own_loss", "C  Indonesia’s expected penalized loss", "Learned minus control (cost units)"),
                (grid[1, 3:], "regional_unmet_kt", "D  Expected regional unmet demand", "Learned minus control (kt)")):
            ax = fig.add_subplot(panel)
            for y, state in enumerate(state_ids):
                effect = next(e for e in summary["effects"] if e["state"] == state and e["metric"] == metric)
                for position, seed in enumerate(seeds[1:], start=1):
                    ax.scatter(effect["seed_differences"][position],
                               y + np.linspace(-.12, .12, len(seeds))[position],
                               s=40, marker="x" if seed in fallback_seeds else "o",
                               color=MUTED, alpha=.8, zorder=3)
                ax.scatter(effect["seed_differences"][0], y - .12,
                           s=52, marker="s", color=BLUE, zorder=4)
                if effect["reference_mc_t95"]:
                    ax.plot(effect["reference_mc_t95"], [y, y], color=CYAN, lw=4,
                            solid_capstyle="round", zorder=2)
                ax.scatter(effect["difference"], y, s=60, marker="D", color=TEXT, zorder=4)
            ax.axvline(0, color=MUTED, ls="--", lw=1)
            ax.set_yticks(range(4), short_labels)
            ax.set_ylim(3.5, -.5)
            ax.grid(axis="x")
            ax.set_xlabel(xlabel)
            ax.set_title(title, loc="left", pad=16)
        fig.suptitle("Does Indonesia use scarcity and promised rice at the spot decision?",
                     x=.04, y=.995, ha="left", fontsize=19, fontweight="bold")
        fig.text(.04, .95, "Controlled E1 states · Philippines and Thailand each offer 2 kt · all four states have the same four legal acceptance actions",
                 color=MUTED, fontsize=11)
        handles = [Line2D([], [], marker="s", color=BLUE, ls="", label="E1 seed 0"),
                   Line2D([], [], marker="o", color=MUTED, ls="", label="Other supported seeds"),
                   Line2D([], [], marker="x", color=MUTED, ls="", label="Fallback comparator †"),
                   Line2D([], [], marker="D", color=TEXT, ls="", label="Mean of five archived policies"),
                   Line2D([], [], color=CYAN, lw=4, label="95% interval from independent reference fits")]
        fig.legend(handles=handles, ncol=5, loc="lower center", bbox_to_anchor=(.5, .082), fontsize=9)
        coverage = []
        for seed in seeds:
            refs = [c for c in summary["controls"] if c["training_seed"] == seed]
            counts = [r["mask15_count"] for r in refs]
            fallback = sum(r["fallback"] for r in refs)
            coverage.append(f"S{seed}: {min(counts)}–{max(counts)} matches, {fallback}/{len(refs)} fallback")
        fig.text(.04, .061, "Control support per fit · " + "; ".join(coverage), color=MUTED, fontsize=9)
        fig.text(.04, .038, "† Means include fallback comparisons; these do not establish useful conditioning within an observed reference stratum.",
                 color=MUTED, fontsize=9.5)
        fig.text(.04, .016, f"Exact one-step expectations; {len(blocks)} control fits per checkpoint. Negative values in C/D favor the learned policy. Constructed states are not population estimates.",
                 color=MUTED, fontsize=10)
        fig.subplots_adjust(left=.16, right=.98, top=.84, bottom=.19)
        for extension in ("svg", "png", "pdf"):
            fig.savefig(output / f"e2_decision.{extension}", dpi=180, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e2"))
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--e1-results", type=Path, default=Path("results/main"))
    parser.add_argument("--figure-output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    run_decision_analysis(args.output, args.controls, args.e1_results, args.figure_output)
