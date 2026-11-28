"""Replay one recorded decision with only Indonesia's last acceptance changed.

This is a descriptive intervention on the selected episode, not a new policy,
training run, or estimate of an institution's average effect. All other recorded
actions stay fixed. Run from the checkout root with the project installed.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from rice_reserve.env import RiceReserveEnv
from rice_reserve.learning import load_policy


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/main"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.results / "decision_check.json"
    episode_path = args.results / "episode.json"
    selected = json.loads(episode_path.read_text())
    original = selected["advance"]
    checkpoint = (args.results / "advance" / f"seed_{selected['training_seed']}"
                  / "checkpoint.pt")
    policy = load_policy(checkpoint)
    scenario = original["scenario"]
    phase, country = "spot_accept", "Indonesia"
    decisions = original["decisions"]
    target = [d for d in decisions if d["phase"] == phase]
    if len(target) != 1 or target[0]["actions"].get(country, 0) == 0:
        raise ValueError("Selected episode has no Indonesian spot acceptance to override")

    # First establish that the actual checkpoint reproduces the saved original.
    env = RiceReserveEnv(policy.config, "advance", record_trace=True,
                         check_invariants=True)
    observations, _ = env.reset(seed=scenario["seed"], options={"scenario": scenario})
    for decision in decisions:
        if env.phase != decision["phase"]:
            raise AssertionError("Recorded decision phase does not match replay")
        actions = policy.actions(observations, deterministic=True)
        if actions != decision["actions"]:
            raise AssertionError("Saved policy does not reproduce recorded original actions")
        observations, _, _, _, _ = env.step(actions)
    if env.agents or env.metrics != original["metrics"] or env.trace != original["events"]:
        raise AssertionError("Original episode does not replay exactly")
    original_metrics = env.metrics

    # Freeze the recorded actions. Override only the final acceptance, when no
    # later policy decisions remain that could respond to the intervention.
    counterfactual = RiceReserveEnv(policy.config, "advance", record_trace=True,
                                   check_invariants=True)
    counterfactual.reset(seed=scenario["seed"], options={"scenario": scenario})
    counterfactual_decisions = []
    for decision in decisions:
        actions = dict(decision["actions"])
        if decision["phase"] == phase:
            actions[country] = 0
        counterfactual_decisions.append({"phase": decision["phase"], "actions": actions})
        counterfactual.step(actions)
    counterfactual.assert_invariants()
    if counterfactual.agents:
        raise AssertionError("Counterfactual did not complete")

    root = Path(__file__).resolve().parents[1]
    result = {
        "scope": "Descriptive single-decision intervention; no retraining or policy selection",
        "training_seed": selected["training_seed"],
        "scenario": scenario,
        "episode_selection_rule": selected["selection_rule"],
        "configuration": asdict(policy.config),
        "intervention": {"country": country, "phase": phase,
                         "original_action": target[0]["actions"][country], "replacement_action": 0},
        "rationale": (
            "Decline both additional spot offers while preserving all advance promises "
            "and every other recorded action. The selected country's existing inventory "
            "and signed imports already cover its domestic demand in this episode. "
            "There are no later policy decisions; settlement uses the checked environment."
        ),
        "original_replayed_exactly_from_checkpoint": True,
        "other_recorded_actions_unchanged": True,
        "original_metrics": original_metrics,
        "counterfactual_metrics": counterfactual.metrics,
        "counterfactual_decisions": counterfactual_decisions,
        "counterfactual_events": counterfactual.trace,
        "source_sha256": {
            str(p.relative_to(root)): sha256(p)
            for p in (Path(__file__).resolve(), root / "rice_reserve/env.py",
                      root / "rice_reserve/learning.py")
        },
        "input_sha256": {str(episode_path): sha256(episode_path),
                         str(checkpoint): sha256(checkpoint)},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    print(f"Verified original policy replay and saved controlled decision check: {output}")
    print(f"Regional unmet: {original_metrics['regional_unmet']} -> "
          f"{counterfactual.metrics['regional_unmet']} kt")
    print(f"Regional loss: {original_metrics['regional_loss']} -> "
          f"{counterfactual.metrics['regional_loss']}")


if __name__ == "__main__":
    main()
