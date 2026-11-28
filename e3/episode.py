"""Replay a prescribed E1 season with only one acceptance decision replaced."""
import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from e2.scenarios import enumerate_scenarios
from rice_reserve.env import Config, RiceReserveEnv
from rice_reserve.experiment import rollout
from rice_reserve.learning import load_policy

COUNTRIES = Config().countries


@lru_cache(maxsize=10)
def archive(treatment, seed):
    return load_policy(Path("results/main") / treatment / f"seed_{seed}/checkpoint.pt")


def paired_replay(focal, lineup, treatment, scenario, learner):
    nonfocals = [i for i in range(3) if i != focal]
    seeds = dict(zip(nonfocals, map(int, lineup)))
    seeds[focal] = 0
    focal_name = COUNTRIES[focal]

    class Lineup:
        def __init__(self, replace):
            self.replace = replace
            self.stage = 0

        def actions(self, observations):
            choices = {seed: archive(treatment, seed).actions(observations) for seed in set(seeds.values())}
            joint = {country: choices[seeds[i]][country] for i, country in enumerate(COUNTRIES)}
            if self.replace and self.stage == 3:
                view = observations[focal_name]
                joint[focal_name] = int(learner.actions(view["observation"][None, :], view["action_mask"][None, :])[0])
            self.stage += 1
            return joint

    old = rollout(Lineup(False), scenario, treatment, trace=True)
    new = rollout(Lineup(True), scenario, treatment, trace=True)
    assert old["decisions"][:3] == new["decisions"][:3]
    left, right = old["decisions"][3], new["decisions"][3]
    assert left["observations"] == right["observations"]
    assert all(left["actions"][COUNTRIES[i]] == right["actions"][COUNTRIES[i]] for i in nonfocals)
    return dict(focal=focal_name, lineup=lineup, treatment=treatment, training_seed=0,
                archived=old, informed=new)


def make_episode(output):
    from e3.train import load_decision_policy

    def policy(focal):
        return load_decision_policy(output / "training" / "seed_0" / f"country_{focal}" / "checkpoint.pt")

    e1 = json.loads(Path("results/main/episode.json").read_text())["advance"]
    primary = paired_replay(0, "00", "advance", e1["scenario"], policy(0))
    if primary["archived"] != e1:
        raise ValueError("Archived replay differs from the published E1 episode")
    cases = [primary]
    old = primary["archived"]["decisions"][-1]["actions"]["Indonesia"]
    new = primary["informed"]["decisions"][-1]["actions"]["Indonesia"]
    if old == new:
        alternative = first_changed_season(output, policy)
        if alternative:
            cases.append(alternative)
    with (output / "observational_reference.csv").open() as source:
        optima = [r for r in csv.DictReader(source) if r["distribution"] == "natural" and r["optimal"] == "True"]
    for case in cases:
        trace = case["archived"]
        focal = case["focal"]
        final = trace["decisions"][-1]
        view = final["observations"][focal]
        signature = hashlib.sha256(np.array(view["observation"], dtype=np.float32).tobytes()).hexdigest()
        mask = "".join(map(str, view["action_mask"]))
        winners = sorted(int(r["action"]) for r in optima if
                         (r["focal_country"], r["lineup"], r["treatment"], r["observation_sha256"], r["mask"])
                         == (focal, case["lineup"], case["treatment"], signature, mask))
        if not winners:
            raise ValueError("No matched observable reference cell")
        case["reference_continuations"] = []
        for action in winners:
            env = RiceReserveEnv(treatment=case["treatment"], record_trace=False)
            env.reset(options={"scenario": trace["scenario"]})
            for step in trace["decisions"][:3]:
                env.step(step["actions"])
            joint = {**final["actions"], focal: action}
            env.step(joint)
            case["reference_continuations"].append(dict(weight=1/len(winners), actions=joint, metrics=env.metrics))
    (output / "matched_season.json").write_text(json.dumps(cases, indent=2) + "\n")
    return cases


def first_changed_season(output, policy):
    from e3.histories import build_panel
    for focal in range(3):
        learner = policy(focal)
        for lineup in ("00", "22", "02", "20", "33", "44"):
            for treatment in ("spot", "advance"):
                histories = build_panel(focal, lineup, treatment)
                # Full trace replay is needed only when the focal action changes.
                features = np.stack([h.observation for h in histories])
                masks = np.stack([h.mask for h in histories])
                for s, h, action in zip(enumerate_scenarios(), histories, learner.actions(features, masks)):
                    if action == h.archived_action:
                        continue
                    pair = paired_replay(focal, lineup, treatment, s, learner)
                    if pair["archived"]["metrics"]["unmet_by_country"] != pair["informed"]["metrics"]["unmet_by_country"]:
                        return pair
    return None


def print_episode(cases):
    """Show the one changed decision and all countries' resulting outcomes."""
    for index, case in enumerate(cases, start=1):
        focal = case["focal"]
        partners = [country for country in COUNTRIES if country != focal]

        def describe(action):
            accepted = [country for bit, country in enumerate(partners) if action & (1 << bit)]
            return f"{action} ({'accept ' + ' + '.join(accepted) if accepted else 'decline all'})"

        archived, informed = case["archived"], case["informed"]
        references = case["reference_continuations"]
        scenario = archived["scenario"]
        print(f"\nMatched season {index}: {focal}, {case['treatment']}, "
              f"partner lineup {case['lineup']}, learner seed {case['training_seed']}")
        print(f"Harvest losses (kt): {scenario['losses']}; warnings: {scenario['forecasts']}")
        for label, trace in (("Archived", archived), ("Informed", informed)):
            print(f"{label} final action: {describe(trace['decisions'][-1]['actions'][focal])}")
        print("Reference final action" + ("s" if len(references) > 1 else "") + ": "
              + "; ".join(describe(r["actions"][focal]) for r in references))
        if len(references) > 1:
            print("Reference outcomes average the tied optimal actions equally.")
        metrics = [archived["metrics"], informed["metrics"], {
            key: sum(r["weight"] * np.asarray(r["metrics"][key]) for r in references)
            for key in ("unmet_by_country", "loss_by_country", "regional_unmet")
        }]
        print("\nCountry           Archived             Informed             Reference")
        print("                  unmet kt / loss      unmet kt / loss      unmet kt / loss")
        for country, name in enumerate(COUNTRIES):
            cells = [f"{m['unmet_by_country'][country]:.3f} / {m['loss_by_country'][country]:.3f}"
                     for m in metrics]
            print(f"{name:<18}" + "".join(f"{cell:<21}" for cell in cells).rstrip())
        print(f"{'Regional unmet':<18}" + "".join(
            f"{m['regional_unmet']:.3f} kt".ljust(21) for m in metrics).rstrip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e3"))
    output = parser.parse_args().output
    print_episode(make_episode(output))
    print(f"\nFull replay: {output / 'matched_season.json'}")
