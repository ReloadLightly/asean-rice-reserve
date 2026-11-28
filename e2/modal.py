"""Inspect the archived actors over the exact support along their modal trajectories."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from rice_reserve.env import Config, RiceReserveEnv
from rice_reserve.learning import load_policy

from .scenarios import enumerate_scenarios


@torch.inference_mode()
def modal_support(output: Path):
    scenarios = enumerate_scenarios()
    config = Config()
    countries = config.countries
    columns = ["treatment", "seed", "scenario", "weight", "actions", "regional_unmet"]
    columns += [metric + country for metric in ("unmet_", "loss_") for country in countries]
    sensitivity = []
    with (output / "modal_support.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        for treatment in ("spot", "advance"):
            for seed in range(5):
                policy = load_policy(Path("results/main") / treatment / f"seed_{seed}" / "checkpoint.pt")
                envs = [RiceReserveEnv(config, treatment, record_trace=False) for _ in scenarios]
                obs = [env.reset(options={"scenario": s})[0] for env, s in zip(envs, scenarios)]
                sequences = [[] for _ in scenarios]
                for stage in RiceReserveEnv.phases:
                    joint = [{} for _ in scenarios]
                    for agent in countries:
                        x = torch.from_numpy(np.stack([o[agent]["observation"] for o in obs]))
                        masks = np.stack([o[agent]["action_mask"] for o in obs])
                        dist = policy.models[agent].distribution(x, torch.from_numpy(masks))
                        probabilities = dist.probs.numpy().astype(float)
                        modes = dist.logits.argmax(dim=1).tolist()
                        groups = defaultdict(list)
                        for i, (action, mask) in enumerate(zip(modes, masks)):
                            joint[i][agent] = action
                            sequences[i].append(action)
                            groups[tuple(mask)].append(i)
                        for mask, indices in groups.items():
                            weights = np.array([scenarios[i]["weight"] for i in indices])
                            p = probabilities[indices]
                            average = np.average(p, axis=0, weights=weights)
                            tv = np.abs(p - average).sum(axis=1) / 2
                            sensitivity.append(dict(treatment=treatment, seed=seed, stage=stage, country=agent,
                                                    mask="".join(map(str, mask)), support_points=len(indices),
                                                    mass=weights.sum(), mean_tv=np.average(tv, weights=weights),
                                                    max_action_probability_range=np.ptp(p, axis=0).max()))
                    obs = [env.step(actions)[0] for env, actions in zip(envs, joint)]
                for scenario, env, actions in zip(scenarios, envs, sequences):
                    metrics = env.metrics
                    writer.writerow(dict(treatment=treatment, seed=seed, scenario=scenario["seed"],
                                         weight=scenario["weight"], actions=json.dumps(actions),
                                         regional_unmet=metrics["regional_unmet"],
                                         **dict(zip(columns[6:], [*metrics["unmet_by_country"],
                                                                 *metrics["loss_by_country"]]))))
    with (output / "modal_probability_response.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(sensitivity[0]))
        writer.writeheader()
        writer.writerows(sensitivity)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e2"))
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    modal_support(output)
