"""Independently revalue all final decisions with the E2 vector engine."""
import argparse
import copy
import csv
import json
import platform
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from e2.engine import CheckpointPolicy, VectorEnv
from e2.scenarios import enumerate_scenarios
from e3.archive import check_archives, sha, verify_files
from e3.train import load_decision_policy, read_checkpoint
from rice_reserve.env import Config

COUNTRIES = Config().countries
PAIRS = ("00", "22", "02", "20", "33", "44")


def check_panel(focal, pair, treatment, archives, learners, atoms, reports, pooled):
    actor_seeds = list(map(int, pair))
    actor_seeds.insert(focal, 0)
    env = VectorEnv(Config(), treatment, atoms)
    for stage in range(4):
        obs, masks = env.observations(), env.masks()
        acts = np.column_stack([archives[treatment, seed].country_probabilities(
            i, stage, obs[:, i], masks[:, i]).argmax(axis=1) for i, seed in enumerate(actor_seeds)])
        if stage < 3:
            env.step(acts)
    x, mask = obs[:, focal], masks[:, focal]
    covered = (env.inventory[:, focal]+env.commitments.sum(1)[:, focal]-
               env.commitments.sum(2)[:, focal]) >= env.config.demand[focal]
    # Each branch is an actual simultaneous settlement. The other two choices
    # are identical in all branches even if the focal buyer changes its mind.
    quantities = ["regional_unmet", *["unmet_"+c for c in COUNTRIES], *["loss_"+c for c in COUNTRIES]]
    values = np.zeros((len(atoms), 5, len(quantities)))
    for action in range(4):
        joint = acts.copy()
        joint[:, focal] = np.where(mask[:, action], action, 0)
        metrics = copy.deepcopy(env).step(joint)
        values[:, action] = np.column_stack((metrics["regional_unmet"], metrics["unmet_by_country"],
                                             metrics["loss_by_country"]))
    weights = np.array([s["weight"] for s in atoms])
    nonforced = mask.sum(axis=1)>1
    groups = defaultdict(list)
    for row, (view, legal) in enumerate(zip(x, mask)):
        groups[view.tobytes(), legal.tobytes()].append(row)
    controllers = {("archived", -1): acts[:, focal]}
    for (seed, kind), learner in learners.items():
        controllers[kind, seed] = learner.actions(x, mask)
    checked = 0
    for dist in ("natural", "challenge"):
        w = weights.copy()
        if dist == "challenge":
            w[~nonforced] = 0
            if not w[covered].sum() or not w[~covered].sum():
                assert not any(k[:4] == (focal, pair, treatment, dist) for k in reports)
                continue
            for stratum in (covered, ~covered):
                w[stratum] *= .5 / w[stratum].sum()
        own_idx = 4+focal
        oracle = np.zeros((len(atoms), 5))
        consequential = np.zeros(len(atoms), dtype=bool)
        for indices in groups.values():
            mass = w[indices].sum()
            if not mass:
                continue
            legal = np.flatnonzero(mask[indices[0]])
            loss = np.average(values[indices, :, own_idx], weights=w[indices], axis=0)[legal]
            best = legal[loss <= loss.min()+1e-9]
            oracle[np.ix_(indices, best)] = 1/len(best)
            consequential[indices] = loss.max()-loss.min()>1e-9
            if dist == "natural":
                # Four equally likely contexts per exposure class. Pool identical
                # views across contexts before minimizing for a *shared* policy.
                exposure = ("familiar" if pair in PAIRS[:2] else
                            "recombined" if pair in PAIRS[2:4] else "held_out")
                group = (x[indices[0]].tobytes(), tuple(legal))
                cells = pooled[(focal, exposure)]
                if group not in cells:
                    cells[group] = [np.zeros(len(legal)), 0.]
                cells[group][0] += (mass/4)*loss
                cells[group][1] += (mass/4)*loss.min()
        oracle_values = np.einsum("n,na,naq->q", w, oracle, values)
        for method, chosen in [*controllers.items(), (("reference",-1), None)]:
            r = reports[(focal, pair, treatment, dist) + method]
            result = oracle_values if chosen is None else w @ values[np.arange(len(atoms)), chosen]
            np.testing.assert_allclose(result, [float(r[q]) for q in quantities], rtol=0, atol=1e-10)
            np.testing.assert_allclose(
                [result[own_idx]-oracle_values[own_idx], w[nonforced].sum(), w[consequential].sum()],
                [float(r[k]) for k in ("conditional_regret", "nonforced_frequency", "consequential_frequency")],
                rtol=0, atol=1e-10)
            checked += 1
    return checked


def verify(output, figures):
    check_archives(output)
    manifest = json.loads((output / "evaluation_manifest.json").read_text())
    assert manifest["training_seeds"] == list(range(5)) and manifest["panels"] == 36
    verify_files(output, manifest["outputs_sha256"])
    verify_files(Path("."), manifest["source_hashes"])
    verify_files(Path("."), manifest["archived_checkpoint_hashes"])
    # Resolve the evaluated checkpoints relative to this run so a caller can
    # audit a copy of the results held in a different directory.
    checkpoints = {
        Path(*Path(saved_path).parts[-3:]): signature
        for saved_path, signature in manifest["training_checkpoint_hashes"].items()
    }
    assert len(checkpoints) == 15
    verify_files(output / "training", checkpoints)
    atoms = enumerate_scenarios()
    with (output / "evaluation.csv").open() as source:
        rows = [r for r in csv.DictReader(source) if r["regime"]=="all"]
    reports = {(int(r["focal"]), r["lineup"], r["treatment"], r["distribution"], r["controller"],
                int(r["training_seed"])): r for r in rows}
    archives = {(t,s): CheckpointPolicy(f"results/main/{t}/seed_{s}/checkpoint.pt")
                for t in ("spot","advance") for s in (0,2,3,4)}
    checked = 0
    pooled = defaultdict(dict)
    for focal in range(3):
        learners = {}
        for seed in range(5):
            path = output / f"training/seed_{seed}/country_{focal}/checkpoint.pt"
            state = read_checkpoint(path)
            assert state["interactions_per_variant"] == state["mask_counts"].sum().item() == 65536
            assert (state["focal"], state["training_seed"], state["completed_updates"]) == (focal, seed, 512)
            assert state["initial_parameter_sha256"] != state["final_parameter_sha256"]
            assert len(state["history"]) == 512
            assert all(entry["step"].item() == 2048 for entry in state["optimizer_state"]["state"].values())
            for filename, signature in state["source_sha256"].items():
                assert sha(Path(filename)) == signature
            for kind in ("informed", "mask_only"):
                learners[seed, kind] = load_decision_policy(path, kind)
        for pair in PAIRS:
            for treatment in ("spot","advance"):
                checked += check_panel(focal,pair,treatment,archives,learners,atoms,reports,pooled)
    assert checked == len(reports) == len(rows)
    with (output / "shared_reference.csv").open("w", newline="") as out:
        table = csv.writer(out)
        table.writerow(["country","exposure","observation_groups","shared_minimum_loss",
                        "mean_context_minimum_loss","cost_of_hidden_context"])
        for (focal, exposure), groups in pooled.items():
            common = sum(q.min() for q, _ in groups.values())
            context = sum(v for _, v in groups.values())
            assert common >= context-1e-10
            table.writerow([COUNTRIES[focal],exposure,len(groups),common,context,common-context])
    images = [figures / ("e3_regret." + ext) for ext in ("png", "svg", "pdf")]
    record = dict(verified=True, prior_commit="4689208cb48faac5131d9726715d6ac981e9be08",
                  protocol_commit="d9b033d", original_histories=36*len(atoms), paired_training_runs=15,
                  independent_population_rows_checked=checked,
                  python=platform.python_version(), packages={s:version(s) for s in ("torch","numpy","scipy","pettingzoo")},
                  source_hashes={str(p):sha(p) for p in sorted(Path("e3").iterdir()) if p.is_file()},
                  artifact_hashes={str(p.relative_to(output)):sha(p) for p in sorted(output.rglob("*"))
                                   if p.is_file() and p.name!="audit.json"},
                  figure_hashes={p.name:sha(p) for p in images})
    (output / "audit.json").write_text(json.dumps(record,indent=2)+"\n")
    print(f"Independent vector replay matched {checked} population rows for 36 frozen contexts.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("results/e3"))
    parser.add_argument("--figures",type=Path,default=Path("figures"))
    args=parser.parse_args()
    verify(args.output,args.figures)
