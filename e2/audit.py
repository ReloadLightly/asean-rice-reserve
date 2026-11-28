"""Check E2 artifacts against original E1 inputs and independent calculations."""
import argparse
import csv
import hashlib
import json
import platform
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.stats import t


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def check_reference_tables(output, blocks):
    total_cells = 0
    for treatment in ("spot", "advance"):
        for seed in range(5):
            fingerprint = digest(Path("results/main") / treatment / f"seed_{seed}/checkpoint.pt")
            for block in range(blocks):
                path = output / "controls" / f"{treatment}_seed_{seed}_block_{block:03d}.json"
                payload = json.loads(path.read_text())
                meta = payload["metadata"]
                assert meta["checkpoint_sha256"] == fingerprint
                assert (meta["treatment"], meta["training_seed"], meta["block"]) == (treatment, seed, block)
                for stage, tables in enumerate(payload["table"]):
                    for country, cells in enumerate(tables):
                        total = np.zeros(5)
                        count = 0
                        for mask, cell in cells.items():
                            visits = cell["count"]
                            assert visits > 0 and cell["weight"] == visits
                            p = np.array(cell["probabilities"])
                            legal = (int(mask) & (1 << np.arange(5))) != 0
                            assert legal[0] and (p >= 0).all() and (p[~legal] == 0).all()
                            np.testing.assert_allclose(p.sum(), 1, atol=1e-12, rtol=0)
                            total += visits * p
                            count += visits
                        assert count == 8192
                        np.testing.assert_allclose(total/count, payload["stage_means"][stage][country],
                                                   rtol=0, atol=2e-12)
                        total_cells += len(cells)
    return total_cells


def original_mode_means(output):
    rows = read_csv(output / "modal_support.csv")
    panels = defaultdict(list)
    for row in rows:
        panels[row["treatment"], int(row["seed"])].append(row)
    assert len(panels) == 10
    results = {}
    for key, panel in panels.items():
        assert {int(r["scenario"]) for r in panel} == set(range(208)) and len(panel) == 208
        assert len({r["actions"] for r in panel}) == 1
        weights = np.array([float(r["weight"]) for r in panel])
        np.testing.assert_allclose(weights.sum(), 1, rtol=0, atol=1e-15)
        for field in panel[0]:
            if field.startswith(("loss_", "unmet_")) or field == "regional_unmet":
                results[(*key, field)] = np.dot(weights, [float(r[field]) for r in panel])
    return results


def check_comparison(output, blocks):
    panels = defaultdict(dict)
    for r in read_csv(output / "block_metrics.csv"):
        panels[r["treatment"], int(r["training_seed"]), r["variant"]][int(r["block"])] = r
    assert len(panels) == 30 and all(set(p) == set(range(blocks)) for p in panels.values())
    originals = original_mode_means(output)
    for (treatment, seed, metric), mean in originals.items():
        estimate = float(panels[treatment, seed, "argmax"][0][metric])
        np.testing.assert_allclose(estimate, mean, rtol=0, atol=1e-11)
    with np.load(output / "atom_means.npz", allow_pickle=False) as store:
        metrics = list(store["metric_names"])
        means = np.einsum("stvnm,n->stvm", store["means"], store["weights"])
        for (treatment, seed, variant), panel in panels.items():
            realised = np.array([[float(row[m]) for m in metrics] for row in panel.values()])
            expected = means[list(store["training_seeds"]).index(seed), list(store["treatments"]).index(treatment),
                             list(store["variants"]).index(variant)]
            np.testing.assert_allclose(expected, realised.mean(axis=0), rtol=0, atol=1e-10)
            demand = [metrics.index("unmet_" + country) for country in ("Indonesia", "Philippines", "Thailand")]
            np.testing.assert_allclose(realised[:, metrics.index("regional_unmet")], realised[:, demand].sum(1),
                                       rtol=0, atol=1e-10)
    all_differences = {}
    for r in read_csv(output / "checkpoint_contrasts.csv"):
        left, right = r["contrast"].split("_minus_")
        treatment, seed, metric = r["treatment"], int(r["training_seed"]), r["metric"]
        delta = np.array([float(panels[treatment, seed, left][b][metric]) -
                          float(panels[treatment, seed, right][b][metric]) for b in range(blocks)])
        se = delta.std(ddof=1) / np.sqrt(blocks)
        np.testing.assert_allclose([delta.mean(), se, t.ppf(.975, blocks-1)*se],
                                   [float(r[k]) for k in ("mean", "mc_se", "mc95_halfwidth")], atol=1e-11, rtol=0)
        if r["contrast"] == "learned_minus_blind":
            all_differences[treatment, metric, seed] = delta
    for r in read_csv(output / "seed_summary.csv"):
        if r["quantity"] != "learned_minus_blind":
            continue
        deltas = np.array([all_differences[r["treatment"], r["metric"], seed] for seed in range(5)])
        by_seed = deltas.mean(1)
        sd = by_seed.std(ddof=1)
        mc = deltas.mean(0).std(ddof=1) / np.sqrt(blocks)
        expected = [by_seed.mean(), sd, by_seed.mean()-t.ppf(.975, 4)*sd/np.sqrt(5), mc]
        np.testing.assert_allclose(expected, [float(r[k]) for k in ("mean", "training_seed_sd", "seed_t95_low",
                                                                   "fixed_checkpoints_mc_se")], rtol=0, atol=1e-11)
    return all_differences


def audit(output, figures):
    manifest = json.loads((output / "run_manifest.json").read_text())
    blocks = manifest["completed_blocks"]
    assert blocks in (16, 32, 64, 128) and manifest["settings"]["mode"] == "protocol"
    for name, sha in manifest["settings"]["source_sha256"].items():
        assert digest(Path(name)) == sha, name
    for name, sha in manifest["outputs_sha256"].items():
        assert digest(output / name) == sha, name
    differences = check_comparison(output, blocks)
    for look in manifest["precision_looks"]:
        n = look["blocks"]
        widths = [t.ppf(.975, n-1)*x[:n].std(ddof=1)/np.sqrt(n)
                  for (_, metric, _), x in differences.items() if metric == "regional_unmet"]
        np.testing.assert_allclose(max(widths), look["maximum_halfwidth_kt"], atol=1e-12, rtol=0)
        assert look["all_targets_reached"] == (max(widths) <= .002)
        assert n == blocks or not look["all_targets_reached"]
    assert manifest["precision_looks"][-1]["blocks"] == blocks
    assert manifest["status"] == ("precision_reached" if max(widths) <= .002 else "cap_reached")
    assert max(widths) <= .002 or blocks == 128
    reference_cells = check_reference_tables(output, blocks)
    e1 = json.loads((output / "e1_replication.json").read_text())
    assert e1["mean_unmet_kt"] == {"spot": 10.64140625, "advance": 11.540625}
    assert e1["held_out_records"] == 14336 and e1["original_artifacts_matching"] == 42
    assert digest(Path("results/main/verification.json")) == e1["published_certificate_sha256"]
    for name, sha in json.loads(Path("results/main/verification.json").read_text())["artifact_sha256"].items():
        assert digest(Path("results/main") / name) == sha
    for name in ("decision.json", "decision.csv", "exact_spot.csv"):
        assert (output / name).stat().st_size > 0
    learned_spot = {int(r["training_seed"]): float(r["mean"]) for r in read_csv(output / "checkpoint_summary.csv")
                    if (r["metric"], r["treatment"], r["variant"]) == ("regional_unmet", "spot", "learned")}
    exact = read_csv(output / "exact_spot.csv")
    assert len(exact) == 5 and all(int(r["scenario_atoms"]) == 208 and
                                   float(r["maximum_probability_mass_error"]) < 1e-10 for r in exact)
    spot_residuals = {r["training_seed"]: learned_spot[int(r["training_seed"])]-float(r["regional_unmet"])
                      for r in exact}
    record = dict(protocol_commit="b43440b", e1_commit=e1["published_commit"], blocks=blocks,
                  python=platform.python_version(), platform=platform.platform(),
                  packages={name: version(name) for name in ("torch", "numpy", "scipy", "pettingzoo",
                                                            "gymnasium", "matplotlib", "pytest")},
                  exact_modal_episodes_checked=2080, verified_reference_cells=reference_cells,
                  spot_sampled_minus_exact_kt=spot_residuals,
                  comparison_manifest_sha256=digest(output / "run_manifest.json"),
                  source_hashes={str(p): digest(p) for p in sorted(Path("e2").glob("*"))
                                 if p.is_file() and p.suffix in (".py", ".md", ".sh")},
                  figure_hashes={p.name: digest(p) for p in [figures / f"e2_decision.{ext}"
                                                             for ext in ("pdf", "svg", "png")]},
                  result_hashes={p.name: digest(p) for p in sorted(output.iterdir())
                                 if p.is_file() and p.name != "audit.json"})
    (output / "audit.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Checked E2 tables, {reference_cells:,} fitted reference cells, and 2,080 E1 modal episodes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e2"))
    parser.add_argument("--figure-output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    audit(args.output, args.figure_output)
