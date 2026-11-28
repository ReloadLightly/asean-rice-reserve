"""Run the frozen E1 verifier on a disposable copy, preserving its certificate."""
import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from rice_reserve.verify import verify_results


def check_e1(output: Path):
    source = Path("results/main")
    original = (source / "verification.json").read_bytes()
    certificate_hash = hashlib.sha256(original).hexdigest()
    if certificate_hash != "e58de3dcf21b4a34f04b64f041c0ccd3cecff9be360eb4685b2877d6f1c44a6a":
        raise ValueError("E1 certificate differs from the version at 5dac1c0")
    published = json.loads(original)
    with tempfile.TemporaryDirectory(prefix="rice-e1-") as temp:
        copy = Path(temp) / "main"
        shutil.copytree(source, copy)
        certificate = verify_results(copy)
        if certificate["artifact_sha256"] != published["artifact_sha256"]:
            raise ValueError("E1 files differ from the published verification hashes")
        with (copy / "evaluation.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["algorithm"] == "ppo"]
    policies = []
    means = {}
    for treatment, expected in [("spot", 10.64140625), ("advance", 11.540625)]:
        for seed in range(5):
            group = [r for r in rows if r["treatment"] == treatment and int(r["training_seed"]) == seed]
            actions = {r["actions"] for r in group}
            if len(group) != 1024 or len(actions) != 1:
                raise ValueError("Published trajectory count differs")
            policies.append(dict(treatment=treatment, seed=seed, episodes=len(group),
                                 distinct_sequences=len(actions), actions=json.loads(actions.pop()),
                                 unmet_kt=np.mean([float(r["regional_unmet"]) for r in group])))
        means[treatment] = np.mean([p["unmet_kt"] for p in policies if p["treatment"] == treatment])
        if means[treatment] != expected:
            raise ValueError("Published regional shortage differs")
    record = dict(published_commit="5dac1c0f75e11baa3efddee0c436de9fa2079c77",
                  published_certificate_sha256=certificate_hash,
                  held_out_records=certificate["evaluation_records_recomputed"],
                  original_artifacts_matching=len(published["artifact_sha256"]),
                  mean_unmet_kt=means, policies=policies)
    (output / "e1_replication.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e2"))
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    check_e1(output)
