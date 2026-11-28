"""Check published inputs before running a new single-country experiment."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files(directory, expected):
    for name, signature in expected.items():
        path = directory / name
        if sha(path) != signature:
            raise ValueError(f"Archived file differs from its published hash: {path}")
    return len(expected)


def check_archives(output):
    e1, e2 = Path("results/main"), Path("results/e2")
    certificates = {}
    for name, path in [("E1", e1 / "verification.json"), ("E2", e2 / "audit.json")]:
        certificates[name] = sha(path)
    expected_certificates = {
        "E1": "e58de3dcf21b4a34f04b64f041c0ccd3cecff9be360eb4685b2877d6f1c44a6a",
        "E2": "fcabb83d219f261f392f086f01dbb4611c28e427ba36f22e58491539ec49228b",
    }
    if certificates != expected_certificates:
        raise ValueError("E1 or E2 certificate differs from the published version at 4689208")
    e1_data = json.loads((e1 / "verification.json").read_text())
    e2_data = json.loads((e2 / "audit.json").read_text())
    manifest = json.loads((e2 / "run_manifest.json").read_text())
    counts = {"e1_results": verify_files(e1, e1_data["artifact_sha256"]),
              "e1_sources": verify_files(Path("."), e1_data["source_hashes"]),
              "e2_sources": verify_files(Path("."), e2_data["source_hashes"]),
              "e2_figure_formats": verify_files(Path("figures"), e2_data["figure_hashes"]),
              "e2_top_level_results": verify_files(e2, e2_data["result_hashes"]),
              "e2_comparison_files_including_controls": verify_files(e2, manifest["outputs_sha256"])}
    record = {"base_commit": "4689208cb48faac5131d9726715d6ac981e9be08",
              "certificate_sha256": certificates, "verified_counts": counts}
    output.mkdir(parents=True, exist_ok=True)
    (output / "archived_inputs.json").write_text(json.dumps(record, indent=2) + "\n")
    print("Published E1 and E2 source and result hashes match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e3"))
    check_archives(parser.parse_args().output)
