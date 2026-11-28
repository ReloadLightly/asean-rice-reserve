"""Certify the published experiment inputs and the E4 release files."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess


BASE = "db9b51b0ac6843e42f188b869d9f1ecab16453b0"
PROTOCOL = "5be580a"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_archive():
    # Compare actual working-tree contents to the E3 publication. New files are
    # allowed; the scientific README is the only pre-existing file E4 edits.
    old = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", "-z", BASE]).decode().split("\0")
    names = [name for name in old if name and name != "README.md"]
    changed = subprocess.check_output(["git", "diff", "--name-only", "-z", BASE, "--", *names])
    if changed:
        raise ValueError("Published file differs from E3: " + changed.decode().replace("\0", " "))
    protocol = subprocess.check_output(["git", "show", PROTOCOL + ":e4/PROTOCOL.md"])
    if protocol != Path("e4/PROTOCOL.md").read_bytes():
        raise ValueError("E4 protocol differs from the pretraining commit")
    return len(names)


def replay_endpoints(output):
    from e4.env import Scenario
    from e4.evaluate import play
    from e4.train import load_policy

    policies = {}
    for seed in range(5):
        streams = set()
        for regime in ("commercial", "standby"):
            path = output / f"training/{regime}/seed_{seed}/checkpoint.json"
            run = json.loads(path.with_name("run.json").read_text())
            assert sha(path) == run["checkpoint_sha256"]
            policy = load_policy(path)
            assert (policy.regime, policy.training_seed, policy.completed_episodes) == (regime, seed, 65536)
            for country, stages in (("PH", 4), ("VN", 3)):
                occupancy = policy.policies[country].occupancy()
                assert len(occupancy) == stages
                assert all(cell["sampled_decisions"] == 65536 for cell in occupancy.values())
            streams.add(run["scenario_stream_digest"])
            policies[regime, seed] = policy
        assert len(streams) == 1, "The two training regimes drew different exogenous paths"
    count = 0
    import csv
    # Case metadata identifies a checkpoint independently of the trace identifier.
    with (output / "cases.csv").open(newline="") as stream:
        cases = {r["trace_id"]: r for r in csv.DictReader(stream)}
    with gzip.open(output / "traces.jsonl.gz", "rt") as stream:
        for line in stream:
            expected = json.loads(line)
            case = cases.pop(expected["trace_id"])
            policy = policies[case["regime"], int(case["seed"])] if case["method"] == "learned" else None
            replay, _ = play(Scenario(**expected["scenario"]), case["regime"], int(case["extra_delay"]), policy)
            replay["trace_id"] = expected["trace_id"]
            assert json.loads(json.dumps(replay)) == expected, f"Policy replay differs: {expected['trace_id']}"
            count += 1
    assert not cases
    return count


def certify(output, figures):
    n = check_archive()
    verified = json.loads((output / "verification.json").read_text())
    if not verified["verified"]:
        raise ValueError("Shipment trace verification incomplete")
    training = sorted((output / "training").glob("*/seed_*/checkpoint.json"))
    if len(training) != 10:
        raise ValueError("Expected all ten trained government pairs")
    replays = replay_endpoints(output)
    sources = sorted(p for p in Path("e4").iterdir() if p.is_file())
    tests = sorted(Path("tests").glob("test_e4*.py"))
    certificates = [p for p in sorted(output.rglob("*")) if p.is_file() and p.name != "release.json"]
    info = dict(base_commit=BASE, protocol_commit=PROTOCOL,
                previously_published_files_checked=n, government_pairs=len(training),
                policy_and_rule_traces_replayed=replays,
                source_sha256={str(p):sha(p) for p in sources+tests},
                result_sha256={p.relative_to(output).as_posix():sha(p) for p in certificates},
                figure_sha256={f"e4_wait.{ext}":sha(figures/f"e4_wait.{ext}") for ext in ("png","svg","pdf")})
    (output / "release.json").write_text(json.dumps(info, indent=2)+"\n")
    print(f"Certified {len(certificates)} E4 result files and {n} previously published files.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("results/e4"))
    ap.add_argument("--figures", type=Path, default=Path("figures"))
    ap.add_argument("--archives-only", action="store_true")
    args = ap.parse_args()
    if args.archives_only:
        print(f"Checked {check_archive()} published files against E3.")
    else:
        certify(args.output, args.figures)
