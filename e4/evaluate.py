"""Compare deployed government pairs and the inventory rule on paired held-out paths."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import random

from e4.env import Env, Scenario
from e4.report import REGIMES, summarize, write_csv
from e4.train import load_policy

DELAYS = (0, 7, 21, 42)
PANEL_SEED = 4102026
PRIMARY = "ph_tonne_days"
RATIOS = {"signed_given_offer": ("signed", "offered"), "called_given_signed": ("called", "signed")}


def stock_rule(obs):
    """Choose feasible lots using domestic stock, remaining claims and expected arrivals."""
    stage = obs["stage"]
    limit = max(obs["legal_actions"])
    if stage == "ph_sign":
        return int(obs["offer_lots"] > 0 and limit > 0)
    if stage.startswith("vn_"):
        retain = 2 if obs["day"] == 0 else obs["claim_lots"]
        target = obs["free_lots"] - retain
    elif stage == "ph_order0":
        expected = 3 if obs["warning"] else 2
        timely_signed = obs["signed_lots"] if 7 + 1 + obs["transit"] <= 21 else 0
        target = expected - obs["stock_lots"] - timely_signed
    else:
        handling = 1 if stage == "ph_call7" else 1 + obs["extra_delay"]
        eta = obs["day"] + handling + obs["transit"]
        incoming = sum(order["lots"] for order in obs["pipeline"] if order["eta"] <= eta)
        target = obs["remaining_need_lots"] - incoming
    return min(limit, max(0, target))


def held_out(draws):
    rng = random.Random(PANEL_SEED)
    panel, support, ids = [], {}, {}
    for draw in range(draws):
        scenario = Scenario.sample(rng)
        key = tuple(asdict(scenario).values())
        if key not in ids:
            scenario_id = f"s{len(ids):03d}"
            ids[key] = scenario_id
            support[scenario_id] = scenario
        scenario_id = ids[key]
        panel.append(dict(draw=draw, scenario_id=scenario_id, **asdict(scenario)))
    return panel, support


def play(scenario, regime, delay, policy):
    env = Env(regime=regime, extra_delay=delay, scenario=scenario, record_trace=True)
    decisions, coverage = [], []
    while not env.done:
        obs = env.observe()
        if policy is None:
            action = stock_rule(obs)
        else:
            diag = Counter()
            action = policy.action(env, diagnostics=diag)
            if len(env.legal_actions) > 1:
                source, = diag
                country = policy.policies[env.actor]
                if source == "exact":
                    counts = country.table[env.stage, env.state_key(), env.legal_actions]
                else:
                    counts = country.pooled.get((env.stage, env.legal_actions), {})
                sampled = int(counts.get(action, (0, 0))[0] > 0)
                coverage.append((env.actor, env.stage, source, sampled))
        decisions.append(dict(day=env.day, stage=env.stage, actor=env.actor,
                              observation=obs, action=action))
        env.step(action)
    metrics = dict(env.metrics)
    actions = {step["stage"]:step["action"] for step in decisions}
    metrics.update(offered=int(actions["vn_offer"] > 0), signed=int(metrics["vn_signed_tonnes"] > 0),
                   called=int(actions["ph_call7"] > 0),
                   ph_pre_order_tonnes=actions["ph_order0"] * env.config.lot_tonnes,
                   ph_post_order_tonnes=actions["ph_order7"] * env.config.lot_tonnes,
                   ph_pre_ordered=int(actions["ph_order0"] > 0),
                   ph_post_ordered=int(actions["ph_order7"] > 0),
                   vn_net_proceeds=metrics["vn_receipts"] - metrics["vn_export_cost"] - metrics["vn_storage_cost"])
    return dict(scenario=asdict(scenario), config=asdict(env.config), regime=regime,
                extra_delay=delay, decisions=decisions, events=env.trace, metrics=metrics,
                rewards=dict(env.rewards)), coverage


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(output, seeds, draws=1024, expected_episodes=65536):
    panel, support = held_out(draws)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "scenarios.csv", panel)
    frequency = Counter(row["scenario_id"] for row in panel)
    cases, coverage, illustration, checkpoint_hashes = [], Counter(), {}, {}
    trace_path = output / "traces.jsonl.gz"
    with trace_path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as traces:
        for method, seed in [("rule", -1), *(("learned", s) for s in seeds)]:
            for regime in REGIMES:
                policy = None
                if method == "learned":
                    path = output / "training" / regime / f"seed_{seed}" / "checkpoint.json"
                    checkpoint_hashes[str(path.relative_to(output))] = file_hash(path)
                    policy = load_policy(path)
                    run = json.loads(path.with_name("run.json").read_text())
                    if (policy.regime, policy.training_seed, policy.completed_episodes) != (regime, seed, expected_episodes):
                        raise ValueError(f"Unexpected policy identity or training budget: {path}")
                    if (run["checkpoint_sha256"] != checkpoint_hashes[str(path.relative_to(output))]
                            or any(file_hash(Path(p)) != h for p,h in run["source_sha256"].items())):
                        raise ValueError(f"Training source or checkpoint fingerprint differs: {path}")
                for delay in DELAYS:
                    for scenario_id, scenario in support.items():
                        trace, uses = play(scenario, regime, delay, policy)
                        trace_id = f"{method}-{seed}-{regime}-d{delay}-{scenario_id}"
                        trace["trace_id"] = trace_id
                        traces.write((json.dumps(trace, separators=(",", ":"))+"\n").encode())
                        metrics = trace["metrics"]
                        cases.append(dict(method=method, seed=seed, extra_delay=delay, regime=regime,
                                          scenario_id=scenario_id, multiplicity=frequency[scenario_id],
                                          trace_id=trace_id, **metrics))
                        for actor, stage, source, sampled in uses:
                            coverage[seed, regime, delay, actor, stage, source, sampled] += frequency[scenario_id]
                        if method == "learned" and seed == 0 and delay == 21:
                            illustration[scenario_id, regime] = trace
    write_csv(output / "cases.csv", cases)
    write_csv(output / "coverage.csv", (dict(seed=k[0], regime=k[1], extra_delay=k[2], actor=k[3],
              stage=k[4], source=k[5], chosen_action_sampled=k[6], nonforced_decisions=count)
              for k, count in sorted(coverage.items())))
    summarize(output, cases, tuple(metrics), RATIOS)
    matched = None
    for rank, selection in enumerate(("first positive call with different wait", "first positive call", "first draw")):
        for row in panel:
            pair = {r:illustration[row["scenario_id"], r] for r in REGIMES}
            m = pair["standby"]["metrics"]
            if rank < 2 and not m["called"]:
                continue
            if rank == 0 and m[PRIMARY] == pair["commercial"]["metrics"][PRIMARY]:
                continue
            matched = dict(draw=row["draw"], scenario_id=row["scenario_id"], extra_delay=21, seed=0,
                           selection=selection, **pair)
            break
        if matched is not None:
            break
    (output / "matched_episode.json").write_text(json.dumps(matched, indent=2)+"\n")
    manifest = dict(protocol="5be580a", panel_seed=PANEL_SEED, n_draws=draws,
                    unique_scenarios=len(support), paired_traces=len(cases), seeds=seeds,
                    episodes_per_pair=expected_episodes,
                    source_sha256={p:file_hash(Path(p)) for p in ("e4/PROTOCOL.md","e4/env.py",
                                   "e4/train.py","e4/evaluate.py","e4/report.py")},
                    checkpoint_sha256=checkpoint_hashes, trace_sha256=file_hash(trace_path))
    (output / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"Paired {draws} held-out draws across {len(cases)} policy and unique scenario traces.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("results/e4"))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--draws", type=int, default=1024)
    ap.add_argument("--expected-episodes", type=int, default=65536,
                    help="Override the endpoint gate only for a separate engineering run")
    args = ap.parse_args()
    evaluate(args.output, args.seeds, args.draws, args.expected_episodes)
