"""Replay the selected held-out comparison from the released government policies."""
import argparse
import json
from pathlib import Path

from e4.evaluate import REGIMES, play
from e4.env import Scenario
from e4.train import load_policy


def replay(output):
    episode = json.loads((output / "matched_episode.json").read_text())
    print(f"Held-out draw {episode['draw']} · seed {episode['seed']} · "
          f"{episode['extra_delay']} extra commercial days · {episode['selection']}")
    for regime in REGIMES:
        expected = episode[regime]
        path = output / "training" / regime / f"seed_{episode['seed']}" / "checkpoint.json"
        trace, _ = play(Scenario(**expected["scenario"]), regime, episode["extra_delay"], load_policy(path))
        trace["trace_id"] = expected["trace_id"]
        if json.loads(json.dumps(trace)) != expected:
            raise ValueError(f"Checkpoint replay differs from the published {regime} trace")
        print(f"\n{regime.upper()}    quantities in 5,000-tonne lots")
        for d in trace["decisions"]:
            obs = d["observation"]
            if d["actor"] == "VN":
                context = f"free {obs['free_lots']}, domestic claim {obs['claim_lots']}"
            else:
                arrivals = [(s["lots"], s["eta"]) for s in obs["pipeline"]]
                context = (f"stock {obs['stock_lots']}, warning {obs['warning']}, "
                           f"need {obs['requirement_lots']}, incoming (lots, day) {arrivals}")
            print(f"  day {d['day']:2d}  {d['stage']:<11}  {context}; "
                  f"listed {obs['listed_lots']}, signed {obs['signed_lots']}  ->  {d['action']}")
        print("  Shipment and stock events")
        for event in trace["events"]:
            if event["event"] in ("sale","dispatch","arrival"):
                print("   ", json.dumps(event, sort_keys=True))
        print("  National accounts")
        for k in ("ph_tonne_days", "ph_deadline_shortage_tonnes", "ph_purchase_cost",
                  "ph_loss", "vn_domestic_shortage_tonnes", "vn_net_proceeds", "vn_reward"):
            print(f"    {k:<29} {trace['metrics'][k]:,.0f}")
    print(f"\nBoth replays matched {output / 'matched_episode.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("results/e4"))
    replay(ap.parse_args().output)
