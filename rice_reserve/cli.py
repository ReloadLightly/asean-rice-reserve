"""Command-line entry points; every computational path runs locally."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train all paired policy triples; checkpoint every25 updates")
    train_parser.add_argument("--output", type=Path, default=Path("results/main"))
    train_parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    train_parser.add_argument("--updates", type=int, default=400)
    train_parser.add_argument("--batch-size", type=int, default=128)
    train_parser.add_argument("--resume", action="store_true")
    evaluate = commands.add_parser("evaluate", help="Tune baselines on validation, then evaluate fixed held-out paths")
    evaluate.add_argument("--output", type=Path, default=Path("results/main"))
    evaluate.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    evaluate.add_argument("--eval-per-regime", type=int, default=512)
    evaluate.add_argument("--validation-per-regime", type=int, default=128)
    evaluate.add_argument("--expected-updates", type=int, default=400)
    evaluate.add_argument("--expected-batch-size", type=int, default=128)
    replay = commands.add_parser("replay", help="Load saved policies and inspect the selected matched season")
    replay.add_argument("--results", type=Path, default=Path("results/main"))
    replay.add_argument("--training-seed", type=int, default=None)
    replay.add_argument("--scenario-seed", type=int, default=None)
    replay.add_argument("--save", type=Path)
    plot = commands.add_parser("plot", help="Regenerate standalone paper figures")
    plot.add_argument("--results", type=Path, default=Path("results/main"))
    plot.add_argument("--output", type=Path, default=Path("figures"))
    verify = commands.add_parser("verify", help="Recompute saved results, source hashes, and selected-policy replay")
    verify.add_argument("--results", type=Path, default=Path("results/main"))
    args = parser.parse_args()
    if args.command == "train":
        from rice_reserve.learning import train
        for seed in args.seeds:
            for treatment in ("spot", "advance"):
                directory = args.output / treatment / f"seed_{seed}"
                train(treatment, seed, args.updates, args.batch_size, directory,
                      resume=args.resume and (directory / "checkpoint.pt").exists())
    elif args.command == "evaluate":
        from rice_reserve.experiment import evaluate_experiment
        evaluate_experiment(args.output, args.seeds, args.eval_per_regime, args.validation_per_regime,
                            args.expected_updates, args.expected_batch_size)
    elif args.command == "replay":
        from rice_reserve.experiment import rollout, write_json
        from rice_reserve.learning import load_policy
        selected = json.loads((args.results / "episode.json").read_text())
        seed = selected["training_seed"] if args.training_seed is None else args.training_seed
        scenario = selected["spot"]["scenario"]
        if args.scenario_seed is not None:
            scenarios = json.loads((args.results / "scenarios.json").read_text())["evaluation"]
            scenario = next(s for s in scenarios if s["seed"] == args.scenario_seed)
        traces = {}
        print(f"Training seed {seed}; scenario {scenario['seed']} ({scenario['regime']})")
        print(f"Harvest losses (kt): {scenario['losses']}; private forecasts: {scenario['forecasts']}")
        for treatment in ("spot", "advance"):
            policy = load_policy(args.results / treatment / f"seed_{seed}" / "checkpoint.pt")
            result = rollout(policy, scenario, treatment, policy.config, trace=True)
            traces[treatment] = result
            print(f"\n{treatment.upper()}")
            for event in result["events"]:
                details = {k: v for k, v in event.items() if k not in
                           ("metrics", "inventory", "reserved", "in_transit", "consumed")}
                print(json.dumps(details))
            for key in ("unmet_by_country", "domestic_cost_by_country", "loss_by_country", "regional_unmet"):
                print(f"{key}: {result['metrics'][key]}")
        if args.save:
            write_json(args.save, traces)
    elif args.command == "plot":
        from rice_reserve.figures import make_figures
        make_figures(args.results, args.output)
    elif args.command == "verify":
        from rice_reserve.verify import verify_results
        verify_results(args.results)


if __name__ == "__main__":
    main()
