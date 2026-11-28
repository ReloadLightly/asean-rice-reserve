"""Independent national Monte Carlo control from sampled E4 seasons.

Each actor sees only its own compact observable state and legal actions. After
one complete season it updates its actually chosen actions at each distinct
stage with its own terminal national reward. There is no rollout oracle,
counterfactual feedback, shared value function, or regional reward.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import io
import json
from pathlib import Path
import platform
import random
import time


COUNTRIES = ("PH", "VN")
REGIMES = ("commercial", "standby")
DELAYS = (0, 7, 21, 42)


@dataclass(frozen=True)
class Settings:
    planned_episodes: int = 65_536
    epsilon_initial: float = 1.0
    epsilon_final: float = .1
    anneal_fraction: float = .75
    checkpoint_interval: int = 8_192


def exploration_epsilon(episode: int, settings: Settings = Settings()) -> float:
    """First 49,152 episodes include both endpoints; all later ones use .1."""
    if episode < 0:
        raise ValueError("Episode index must be nonnegative")
    last = max(int(settings.planned_episodes * settings.anneal_fraction) - 1, 1)
    fraction = min(episode / last, 1.0)
    return settings.epsilon_initial + fraction * (settings.epsilon_final - settings.epsilon_initial)


def rng_seed(training_seed: int, stream: str, regime: str | None = None) -> int:
    """Stable SHA256 seeds; the scenario stream deliberately omits regime."""
    entropy = [20261128, 4, stream, training_seed]
    if stream != "scenario":
        entropy.append(regime)
    payload = json.dumps(entropy, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest(), "big")


def _freeze(value):
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(x) for x in value)
    if isinstance(value, dict):
        return tuple((k, _freeze(v)) for k, v in sorted(value.items()))
    return value


def _legal(actions):
    legal = tuple(sorted(actions))
    if not legal or len(legal) != len(set(legal)):
        raise ValueError("Legal actions must be a nonempty set of distinct codes")
    return legal


def _greedy(stats, legal, observed_only=False):
    choices = [a for a in legal if not observed_only or stats.get(a, (0, 0.0))[0] > 0]
    if not choices:
        return legal[0]
    # max keeps the first (lowest-code) action on exactly equal means.
    return max(choices, key=lambda a: stats[a][1] / stats[a][0]
               if a in stats and stats[a][0] else 0.0)


class CountryPolicy:
    """Sample sums/counts, independently owned by one national decision maker."""

    def __init__(self, country):
        if country not in COUNTRIES:
            raise ValueError(country)
        self.country = country
        self.table = {}
        self.pooled = {}

    def action(self, stage, state_key, legal_actions, *, rng=None, epsilon=0.0,
               training=False, diagnostics=None):
        legal = _legal(legal_actions)
        key = (stage, _freeze(state_key), legal)
        if not 0 <= epsilon <= 1 or (epsilon and rng is None):
            raise ValueError("Exploration needs a valid epsilon and action RNG")
        if rng is not None and rng.random() < epsilon:
            return rng.choice(legal)
        if key in self.table:
            source, action = "exact", _greedy(self.table[key], legal)
        elif training:
            source, action = "initial", legal[0]
        else:
            stats = self.pooled.get((stage, legal), {})
            if any(count > 0 for count, _ in stats.values()):
                source, action = "pooled", _greedy(stats, legal, observed_only=True)
            else:
                source, action = "lowest", legal[0]
        if diagnostics is not None:
            diagnostics[source] = diagnostics.get(source, 0) + 1
        return action

    def update(self, stage, state_key, legal_actions, action, reward):
        """One chosen action receives one raw national terminal return."""
        legal = _legal(legal_actions)
        if action not in legal:
            raise ValueError("Cannot update an illegal action")
        key = (stage, _freeze(state_key), legal)
        for stats in (self.table.setdefault(key, {}), self.pooled.setdefault((stage, legal), {})):
            count, total = stats.get(action, (0, 0.0))
            stats[action] = (count + 1, total + float(reward))

    def to_dict(self):
        return {
            "country": self.country,
            "table": [[stage, state, legal, [[a, n, total] for a, (n, total) in sorted(stats.items())]]
                      for (stage, state, legal), stats in self.table.items()],
            "pooled": [[stage, legal, [[a, n, total] for a, (n, total) in sorted(stats.items())]]
                       for (stage, legal), stats in self.pooled.items()],
        }

    @classmethod
    def from_dict(cls, payload):
        policy = cls(payload["country"])
        for stage, state, legal, rows in payload["table"]:
            policy.table[(stage, _freeze(state), tuple(legal))] = {a: (n, total) for a, n, total in rows}
        for stage, legal, rows in payload["pooled"]:
            policy.pooled[(stage, tuple(legal))] = {a: (n, total) for a, n, total in rows}
        return policy

    def occupancy(self):
        stages = {}
        for (stage, _state, legal), stats in self.table.items():
            row = stages.setdefault(stage, {"observed_states": 0, "legal_state_actions": 0,
                                            "sampled_state_actions": 0, "sampled_decisions": 0})
            row["observed_states"] += 1
            row["legal_state_actions"] += len(legal)
            row["sampled_state_actions"] += len(stats)
            row["sampled_decisions"] += sum(n for n, _ in stats.values())
        return stages


class JointPolicy:
    """Convenience container; each country consults only its own value table."""

    def __init__(self, policies, regime, training_seed, completed_episodes):
        self.policies = policies
        self.regime = regime
        self.training_seed = training_seed
        self.completed_episodes = completed_episodes

    def action(self, env, diagnostics=None):
        return self.policies[env.actor].action(env.stage, env.state_key(), env.legal_actions,
                                               diagnostics=diagnostics)


def read_checkpoint(path):
    return json.loads(Path(path).read_text())


def load_policy(path):
    payload = read_checkpoint(path)
    if payload["format_version"] != 1:
        raise ValueError("Unsupported E4 checkpoint version")
    policies = {country: CountryPolicy.from_dict(data) for country, data in payload["policies"].items()}
    return JointPolicy(policies, payload["regime"], payload["training_seed"], payload["completed_episodes"])


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("e4/train.py", "e4/env.py", "e4/PROTOCOL.md")}


def _write_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def checkpoint_path(output, regime, seed):
    return Path(output) / "training" / regime / f"seed_{seed}" / "checkpoint.json"


def train(regime, seed, output=Path("results/e4"), episodes=65_536, resume=False,
          settings=Settings()):
    """Train to a total cursor, preserving the fixed full-budget schedule.

    The scenario RNG is shared by seed across regimes. Each government has its
    own exploration RNG. Resume restores these exact states, sample sums/counts,
    and partially accumulated fixed-interval reward curves.
    """
    from e4.env import Env, Scenario

    if regime not in REGIMES or seed < 0 or not 0 <= episodes <= settings.planned_episodes:
        raise ValueError("Invalid regime, seed, or episode target")
    if settings.checkpoint_interval <= 0 or not 0 < settings.anneal_fraction <= 1:
        raise ValueError("Invalid checkpoint interval or annealing fraction")
    path = checkpoint_path(output, regime, seed)
    if path.exists() and not resume:
        raise FileExistsError(f"{path} exists; use --resume or another output directory")
    if resume and not path.exists():
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    policies = {country: CountryPolicy(country) for country in COUNTRIES}
    scenario_rng = random.Random(rng_seed(seed, "scenario"))
    action_rngs = {country: random.Random(rng_seed(seed, country, regime)) for country in COUNTRIES}
    sources = source_hashes()
    initial, previous_seconds = 0, 0.0
    history = []
    pending = {"episodes": 0, "PH_reward_sum": 0.0, "VN_reward_sum": 0.0}
    delays = {str(delay): 0 for delay in DELAYS}
    scenario_digest = "0" * 64
    if resume:
        payload = read_checkpoint(path)
        for name, value in {"regime": regime, "training_seed": seed, "settings": asdict(settings),
                            "source_sha256": sources}.items():
            if payload[name] != value:
                raise ValueError(f"Resume {name} differs from the saved run")
        initial = payload["completed_episodes"]
        if initial > episodes:
            raise ValueError("Cannot resume to an earlier episode")
        policies = {country: CountryPolicy.from_dict(data) for country, data in payload["policies"].items()}
        scenario_rng.setstate(_freeze(payload["random_states"]["scenario"]))
        for country in COUNTRIES:
            action_rngs[country].setstate(_freeze(payload["random_states"][country]))
        history, pending = payload["history"], payload["pending_reward_block"]
        delays, scenario_digest = payload["delay_counts"], payload["scenario_stream_digest"]
        previous_seconds = payload["elapsed_seconds"]
        if initial == episodes:
            return path
    start = time.perf_counter()

    def save(completed):
        payload = {
            "format_version": 1, "regime": regime, "training_seed": seed,
            "settings": asdict(settings), "completed_episodes": completed,
            "policies": {country: policy.to_dict() for country, policy in policies.items()},
            "random_states": {"scenario": scenario_rng.getstate(),
                              **{country: rng.getstate() for country, rng in action_rngs.items()}},
            "history": history, "pending_reward_block": pending, "delay_counts": delays,
            "scenario_stream_digest": scenario_digest, "source_sha256": sources,
            "elapsed_seconds": previous_seconds + time.perf_counter() - start,
            "python_version": platform.python_version(),
            "algorithm": "independent on-policy every-stage Monte Carlo sample means of raw own terminal reward",
            "seed_scheme": "SHA256 compact JSON [20261128,4,stream,seed]; PH/VN action streams append regime",
            "observation_keys": "env.state_key derived from own observable view, plus stage and exact legal choices",
            "deployment": "greedy lowest-code tie; unseen state uses observed pooled means by country/stage/exact legal set",
            "occupancy": {country: policy.occupancy() for country, policy in policies.items()},
        }
        _write_text(path, json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
        report = {key: value for key, value in payload.items()
                  if key not in ("policies", "random_states", "history", "pending_reward_block")}
        report["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        _write_text(path.parent / "run.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
        buffer = io.StringIO()
        fields = ("completed_episodes", "block_episodes", "epsilon_last", "PH_mean_reward", "VN_mean_reward")
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)
        _write_text(path.parent / "training.csv", buffer.getvalue())

    env = None
    for episode in range(initial, episodes):
        scenario = Scenario.sample(scenario_rng)
        delay = scenario_rng.choice(DELAYS)
        scenario_record = asdict(scenario) if is_dataclass(scenario) else vars(scenario)
        digest_input = json.dumps([scenario_digest, scenario_record, delay], sort_keys=True,
                                 separators=(",", ":")).encode()
        scenario_digest = hashlib.sha256(digest_input).hexdigest()
        delays[str(delay)] += 1
        if env is None:
            env = Env(regime=regime, extra_delay=delay, scenario=scenario, record_trace=False,
                      check_invariants=False)
        else:
            env.reset(scenario, extra_delay=delay)
        visited = {country: [] for country in COUNTRIES}
        epsilon = exploration_epsilon(episode, settings)
        while not env.done:
            country, stage, state, legal = env.actor, env.stage, env.state_key(), env.legal_actions
            action = policies[country].action(stage, state, legal, rng=action_rngs[country],
                                              epsilon=epsilon, training=True)
            visited[country].append((stage, state, legal, action))
            env.step(action)
        # Update only after all actors have completed the sampled season.
        for country in COUNTRIES:
            reward = env.rewards[country]
            for stage, state, legal, action in visited[country]:
                policies[country].update(stage, state, legal, action, reward)
            pending[f"{country}_reward_sum"] += reward
        pending["episodes"] += 1
        completed = episode + 1
        if completed % settings.checkpoint_interval == 0:
            history.append({"completed_episodes": completed, "block_episodes": pending["episodes"],
                            "epsilon_last": epsilon,
                            **{f"{country}_mean_reward": pending[f"{country}_reward_sum"] / pending["episodes"]
                               for country in COUNTRIES}})
            pending = {"episodes": 0, "PH_reward_sum": 0.0, "VN_reward_sum": 0.0}
            save(completed)
            print(f"{regime} seed={seed} episodes={completed}/{settings.planned_episodes} "
                  f"elapsed={previous_seconds + time.perf_counter()-start:.2f}s", flush=True)
    save(episodes)
    return path


def _train_job(arguments):
    arguments = dict(arguments)
    if arguments["resume"]:
        arguments["resume"] = checkpoint_path(arguments["output"], arguments["regime"],
                                               arguments["seed"]).exists()
    return str(train(**arguments))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e4"))
    parser.add_argument("--regime", choices=(*REGIMES, "all"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--episodes", type=int, default=Settings().planned_episodes)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Workers must be positive and seeds distinct")
    regimes = REGIMES if args.regime == "all" else (args.regime,)
    jobs = [{"regime": regime, "seed": seed, "output": args.output,
             "episodes": args.episodes, "resume": args.resume} for regime in regimes for seed in args.seeds]
    if args.workers == 1:
        for job in jobs:
            print(_train_job(job), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(_train_job, jobs):
                print(result, flush=True)


if __name__ == "__main__":
    main()
