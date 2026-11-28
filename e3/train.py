"""Sample-feedback contextual bandits for one country's final rice decision.

The informed learner regresses only the action actually taken on its resulting
national reward. Its paired mask-only comparator estimates empirical reward
means. Neither receives foregone rewards, optimal actions, evaluation outcomes,
partner rewards, or regional welfare. All earlier policies remain frozen.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from e2.engine import inverse_cdf, mask_codes
from rice_reserve.env import RiceReserveEnv


@dataclass(frozen=True)
class Settings:
    batch_size: int = 128
    planned_updates: int = 512
    gradient_passes: int = 4
    hidden_size: int = 64
    learning_rate: float = .001
    adam_epsilon: float = 1e-8
    epsilon_initial: float = 1.0
    epsilon_final: float = .10
    reward_scale: float = 100.0
    checkpoint_interval: int = 32


def seed_sequence(stream, training_seed, focal, update):
    return np.random.SeedSequence([20261128, 3, stream, training_seed, focal, update])


def exploration_epsilon(update, settings=Settings()):
    fraction = min(update / max(settings.planned_updates - 1, 1), 1)
    return settings.epsilon_initial + fraction * (settings.epsilon_final - settings.epsilon_initial)


def epsilon_greedy(values, masks, epsilon):
    values, masks = np.asarray(values), np.asarray(masks, dtype=bool)
    if values.shape != masks.shape or not masks.any(1).all() or not 0 <= epsilon <= 1:
        raise ValueError("Invalid action values, legal mask, or epsilon")
    greedy = np.where(masks, values, -np.inf).argmax(1)
    probabilities = epsilon * masks / masks.sum(1, keepdims=True)
    probabilities[np.arange(len(masks)), greedy] += 1 - epsilon
    return probabilities


class RewardNetwork(nn.Module):
    def __init__(self, observation_size=36, action_size=5, hidden_size=64):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(observation_size, hidden_size), nn.ReLU(),
                                     nn.Linear(hidden_size, hidden_size), nn.ReLU(),
                                     nn.Linear(hidden_size, action_size))

    def forward(self, observations):
        return self.network(observations)


class MaskMeans:
    """Conditional sample means from the comparator's own selected actions."""

    def __init__(self, action_size=5):
        self.counts = np.zeros((2**action_size, action_size), dtype=np.int64)
        self.reward_sums = np.zeros(self.counts.shape, dtype=np.float64)

    def values(self, masks):
        means = np.divide(self.reward_sums, self.counts, out=np.zeros_like(self.reward_sums),
                          where=self.counts > 0)
        return means[mask_codes(masks)]

    def update(self, masks, actions, rewards):
        codes = mask_codes(masks)
        np.add.at(self.counts, (codes, actions), 1)
        np.add.at(self.reward_sums, (codes, actions), rewards)


class DecisionPolicy:
    """Inference takes only focal observations and exact legal masks."""

    def __init__(self, variant, focal, training_seed, model=None, mask_means=None):
        self.variant, self.focal, self.training_seed = variant, focal, training_seed
        self.model, self.mask_means = model, mask_means

    @torch.no_grad()
    def values(self, observations, masks):
        if self.variant == "mask_only":
            return self.mask_means.values(masks)
        observations = np.asarray(observations, dtype=np.float32)
        return self.model(torch.as_tensor(observations)).numpy()

    def actions(self, observations, masks):
        masks = np.asarray(masks, dtype=bool)
        return np.where(masks, self.values(observations, masks), -np.inf).argmax(1)


def read_checkpoint(path):
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def load_decision_policy(path, variant="informed"):
    if variant not in ("informed", "mask_only"):
        raise ValueError(variant)
    torch.set_num_threads(1)
    checkpoint = read_checkpoint(path)
    if variant == "informed":
        model = RewardNetwork(checkpoint["observation_size"], checkpoint["action_size"],
                              checkpoint["settings"]["hidden_size"])
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        return DecisionPolicy(variant, checkpoint["focal"], checkpoint["training_seed"], model=model)
    means = MaskMeans(checkpoint["action_size"])
    means.counts = checkpoint["mask_counts"].numpy().copy()
    means.reward_sums = checkpoint["mask_reward_sums"].numpy().copy()
    return DecisionPolicy(variant, checkpoint["focal"], checkpoint["training_seed"], mask_means=means)


def _model_hash(model):
    digest = hashlib.sha256()
    for parameter in model.parameters():
        digest.update(parameter.detach().numpy().tobytes())
    return digest.hexdigest()


def _source_hashes():
    root = Path(__file__).resolve().parents[1]
    paths = ("e3/train.py", "e3/histories.py", "e3/PROTOCOL.md", "e2/engine.py",
             "e2/scenarios.py", "rice_reserve/env.py", "rice_reserve/learning.py")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths}


def _write_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def train(focal, training_seed, output, updates=512, resume=False, e1_results=Path("results/main"),
          settings=Settings()):
    """Train paired informed/mask-only policies to a fixed total update target.

    Each policy gets the same sampled histories but receives only the national
    reward from its own chosen action. Every update has independent, reproducible
    history and action RNG streams; extending a partial run restores the exact
    original continuation without changing the 512-update exploration schedule.
    """
    from e3.histories import NaturalTrainingSampler

    if focal not in (0, 1, 2) or training_seed < 0 or not 0 <= updates <= settings.planned_updates:
        raise ValueError("Invalid focal country, training seed, or update target")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(int(seed_sequence(2, training_seed, focal, 0).generate_state(1)[0]))
    output = Path(output)
    checkpoint_path = output / "checkpoint.pt"
    if checkpoint_path.exists() and not resume:
        raise FileExistsError(f"{checkpoint_path} exists; use --resume or a new output")
    if resume and not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    output.mkdir(parents=True, exist_ok=True)
    schema = RiceReserveEnv()
    observation_size = len(schema.observation_feature_names)
    action_size = schema.num_actions
    model = RewardNetwork(observation_size, action_size, settings.hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate, eps=settings.adam_epsilon)
    means = MaskMeans(action_size)
    sampler = NaturalTrainingSampler(focal=focal, seed=0, e1_results=Path(e1_results), check_invariants=False)
    sources = _source_hashes()
    initial_hash = _model_hash(model)
    initial_update, previous_seconds = 0, 0.0
    history = []
    archive_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                      for treatment in ("spot", "advance") for seed in (0, 2)
                      for path in [Path(e1_results) / treatment / f"seed_{seed}" / "checkpoint.pt"]}
    if resume:
        checkpoint = read_checkpoint(checkpoint_path)
        expected = {"focal": focal, "training_seed": training_seed, "settings": asdict(settings),
                    "source_sha256": sources, "archive_sha256": archive_hashes}
        for key, value in expected.items():
            if checkpoint[key] != value:
                raise ValueError(f"Resume {key} differs from the saved run")
        initial_update = checkpoint["completed_updates"]
        if initial_update > updates:
            raise ValueError("Cannot resume to an earlier update")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        means.counts = checkpoint["mask_counts"].numpy().copy()
        means.reward_sums = checkpoint["mask_reward_sums"].numpy().copy()
        initial_hash = checkpoint["initial_parameter_sha256"]
        history = checkpoint["history"]
        previous_seconds = checkpoint["elapsed_seconds"]
    start = time.perf_counter()

    def save(completed):
        payload = {
            "format_version": 1, "focal": focal, "country": schema.possible_agents[focal],
            "training_seed": training_seed, "settings": asdict(settings),
            "observation_size": observation_size, "action_size": action_size,
            "observation_features": schema.observation_feature_names,
            "completed_updates": completed, "interactions_per_variant": completed*settings.batch_size,
            "total_reward_observations": 2*completed*settings.batch_size,
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "mask_counts": torch.from_numpy(means.counts.copy()),
            "mask_reward_sums": torch.from_numpy(means.reward_sums.copy()),
            "initial_parameter_sha256": initial_hash, "final_parameter_sha256": _model_hash(model),
            "history": history, "source_sha256": sources, "archive_sha256": archive_hashes,
            "training_mixture": "equal spot/advance x frozen partner lineups00/22; focal prefix seed0",
            "seed_entropy": "[20261128,3,stream,training_seed,focal,update]; histories0,actions1,Torch2",
            "reward_feedback": "only original national reward from each sampled chosen action",
            "deployment": "masked argmax, lowest-code tie break",
            "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
            "elapsed_seconds": previous_seconds + time.perf_counter() - start,
        }
        temp = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(payload, temp)
        temp.replace(checkpoint_path)
        metadata = {k: v for k, v in payload.items() if k not in
                    {"model_state", "optimizer_state", "mask_counts", "mask_reward_sums", "history"}}
        _write_text(output / "run.json", json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        if history:
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
            _write_text(output / "training.csv", buffer.getvalue())

    for update in range(initial_update, updates):
        batch = sampler.sample(settings.batch_size, seed=seed_sequence(0, training_seed, focal, update))
        control_batch = sampler.sample(settings.batch_size, seed=seed_sequence(0, training_seed, focal, update))
        x = np.asarray(batch.observations, dtype=np.float32)
        masks = np.asarray(batch.masks, dtype=bool)
        if not np.array_equal(x, control_batch.observations) or not np.array_equal(masks, control_batch.masks):
            raise AssertionError("Paired learners did not receive identical sampled histories")
        epsilon = exploration_epsilon(update, settings)
        uniforms = np.random.default_rng(seed_sequence(1, training_seed, focal, update)).random(settings.batch_size)
        observations = torch.as_tensor(x)
        with torch.no_grad():
            q = model(observations).numpy()
        actions = inverse_cdf(epsilon_greedy(q, masks, epsilon), uniforms)
        control_actions = inverse_cdf(epsilon_greedy(means.values(masks), masks, epsilon), uniforms)
        # These calls reveal only the consequences of the actions just sampled.
        rewards = np.asarray(batch.settle(actions), dtype=float)
        control_rewards = np.asarray(control_batch.settle(control_actions), dtype=float)
        if (rewards.shape != (settings.batch_size,) or control_rewards.shape != rewards.shape
                or not np.isfinite(rewards).all() or not np.isfinite(control_rewards).all()):
            raise ValueError("Settlement returned invalid sampled national rewards")
        chosen = torch.as_tensor(actions, dtype=torch.long)
        targets = torch.as_tensor(rewards / settings.reward_scale, dtype=torch.float32)
        for _ in range(settings.gradient_passes):
            predicted = model(observations).gather(1, chosen[:, None]).squeeze(1)
            loss = torch.mean((predicted - targets)**2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        means.update(masks, control_actions, control_rewards/settings.reward_scale)
        history.append({
            "update": update+1, "interactions_per_variant": (update+1)*settings.batch_size,
            "epsilon": epsilon, "informed_mean_reward": float(rewards.mean()),
            "mask_only_mean_reward": float(control_rewards.mean()),
            "informed_reward_sd": float(rewards.std()), "mask_only_reward_sd": float(control_rewards.std()),
            "informed_accept_fraction": float((actions != 0).mean()),
            "mask_only_accept_fraction": float((control_actions != 0).mean()),
            "chosen_action_mse": float(loss.detach()),
            "mask_only_observed_mask_actions": int(np.count_nonzero(means.counts)),
        })
        if (update+1) % settings.checkpoint_interval == 0 or update+1 == updates:
            save(update+1)
            print(f"seed={training_seed} country={schema.possible_agents[focal]} "
                  f"update={update+1}/{updates} episodes/variant={(update+1)*settings.batch_size} "
                  f"own reward informed={rewards.mean():.4f} mask-only={control_rewards.mean():.4f}", flush=True)
    if initial_update == updates:
        save(updates)
    return checkpoint_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e3/training"))
    parser.add_argument("--e1-results", type=Path, default=Path("results/main"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--countries", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--updates", type=int, default=512)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for seed in args.seeds:
        for focal in args.countries:
            directory = args.output / f"seed_{seed}" / f"country_{focal}"
            train(focal, seed, directory, args.updates,
                  resume=args.resume and (directory / "checkpoint.pt").exists(), e1_results=args.e1_results)


if __name__ == "__main__":
    main()
