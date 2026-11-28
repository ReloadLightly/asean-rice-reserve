"""Independent, masked categorical PPO for the four-stage rice reserve game.

Every country owns an actor and a critic. Neither consumes another country's
private forecast, hidden harvest, reward, parameters, or gradient. The environment
supplies the public ledger through each country's observation. Four-step episodes
are collected completely, so gamma=lambda=1 gives exact Monte Carlo returns.

Reference: Schulman et al. (2017), https://arxiv.org/abs/1707.06347.
This deliberately small implementation uses CPU PyTorch, not external services.
"""

from __future__ import annotations

import csv
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from rice_reserve.env import Config, RiceReserveEnv


PPO_SETTINGS = {
    "algorithm": "independent_ppo",
    "hidden_size": 64,
    "learning_rate": 3e-4,
    "clip_coefficient": 0.2,
    "entropy_coefficient": 0.02,
    "value_coefficient": 0.5,
    "max_grad_norm": 0.5,
    "epochs": 4,
    "gamma": 1.0,
    "gae_lambda": 1.0,
    "reward_scale": 100.0,
    "horizon": 4,
    "torch_threads": 1,
    "evaluation": "masked_argmax",
}


def training_scenario_seed(training_seed: int, episode: int) -> int:
    """Disjoint training blocks; never draw scenarios from policy RNG state."""
    if not 0 <= training_seed < 90:
        raise ValueError("training_seed must lie in [0, 90)")
    if not 0 <= episode < 10_000_000:
        raise ValueError("each training run supports fewer than 10 million episodes")
    return 1_000_000 + training_seed * 10_000_000 + episode


def _mlp(input_size: int, output_size: int, final_gain: float) -> nn.Sequential:
    layers = nn.Sequential(
        nn.Linear(input_size, 64), nn.Tanh(),
        nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, output_size),
    )
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, np.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(layers[-1].weight, final_gain)
    return layers


class ActorCritic(nn.Module):
    """One country's separate policy and value networks, with legal-action masks."""

    def __init__(self, observation_size: int, action_size: int):
        super().__init__()
        self.actor = _mlp(observation_size, action_size, 0.01)
        self.critic = _mlp(observation_size, 1, 1.0)

    def distribution(self, observation: torch.Tensor, mask: torch.Tensor) -> Categorical:
        logits = self.actor(observation)
        return Categorical(logits=logits.masked_fill(~mask.bool(), -1e9))

    def value(self, observation: torch.Tensor) -> torch.Tensor:
        return self.critic(observation).squeeze(-1)


class IndependentPolicy:
    """A reloadable collection of independent national policies.

    ``actions`` only receives the observation dictionary returned by PettingZoo.
    The implementation does not receive, retain, or inspect the environment.
    """

    def __init__(
        self, agents: list[str], models: dict[str, ActorCritic],
        config: Config, treatment: str,
    ):
        self.agents = agents
        self.models = models
        self.config = config
        self.treatment = treatment

    @torch.no_grad()
    def batch_actions(
        self, observations: list[dict[str, dict[str, np.ndarray]]],
        deterministic: bool = True,
    ) -> list[dict[str, int]]:
        actions = [{} for _ in observations]
        if not observations:
            return actions
        for agent in self.agents:
            x = torch.as_tensor(np.stack([o[agent]["observation"] for o in observations]))
            mask = torch.as_tensor(np.stack([o[agent]["action_mask"] for o in observations]))
            dist = self.models[agent].distribution(x, mask)
            chosen = dist.logits.argmax(dim=-1) if deterministic else dist.sample()
            for row, action in zip(actions, chosen.tolist()):
                row[agent] = action
        return actions

    def actions(
        self, observations: dict[str, dict[str, np.ndarray]],
        deterministic: bool = True,
    ) -> dict[str, int]:
        return self.batch_actions([observations], deterministic=deterministic)[0]


def _read_checkpoint(path: str | Path) -> dict[str, Any]:
    # Checkpoints contain only tensors and primitive containers, not executable
    # classes. weights_only also makes loading an artifact safer than raw pickle.
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def load_policy(path: str | Path) -> IndependentPolicy:
    """Reload a policy for deterministic held-out decisions without any training."""
    torch.set_num_threads(1)
    checkpoint = _read_checkpoint(path)
    config = Config(**checkpoint["environment_config"])
    models = {
        agent: ActorCritic(checkpoint["observation_size"], checkpoint["action_size"])
        for agent in checkpoint["agents"]
    }
    for agent, model in models.items():
        model.load_state_dict(checkpoint["model_states"][agent])
        model.eval()
    return IndependentPolicy(checkpoint["agents"], models, config, checkpoint["treatment"])


def _parameter_hash(models: dict[str, ActorCritic]) -> str:
    digest = hashlib.sha256()
    for model in models.values():
        for parameter in model.parameters():
            digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _source_hashes() -> dict[str, str]:
    here = Path(__file__).parent
    return {
        name: hashlib.sha256((here / name).read_bytes()).hexdigest()
        for name in ("env.py", "learning.py")
    }


def _atomic_text(path: Path, text: str) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text)
    temp.replace(path)


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _atomic_text(path, buffer.getvalue())


def train(
    treatment: str,
    seed: int,
    updates: int,
    batch_size: int,
    outdir: str | Path,
    resume: bool = False,
    config: Config | None = None,
) -> Path:
    """Train to a *total* number of updates and write a resumable checkpoint.

    Each update collects ``batch_size`` fresh, complete seasons. The same seed and
    episode index produce the same exogenous path in both treatments. No held-out
    scenario or regional reward participates in gradients or checkpoint selection.
    The final checkpoint is used for evaluation, regardless of its performance.

    Resume restores national parameters, Adam state, torch sampling RNG, episode
    cursor, and history. The update target may increase; all other settings and
    source fingerprints must match. Checkpoints are atomic every 25 updates and
    at the requested final update. An interruption loses at most 24 updates.
    """
    if updates < 0 or batch_size < 2:
        raise ValueError("updates must be nonnegative and batch_size at least 2")
    training_scenario_seed(seed, 0)
    if updates * batch_size >= 10_000_000:
        raise ValueError("training episodes would exhaust this seed's namespace")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    config = config or Config()
    outdir = Path(outdir)
    checkpoint_path = outdir / "checkpoint.pt"
    if checkpoint_path.exists() and not resume:
        raise FileExistsError(f"{checkpoint_path} exists; use resume=True or a new directory")
    if resume and not checkpoint_path.exists():
        raise FileNotFoundError(f"cannot resume missing checkpoint: {checkpoint_path}")
    outdir.mkdir(parents=True, exist_ok=True)
    environments = [RiceReserveEnv(config=config, treatment=treatment, record_trace=False,
                                   check_invariants=False)
                    for _ in range(batch_size)]
    agents = list(environments[0].possible_agents)
    observation_size = int(environments[0].observation_space(agents[0])["observation"].shape[0])
    action_size = int(environments[0].action_space(agents[0]).n)
    models = {a: ActorCritic(observation_size, action_size) for a in agents}
    optimizers = {a: torch.optim.Adam(models[a].parameters(), lr=PPO_SETTINGS["learning_rate"],
                                    eps=1e-5) for a in agents}
    start_update, elapsed_before = 0, 0.0
    history: list[dict[str, Any]] = []
    initial_hash = _parameter_hash(models)
    sources = _source_hashes()
    if resume:
        checkpoint = _read_checkpoint(checkpoint_path)
        expected = {
            "treatment": treatment, "training_seed": seed, "batch_size": batch_size,
            "environment_config": asdict(config), "ppo_settings": PPO_SETTINGS,
            "source_hashes": sources,
        }
        for name, value in expected.items():
            if checkpoint[name] != value:
                raise ValueError(f"resume {name} differs from the saved run")
        start_update = checkpoint["completed_updates"]
        if start_update > updates:
            raise ValueError("resume target precedes completed updates")
        for agent in agents:
            models[agent].load_state_dict(checkpoint["model_states"][agent])
            optimizers[agent].load_state_dict(checkpoint["optimizer_states"][agent])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        initial_hash = checkpoint["initial_parameter_hash"]
        history = checkpoint["history"]
        elapsed_before = checkpoint["elapsed_seconds"]

    start_time = time.monotonic()

    def save(completed: int) -> None:
        checkpoint = {
            "format_version": 1,
            "agents": agents,
            "observation_size": observation_size,
            "action_size": action_size,
            "observation_features": list(environments[0].observation_feature_names),
            "treatment": treatment,
            "training_seed": seed,
            "batch_size": batch_size,
            "completed_updates": completed,
            "completed_episodes": completed * batch_size,
            "environment_config": asdict(config),
            "ppo_settings": PPO_SETTINGS,
            "model_states": {a: models[a].state_dict() for a in agents},
            "optimizer_states": {a: optimizers[a].state_dict() for a in agents},
            "torch_rng_state": torch.get_rng_state(),
            "initial_parameter_hash": initial_hash,
            "final_parameter_hash": _parameter_hash(models),
            "history": history,
            "source_hashes": sources,
            "torch_version": str(torch.__version__),
            "numpy_version": str(np.__version__),
            "elapsed_seconds": elapsed_before + time.monotonic() - start_time,
        }
        temp = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(checkpoint, temp)
        temp.replace(checkpoint_path)
        _write_history(outdir / "training.csv", history)
        manifest = {k: v for k, v in checkpoint.items()
                    if k not in {"model_states", "optimizer_states", "torch_rng_state", "history"}}
        _atomic_text(outdir / "run.json", json.dumps(manifest, indent=2) + "\n")

    for update in range(start_update, updates):
        observations = [env.reset(seed=training_scenario_seed(seed, update * batch_size + b))[0]
                        for b, env in enumerate(environments)]
        rollouts = {a: {key: [] for key in ("observations", "masks", "actions", "logprobs", "values", "rewards")}
                    for a in agents}
        for stage in range(PPO_SETTINGS["horizon"]):
            actions: list[dict[str, int]] = [{} for _ in environments]
            with torch.no_grad():
                for agent in agents:
                    x = torch.as_tensor(np.stack([o[agent]["observation"] for o in observations]))
                    mask = torch.as_tensor(np.stack([o[agent]["action_mask"] for o in observations]))
                    dist = models[agent].distribution(x, mask)
                    chosen = dist.sample()
                    values = models[agent].value(x)
                    data = rollouts[agent]
                    data["observations"].append(x)
                    data["masks"].append(mask)
                    data["actions"].append(chosen)
                    data["logprobs"].append(dist.log_prob(chosen))
                    data["values"].append(values)
                    for row, action in zip(actions, chosen.tolist()):
                        row[agent] = action
            transitions = [env.step(action) for env, action in zip(environments, actions)]
            for agent in agents:
                rewards = torch.tensor([transition[1][agent] / PPO_SETTINGS["reward_scale"]
                                        for transition in transitions], dtype=torch.float32)
                rollouts[agent]["rewards"].append(rewards)
            observations = [transition[0] for transition in transitions]
            if stage < PPO_SETTINGS["horizon"] - 1 and any(not env.agents for env in environments):
                raise RuntimeError("environment terminated before the four-stage PPO horizon")
        if any(env.agents for env in environments):
            raise RuntimeError("environment has not terminated after four stages")

        diagnostics: dict[str, list[float]] = {key: [] for key in ("policy_loss", "value_loss", "entropy", "approx_kl")}
        for agent in agents:
            data = rollouts[agent]
            x = torch.cat(data["observations"])
            masks = torch.cat(data["masks"])
            chosen = torch.cat(data["actions"])
            old_logprobs = torch.cat(data["logprobs"])
            old_values = torch.cat(data["values"])
            rewards = torch.stack(data["rewards"])
            returns = rewards.flip(0).cumsum(0).flip(0).reshape(-1)
            advantages = returns - old_values
            active = masks.sum(-1) > 1
            if active.any():
                # Forced passes carry no policy choice. They remain in value
                # regression, but do not distort policy-loss normalization.
                advantages = (advantages - advantages[active].mean()) / (
                    advantages[active].std(unbiased=False) + 1e-8)
            for _ in range(PPO_SETTINGS["epochs"]):
                dist = models[agent].distribution(x, masks)
                logprobs = dist.log_prob(chosen)
                logratio = logprobs - old_logprobs
                ratio = logratio.exp()
                surrogate = ratio * advantages
                clipped = ratio.clamp(1 - PPO_SETTINGS["clip_coefficient"],
                                      1 + PPO_SETTINGS["clip_coefficient"]) * advantages
                if active.any():
                    policy_loss = -torch.minimum(surrogate, clipped)[active].mean()
                    entropy = dist.entropy()[active].mean()
                    approx_kl = ((ratio - 1) - logratio)[active].mean()
                else:
                    policy_loss = logprobs.sum() * 0
                    entropy = logprobs.sum() * 0
                    approx_kl = logprobs.sum() * 0
                value_loss = ((models[agent].value(x) - returns) ** 2).mean()
                loss = (policy_loss + PPO_SETTINGS["value_coefficient"] * value_loss
                        - PPO_SETTINGS["entropy_coefficient"] * entropy)
                optimizers[agent].zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(models[agent].parameters(), PPO_SETTINGS["max_grad_norm"])
                optimizers[agent].step()
            for name, value in (("policy_loss", policy_loss), ("value_loss", value_loss),
                                ("entropy", entropy), ("approx_kl", approx_kl)):
                diagnostics[name].append(float(value.detach()))

        row = {
            "update": update + 1,
            "episodes": (update + 1) * batch_size,
            "regional_unmet": float(np.mean([env.metrics["regional_unmet"] for env in environments])),
            "regional_loss": float(np.mean([env.metrics["regional_loss"] for env in environments])),
            "precommitted": float(np.mean([env.metrics["advance_total"] for env in environments])),
            **{name: float(np.mean(values)) for name, values in diagnostics.items()},
        }
        history.append(row)
        if (update + 1) % 25 == 0 or update + 1 == updates:
            save(update + 1)
            print(f"{treatment} seed={seed} update={update + 1}/{updates} "
                  f"episodes={row['episodes']} unmet={row['regional_unmet']:.3f} "
                  f"commitments={row['precommitted']:.3f}", flush=True)

    if updates == start_update:
        save(updates)
    for env in environments:
        env.close()
    return checkpoint_path
