"""Naturally reachable E1 histories for one final acceptance decision.

All earlier actions and the partners' simultaneous final moves are archived
masked argmax actions. The focal country uses its seed-0 checkpoint before the
intervention. Ordered partner seed pairs define the frozen lineup. The training
API exposes only the focal observation, legal mask, and its sampled terminal
reward; no action-value table, hidden state label, or partner move is returned.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from e2.engine import VectorEnv
from e2.scenarios import enumerate_scenarios
from rice_reserve.env import Config, RiceReserveEnv
from rice_reserve.learning import load_policy


COUNTRIES = ("Indonesia", "Philippines", "Thailand")
TREATMENTS = ("spot", "advance")
FAMILIAR_LINEUPS = ("00", "22")
RECOMBINED_LINEUPS = ("02", "20")
DISJOINT_LINEUPS = ("33", "44")
LINEUPS = FAMILIAR_LINEUPS + RECOMBINED_LINEUPS + DISJOINT_LINEUPS


def natural_scenarios():
    """Fresh copies of E1's complete 208-atom shock/forecast population."""
    return enumerate_scenarios()


@lru_cache(maxsize=8)
def _archived_policy(results_directory: str, treatment: str, seed: int):
    return load_policy(Path(results_directory) / treatment / f"seed_{seed}" / "checkpoint.pt")


class FrozenLineup:
    """Assign seed 0 to the focal country and ordered seeds to its partners."""

    def __init__(self, focal: int, lineup: str, treatment: str,
                 e1_results: str | Path = "results/main"):
        if focal not in range(3) or lineup not in LINEUPS or treatment not in TREATMENTS:
            raise ValueError("Unknown focal country, lineup, or treatment")
        self.focal, self.lineup, self.treatment = focal, lineup, treatment
        self.partners = tuple(i for i in range(3) if i != focal)
        assignments = [0, 0, 0]
        for country, seed in zip(self.partners, lineup):
            assignments[country] = int(seed)
        self.actor_seeds = tuple(assignments)
        directory = str(Path(e1_results).resolve())
        self.models = {
            country: _archived_policy(directory, treatment, assignments[country]).models[name]
            for country, name in enumerate(COUNTRIES)
        }

    @torch.no_grad()
    def batch_actions(self, observations: list[dict]) -> np.ndarray:
        """Each actor receives only its own ordinary PettingZoo observation."""
        actions = np.empty((len(observations), 3), dtype=np.int64)
        for country, name in enumerate(COUNTRIES):
            x = torch.as_tensor(np.stack([o[name]["observation"] for o in observations]))
            mask = torch.as_tensor(np.stack([o[name]["action_mask"] for o in observations]))
            actions[:, country] = self.models[country].distribution(x, mask).logits.argmax(-1).numpy()
        return actions

    def actions(self, observations: dict) -> dict[str, int]:
        return dict(zip(COUNTRIES, map(int, self.batch_actions([observations])[0])))


@dataclass(frozen=True)
class History:
    """One audited reachable state, with no stored counterfactual outcomes."""

    history_id: str
    focal: int
    lineup: str
    treatment: str
    scenario_index: int
    scenario: dict[str, Any]
    weight: float
    prefix: tuple[tuple[int, int, int], ...]
    fixed_final_actions: tuple[int, int, int]
    archived_action: int
    observation: np.ndarray
    mask: np.ndarray
    covered: bool
    net_supply: float
    actor_seeds: tuple[int, int, int]
    own_actor_seed: int = 0

    @property
    def forced(self) -> bool:
        return int(self.mask.sum()) == 1

    @property
    def country(self) -> str:
        return COUNTRIES[self.focal]

    def instantiate(self, check_invariants: bool = True,
                    record_trace: bool = False) -> RiceReserveEnv:
        """Replay the legal prefix through the unchanged original environment."""
        env = RiceReserveEnv(treatment=self.treatment, record_trace=record_trace,
                             check_invariants=check_invariants)
        env.reset(seed=self.scenario["seed"], options={"scenario": self.scenario})
        for joint_actions in self.prefix:
            env.step(dict(zip(COUNTRIES, joint_actions)))
        assert env.stage == 3
        observation = env.observe(self.country)
        np.testing.assert_array_equal(observation["observation"], self.observation)
        np.testing.assert_array_equal(observation["action_mask"], self.mask)
        return env

    def joint_actions(self, focal_action: int) -> dict[str, int]:
        actions = dict(zip(COUNTRIES, self.fixed_final_actions))
        actions[self.country] = int(focal_action)
        return actions

    def settle(self, focal_action: int, check_invariants: bool = True) -> dict:
        """Reference-only continuation; training uses single-use batches below."""
        env = self.instantiate(check_invariants=check_invariants)
        env.step(self.joint_actions(focal_action))
        return env.metrics


@lru_cache(maxsize=36)
def _build_panel(focal: int, lineup: str, treatment: str,
                 e1_results: str) -> tuple[History, ...]:
    scenarios = natural_scenarios()
    frozen = FrozenLineup(focal, lineup, treatment, e1_results)
    environments = [RiceReserveEnv(treatment=treatment, record_trace=False) for _ in scenarios]
    observations = [env.reset(seed=s["seed"], options={"scenario": s})[0]
                    for env, s in zip(environments, scenarios)]
    prefixes = [[] for _ in scenarios]
    for _ in range(3):
        actions = frozen.batch_actions(observations)
        for i, (env, row) in enumerate(zip(environments, actions)):
            joint = tuple(map(int, row))
            prefixes[i].append(joint)
            observations[i] = env.step(dict(zip(COUNTRIES, joint)))[0]
    final_actions = frozen.batch_actions(observations)
    histories = []
    for index, (env, scenario, obs, final) in enumerate(
            zip(environments, scenarios, observations, final_actions)):
        vector = obs[COUNTRIES[focal]]["observation"].copy()
        mask = obs[COUNTRIES[focal]]["action_mask"].astype(bool)
        vector.setflags(write=False)
        mask.setflags(write=False)
        incoming = float(env.commitments[:, focal].sum())
        outgoing = float(env.commitments[focal].sum())
        net_supply = float(env.inventory[focal]) + incoming - outgoing
        histories.append(History(
            history_id=f"{treatment}:{lineup}:f{focal}:s{index:03d}", focal=focal,
            lineup=lineup, treatment=treatment, scenario_index=index,
            scenario=scenario, weight=float(scenario["weight"]),
            prefix=tuple(prefixes[index]), fixed_final_actions=tuple(map(int, final)),
            archived_action=int(final[focal]), observation=vector, mask=mask,
            covered=net_supply >= env.config.demand[focal], net_supply=net_supply,
            actor_seeds=frozen.actor_seeds))
    assert len(histories) == 208 and np.isclose(sum(h.weight for h in histories), 1)
    return tuple(histories)


def build_panel(focal: int, lineup: str, treatment: str,
                e1_results: str | Path = "results/main") -> tuple[History, ...]:
    """208 weighted natural histories for one declared opponent context."""
    if focal not in range(3) or lineup not in LINEUPS or treatment not in TREATMENTS:
        raise ValueError("Unknown focal country, lineup, or treatment")
    return _build_panel(focal, lineup, treatment, str(Path(e1_results).resolve()))


class TrainingBatch:
    """Observed contextual-bandit inputs and a one-use sampled-reward interface.

    Internal histories are never passed into the actor. Settlement replays the
    original legal prefixes in the E2 vector engine, then applies only the chosen
    focal action. Original-environment parity is covered by regression tests.
    No enumeration or cache of alternative action rewards is constructed.
    """

    __slots__ = ("observations", "masks", "_histories", "_focal", "_consumed", "_check_invariants")

    def __init__(self, histories: tuple[History, ...], focal: int, check_invariants=False):
        self.observations = np.stack([h.observation for h in histories])
        self.masks = np.stack([h.mask for h in histories])
        self._histories, self._focal = histories, focal
        self._consumed = False
        self._check_invariants = check_invariants

    def settle(self, actions) -> np.ndarray:
        """Return only the chosen actions' raw national rewards, once."""
        if self._consumed:
            raise RuntimeError("This training batch has already returned its sampled rewards")
        actions = np.asarray(actions)
        if (actions.shape != (len(self._histories),) or not np.issubdtype(actions.dtype, np.integer)
                or np.any(actions < 0) or np.any(actions >= self.masks.shape[1])):
            raise ValueError("One integer action is required per sampled history")
        if not self.masks[np.arange(len(actions)), actions].all():
            raise ValueError("Sampled focal action is illegal")
        self._consumed = True
        rewards = np.empty(len(actions), dtype=float)
        if self._check_invariants:
            # A checked diagnostic path delegates every event to original E1.
            for i, (history, action) in enumerate(zip(self._histories, actions)):
                rewards[i] = -history.settle(int(action))["loss_by_country"][self._focal]
            return rewards
        for treatment in TREATMENTS:
            indices = [i for i, h in enumerate(self._histories) if h.treatment == treatment]
            if not indices:
                continue
            histories = [self._histories[i] for i in indices]
            env = VectorEnv(Config(), treatment, [h.scenario for h in histories])
            for stage in range(3):
                env.step(np.asarray([h.prefix[stage] for h in histories], dtype=np.int64))
            # Audit the input boundary as well as E2's settlement conservation.
            np.testing.assert_array_equal(env.observations()[:, self._focal], self.observations[indices])
            np.testing.assert_array_equal(env.masks()[:, self._focal], self.masks[indices])
            joint = np.asarray([h.fixed_final_actions for h in histories], dtype=np.int64)
            joint[:, self._focal] = actions[indices]
            metrics = env.step(joint)
            rewards[indices] = -metrics["loss_by_country"][:, self._focal]
        return rewards


class NaturalTrainingSampler:
    """Equal treatment × familiar-lineup mixture, with exact natural atom weights."""

    def __init__(self, focal: int, seed=0, e1_results: str | Path = "results/main",
                 check_invariants: bool = False):
        self._focal = focal
        self._rng = np.random.default_rng(seed)
        self._histories = tuple(h for treatment in TREATMENTS for lineup in FAMILIAR_LINEUPS
                                for h in build_panel(focal, lineup, treatment, e1_results))
        self._weights = np.asarray([h.weight / 4 for h in self._histories])
        self._weights /= self._weights.sum()
        self._check_invariants = check_invariants

    def sample(self, size: int, seed=None) -> TrainingBatch:
        if size < 1:
            raise ValueError("Sample size must be positive")
        rng = self._rng if seed is None else np.random.default_rng(seed)
        indices = rng.choice(len(self._histories), size=size, p=self._weights)
        return TrainingBatch(tuple(self._histories[i] for i in indices), self._focal,
                             check_invariants=self._check_invariants)
