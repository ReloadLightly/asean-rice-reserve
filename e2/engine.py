"""Vectorized E1 transitions and archived-policy probability controls for E2.

The physical rules are deliberately duplicated rather than changed in E1. Tests
compare every observation, legal mask, transition and terminal metric with the
original PettingZoo environment. Sampling uses externally supplied uniforms, so
reference/evaluation streams and all treatment/variant pairing remain explicit.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rice_reserve.env import Config, RiceReserveEnv
from rice_reserve.learning import _read_checkpoint, load_policy


def mask_codes(masks):
    masks = np.asarray(masks, dtype=np.uint8)
    return masks @ (1 << np.arange(masks.shape[-1], dtype=np.int64))


def inverse_cdf(probabilities, uniforms):
    """Sample in E1's action-code order with one uniform per country and stage."""
    p = np.asarray(probabilities, dtype=np.float64)
    u = np.asarray(uniforms, dtype=np.float64)
    if p.shape[:-1] != u.shape or np.any(u < 0) or np.any(u >= 1):
        raise ValueError("Uniforms must match distributions and lie in [0, 1)")
    if np.any(p < 0) or not np.isfinite(p).all() or np.any(p.sum(-1) <= 0):
        raise ValueError("Invalid categorical probabilities")
    p = p / p.sum(-1, keepdims=True)
    cumulative = p.cumsum(-1)
    cumulative[..., -1] = 1.0
    # >= skips zero-mass leading actions even for an exactly zero uniform.
    return (u[..., None] >= cumulative).sum(-1).astype(np.int64)


class VectorEnv:
    """A batch of four-stage E1 seasons with explicit matrix inventory ledgers."""

    def __init__(self, config, treatment, scenarios):
        self.config = config or Config()
        if treatment not in ("spot", "advance"):
            raise ValueError(treatment)
        if not scenarios:
            raise ValueError("At least one scenario is required")
        self.treatment = treatment
        self.n = len(self.config.countries)
        self.batch_size = len(scenarios)
        self.partners = [[j for j in range(self.n) if j != i] for i in range(self.n)]
        self.num_actions = max(1 + len(self.config.quantities) * (self.n - 1), 2**(self.n - 1))
        self.losses = np.asarray([s["losses"] for s in scenarios], dtype=np.float64)
        self.forecasts = np.asarray([s["forecasts"] for s in scenarios], dtype=np.int64)
        if self.losses.shape != (self.batch_size, self.n) or self.forecasts.shape != self.losses.shape:
            raise ValueError("Scenario dimensions differ from the configuration")
        if (not np.isfinite(self.losses).all() or np.any(self.losses < 0)
                or np.any(self.losses > self.config.normal_harvest)
                or np.any((self.forecasts != 0) & (self.forecasts != 1))):
            raise ValueError("Invalid harvest losses or forecasts")
        self.stage = 0
        self.inventory = np.tile(self.config.stocks, (self.batch_size, 1)).astype(float)
        self.harvested = np.zeros_like(self.inventory)
        shape = (self.batch_size, self.n, self.n)
        self.offers = np.zeros(shape)
        self.commitments = np.zeros(shape)
        self.pre_commitments = np.zeros(shape)
        self.spot_commitments = np.zeros(shape)
        self.metrics = None

    def masks(self):
        masks = np.zeros((self.batch_size, self.n, self.num_actions), dtype=bool)
        masks[:, :, 0] = True
        if self.stage >= 4 or (self.treatment == "spot" and self.stage < 2):
            return masks
        outgoing, incoming = self.commitments.sum(2), self.commitments.sum(1)
        if self.stage % 2 == 0:
            for i in range(self.n):
                available = np.minimum(self.inventory[:, i] - outgoing[:, i],
                                       self.config.export_capacity - outgoing[:, i])
                for partner, j in enumerate(self.partners[i]):
                    for k, quantity in enumerate(self.config.quantities):
                        code = 1 + partner * len(self.config.quantities) + k
                        masks[:, i, code] = ((quantity <= available + 1e-9)
                            & (quantity <= self.config.import_capacity - incoming[:, j] + 1e-9))
        else:
            for buyer in range(self.n):
                for action in range(1, 2**(self.n - 1)):
                    sellers = [s for bit, s in enumerate(self.partners[buyer]) if action & (1 << bit)]
                    offered = self.offers[:, sellers, buyer]
                    masks[:, buyer, action] = (np.all(offered > 0, axis=1)
                        & (offered.sum(1) <= self.config.import_capacity - incoming[:, buyer] + 1e-9))
        return masks

    def observations(self):
        batch, n = self.batch_size, self.n
        stage = np.zeros((batch, 4))
        if self.stage < 4:
            stage[:, self.stage] = 1
        known = self.stage >= 2
        physical = np.concatenate((
            self.inventory, np.tile(self.config.demand, (batch, 1)),
            np.tile(self.config.normal_harvest, (batch, 1)),
            self.losses if known else np.zeros((batch, n)),
            self.commitments.reshape(batch, -1), np.zeros((batch, n)),
            self.commitments.sum(2), self.commitments.sum(1),
        ), axis=1) / self.config.observation_scale
        public = np.concatenate((stage, np.column_stack((np.zeros(batch), np.full(batch, known))),
                                 physical), axis=1).astype(np.float32)
        observations = np.repeat(public[:, None, :], n, axis=1)
        observations[:, :, 4] = self.forecasts
        start = 6 + 4*n + n*n
        observations[:, :, start:start+n] = self.offers.transpose(0, 2, 1) / self.config.observation_scale
        return observations

    def step(self, actions):
        if self.stage >= 4:
            raise RuntimeError("Season already finished")
        actions = np.asarray(actions)
        if actions.shape != (self.batch_size, self.n) or not np.issubdtype(actions.dtype, np.integer):
            raise ValueError("Actions must be an integer batch × country array")
        if np.any(actions < 0) or np.any(actions >= self.num_actions):
            raise ValueError("Action code out of range")
        masks = self.masks()
        if not np.take_along_axis(masks, actions[..., None], axis=2).all():
            raise ValueError("Illegal action")
        if self.stage % 2 == 0:
            self.offers.fill(0)
            for i in range(self.n):
                for partner, j in enumerate(self.partners[i]):
                    for k, quantity in enumerate(self.config.quantities):
                        code = 1 + partner * len(self.config.quantities) + k
                        self.offers[:, i, j] = np.where(actions[:, i] == code, quantity,
                                                        self.offers[:, i, j])
        else:
            accepted = np.zeros_like(self.offers, dtype=bool)
            for buyer in range(self.n):
                for bit, seller in enumerate(self.partners[buyer]):
                    accepted[:, seller, buyer] = (actions[:, buyer] & (1 << bit)) != 0
            signed = self.offers * accepted
            self.commitments += signed
            self.offers.fill(0)
            if self.stage == 1:
                self.pre_commitments = signed
                self.harvested = np.asarray(self.config.normal_harvest) - self.losses
                self.inventory += self.harvested
            else:
                self.spot_commitments = signed
                self._settle()
        self.stage += 1
        return self.metrics

    def _settle(self):
        config = self.config
        outgoing, incoming = self.commitments.sum(2), self.commitments.sum(1)
        # All rice departs before any arrives, just as in E1. No transshipment.
        dispatched_inventory = self.inventory - outgoing
        in_transit = outgoing.sum(1)
        total_supply = np.asarray(config.stocks).sum() + self.harvested.sum(1)
        if (np.any(dispatched_inventory < -1e-9)
                or np.any(outgoing > config.export_capacity + 1e-9)
                or np.any(incoming > config.import_capacity + 1e-9)
                or not np.allclose(dispatched_inventory.sum(1) + in_transit, total_supply)):
            raise AssertionError("Dispatch violates physical constraints or conservation")
        available = dispatched_inventory + incoming
        consumed = np.minimum(available, config.demand)
        self.inventory = available - consumed
        if not np.allclose(self.inventory.sum(1) + consumed.sum(1), total_supply):
            raise AssertionError("Settlement does not conserve rice")
        unmet = np.asarray(config.demand) - consumed
        purchases, receipts, freight = config.price*incoming, config.price*outgoing, config.freight*incoming
        cost = purchases + freight - receipts
        loss = config.shortage_penalty*unmet + cost
        self.metrics = {
            "unmet_by_country": unmet, "domestic_cost_by_country": cost, "loss_by_country": loss,
            "purchase_cost_by_country": purchases, "sale_receipts_by_country": receipts,
            "freight_cost_by_country": freight, "consumed_by_country": consumed,
            "remaining_by_country": self.inventory.copy(), "regional_unmet": unmet.sum(1),
            "regional_loss": loss.sum(1), "regional_welfare": -loss.sum(1),
            "regional_domestic_cost": cost.sum(1), "commitments": self.pre_commitments.copy(),
            "spot_agreements": self.spot_commitments.copy(), "deliveries": self.commitments.copy(),
            "shipment_total": outgoing.sum(1), "advance_total": self.pre_commitments.sum((1, 2)),
        }


class CheckpointPolicy:
    """Archived actors; cache exact observation/mask queries without quantization."""

    def __init__(self, path, max_cache_entries=100_000):
        self.path = Path(path)
        self.checkpoint_sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.policy = load_policy(self.path)
        self.training_seed = int(_read_checkpoint(self.path)["training_seed"])
        self.config, self.treatment, self.agents = self.policy.config, self.policy.treatment, self.policy.agents
        self.num_actions = self.policy.models[self.agents[0]].actor[-1].out_features
        self.max_cache_entries = max_cache_entries
        self._cache = [dict() for _ in self.agents]
        self.inference_rows = 0

    @torch.no_grad()
    def country_probabilities(self, country, stage, observations, masks):
        x = np.ascontiguousarray(observations, dtype=np.float32)
        masks = np.ascontiguousarray(masks, dtype=bool)
        if x.ndim != 2 or masks.shape != (len(x), self.num_actions) or not masks.any(1).all():
            raise ValueError("Invalid observations or legal masks")
        packed = np.concatenate((x.view(np.uint8).reshape(len(x), -1), masks.view(np.uint8)), axis=1)
        keys = packed.view(np.dtype((np.void, packed.shape[1]))).reshape(-1)
        unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        key_bytes = [key.tobytes() for key in unique]
        cache = self._cache[country]
        missing = [i for i, key in enumerate(key_bytes) if key not in cache]
        probabilities = np.empty((len(unique), self.num_actions), dtype=np.float64)
        for i, key in enumerate(key_bytes):
            if key in cache:
                probabilities[i] = cache[key]
        for offset in range(0, len(missing), 8192):
            indices = np.asarray(missing[offset:offset+8192], dtype=np.int64)
            rows = first[indices]
            dist = self.policy.models[self.agents[country]].distribution(
                torch.from_numpy(x[rows]), torch.from_numpy(masks[rows]))
            values = dist.probs.numpy().astype(np.float64)
            values /= values.sum(1, keepdims=True)
            probabilities[indices] = values
            self.inference_rows += len(rows)
            for index, value in zip(indices, values):
                if len(cache) < self.max_cache_entries:
                    cache[key_bytes[index]] = value.copy()
        return probabilities[inverse]

    def probabilities(self, observations, masks, stage):
        return np.stack([self.country_probabilities(i, stage, observations[:, i], masks[:, i])
                         for i in range(len(self.agents))], axis=1)


class BlindPolicy:
    """Reference-fitted probability table conditional only on stage and legal mask."""

    def __init__(self, config, treatment, table, stage_means, metadata=None):
        self.config, self.treatment = config, treatment
        self.agents = list(config.countries)
        self.table = table
        self.stage_means = np.asarray(stage_means, dtype=float)
        self.num_actions = self.stage_means.shape[-1]
        self.metadata = metadata or {}
        self.counts = np.zeros((4, len(self.agents), 2**self.num_actions), dtype=np.int64)
        for stage in range(4):
            for country in range(len(self.agents)):
                for code, cell in self.table[stage][country].items():
                    self.counts[stage, country, code] = cell["count"]
        self.reset_coverage()

    def is_unseen(self, masks, stage):
        codes = mask_codes(masks)
        return self.counts[stage, np.arange(len(self.agents))[None, :], codes] == 0

    def reset_coverage(self):
        self._visits = defaultdict(int)
        self._fallbacks = defaultdict(int)
        self._uniform_fallbacks = defaultdict(int)

    def country_probabilities(self, country, stage, observations, masks):
        masks = np.asarray(masks, dtype=bool)
        if masks.ndim != 2 or masks.shape[1] != self.num_actions or not masks.any(1).all():
            raise ValueError("Invalid legal masks")
        codes = mask_codes(masks)
        probabilities = np.zeros(masks.shape, dtype=float)
        for code in np.unique(codes):
            selected = codes == code
            count = int(selected.sum())
            key = stage, country, int(code)
            self._visits[key] += count
            legal = masks[np.flatnonzero(selected)[0]]
            cell = self.table[stage][country].get(int(code))
            if cell is not None:
                p = np.asarray(cell["probabilities"], dtype=float).copy()
            else:
                self._fallbacks[key] += count
                p = self.stage_means[stage, country].copy()
            p *= legal
            if p.sum() <= 0:
                self._uniform_fallbacks[key] += count
                p = legal.astype(float)
            p /= p.sum()
            probabilities[selected] = p
        return probabilities

    def probabilities(self, observations, masks, stage):
        return np.stack([self.country_probabilities(i, stage, observations[:, i], masks[:, i])
                         for i in range(len(self.agents))], axis=1)

    def coverage_report(self):
        cells = []
        for stage in range(4):
            for country, name in enumerate(self.agents):
                codes = set(self.table[stage][country])
                codes |= {code for s, c, code in self._visits if s == stage and c == country}
                for code in sorted(codes):
                    cell = self.table[stage][country].get(code)
                    key = stage, country, code
                    cells.append({"stage": stage, "country": name, "mask_code": code,
                                  "reference_count": cell["count"] if cell else 0,
                                  "reference_weight": cell["weight"] if cell else 0.0,
                                  "evaluation_visits": self._visits[key],
                                  "fallback_visits": self._fallbacks[key],
                                  "uniform_fallback_visits": self._uniform_fallbacks[key]})
        return {"cells": cells, "evaluation_visits": sum(self._visits.values()),
                "fallback_visits": sum(self._fallbacks.values()),
                "uniform_fallback_visits": sum(self._uniform_fallbacks.values())}

    def to_dict(self):
        return {"format_version": 1, "config": asdict(self.config), "treatment": self.treatment,
                "table": self.table, "stage_means": self.stage_means.tolist(), "metadata": self.metadata,
                "fallback": "country-stage reference probability mean restricted to legal codes; uniform if zero"}

    @classmethod
    def from_dict(cls, payload):
        table = [[{int(code): cell for code, cell in country.items()} for country in stage]
                 for stage in payload["table"]]
        return cls(Config(**payload["config"]), payload["treatment"], table,
                   payload["stage_means"], payload.get("metadata"))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n")
        temp.replace(path)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


def rollout(policy, scenarios, uniforms, mode="sample", record=False, diagnostic_policy=None):
    """Return per-season metrics/actions; optionally record probabilities and masks.

    ``diagnostic_policy`` is evaluated on the executing policy's visited states.
    Its total-variation distance is descriptive; it never changes the actions.
    """
    if mode not in ("sample", "argmax"):
        raise ValueError(mode)
    uniforms = np.asarray(uniforms)
    n = len(policy.config.countries)
    if uniforms.shape != (len(scenarios), 4, n):
        raise ValueError("Uniforms must have shape [episodes, 4, countries]")
    env = VectorEnv(policy.config, policy.treatment, scenarios)
    actions = np.empty((len(scenarios), 4, n), dtype=np.int64)
    masks_log, probabilities_log, tv_log = [], [], []
    for stage in range(4):
        observations, masks = env.observations(), env.masks()
        probabilities = policy.probabilities(observations, masks, stage)
        if np.any(probabilities[~masks] != 0) or not np.allclose(probabilities.sum(2), 1):
            raise AssertionError("Policy returned an invalid masked distribution")
        selected = probabilities.argmax(2) if mode == "argmax" else inverse_cdf(probabilities, uniforms[:, stage])
        actions[:, stage] = selected
        if record:
            masks_log.append(masks)
            probabilities_log.append(probabilities)
        if diagnostic_policy is not None:
            control = diagnostic_policy.probabilities(observations, masks, stage)
            tv_log.append(np.abs(probabilities - control).sum(2) / 2)
        env.step(selected)
    result = {"metrics": env.metrics, "actions": actions}
    if record:
        result.update(masks=np.stack(masks_log, 1), probabilities=np.stack(probabilities_log, 1))
    if diagnostic_policy is not None:
        result["tv"] = np.stack(tv_log, 1)
    return result


def fit_blind(policy, scenarios, uniforms, weights=None):
    """Fit probability means on independent learned on-policy reference seasons.

    E2's protocol draws reference scenarios IID from their true weights, therefore
    calls this with ``weights=None``. Optional weights are for explicit diagnostic
    callers only; applying support weights again to IID references would be wrong.
    """
    result = rollout(policy, scenarios, uniforms, mode="sample", record=True)
    probabilities, masks = result["probabilities"], result["masks"]
    weights = np.ones(len(scenarios)) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != (len(scenarios),) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid reference weights")
    table, stage_means = [], []
    for stage in range(4):
        stage_table, means = [], []
        for country in range(len(policy.config.countries)):
            p = probabilities[:, stage, country]
            codes = mask_codes(masks[:, stage, country])
            country_table = {}
            for code in np.unique(codes):
                selected = codes == code
                weight = float(weights[selected].sum())
                if weight:
                    country_table[int(code)] = {"count": int(selected.sum()), "weight": weight,
                        "probabilities": np.average(p[selected], axis=0, weights=weights[selected]).tolist()}
            stage_table.append(country_table)
            means.append(np.average(p, axis=0, weights=weights).tolist())
        table.append(stage_table)
        stage_means.append(means)
    return BlindPolicy(policy.config, policy.treatment, table, stage_means,
                       {"reference_episodes": len(scenarios), "reference_weight": float(weights.sum()),
                        "checkpoint_sha256": getattr(policy, "checkpoint_sha256", None),
                        "fit": "mean actor probability vectors, not action frequencies"})
