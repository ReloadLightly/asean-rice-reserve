"""Observable reserve rules and an exact physical regional benchmark.

The planner can allocate centrally and therefore relaxes voluntary consent and
the number of messages; its information and physical resource limits are stated
in docs/baselines.md. It is not a bargaining equilibrium.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np

from .env import Config, RiceReserveEnv


class SelfInsurance:
    """Use own stocks and harvests, declining every trade."""

    def actions(self, observations: dict) -> dict[str, int]:
        return {agent: 0 for agent in observations}


class ThresholdPolicy:
    """A deterministic rule whose only changing input is each agent's view.

    The local risk prior is the experiment's equal mixture of localized and
    correlated regimes, not privileged knowledge of the episode's actual regime.
    The standard three-country prior is 7/12, with equally likely 6/10 kt losses
    conditional on a hit. No other agent's private forecast is read.
    """

    def __init__(self, config: Config, treatment: str, threshold: float = 0):
        self.config = config
        self.treatment = treatment
        self.threshold = float(threshold)
        # This unstarted environment supplies only the static observation and
        # action schema. The rule never reads episode state from an environment.
        schema = RiceReserveEnv(config, treatment, record_trace=False)
        self.features = {name: j for j, name in enumerate(schema.observation_feature_names)}
        self.partners = schema.partners
        self.n = len(config.countries)
        correlated_hits = (2 + min(3, self.n)) / 2
        self.hit_prior = (1 + correlated_hits) / (2 * self.n)

    def _decode(self, observation: dict) -> dict:
        values = np.asarray(observation["observation"], dtype=float)
        scale = self.config.observation_scale
        countries = self.config.countries

        def field(prefix):
            return np.array([values[self.features[f"{prefix}_{a}"]] * scale
                            for a in countries])

        commitments = np.array([
            [values[self.features[f"commitment_{a}_to_{b}"]] * scale for b in countries]
            for a in countries
        ])
        return {
            "stage": int(np.argmax(values[:4])),
            "forecast": int(round(values[self.features["own_forecast"]])),
            "known": bool(values[self.features["harvest_known"]] > 0.5),
            "inventory": field("inventory"),
            "demand": field("demand"),
            "normal_harvest": field("normal_harvest"),
            "commitments": commitments,
            "incoming_offer": field("incoming_offer"),
            "mask": np.asarray(observation["action_mask"], dtype=bool),
        }

    def _hit_posterior(self, forecast: int) -> float:
        hit_likelihood = 0.75 if forecast else 0.25
        safe_likelihood = 1 - hit_likelihood
        numerator = self.hit_prior * hit_likelihood
        return numerator / (numerator + (1 - self.hit_prior) * safe_likelihood)

    def _expected_unmet(self, base_supply: float, demand: float,
                        known: bool, forecast: int) -> float:
        if known:
            return max(0.0, demand - base_supply)
        p = self._hit_posterior(forecast)
        return ((1 - p) * max(0.0, demand - base_supply)
                + p / 2 * max(0.0, demand - base_supply + 6)
                + p / 2 * max(0.0, demand - base_supply + 10))

    def action(self, agent: str, observation: dict) -> int:
        """Decide for one country without inspecting another country's view."""
        i = self.config.countries.index(agent)
        state = self._decode(observation)
        if state["mask"].sum() == 1:
            return 0
        committed = state["commitments"]
        base = state["inventory"] - committed.sum(axis=1) + committed.sum(axis=0)
        if not state["known"]:
            base += state["normal_harvest"]

        if state["stage"] % 2 == 0:
            own_expected = base[i]
            if not state["known"]:
                own_expected -= 8 * self._hit_posterior(state["forecast"])
            sale_surplus = own_expected - state["demand"][i] - self.threshold
            gaps = state["demand"] - base
            candidates = sorted(self.partners[i], key=lambda j: (-gaps[j], j))
            for j in candidates:
                if state["known"] and gaps[j] <= 1e-5:
                    continue
                for q in sorted(self.config.quantities, reverse=True):
                    action = (1 + self.partners[i].index(j) * len(self.config.quantities)
                              + self.config.quantities.index(q))
                    if q <= sale_surplus + 1e-5 and state["mask"][action]:
                        return action
            return 0

        best_action, best_cost = 0, float("inf")
        for action in np.flatnonzero(state["mask"]):
            bought = sum(state["incoming_offer"][j]
                         for bit, j in enumerate(self.partners[i])
                         if int(action) & (1 << bit))
            cost = self.config.shortage_penalty * self._expected_unmet(
                base[i] + bought, state["demand"][i],
                state["known"], state["forecast"])
            cost += (self.config.price + self.config.freight) * bought
            if cost < best_cost - 1e-5:
                best_action, best_cost = int(action), cost
        return best_action

    def actions(self, observations: dict) -> dict[str, int]:
        return {a: self.action(a, view) for a, view in observations.items()}


@lru_cache(maxsize=32)
def _feasible_transport(n: int, export_capacity: float,
                        import_capacity: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate 2 kt directed flows, in lexicographic order, once per config."""
    if n > 3:
        raise ValueError("Exact enumeration is intended for two or three countries")
    edges = [(i, j) for i in range(n) for j in range(n) if i != j]
    levels = np.arange(0, export_capacity + 1e-9, 2.0)
    candidates = np.asarray(list(product(levels, repeat=len(edges))), dtype=float)
    matrices = np.zeros((len(candidates), n, n))
    for k, (i, j) in enumerate(edges):
        matrices[:, i, j] = candidates[:, k]
    outgoing = matrices.sum(axis=2)
    incoming = matrices.sum(axis=1)
    valid = (outgoing <= export_capacity + 1e-9).all(axis=1)
    valid &= (incoming <= import_capacity + 1e-9).all(axis=1)
    return matrices[valid], outgoing[valid], incoming[valid]


@lru_cache(maxsize=4096)
def _optimal_flows(supply: tuple[float, ...], demand: tuple[float, ...],
                   export_capacity: float, import_capacity: float,
                   shortage_penalty: float, freight: float) -> tuple[tuple[float, ...], ...]:
    flows, outgoing, incoming = _feasible_transport(len(supply), export_capacity,
                                                   import_capacity)
    # Every shipment is dispatched before any arrives: incoming rice cannot
    # support an outgoing shipment in the same wave.
    valid = (outgoing <= np.asarray(supply) + 1e-9).all(axis=1)
    flows, outgoing, incoming = flows[valid], outgoing[valid], incoming[valid]
    unmet = np.maximum(0, np.asarray(demand) - np.asarray(supply) + outgoing - incoming)
    objective = shortage_penalty * unmet.sum(axis=1) + freight * outgoing.sum(axis=1)
    minimum = objective.min()
    best = int(np.flatnonzero(np.isclose(objective, minimum, atol=1e-9, rtol=0))[0])
    return tuple(tuple(float(q) for q in row) for row in flows[best])


def planner_metrics(config: Config, scenario: dict) -> dict:
    """Exact centralized optimum with observed harvests and physical constraints.

    The return uses the environment's terminal metric schema. All shipments
    are arranged after the shock, dispatched at time 2, delivered at time 3,
    and available for domestic service at time 4. Price transfers cancel from
    its regional objective; individual fiscal consequences remain in metrics.
    """
    supply = np.asarray(config.stocks, dtype=float) + np.asarray(config.normal_harvest)
    losses = np.asarray(scenario["losses"], dtype=float)
    if losses.shape != supply.shape or np.any(losses < 0) or np.any(
            losses > np.asarray(config.normal_harvest)):
        raise ValueError("Scenario has invalid loss quantities")
    supply -= losses
    flows = np.asarray(_optimal_flows(tuple(supply), tuple(config.demand),
                                      config.export_capacity, config.import_capacity,
                                      config.shortage_penalty, config.freight))
    outgoing, incoming = flows.sum(axis=1), flows.sum(axis=0)
    final_supply = supply - outgoing + incoming
    consumed = np.minimum(final_supply, config.demand)
    unmet = np.asarray(config.demand) - consumed
    purchases, receipts = config.price * incoming, config.price * outgoing
    freight = config.freight * incoming
    costs = purchases + freight - receipts
    loss = config.shortage_penalty * unmet + costs
    return {
        "unmet_by_country": unmet.tolist(),
        "domestic_cost_by_country": costs.tolist(),
        "loss_by_country": loss.tolist(),
        "purchase_cost_by_country": purchases.tolist(),
        "sale_receipts_by_country": receipts.tolist(),
        "freight_cost_by_country": freight.tolist(),
        "consumed_by_country": consumed.tolist(),
        "remaining_by_country": (final_supply - consumed).tolist(),
        "regional_unmet": float(unmet.sum()),
        "regional_loss": float(loss.sum()),
        "regional_welfare": float(-loss.sum()),
        "regional_domestic_cost": float(costs.sum()),
        "commitments": np.zeros_like(flows).tolist(),
        "spot_agreements": flows.tolist(),
        "deliveries": flows.tolist(),
        "shipment_total": float(flows.sum()),
        "advance_total": 0.0,
    }
