"""A four-decision, explicitly conserved rice trading season.

Quantities are thousand metric tonnes (kt). Money is an arbitrary experimental
cost unit, not a currency. There is no credit constraint or default option.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv


@dataclass(frozen=True)
class Config:
    stocks: tuple[float, ...] = (12.0, 12.0, 15.0)
    normal_harvest: tuple[float, ...] = (12.0, 12.0, 12.0)
    demand: tuple[float, ...] = (22.0, 23.0, 24.0)
    countries: tuple[str, ...] = ("Indonesia", "Philippines", "Thailand")
    quantities: tuple[float, ...] = (2.0, 4.0)
    export_capacity: float = 6.0
    import_capacity: float = 8.0
    price: float = 1.0
    freight: float = 0.1
    shortage_penalty: float = 10.0
    observation_scale: float = 30.0

    def __post_init__(self):
        n = len(self.stocks)
        if n < 2 or len(self.normal_harvest) != n or len(self.demand) != n:
            raise ValueError("Stocks, harvest and demand need the same >=2 countries")
        if len(self.countries) != n:
            if self.countries == ("Indonesia", "Philippines", "Thailand") and n == 2:
                object.__setattr__(self, "countries", ("Indonesia", "Philippines"))
            else:
                raise ValueError("Country names must match stocks")
        if len(set(self.countries)) != n:
            raise ValueError("Country names must be distinct")
        if any(x < 0 for x in (*self.stocks, *self.normal_harvest, *self.demand)):
            raise ValueError("Physical quantities cannot be negative")
        if not self.quantities or any(q <= 0 for q in self.quantities):
            raise ValueError("Offer quantities must be positive")
        if self.export_capacity < 0 or self.import_capacity < 0:
            raise ValueError("Transport capacities cannot be negative")
        if self.observation_scale <= 0:
            raise ValueError("Observation scale must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_scenario(seed: int, n: int = 3, regime: str | None = None) -> dict:
    """Draw exogenous losses independently of treatment and action randomness.

    In the correlated regime two or three countries are hit (all countries
    for n=2). The forecast predicts only whether one's own country is hit;
    each binary prediction is independently correct with probability 0.75.
    """
    if n < 2:
        raise ValueError("At least two countries are required")
    rng = np.random.default_rng(int(seed))
    if regime is None:
        regime = str(rng.choice(["localized", "correlated"]))
    if regime not in ("localized", "correlated"):
        raise ValueError(f"Unknown shock regime: {regime}")
    count = 1 if regime == "localized" else int(rng.integers(2, min(3, n) + 1))
    hit = np.zeros(n, dtype=bool)
    hit[rng.choice(n, size=count, replace=False)] = True
    losses = np.where(hit, rng.choice([6.0, 10.0], size=n), 0.0)
    forecasts = np.logical_xor(hit, rng.random(n) >= 0.75).astype(int)
    return {"seed": int(seed), "regime": regime,
            "losses": losses.tolist(), "forecasts": forecasts.tolist()}


class RiceReserveEnv(ParallelEnv):
    """Decentralized governments offer, accept, reveal, offer and accept.

    A legal offer proposes a single partner and quantity. At acceptance, a
    country selects any feasible subset of offers addressed to it. Zero is
    always decline/no offer. Acceptance reserves current rice and seasonal
    transport capacity. No harvest, expected harvest or incoming delivery can
    back a pre-harvest obligation. Contracts cannot be cancelled.
    """

    metadata = {"name": "rice_reserve_v0", "render_modes": ["ansi"],
                "is_parallelizable": True}
    phases = ("pre_offer", "pre_accept", "spot_offer", "spot_accept")

    def __init__(self, config: Config | None = None, treatment: str = "advance",
                 record_trace: bool = True, render_mode: str | None = None,
                 check_invariants: bool = True):
        if treatment not in ("advance", "spot"):
            raise ValueError("treatment must be 'advance' or 'spot'")
        self.config = config or Config()
        self.treatment = treatment
        self.record_trace = record_trace
        self.check_invariants = check_invariants
        self.render_mode = render_mode
        self.n = len(self.config.stocks)
        self.possible_agents = list(self.config.countries)
        self.agent_index = {name: i for i, name in enumerate(self.possible_agents)}
        self.partners = [[j for j in range(self.n) if j != i] for i in range(self.n)]
        self.num_actions = max(1 + len(self.config.quantities) * (self.n - 1),
                               2 ** (self.n - 1))
        self._offer_candidates = [
            [(1 + p * len(self.config.quantities) + k, j, q)
             for p, j in enumerate(self.partners[i])
             for k, q in enumerate(self.config.quantities)] for i in range(self.n)]
        self._accept_sellers = [
            [[j for bit, j in enumerate(self.partners[i]) if a & (1 << bit)]
             for a in range(2 ** (self.n - 1))] for i in range(self.n)]
        self._incoming_slice = slice(6 + 4 * self.n + self.n**2,
                                     6 + 5 * self.n + self.n**2)
        self.observation_feature_names = self._feature_names()
        self.observation_spaces = {
            a: spaces.Dict({
                "observation": spaces.Box(-np.inf, np.inf,
                                          (len(self.observation_feature_names),),
                                          dtype=np.float32),
                "action_mask": spaces.MultiBinary(self.num_actions),
            }) for a in self.possible_agents
        }
        self.action_spaces = {a: spaces.Discrete(self.num_actions)
                              for a in self.possible_agents}
        self.agents: list[str] = []

    def _feature_names(self):
        names = [f"phase_{p}" for p in self.phases] + ["own_forecast", "harvest_known"]
        for field in ("inventory", "demand", "normal_harvest", "revealed_loss"):
            names += [f"{field}_{a}" for a in self.possible_agents]
        names += [f"commitment_{a}_to_{b}" for a in self.possible_agents
                  for b in self.possible_agents]
        for field in ("incoming_offer", "export_used", "import_used"):
            names += [f"{field}_{a}" for a in self.possible_agents]
        return names

    @property
    def phase(self):
        return self.phases[self.stage] if self.stage < 4 else "terminal"

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def encode_offer(self, seller: int, buyer: int, quantity: float) -> int:
        return 1 + self.partners[seller].index(buyer) * len(self.config.quantities) + list(
            self.config.quantities).index(quantity)

    def decode_offer(self, seller: int, action: int) -> tuple[int, float] | None:
        if action == 0:
            return None
        p, q = divmod(action - 1, len(self.config.quantities))
        return self.partners[seller][p], self.config.quantities[q]

    def reset(self, seed=None, options=None):
        self.np_random = np.random.default_rng(seed)
        scenario = (options or {}).get("scenario")
        if scenario is None:
            scenario_seed = int(seed) if seed is not None else int(
                self.np_random.integers(0, 2**31))
            scenario = make_scenario(scenario_seed, self.n)
        self.scenario = dict(scenario)
        self.losses = np.asarray(scenario["losses"], dtype=float).copy()
        self.forecasts = np.asarray(scenario["forecasts"], dtype=int).copy()
        if self.losses.shape != (self.n,) or self.forecasts.shape != (self.n,):
            raise ValueError("Scenario dimension does not match countries")
        if np.any(self.losses < 0) or np.any(self.losses > self.config.normal_harvest):
            raise ValueError("Loss must lie between zero and normal harvest")
        if np.any((self.forecasts != 0) & (self.forecasts != 1)):
            raise ValueError("Forecasts must be binary")
        self.agents = self.possible_agents.copy()
        self.stage = 0
        self._mask_cache = {}
        self.harvest_known = False
        self.inventory = np.array(self.config.stocks, dtype=float)
        self.harvested = np.zeros(self.n)
        self.consumed = np.zeros(self.n)
        self.reserved = np.zeros(self.n)
        self.export_used = np.zeros(self.n)
        self.import_used = np.zeros(self.n)
        self.offers = np.zeros((self.n, self.n))
        self.commitments = np.zeros((self.n, self.n))
        self.pre_commitments = np.zeros((self.n, self.n))
        self.spot_commitments = np.zeros((self.n, self.n))
        self.deliveries = np.zeros((self.n, self.n))
        self.contracts: list[dict] = []
        self.shipments: list[dict] = []
        self.purchases = np.zeros(self.n)
        self.sale_receipts = np.zeros(self.n)
        self.freight_cost = np.zeros(self.n)
        self.metrics: dict = {}
        self.trace: list[dict] = []
        for i, a in enumerate(self.agents):
            self.action_spaces[a].seed(None if seed is None else int(seed) + i)
        self._event("start", time=0, treatment=self.treatment)
        return self._observations(), {a: {} for a in self.agents}

    def action_mask(self, agent):
        i = self.agent_index[agent] if isinstance(agent, str) else int(agent)
        if i in self._mask_cache:
            return self._mask_cache[i].copy()
        mask = np.zeros(self.num_actions, dtype=np.int8)
        mask[0] = 1
        if self.stage >= 4 or (self.treatment == "spot" and self.stage < 2):
            self._mask_cache[i] = mask
            return mask.copy()
        if self.stage % 2 == 0:
            available = min(self.inventory[i] - self.reserved[i],
                            self.config.export_capacity - self.export_used[i])
            for code, j, q in self._offer_candidates[i]:
                if q <= available + 1e-9 and q <= (
                        self.config.import_capacity - self.import_used[j]) + 1e-9:
                    mask[code] = 1
        else:
            for action in range(1, 2 ** (self.n - 1)):
                selected = self._accept_sellers[i][action]
                if all(self.offers[j, i] > 0 for j in selected) and sum(
                        self.offers[j, i] for j in selected) <= (
                        self.config.import_capacity - self.import_used[i]) + 1e-9:
                    mask[action] = 1
        self._mask_cache[i] = mask
        return mask.copy()

    def _observation_template(self):
        """Public features are identical across national observations."""
        stage = np.zeros(4)
        if self.stage < 4:
            stage[self.stage] = 1
        scale = self.config.observation_scale
        physical = np.concatenate([
            self.inventory, self.config.demand, self.config.normal_harvest,
            self.losses if self.harvest_known else np.zeros(self.n),
            self.commitments.ravel(), np.zeros(self.n),
            self.export_used, self.import_used,
        ]) / scale
        return np.concatenate([stage, [0, float(self.harvest_known)], physical]).astype(np.float32)

    def observe(self, agent, _template=None):
        i = self.agent_index[agent]
        values = self._observation_template() if _template is None else _template.copy()
        values[4] = self.forecasts[i]
        values[self._incoming_slice] = self.offers[:, i] / self.config.observation_scale
        return {"observation": values, "action_mask": self.action_mask(i)}

    def _observations(self):
        template = self._observation_template()
        return {a: self.observe(a, template) for a in self.agents}

    def assert_invariants(self):
        """Audit physical stocks, binding promises, transport, and money."""
        in_transit = sum(s["quantity"] for s in self.shipments
                         if s["status"] == "in_transit")
        supply = sum(self.config.stocks) + self.harvested.sum()
        accounted = self.inventory.sum() + in_transit + self.consumed.sum()
        assert np.isclose(supply, accounted), (supply, accounted)
        assert np.all(self.inventory >= -1e-9)
        assert np.all(self.reserved >= -1e-9)
        assert np.all(self.reserved <= self.inventory + 1e-9)
        pending = np.zeros(self.n)
        for c in self.contracts:
            if c["status"] == "signed":
                pending[c["seller"]] += c["quantity"]
        assert np.allclose(self.reserved, pending)
        assert np.all(self.export_used <= self.config.export_capacity + 1e-9)
        assert np.all(self.import_used <= self.config.import_capacity + 1e-9)
        assert np.allclose(self.commitments.sum(axis=1), self.export_used)
        assert np.allclose(self.commitments.sum(axis=0), self.import_used)
        assert np.isclose(self.purchases.sum(), self.sale_receipts.sum())

    def _event(self, kind, time, **details):
        if self.check_invariants:
            self.assert_invariants()
        if self.record_trace:
            self.trace.append({"event": kind, "time": time, "phase": self.phase,
                               **details, "inventory": self.inventory.tolist(),
                               "reserved": self.reserved.tolist(),
                               "in_transit": sum(s["quantity"] for s in self.shipments
                                                 if s["status"] == "in_transit"),
                               "consumed": self.consumed.tolist()})

    def _sign(self, seller, buyer, quantity, market):
        self.reserved[seller] += quantity
        self.export_used[seller] += quantity
        self.import_used[buyer] += quantity
        self.commitments[seller, buyer] += quantity
        matrix = self.pre_commitments if market == "advance" else self.spot_commitments
        matrix[seller, buyer] += quantity
        contract = {"id": len(self.contracts), "seller": seller, "buyer": buyer,
                    "quantity": float(quantity), "market": market, "status": "signed",
                    "accepted_time": 0 if market == "advance" else 1}
        self.contracts.append(contract)
        self._event("contract", time=contract["accepted_time"], contract=dict(contract))

    def step(self, actions):
        if not self.agents:
            return {}, {}, {}, {}, {}
        if set(actions) != set(self.agents):
            raise ValueError("Provide one action for every live country")
        for a, action in actions.items():
            if not self.action_spaces[a].contains(action) or not self.action_mask(a)[action]:
                raise ValueError(f"Illegal {self.phase} action for {a}: {action}")
        rewards = {a: 0.0 for a in self.agents}
        if self.stage % 2 == 0:
            self.offers[:] = 0
            for a in self.agents:
                i = self.agent_index[a]
                decoded = self.decode_offer(i, int(actions[a]))
                if decoded is not None:
                    j, q = decoded
                    self.offers[i, j] = q
                self._event("offer" if decoded else "no_offer", time=self.stage // 2,
                            country=i, buyer=decoded[0] if decoded else None,
                            quantity=float(decoded[1]) if decoded else 0.0,
                            action=int(actions[a]))
        else:
            market = "advance" if self.stage == 1 else "spot"
            for a in self.agents:
                i = self.agent_index[a]
                selected = int(actions[a])
                for bit, seller in enumerate(self.partners[i]):
                    q = self.offers[seller, i]
                    if q > 0:
                        if selected & (1 << bit):
                            self._sign(seller, i, q, market)
                        else:
                            self._event("decline", time=self.stage // 2,
                                        seller=seller, buyer=i, quantity=float(q), market=market)
            self.offers[:] = 0
            if self.stage == 1:
                self.harvested = np.asarray(self.config.normal_harvest) - self.losses
                self.inventory += self.harvested
                self.harvest_known = True
                self._event("harvest", time=1, losses=self.losses.tolist(),
                            harvest=self.harvested.tolist())
            else:
                self._settle()
                rewards = {a: -self.metrics["loss_by_country"][i]
                           for i, a in enumerate(self.agents)}
        self.stage += 1
        self._mask_cache.clear()
        terminated = self.stage == 4
        observations = self._observations()
        terminations = {a: terminated for a in self.agents}
        truncations = {a: False for a in self.agents}
        infos = {a: ({"metrics": self.metrics} if terminated else {}) for a in self.agents}
        if terminated:
            self.agents = []
        return observations, rewards, terminations, truncations, infos

    def _settle(self):
        # Dispatch every reserved tonne before processing any arrival. Incoming
        # rice cannot be used to back an outgoing promise in this season.
        for c in self.contracts:
            i, j, q = c["seller"], c["buyer"], c["quantity"]
            self.inventory[i] -= q
            self.reserved[i] -= q
            c["status"] = "dispatched"
            c["dispatch_time"] = 2
            shipment = {"contract_id": c["id"], "seller": i, "buyer": j,
                        "quantity": q, "market": c["market"], "dispatch_time": 2,
                        "arrival_time": 3, "status": "in_transit"}
            self.shipments.append(shipment)
            self._event("dispatch", time=2, shipment=dict(shipment))
        for s in self.shipments:
            i, j, q = s["seller"], s["buyer"], s["quantity"]
            self.inventory[j] += q
            self.deliveries[i, j] += q
            self.purchases[j] += self.config.price * q
            self.sale_receipts[i] += self.config.price * q
            self.freight_cost[j] += self.config.freight * q
            s["status"] = "delivered"
            c = self.contracts[s["contract_id"]]
            c["status"] = "delivered"
            c["arrival_time"] = 3
            self._event("arrival", time=3, shipment=dict(s))
        self.consumed = np.minimum(self.inventory, self.config.demand)
        self.inventory -= self.consumed
        unmet = np.asarray(self.config.demand) - self.consumed
        cost = self.purchases + self.freight_cost - self.sale_receipts
        loss = self.config.shortage_penalty * unmet + cost
        self.metrics = {
            "unmet_by_country": unmet.tolist(),
            "domestic_cost_by_country": cost.tolist(),
            "loss_by_country": loss.tolist(),
            "purchase_cost_by_country": self.purchases.tolist(),
            "sale_receipts_by_country": self.sale_receipts.tolist(),
            "freight_cost_by_country": self.freight_cost.tolist(),
            "consumed_by_country": self.consumed.tolist(),
            "remaining_by_country": self.inventory.tolist(),
            "regional_unmet": float(unmet.sum()),
            "regional_loss": float(loss.sum()),
            "regional_welfare": float(-loss.sum()),
            "regional_domestic_cost": float(cost.sum()),
            "commitments": self.pre_commitments.tolist(),
            "spot_agreements": self.spot_commitments.tolist(),
            "deliveries": self.deliveries.tolist(),
            "shipment_total": float(self.deliveries.sum()),
            "advance_total": float(self.pre_commitments.sum()),
        }
        self._event("consumption", time=4, unmet=unmet.tolist(), metrics=self.metrics)

    def render(self):
        return f"{self.phase}: inventory={self.inventory.tolist()}, reserved={self.reserved.tolist()}"

    def close(self):
        pass


def parallel_env(**kwargs):
    return RiceReserveEnv(**kwargs)
