"""E4's finite rice procurement game, with explicit origins and delivery dates.

Physical quantities are integer lots of 5,000 metric tonnes. Monetary metrics
and terminal rewards are US dollars. A signed reservation is not a sale; a sale
is not a departure; a departure is not an arrival. Both countries act only on
their own observation. No future requirement or private counterpart stock is
included in an observation or state key.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import random


DELAYS = (0, 7, 21, 42)
STAGES = ("vn_offer", "ph_sign", "vn_list0", "ph_order0",
          "ph_call7", "vn_list7", "ph_order7")
ACTORS = ("VN", "PH", "VN", "PH", "PH", "VN", "PH")


@dataclass(frozen=True)
class Config:
    lot_tonnes: int = 5000
    external_initial_lots: int = 3
    max_offer_lots: int = 2
    max_listing_lots: int = 2
    procurement_cap_lots: int = 3
    reveal_day: int = 7
    deadline_day: int = 21
    horizon_day: int = 70
    base_dispatch_days: int = 1
    vn_price_per_tonne: int = 480
    ph_landed_price_per_tonne: int = 500
    vn_export_cost_per_tonne: int = 400
    vn_storage_cost_per_signed_tonne: int = 5
    ph_backlog_per_tonne_day: int = 12
    ph_deadline_penalty_per_tonne: int = 700
    ph_terminal_penalty_per_tonne: int = 800
    vn_shortage_penalty_per_tonne: int = 900


@dataclass(frozen=True)
class Scenario:
    ph_stock: int
    ph_requirement: int
    ph_warning: int
    vn_stock: int
    vn_claim: int
    transit: int

    def __post_init__(self):
        domains = ((self.ph_stock, (0, 1)), (self.ph_requirement, (1, 3)),
                   (self.ph_warning, (0, 1)), (self.vn_stock, (2, 3)),
                   (self.vn_claim, (1, 2)), (self.transit, (5, 9)))
        if any(value not in domain for value, domain in domains):
            raise ValueError("Scenario is outside the fixed E4 support")

    @classmethod
    def sample(cls, rng):
        """Draw independent physical bits and a 75%-accurate private warning.

        Works with ``random.Random`` or NumPy Generator. Draw order is stock,
        requirement, warning accuracy, Vietnamese stock, claim, and transit.
        """
        bit = (lambda: rng.randrange(2)) if hasattr(rng, "randrange") else (lambda: int(rng.integers(2)))
        ph_stock, high = bit(), bit()
        warning = high if rng.random() < .75 else 1 - high
        return cls(ph_stock, 1 + 2 * high, warning, 2 + bit(), 1 + bit(), 5 + 4 * bit())


class Env:
    """Seven scalar decisions followed by automatic physical settlement.

    Use ``observe`` and ``state_key`` only for the acting country. The complete
    scenario and trace exist for audit, not as policy inputs. Training may turn
    off assertions and trace allocation; this never changes the transitions.
    """

    def __init__(self, regime="standby", extra_delay=0, scenario=None,
                 record_trace=False, check_invariants=True, config=None):
        if regime not in ("commercial", "standby"):
            raise ValueError("regime must be 'commercial' or 'standby'")
        if extra_delay not in DELAYS:
            raise ValueError("extra_delay must be one of 0, 7, 21, 42 days")
        self.config = config or Config()
        self.regime = regime
        self.extra_delay = int(extra_delay)
        self.record_trace = bool(record_trace)
        self.check_invariants = bool(check_invariants)
        self.reset(scenario or Scenario.sample(random.Random(0)))

    def reset(self, scenario, extra_delay=None):
        if isinstance(scenario, dict):
            scenario = Scenario(**scenario)
        if not isinstance(scenario, Scenario):
            raise TypeError("reset requires a Scenario or its field dictionary")
        if extra_delay is not None:
            if extra_delay not in DELAYS:
                raise ValueError("Unknown additional commercial delay")
            self.extra_delay = int(extra_delay)
        self.scenario = scenario
        self.day = 0
        self.stage_index = 0
        self.done = False
        self.revealed = False
        self.offer = 0
        self.signed_initial = 0
        self.signed = 0
        self.called = 0
        self.released = 0
        self.listed = 0
        self.vn_stock = scenario.vn_stock
        self.external_stock = self.config.external_initial_lots
        self.ph_stock = scenario.ph_stock
        self.ph_remaining = None
        self.ph_consumed = 0
        self.vn_consumed = 0
        self.vn_shortage = 0
        self.vn_sold = 0
        self.external_sold = 0
        self.vn_exported = 0
        self.external_exported = 0
        self.ph_ordered = 0
        self.ph_ordinary_ordered = 0
        self.ph_received = 0
        self.ph_received_by_deadline = 0
        self.ph_purchase_cost = 0
        self.vn_receipts = 0
        self.vn_export_cost = 0
        self.vn_storage_cost = 0
        self.ph_tonne_days = 0
        self.deadline_shortage = None
        self.shipments = []
        self.trace = []
        self.rewards = {}
        self.metrics = {}
        if self.record_trace:
            self._event("initial", config=asdict(self.config), scenario=asdict(scenario),
                        regime=self.regime, extra_delay=self.extra_delay)
        elif self.check_invariants:
            self.assert_invariants()
        return self.observe()

    @property
    def stage(self):
        return STAGES[self.stage_index] if not self.done else "terminal"

    @property
    def actor(self):
        return ACTORS[self.stage_index] if not self.done else None

    def _awaiting_dispatch(self, origin):
        return sum(s["lots"] for s in self.shipments
                   if s["origin"] == origin and s["status"] == "sold")

    @property
    def vn_free(self):
        return self.vn_stock - self.signed - self._awaiting_dispatch("VN")

    @property
    def external_free(self):
        return self.external_stock - self._awaiting_dispatch("external")

    @property
    def legal_actions(self):
        if self.done:
            return ()
        if self.stage_index == 0:
            limit = min(self.config.max_offer_lots, self.vn_free) if self.regime == "standby" else 0
        elif self.stage_index == 1:
            limit = int(self.offer > 0)
        elif self.stage_index in (2, 5):
            limit = min(self.config.max_listing_lots, self.vn_free)
        elif self.stage_index in (3, 6):
            cap = self.config.procurement_cap_lots - (self.called if self.stage_index == 6 else 0)
            limit = min(cap, self.listed + self.external_free)
        else:
            limit = self.signed
        return tuple(range(limit + 1))

    def _pipeline(self, country):
        return [{"lots": s["lots"], "eta": s["arrival_day"],
                 "dispatch_day": s["dispatch_day"], "status": s["status"],
                 "channel": s["channel"], "origin": s["origin"]}
                for s in self.shipments if s["status"] != "received"
                and (country == "PH" or s["origin"] == "VN")]

    def observe(self):
        if self.done:
            return None
        observation = {
            "country": self.actor, "stage": self.stage, "day": self.day,
            "regime": self.regime, "extra_delay": self.extra_delay,
            "transit": self.scenario.transit, "offer_lots": self.offer,
            "signed_initial_lots": self.signed_initial, "signed_lots": self.signed,
            "called_lots": self.called, "released_lots": self.released,
            "listed_lots": self.listed, "legal_actions": self.legal_actions,
            "pipeline": self._pipeline(self.actor),
        }
        if self.actor == "PH":
            observation.update(stock_lots=self.ph_stock, warning=self.scenario.ph_warning,
                               requirement_lots=self.scenario.ph_requirement if self.revealed else None,
                               remaining_need_lots=self.ph_remaining,
                               ordered_lots=self.ph_ordered,
                               ordinary_ordered_lots=self.ph_ordinary_ordered,
                               received_lots=self.ph_received,
                               external_remaining_lots=self.external_free)
        else:
            observation.update(stock_lots=self.vn_stock, free_lots=self.vn_free,
                               claim_lots=self.scenario.vn_claim if self.revealed else None,
                               sold_lots=self.vn_sold, exported_lots=self.vn_exported)
        return observation

    def state_key(self):
        """A hashable compact encoding derived exclusively from the observation."""
        o = self.observe()
        if o is None:
            raise RuntimeError("Terminal states have no acting-country key")
        common = (STAGES.index(o["stage"]), int(o["regime"] == "standby"), o["extra_delay"],
                  o["transit"], o["offer_lots"], o["signed_initial_lots"], o["signed_lots"],
                  o["called_lots"], o["released_lots"], o["listed_lots"])
        if o["country"] == "PH":
            private = (o["stock_lots"], o["warning"], o["requirement_lots"], o["remaining_need_lots"],
                       o["ordered_lots"], o["ordinary_ordered_lots"], o["received_lots"],
                       o["external_remaining_lots"])
        else:
            private = (o["stock_lots"], o["free_lots"], o["claim_lots"],
                       o["sold_lots"], o["exported_lots"])
        pipeline = tuple((int(p["origin"] == "VN"), int(p["channel"] == "standby"),
                          int(p["status"] == "in_transit"), p["lots"], p["dispatch_day"], p["eta"])
                         for p in o["pipeline"])
        return common + private + (pipeline, tuple(o["legal_actions"]))

    def assert_invariants(self):
        assert self.vn_stock >= 0 and self.external_stock >= 0 and self.ph_stock >= 0
        assert self.signed >= 0 and self.vn_free >= 0 and self.external_free >= 0
        transit = sum(s["lots"] for s in self.shipments if s["status"] == "in_transit")
        supply = self.scenario.vn_stock + self.config.external_initial_lots + self.scenario.ph_stock
        accounted = self.vn_stock + self.external_stock + self.ph_stock + transit + self.vn_consumed + self.ph_consumed
        assert supply == accounted, (supply, accounted)
        assert self.vn_sold == sum(s["lots"] for s in self.shipments if s["origin"] == "VN")
        assert self.external_sold == sum(s["lots"] for s in self.shipments if s["origin"] == "external")
        assert self.ph_ordered == self.vn_sold + self.external_sold
        assert self.ph_received == sum(s["lots"] for s in self.shipments if s["status"] == "received")
        if self.revealed:
            assert self.ph_remaining == self.scenario.ph_requirement - self.ph_consumed
            assert self.ph_remaining >= 0
        if self.stage_index >= 5:
            assert self.signed == 0 and self.called + self.released == self.signed_initial

    def _event(self, kind, **details):
        if self.check_invariants:
            self.assert_invariants()
        if self.record_trace:
            self.trace.append({"event": kind, "day": self.day, **details})

    def _sale(self, origin, channel, lots):
        if lots == 0:
            return
        delay = 0 if channel == "standby" else self.extra_delay
        dispatch = self.day + self.config.base_dispatch_days + delay
        shipment = {"id": len(self.shipments), "origin": origin, "channel": channel,
                    "lots": lots, "order_day": self.day, "dispatch_day": dispatch,
                    "arrival_day": dispatch + self.scenario.transit, "status": "sold"}
        self.shipments.append(shipment)
        self.ph_ordered += lots
        self.ph_purchase_cost += lots * self.config.lot_tonnes * self.config.ph_landed_price_per_tonne
        if channel == "ordinary":
            self.ph_ordinary_ordered += lots
        if origin == "VN":
            self.vn_sold += lots
            self.vn_receipts += lots * self.config.lot_tonnes * self.config.vn_price_per_tonne
        else:
            self.external_sold += lots
        self._event("sale", **shipment)

    def _ordinary_order(self, lots):
        vn_lots = min(lots, self.listed)
        self._sale("VN", "ordinary", vn_lots)
        self._sale("external", "ordinary", lots - vn_lots)
        expired = self.listed - vn_lots
        self.listed = 0
        self._event("listing_expired", unsold_lots=expired)

    def _consume_ph(self):
        if self.ph_remaining is None:
            return
        consumed = min(self.ph_stock, self.ph_remaining)
        self.ph_stock -= consumed
        self.ph_remaining -= consumed
        self.ph_consumed += consumed
        if consumed or self.day == self.config.reveal_day:
            self._event("consumption", country="PH", lots=consumed)

    def _transport_events(self, day):
        self.day = day
        for shipment in self.shipments:
            if shipment["status"] == "sold" and shipment["dispatch_day"] == day:
                q = shipment["lots"]
                if shipment["origin"] == "VN":
                    self.vn_stock -= q
                    self.vn_exported += q
                    self.vn_export_cost += q * self.config.lot_tonnes * self.config.vn_export_cost_per_tonne
                else:
                    self.external_stock -= q
                    self.external_exported += q
                shipment["status"] = "in_transit"
                self._event("dispatch", shipment_id=shipment["id"], origin=shipment["origin"], lots=q)
        any_arrival = False
        for shipment in self.shipments:
            if shipment["status"] == "in_transit" and shipment["arrival_day"] == day:
                q = shipment["lots"]
                shipment["status"] = "received"
                self.ph_stock += q
                self.ph_received += q
                if day <= self.config.deadline_day:
                    self.ph_received_by_deadline += q
                self._event("arrival", shipment_id=shipment["id"], origin=shipment["origin"], lots=q)
                any_arrival = True
        if any_arrival and self.revealed:
            self._consume_ph()

    def _reveal(self):
        reveal_day = self.config.reveal_day
        dates = {s[field] for s in self.shipments for field in ("dispatch_day", "arrival_day")
                 if self.day < s[field] <= reveal_day}
        for day in sorted(dates):
            self._transport_events(day)
        self.day = reveal_day
        self.revealed = True
        self.ph_remaining = self.scenario.ph_requirement
        self._event("reveal", ph_requirement_lots=self.scenario.ph_requirement,
                    vn_claim_lots=self.scenario.vn_claim)
        self._consume_ph()

    def _backlog_interval(self, start, end):
        start = max(start, self.config.reveal_day)
        end = min(end, self.config.horizon_day)
        if end <= start:
            return
        self.ph_tonne_days += self.ph_remaining * self.config.lot_tonnes * (end - start)
        if self.record_trace:
            self.trace.append({"event": "backlog_interval", "day": end,
                               "start_day": start, "end_day_exclusive": end,
                               "outstanding_lots": self.ph_remaining})

    def _finish(self):
        served = min(self.vn_free, self.scenario.vn_claim)
        self.vn_stock -= served
        self.vn_consumed = served
        self.vn_shortage = self.scenario.vn_claim - served
        self._event("consumption", country="VN", lots=served)
        dates = {self.config.deadline_day, self.config.horizon_day}
        dates.update(s[field] for s in self.shipments for field in ("dispatch_day", "arrival_day")
                     if self.day < s[field] <= self.config.horizon_day)
        previous = self.day
        for day in sorted(dates):
            self._backlog_interval(previous, day)
            self._transport_events(day)
            if day == self.config.deadline_day:
                self.deadline_shortage = self.ph_remaining
                self._event("deadline", outstanding_lots=self.deadline_shortage)
            previous = day
        self.day = self.config.horizon_day
        self._make_metrics()
        self._event("terminal", outstanding_lots=self.ph_remaining)
        self.done = True

    def _make_metrics(self):
        c, tonnes = self.config, self.config.lot_tonnes
        backlog_cost = self.ph_tonne_days * c.ph_backlog_per_tonne_day
        deadline_penalty = self.deadline_shortage * tonnes * c.ph_deadline_penalty_per_tonne
        terminal_penalty = self.ph_remaining * tonnes * c.ph_terminal_penalty_per_tonne
        ph_loss = self.ph_purchase_cost + backlog_cost + deadline_penalty + terminal_penalty
        domestic_penalty = self.vn_shortage * tonnes * c.vn_shortage_penalty_per_tonne
        vn_reward = self.vn_receipts - self.vn_export_cost - self.vn_storage_cost - domestic_penalty
        self.rewards = {"PH": -ph_loss, "VN": vn_reward}
        self.metrics = {
            "ph_loss": ph_loss, "vn_reward": vn_reward, "vn_loss": -vn_reward,
            "joint_loss": ph_loss - vn_reward,
            "ph_purchase_cost": self.ph_purchase_cost,
            "ph_tonne_days": self.ph_tonne_days, "ph_backlog_cost": backlog_cost,
            "ph_deadline_shortage_tonnes": self.deadline_shortage * tonnes,
            "ph_deadline_penalty": deadline_penalty,
            "ph_terminal_shortage_tonnes": self.ph_remaining * tonnes,
            "ph_terminal_penalty": terminal_penalty,
            "ph_demand_tonnes": self.scenario.ph_requirement * tonnes,
            "ph_served_tonnes": self.ph_consumed * tonnes,
            "ph_leftover_tonnes": self.ph_stock * tonnes,
            "ph_received_tonnes": self.ph_received * tonnes,
            "ph_received_by_day21_tonnes": self.ph_received_by_deadline * tonnes,
            "ph_ordered_tonnes": self.ph_ordered * tonnes,
            "ph_ordinary_ordered_tonnes": self.ph_ordinary_ordered * tonnes,
            "ph_standby_called_tonnes": self.called * tonnes,
            "vn_signed_tonnes": self.signed_initial * tonnes,
            "vn_called_tonnes": self.called * tonnes,
            "vn_released_tonnes": self.released * tonnes,
            "vn_sold_tonnes": self.vn_sold * tonnes,
            "vn_exported_tonnes": self.vn_exported * tonnes,
            "vn_receipts": self.vn_receipts, "vn_export_cost": self.vn_export_cost,
            "vn_storage_cost": self.vn_storage_cost,
            "vn_domestic_claim_tonnes": self.scenario.vn_claim * tonnes,
            "vn_domestic_served_tonnes": self.vn_consumed * tonnes,
            "vn_domestic_shortage_tonnes": self.vn_shortage * tonnes,
            "vn_domestic_penalty": domestic_penalty,
            "vn_remaining_tonnes": self.vn_stock * tonnes,
            "external_sold_tonnes": self.external_sold * tonnes,
            "external_exported_tonnes": self.external_exported * tonnes,
            "external_remaining_tonnes": self.external_stock * tonnes,
        }

    def step(self, action):
        if self.done:
            raise RuntimeError("The season has already ended")
        if not isinstance(action, int) or isinstance(action, bool) or action not in self.legal_actions:
            raise ValueError(f"Illegal {self.stage} action: {action}")
        self._event("decision", stage=self.stage, actor=self.actor, action=action,
                    legal_actions=list(self.legal_actions))
        if self.stage_index == 0:
            self.offer = action
            self._event("offer", lots=action)
        elif self.stage_index == 1:
            self.signed = self.signed_initial = self.offer if action else 0
            self.vn_storage_cost = self.signed * self.config.lot_tonnes * self.config.vn_storage_cost_per_signed_tonne
            self._event("sign", lots=self.signed)
        elif self.stage_index in (2, 5):
            self.listed = action
            self._event("listing", lots=action)
        elif self.stage_index == 3:
            self._ordinary_order(action)
            self._reveal()
        elif self.stage_index == 4:
            self.called = action
            self.released = self.signed - action
            self.signed = 0
            self._event("call", lots=action, released_lots=self.released)
            self._sale("VN", "standby", action)
        else:
            self._ordinary_order(action)
            self._finish()
        self.stage_index += 1
        if self.check_invariants:
            self.assert_invariants()
        return self.rewards if self.done else None
