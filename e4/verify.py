"""Independently audit E4 physical and national economic accounts.

This module deliberately does not import the environment, its settlement
implementation, its policies, or its reporting functions. Primitive decisions
and exogenous inputs determine the reconstructed accounts; reported outcomes
are assertions to check, never inputs to that reconstruction.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean, stdev

from scipy.stats import t as student_t


def close(actual, expected, label="quantity"):
    if expected is None:
        if actual not in (None, ""):
            raise AssertionError(f"{label}: expected undefined, found {actual!r}")
        return
    if actual in (None, "") or not math.isclose(float(actual), float(expected),
                                                rel_tol=1e-12, abs_tol=1e-8):
        raise AssertionError(f"{label}: found {actual!r}; independently expected {expected!r}")


def demand_account(initial_tonnes, requirement_tonnes, arrivals, claim_day=7,
                   deadline=21, horizon=70):
    """Integrate end-of-day outstanding need, including need never ordered.

    Arrivals on a date are available before that date's measurement. The
    terminal date itself is excluded from the waiting-time integral. This
    calculation uses cumulative available supply, independently of any
    simulator consumption event or reported backlog.
    """
    if initial_tonnes < 0 or requirement_tonnes < 0 or not 0 <= claim_day <= deadline <= horizon:
        raise ValueError("Invalid demand calendar or physical quantities")
    quantities_by_day = defaultdict(float)
    for day, tonnes in arrivals:
        if tonnes < 0 or day < 0 or int(day) != day:
            raise ValueError("Arrivals need nonnegative tonnes and integer dates")
        quantities_by_day[int(day)] += float(tonnes)
    supply = float(initial_tonnes)
    daily = {}
    consumption = []
    served = 0.
    for day in range(horizon + 1):
        supply += quantities_by_day[day]
        if day >= claim_day:
            newly_served = min(requirement_tonnes - served, supply - served)
            if newly_served > 0:
                consumption.append((day, newly_served))
                served += newly_served
            daily[day] = max(float(requirement_tonnes) - supply, 0.)
    return {"tonne_days": math.fsum(daily[d] for d in range(claim_day, horizon)),
            "deadline_unmet_tonnes": daily[deadline],
            "terminal_unmet_tonnes": daily[horizon],
            "remaining_tonnes": supply - served,
            "consumed_tonnes": served, "daily_backlog": daily,
            "consumption_events": consumption}


def read_csv(path):
    with Path(path).open(newline="") as source:
        return list(csv.DictReader(source))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


STAGES = ("vn_offer", "ph_sign", "vn_list0", "ph_order0", "ph_call7", "vn_list7", "ph_order7")
ACTORS = ("VN", "PH", "VN", "PH", "PH", "VN", "PH")
RATIOS = {"signed_given_offer": ("signed", "offered"),
          "called_given_signed": ("called", "signed")}
PROTOCOL_CONFIG = dict(lot_tonnes=5000, external_initial_lots=3, max_offer_lots=2,
    max_listing_lots=2, procurement_cap_lots=3, reveal_day=7, deadline_day=21,
    horizon_day=70, base_dispatch_days=1, vn_price_per_tonne=480,
    ph_landed_price_per_tonne=500, vn_export_cost_per_tonne=400,
    vn_storage_cost_per_signed_tonne=5, ph_backlog_per_tonne_day=12,
    ph_deadline_penalty_per_tonne=700, ph_terminal_penalty_per_tonne=800,
    vn_shortage_penalty_per_tonne=900)


def same(actual, expected, label):
    # Tuple/list distinctions are serialization details, not economic facts.
    if isinstance(actual, set) or isinstance(expected, set):
        if actual != expected:
            raise AssertionError(f"{label}: found {actual!r}; expected {expected!r}")
        return
    if json.loads(json.dumps(actual, sort_keys=True)) != json.loads(json.dumps(expected, sort_keys=True)):
        raise AssertionError(f"{label}: found {actual!r}; independently expected {expected!r}")


def reconstruct(record):
    """Replay seven actions with a separate stock ledger and cumulative supply.

    Physical stock remains at its origin until dispatch. The separate free
    balance excludes both signed reservations and all sold lots, regardless of
    their departure date. Thus an undispatched order cannot feed Vietnam.
    """
    c, s = record["config"], record["scenario"]
    regime, delay = record["regime"], int(record["extra_delay"])
    if regime not in ("commercial", "standby") or delay not in (0, 7, 21, 42):
        raise AssertionError("Unknown E4 regime or administrative delay")
    if len(record["decisions"]) != 7:
        raise AssertionError("An E4 season must contain exactly seven decisions")
    lot, claim_day = c["lot_tonnes"], c["reveal_day"]
    deadline, horizon = c["deadline_day"], c["horizon_day"]
    if lot <= 0 or not 0 < claim_day <= deadline <= horizon:
        raise AssertionError("Invalid E4 units or calendar")
    offer = signed_initial = reserved = called = released = listing = 0
    orders, decisions, actions = [], [], []

    def sale(origin, channel, quantity, day):
        if not quantity:
            return
        dispatch = day + c["base_dispatch_days"] + (delay if channel == "ordinary" else 0)
        if dispatch <= day or s["transit"] <= 0:
            raise AssertionError("Orders must precede departures and arrivals")
        orders.append(dict(id=len(orders), origin=origin, channel=channel, lots=quantity,
                           order_day=day, dispatch_day=dispatch,
                           arrival_day=dispatch + s["transit"], status="sold"))

    def total(origin=None, field=None, by=None, channel=None):
        return sum(o["lots"] for o in orders
                   if (origin is None or o["origin"] == origin)
                   and (field is None or o[field] <= by)
                   and (channel is None or o["channel"] == channel))

    for index, d in enumerate(record["decisions"]):
        day = 0 if index < 4 else claim_day
        actor, stage = ACTORS[index], STAGES[index]
        vn_free = s["vn_stock"] - total("VN") - reserved
        external_free = c["external_initial_lots"] - total("external")
        if min(vn_free, external_free) < 0:
            raise AssertionError("Sold stock or a reservation has been promised twice")
        limits = {0: min(c["max_offer_lots"], vn_free) if regime == "standby" else 0,
                  1: int(offer > 0), 2: min(c["max_listing_lots"], vn_free),
                  3: min(c["procurement_cap_lots"], listing + external_free),
                  4: reserved, 5: min(c["max_listing_lots"], vn_free),
                  6: min(c["procurement_cap_lots"] - called, listing + external_free)}
        legal = list(range(limits[index] + 1))
        action = d["action"]
        if not isinstance(action, int) or isinstance(action, bool) or action not in legal:
            raise AssertionError(f"Illegal independently reconstructed {stage} action {action}")
        for name, value in (("day", day), ("stage", stage), ("actor", actor)):
            same(d[name], value, f"decision{index}.{name}")
        pipeline = []
        for o in orders:
            status = ("received" if o["arrival_day"] <= day else
                      "in_transit" if o["dispatch_day"] <= day else "sold")
            if status != "received" and (actor == "PH" or o["origin"] == "VN"):
                pipeline.append(dict(lots=o["lots"], eta=o["arrival_day"],
                                     dispatch_day=o["dispatch_day"], status=status,
                                     channel=o["channel"], origin=o["origin"]))
        obs = dict(country=actor, stage=stage, day=day, regime=regime, extra_delay=delay,
                   transit=s["transit"], offer_lots=offer, signed_initial_lots=signed_initial,
                   signed_lots=reserved, called_lots=called, released_lots=released,
                   listed_lots=listing, legal_actions=legal, pipeline=pipeline)
        if actor == "PH":
            available = s["ph_stock"] + total(field="arrival_day", by=day)
            consumed = min(available, s["ph_requirement"]) if day >= claim_day else 0
            obs.update(stock_lots=available-consumed, warning=s["ph_warning"],
                       requirement_lots=s["ph_requirement"] if day >= claim_day else None,
                       remaining_need_lots=s["ph_requirement"]-consumed if day >= claim_day else None,
                       ordered_lots=total(), ordinary_ordered_lots=total(channel="ordinary"),
                       received_lots=total(field="arrival_day", by=day),
                       external_remaining_lots=external_free)
        else:
            obs.update(stock_lots=s["vn_stock"]-total("VN", "dispatch_day", day),
                       free_lots=vn_free, claim_lots=s["vn_claim"] if day >= claim_day else None,
                       sold_lots=total("VN"), exported_lots=total("VN", "dispatch_day", day))
        same(d["observation"], obs, f"{stage}.national_observation")
        decisions.append(dict(event="decision", day=day, stage=stage, actor=actor,
                              action=action, legal_actions=legal))
        actions.append(action)
        if index == 0:
            offer = action
        elif index == 1:
            signed_initial = reserved = offer if action else 0
        elif index in (2, 5):
            listing = action
        elif index == 4:
            called, released = action, reserved-action
            reserved = 0
            sale("VN", "standby", called, day)
        else:
            from_vn = min(action, listing)
            sale("VN", "ordinary", from_vn, day)
            sale("external", "ordinary", action-from_vn, day)
            listing = 0
    if reserved or called + released != signed_initial:
        raise AssertionError("An outstanding reservation was not released or called")
    free_vn = s["vn_stock"] - total("VN")
    if free_vn < 0 or total("external") > c["external_initial_lots"]:
        raise AssertionError("Orders exceed their physical origin inventory")
    vn_served = min(s["vn_claim"], free_vn)
    vn_shortage = s["vn_claim"] - vn_served
    ph = demand_account(s["ph_stock"]*lot, s["ph_requirement"]*lot,
                        [(o["arrival_day"], o["lots"]*lot) for o in orders],
                        claim_day, deadline, horizon)
    purchased = total()*lot
    vn_exported = total("VN", "dispatch_day", horizon)*lot
    external_exported = total("external", "dispatch_day", horizon)*lot
    receipts = total("VN")*lot*c["vn_price_per_tonne"]
    export_cost = vn_exported*c["vn_export_cost_per_tonne"]
    storage_cost = signed_initial*lot*c["vn_storage_cost_per_signed_tonne"]
    proceeds = receipts-export_cost-storage_cost
    domestic_penalty = vn_shortage*lot*c["vn_shortage_penalty_per_tonne"]
    procurement = purchased*c["ph_landed_price_per_tonne"]
    waiting = ph["tonne_days"]*c["ph_backlog_per_tonne_day"]
    late = ph["deadline_unmet_tonnes"]*c["ph_deadline_penalty_per_tonne"]
    terminal = ph["terminal_unmet_tonnes"]*c["ph_terminal_penalty_per_tonne"]
    ph_loss, vn_reward = procurement+waiting+late+terminal, proceeds-domestic_penalty
    metrics = dict(
        ph_loss=ph_loss, vn_reward=vn_reward, vn_loss=-vn_reward, joint_loss=ph_loss-vn_reward,
        ph_purchase_cost=procurement, ph_tonne_days=ph["tonne_days"], ph_backlog_cost=waiting,
        ph_deadline_shortage_tonnes=ph["deadline_unmet_tonnes"], ph_deadline_penalty=late,
        ph_terminal_shortage_tonnes=ph["terminal_unmet_tonnes"], ph_terminal_penalty=terminal,
        ph_demand_tonnes=s["ph_requirement"]*lot, ph_served_tonnes=ph["consumed_tonnes"],
        ph_leftover_tonnes=ph["remaining_tonnes"],
        ph_received_tonnes=total(field="arrival_day", by=horizon)*lot,
        ph_received_by_day21_tonnes=total(field="arrival_day", by=deadline)*lot,
        ph_ordered_tonnes=purchased, ph_ordinary_ordered_tonnes=total(channel="ordinary")*lot,
        ph_standby_called_tonnes=called*lot, vn_signed_tonnes=signed_initial*lot,
        vn_called_tonnes=called*lot, vn_released_tonnes=released*lot,
        vn_sold_tonnes=total("VN")*lot, vn_exported_tonnes=vn_exported,
        vn_receipts=receipts, vn_export_cost=export_cost, vn_storage_cost=storage_cost,
        vn_domestic_claim_tonnes=s["vn_claim"]*lot, vn_domestic_served_tonnes=vn_served*lot,
        vn_domestic_shortage_tonnes=vn_shortage*lot, vn_domestic_penalty=domestic_penalty,
        vn_remaining_tonnes=s["vn_stock"]*lot-vn_exported-vn_served*lot,
        external_sold_tonnes=total("external")*lot, external_exported_tonnes=external_exported,
        external_remaining_tonnes=c["external_initial_lots"]*lot-external_exported,
        offered=int(offer>0), signed=int(signed_initial>0), called=int(called>0),
        ph_pre_order_tonnes=actions[3]*lot, ph_post_order_tonnes=actions[6]*lot,
        ph_pre_ordered=int(actions[3]>0), ph_post_ordered=int(actions[6]>0), vn_net_proceeds=proceeds)
    return dict(metrics=metrics, rewards={"PH": -ph_loss, "VN": vn_reward}, orders=orders,
                decisions=decisions, actions=actions, ph=ph, vn_served=vn_served)


def verify_trace(record):
    rebuilt = reconstruct(record)
    c, s = record["config"], record["scenario"]
    lot, claim_day, horizon = c["lot_tonnes"], c["reveal_day"], c["horizon_day"]
    events = record["events"]
    if any(events[i]["day"] > events[i+1]["day"] for i in range(len(events)-1)):
        raise AssertionError("Trace events move backwards in time")
    by_kind = defaultdict(list)
    for event in events:
        by_kind[event["event"]].append(event)
    expected_kinds = {"initial", "decision", "offer", "sign", "listing", "sale", "listing_expired",
                      "call", "dispatch", "arrival", "consumption", "reveal", "backlog_interval",
                      "deadline", "terminal"}
    if not by_kind.keys() <= expected_kinds:
        raise AssertionError(f"Unrecognized event types: {by_kind.keys()-expected_kinds}")
    same(by_kind["initial"], [dict(event="initial", day=0, config=c, scenario=s,
                                 regime=record["regime"], extra_delay=record["extra_delay"])], "initial")
    same(by_kind["decision"], rebuilt["decisions"], "decision ledger")
    actions, metrics, orders = rebuilt["actions"], rebuilt["metrics"], rebuilt["orders"]
    signed = metrics["vn_signed_tonnes"]/lot
    same(by_kind["offer"], [dict(event="offer", day=0, lots=actions[0])], "offer")
    same(by_kind["sign"], [dict(event="sign", day=0, lots=signed)], "sign")
    same(by_kind["call"], [dict(event="call", day=claim_day, lots=actions[4],
                              released_lots=signed-actions[4])], "call and release")
    same(by_kind["listing"], [dict(event="listing", day=day, lots=actions[i])
                              for day, i in ((0,2),(claim_day,5))], "listings")
    same(by_kind["listing_expired"], [dict(event="listing_expired", day=day,
                                          unsold_lots=max(actions[i]-actions[j],0))
                                      for day,i,j in ((0,2,3),(claim_day,5,6))], "listing expiration")
    same(by_kind["sale"], [dict(event="sale", day=o["order_day"], **o) for o in orders], "sales")
    for kind, field in (("dispatch", "dispatch_day"), ("arrival", "arrival_day")):
        expected = [dict(event=kind, day=o[field], shipment_id=o["id"], origin=o["origin"], lots=o["lots"])
                    for o in sorted(orders, key=lambda x:(x[field], x["id"])) if o[field] <= horizon]
        same(by_kind[kind], expected, kind)
    same(by_kind["reveal"], [dict(event="reveal", day=claim_day,
                                  ph_requirement_lots=s["ph_requirement"], vn_claim_lots=s["vn_claim"])], "reveal")
    ph_consumption = rebuilt["ph"]["consumption_events"].copy()
    if not ph_consumption or ph_consumption[0][0] != claim_day:
        ph_consumption.insert(0,(claim_day,0))
    for country, expected in (("PH", [(d,t/lot) for d,t in ph_consumption]),
                              ("VN", [(claim_day,rebuilt["vn_served"])])):
        actual = [(e["day"],e["lots"]) for e in by_kind["consumption"] if e["country"] == country]
        same(actual, expected, country+" consumption")
    if any(e["country"] not in ("PH","VN") for e in by_kind["consumption"]):
        raise AssertionError("Unknown consuming country")
    same(by_kind["deadline"], [dict(event="deadline",day=c["deadline_day"],
                                    outstanding_lots=metrics["ph_deadline_shortage_tonnes"]/lot)], "deadline")
    same(by_kind["terminal"], [dict(event="terminal",day=horizon,
                                    outstanding_lots=metrics["ph_terminal_shortage_tonnes"]/lot)], "terminal")
    cursor, recorded_wait = claim_day, 0
    for interval in by_kind["backlog_interval"]:
        start, end = interval["start_day"], interval["end_day_exclusive"]
        if start != cursor or not start < end <= horizon or interval["day"] != end:
            raise AssertionError("Waiting-time intervals overlap, omit time, or exceed the horizon")
        for day in range(start,end):
            close(interval["outstanding_lots"]*lot, rebuilt["ph"]["daily_backlog"][day], "daily backlog")
        recorded_wait += interval["outstanding_lots"]*lot*(end-start)
        cursor = end
    if cursor != horizon:
        raise AssertionError("Waiting-time ledger does not reach the terminal date")
    close(recorded_wait, metrics["ph_tonne_days"], "integrated waiting time")
    # Replay physical movements, including consumption, independently of the
    # simulator's stock assertions and its recorded metric totals.
    stock = {"VN":s["vn_stock"], "PH":s["ph_stock"], "external":c["external_initial_lots"]}
    initial, consumed, transit = sum(stock.values()), 0, {}
    for event in events:
        kind = event["event"]
        if kind == "dispatch":
            q, origin, ident = event["lots"], event["origin"], event["shipment_id"]
            if ident in transit:
                raise AssertionError("A shipment departed twice")
            stock[origin] -= q
            transit[ident] = q
        elif kind == "arrival":
            ident, q = event["shipment_id"], event["lots"]
            if transit.pop(ident,None) != q:
                raise AssertionError("Arrival is not backed by an in-transit shipment")
            stock["PH"] += q
        elif kind == "consumption":
            stock[event["country"]] -= event["lots"]
            consumed += event["lots"]
        if min(stock.values()) < 0 or initial != sum(stock.values())+sum(transit.values())+consumed:
            raise AssertionError("Rice conservation fails in the independently reconstructed ledger")
    if set(record["metrics"]) != set(metrics):
        raise AssertionError(f"Metric coverage differs: {set(record['metrics']) ^ set(metrics)}")
    for name, value in metrics.items():
        close(record["metrics"][name], value, "trace."+name)
    same(record["rewards"], rebuilt["rewards"], "terminal national rewards")
    return metrics


def verify_aggregates(cases, by_seed, summary, metrics, ratios):
    """Independently reproduce paired means and the two uncertainty axes."""
    arms = defaultdict(dict)
    for row in cases:
        key = (row["method"], int(row["seed"]), int(row["extra_delay"]), row["regime"])
        if row["scenario_id"] in arms[key]:
            raise AssertionError(f"Duplicate scenario within an evaluation arm: {key}")
        arms[key][row["scenario_id"]] = row
    contexts = sorted({key[:3] for key in arms})
    expected_rows = {}
    path_effects = defaultdict(list)
    global_weights = None
    for method, seed, delay in contexts:
        left = arms[method, seed, delay, "commercial"]
        right = arms[method, seed, delay, "standby"]
        if not left or left.keys() != right.keys():
            raise AssertionError("Treatment pairing is incomplete")
        ids = sorted(left)
        weights = [int(left[s]["multiplicity"]) for s in ids]
        if weights != [int(right[s]["multiplicity"]) for s in ids] or min(weights) <= 0:
            raise AssertionError("Paired scenario multiplicities differ or are nonpositive")
        if global_weights is None:
            global_weights = (ids, weights)
        elif global_weights != (ids, weights):
            raise AssertionError("Different policies or delays used different held-out paths")
        count = sum(weights)
        for metric in (*metrics, *ratios):
            levels = []
            for arm in (left, right):
                if metric in ratios:
                    numerator, denominator = ratios[metric]
                    num = math.fsum(w * float(arm[s][numerator]) for s, w in zip(ids, weights))
                    den = math.fsum(w * float(arm[s][denominator]) for s, w in zip(ids, weights))
                    levels.append(num / den if den else None)
                else:
                    levels.append(math.fsum(w * float(arm[s][metric]) for s, w in zip(ids, weights)) / count)
            difference = None if None in levels else levels[1] - levels[0]
            expected_rows[method, seed, delay, metric] = (*levels, difference)
            if metric not in ratios:
                path_effects[method, delay, metric].append(
                    [float(right[s][metric]) - float(left[s][metric]) for s in ids])
    observed_rows = {}
    for row in by_seed:
        key = (row["method"], int(row["seed"]), int(row["extra_delay"]), row["metric"])
        if key in observed_rows:
            raise AssertionError(f"Duplicate per-seed summary: {key}")
        observed_rows[key] = row
    if observed_rows.keys() != expected_rows.keys():
        raise AssertionError("Per-seed summary coverage differs from the verified cases")
    for key, expected in expected_rows.items():
        for name, value in zip(("commercial", "standby", "difference"), expected):
            close(observed_rows[key][name], value, f"by_seed{key}.{name}")
    groups = defaultdict(list)
    for (method, seed, delay, metric), values in expected_rows.items():
        groups[method, delay, metric].append(values)
    summary_rows = {}
    for row in summary:
        key = (row["method"], int(row["extra_delay"]), row["metric"])
        if key in summary_rows:
            raise AssertionError(f"Duplicate pooled summary: {key}")
        summary_rows[key] = row
    if summary_rows.keys() != groups.keys():
        raise AssertionError("Pooled summary coverage differs from the verified cases")
    weights = global_weights[1]
    n = sum(weights)
    for key, repeated in groups.items():
        levels = [mean([v[j] for v in repeated if v[j] is not None])
                  if any(v[j] is not None for v in repeated) else None for j in range(3)]
        differences = [v[2] for v in repeated if v[2] is not None]
        sd = stdev(differences) if len(differences) > 1 else None
        half = float(student_t.ppf(.975, len(differences)-1)) * sd / math.sqrt(len(differences)) if sd is not None else None
        se = None
        if key in path_effects:
            averaged_paths = [mean(v) for v in zip(*path_effects[key])]
            paired_mean = math.fsum(w*v for w, v in zip(weights, averaged_paths)) / n
            close(paired_mean, levels[2], f"{key}.paired_mean")
            se = math.sqrt(math.fsum(w * (v-paired_mean)**2
                                    for w, v in zip(weights, averaged_paths)) / (n * (n-1)))
        expected = {"commercial": levels[0], "standby": levels[1], "difference": levels[2],
                    "seed_sd": sd, "t95_low": levels[2]-half if half is not None else None,
                    "t95_high": levels[2]+half if half is not None else None,
                    "scenario_se": se}
        for name, value in expected.items():
            close(summary_rows[key][name], value, f"summary{key}.{name}")
    return {"verified_case_rows": len(cases), "verified_by_seed_rows": len(by_seed),
            "verified_summary_rows": len(summary), "held_out_draws": n,
            "unique_scenarios": len(global_weights[0])}


def verify_results(output, engineering=False):
    output = Path(output)
    manifest = json.loads((output / "evaluation_manifest.json").read_text())
    if not engineering:
        same(manifest["seeds"], list(range(5)), "five fixed training seeds")
        same(manifest["n_draws"], 1024, "held-out panel size")
        same(manifest["episodes_per_pair"], 65536, "training endpoint")
    same(manifest["panel_seed"], 4102026, "held-out random namespace")
    same(manifest["protocol"], "5be580a", "prospective protocol")
    for source, signature in manifest["source_sha256"].items():
        same(sha(source), signature, "source hash "+source)
    expected_paths = {f"training/{regime}/seed_{seed}/checkpoint.json"
                      for regime in ("commercial","standby") for seed in manifest["seeds"]}
    same(set(manifest["checkpoint_sha256"]), expected_paths, "checkpoint coverage")
    for name, signature in manifest["checkpoint_sha256"].items():
        path = output / name
        same(sha(path), signature, "checkpoint hash "+name)
        checkpoint = json.loads(path.read_text())
        same(checkpoint["completed_episodes"], manifest["episodes_per_pair"], "checkpoint endpoint")
        for source, expected in checkpoint["source_sha256"].items():
            same(sha(source), expected, "checkpoint source "+source)
    same(sha(output / "traces.jsonl.gz"), manifest["trace_sha256"], "trace archive hash")
    panel = read_csv(output / "scenarios.csv")
    same(len(panel), manifest["n_draws"], "draw count")
    rng, seen, scenarios = random.Random(4102026), {}, {}
    for draw, row in enumerate(panel):
        stock, high = rng.randrange(2), rng.randrange(2)
        warning = high if rng.random() < .75 else 1-high
        scenario = dict(ph_stock=stock, ph_requirement=1+2*high, ph_warning=warning,
                        vn_stock=2+rng.randrange(2), vn_claim=1+rng.randrange(2), transit=5+4*rng.randrange(2))
        key = tuple(scenario.values())
        if key not in seen:
            seen[key] = f"s{len(seen):03d}"
        scenario_id = seen[key]
        same(int(row["draw"]), draw, "draw order")
        same(row["scenario_id"], scenario_id, "scenario identity")
        same({name:int(row[name]) for name in scenario}, scenario, "independent held-out draw")
        scenarios[scenario_id] = scenario
    multiplicities = Counter(row["scenario_id"] for row in panel)
    same(len(scenarios), manifest["unique_scenarios"], "finite support coverage")
    cases = read_csv(output / "cases.csv")
    case_by_trace = {row["trace_id"]: row for row in cases}
    if len(case_by_trace) != len(cases):
        raise AssertionError("Trace identifiers are duplicated in the cases table")
    expected_cases = {(method,seed,regime,delay,sid)
                      for method,seed in [("rule",-1), *(("learned",seed) for seed in manifest["seeds"])]
                      for regime in ("commercial","standby") for delay in (0,7,21,42) for sid in scenarios}
    actual_cases = {(r["method"],int(r["seed"]),r["regime"],int(r["extra_delay"]),r["scenario_id"]) for r in cases}
    if actual_cases != expected_cases or len(actual_cases) != len(cases):
        raise AssertionError("The paired method/seed/regime/delay/scenario grid is incomplete or duplicated")
    seen_traces, illustrative, shipments, metric_names = set(), {}, 0, None
    with gzip.open(output / "traces.jsonl.gz", "rt") as source:
        for line in source:
            record = json.loads(line)
            identity = record["trace_id"]
            if identity not in case_by_trace or identity in seen_traces:
                raise AssertionError(f"Unexpected or duplicated trace: {identity}")
            seen_traces.add(identity)
            row = case_by_trace[identity]
            same(record["regime"], row["regime"], identity+".regime")
            same(record["extra_delay"], int(row["extra_delay"]), identity+".delay")
            same(record["config"], PROTOCOL_CONFIG, identity+".protocol_config")
            same(record["scenario"], scenarios[row["scenario_id"]], identity+".scenario")
            same(int(row["multiplicity"]), multiplicities[row["scenario_id"]], identity+".multiplicity")
            try:
                metrics = verify_trace(record)
            except (AssertionError, ValueError, KeyError) as error:
                raise AssertionError(f"Trace {identity}: {error}") from error
            if metric_names is None:
                metric_names = tuple(metrics)
            for metric, expected in metrics.items():
                close(row[metric], expected, identity+".case."+metric)
            shipments += sum(e["event"] == "sale" for e in record["events"])
            if row["method"] == "learned" and int(row["seed"]) == 0 and int(row["extra_delay"]) == 21:
                illustrative[row["scenario_id"],row["regime"]] = record
    same(seen_traces, set(case_by_trace), "complete trace archive")
    same(len(cases), manifest["paired_traces"], "manifest case count")
    counts = verify_aggregates(cases, read_csv(output / "by_seed.csv"), read_csv(output / "summary.csv"),
                               metric_names, RATIOS)
    selected = None
    for rank, rule in enumerate(("first positive call with different wait", "first positive call", "first draw")):
        for draw in panel:
            pair = {regime:illustrative[draw["scenario_id"],regime] for regime in ("commercial","standby")}
            if rank < 2 and not pair["standby"]["metrics"]["called"]:
                continue
            if rank == 0 and pair["standby"]["metrics"]["ph_tonne_days"] == pair["commercial"]["metrics"]["ph_tonne_days"]:
                continue
            selected = dict(draw=int(draw["draw"]), scenario_id=draw["scenario_id"], extra_delay=21,
                            seed=0, selection=rule, **pair)
            break
        if selected is not None:
            break
    same(json.loads((output / "matched_episode.json").read_text()), selected, "predeclared matched-season selection")
    files = ("evaluation_manifest.json", "scenarios.csv", "cases.csv", "traces.jsonl.gz",
             "by_seed.csv", "summary.csv", "matched_episode.json")
    certificate = dict(verified=True, engineering=bool(engineering), protocol_commit="5be580a",
                       **counts, independently_checked_shipments=shipments,
                       independently_checked_national_rewards=2*len(cases),
                       metrics_per_trace=len(metric_names), verified_checkpoints=len(expected_paths),
                       reconstruction="Primitive seven actions, origin inventory reservations, distinct dispatch/arrival events, cumulative demand, and own national objectives; no simulator imports",
                       source_sha256={**manifest["source_sha256"], "e4/verify.py":sha(Path(__file__))},
                       input_sha256={name:sha(output/name) for name in files})
    (output / "verification.json").write_text(json.dumps(certificate,indent=2)+"\n")
    print(json.dumps({k:certificate[k] for k in ("verified", "verified_case_rows", "verified_summary_rows",
                                                 "independently_checked_shipments")}), flush=True)
    return certificate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e4"))
    parser.add_argument("--engineering", action="store_true", help="Allow a separately labeled reduced training/evaluation budget")
    args = parser.parse_args()
    verify_results(args.output, args.engineering)


if __name__ == "__main__":
    main()
