"""Exact finite shock/forecast distribution induced by E1's make_scenario."""
import csv
from fractions import Fraction
from itertools import combinations, product
from math import comb
from pathlib import Path


def support():
    """Yield the scenario and its rational probability, in stable index order."""
    index = 0
    for hit_count, count_probability in enumerate(
        (Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)), start=1
    ):
        regime = "localized" if hit_count == 1 else "correlated"
        loss_probability = count_probability / (comb(3, hit_count) * 2**hit_count)
        for affected in combinations(range(3), hit_count):
            for magnitudes in product((6, 10), repeat=hit_count):
                losses = [0, 0, 0]
                for country, magnitude in zip(affected, magnitudes):
                    losses[country] = magnitude
                for forecasts in product((0, 1), repeat=3):
                    correct = sum(f == (loss > 0) for f, loss in zip(forecasts, losses))
                    weight = loss_probability * Fraction(3**correct, 4**3)
                    yield dict(seed=index, regime=regime, losses=losses.copy(),
                               forecasts=list(forecasts), weight=float(weight)), weight
                    index += 1


def enumerate_scenarios():
    return [scenario for scenario, _ in support()]


def save_support(path: Path):
    with path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("scenario_index", "regime", "ID_loss", "PH_loss", "TH_loss",
                         "ID_warning", "PH_warning", "TH_warning", "exact_probability", "weight"))
        for scenario, weight in support():
            writer.writerow([scenario["seed"], scenario["regime"], *scenario["losses"],
                             *scenario["forecasts"], str(weight), float(weight)])
