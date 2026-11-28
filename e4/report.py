"""Summarize paired held-out seasons. Training seeds and demand paths are separate axes."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

REGIMES = ("commercial", "standby")


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=first)
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def by_seed_rows(cases, metrics, ratios):
    contexts = defaultdict(dict)
    for row in cases:
        key = (row["method"], int(row["seed"]), int(row["extra_delay"]))
        contexts[key].setdefault(row["regime"], []).append(row)
    means = []
    panel_ids = panel_counts = None
    differences = defaultdict(list)
    for (method, seed, delay), arms in sorted(contexts.items()):
        ordered = [sorted(arms[regime], key=lambda r: r["scenario_id"]) for regime in REGIMES]
        assert [r["scenario_id"] for r in ordered[0]] == [r["scenario_id"] for r in ordered[1]]
        weights = np.array([int(r["multiplicity"]) for r in ordered[0]])
        assert np.array_equal(weights, [int(r["multiplicity"]) for r in ordered[1]])
        ids = [r["scenario_id"] for r in ordered[0]]
        if panel_ids is None:
            panel_ids, panel_counts = ids, weights
        elif ids != panel_ids or not np.array_equal(weights, panel_counts):
            raise ValueError("Paired contexts must share the same scenario panel")
        for metric in (*metrics, *ratios):
            if metric in ratios:
                numerator, denominator = ratios[metric]
                levels = []
                for rows in ordered:
                    den = sum(w*float(r[denominator]) for w, r in zip(weights, rows))
                    num = sum(w*float(r[numerator]) for w, r in zip(weights, rows))
                    levels.append(num / den if den else None)
            else:
                values = np.array([[float(r[metric]) for r in rows] for rows in ordered])
                levels = np.average(values, weights=weights, axis=1)
                differences[method, delay, metric].append(values[1] - values[0])
            delta = None if any(v is None for v in levels) else levels[1] - levels[0]
            means.append(dict(method=method, seed=seed, extra_delay=delay, metric=metric,
                              commercial=levels[0], standby=levels[1], difference=delta))
    return means, differences, panel_counts


def summarize(output, cases, metrics, ratios):
    means, differences, weights = by_seed_rows(cases, metrics, ratios)
    write_csv(output / "by_seed.csv", means)
    cells = defaultdict(list)
    for row in means:
        cells[row["method"], row["extra_delay"], row["metric"]].append(row)
    summary = []
    for key, repeated in cells.items():
        method, delay, metric = key
        row = dict(method=method, extra_delay=delay, metric=metric)
        for arm in (*REGIMES, "difference"):
            valid = [r[arm] for r in repeated if r[arm] is not None]
            row[arm] = float(np.mean(valid)) if valid else None
        usable = [r["difference"] for r in repeated if r["difference"] is not None]
        sd = lo = hi = None
        if len(usable) > 1:
            sd = np.std(usable, ddof=1)
            half = t.ppf(.975, len(usable)-1)*sd / np.sqrt(len(usable))
            lo, hi = row["difference"] - half, row["difference"] + half
        se = None
        if key in differences:
            # All treatment pairs used these same 1,024 draws, including repeats.
            path_effect = np.mean(differences[key], axis=0)
            n = weights.sum()
            se = np.sqrt(np.sum(weights*(path_effect-row["difference"])**2)/(n*(n-1)))
        row.update(seed_sd=sd, t95_low=lo, t95_high=hi, scenario_se=se)
        summary.append(row)
    write_csv(output / "summary.csv", summary)
    return summary


def plot(output, figures, primary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from rice_reserve.figures import _style, BLUE, CORAL, MUTED

    data = [r for r in read_csv(output / "summary.csv") if r["metric"] == primary]
    seed_data = [r for r in read_csv(output / "by_seed.csv")
                 if r["method"] == "learned" and r["metric"] == primary]
    with plt.rc_context({**_style(), "svg.hashsalt":"e4-standby"}):
        fig, ax = plt.subplots(figsize=(9.8, 5.35))
        fig.subplots_adjust(left=.14, right=.965, bottom=.21, top=.79)
        fig.text(.075,.937,"Does standby reduce the wait for rice?", fontsize=20, weight="bold")
        fig.text(.075,.872,"Philippine tonne-days saved per season compared with commercial procurement alone",
                 fontsize=11.5, color=MUTED)
        for seed in sorted({r["seed"] for r in seed_data}):
            rows = sorted((r for r in seed_data if r["seed"] == seed), key=lambda r:int(r["extra_delay"]))
            ax.plot([int(r["extra_delay"]) for r in rows], [-float(r["difference"]) for r in rows],
                    color=BLUE, alpha=.25, linewidth=1, zorder=2)
        for method, color, label, marker in (("learned", BLUE, "Learned governments", "o"),
                                             ("rule", CORAL, "Stock-and-arrivals rule", "s")):
            rows = sorted((r for r in data if r["method"] == method), key=lambda r:int(r["extra_delay"]))
            x = [int(r["extra_delay"]) for r in rows]
            savings = np.array([-float(r["difference"]) for r in rows])
            ax.plot(x, savings, color=color, marker=marker, lw=2.2, ms=7, label=label, zorder=4)
            if method == "learned" and all(r["t95_low"] for r in rows):
                ax.errorbar(x, savings, yerr=[float(r["difference"])-float(r["t95_low"]) for r in rows],
                            fmt="none", ecolor=color, capsize=5, zorder=3)
        ax.axhline(0, color=MUTED, lw=1, ls="--")
        ax.set_xticks([0,7,21,42])
        ax.set_xlabel("Additional commercial handling time (days)")
        ax.set_ylabel("Tonne-days saved")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(axis="y")
        ax.legend(loc="best", fontsize=10)
        fig.text(.075,.047,"Thin lines show individual training seeds. Bars show 95% t intervals across the five paired seeds.",
                 color=MUTED, fontsize=10)
        figures.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "svg", "pdf"):
            meta = {"svg":{"Date":None}, "pdf":{"CreationDate":None}, "png":{}}[ext]
            fig.savefig(figures / f"e4_wait.{ext}", dpi=180, metadata=meta)
        plt.close(fig)


if __name__ == "__main__":
    from e4.evaluate import PRIMARY
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("results/e4"))
    ap.add_argument("--figures", type=Path, default=Path("figures"))
    args = ap.parse_args()
    plot(args.output, args.figures, PRIMARY)
