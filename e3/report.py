"""Aggregate exact E3 outcome panels across partner lineups and learner seeds."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

COUNTRIES = ("Indonesia", "Philippines", "Thailand")
LINEUPS = ("00", "22", "02", "20", "33", "44")
EXPOSURE = ("familiar", "recombined", "held_out")
METRICS = ("own_loss", "conditional_regret", "regional_unmet", "nonforced_frequency",
           "consequential_frequency", "short_nonforced_mass", "covered_nonforced_mass",
           "delta_archived_own_loss", "delta_archived_regional_unmet",
           *(f"unmet_{c}" for c in COUNTRIES), *(f"delta_archived_unmet_{c}" for c in COUNTRIES))
RATES = {"optimal_rate_consequential": "consequential_frequency",
         "buy_if_short_nonforced": "short_nonforced_mass",
         "decline_if_covered_nonforced": "covered_nonforced_mass"}


def read(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def write(path, data):
    with path.open("w", newline="") as out:
        table = csv.DictWriter(out, fieldnames=list(data[0]))
        table.writeheader()
        table.writerows(data)


def pool(rows):
    """Equal cell mass for levels; weight conditional rates by their denominator."""
    pooled = {k: mean(float(row[k]) for row in rows) for k in METRICS}
    for metric, mass in RATES.items():
        active = [row for row in rows if float(row[mass]) > 0]
        pooled[metric] = (sum(float(row[metric])*float(row[mass]) for row in active) /
                          sum(float(row[mass]) for row in active)) if active else None
    return pooled


def tables(output):
    raw = [r for r in read(output / "evaluation.csv") if r["regime"] == "all"]
    groups = defaultdict(list)
    for r in raw:
        # Each reported combination weights its available treatment/lineup cells equally.
        scopes = [("lineup", r["lineup"], r["focal_country"]),
                  ("exposure", r["exposure"], r["focal_country"]),
                  ("rotation", r["exposure"], "All"),
                  ("all_lineups", "all", r["focal_country"])]
        for scale, partners, focal in scopes:
            key = (scale, partners, r["distribution"], focal, r["controller"], int(r["training_seed"]))
            groups[key].append(r)
    seeds = []
    for key, rows in groups.items():
        scale, partners, distribution, country, controller, seed = key
        seeds.append(dict(scale=scale, partners=partners, distribution=distribution, country=country,
                          controller=controller, seed=seed, cells=len(rows), **pool(rows)))
    write(output / "pooled_by_seed.csv", seeds)
    by_method = defaultdict(list)
    for r in seeds:
        by_method[tuple(r[k] for k in ("scale","partners","distribution","country","controller"))].append(r)
    rows = []
    for key, repeated in by_method.items():
        row = dict(zip(("scale","partners","distribution","country","controller"), key))
        row.update(n_seeds=len(repeated) if key[-1] in ("informed", "mask_only") else 0,
                   cells_per_seed=repeated[0]["cells"])
        for metric in (*METRICS, *RATES):
            vals = [r[metric] for r in repeated if r[metric] is not None]
            row[metric] = mean(vals) if vals else None
            if metric in ("conditional_regret", "delta_archived_own_loss", "delta_archived_regional_unmet"):
                sd = stdev(vals) if len(vals)>1 else None
                row[metric+"_seed_sd"] = sd
                row[metric+"_seed_t95_halfwidth"] = (float(t.ppf(.975, len(vals)-1))*sd/(len(vals)**.5)
                                                     if sd is not None else None)
        rows.append(row)
    write(output / "pooled_results.csv", rows)
    return rows


def make_figure(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    from rice_reserve.figures import _style, TEXT, MUTED, PANEL, BACKGROUND

    lookup = {(r["controller"], r["country"], r["partners"]): r for r in rows
              if r["distribution"] == "natural" and r["scale"] == "lineup"}
    panels = (("archived", "Archived focal policy"), ("mask_only", "Learns from the legal mask"),
              ("informed", "Learns from the full observation"))
    matrices = [np.array([[lookup[m,c,s]["conditional_regret"] for s in LINEUPS] for c in COUNTRIES])
                for m, _ in panels]
    opportunity = np.array([[lookup["archived",c,s]["consequential_frequency"] for s in LINEUPS]
                            for c in COUNTRIES])
    cmap = LinearSegmentedColormap.from_list("shortage", [PANEL, "#21517a", "#54b5ed", "#bcecff"])
    maximum = max(x.max() for x in matrices)
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(3, 1, figsize=(10.6, 8.3))
        fig.subplots_adjust(left=.17, right=.965, bottom=.145, top=.86, hspace=.76)
        fig.text(.04,.958,"How much national loss could a better purchase avoid?",fontsize=19,
                 color=TEXT,weight="bold")
        fig.text(.04,.907,"Excess over the best observable decision · cost units per natural season",
                 fontsize=12,color=MUTED)
        for ax, matrix, (_, title) in zip(axes, matrices, panels):
            ax.imshow(matrix, cmap=cmap, vmin=0, vmax=max(1e-5,maximum), aspect="auto")
            ax.set_title(title, loc="left", fontsize=13, pad=7)
            ax.set_yticks(range(3), COUNTRIES)
            ax.set_xticks(range(6), LINEUPS)
            ax.tick_params(length=0)
            for col in (1.5,3.5):
                ax.axvline(col, color=BACKGROUND, lw=4)
            for i in range(3):
                for j in range(6):
                    label = f"{max(0,matrix[i,j]):.2f}" if opportunity[i,j]>0 else "—"
                    ax.text(j,i,label,ha="center",va="center",size=11,
                            color=BACKGROUND if matrix[i,j] > .62*maximum else TEXT)
        fig.text(.03,.060,"00 / 22  familiar pairs       02 / 20  recombined pairs       33 / 44  held-out partners",
                 fontsize=11,color=TEXT)
        fig.text(.03,.022,"Both trading treatments weighted equally. Learner cells average five seeds.  —  No consequential choice.",
                 fontsize=10,color=MUTED)
        output.mkdir(parents=True,exist_ok=True)
        for ext in ("png","svg","pdf"):
            fig.savefig(output / ("e3_regret."+ext),dpi=165,bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e3"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    args = parser.parse_args()
    make_figure(tables(args.output), args.figures)
