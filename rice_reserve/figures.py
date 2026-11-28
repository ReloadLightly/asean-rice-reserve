"""Publication figures from saved evaluation records, never from invented data."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.ticker import MaxNLocator
import numpy as np


BACKGROUND = "#0b1120"
PANEL = "#111c30"
BLUE = "#59b7ff"
CYAN = "#7dd3fc"
TEXT = "#e5edf7"
MUTED = "#9eafc8"
GRID = "#2b3d58"
CORAL = "#fb9a8c"
GREEN = "#8bd7bd"
COUNTRIES = ("Indonesia", "Philippines", "Thailand")


def _style():
    return {
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": PANEL,
        "savefig.facecolor": BACKGROUND,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": TEXT,
        "grid.color": GRID,
        "grid.alpha": 0.65,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }


def _save(fig, output, name):
    for extension in ("svg", "png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _outcomes(summary, output, engineering=False):
    fig = plt.figure(figsize=(13.5, 10))
    grid = fig.add_gridspec(2, 2, height_ratios=(1.05, 1), hspace=.54, wspace=.48)
    categories = [
        ("self_insurance", "spot", "National self-insurance", MUTED),
        ("threshold", "spot", "Threshold · spot", "#447ca7"),
        ("threshold", "advance", "Threshold · advance", "#7bafce"),
        ("ppo", "spot", "PPO · spot", BLUE),
        ("ppo", "advance", "PPO · advance", CYAN),
        ("planner", "physical_bound", "Regional planner", GREEN),
    ]
    lookup = {(r["algorithm"], r["treatment"], r["regime"]): r for r in summary["means"]}
    maxima = [lookup[a, t, r]["regional_unmet"] for a, t, _, _ in categories
              for r in ("localized", "correlated")]
    for column, regime in enumerate(("localized", "correlated")):
        ax = fig.add_subplot(grid[0, column])
        values = [lookup[a, t, regime]["regional_unmet"] for a, t, _, _ in categories]
        y = np.arange(len(categories))
        ax.barh(y, values, color=[c[3] for c in categories], height=.60)
        for pos, value in zip(y, values):
            ax.text(value + max(maxima) * .018, pos, f"{value:.2f}", va="center", fontsize=10)
        ax.set_yticks(y, [c[2] for c in categories])
        ax.invert_yaxis()
        ax.set_xlim(0, max(maxima) * 1.18)
        ax.set_xlabel("Regional unmet demand (kt / season)")
        ax.set_title(f"{'A' if column == 0 else 'B'}  {regime.capitalize()} shocks", loc="left", pad=15)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MaxNLocator(5))

    ax = fig.add_subplot(grid[1, :])
    selected = [next(p for p in summary["paired"] if p["regime"] == "all" and
                     p["metric"] == key) for key in
                ("regional_unmet", *(f"unmet_{c}" for c in COUNTRIES))]
    for y, estimate in enumerate(selected):
        seed_values = estimate["seed_differences"]
        offsets = np.linspace(-.12, .12, len(seed_values)) if len(seed_values) > 1 else [0]
        ax.scatter(seed_values, y + np.asarray(offsets), color=MUTED, s=24, zorder=3, alpha=.8)
        if estimate["seed_t95"]:
            ax.plot(estimate["seed_t95"], [y, y], color=BLUE, lw=4, solid_capstyle="round", zorder=2)
        ax.plot(estimate["two_way_bootstrap95"], [y + .17, y + .17], color=CYAN, lw=2.5,
                solid_capstyle="round", zorder=2)
        ax.scatter([estimate["mean_difference"]], [y], color=TEXT, marker="D", s=42, zorder=4)
    ax.axvline(0, color=TEXT, alpha=.6, ls="--", lw=1)
    ax.set_yticks(range(4), ["Region", *COUNTRIES])
    ax.set_ylim(3.55, -.55)
    ax.set_title("C  Paired PPO differences · equal-weight shock mixture", loc="left", pad=14)
    ax.set_xlabel("Advance minus spot unmet demand (kt / season); negative favors advance")
    ax.grid(axis="x")
    handles = [Line2D([], [], color=CYAN, lw=2.5, label="95% paired two-way bootstrap"),
               Line2D([], [], color=MUTED, marker="o", ls="", label="One training-seed difference"),
               Line2D([], [], color=TEXT, marker="D", ls="", label="Mean difference")]
    if any(p["seed_t95"] for p in selected):
        handles.insert(0, Line2D([], [], color=BLUE, lw=4,
                                label="95% t interval across training seeds"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.27), ncol=2,
              fontsize=10, columnspacing=2)
    title = "Held-out shortages and the effect of advance commitments"
    if engineering:
        title = "Engineering check · " + title
    fig.suptitle(title, x=.06, y=.995, ha="left", fontsize=18, fontweight="bold")
    fig.text(.06, .95, "Synthetic reserve-scale seasons · identical held-out shocks in both treatments · 1 kt = 1,000 metric tonnes",
             color=MUTED, fontsize=11)
    _save(fig, output, "outcomes")


def _rolling(values, window):
    return np.asarray([np.mean(values[max(0, i - window + 1):i + 1])
                       for i in range(len(values))])


def _training(results, output, engineering=False):
    paths = sorted(results.glob("*/seed_*/training.csv"))
    if not paths:
        raise FileNotFoundError(f"No training histories under {results}")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    window = 15
    seeds = set()
    for path in paths:
        treatment = path.parent.parent.name
        seed = int(path.parent.name.removeprefix("seed_"))
        seeds.add(seed)
        rows = _read_csv(path)
        x = np.array([float(r["episodes"]) for r in rows]) / 1000
        color = BLUE if treatment == "spot" else CYAN
        style = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))][seed % 5]
        for ax, metric in zip(axes, ("regional_unmet", "precommitted")):
            y = np.array([float(r[metric]) for r in rows])
            ax.plot(x, y, color=color, lw=.55, alpha=.10)
            ax.plot(x, _rolling(y, window), color=color, lw=1.6, alpha=.85,
                    linestyle=style)
    for ax, label, title in zip(axes, ("Regional unmet demand (kt / season)",
                                      "Advance commitments (kt / season)"),
                                ("A  National learning, regional shortages", "B  Promises during learning")):
        ax.set_title(title, loc="left", pad=13)
        ax.set_xlabel("Training seasons per policy triple (thousands)")
        ax.set_ylabel(label)
        ax.grid()
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
    handles = [Line2D([], [], color=BLUE, lw=2, label="Spot"),
               Line2D([], [], color=CYAN, lw=2, label="Advance + spot")]
    handles += [Line2D([], [], color=MUTED,
                       linestyle=["-", "--", "-.", ":", (0, (5, 1, 1, 1))][s % 5],
                       label=f"Seed {s}") for s in sorted(seeds)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, -.07),
               ncol=min(7, len(handles)), fontsize=10)
    title = "Independent PPO training trajectories"
    if engineering:
        title = "Engineering check · " + title
    fig.suptitle(title, x=.06, y=1.07, ha="left", fontsize=18, fontweight="bold")
    fig.text(.06, .985, f"Stochastic training behavior, not held-out performance · lines: trailing {window}-update averages · faint lines: raw batches",
             color=MUTED, fontsize=10.5)
    fig.tight_layout(w_pad=3)
    _save(fig, output, "training")


def _network_panel(ax, episode, frame, countries):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    positions = np.array([[.20, .77], [.80, .77], [.50, .23]])
    metrics = episode["metrics"]
    scenario = episode["scenario"]
    initial = episode["events"][0]["inventory"]
    matrix = np.array(metrics["commitments"] if frame == 0 else metrics["deliveries"])
    if frame != 1:
        for i, j in zip(*np.nonzero(matrix)):
            q = matrix[i, j]
            start, end = positions[i], positions[j]
            both = matrix[j, i] > 0
            curvature = .18 if both else .08
            arrow = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15,
                                    connectionstyle=f"arc3,rad={curvature}",
                                    shrinkA=34, shrinkB=34, lw=1.6 + .18 * q,
                                    color=BLUE if frame == 0 else CYAN,
                                    linestyle="--" if frame == 0 else "-")
            ax.add_patch(arrow)
            delta = end - start
            normal = np.array([delta[1], -delta[0]])
            label_at = (start + end) / 2 + normal * (curvature * .62)
            label = f"{q:g}"
            if frame == 2 and metrics["commitments"][i][j] > 0:
                pre = metrics["commitments"][i][j]
                label += f" ({pre:g} pre)"
            ax.text(*label_at, label, ha="center", va="center", fontsize=10,
                    color=TEXT, bbox={"facecolor": PANEL, "edgecolor": "none", "pad": 2}, zorder=5)
    for i, (country, pos) in enumerate(zip(countries, positions)):
        border = CORAL if frame == 1 and scenario["losses"][i] > 0 else BLUE
        ax.add_patch(Circle(pos, .095, facecolor=BACKGROUND, edgecolor=border, lw=2, zorder=6))
        short = ("IDN", "PHL", "THA")[i]
        ax.text(*pos, short, ha="center", va="center", fontsize=12, fontweight="bold", zorder=7)
        ax.text(pos[0], pos[1] + .13, country, ha="center", va="bottom", fontsize=11,
                bbox={"facecolor": PANEL, "edgecolor": "none", "pad": 1}, zorder=7)
        if frame == 0:
            label = f"Stock {initial[i]:g}\nForecast: {'risk' if scenario['forecasts'][i] else 'safe'}"
        elif frame == 1:
            harvest_event = next(e for e in episode["events"] if e["event"] == "harvest")
            label = f"Harvest {harvest_event['harvest'][i]:g}\nLoss {scenario['losses'][i]:g}"
        else:
            label = f"Unmet {metrics['unmet_by_country'][i]:g}"
        ax.text(pos[0], pos[1] - .13, label, ha="center", va="top", fontsize=10.3,
                color=CORAL if frame == 2 and metrics["unmet_by_country"][i] > 0 else MUTED,
                linespacing=1.5, bbox={"facecolor": PANEL, "edgecolor": "none", "pad": 1}, zorder=7)
    if frame == 0 and matrix.sum() == 0:
        ax.text(.5, .49, "No advance\ncommitments", ha="center", va="center", color=MUTED,
                fontsize=11, linespacing=1.5)
    if frame == 1:
        ax.text(.5, .49, "Same realized\nshock path", ha="center", va="center", color=MUTED,
                fontsize=11, linespacing=1.5)
    if frame == 2:
        ax.text(.5, -.04, f"Regional unmet: {metrics['regional_unmet']:g} kt", ha="center",
                fontsize=11, color=TEXT, fontweight="bold")


def _episode(episode, output, engineering=False):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.7))
    columns = ("1  Binding commitments", "2  Realized harvest shock", "3  Deliveries and shortages")
    subtitles = ("Before harvest · forecasts are private", "Harvests become public in both treatments",
                 "Both markets arrive before domestic demand")
    for column, (title, subtitle) in enumerate(zip(columns, subtitles)):
        axes[0, column].set_title(title + "\n" + subtitle, loc="left", fontsize=12,
                                  linespacing=1.8, pad=16)
    for row, treatment in enumerate(("spot", "advance")):
        for frame in range(3):
            _network_panel(axes[row, frame], episode[treatment], frame, COUNTRIES)
        axes[row, 0].text(-.18, .5, "SPOT ONLY" if treatment == "spot" else "ADVANCE + SPOT",
                          rotation=90, ha="center", va="center", transform=axes[row, 0].transAxes,
                          color=BLUE if treatment == "spot" else CYAN, fontsize=12, fontweight="bold")
    scenario = episode["spot"]["scenario"]
    rule = {
        "median_absolute_difference_among_promises": "Median absolute shortage difference among episodes with promises",
        "first_different_actions": "First held-out episode where treatment actions differ; no advance promises",
        "first_episode": "First held-out episode; no promises or action differences",
    }.get(episode["selection_rule"], episode["selection_rule"])
    title = "One matched season: promises, shocks, and delivery"
    if engineering:
        title = "Engineering check · " + title
    fig.suptitle(title, x=.06, y=.995, ha="left", fontsize=19, fontweight="bold")
    fig.text(.06, .95, f"Training seed {episode['training_seed']} · scenario {scenario['seed']} · {scenario['regime']} shocks · all quantities in kt",
             color=MUTED, fontsize=11)
    fig.text(.06, .922, "Selection: " + rule + "; ties use the lowest scenario seed.", color=MUTED, fontsize=10.5)
    fig.text(.06, .035, "Arrows point from seller to buyer. Dashed: binding promise. Solid: actual delivery; labels in parentheses identify the advance part.",
             color=MUTED, fontsize=10.3)
    fig.text(.06, .012, "This selected trace illustrates decisions; held-out averages and uncertainty are reported separately.",
             color=MUTED, fontsize=10.3)
    fig.subplots_adjust(left=.08, right=.98, top=.85, bottom=.09, wspace=.14, hspace=.25)
    _save(fig, output, "episode")


def make_figures(results_path, output_path):
    """Create SVG, PNG, and PDF artifacts from one completed experiment directory."""
    results = Path(results_path)
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((results / "summary.json").read_text())
    episode = json.loads((results / "episode.json").read_text())
    engineering = "engineering" in results.name
    with plt.rc_context(_style()):
        _outcomes(summary, output, engineering)
        _training(results, output, engineering)
        _episode(episode, output, engineering)
    return [str(output / f"{name}.{ext}") for name in ("outcomes", "training", "episode")
            for ext in ("svg", "png", "pdf")]
