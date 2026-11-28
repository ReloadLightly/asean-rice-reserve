"""Distribute shortage changes across countries when the focal decision improves."""
import csv
import gzip
from collections import defaultdict

import numpy as np

from e3.report import COUNTRIES, write


def spillovers(output):
    archive = {}
    groups = defaultdict(lambda: np.zeros(11))
    path = output / "decisions.csv.gz"
    # Keep only the archived comparator in memory. Pair before aggregating.
    for controller in ("archived", "informed"):
        with gzip.open(path, "rt", newline="") as source:
            for r in csv.DictReader(source):
                if (r["distribution"], r["controller"]) != ("natural", controller):
                    continue
                identity = (r["focal_country"], r["lineup"], r["treatment"], r["scenario_seed"])
                unmet = np.array([float(r["unmet_"+c]) for c in COUNTRIES])
                regret = float(r["conditional_regret"])
                if controller == "archived":
                    archive[identity] = regret, unmet
                    continue
                previous, baseline = archive[identity]
                improvement = previous-regret
                delta = unmet-baseline
                weight = float(r["natural_weight"])
                scopes = (("context",r["lineup"],r["treatment"]), ("exposure",r["exposure"],"both"),
                          ("all","all","both"))
                for scale, partners, treatment in scopes:
                    key = (scale,partners,treatment,r["focal_country"],int(r["training_seed"]))
                    a = groups[key]
                    a[0] += weight
                    if improvement > 1e-9:
                        a[1] += weight
                        a[2] += weight*improvement
                        a[3:6] += weight*delta
                        a[6:9] += weight*(delta>1e-9)
                        a[9] += weight*(delta.sum()>1e-9)
                        a[10] += weight*(delta.sum() < -1e-9)
    rows = []
    for (scale,partners,treatment,country,seed),a in groups.items():
        def conditional(x):
            return x/a[1] if a[1] else None
        row = dict(scale=scale,partners=partners,treatment=treatment,focal_country=country,
                   training_seed=seed,share_improved=a[1]/a[0],own_loss_saved_if_improved=conditional(a[2]),
                   regional_shortage_change_if_improved=conditional(a[3:6].sum()),
                   regional_worsened_if_improved=conditional(a[9]),regional_improved_if_improved=conditional(a[10]))
        for j,c in enumerate(COUNTRIES):
            row["shortage_change_if_improved_"+c] = conditional(a[3+j])
            row["shortage_worsened_if_improved_"+c] = conditional(a[6+j])
        rows.append(row)
    write(output / "spillovers.csv",rows)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/e3"))
    spillovers(parser.parse_args().output)
