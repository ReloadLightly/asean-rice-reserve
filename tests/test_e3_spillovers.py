import csv
import gzip

import pytest

from e3.spillovers import spillovers
from e3.report import read


def test_neighbor_effects_condition_on_the_same_improved_focal_decisions(tmp_path):
    # The first atom reduces focal regret and allocates shortage to a partner.
    # The second increases regret and must not dilute the conditional estimate.
    rows = []
    for controller, outcomes in [
        ("archived", [(4, 2, 0), (0, 1, 5)]),
        ("informed", [(1, 0, 4), (2, 0, 1)]),
    ]:
        for i, (regret, own, partner) in enumerate(outcomes):
            rows.append(dict(distribution="natural", controller=controller, focal_country="Indonesia",
                             lineup="02", treatment="spot", scenario_seed=str(i), training_seed=0,
                             exposure="recombined", natural_weight=[.25, .75][i], conditional_regret=regret,
                             unmet_Indonesia=own, unmet_Philippines=partner, unmet_Thailand=0))
    with gzip.open(tmp_path/"decisions.csv.gz", "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    spillovers(tmp_path)
    row, = (r for r in read(tmp_path/"spillovers.csv") if r["scale"]=="context")
    assert float(row["share_improved"]) == pytest.approx(.25)
    assert float(row["own_loss_saved_if_improved"]) == pytest.approx(3)
    assert float(row["shortage_change_if_improved_Philippines"]) == pytest.approx(4)
    assert float(row["regional_shortage_change_if_improved"]) == pytest.approx(2)
    assert float(row["regional_worsened_if_improved"]) == pytest.approx(1)
