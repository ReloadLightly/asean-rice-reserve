"""The targeted E2 intervention changes information without changing legality."""

import numpy as np

from e2.decision import enumerate_decisions, _expectation


def test_preimport_counterfactuals_preserve_current_inventory_and_offers():
    states = enumerate_decisions()  # Also checks every action against hand-derived payoffs.
    for left, right in ((states[0], states[1]), (states[2], states[3])):
        assert left["action_mask"] == right["action_mask"] == [1, 1, 1, 1, 0]
        assert left["inventory"] == right["inventory"]
        before, after = np.array(left["observation"]), np.array(right["observation"])
        changed = [name for name, a, b in zip(left["feature_names"], before, after) if a != b]
        assert changed
        assert all(name.startswith(("commitment_", "export_used_", "import_used_"))
                   for name in changed)
    assert [s["optimal_action"] for s in states] == [3, 0, 3, 3]


def test_exact_mixture_includes_binding_purchases_and_domestic_shortages():
    signed = enumerate_decisions()[1]
    value = _expectation([.25, .25, .25, .25, 0], signed)
    assert value["accepted_kt"] == 2
    assert np.isclose(value["own_loss"], 6.6)
    assert np.isclose(value["own_cost"], 6.6)
    assert value["own_unmet_kt"] == 0
    assert value["regional_unmet_kt"] == 2.5
    assert value["optimal_action_probability"] == .25
