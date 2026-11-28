from fractions import Fraction as F
from itertools import product

from e2.scenarios import support
from rice_reserve.env import make_scenario


def test_support_and_marginals():
    rows = list(support())
    keys = {(tuple(s["losses"]), tuple(s["forecasts"])) for s, _ in rows}
    assert len(rows) == len(keys) == 208
    assert [s["seed"] for s, _ in rows] == list(range(208))
    assert sum(p for _, p in rows) == 1
    for count, expected in [(1, F(1, 2)), (2, F(1, 4)), (3, F(1, 4))]:
        assert sum(p for s, p in rows if sum(x > 0 for x in s["losses"]) == count) == expected
    assert sum(p for s, p in rows if s["regime"] == "localized") == F(1, 2)
    for i in range(3):
        assert sum(p for s, p in rows if s["losses"][i] > 0) == F(7, 12)
        assert sum(p for s, p in rows if s["losses"][i] == 10) == F(7, 24)
        assert sum(p for s, p in rows if s["forecasts"][i]) == F(13, 24)
    for errors in product((0, 1), repeat=3):
        actual = sum(p for s, p in rows if tuple(
            int(f != (loss > 0)) for f, loss in zip(s["forecasts"], s["losses"])
        ) == errors)
        assert actual == F(3 ** (3 - sum(errors)), 64)
    for seed in range(512):
        s = make_scenario(seed)
        assert (tuple(s["losses"]), tuple(s["forecasts"])) in keys
