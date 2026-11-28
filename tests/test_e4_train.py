"""E4 chosen national feedback, legal exploration and exact resumption."""

from collections import Counter
import random

import pytest

from e4.train import (CountryPolicy, Settings, exploration_epsilon, load_policy,
                      read_checkpoint, rng_seed, train)


def test_selected_action_only_and_country_separation():
    ph, vn = CountryPolicy("PH"), CountryPolicy("VN")
    ph.update("ph_order0", (1, 0), (0, 1, 2), 1, -10)
    ph.update("ph_order0", (1, 0), (0, 1, 2), 1, -30)
    ph.update("ph_order0", (1, 0), (0, 1, 2), 0, -50)
    row = ph.table[("ph_order0", (1, 0), (0, 1, 2))]
    assert row == {0: (1, -50), 1: (2, -40)}
    assert 2 not in row
    assert not vn.table and not vn.pooled
    restored = CountryPolicy.from_dict(ph.to_dict())
    assert restored.table == ph.table and restored.pooled == ph.pooled
    assert restored.occupancy()["ph_order0"] == {
        "observed_states": 1, "legal_state_actions": 3,
        "sampled_state_actions": 2, "sampled_decisions": 3}


def test_greedy_mask_ties_and_unseen_fallback_has_no_unvisited_bias():
    policy = CountryPolicy("PH")
    diagnostics = Counter()
    assert policy.action("order", (1,), (2, 4), diagnostics=diagnostics) == 2
    assert diagnostics == {"lowest": 1}
    policy.update("order", (1,), (2, 4), 4, -20)
    # Existing-state zero initialization is the preregistered learning rule.
    assert policy.action("order", (1,), (2, 4), diagnostics=diagnostics) == 2
    # An unseen state must not choose the unobserved zero-valued action.
    assert policy.action("order", (99,), (2, 4), diagnostics=diagnostics) == 4
    assert diagnostics == {"lowest": 1, "exact": 1, "pooled": 1}
    policy.update("order", (1,), (2, 4), 2, -20)
    assert policy.action("order", (1,), (2, 4)) == 2
    # Exact legal sets and stages do not share fallback samples.
    assert policy.action("order", (99,), (0, 4)) == 0
    assert policy.action("other", (99,), (2, 4)) == 2
    rng = random.Random(5)
    draws = [policy.action("order", (), (2, 4), rng=rng, epsilon=1, training=True)
             for _ in range(100)]
    assert set(draws) == {2, 4}
    with pytest.raises(ValueError, match="illegal"):
        policy.update("order", (), (2, 4), 3, 0)


def test_schedule_and_paired_exogenous_seed():
    settings = Settings()
    assert exploration_epsilon(0) == 1
    assert exploration_epsilon(49_151) == pytest.approx(.1)
    assert exploration_epsilon(65_535) == pytest.approx(.1)
    assert exploration_epsilon(20_000) > exploration_epsilon(40_000)
    assert rng_seed(3, "scenario", "commercial") == rng_seed(3, "scenario", "standby")
    assert rng_seed(3, "PH", "commercial") != rng_seed(3, "VN", "commercial")
    assert rng_seed(3, "PH", "commercial") != rng_seed(3, "PH", "standby")


def test_exact_partial_resume_and_paired_paths(tmp_path):
    from e4.env import Env, Scenario

    settings = Settings(checkpoint_interval=16)
    full_path = train("standby", 4, tmp_path / "full", episodes=48, settings=settings)
    train("standby", 4, tmp_path / "split", episodes=19, settings=settings)
    split_path = train("standby", 4, tmp_path / "split", episodes=48, resume=True, settings=settings)
    full, split = read_checkpoint(full_path), read_checkpoint(split_path)
    for field in ("policies", "random_states", "history", "pending_reward_block", "delay_counts",
                  "scenario_stream_digest", "occupancy", "completed_episodes"):
        assert full[field] == split[field], field
    completed_bytes = split_path.read_bytes()
    train("standby", 4, tmp_path / "split", episodes=48, resume=True, settings=settings)
    assert split_path.read_bytes() == completed_bytes
    commercial = read_checkpoint(train("commercial", 4, tmp_path / "full", episodes=48,
                                       settings=settings))
    assert commercial["scenario_stream_digest"] == full["scenario_stream_digest"]
    assert commercial["delay_counts"] == full["delay_counts"]
    policy = load_policy(full_path)
    env = Env(regime="standby", extra_delay=7, scenario=Scenario.sample(random.Random(90)))
    diagnostics = Counter()
    while not env.done:
        action = policy.action(env, diagnostics=diagnostics)
        assert action in env.legal_actions
        env.step(action)
    assert sum(diagnostics.values()) == 7
    assert sum(x["sampled_decisions"] for x in full["occupancy"]["PH"].values()) == 4*48
    assert sum(x["sampled_decisions"] for x in full["occupancy"]["VN"].values()) == 3*48
    for country in ("PH", "VN"):
        reward_total = sum(row[f"{country}_mean_reward"] * row["block_episodes"]
                           for row in full["history"])
        for _stage, _legal, action_rows in full["policies"][country]["pooled"]:
            assert all(n > 0 for _a, n, _total in action_rows)
        stage_returns = {}
        for stage, _legal, action_rows in full["policies"][country]["pooled"]:
            stage_returns[stage] = stage_returns.get(stage, 0) + sum(total for _a, _n, total in action_rows)
        assert all(value == pytest.approx(reward_total) for value in stage_returns.values())
    with pytest.raises(ValueError, match="settings"):
        train("standby", 4, tmp_path / "split", episodes=49, resume=True)
    with pytest.raises(FileExistsError):
        train("standby", 4, tmp_path / "split", episodes=49, settings=settings)


def test_cli_resume_starts_missing_job(tmp_path, monkeypatch):
    import e4.train as module

    captured = {}

    def fake_train(**kwargs):
        captured.update(kwargs)
        return tmp_path / "checkpoint.json"

    monkeypatch.setattr(module, "train", fake_train)
    module._train_job({"regime": "standby", "seed": 2, "output": tmp_path,
                       "episodes": 32, "resume": True})
    assert captured["resume"] is False
