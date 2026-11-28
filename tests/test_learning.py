"""Checks of actual optimization, legal inference, and resumable training."""

import numpy as np
import pytest
import torch

from rice_reserve.env import RiceReserveEnv
from rice_reserve.learning import ActorCritic, _read_checkpoint, load_policy, train, training_scenario_seed


def test_masked_distribution_never_selects_illegal_action():
    torch.set_num_threads(1)
    model = ActorCritic(3, 5)
    observations = torch.zeros((256, 3))
    masks = torch.tensor([[0, 0, 1, 0, 0]]).repeat(256, 1)
    distribution = model.distribution(observations, masks)
    assert torch.equal(distribution.sample(), torch.full((256,), 2))
    assert torch.equal(distribution.probs[:, 2], torch.ones(256))


def test_training_updates_parameters_and_reloads_legal_policy(tmp_path):
    path = train("advance", 7, updates=2, batch_size=4, outdir=tmp_path / "trained")
    checkpoint = _read_checkpoint(path)
    assert checkpoint["initial_parameter_hash"] != checkpoint["final_parameter_hash"]
    assert checkpoint["completed_episodes"] == 8
    assert all(np.isfinite(row["value_loss"]) for row in checkpoint["history"])
    policy = load_policy(path)
    env = RiceReserveEnv(treatment="advance")
    observations, _ = env.reset(seed=1_000_000_000)
    while env.agents:
        actions = policy.actions(observations)
        assert all(observations[a]["action_mask"][value] for a, value in actions.items())
        observations, _, _, _, _ = env.step(actions)


def test_resume_is_identical_to_uninterrupted_training(tmp_path):
    full = train("advance", 3, updates=3, batch_size=4, outdir=tmp_path / "full")
    split_dir = tmp_path / "split"
    train("advance", 3, updates=1, batch_size=4, outdir=split_dir)
    resumed = train("advance", 3, updates=3, batch_size=4, outdir=split_dir, resume=True)
    expected, actual = _read_checkpoint(full), _read_checkpoint(resumed)
    assert expected["final_parameter_hash"] == actual["final_parameter_hash"]
    assert expected["history"] == actual["history"]
    assert torch.equal(expected["torch_rng_state"], actual["torch_rng_state"])
    for agent in expected["agents"]:
        for key in expected["model_states"][agent]:
            assert torch.equal(expected["model_states"][agent][key], actual["model_states"][agent][key])
    with pytest.raises(ValueError, match="batch_size"):
        train("advance", 3, updates=4, batch_size=8, outdir=split_dir, resume=True)


def test_training_seed_namespace_and_pairing():
    assert training_scenario_seed(0, 0) == 1_000_000
    seeds = {training_scenario_seed(s, e) for s in range(5) for e in range(100)}
    assert len(seeds) == 500
    assert max(seeds) < 1_000_000_000
    with pytest.raises(ValueError):
        training_scenario_seed(0, 10_000_000)
