"""Sample-feedback learner, information restriction, and exact continuation."""

import numpy as np
import pytest
import torch

from e3.train import (MaskMeans, Settings, epsilon_greedy, exploration_epsilon,
                      load_decision_policy, read_checkpoint, seed_sequence, train)


def test_mask_only_updates_only_sampled_actions():
    means = MaskMeans()
    masks = np.array([[1, 1, 1, 1, 0]] * 3, dtype=bool)
    means.update(masks, np.array([0, 2, 2]), np.array([-10, -2, -4]))
    assert means.counts[15].tolist() == [1, 0, 2, 0, 0]
    np.testing.assert_array_equal(means.values(masks)[0], [-10, 0, -3, 0, 0])
    assert means.counts.sum() == 3


def test_exploration_masks_ties_and_independent_streams():
    q = np.array([[0, 1, 1, 9, 9]], dtype=float)
    mask = np.array([[1, 1, 1, 0, 0]], dtype=bool)
    np.testing.assert_allclose(epsilon_greedy(q, mask, 0), [[0, 1, 0, 0, 0]])
    np.testing.assert_allclose(epsilon_greedy(q, mask, 1), [[1/3, 1/3, 1/3, 0, 0]])
    assert exploration_epsilon(0) == 1
    assert exploration_epsilon(511) == pytest.approx(.1)
    assert not np.array_equal(seed_sequence(0, 0, 0, 0).generate_state(4),
                              seed_sequence(1, 0, 0, 0).generate_state(4))


def test_training_uses_chosen_feedback_and_resumes_exactly(tmp_path, monkeypatch):
    from e3 import histories

    class Batch:
        def __init__(self, size, seed):
            rng = np.random.default_rng(seed)
            self.observations = rng.random((size, 36), dtype=np.float32)
            self.masks = np.tile([1, 1, 1, 1, 0], (size, 1)).astype(bool)
            self.used = False

        def settle(self, actions):
            assert not self.used
            self.used = True
            # This sampler exposes one chosen feedback vector, never a table
            # of rewards for actions the learner did not take.
            return -10*(actions - (self.observations[:, 0] > .5))**2

    class Sampler:
        def __init__(self, **kwargs):
            pass

        def sample(self, size, seed):
            return Batch(size, seed)

    monkeypatch.setattr(histories, "NaturalTrainingSampler", Sampler)
    settings = Settings(batch_size=8)
    full = train(0, 4, tmp_path / "full", updates=3, settings=settings)
    train(0, 4, tmp_path / "split", updates=1, settings=settings)
    split = train(0, 4, tmp_path / "split", updates=3, settings=settings, resume=True)
    a, b = read_checkpoint(full), read_checkpoint(split)
    assert a["initial_parameter_sha256"] != a["final_parameter_sha256"]
    assert a["final_parameter_sha256"] == b["final_parameter_sha256"]
    assert a["history"] == b["history"]
    assert torch.equal(a["mask_counts"], b["mask_counts"])
    assert torch.equal(a["mask_reward_sums"], b["mask_reward_sums"])
    assert a["mask_counts"].sum().item() == 24
    for variant in ("informed", "mask_only"):
        policy = load_decision_policy(full, variant)
        batch = Batch(8, 9)
        actions = policy.actions(batch.observations, batch.masks)
        assert batch.masks[np.arange(8), actions].all()
        if variant == "mask_only":
            np.testing.assert_array_equal(actions, policy.actions(batch.observations[::-1], batch.masks))
    with pytest.raises(ValueError, match="training_seed"):
        train(0, 5, tmp_path / "split", updates=4, resume=True, settings=settings)
