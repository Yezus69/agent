"""Delayed controls must be attributed to the observation transition they actually caused."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.gamespec import ActionHead, ActionSpace  # noqa: E402
from agent.pilot import GCSL, GCSLConfig, Pilot  # noqa: E402
from agent.replay import Replay  # noqa: E402


SPACE = ActionSpace((ActionHead("control", 3, kind="axis", vectors=((0, 0), (1, 0), (-1, 0))),))


def _pilot():
    return Pilot(SPACE, feat_dim=4, eye_proj=8, goal_proj=4, gru=12, chunk=2,
                 use_thumb=False, use_heading=False)


def _replay():
    rp = Replay(1, 4, 1, ring_steps=80, window_len=16, reservoir_windows=0, valued_windows=0, seed=17)
    for t in range(110):
        feat = np.array([[np.cos(t / 10), np.sin(t / 10), 0, 0]], dtype=np.float32)
        rp.add(feat, np.zeros((1, 45, 80, 3), np.uint8), np.array([[1 + t % 2]]),
               np.array([0]), np.zeros(1, np.uint8), np.array([-1]), np.zeros(1))
    return rp


@pytest.mark.parametrize("lag", [0, 1])
def test_executed_action_and_pending_prefix_align_across_ring_wrap(lag):
    rp = _replay()
    learner = GCSL(_pilot(), rp, torch.device("cpu"),
                   GCSLConfig(batch=16, T=3, k_min=1, k_max=3, lag=lag, mix=(1, 0, 0)))
    batch = learner.batch()
    assert batch is not None
    sample, executed, pending = batch[11], batch[17], batch[18]
    np.testing.assert_array_equal(executed.numpy().transpose(1, 0, 2), rp.action[sample.rows])
    # The inverse label belongs to t->t+1 even when the policy decides action t+1.
    np.testing.assert_array_equal(rp.step[sample.nxt], rp.step[sample.rows] + 1)
    if lag:
        assert torch.all(executed != batch[5][:, :, 0])
        expected = SPACE.onehot(rp.action[sample.rows].reshape(-1, 1)).reshape(16, 3, -1)
        np.testing.assert_array_equal(pending.numpy().transpose(1, 0, 2), expected)
        assert learner.actor.dynamics_lag == 1
    else:
        assert pending is None
    valid = sample.fwd_mask.astype(bool)
    np.testing.assert_array_equal(rp.step[sample.fwd_rows][valid],
                                  (rp.step[sample.rows] + lag + learner.pilot.chunk)[valid])
    # Never teach the press executed after the goal has already been reached.
    for b, t, c in np.argwhere(sample.act_mask):
        assert rp.step[sample.act_rows[b, t, c]] < rp.step[sample.goal_rows[b, 2]]


def test_delayed_forward_model_learns_effect_of_pending_intervention():
    """Identical pictures and proposed chunks have different outcomes when a different press is pending."""
    torch.manual_seed(8)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        pilot = _pilot()
        pilot.dynamics_lag = 1
        feat = torch.zeros(16, 4)
        chunks = torch.zeros(16, 1, 2, 1, dtype=torch.long)
        pending_actions = np.tile([[1], [2]], (8, 1))
        pending = torch.from_numpy(SPACE.onehot(pending_actions))
        target = torch.zeros(16, 1, 4)
        target[:, 0, 0] = torch.from_numpy(np.where(pending_actions[:, 0] == 1, 1.0, -1.0))
        opt = torch.optim.Adam(list(pilot.fwd.parameters()) + list(pilot.fwd_pending.parameters()), lr=0.003)
        with pytest.raises(ValueError, match="currently executing action"):
            pilot.forward_delta(feat, feat, chunks)
        for _ in range(100):
            prediction = pilot.forward_delta(feat, feat, chunks, pending_onehot=pending)
            loss = (prediction - target).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            good = pilot.forward_delta(feat, feat, chunks, pending_onehot=pending)
            wrong = pilot.forward_delta(feat, feat, chunks, pending_onehot=pending.flip(0))
        assert (good - target).square().mean() < 0.002
        assert (wrong - target).square().mean() > 0.8
    finally:
        torch.set_num_threads(old_threads)


def test_legacy_policy_keeps_forward_predictions_and_relearns_inverse_heads():
    old = _pilot()
    legacy = dict(old.state_dict())
    legacy.pop("fwd_pending.weight")
    legacy["idm.0.weight"] = torch.zeros(3, old.gru_dim + 8)
    new = _pilot()
    new.load_state_dict(legacy)
    feat = torch.randn(3, 4)
    chunks = torch.zeros(3, 1, 2, 1, dtype=torch.long)
    torch.testing.assert_close(old.forward_delta(feat, feat, chunks), new.forward_delta(feat, feat, chunks))
    assert new.idm[0].in_features == 16
    assert torch.count_nonzero(new.idm[0].weight) > 0
