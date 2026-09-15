from types import SimpleNamespace

import numpy as np
import pytest
import torch

from couch.learn import trainer as module
from couch.learn.trainer import Trainer
from couch.learn.vtrace import vtrace
from couch.student.model import PERCEPTION


def prepared():
    t = Trainer.__new__(Trainer)
    t.lc = dict(B=1, T=8, T_extra=1, burnin=0, bc={})
    t.cfg = dict(
        rewards=dict(completion=1.0, root_in_local=1.0, death=0.5),
        perception=dict(idm=dict(stream_B=1)),
        student=dict(planner=dict(loops_train_max=1)),
    )
    t.gamma, t.counters = 0.9, dict(carried_rewards=0)
    win = dict(goal_instance_id=np.ones((1, 9), np.int64))
    lab = {key: np.zeros((1, 9), bool) for key in ("completion", "life_lost", "reset", "mask")}
    lab["mask"][0, 2:4] = True
    lab["r_root"] = np.arange(1, 10, dtype=np.float32)[None]
    lab["phi"] = np.zeros((1, 9), np.float32)
    lab["life_valid"] = np.ones((1, 9), bool)
    return t, win, lab


@pytest.mark.parametrize("tick,row", [(0, 0), (1, 1), (2, 1), (3, 1), (4, 2), (8, None)])
def test_carried_row_masks_exact_unknown_transition_interval(tick, row):
    t, win, lab = prepared()
    original = t.rows(win, lab)
    lab["life_valid"][0, tick] = False
    actual = t.rows(win, lab)
    expected = original["valid"].copy()
    if row is not None:
        expected[0, row] = False
    np.testing.assert_array_equal(actual["valid"], expected)
    for key in original.keys() - {"valid"}:
        np.testing.assert_array_equal(actual[key], original[key])
    assert actual["keep"][0, :6].tolist() == [0, 1, 4, 5, 6, 7]
    assert actual["nxt"][0, :6].tolist() == [1, 4, 5, 6, 7, 8]


@pytest.mark.parametrize("terminal", ["life_lost", "reset", "completion"])
def test_known_terminal_and_default_continuation_are_unchanged(terminal):
    t, win, lab = prepared()
    lab[terminal][0, 3] = True
    actual = t.rows(win, lab)
    del lab["life_valid"]
    default = t.rows(win, lab)
    for key in default:
        np.testing.assert_array_equal(actual[key], default[key])
    assert actual["valid"][0, 1] and not actual["cont"][0, 1]


def test_unknown_carried_row_stops_vtrace_without_erasing_later_segment():
    t, win, lab = prepared()
    lab["life_valid"][0, 3] = False
    rows = {key: torch.as_tensor(value) for key, value in t.rows(win, lab).items()}
    r, cont, disc, end, valid = (rows[key] for key in ("r", "cont", "disc", "seg_end", "valid"))
    values = torch.arange(8, dtype=torch.float32)[None]
    bootstrap = values + 10
    ratio = torch.zeros_like(values)
    targets, advantage = vtrace(r, values, bootstrap, ratio, cont, disc, end, valid, 0.95)
    torch.testing.assert_close(targets[0, 0], r[0, 0] + disc[0, 0] * bootstrap[0, 0])
    torch.testing.assert_close(advantage[0, 0], targets[0, 0] - values[0, 0])
    assert targets[0, 1] == 0 and advantage[0, 1] == 0
    later = [x[:, 2:6] for x in (r, values, bootstrap, ratio, cont, disc, end, valid)]
    later_targets, later_advantage = vtrace(*later, 0.95)
    torch.testing.assert_close(targets[:, 2:6], later_targets)
    torch.testing.assert_close(advantage[:, 2:6], later_advantage)
    changed = r.clone()
    changed[:, 1:] += 1000
    next_targets, _ = vtrace(changed, values, bootstrap, ratio, cont, disc, end, valid, 0.95)
    torch.testing.assert_close(targets[0, 0], next_targets[0, 0])
    assert next_targets[0, 2] > targets[0, 2]
    assert cont[0, :6].all() and valid[0, 2:6].all()


def test_actual_sampler_carries_unknown_life_mask_into_rows(monkeypatch):
    t, win, lab = prepared()
    lab["life_valid"][0, 3] = False
    t.replay = SimpleNamespace(
        sample_windows=lambda *args, **kwargs: win,
        goal_inputs=lambda ids: np.zeros((*ids.shape, 1), np.float32),
    )
    t.providers = dict(
        labels=lambda *args: lab,
        attempts=lambda: None,
        labeled=lambda: None,
        hud=lambda: None,
        skill=lambda: None,
    )
    t.n_sampled, t.rng, t.sw, t.version = 0, np.random.default_rng(0), {}, None
    t.stream, t.device = None, torch.device("cpu")
    monkeypatch.setattr(module, "idm_pairs", lambda *args: None)
    batch = t.sample()
    assert not batch["rows"]["valid"][0, 1]
    assert batch["rows"]["valid"][0, 2:6].all()
    assert not batch["lab"]["life_valid"][0, 3]


@pytest.mark.parametrize("independent", [False, True])
def test_actual_wm_masks_unknown_reward_and_continuation_gradients(independent):
    reward = torch.zeros(1, 4, 255, requires_grad=True)
    continuation = torch.zeros(1, 4, requires_grad=True)
    z = torch.zeros(1, 4, 2)
    wm = dict(
        hz=z,
        F_hat=torch.zeros(1, 4, 1, 2),
        c_hat=z,
        q_logits=torch.zeros(1, 4, 1, 2),
        p_logits=torch.zeros(1, 4, 1, 2),
        cont_logit=continuation,
        loc=z,
    )
    goal = dict(R_L=reward, D_goal=torch.zeros(1, 4), lt=z, s_prime=z, gctx=z)
    student = SimpleNamespace(
        wm_forward=lambda *args: (wm, None),
        goal_path=lambda *args: (goal, None),
        open_loop=lambda *args: torch.zeros(3, 1, 1, 2),
        d_h=1,
        unimix=0.01,
    )
    trainer = SimpleNamespace(
        student=student,
        lc=dict(T=3, free_bits=1.0, open_loop=dict(K=1, decay=0.5)),
        device=torch.device("cpu"),
        open_starts=0,
        sem=lambda *args: {},
    )
    d = {key: z for key in PERCEPTION}
    d["F"] = torch.zeros(1, 4, 1, 2)
    d.update(
        a=torch.zeros(1, 4, 1),
        ambiguous=torch.zeros(1, 4),
        h=z,
        t=torch.arange(4)[None],
        g_in=z,
        g_sem=z,
        ledger_in=z,
        ledger_mask=z,
        ring=(),
        seg_id=torch.zeros(1, 4),
        completion=torch.zeros(1, 4),
        life_lost=torch.zeros(1, 4),
        reset=torch.tensor([[0, 0, 1, 0]]),
        r_rl=torch.zeros(1, 4),
        local_valid=torch.tensor([[True, True, False, True]]),
        loc_target=z,
        loc_valid=torch.zeros(1, 4, dtype=torch.bool),
    )
    if independent:
        d["life_valid"] = torch.tensor([[True, False, True, True]])
    loss = Trainer.wm(trainer, d)
    (loss["RL"] + loss["cont"]).backward()
    assert reward.grad[0, 0].abs().sum() > 0
    assert (reward.grad[0, 1].abs().sum() == 0) == independent
    assert reward.grad[0, 2:].abs().sum() == 0
    assert continuation.grad[0, 0] < 0 and continuation.grad[0, 2] > 0
    assert (continuation.grad[0, 1] == 0) == independent
    assert continuation.grad[0, 3] == 0
