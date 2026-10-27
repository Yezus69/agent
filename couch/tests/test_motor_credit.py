import copy

import numpy as np
import pytest
import torch

from couch.agent import body, credit, play
from couch.agent.motor import Dyn, Store
from couch.tests.test_body import FACT, Eyes, Hud, Tokens, make, step
from couch.tests.test_body_resume import equal, factory, populate, resume_parent
from couch.tests.test_play_learner import Env


def window():
    w = credit.Windows(2)
    planned = np.stack([np.full(20, 12), np.arange(20) % 2], 1)
    w.begin(10, 0, 7, np.zeros(256), [1, 0], [12, 0], planned, True, 1, 0.5)
    return w, planned


def observe(w, t, pad, **kw):
    args = dict(continuous=[True], targets=[7], errors=[[0.5, 0]], visible=[True], first=[False])
    args.update(kw)
    return w.observe(t, np.array([pad]), **args)


def test_interrupted_plan_credits_only_acknowledged_prefixes():
    w, planned = window()
    rows = []
    for t in range(11, 21):
        pad = [12, 0] if t == 11 else planned[t - 12] if t <= 14 else [8, 1]
        rows += observe(w, t, pad)
        if t == 13:
            w.begin(t, 0, 7, np.zeros(256), [1, 0], planned[2], np.tile([8, 1], (20, 1)))
    mine = [r for r in rows if r["t"] == 10]
    assert [r["length"] for r in mine] == [1, 2, 3, 9]
    assert all(r["valid"] for r in mine) and all(r["interrupted"] for r in mine[2:])
    np.testing.assert_array_equal(mine[2]["pads"][:3], planned[:3])
    np.testing.assert_array_equal(mine[3]["pads"][:3], planned[:3])
    np.testing.assert_array_equal(mine[3]["pads"][3:9], np.tile([8, 1], (6, 1)))
    assert mine[2]["matched"] and not mine[3]["matched"]


@pytest.mark.parametrize("broken", ["continuous", "target", "visible", "reset", "staged", "skip"])
def test_unknown_duration_reset_target_loss_and_staged_mismatch_are_censored(broken):
    w, planned = window()
    rows = []
    for t in range(11, 21):
        if broken == "skip" and t == 12:
            continue
        pad = [12, 0] if t == 11 else planned[t - 12]
        kw = {}
        if t == 11:
            kw = {"continuous": [False]} if broken == "continuous" else {"targets": [9]} if broken == "target" else {"visible": [False]} if broken == "visible" else {"first": [True]} if broken == "reset" else {}
            if broken == "staged":
                pad = [8, 1]
        rows += observe(w, t, pad, **kw)
    assert len(rows) == 4 and all(not r["valid"] and r["reason"] for r in rows)


def test_features_ignore_abandoned_suffix_but_retain_last_executed_button():
    torch.manual_seed(51)
    dyn = Dyn(FACT).eval()
    h0, pads = torch.zeros(2, 256), torch.zeros(2, 3, 20, len(FACT), dtype=torch.long)
    for length in (1, 2, 3, 9):
        x = credit.features(dyn, h0, pads, length)
        assert torch.isfinite(x).all() and x.shape == (2, 3, body.NX)
        tail = pads.clone()
        tail[..., length:, 1] = 1
        torch.testing.assert_close(x, credit.features(dyn, h0, tail, length), rtol=0, atol=0)
        earlier = pads.clone()
        earlier[..., length - 1, 1] = 1
        assert not torch.equal(x, credit.features(dyn, h0, earlier, length))
        assert not torch.equal(x, credit.features(dyn, h0, tail, length + 1))


def examples(n=8192, shuffle=False):
    rng = np.random.default_rng(123)
    r = np.zeros(n, credit.dtype(len(FACT)))
    action, goal = rng.integers(2, size=n), rng.choice([-1., 1.], size=n)
    r["length"], r["valid"], r["matched"], r["randomized"] = 3, True, True, True
    r["t"], r["target"], r["pick"], r["prop"] = np.arange(n), 1, action, 0.5
    r["before"][:, 0] = goal
    r["after"][:, 0] = goal + (2 * action - 1) * 0.8
    r["pads"][:, :, 0] = 12
    r["pads"][:, :3, 1] = (rng.permutation(action) if shuffle else action)[:, None]
    return r


def make_local(**kw):
    torch.manual_seed(40)
    dyn = Dyn(FACT).eval()
    model = body.MLP(body.NX, len(body.CONS), hid=32, drop=0)
    return credit.Learner(model, dyn, len(FACT), "cpu", "cpu", True, **kw)


def test_small_replay_budget_and_optimizer_continue_exactly():
    a = make_local(batch=16, replay=4)
    a.sensor_validated = True
    a.inbox.extend(examples(64))
    assert a.update()
    saved = a.state()
    b = make_local(state=saved)
    assert (b.batch, b.replay) == (16, 4)
    assert a.update() and b.update()
    equal(a.state(), b.state())
    count = 2
    while a.update():
        count += 1
    assert count == 16 and a.used == 4 * 64


def accuracy(a):
    h0 = torch.zeros(256, 256)
    pads = torch.zeros(256, 2, 20, len(FACT), dtype=torch.long)
    pads[..., 0] = 12
    pads[:, 1, :3, 1] = 1
    goals = torch.zeros(256, 2)
    goals[:, 0] = torch.where(torch.arange(256) % 2 == 0, -1., 1.)
    with torch.no_grad():
        q = a.scores(a.dyn, h0, pads, goals, 3)
    correct = (q.argmax(1) == (goals[:, 0] < 0)).float()
    return float(torch.where(q.max(1).values - q.min(1).values > 0.5, correct, 0.5).mean())


def test_visual_consequence_update_changes_choices_and_action_shuffle_fails(record_property):
    values = []
    for shuffled in (False, True):
        a = make_local()
        frozen = accuracy(a)
        a.inbox.extend(examples(shuffle=shuffled))
        assert not a.update() and a.steps == 0
        a.sensor_validated = True
        while a.update():
            pass
        a.net = copy.deepcopy(a.live).eval()
        values.append(accuracy(a))
        record_property("shuffled_accuracy" if shuffled else "learned_accuracy", values[-1])
        record_property("shuffled_updates" if shuffled else "learned_updates", a.steps)
        assert a.steps > 0 and frozen == 0.5
    record_property("frozen_accuracy", frozen)
    assert values[0] >= 0.95 and values[1] <= 0.6, values


def test_motor_state_resumes_update_exactly_and_keeps_legacy_state(factory):
    a = factory()
    populate(a)
    before = copy.deepcopy((a.live.state_dict(), a.opt.state_dict(), a.data[:a.ndata], a.words.state()))
    rng = torch.get_rng_state().clone()
    a.enable_motor()
    equal(before, (a.live.state_dict(), a.opt.state_dict(), a.data[:a.ndata], a.words.state()))
    torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)
    a.motor.sensor_validated = True
    a.motor.inbox.extend(examples(256))
    assert a.update()
    path = a.dir.parent / "learner.pt"
    a.save(path).result()
    saved_rng = torch.get_rng_state().clone()
    assert a.update()
    expected = a.motor.state()
    b = factory(path)
    torch.set_rng_state(saved_rng)
    assert b.update()
    equal(expected, b.motor.state())
    assert not b.motor.windows.pending
    equal(before, (b.live.state_dict(), b.opt.state_dict(), b.data[:b.ndata], b.words.state()))


@pytest.mark.parametrize("fault", ["none", "pad", "sequence", "duration", "unattested"])
def test_production_loop_uses_ack_and_rejects_unknown_intervals(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(play, "Eyes", Eyes)
    a, _ = make(tmp_path, n=1, think=False)
    captured = []
    original = a.acknowledge

    def acknowledge(t, pads, continuous):
        original(t, pads, continuous)
        captured.append((t, pads.copy(), continuous.copy(), a.last.copy()))

    a.acknowledge = acknowledge

    class HeldEnv(Env):
        def executed_actions(self):
            pad = self.sent[-1].copy()
            if fault == "pad":
                pad[:, 0] = (pad[:, 0] + 1) % FACT[0]
            return pad

        def submitted_sequences(self):
            return np.array([len(self.sent)])

        def frame_times_ns(self):
            return np.array([len(self.sent) * (200000000 if fault == "duration" else 100000000)])

        def stats(self):
            return {"applied_action_seq": np.array([len(self.sent) - (fault == "sequence")]), "frame_age_ms": np.zeros(1)}

        def deadline_stats(self):
            return {"tick_hz": 10}

        def action_intervals_complete(self):
            return np.array([fault != "unattested"])

    env = HeldEnv(tmp_path, 1, 15)
    store = Store(tmp_path / "store", 1, FACT)
    play.live(env, tmp_path, 1, Tokens(), a, Hud(), store=store, film=0, device="cpu")
    assert captured
    assert all(bool(valid[0]) == (fault == "none") for _, _, valid, _ in captured[1:])
    for t, actual, _, last in captured:
        np.testing.assert_array_equal(actual, last)
        assert np.array_equal(actual, env.sent[t + 1]) == (fault != "pad")


def test_body_records_replanned_windows_and_blocks_unvalidated_visual_labels(tmp_path, monkeypatch):
    a, _ = make(tmp_path, n=1, learn=True, think=False)
    a.enable_motor()
    a.step[0] = {"id": 7, "c": -1, "eps": 0.0, "start": 0, "within": 1000, "decisions": []}

    def steer(t):
        a.son[:] = True
        a.sg[:] = [190, 160]

    monkeypatch.setattr(a, "steer", steer)
    for _ in range(15):
        a.acknowledge(a.t - 1, a.last.copy(), np.ones(1, bool))
        step(a)
    a.disk.submit(lambda: None).result()
    rows = np.fromfile(a.dir / "motor_v1.bin", credit.dtype(len(FACT)))
    assert len(rows) >= 3 and rows["interrupted"].any()
    assert not rows["valid"].any() and (rows["reason"] & 64).all()
    assert not a.update() and a.motor.size == 0
    a.disk.shutdown(wait=True)


def test_delayed_replan_scores_only_remaining_two_pads(tmp_path, monkeypatch):
    a, _ = make(tmp_path, n=1, learn=False, think=False)
    a.enable_motor()
    a.motor.enabled = a.motor.sensor_validated = True
    step(a)
    a.closed[:], a.son[:], a.buf_t[:], a.sg[:] = True, True, 5, [190, 160]
    lengths = []

    def scores(dyn, h0, pads, error, length):
        lengths.append(length)
        return torch.zeros(len(h0), pads.shape[1])

    monkeypatch.setattr(a.motor, "scores", scores)
    a.replan(8, torch.as_tensor(np.stack([a.last, a.next], 1)), a.next.copy())
    assert lengths == [2] and 3 in credit.HORIZONS
    a.disk.shutdown(wait=True)
