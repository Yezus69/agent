from types import SimpleNamespace
import shutil

import numpy as np
import pytest
import torch

from couch.agent.one import GRID, K, NB, STICK
from couch.agent.retry import Retry, load_trials


class NativeBuffers(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = {}
        self.retry = SimpleNamespace(family_gain=torch.zeros(2), op_support=torch.zeros(3, STICK, dtype=torch.bool))
        self.register_buffer("words", torch.zeros(1, 1))
        self.register_buffer("steer_grid_count", torch.tensor(1))
        self.register_buffer("steer_grid_actions", torch.zeros(STICK, 3))
        self.steer_grid_actions[12, -1] = -1


def run_trial(path, monkeypatch, event=None, collect=True, family=None):
    model = NativeBuffers()
    if family is not None:
        model.retry.family_gain = torch.tensor(family)
    seed = next(s for s in range(10) if np.random.default_rng(s + 601).integers(3) == 1)
    trial = Retry(model, 1, 3, seed, path, collect)
    original = np.array([[9, 0, 1, 0, 0, 0, 0, 0]], np.uint8)
    prev = original.copy()
    output, reads = {}, []

    def ranks(net, tick, bodies, pad):
        old = (tick - 3) % 4
        new = tick % 4
        reads.append((tick, int(trial.screens[old, 0, 0, 0, 0]), int(trial.screens[new, 0, 0, 0, 0])))
        return np.array([.1])

    def effects(tick, bodies, ranks):
        assert collect
        return np.array([.25 if tick == 3 else .875])

    def retry(h, original):
        bias = h.new_zeros((len(h), STICK + NB))
        bias[:, 1] = 1
        return bias

    monkeypatch.setattr(trial, "ranks", ranks)
    monkeypatch.setattr(trial, "effects", effects)
    model.retry = retry
    for t in range(10):
        if event == ("skip", t):
            continue
        action = prev.copy()
        mixed = event == ("mixed", t)
        received = np.array([not mixed and event != ("lost", t) and event != ("lost_dark", t)])
        lit = np.array([event != ("dark", t) and event != ("lost_dark", t)])
        if event == ("wrong", t):
            action[0, 4] ^= 1
        ids = np.array([int(event is not None and event[0] == "next_life" and t >= event[1])])
        hp, held, fresh, kind = original.copy(), np.zeros(1, bool), np.ones(1, bool), np.zeros(1, "u1")
        available = lit & (event != ("other_goal", t))
        active = trial.step(t, model, torch.full((1, *GRID, K), t, dtype=torch.int8),
                            [np.full((72, 96, 3), t, np.uint8)], torch.tensor([[float(t), 1., 2., 3.]]),
                            action, received, lit, ids, hp, held, fresh, kind, available, endpoint=np.array([mixed]))
        if active[0]:
            assert not fresh[0] and kind[0] == 6
            output[t] = hp[0].copy()
        prev = hp
    trial.close()
    files = sorted(trial.path.glob("rows_*.npz"))
    data = None if not files else dict(np.load(files[0], allow_pickle=False))
    return model, original[0], data, output, reads


def test_exact_native_retry_receipt_and_hidden_decision_row(tmp_path, monkeypatch):
    model, original, data, out, reads = run_trial(tmp_path, monkeypatch)
    assert list(out) == list(range(3, 9))
    other = out[3]
    assert other[0] != original[0]
    for t, actual in out.items():
        np.testing.assert_array_equal(actual, other if t < 6 else original)
    assert reads == [(3, 0, 3), (9, 6, 9)]
    assert (data["start"].item(), data["life"].item(), data["body"].item()) == (3, 0, 0)
    assert data["delivered"].item() and data["completed"].item()
    np.testing.assert_array_equal(data["h"][0], [3, 1, 2, 3])
    rows, _, counts = load_trials([tmp_path / "retry"], model, 3)
    np.testing.assert_array_equal(rows["original_pad"][0], original)
    np.testing.assert_array_equal(rows["detour_pad"][0], other)
    assert rows["randomized"].item() and rows["after"].item() - rows["before"].item() == .625
    assert counts["detour"] == {"delivered": 1, "completed": 1, "assigned": 1}


def test_frozen_retry_never_processes_optical_frames(tmp_path, monkeypatch):
    def optical(*args, **kwargs):
        pytest.fail("optical processing belongs only to training receipts")
    monkeypatch.setattr("couch.agent.retry.cv2.resize", optical)
    _, original, data, out, reads = run_trial(tmp_path, monkeypatch, collect=False)
    assert list(out) == list(range(3, 9)) and out[3][0] == 1
    np.testing.assert_array_equal(out[6], original)
    assert reads == [(3, 0, 3)] and data is None


@pytest.mark.parametrize("gain,stick_changed", [([.2, 0.], True), ([0., .2], False)])
def test_learned_actuator_family_only_changes_that_controller_factor(tmp_path, monkeypatch, gain, stick_changed):
    _, original, _, out, _ = run_trial(tmp_path, monkeypatch, collect=False, family=gain)
    changes = out[3] != original
    assert changes.sum() == 1 and bool(changes[0]) == stick_changed
    np.testing.assert_array_equal(out[6], original)


@pytest.mark.parametrize("tick,continues", [(4, True), (5, False), (7, True)])
def test_realtime_control_accepts_a_mixed_frame_only_while_switching(tmp_path, monkeypatch, tick, continues):
    _, _, _, out, _ = run_trial(tmp_path, monkeypatch, ("mixed", tick), collect=False)
    assert (list(out) == list(range(3, 9))) == continues


@pytest.mark.parametrize("event,delivered", [
    (("lost", 4), False), (("wrong", 6), False), (("wrong", 7), False),
    (("dark", 9), True), (("lost_dark", 9), False), (("next_life", 7), True),
    (("other_goal", 7), False), (("skip", 5), False),
    (("mixed", 4), False), (("mixed", 7), False),
])
def test_failed_outgoing_receipt_never_earns_recovery(tmp_path, monkeypatch, event, delivered):
    model, _, data, _, reads = run_trial(tmp_path, monkeypatch, event)
    assert reads == [(3, 0, 3)]
    assert data["delivered"].item() == delivered and not data["completed"].item()
    rows, _, _ = load_trials([tmp_path / "retry"], model, 3)
    assert rows["randomized"].item() == delivered and rows["after"].item() == 0
    file = next((tmp_path / "retry").glob("rows_*.npz"))
    np.savez(file, **{**data, "after": np.ones(1)})
    with pytest.raises(ValueError, match="outcome"):
        load_trials([tmp_path / "retry"], model, 3)


@pytest.mark.parametrize("kind", ["dark", "other_goal"])
def test_before_anchor_requires_a_continuously_available_screen(tmp_path, monkeypatch, kind):
    _, _, data, out, reads = run_trial(tmp_path, monkeypatch, (kind, 0))
    assert data["start"].item() == 6 and list(out)[0] == 6
    assert reads == [(6, 3, 6)]
    assert not data["completed"].item()


def test_reloaded_receipt_shards_keep_the_same_clock_and_distinct_runs_keep_their_own(tmp_path, monkeypatch):
    net, _, row, _, _ = run_trial(tmp_path, monkeypatch)
    initial = tmp_path / "retry"
    prefix = tmp_path / "prefix"
    shutil.copytree(initial, prefix)
    later = {**row, "start": row["start"] + 10}
    np.savez(initial / "rows_000000013_0000.npz", **later)
    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(initial / "source.json", other / "source.json")
    np.savez(other / "rows_000000003_0000.npz", **{**row, "before": row["before"] + 1})
    rows, digest, _ = load_trials([prefix, other, initial], net, 3)
    swapped, other_digest, _ = load_trials([initial, other], net, 3)
    assert digest == other_digest and len(rows["start"]) == 3
    assert np.array_equal(rows["stream"], swapped["stream"])
    assert sorted(np.unique(rows["stream"], return_counts=True)[1]) == [1, 2]
    assert len(np.unique(rows["body"])) == 1 and rows["assigned"].all()


@pytest.mark.parametrize("arm,fault", [(0, None), (1, None), (2, None), (3, None),
                                      (3, "wrong"), (2, "lost"), (1, "dark")])
def test_continuation_preserves_every_unassigned_native_control(tmp_path, monkeypatch, arm, fault):
    import json
    from couch.agent.one import NB

    model = NativeBuffers()
    span = 3
    seed = next(s for s in range(100) if np.random.default_rng(s+601).integers(4) == arm)
    trial = Retry(model, 1, span, seed, tmp_path, True, continuation=True)
    def scores(net, start, end):
        direction = torch.where(start[:, 0, 0, 0] == 0, 1., -1.)
        return direction[:, None] * torch.arange(STICK)[None]
    monkeypatch.setattr("couch.agent.steer_goal.token_goal_scores", scores)

    outgoing = []
    commands = []
    last = np.zeros((1, NB+1), np.uint8)
    for tick in range(10):
        pre = last.copy()
        if tick == 8 and fault == "wrong":
            pre[0, 2] ^= 1
        received = np.array([not (tick == 8 and fault == "lost")])
        lit = np.array([not (tick == 8 and fault == "dark")])
        pad = np.zeros_like(last)
        pad[:, 0] = 7 if tick < 3 else tick + 1
        pad[:, 1:] = (tick + np.arange(NB)) % 2
        commands.append(pad[0].copy())
        held, fresh, kind = np.array([False]), np.array([True]), np.array([0])
        active = trial.step(tick, model, torch.full((1,*GRID,K),tick,dtype=torch.int8), [np.zeros((72,96,3),np.uint8)],
                            torch.tensor([[float(tick),0.,0.,0.]]), pre, received, lit, np.array([0]),
                            pad, held, fresh, kind, np.array([True]))
        assert active.item() == (arm != 3 and 3 <= tick < 6)
        assert (kind.item(), fresh.item()) == ((6, False) if active.item() else (0, True))
        last = pad
        outgoing.append(pad[0].copy())
    trial.close()
    metadata = json.loads((trial.path/'source.json').read_text())
    assert metadata['version'] == 2 and metadata['probabilities'] == [.25]*4
    assert trial.path.name == "retry_continuation"
    with pytest.raises(ValueError, match="three-arm"):
        load_trials([trial.path], model, span)
    file, = trial.path.glob("rows_*.npz")
    with np.load(file) as record:
        one = {k: record[k][0] for k in record.files}
    rows, _, counts = load_trials([trial.path], model, span, opportunity=True)
    assert counts[metadata["arms"][arm]]["randomized"] == 1
    assert rows["outcome"].item() == one["path_response"]
    assert (one["start"],one["arm"]) == (3,arm)
    np.testing.assert_array_equal(one["original_pad"],outgoing[2])
    np.testing.assert_array_equal(one["detour_pad"],outgoing[3])
    ctrl = one["assigned_control"]
    for i in range(3,9):
        want = commands[i].copy()
        if i<6 and arm in (0,1):
            assert (ctrl == 7) == (arm == 0)
            want[0] = ctrl
        if i<6 and arm == 2:
            want[1+ctrl] ^= 1
        np.testing.assert_array_equal(outgoing[i],want)
    assert np.all(one["pre_tokens"] == 0) and np.all(one["start_tokens"] == 3)
    assert one["pre_response"] == pytest.approx((2*7.5/25 - 1)*3/32)
    if fault:
        assert not one["completed"] and one["net_response"] == 0 and not np.any(one["end_tokens"])
        assert one["received_steps"] == (5 if fault == "dark" else 4)
        assert one["delivered"] == (fault == "dark")
        assert np.all(one["issued_pad"][-1] == 255)
    else:
        assert one["received_steps"] == 6 and one["delivered"] and one["completed"]
        np.testing.assert_array_equal(one["ordinary_pad"],commands[3:9])
        np.testing.assert_array_equal(one["issued_pad"],outgoing[3:9])
        assert np.all(one["end_tokens"] == 9)
        assert np.all(one["mid_tokens"] == 6)
        assert one["net_response"] == pytest.approx((2*17.5/25 - 1)*6/32)
        bad = {k: v[None].copy() for k, v in one.items()}
        bad["issued_pad"][0, -1, 1] ^= 1
        from couch.agent.retry import verify_opportunity
        with pytest.raises(ValueError, match="followup"):
            verify_opportunity(bad, span)


@pytest.mark.parametrize("arm", [0, 1, 2, 3])
def test_frozen_opportunity_releases_to_ordinary_control(tmp_path, monkeypatch, arm):
    from couch.agent.retry import RetryHead
    model = NativeBuffers()
    model.retry = RetryHead(4)
    model.retry.op_support.fill_(True)
    if arm != 3:
        model.retry.op_value[arm, 0] = 1
    model.retry.armed.fill_(True)
    actor = Retry(model, 1, 3, 65, tmp_path, False)
    monkeypatch.setattr(actor, "ranks", lambda net, tick, bodies, pad: np.full(len(bodies), .2))
    last = np.zeros((1, NB+1), dtype=np.uint8)
    for t in range(10):
        pad = last.copy()
        pad[0, 0] = 7 if t < 3 else t+1
        pad[0, 1:] = (t + np.arange(NB)) % 2
        normal = pad.copy()
        active = actor.step(t, model, torch.full((1, *GRID, K), t, dtype=torch.int8), (), torch.ones(1, 4),
                            last, np.array([True]), np.array([True]), np.array([0]), pad, np.zeros(1, bool),
                            np.ones(1, bool), np.zeros(1, np.uint8), np.array([True]))
        assert active.item() == (arm != 3 and 3 <= t < 6)
        if not active.item():
            np.testing.assert_array_equal(pad, normal)
        elif arm == 2:
            assert pad[0, 0] == normal[0, 0] and (pad != normal).sum() == 1
        else:
            np.testing.assert_array_equal(pad[:, 1:], normal[:, 1:])
            assert (pad[0, 0] == 7) == (arm == 0)
        last = pad
    actor.close()
    assert list(tmp_path.iterdir()) == []
