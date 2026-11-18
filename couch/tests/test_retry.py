import numpy as np
import pytest
import torch

from couch.agent.one import GRID, K, NB, STICK
from couch.agent.retry import Retry, load_trials


class NativeBuffers(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = {}
        self.register_buffer("words", torch.zeros(1, 1))
        self.register_buffer("steer_grid_count", torch.tensor(1))
        self.register_buffer("steer_grid_actions", torch.zeros(STICK, 3))
        self.steer_grid_actions[12, -1] = -1


def run_trial(path, monkeypatch, event=None, collect=True):
    model = NativeBuffers()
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
