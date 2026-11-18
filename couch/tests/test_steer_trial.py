import json

import numpy as np
import torch

from couch.agent.steer_trial import SteerTrial


def setup_pair(path):
    dims = 12 * 9 * 3
    axis = np.zeros((1, dims), np.float32)
    axis[0, 0] = 1
    np.savez(path, starts=[[1, 0]], raw_starts=np.zeros((1, dims)), start_cos=[.9],
             start_dist=[.5], min_motion=[0], axis=axis, edges=[[-.02, .02]],
             delta=np.array([[[0, .1], [0, -.1]]], np.float32), group=[0])


def test_measure_at_next_sample_and_keep_missing_endpoints(tmp_path):
    path = tmp_path / "pairs.npz"
    setup_pair(path)
    tr = SteerTrial(path, 3, 42, tmp_path, arms=("motor",))
    initial = torch.tensor([[1., 0.]]).repeat(3, 1)
    lit = np.ones(3, bool)
    lid = np.zeros(3, int)
    sequence = []
    for tick in range(41):
        if tick == 14:
            lid[1] += 1
        lit[2] = tick != 20
        image = np.full((3, 72, 96, 3), 40 if tick >= 20 else 20, np.uint8)
        _, active = tr.step(tick, image, initial, lid, lit, late=[tick == 12] * 3)
        sequence.append(active.tolist())
    tr.close(41)
    records = [json.loads(s) for s in (tmp_path / "steer_trials.jsonl").read_text().splitlines()]
    starts = [r for r in records if r["event"] == "start"]
    assert len(starts) == 3 and all(r["t"] == 10 for r in starts)
    assert [n for n, row in enumerate(sequence) if row[0]] == list(range(10, 19))
    assert [n for n, row in enumerate(sequence) if row[1]] == list(range(10, 14))
    ends = {r["body"]: r for r in records if r["event"] == "end"}
    assert [ends[i]["actual"] for i in range(3)] == [1, -1, -1]
    assert [ends[i]["tick"] for i in range(3)] == [20, 14, 20]
    assert [ends[i]["why"] for i in range(3)] == ["reached", "boundary", "unreadable"]
    assert all(r["late"] == 1 for r in ends.values())
    follow = {r["body"]: r for r in records if r["event"] == "followup"}
    assert [follow[i]["alive_ticks"] for i in range(3)] == [30, 4, 30]


def test_balance_each_body_and_stratum_without_reusing_an_arm(tmp_path):
    path = tmp_path / "pairs.npz"
    setup_pair(path)
    tr = SteerTrial(path, 2, 7, tmp_path)
    arms = {(arm, g) for arm in ("motor", "off", "shuffle") for g in (0, 1)}
    for _ in range(3):
        draws = {(b, k): [] for b in range(2) for k in range(2)}
        for _ in range(6):
            for (b, k), vals in draws.items():
                vals.append(tr.draw(b,k))
        assert all(set(vals) == arms for vals in draws.values())
    tr.close(0)


def test_control_trial_duration_reset_and_record(tmp_path):
    from scripts.one import ControlTrials

    trials = ControlTrials(3, 3, 1., 7, tmp_path, intent=True)
    trials.next[:] = 2
    light = np.ones(3, bool)
    life = np.zeros(3, int)
    scores = np.array([2., 2., .25])
    assert not trials.sample(1, life, light, scores).any()
    assert trials.sample(2, life, light, scores).tolist() == [True, True, False]
    assigned = trials.draw.copy()
    life[1] += 1
    assert trials.sample(3, life, light, scores).tolist() == [True, False, False]
    assert trials.sample(4, life, light, scores).tolist() == [True, False, False]
    assert not trials.sample(5, life, light, scores).any()
    records = [json.loads(line) for line in (tmp_path / "intent_trials.jsonl").read_text().splitlines()]
    assert [(r["tick"], r["body"], r["side"], r["duration"]) for r in records] == [
        (2, i, int(assigned[i]), 3) for i in range(2)
    ]
    assert all(r["sensitivity"] == 2 and r["side"] in (-1, 1) for r in records)


def test_only_a_fresh_native_draw_starts_a_learned_hold(tmp_path):
    from scripts.one import ControlTrials

    trial = ControlTrials(2, 3, 1., 7, tmp_path, learned=True)
    trial.next[:] = 0
    life = np.zeros(2, int)
    lit = np.ones(2, bool)
    score = np.ones(2)
    assert trial.sample(0, life, lit, score, np.array([-1, 0])).tolist() == [False, True]
    assert trial.sample(1, life, lit, score, np.array([24, 12])).all()
    assert trial.draw.tolist() == [24, 0]
    assert trial.sample(2, life, np.array([False, True]), score, np.array([-1, 4])).tolist() == [False, True]
    assert not trial.sample(3, life, lit, score, np.array([12, 12])).any()
    rows = [json.loads(line) for line in (tmp_path / "learned_sticks.jsonl").read_text().splitlines()]
    assert [(r["tick"], r["body"], r["stick"]) for r in rows] == [(0, 1, 0), (1, 0, 24)]


def test_telem_keeps_optional_signed_camera_yaw_in_eval_archive(tmp_path):
    from couch.adapter.sm64_rt import TELEM
    from scripts.one import Telem

    packet = np.zeros(2, dtype=TELEM)
    packet["cam_yaw"] = [16384, -32768]
    packet["z"] = [17., 32.]
    for available in [True, False]:
        run = tmp_path / str(available)
        store = Telem(run)
        data = packet if available else {k: packet[k] for k in packet.dtype.names if k != "cam_yaw"}
        store.add(3, data)
        store.flush()
        with np.load(run / "telem/t00000003.npz") as archive:
            assert ("cam_yaw" in archive) == available
            assert archive["pos"][0, :, 2].tolist() == [17., 32.]
            if available:
                assert archive["cam_yaw"].tolist() == [[16384, -32768]]
