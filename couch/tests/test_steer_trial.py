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
