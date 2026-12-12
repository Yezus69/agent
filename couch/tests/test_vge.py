import numpy as np
import torch

from couch.brain.vge.archive import LifelongVisualIndex
from couch.brain.vge.field import (
    GRID_H,
    GRID_W,
    dense_visual_goal_field,
    extract_keyframe_chain,
    loop_prune_indices,
)
from couch.brain.vge.net import symlog, two_hot_decode, two_hot_encode


def test_dense_visual_goal_field_shift_and_arrival():
    torch.manual_seed(0)
    base = torch.randn(1, GRID_H, GRID_W, 64) * 0.2
    landmark = torch.randn(3, 3, 64)
    landmark = landmark / landmark.norm(dim=-1, keepdim=True)

    p_now = base.clone()
    p_goal = torch.randn(1, GRID_H, GRID_W, 64) * 0.2
    p_now[0, 6:9, 13:16] = landmark * 4.0
    p_goal[0, 6:9, 7:10] = landmark * 4.0

    fld, gsum, arr_far, conf_far = dense_visual_goal_field(p_now.view(1, -1, 64), p_goal.view(1, -1, 64))
    _, _, arr_same, _ = dense_visual_goal_field(p_now.view(1, -1, 64), p_now.view(1, -1, 64))
    assert fld.shape == (1, 7, GRID_H, GRID_W)
    assert gsum.shape == (1, 10)
    assert float(arr_same.item()) > 0.99
    assert float(arr_same.item()) > float(arr_far.item()) + 0.1
    assert float(conf_far.item()) < 0.85
    assert float(fld[0, 0, 7, 14]) > 0.80
    assert float(fld[0, 2, 7, 14]) < -0.15


def test_loop_prune_and_adaptive_keyframe_chain():
    rng = np.random.default_rng(1)
    vA = rng.normal(size=64).astype(np.float32)
    vB = rng.normal(size=64).astype(np.float32)
    vC = rng.normal(size=64).astype(np.float32)
    cls_seq = []
    for i in range(60):
        if i < 15 or (30 <= i < 45):
            v = vA + rng.normal(0, 0.05, 64)
        elif i < 30:
            v = vB + rng.normal(0, 0.05, 64)
        else:
            v = vC + rng.normal(0, 0.05, 64)
        cls_seq.append(v)
    cls_arr = np.stack(cls_seq, axis=0)
    kept = loop_prune_indices(cls_arr, sim_thr=0.88, min_gap=10)
    assert all(not (15 <= k < 45) for k in kept), f"Loop not excised: {kept}"
    assert any(k >= 45 for k in kept), f"Destination C missing: {kept}"

    p_seq = torch.randn(60, GRID_H * GRID_W, 32)
    chain = extract_keyframe_chain(p_seq, cls_arr, loop_thr=0.88, conf_overlap_thr=0.62, min_step=6, max_step=12)
    assert len(chain) >= 2 and chain[-1] >= 45


def test_novelty_queries_do_not_commit_visual_visits():
    index = LifelongVisualIndex(d=2)
    seen, new = np.eye(2, dtype=np.float32)
    assert index.query_and_update(seen)[1:] == (True, 1)
    assert index.query_and_update(seen, update=False)[1:] == (False, 1)
    assert index.query_and_update(new, update=False)[1]
    assert index.n == 1
    assert index.query_and_update(new)[1:] == (True, 1)
    assert index.query_and_update(seen)[1:] == (False, 2)


def test_two_hot_return_round_trip():
    bins = torch.linspace(-4, 4, 33)
    targets = torch.tensor([-12.0, -0.2, 0.0, 1.5, 30.0])
    encoded = two_hot_encode(symlog(targets), bins)
    torch.testing.assert_close(two_hot_decode(encoded.log(), bins), targets)
