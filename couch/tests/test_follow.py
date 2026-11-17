import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.one import Follow


def path(n, d=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.cumsum(torch.randn(n, d, generator=g) * 0.15, 0) + torch.randn(d, generator=g)
    return F.normalize(x, dim=-1)


def test_follow_advances_ends_and_ignores_strangers():
    ref = path(200)
    f = Follow([{"e": ref, "id": "a", "score": 1.0}], 2, torch.device("cpu"), k=5, win=20, thr=0.9, miss=10)
    rng = np.random.default_rng(0)
    stranger = F.normalize(torch.randn(32, generator=torch.Generator().manual_seed(9)), dim=-1)
    for tick in range(600):
        t = tick // 3
        e = torch.stack([ref[t], stranger])
        g, on, st = f.step(e, np.array([0, 0]), np.array([True, True]), rng)
        if t < 150 and tick % 3 == 2:
            assert abs(int(f.j[0]) - t) <= 2
            assert torch.allclose(g[0].float(), ref[min(int(f.j[0]) + 5, 199)].float(), atol=1e-2)
    assert f.ended[0] and not f.on[0]
    assert not f.ended[1] and int(f.j[1]) == 0
    assert not on[1]


def test_reload_keeps_place_by_id_and_new_life_resets():
    a, b = path(100, seed=1), path(100, seed=2)
    f = Follow([{"e": a, "id": "a", "score": 1.0}, {"e": b, "id": "b", "score": 0.0}], 1, torch.device("cpu"), k=5, win=20, thr=0.9, miss=10)
    rng = np.random.default_rng(1)
    for tick in range(120):
        f.step(a[tick // 3][None], np.array([3]), np.array([True]), rng)
    r0, j0 = int(f.r[0]), int(f.j[0])
    assert f.ids[r0] == "a" and abs(j0 - 39) <= 2
    f.load([{"e": b, "id": "b", "score": 2.0}, {"e": a, "id": "a", "score": 1.0}])
    assert f.ids[int(f.r[0])] == "a" and int(f.j[0]) == j0
    f.step(a[0][None], np.array([4]), np.array([True]), rng)
    assert int(f.j[0]) <= 2 and f.on[0]


def test_novel_marks_unseen_states():
    a = path(50, seed=3)
    f = Follow([{"e": a, "id": "a"}], 1, torch.device("cpu"))
    far = F.normalize(torch.randn(5, 32, generator=torch.Generator().manual_seed(5)), dim=-1)
    nv = f.novel(torch.cat([a[:5], far]))
    assert (nv[:5] > 0.99).all() and (nv[5:] < 0.85).all()


def test_nudge_raises_the_remembered_pad_only_when_matched():
    ref = path(60, seed=4)
    pads = np.zeros((60, 8), np.uint8)
    pads[:, 0], pads[:, 1] = 7, 1
    f = Follow([{"e": ref, "pad": pads, "id": "a"}], 2, torch.device("cpu"), k=3, win=10, thr=0.9, miss=5)
    rng = np.random.default_rng(2)
    stranger = F.normalize(torch.randn(32, generator=torch.Generator().manual_seed(7)), dim=-1)
    for tick in range(30):
        f.step(torch.stack([ref[tick // 3], stranger]), np.array([0, 0]), np.array([True, True]), rng)
    lg = torch.zeros(2, 32)
    out = f.nudge(lg, 2.0)
    assert out[0, 7] == 2.0 and out[0, 25] == 2.0 and out[0, 26] == -2.0
    assert torch.all(out[1] == 0)


def test_resume_after_exploring_past_an_end():
    ref = path(40, seed=6)
    f = Follow([{"e": ref, "id": "a", "score": 1.0}], 1, torch.device("cpu"), k=3, win=10, thr=0.9, miss=5, resume=60)
    rng = np.random.default_rng(3)
    for tick in range(120):
        f.step(ref[tick // 3][None], np.array([0]), np.array([True]), rng)
    assert f.ended[0] and not f.on[0]
    for _ in range(60):
        f.step(ref[39][None], np.array([0]), np.array([True]), rng)
    assert f.on[0] and f.ended[0]


def test_shortcut_erases_a_loop_and_keeps_a_straight_path():
    from couch.agent.one import shortcut
    a = path(60, seed=8)
    loop = torch.cat([a[:20], path(25, seed=9), a[20:]])
    k = shortcut(loop)
    assert len(k) < len(loop) - 15 and k[-1] == len(loop) - 1
    k2 = shortcut(a)
    assert k2[-1] == 59 and len(k2) >= 8
