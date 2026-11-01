import numpy as np
import pytest
import torch

from couch.agent import aim
from couch.agent.aim import GAMMA, L, NEUTRAL, Graph, Library, Ring, World, build_library, gap_bin, key_of, pad9, search, world_loss


def fake_ring(T=200, n=3, cap=None, cut_at=(), dark_at=(), first_at=()):
    ring = Ring((cap or T) * n, n)
    for t in range(T):
        x = np.zeros((n, 15, 20, 64), np.int8)
        x[:] = (t % 50)
        if t in cut_at:
            x[:] = 100
        a = np.zeros((n, 8), np.uint8)
        a[:, 0] = t % 25
        a[:, 1] = t % 2
        f = np.array([t in first_at] * n)
        lit = np.array([t not in dark_at] * n)
        ring.add(x, a, f, lit, np.zeros(n, bool), np.zeros(n, np.uint8), np.full(n, -1, np.int16))
    return ring


def naive_G(r, f, dead):
    T = len(r)
    G = np.zeros(T)
    for t in range(T - 2, -1, -1):
        G[t] = 0.0 if f[t + 1] else r[t + 1] + GAMMA * G[t + 1] * (not dead[t + 1])
    return G


def test_chunk_is_the_pads_after_the_state():
    ring = fake_ring()
    r, b = np.array([40, 77]), np.array([0, 2])
    ch = ring.chunk(r, b)
    assert ch.shape == (2, L, 8)
    for j, row in enumerate(r):
        assert [int(v) for v in ch[j, :, 0]] == [(row + 1 + k) % 25 for k in range(L)]


def test_segments_cut_at_first_dark_and_scene_jump():
    ring = fake_ring(first_at=(60,), dark_at=(90,), cut_at=(120,))
    s = ring.seg[:, 0]
    assert s[59] != s[60] and s[60] == s[61]
    assert s[89] != s[90] and s[90] != s[91]
    assert s[119] != s[120] and s[120] != s[121]
    assert s[30] == s[45]


def test_anchors_never_cross_a_segment():
    ring = fake_ring(T=400, first_at=(60, 200), dark_at=(150,), cut_at=(300,))
    rng = np.random.default_rng(0)
    r, b = ring.anchors(rng, 500)
    for row, body in zip(r, b):
        segs = {int(ring.seg[(row + k) % ring.c, body]) for k in range(-2, L + 1)}
        assert len(segs) == 1


def test_state_rows_do_not_reach_into_the_previous_segment():
    ring = fake_ring(first_at=(60,))
    k0, k2, k1 = ring.state_rows(np.array([60, 61, 62, 63]), np.array([0, 0, 0, 0]))
    assert list(k2) == [60, 61, 60, 61]
    assert list(k1) == [60, 60, 61, 62]


def test_exact_return_matches_a_naive_recompute_with_death_and_restart_cuts():
    ring = fake_ring(T=300, first_at=(150,))
    rng = np.random.default_rng(1)
    for row in rng.integers(1, 299, 40):
        ring.reward(int(row), 1, float(rng.normal()))
    ring.reward(120, 1, -0.25, death=True)
    ring.reward(200, 1, 1.0, counter=True)
    k = np.arange(300)
    G = naive_G(ring.r[k, 1], ring.f[k, 1], ring.dead[k, 1])
    np.testing.assert_allclose(ring.G[k[:-1], 1], G[:-1], atol=1e-4)
    assert ring.cnt[200, 1] == 1.0 and ring.paid([200], 1)[0] == 0.0


def test_reward_outside_the_ring_is_refused():
    ring = fake_ring(T=100, cap=50)
    assert not ring.reward(10, 0, 1.0)
    assert ring.reward(60, 0, 1.0)


def test_gap_bins_are_log2_and_far_is_last():
    assert gap_bin(torch.tensor([0, 1, 2, 3, 4, 7, 8, 12, 300, 511, 512, 5000])).tolist() == [0, 1, 2, 2, 3, 3, 4, 4, 9, 9, 10, 10]


def test_world_loss_trains_every_part_and_the_chunk_changes_the_prediction():
    torch.manual_seed(0)
    m = World(h=64, e=32)
    B = 6
    x = torch.randint(-40, 40, (3 * B, 15, 20, 64), dtype=torch.int8)
    a = torch.zeros(3 * B, 8, dtype=torch.uint8)
    ch = pad9(torch.randint(0, 2, (B, L, 8), dtype=torch.uint8))
    gdt = torch.tensor([0, 3, 20, 200, -1, -1])
    loss, st = world_loss(m, x, x, a, a, ch, gdt)
    loss.backward()
    assert torch.isfinite(loss)
    for p_ in (m.conv[0].weight, m.cemb[0].weight, m.head[0].weight, m.zout.weight):
        assert p_.grad is not None and p_.grad.abs().sum() > 0
    z, h = m.encode(x[:2], x[:2], a[:2], a[:2])
    c1, c2 = pad9(torch.zeros(1, L, 8, dtype=torch.uint8)), pad9(torch.ones(1, L, 8, dtype=torch.uint8))
    assert not torch.allclose(m.step(z[:1], h[:1], c1), m.step(z[:1], h[:1], c2))
    d = m.dist(z[:, None], z[None])
    assert d.shape == (2, 2) and torch.all(d >= 0)


class Shift(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = {"k": 1}

    def chunks(self, ch):
        return ch[:, :, 0:1].sum(1)

    def step(self, z, hid, ch=None, ce=None):
        ce = self.chunks(ch) if ce is None else ce
        if ce.shape[0] == z.shape[0]:
            return z + ce
        return (z[:, None] + ce[None]).flatten(0, 1)

    def dist(self, a, b):
        return (a - b).abs().sum(-1)


def test_search_picks_the_chunk_whose_outcome_is_nearest_the_waypoint():
    pads = np.zeros((5, L, 8), np.uint8)
    for j in range(5):
        pads[j, :, 0] = 10 + j
    lib = Library(pads).to("cpu")
    m = Shift()
    z = torch.zeros(3, 1)
    want = torch.tensor([[-12.0], [0.0], [12.0]])
    q = search(m, z, z, lib, want)
    assert q.shape == (3, 5)
    best = q.argmin(1).tolist()
    assert best == [0, 2, 4]


def test_graph_cost_to_go_and_waypoint_follow_a_chain():
    class Line(torch.nn.Module):
        def dist(self, a, b):
            return (b[..., 0] - a[..., 0]).abs() * 10.0

    zl = torch.tensor([[float(i)] for i in range(8)])
    g = Graph(Line(), zl, edge=15.0)
    ctg = g.plan(torch.tensor([[7.0]]))
    assert ctg.shape == (8, 1)
    np.testing.assert_allclose(ctg[:, 0].numpy(), [(7 - i) * 10.0 for i in range(8)], atol=0.1)
    wz, total, use = g.waypoint(torch.tensor([[0.0]]), torch.tensor([[7.0]]), np.array([0]), lo=5.0)
    assert bool(use[0]) and float(wz[0, 0]) == 1.0
    assert abs(float(total[0]) - 70.0) < 0.1


def test_library_key_and_even_draw():
    a = np.zeros((L, 8), np.uint8)
    a[:, 0] = NEUTRAL
    a[3, 1] = 1
    a[3, 3] = 1
    k = key_of(a)
    assert k % 2 == 1 and (k // 2) % 2 == 1
    b = a.copy()
    b[3, 3] = 0
    assert key_of(b) != k
    pads = np.stack([a] * 50 + [b] * 2)
    lib = Library(pads)
    rng = np.random.default_rng(0)
    picks = [lib.even(rng, np.ones(len(lib), bool)) for _ in range(400)]
    share_b = np.mean([p >= 50 for p in picks])
    assert 0.35 < share_b < 0.65
    assert lib.even(rng, np.zeros(len(lib), bool)) == -1


def test_build_library_keeps_rare_patterns():
    rng = np.random.default_rng(0)
    common = np.zeros((L, 8), np.uint8)
    rare = common.copy()
    rare[0, 1] = rare[0, 3] = 1
    starts = list(range(300))
    ring = {s: (rare if s % 50 == 0 else common) for s in starts}
    lib = build_library(lambda s: ring[s], starts, rng, size=40)
    keys = set(lib.keys.tolist())
    assert key_of(rare) in keys and key_of(common) in keys


def test_dark_tokens_flag_uniform_frames_only():
    u = aim.UNIFORM.astype(np.int8)
    assert aim.dark_tokens(u[0]) and aim.dark_tokens(u[1])
    rng = np.random.default_rng(0)
    x = rng.integers(-60, 60, (15, 20, 64)).astype(np.int8)
    assert not aim.dark_tokens(x)


def test_trajectory_goals_stay_in_the_segment_and_ahead():
    ring = fake_ring(T=400, first_at=(100, 250), dark_at=(180,))
    rng = np.random.default_rng(0)
    r, b = ring.anchors(rng, 300)
    g, ok = aim.trajectory_goals(ring, r, b, rng)
    assert ok.any()
    assert np.all(g[ok] >= r[ok]) and (g[ok] > r[ok]).mean() > 0.8
    assert np.all(ring.same(r[ok], g[ok], b[ok]))


def test_grouped_anchors_share_a_life_segment():
    ring = fake_ring(T=900, first_at=(300, 600), dark_at=(450,))
    rng = np.random.default_rng(0)
    r, b, g = aim.grouped_anchors(ring, rng, 64, group=8, spread=40)
    assert len(r) >= 16 and np.bincount(g).max() >= 2
    for k in np.unique(g):
        rows, bodies = r[g == k], b[g == k]
        assert len(set(bodies.tolist())) == 1
        segs = {int(ring.seg[(row + d) % ring.c, bodies[0]]) for row in rows for d in (-2, 0, L)}
        assert len(segs) == 1


def test_same_life_contrast_masks_other_lives():
    torch.manual_seed(0)
    m = World(h=32, e=16)
    B = 4
    x = torch.randint(-40, 40, (3 * B, 15, 20, 64), dtype=torch.int8)
    a = torch.zeros(3 * B, 8, dtype=torch.uint8)
    ch = pad9(torch.zeros(B, L, 8, dtype=torch.uint8))
    gdt = torch.tensor([12, 12, 12, 12])
    alone = torch.tensor([0, 1, 2, 3])
    loss, st = world_loss(m, x, x, a, a, ch, gdt, alone, torch.tensor([0, 100, 200, 300]), nce_mode="life")
    assert st["nce"] == 0.0
    loss2, st2 = world_loss(m, x, x, a, a, ch, gdt, torch.zeros(4, dtype=torch.long), torch.tensor([0, 100, 200, 300]), nce_mode="life")
    assert st2["nce"] > 0.0


def test_player_history_matches_what_training_gathers_across_cuts():
    n, T = 3, 120
    ring = Ring(T * n, n)
    rng = np.random.default_rng(0)
    hist_x, hist_a, age = None, np.zeros((2, n, 8), np.uint8), np.zeros(n, int)
    for t in range(T):
        x = rng.integers(-5, 5, (n, 15, 20, 64)).astype(np.int8)
        x[:, 0, 0, 0] = t
        if t in (40, 77):
            x[:] = 100
        a = np.zeros((n, 8), np.uint8)
        a[:, 0] = t % 25
        f = np.array([t == 20] * n)
        lit = np.array([t != 60] * n)
        row = ring.add(x, a, f, lit, np.zeros(n, bool), np.zeros(n, np.uint8), np.full(n, -1, np.int16))
        hist_x = np.repeat(x[None], 5, 0) if hist_x is None else np.concatenate([hist_x[1:], x[None]], 0)
        hist_a = np.concatenate([hist_a[1:], a[None]], 0)
        cut = (ring.seg[row % ring.c] != ring.seg[(row - 1) % ring.c]) if row > ring.lo() else np.ones(n, bool)
        age = np.where(cut, 0, age + 1)
        if t < 6:
            continue
        xs, a0, a1 = aim.serve_inputs(hist_x, hist_a, age, (0, 1, 2, 4))
        b = np.arange(n)
        for o, xo in zip((0, 1, 2, 4), xs):
            k = np.where(ring.same(row - o, row, b), row - o, row) % ring.c
            assert np.array_equal(xo, ring.x[k, b]), (t, o)
        k0, k2, k1 = ring.state_rows(np.full(n, row), b)
        assert np.array_equal(a0, ring.a[k0, b]) and np.array_equal(a1, ring.a[k1, b]), t
        assert np.array_equal(xs[2], ring.x[k2, b]), t


def _driver():
    import importlib.util
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts"))
    spec = importlib.util.spec_from_file_location("aim_driver", root / "scripts" / "aim.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_relabel_pays_only_records_above_the_bar_and_reports_their_rows():
    drv = _driver()
    ring = fake_ring(T=300, n=2)
    rows = [100, 110, 120, 130, 140, 150]
    vals = [10.0, 20.0, 45.0, 50.0, 30.0, 60.0]
    res = drv.relabel(ring, 1, 90, 200, rows, vals, bar=40.0)
    assert res["writes"] == len(res["rows"]) > 0
    assert all(ring.r[r % ring.c, 1] > 0 for r in res["rows"])
    assert all(ring.r[r % ring.c, 1] == 0 for r in rows if r not in res["rows"])
    assert ring.r[:, 0].sum() == 0


def test_a_win_chunk_is_the_pads_leading_into_the_paid_row():
    ring = fake_ring(T=200)
    R = 150
    ch = ring.chunk(np.array([R - L]), np.array([0]))[0]
    assert [int(v) for v in ch[:, 0]] == [(R - L + 1 + k) % 25 for k in range(L)]
    assert int(ch[-1, 0]) == R % 25


def _hands_batch(n=4):
    torch.manual_seed(0)
    hd, th = aim.Hands(h=32, g=16), aim.TwoHot()
    xs = [torch.zeros(n, 15, 20, 64, dtype=torch.int8) for _ in aim.Hands.STACK]
    a0 = torch.zeros(n, 8, dtype=torch.uint8)
    xg = torch.zeros(n, 15, 20, 64, dtype=torch.int8)
    return hd, th, xs, a0, xg


def test_hands_loss_keeps_every_plain_row_and_only_winning_practice_rows():
    hd, th, xs, a0, xg = _hands_batch()
    act = torch.zeros(4, 8, dtype=torch.uint8)
    G = torch.tensor([1.0, -1.0, 1.0, -1.0])
    prac = torch.tensor([False, False, True, True])
    _, _, st = aim.hands_loss(hd, th, xs, a0, a0, xg, torch.zeros(4), act, G, prac)
    assert abs(st["kept"] - 0.75) < 1e-6


def test_hands_loss_pushes_harder_toward_the_better_action():
    hd, th, xs, a0, xg = _hands_batch(2)
    act = torch.zeros(2, 8, dtype=torch.uint8)
    act[0, 0], act[1, 0] = 3, 17
    G = torch.tensor([2.0, -2.0])
    f = hd.feat(xs, a0, a0)
    lg = hd.logits(f, hd.goal(xg), torch.zeros(2)).detach().requires_grad_(True)
    v = th.mean(hd.v(f)).detach()
    A = G - v
    w = torch.exp((A / A.std()).clamp(-3, 3))
    lp = aim.logp(lg, act)
    g = torch.autograd.grad(-(w * lp).sum() / w.sum(), lg)[0]
    assert g[0, 3] < g[1, 17] < 0


def test_goal_input_is_ignored_when_no_target_is_set():
    hd, th, xs, a0, xg = _hands_batch(2)
    f = hd.feat(xs, a0, a0)
    g1, g2 = torch.randn(2, 16), torch.randn(2, 16)
    assert torch.allclose(hd.logits(f, g1, torch.zeros(2)), hd.logits(f, g2, torch.zeros(2)))
    assert not torch.allclose(hd.logits(f, g1, torch.ones(2)), hd.logits(f, g2, torch.ones(2)))


def id_ring(run, T=300, n=4, first_at=()):
    ring = Ring(T * n, n)
    for t in range(T):
        x = np.zeros((n, 15, 20, 64), np.int8)
        x[..., 0], x[..., 1], x[..., 3] = t // 100, t % 100, run
        x[..., 2] = np.arange(n)[:, None, None]
        a = np.zeros((n, 8), np.uint8)
        a[:, 0] = (t + run) % 25
        ring.add(x, a, np.array([t in first_at] * n), np.ones(n, bool), np.zeros(n, bool), np.zeros(n, np.uint8), np.full(n, -1, np.int16))
    return ring


def ident(x):
    x = x.cpu().numpy()[:, 0, 0]
    return x[:, 3].astype(int), x[:, 2].astype(int), x[:, 0].astype(int) * 100 + x[:, 1].astype(int)


def test_cross_goals_come_from_the_matched_life_and_are_labelled_from_the_match():
    rings = [id_ring(0), id_ring(1, first_at=(160,))]
    XA = [(torch.from_numpy(r.x), torch.from_numpy(r.a)) for r in rings]
    tab = {"run_i": np.array([0, 0, 1]), "row_i": np.array([50, 200, 30]), "body_i": np.array([1, 0, 2]),
           "run_j": np.array([1, 1, 1]), "row_j": np.array([120, 40, 220]), "body_j": np.array([2, 3, 0])}
    pairs = {(int(tab["run_i"][k]), int(tab["body_i"][k]), int(tab["row_i"][k])): (int(tab["run_j"][k]), int(tab["body_j"][k]), int(tab["row_j"][k])) for k in range(3)}
    pairs |= {v: k for k, v in list(pairs.items())}
    out = aim.cross_batch(rings, XA, tab, np.random.default_rng(0), 64, torch.device("cpu"), np.array([0, 1, 2]))
    x0, x2, a0, a1, ch, gdt = out
    B = len(gdt)
    assert B >= 16
    qa, ba, ra = ident(x0[:B])
    qk, bk, rk = ident(x0[B:2 * B])
    qg, bg, rg = ident(x0[2 * B:])
    for k in range(B):
        anchor = (qa[k], ba[k], ra[k])
        assert anchor in pairs and 3 not in (ba[k], bg[k])
        qp, bp, rp = pairs[anchor]
        assert (qg[k], bg[k]) == (qp, bp) and rg[k] >= rp and int(gdt[k]) == rg[k] - rp
        assert (qk[k], bk[k], rk[k]) == (qa[k], ba[k], ra[k] + L)
        if (qp, rp) == (1, 120):
            assert rg[k] < 160
    assert {(int(q), int(b)) for q, b in zip(qa, ba)} >= {(0, 1), (1, 2)}


def test_cross_chunk_is_the_anchor_lifes_own_pads():
    rings = [id_ring(0), id_ring(1)]
    XA = [(torch.from_numpy(r.x), torch.from_numpy(r.a)) for r in rings]
    tab = {"run_i": np.array([0]), "row_i": np.array([50]), "body_i": np.array([1]), "run_j": np.array([1]), "row_j": np.array([120]), "body_j": np.array([2])}
    x0, x2, a0, a1, ch, gdt = aim.cross_batch(rings, XA, tab, np.random.default_rng(1), 32, torch.device("cpu"), np.array([1, 2]))
    B = len(gdt)
    qa, ba, ra = ident(x0[:B])
    for k in range(B):
        want = pad9(torch.as_tensor(rings[qa[k]].chunk(np.array([ra[k]]), np.array([ba[k]]))))[0]
        assert torch.equal(ch[k], want)


def test_merge_keeps_anchor_next_goal_blocks_in_order():
    s = [torch.full((9, 1), v) for v in (1, 2, 3, 4)] + [torch.zeros(3, L, 9), torch.tensor([5, 6, 7])]
    for t in s[:4]:
        t[3:6], t[6:] = t[3:6] + 10, t[6:] + 20
    c = [torch.full((6, 1), v + 100) for v in (1, 2, 3, 4)] + [torch.ones(2, L, 9), torch.tensor([8, 9])]
    for t in c[:4]:
        t[2:4], t[4:] = t[2:4] + 10, t[4:] + 20
    x0, x2, a0, a1, ch, gdt, cross = aim.merge_batches(s, c)
    assert x0[:, 0].tolist() == [1, 1, 1, 101, 101, 11, 11, 11, 111, 111, 21, 21, 21, 121, 121]
    assert gdt.tolist() == [5, 6, 7, 8, 9] and cross.tolist() == [False] * 3 + [True] * 2
    assert torch.equal(ch[3:], torch.ones(2, L, 9))


NAMES = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN")


def test_thinker_button_words_become_exact_button_sets():
    assert aim.combo_masks(["A"], NAMES) == [1]
    assert aim.combo_masks(["A+Z", "a then z", "Z + A"], NAMES) == [5]
    assert aim.combo_masks(["B", "c-left"], NAMES) == [2, 8]
    assert aim.combo_masks(["A+X", "jump", "", None], NAMES) == []
    assert aim.combo_masks(None, NAMES) == []


def chunk(stick, presses):
    ch = np.zeros((L, 8), np.uint8)
    ch[:, 0] = stick
    for tick, btn in presses:
        ch[tick, 1 + btn] = 1
    return ch


def test_practice_draws_only_the_thinkers_button_sets_and_falls_back_to_all():
    lib = Library(np.stack([chunk(NEUTRAL, [(2, 0), (2, 2)]), chunk(7, [(1, 0), (5, 2)]), chunk(7, [(3, 0)]), chunk(NEUTRAL, [(4, 1)]), chunk(3, [])]))
    rng = np.random.default_rng(0)
    az = lib.allow(aim.combo_masks(["A+Z"], NAMES))
    assert az.tolist() == [True, True, False, False, False]
    assert {lib.even(rng, az) for _ in range(200)} == {0, 1}
    assert lib.allow(aim.combo_masks(["A"], NAMES)).tolist() == [False, False, True, False, False]
    assert lib.allow([]).all() and lib.allow(aim.combo_masks(["C_UP"], NAMES)).all()


def test_moving_practice_keeps_the_habits_stick_and_still_practice_plays_its_own():
    hp = np.array([[20, 0, 0, 0, 0, 0, 0, 0], [20, 1, 0, 0, 0, 0, 0, 0], [20, 0, 0, 0, 0, 0, 0, 0]], np.uint8)
    held, mode = np.array([True, True, True]), np.zeros(3, np.uint8)
    plans = {0: (np.array([7, 1, 0, 1, 0, 0, 0, 0], np.uint8), 2, True), 1: (np.array([NEUTRAL, 1, 0, 1, 0, 0, 0, 0], np.uint8), 2, False)}
    hp, held, mode = aim.merge_plans(hp, held, mode, plans)
    assert hp[0].tolist() == [20, 1, 0, 1, 0, 0, 0, 0]
    assert hp[1].tolist() == [NEUTRAL, 1, 0, 1, 0, 0, 0, 0]
    assert hp[2].tolist() == [20, 0, 0, 0, 0, 0, 0, 0]
    assert held.tolist() == [False, False, True] and mode.tolist() == [2, 2, 0]


def test_rating_gate_recovers_the_thinkers_scale_and_opens_only_above_the_bar():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(2000, 16))
    true = np.zeros(16)
    true[3], true[7] = 6.0, -4.0
    v = 20.0 + z @ true + rng.normal(scale=0.5, size=2000)
    w = aim.ridge_fit(z, v)
    assert abs(w[3] - 6.0) < 0.1 and abs(w[7] + 4.0) < 0.1 and abs(w[-1] - 20.0) < 0.1
    probe = np.zeros((3, 16))
    probe[0, 3], probe[1, 3], probe[2, 7] = 2.0, -2.0, 2.0
    assert aim.ridge_above(probe, w, 25.0).tolist() == [True, False, False]


def test_gate_bar_from_the_readouts_own_predictions_opens_the_set_share():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(4000, 32))
    v = 20.0 + 3.0 * z[:, 0] + rng.normal(scale=6.0, size=4000)
    w = aim.ridge_fit(z, v, lam=200.0)
    pred = z @ w[:-1] + w[-1]
    on_truth = aim.ridge_above(z, w, float(np.quantile(v, 0.88))).mean()
    on_pred = aim.ridge_above(z, w, float(np.quantile(pred, 0.88))).mean()
    assert on_truth < 0.08 and abs(on_pred - 0.12) < 0.01
