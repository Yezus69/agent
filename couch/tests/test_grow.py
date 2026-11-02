import json
import subprocess
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from couch.agent.aim import BINS, NA, STICK, Hands, Resid, Ring, TwoHot, kl_ref, logp, resid_from, resid_loss, sample, serve_inputs
from grow import Lives, Thinker, batch


def fake_ring(T=120, n=2, first_at=()):
    ring = Ring(T * n * 2, n)
    for t in range(T):
        x = np.full((n, 15, 20, 64), t % 50, np.int8)
        a = np.zeros((n, 8), np.uint8)
        a[:, 0] = t % 25
        ring.add(x, a, np.array([t in first_at] * n), np.ones(n, bool), np.zeros(n, bool), np.zeros(n, np.uint8), np.full(n, -1, np.int16))
        ring.hl[(ring.t - 1) % ring.c] = t
    return ring


def test_new_rows_start_unjudged_and_judging_counts_each_row_once():
    ring = fake_ring()
    assert not ring.jd.any() and int(ring.meta[1]) == 0
    ring.judge(10, 29, 1)
    assert ring.jd[10:30, 1].all() and not ring.jd[:, 0].any() and int(ring.meta[1]) == 20
    ring.judge(20, 39, 1)
    assert int(ring.meta[1]) == 30
    ring.judge(-50, 5, 0)
    assert ring.jd[0:6, 0].all() and int(ring.meta[1]) == 36


def test_judged_flag_is_cleared_when_the_ring_wraps():
    ring = Ring(40, 2)
    for t in range(20):
        ring.add(np.zeros((2, 15, 20, 64), np.int8), np.zeros((2, 8), np.uint8), np.zeros(2, bool), np.ones(2, bool), np.zeros(2, bool), np.zeros(2, np.uint8), np.full(2, -1, np.int16))
    ring.judge(0, 19, 0)
    for t in range(5):
        ring.add(np.zeros((2, 15, 20, 64), np.int8), np.zeros((2, 8), np.uint8), np.zeros(2, bool), np.ones(2, bool), np.zeros(2, bool), np.zeros(2, np.uint8), np.full(2, -1, np.int16))
    assert int(ring.jd[:, 0].sum()) == 15


def test_the_learners_rows_pair_each_state_with_the_habit_scores_and_the_pad_chosen_after_it():
    ring = fake_ring()
    X, A, HL = torch.from_numpy(ring.x), torch.from_numpy(ring.a), torch.from_numpy(ring.hl)
    r, b = np.array([30, 77]), np.array([0, 1])
    xs, a0, a1, hl, act, G, lb, par = batch(ring, X, A, HL, r, b, "cpu")
    assert hl[:, 0].tolist() == [30.0, 77.0]
    assert act[:, 0].tolist() == [31 % 25, 78 % 25]
    assert a0[:, 0].tolist() == [30 % 25, 77 % 25]
    assert xs[0][:, 0, 0, 0].tolist() == [30 % 50, 77 % 50] and xs[3][:, 0, 0, 0].tolist() == [26 % 50, 73 % 50]


def test_the_player_feeds_the_correction_what_the_learner_trains_on():
    ring = fake_ring(T=60, n=1)
    X, A, HL = torch.from_numpy(ring.x), torch.from_numpy(ring.a), torch.from_numpy(ring.hl)
    hist_x = np.stack([ring.x[k] for k in range(55, 60)])
    hist_a = np.stack([ring.a[k] for k in range(58, 60)])
    sx, sa0, sa1 = serve_inputs(hist_x, hist_a, np.array([50]), Resid.STACK)
    xs, a0, a1, _, _, _, _, _ = batch(ring, X, A, HL, np.array([59]), np.array([0]), "cpu")
    for p, q in zip(sx, xs):
        assert np.array_equal(p, q.numpy())
    assert np.array_equal(sa0, a0.numpy()) and np.array_equal(sa1, a1.numpy())


def test_the_correction_starts_at_zero_so_play_starts_as_the_habit():
    net = Resid()
    xs = [torch.randint(-50, 50, (4, 15, 20, 64), dtype=torch.int8) for _ in Resid.STACK]
    a = torch.zeros(4, 8, dtype=torch.uint8)
    d, v = net(xs, a, a)
    assert d.shape == (4, NA) and float(d.abs().max()) == 0.0
    hl = torch.randn(4, NA)
    assert float(kl_ref(hl, hl + d).abs().max()) < 1e-6


def test_the_correction_takes_its_trunk_and_value_from_hands(tmp_path):
    h = Hands()
    torch.nn.init.normal_(h.v[-1].weight)
    torch.save({"net": h.state_dict(), "updates": 7}, tmp_path / "hands.pt")
    net, s = resid_from(tmp_path / "hands.pt", "cpu")
    w = net.v[-1].weight
    assert torch.equal(net.conv[0].weight, h.conv[0].weight) and torch.equal(w[:BINS], h.v[-1].weight) and torch.equal(w[BINS:], h.v[-1].weight)
    assert float(net.d[-1].weight.abs().max()) == 0.0
    torch.save({"kind": "resid", "net": net.state_dict(), "updates": 9}, tmp_path / "resid.pt")
    net2, s2 = resid_from(tmp_path / "resid.pt", "cpu")
    assert s2["updates"] == 9 and torch.equal(net2.v[-1].weight, w)


def test_each_value_head_learns_one_half_of_the_bodies_and_the_advantage_comes_from_the_other():
    torch.manual_seed(2)
    B = 128
    xs = [torch.zeros(B, 15, 20, 64, dtype=torch.int8) for _ in Resid.STACK]
    a = torch.zeros(B, 8, dtype=torch.uint8)
    hl = torch.zeros(B, NA)
    act = torch.zeros(B, 8, dtype=torch.uint8)
    par = torch.arange(B) % 2
    G = (par == 0).float() * 2.0
    net, th = Resid(), TwoHot()
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(150):
        loss, st = resid_loss(net, th, xs, a, a, hl, act, G, logp(hl, act), par, pi=False)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        v = th.mean(net(xs, a, a)[1])
    assert abs(float(v[0, 0]) - 2.0) < 0.3 and abs(float(v[0, 1])) < 0.3
    loss, st = resid_loss(net, th, xs, a, a, hl, act, G, logp(hl, act), par, pi=False)
    assert st["adv_sd"] > 0.8


def test_paid_action_gains_and_unpaid_loses_and_value_warmup_leaves_the_correction():
    torch.manual_seed(0)
    net, th = Resid(), TwoHot()
    B = 250
    xs = [torch.zeros(B, 15, 20, 64, dtype=torch.int8) for _ in Resid.STACK]
    a = torch.zeros(B, 8, dtype=torch.uint8)
    hl = torch.zeros(B, NA)
    act = torch.zeros(B, 8, dtype=torch.uint8)
    act[:, 0] = torch.arange(B) % STICK
    G = (act[:, 0] == 3).float() - (act[:, 0] == 7).float()
    lb = logp(hl, act)
    loss, st = resid_loss(net, th, xs, a, a, hl, act, G, lb, torch.arange(B) % 2, kl=0.5, pi=False)
    loss.backward()
    assert net.d[-1].weight.grad is None or float(net.d[-1].weight.grad.abs().max()) == 0.0
    net.zero_grad()
    opt = torch.optim.SGD(net.parameters(), 0.05)
    for _ in range(3):
        loss, st = resid_loss(net, th, xs, a, a, hl, act, G, lb, torch.arange(B) % 2, kl=0.5)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        d = net(xs, a, a)[0][0, :STICK]
    assert float(d[3] - d.mean()) > 0.0 > float(d[7] - d.mean())
    assert st["kl"] > 0.0


def test_without_a_signal_the_correction_neither_memorizes_its_samples_nor_follows_a_drifted_behaviour():
    torch.manual_seed(1)
    B = 256
    xs = [torch.randint(-60, 60, (B, 15, 20, 64), dtype=torch.int8) for _ in Resid.STACK]
    a = torch.zeros(B, 8, dtype=torch.uint8)
    hl = torch.zeros(B, NA)
    hl[:, STICK:] = -2.0
    played = torch.zeros(NA)
    played[5], played[STICK:] = 3.0, -2.0
    G = torch.zeros(B)
    for behaviour in (hl[0], played):
        act = sample(behaviour.expand(B, NA).clone())
        net, th = Resid(), TwoHot()
        opt = torch.optim.Adam(net.parameters(), 3e-3)
        for _ in range(80):
            loss, st = resid_loss(net, th, xs, a, a, hl, act, G, logp(behaviour.expand(B, NA), act), torch.arange(B) % 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            lg = hl + net(xs, a, a)[0]
            gain = float((logp(lg, act) - logp(hl, act)).mean())
        assert abs(gain) < 0.05 and st["kl"] < 0.01


def fake_thinker(ring, lives, run, **kw):
    a = SimpleNamespace(**({"seed": 0, "relabel_bar": 50.0, "judge_keep": 1500, "judge_zoom": 2, "judge_every": 120.0, "judge_review": 4, "judge_frames": 96, "min_life": 1,
                            "zoom_before": 15, "zoom_after": 5, "event_pay": 1.0, "events_max": 4, "bar_need": 8, "bar_from": ""} | kw))
    return Thinker(a, run, ring, lives, None, "", lambda i: 0)


def test_the_thinkers_bar_starts_from_an_earlier_runs_reviews_so_the_walk_is_not_paid(tmp_path):
    with open(tmp_path / "judge.jsonl", "w") as fh:
        for k in range(80):
            fh.write(json.dumps({"kind": "review", "progress": [0.0, 10.0, 30.0 + (k % 10), 20.0]}) + "\n")
            fh.write(json.dumps({"kind": "zoom", "progress": [90.0, 90.0, 90.0]}) + "\n")
    th = fake_thinker(fake_ring(T=20, n=1), Lives(tmp_path, 1), tmp_path, bar_from=str(tmp_path / "judge.jsonl"), bar_need=24)
    assert len(th.tbar.hist) == 64 and 23.0 < th.tbar.value() < 27.0
    fresh = fake_thinker(fake_ring(T=20, n=1), Lives(tmp_path, 1), tmp_path, bar_need=24)
    fresh.tbar.hist = [5.0] * 10
    assert fresh.tbar.value() is None


def done(ans):
    f = Future()
    f.set_result(ans)
    return f


def test_a_zoom_pays_its_events_at_their_frames_and_only_then_judges_the_life(tmp_path):
    ring = fake_ring(T=200, n=2)
    lives = Lives(tmp_path, 2)
    th = fake_thinker(ring, lives, tmp_path)
    th.pending = [{"key": "z0", "kind": "zoom", "body": 1, "life": 0, "born": 0, "end": 150, "ticks": [100, 103, 106, 109, 112, 115, 118, 121], "row_off": 0, "bar": 40.0,
                   "lo": 100, "hi": 121, "jlo": 0, "jhi": 150, "star": False, "coarse": (0.0, []), "fut": done({"frames": [{"n": k + 1, "place": "", "progress": 40.0} for k in range(8)],
                                                                            "events": [{"n": 4, "what": "stake pounded"}, {"n": 99, "what": "bad frame"}]})}]
    th.collect()
    assert ring.r[109 % ring.c, 1] == 1.0 and float(ring.r[:, 1].sum()) == 1.0
    assert ring.G[108 % ring.c, 1] == 1.0
    assert ring.jd[0:151, 1].all() and not ring.jd[:, 0].any()


def test_a_reviewed_life_above_the_bar_waits_for_its_zoom_and_one_below_is_judged_at_once(tmp_path):
    ring = fake_ring(T=200, n=2)
    lives = Lives(tmp_path, 2)
    lives.spans[(0, 0)] = (0, 90, 1.0, "death")
    lives.spans[(1, 0)] = (0, 90, 1.0, "death")
    th = fake_thinker(ring, lives, tmp_path, judge_zoom=1)
    th.tbar.hist = [30.0] * 16
    for k in range(0, 90, 3):
        th.lid[k] = np.zeros(2, int)
        th.jpg[k] = [done(np.zeros(1, np.uint8))] * 2
    th.zoom = lambda p, ks, bar, lo, hi: th.pending.append({"zoomed": int(p["body"])})
    low = [10.0] * 10
    high = [10.0, 20.0, 30.0, 40.0, 45.0, 50.0, 50.0, 50.0, 50.0, 50.0]
    th.pending = [{"key": f"v{i}", "kind": "review", "body": i, "life": 0, "born": 0, "end": 90, "ticks": list(range(0, 90, 9)), "row_off": 0, "held": 0,
                   "fut": done({"frames": [{"n": k + 1, "place": "", "progress": v} for k, v in enumerate(vals)]})} for i, vals in ((0, low), (1, high))]
    th.collect()
    assert ring.jd[0:90, 0].all() and not ring.jd[:, 1].any()
    assert th.pending == [{"zoomed": 1}]
    assert float(ring.r[0:90, 1].sum()) > 0.0 and float(ring.r[0:90, 0].sum()) == 0.0


def test_trainable_rows_are_judged_fresh_lit_and_absolute_after_the_ring_wraps():
    from grow import trainable
    ring = Ring(100 * 2, 2)
    for t in range(260):
        held = np.array([t % 4 != 0, False])
        ring.add(np.zeros((2, 15, 20, 64), np.int8), np.zeros((2, 8), np.uint8), np.zeros(2, bool), np.array([True, t != 230]), held, np.zeros(2, np.uint8), np.full(2, -1, np.int16))
    ring.judge(200, 240, 0)
    ring.judge(200, 240, 1)
    r, b = trainable(ring)
    assert set(np.unique(b)) == {0, 1}
    r0, r1 = set(r[b == 0].tolist()), set(r[b == 1].tolist())
    assert r0 == {x for x in range(200, 241) if (x + 1) % 4 == 0}
    assert r1 == set(range(200, 241)) - {230}


def test_the_exploration_boost_goes_to_buttons_the_thinker_names_in_a_quarter_of_recent_reviews(tmp_path):
    from grow import BUTTON_TEXT
    ring = fake_ring(T=20, n=1)
    th = fake_thinker(ring, Lives(tmp_path, 1), tmp_path)
    assert not th.bias().any()
    th.pending = [{"key": f"v{k}", "kind": "review", "body": 0, "life": k, "born": 0, "end": 10, "ticks": [0, 3, 6], "row_off": 0, "held": 0,
                   "fut": done({"frames": [{"n": j + 1, "place": "", "progress": 1.0} for j in range(3)], "buttons": b})}
                  for k, b in enumerate((["A+Z"], ["A"], ["Z", "A"], [], ["B"], ["C_UP"], ["A"], ["jump"]))]
    th.collect()
    m = th.bias()
    assert [n for n, x in zip(("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN"), m) if x] == ["A", "Z"]
    assert '"buttons"' in BUTTON_TEXT


def test_a_decision_is_never_dropped_for_what_its_pad_did_to_the_next_frame():
    from grow import trainable
    ring = Ring(100 * 1, 1)
    for t in range(80):
        x = np.full((1, 15, 20, 64), 100 if t == 51 else 0, np.int8)
        ring.add(x, np.zeros((1, 8), np.uint8), np.zeros(1, bool), np.ones(1, bool), np.zeros(1, bool), np.zeros(1, np.uint8), np.full(1, -1, np.int16))
    ring.judge(0, 79, 0)
    r, _ = trainable(ring)
    assert 50 in set(r.tolist())


def test_a_kept_window_lands_in_the_reserve_whole_with_its_body_and_trains_with_that_bodys_parity():
    from grow import keep
    ring = fake_ring(T=300, n=3)
    ring.G[(np.arange(100, 200)) % ring.c, 1] = np.linspace(0, 1, 100)
    res = Ring(4000, 1)
    m = keep(res, ring, 100, 199, 1)
    assert m == 100 and res.t == 100 and int(res.meta[2]) == 1
    assert np.array_equal(res.x[:100, 0], ring.x[np.arange(100, 200) % ring.c, 1]) and np.allclose(res.G[:100, 0], np.linspace(0, 1, 100))
    assert (res.tg[:100, 0] == 1).all() and res.jd[:99, 0].all() and not res.jd[99, 0] and len(set(res.seg[:100, 0].tolist())) == len(set(ring.seg[100:200, 1].tolist()))
    keep(res, ring, 150, 249, 2)
    assert res.seg[99, 0] != res.seg[100, 0] and (res.tg[100:200, 0] == 2).all()
    X, A, HL = torch.from_numpy(res.x), torch.from_numpy(res.a), torch.from_numpy(res.hl)
    xs, a0, a1, hl, act, G, lb, par = batch(res, X, A, HL, np.array([100]), np.array([0]), "cpu")
    assert xs[3][0, 0, 0, 0] == xs[0][0, 0, 0, 0]


def test_a_saved_reserve_reloads_trainable_and_new_windows_never_share_its_segments(tmp_path):
    from grow import keep, trainable
    ring = fake_ring(T=300, n=2)
    res = Ring(4000, 1)
    keep(res, ring, 100, 199, 0)
    keep(res, ring, 200, 280, 1)
    res.save(tmp_path / "reserve.npz")
    back = Ring(4000, 1)
    back.load(tmp_path / "reserve.npz")
    back.meta[2] = int(back.seg.max() // 10 ** 9) + 1
    assert back.t == res.t and np.array_equal(trainable(back)[0], trainable(res)[0])
    keep(back, ring, 0, 90, 1)
    assert set(back.seg[181:272, 0].tolist()).isdisjoint(set(back.seg[:181, 0].tolist()))
    assert not back.jd[180, 0] and not back.jd[99, 0]


def test_the_thinker_keeps_lives_with_events_stars_or_top_pay_and_no_others(tmp_path):
    ring = fake_ring(T=400, n=2)
    th = fake_thinker(ring, Lives(tmp_path, 2), tmp_path)
    th.res = Ring(20000, 1)
    th.pays = [0.1] * 30
    th.judged(0, 0, 300, 0.05, [200])
    assert th.res.t == 0 and ring.jd[0:301, 0].all()
    th.judged(1, 0, 300, 2.0, [250, 260])
    assert th.res.t == 300 - 0 + 1
    th.judged(0, 0, 300, 0.0, [], events=1)
    th.judged(1, 0, 300, 0.0, [], star=True)
    assert int(th.res.meta[2]) == 3 and th.stats["kept"] == 3


def test_the_value_heads_ignore_reserve_rows():
    torch.manual_seed(3)
    B = 64
    net, th = Resid(), TwoHot()
    xs = [torch.zeros(B, 15, 20, 64, dtype=torch.int8) for _ in Resid.STACK]
    a = torch.zeros(B, 8, dtype=torch.uint8)
    hl, act, par = torch.zeros(B, NA), torch.zeros(B, 8, dtype=torch.uint8), torch.arange(B) % 2
    G = torch.cat([torch.zeros(B // 2), torch.full((B // 2,), 5.0)])
    vmask = torch.cat([torch.ones(B // 2), torch.zeros(B // 2)])
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(100):
        loss, st = resid_loss(net, th, xs, a, a, hl, act, G, logp(hl, act), par, pi=False, vmask=vmask)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        v = th.mean(net(xs, a, a)[1])
    assert float(v.abs().max()) < 0.3


def test_a_body_whose_lives_are_unreadable_for_the_limit_is_restarted_once():
    from grow import unstick
    blind = np.zeros(3, int)
    stuck_at = []
    for t in range(1300):
        lives = np.array([-1, 4 if t % 50 else -1, -1])
        first = np.array([False, False, t == 700])
        blind, stuck = unstick(blind, lives, first, 600)
        stuck_at += [(t, int(i)) for i in np.flatnonzero(stuck)]
    assert stuck_at[0] == (599, 0) and (599, 2) in stuck_at and all(i != 1 for _, i in stuck_at)
    assert sum(1 for _, i in stuck_at if i == 0) == 2


def test_reserve_rows_are_drawable_before_the_reserve_wraps_and_the_oldest_quarter_is_skipped_after():
    from grow import drawable, keep, trainable
    ring = fake_ring(T=400, n=2)
    res = Ring(1000, 1)
    keep(res, ring, 100, 199, 0)
    keep(res, ring, 200, 299, 1)
    r, _ = trainable(res)
    assert len(r) > 150 and drawable(res, r).all()
    for k in range(10):
        keep(res, ring, 100 + 20 * (k % 5), 199 + 20 * (k % 5), k % 2)
    r, _ = trainable(res)
    ok = drawable(res, r)
    assert res.t >= res.c and ok.any() and not ok[r < res.lo() + res.c // 4].any()


def test_reserve_rows_with_high_pay_do_not_push_down_the_ordinary_rows():
    from couch.agent.aim import centred
    torch.manual_seed(4)
    A = torch.cat([0.02 * torch.randn(384), torch.full((128,), 1.5)])
    m = torch.cat([torch.ones(384), torch.zeros(128)])
    w, wc = centred(A, m)
    assert abs(float(wc[:384].mean())) < 1e-4 and float(wc[384:].min()) > 5.0
    w2, wc2 = centred(A, torch.ones(512))
    assert float(wc2[:384].mean()) < -1.0


def test_a_kept_window_never_reaches_below_the_ring():
    from grow import keep
    ring = Ring(100 * 2, 2)
    for t in range(260):
        ring.add(np.full((2, 15, 20, 64), t % 50, np.int8), np.zeros((2, 8), np.uint8), np.zeros(2, bool), np.ones(2, bool), np.zeros(2, bool), np.zeros(2, np.uint8), np.full(2, -1, np.int16))
    res = Ring(4000, 1)
    m = keep(res, ring, 100, 250, 0)
    assert ring.lo() == 160 and m == 91 and res.x[0, 0, 0, 0, 0] == 160 % 50


def test_false_game_overs_and_deaths_from_before_the_current_life_are_ignored():
    from grow import ignored
    start = np.array([1000, 500])
    assert ignored({"body": 0, "a": 990, "kind": "death"}, start, 1100)
    assert ignored({"body": 1, "a": 900, "kind": "death", "gameover": True}, start, 1100)
    assert not ignored({"body": 1, "a": 900, "kind": "death"}, start, 1100)


def test_a_star_life_is_reviewed_with_the_notebook_of_the_stars_held_during_it(tmp_path):
    ring = fake_ring(T=400, n=1)
    lives = Lives(tmp_path, 1)
    th = fake_thinker(ring, lives, tmp_path, min_life=1)
    (tmp_path / "rubrics").mkdir(exist_ok=True)
    (tmp_path / "rubrics" / "stars0.json").write_text(json.dumps({"stars": [{"star": "s", "milestones": []}]}))
    held = [0]
    th.held = lambda i: held[0]
    for t in range(0, 300):
        frames = np.zeros((1, 240, 320, 3), np.uint8)
        if t == 250:
            lives.end(0, t, "star")
            held[0] = 1
        th.tick(t, frames)
    assert th.queue[-1][4] == 0
    pending_rubric = Future()
    th.asks[1] = pending_rubric
    th.queue.append((0, 7, 260, 299, 1))
    th.s2 = SimpleNamespace(ask=lambda *a, **k: done({"frames": []}))
    th.reviews(0)
    assert [q[4] for q in th.queue] == [1] and th.stats["asked"] == 1


RACE = """
import sys, threading, time
import numpy as np
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/scripts"]
from couch.agent.aim import Ring
from grow import trainable
ring = Ring(32 * 60000, 32)
ring.lit[:] = True
ring.t = ring.c * 2
stop = threading.Event()
def writer():
    rng = np.random.default_rng(0)
    while not stop.is_set():
        k = int(rng.integers(0, ring.c - 2000))
        ring.jd[k:k + 2000] = ~ring.jd[k:k + 2000]
threading.Thread(target=writer, daemon=True).start()
t0 = time.time()
while time.time() - t0 < 2.0:
    r, b = trainable(ring)
    assert len(b) == 0 or (0 <= b.min() and b.max() < ring.n and ring.lo() <= r.min() and r.max() < ring.t)
stop.set()
"""


def test_the_learner_reads_judged_rows_safely_while_the_player_writes_them():
    root = str(Path(__file__).resolve().parents[2])
    p = subprocess.run([sys.executable, "-c", RACE, root], capture_output=True, timeout=120)
    assert p.returncode == 0, p.stderr.decode()[-2000:]
