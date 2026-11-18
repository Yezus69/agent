import numpy as np
import torch

from couch.agent.one import EFF, NA, Net, Tape, TwoHot, Vault, logp, logp_probs, probs, returns, rl_batch, rl_loss, rl_parts, sample, tape_windows, vtrace


def filled(n=2, d=16, cap=2048, rows=1200, lid_at=None):
    tp = Tape(None, n, d, cap)
    rng = np.random.default_rng(0)
    for t in range(rows):
        tp.open(t)
        lid = np.zeros(n, np.int32) if lid_at is None else (t >= np.asarray(lid_at)).astype(np.int32)
        pad = np.zeros((n, 8), np.uint8)
        pad[:, 0] = rng.integers(25, size=n)
        tp.fill(t, rng.normal(size=(n, d)).astype(np.float16), pad, np.full((n, NA), 0.04, np.float16), np.ones(n, bool), np.ones(n, bool), lid, np.zeros(n, np.float32))
    return tp


def window(tp, b, s, T, P=EFF):
    rows = np.arange(s - P, s + T + 1) % tp.c
    return {k: getattr(tp, k)[rows, b][None] for k in ("h", "pad", "mu", "rew", "lid", "fresh", "lit", "cut", "ok", "best")}


def targets(bt, gamma=0.99, P=EFF):
    lid, cut, rew, ok = (torch.as_tensor(bt[k]) for k in ("lid", "cut", "rew", "ok"))
    T = lid.shape[1] - P - 1
    same = lid[:, P + 1:P + T + 1] == lid[:, P:P + T]
    r = rew[:, P + 1:P + T + 1].float() * same
    disc = gamma * (same & ~cut[:, P + 1:P + T + 1]).float()
    v = torch.zeros(1, T + 1)
    vs, _ = vtrace(v, r, disc, torch.ones(1, T), lam=1.0)
    valid = ok[:, P:P + T] & ~cut[:, P:P + T] & same
    return vs[0], valid[0]


def test_late_star_reaches_earlier_rows():
    tp = filled(rows=1000)
    assert tp.pay(380, 0, 50.0)
    vs, valid = targets(window(tp, 0, 300, 200))
    assert float(vs[379 - 300]) > 49.0
    assert abs(float(vs[379 - 300 - 10]) - 50.0 * 0.99 ** 10) < 1e-2
    assert float(vs[390 - 300]) == 0.0


def test_death_cuts_at_its_row_and_masks_the_dark_rows():
    tp = filled(rows=700)
    assert tp.pay(600, 1, -1.0)
    assert tp.end(600, 699, 1)
    vs, valid = targets(window(tp, 1, 500, 150))
    assert abs(float(vs[599 - 500]) + 1.0) < 1e-5
    assert abs(float(vs[590 - 500]) + 0.99 ** 9) < 1e-4
    assert not bool(valid[600 - 500])
    assert not valid[601 - 500:].any()
    assert valid[:600 - 500].all()


def test_no_bootstrap_across_a_life_change():
    tp = filled(rows=700, lid_at=[650, 10 ** 9])
    tp.pay(651, 0, 7.0)
    vs, valid = targets(window(tp, 0, 600, 80))
    assert float(vs[649 - 600]) == 0.0
    assert not bool(valid[649 - 600])


def test_ignoring_the_cut_would_leak_the_next_life():
    tp = filled(rows=700)
    tp.pay(600, 1, -1.0)
    tp.end(600, 620, 1)
    tp.pay(640, 1, 5.0)
    bt = window(tp, 1, 500, 150)
    vs, _ = targets(bt)
    assert float(vs[599 - 500]) < 0
    bt["cut"][:] = False
    leak, _ = targets(bt)
    assert float(leak[599 - 500]) > 0


def test_windows_wait_for_the_lag():
    tp = filled(rows=1200)
    rng = np.random.default_rng(1)
    for _ in range(20):
        bt = tape_windows([tp], rng, 4, 80, lag=400)
        assert bt is not None
    rows_seen = []
    for _ in range(200):
        s = rng.integers(max(0, tp.t - tp.c + 1) + EFF, tp.t - 400 - 80 - 1)
        rows_seen.append(s + 80)
    assert max(rows_seen) <= tp.t - 400


def test_screen_tape_aligns_outgoing_actions_through_wrap_and_masks_gaps(tmp_path):
    t = Tape(tmp_path, 3, 2, 17, True, screen={"basis": "example", "span": 3})
    body = np.arange(3)
    for tick in range(21):
        t.open(tick)
        screen = np.column_stack([np.full(3, tick), body])
        pad = np.zeros((3, 8), np.uint8)
        pad[:, 0] = tick
        t.fill(tick, screen, pad, 0, False, (tick != 16) | (body != 0), (tick > 10) & (body == 1), 0,
               observed=screen if tick % 3 == 0 else None, received=(tick != 13) | (body != 2))
    reader = Tape(tmp_path)
    assert t.screen == reader.screen
    cursor, (h, start, end, pads) = reader.screen_windows(0, 0, 100)
    assert cursor == 18 and np.array_equal(start, h)
    assert np.array_equal(start + [3, 0], end)
    assert np.array_equal(pads[:, :, 0], start[:, :1] + np.arange(3))
    expected = {(k, i) for k in (6, 9, 12, 15) for i in range(3)} - {(9, 1), (12, 2), (15, 0)}
    assert set(map(tuple, start.tolist())) == expected
    assert reader.screen_windows(cursor, 0, 100) == (cursor, None)
    assert reader.screen_windows(0, 4, 100)[0] == 15


def test_screen_receipt_rejects_final_pad_match_with_mixed_execution():
    from scripts.one import screen_receipts

    class Receipts:
        def live(self):
            return np.ones(4, bool)

        def dones(self):
            return np.zeros(4, bool)

        def late_actions(self):
            return np.array([False, False, False, True])

        def submitted_sequences(self):
            return [4] * 4

        def action_intervals(self):
            old = {"iterations": 1, "seq": 3, "pad": [12, 0]}
            tried = {"iterations": 1, "seq": 4, "pad": [2, 0]}
            return [{"complete": True, "segments": steps} for steps in ([tried], [old, tried], [dict(tried, seq=3)], [tried])]

    assert screen_receipts(Receipts(), np.array([[2, 0]] * 4)).tolist() == [True, False, False, False]


def test_returns_and_vault_match_vtrace_on_policy():
    rew = np.zeros(50, np.float32)
    rew[30] = 2.0
    cut = np.zeros(50, bool)
    cut[40] = True
    rew[40] = -1.0
    lid = np.zeros(50, np.int32)
    R = returns(rew, cut, lid, 0.9)
    assert abs(R[29] - (2.0 - 0.9 ** 10)) < 1e-5 and abs(R[39] + 1.0) < 1e-6 and R[40] == 0.0 and abs(R[20] - (2.0 * 0.9 ** 9 - 0.9 ** 19)) < 1e-5
    v = Vault(k=2)
    assert v.offer(1.0, {"h": np.zeros(10)}) and v.offer(3.0, {"h": np.zeros(10)}) and v.offer(2.0, {"h": np.zeros(10)})
    assert [s for s, _ in v.lives] == [3.0, 2.0] and not v.offer(0.5, {"h": np.zeros(10)})


def test_stored_probs_reproduce_the_logp():
    torch.manual_seed(0)
    lg = torch.randn(5, NA)
    a = sample(lg)
    pp = probs(lg).half()
    assert torch.allclose(logp(lg, a), logp_probs(pp, a), atol=2e-2)


def test_rl_loss_runs_and_moves_the_policy_on_a_paid_pad():
    torch.manual_seed(0)
    net = Net("S")
    prior = Net("S")
    prior.load_state_dict(net.state_dict())
    th = TwoHot()
    tp = filled(n=4, d=net.d, rows=900)
    for t in range(100, 800):
        hit = tp.pad[t % tp.c, :, 0] == 3
        for b in np.flatnonzero(hit):
            tp.pay(t + 1, int(b), 1.0)
    rng = np.random.default_rng(0)
    for k, p in net.named_parameters():
        p.requires_grad_(k.startswith(("pi.", "eff.", "fast_", "v.", "best_")))
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=3e-3)
    bt = rl_batch(tape_windows([tp], rng, 8, 40, lag=50), "cpu")
    p_before = probs(rl_parts(net, th, bt, EFF, 0.9)["lg"])[..., 3].mean().item()
    for _ in range(60):
        bt = rl_batch(tape_windows([tp], rng, 8, 40, lag=50), "cpu")
        loss, st, vs, valid = rl_loss(net, prior, th, bt, EFF, gamma=0.9, kl_w=0.0, ent_w=0.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    p_after = probs(rl_parts(net, th, bt, EFF, 0.9)["lg"])[..., 3].mean().item()
    assert np.isfinite(st["v_loss"]) and p_after > p_before + 0.02


def test_relabel_life_swaps_the_progress_pay_and_keeps_events():
    from couch.agent.one import relabel_life

    class Lin:
        def __init__(self, k):
            self.k = k

        def __call__(self, h):
            return self.k * h[:, 0]
    n = 120
    h = np.zeros((n, 4), np.float32)
    h[:60, 0] = np.linspace(0, 3, 60)
    h[60:, 0] = 3.0
    life = {"h": h, "lit": np.ones(n, bool), "lid": np.zeros(n, np.int32), "cut": np.zeros(n, bool), "rew": np.zeros(n, np.float32), "best": np.zeros(n, np.float32)}
    s1, l1 = relabel_life(life, Lin(1.0), 1.0, 0.99, 50.0, "cpu")
    p1 = l1["rew"].copy()
    l1["rew"] = l1["rew"].copy()
    l1["rew"][20] += 0.1
    s2, l2 = relabel_life(l1, Lin(2.0), 1.0, 0.99, 50.0, "cpu")
    assert abs(float(l2["rew"].sum()) - (0.1 + 2 * float(p1.sum()))) < 1e-2
    assert abs(float(l2["rew"][20]) - (0.1 + 2 * float(p1[20]))) < 1e-4
    assert s2 > s1 > 0 and float(l2["ret"][19]) > 0.1
