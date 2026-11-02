import numpy as np
import torch

from couch.agent.one import BINS, CHUNK, NA, NSC, Cache, Net, Ring, TwoHot, advantage, centred, chunk_sum, fetch, plan, prefill, step, train_loss


def small(ctx=8):
    torch.manual_seed(0)
    net = Net("S", ctx=ctx).eval()
    return net


def seq(T, n=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(-60, 60, (n, T, 15, 20, 64), generator=g).to(torch.int8)
    a = torch.zeros(n, T, 8, dtype=torch.uint8)
    a[..., 0] = torch.randint(0, 25, (n, T), generator=g).to(torch.uint8)
    a[..., 1:] = torch.randint(0, 2, (n, T, 7), generator=g).to(torch.uint8)
    sc = torch.rand(n, T, NSC, generator=g)
    f = torch.zeros(n, T, dtype=torch.bool)
    f[:, 0] = True
    return x, a, sc, f


def test_serving_one_tick_at_a_time_matches_training_including_the_rolling_context():
    net = small(ctx=8)
    x, a, sc, f = seq(20)
    with torch.no_grad():
        full = net(x, a, sc, f)
        cache = Cache(net, 2, "cpu", torch.float32)
        got = torch.stack([step(net, cache, x[:, t], a[:, t], sc[:, t], f[:, t]) for t in range(20)], 1)
    assert torch.allclose(full, got, atol=1e-4), (full - got).abs().max()


def test_prefill_then_stepping_matches_training():
    net = small(ctx=8)
    x, a, sc, f = seq(20, seed=1)
    with torch.no_grad():
        full = net(x, a, sc, f)
        cache = Cache(net, 2, "cpu", torch.float32)
        last = prefill(net, cache, x[:, :6], a[:, :6], sc[:, :6], f[:, :6])
        rest = [step(net, cache, x[:, t], a[:, t], sc[:, t], f[:, t]) for t in range(6, 20)]
    assert torch.allclose(full[:, 5], last, atol=1e-4)
    assert torch.allclose(full[:, 19], rest[-1], atol=1e-4), (full[:, 19] - rest[-1]).abs().max()


def test_the_planner_plays_a_valid_pad_and_stores_a_valid_choice_distribution():
    net, th = small(), TwoHot()
    with torch.no_grad():
        h = net(*seq(4))[:, -1]
        pad, target, st = plan(net, th, h, n=16, k=3, gen=torch.Generator().manual_seed(0))
    assert pad.shape == (2, 8) and int(pad[:, 0].max()) < 25 and set(pad[:, 1:].unique().tolist()) <= {0, 1}
    assert target.shape == (2, NA) and torch.allclose(target[:, :25].sum(-1), torch.ones(2), atol=1e-5)
    assert float(target[:, 25:].min()) >= 0 and float(target[:, 25:].max()) <= 1 and st["w_max"] <= 1


def test_zero_advantage_samples_push_nothing_and_better_ones_push_up_worse_ones_down():
    m = torch.ones(6)
    _, wc = centred(torch.zeros(6), m)
    assert float(wc.abs().max()) == 0.0
    _, wc = centred(torch.tensor([1.0, 1.0, 0.0, 0.0, -1.0, -1.0]), m)
    assert wc[0] > 0 and abs(float(wc[2])) < float(wc[0]) and wc[4] < 0


def test_the_advantage_comes_from_the_value_head_that_never_saw_the_body():
    th = TwoHot()
    vl = torch.zeros(2, 3, 2, BINS)
    vl[:, :, 0, -1] = 50.0
    G = torch.zeros(2, 3)
    A = advantage(th, vl, G, torch.tensor([0, 1]))
    assert float(A[0].abs().max()) < 1e-3 and float(A[1].max()) < -1.0


def test_pay_sums_over_the_chunk_that_ends_at_each_row():
    r = torch.tensor([[0.0, 1.0, 0.0, 0.0, 2.0, 0.0]])
    assert chunk_sum(r).tolist() == [[0.0, 1.0, 1.0, 1.0, 2.0, 2.0]]
    assert CHUNK == 3


def test_returns_flow_back_to_earlier_rows_and_stop_at_a_new_life():
    ring = Ring(40, 1)
    for t in range(12):
        ring.add(np.zeros((1, 15, 20, 64), np.int8), np.zeros((1, 8), np.uint8), np.array([t == 5]), np.ones(1, bool), np.zeros(1, bool), np.zeros(1, np.uint8),
                 np.full(1, t >= 5, np.int32), np.zeros((1, NSC), np.float16))
    ring.reward(9, 0, 1.0)
    G = ring.G[:12, 0]
    assert G[8] == 1.0 and abs(G[7] - 0.997) < 1e-6 and G[5] > 0 and G[4] == 0.0 and G[9] == 0.0


def test_one_update_reaches_every_part_of_the_network():
    torch.manual_seed(0)
    net, th = Net("S", ctx=16), TwoHot()
    n, T = 2, 41
    ring = Ring(n * 64, n)
    x, a, sc, f = seq(T, n)
    for t in range(T):
        row = ring.add(x[:, t].numpy(), a[:, t].numpy(), f[:, t].numpy(), np.ones(n, bool), np.zeros(n, bool), np.zeros(n, np.uint8), np.zeros(n, np.int32), sc[:, t].numpy())
        ring.pp[row % ring.c] = np.r_[np.full(25, 1 / 25), np.full(7, 0.5)].astype(np.float16)
        ring.rt[row % ring.c] = np.float16(t % 7)
        if t % 9 == 4:
            ring.reward(row, 0, 1.0)
            ring.reward(row, 1, -0.5, death=True)
        if t % 11 == 3:
            ring.reward(row, 1, -0.1, pain=True)
    ring.jd[:] = True
    bt = fetch(ring, np.zeros(n, int), np.arange(n), T - 1, "cpu")
    loss, st = train_loss(net, th, bt, P=8, w={}, S=4, KD=4)
    loss.backward()
    for name, part in [("enc", net.enc), ("blocks", net.blocks), ("dyn", net.dyn), ("dec", net.dec), ("pi", net.pi), ("v", net.v), ("rew", net.rew), ("dead", net.dead),
                       ("pain", net.pain), ("prog", net.prog), ("sense", net.sense)]:
        g = sum(float(p.grad.abs().sum()) for p in part.parameters() if p.grad is not None)
        assert g > 0, name
    assert st["prog_pairs"] > 0 and np.isfinite(float(loss))


def drv():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import one
    return one


def blank_ring(n, T, cap=None):
    ring = Ring(cap or n * (T + 8), n)
    x, a, sc, f = seq(T, n)
    for t in range(T):
        ring.add(x[:, t].numpy(), a[:, t].numpy(), f[:, t].numpy(), np.ones(n, bool), np.zeros(n, bool), np.zeros(n, np.uint8), np.zeros(n, np.int32), sc[:, t].numpy().astype(np.float16))
    return ring, (x, a, sc, f)


def test_a_relabel_replaces_old_thinker_pay_but_keeps_pain_deaths_and_coins():
    one = drv()
    ring, _ = blank_ring(1, 40)
    ring.reward(10, 0, 0.7)
    ring.reward(12, 0, -0.05, pain=True)
    ring.reward(14, 0, 0.1, counter=True)
    ring.reward(30, 0, -0.1, death=True)
    res = one.relabel(ring, 0, 5, 35, [8, 16, 24], [40.0, 50.0, 60.0], bar=30.0)
    assert res is not None and abs(res["old"] - 0.7) < 1e-6
    assert abs(float(ring.r[10, 0])) < 1e-6 and abs(float(ring.r[12, 0]) + 0.05) < 1e-6 and abs(float(ring.r[14, 0]) - 0.1) < 1e-6 and abs(float(ring.r[30, 0]) + 0.1) < 1e-6
    assert res["writes"] >= 2 and float(ring.r[24, 0]) > 0


def test_memory_rebuilt_from_the_replay_after_new_weights_matches_continuous_play():
    one = drv()
    net = small(ctx=8)
    ring, (x, a, sc, f) = blank_ring(2, 20)
    sc16 = torch.as_tensor(ring.sc[:20].swapaxes(0, 1).astype(np.float32))
    cache = Cache(net, 2, "cpu", torch.float32)
    with torch.no_grad():
        for t in range(19):
            step(net, cache, x[:, t], a[:, t], sc16[:, t], f[:, t])
        ring.t = 19
        rebuilt = one.rebuild(net, cache, ring, "cpu")
        h1 = step(net, cache, x[:, 19], a[:, 19], sc16[:, 19], f[:, 19])
        h2 = step(net, rebuilt, x[:, 19], a[:, 19], sc16[:, 19], f[:, 19])
    assert torch.allclose(h1, h2, atol=1e-4), (h1 - h2).abs().max()


def test_half_the_bodies_plan_and_each_half_holds_both_value_parities():
    one = drv()
    m = one.plan_mask("half", 32)
    assert m.sum() == 16 and (np.arange(32)[m] % 2).sum() == 8 and (np.arange(32)[~m] % 2).sum() == 8


def test_kept_lives_are_drawn_whole_and_keep_the_parity_of_their_body():
    from couch.agent.one import keep, res_windows
    ring, _ = blank_ring(3, 400, cap=3 * 500)
    res = Ring(4000, 1)
    assert keep(res, ring, 20, 300, 1) == 281 and keep(res, ring, 50, 350, 2) == 301
    sb = res_windows(res, np.random.default_rng(0), 8, 200)
    assert sb is not None
    s, b = sb
    assert all(res.seg[x % res.c, 0] == res.seg[(x + 200) % res.c, 0] for x in s)
    bt = fetch(res, s, b, 200, "cpu", vm=0.0)
    par = [int(res.tg[x % res.c, 0]) % 2 for x in s]
    assert bt["par"].tolist() == par and set(par) <= {0, 1} and float(bt["vm"].max()) == 0.0


def test_memory_rebuilt_from_a_long_replay_uses_enough_history_for_every_layer():
    one = drv()
    torch.manual_seed(0)
    net = Net("S", ctx=4).eval()
    ring, (x, a, sc, f) = blank_ring(2, 40)
    sc16 = torch.as_tensor(ring.sc[:40].swapaxes(0, 1).astype(np.float32))
    cache = Cache(net, 2, "cpu", torch.float32)
    with torch.no_grad():
        for t in range(39):
            step(net, cache, x[:, t], a[:, t], sc16[:, t], f[:, t])
        ring.t = 39
        rebuilt = one.rebuild(net, cache, ring, "cpu")
        h1 = step(net, cache, x[:, 39], a[:, 39], sc16[:, 39], f[:, 39])
        h2 = step(net, rebuilt, x[:, 39], a[:, 39], sc16[:, 39], f[:, 39])
    assert torch.allclose(h1, h2, atol=1e-4), (h1 - h2).abs().max()


def test_the_planner_follows_its_own_policy_when_imagined_scores_differ_by_less_than_the_floor():
    net, th = small(), TwoHot()
    with torch.no_grad():
        h = net(*seq(4))[:, -1]
        _, tgt, st = plan(net, th, h, n=64, k=3, floor=0.05, gen=torch.Generator().manual_seed(0))
    assert st["spread"] < 0.05 and st["w_max"] < 0.1
