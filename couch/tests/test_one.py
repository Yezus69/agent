import collections
import json

import pytest
import numpy as np
import torch

from couch.agent.one import BINS, CHUNK, EFF, GAMMA, NA, NB, NSC, Cache, Net, Ring, TwoHot, centred, chunk_sum, eff_of, fetch, kl_probs, lam_returns, plan, prefill, probs, step, train_loss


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


def test_as_expected_decisions_push_nothing_even_beside_big_surprises_and_a_biased_critic_changes_nothing():
    m = torch.ones(16)
    A = torch.zeros(16)
    A[0], A[1] = 2.0, -1.0
    _, wc = centred(A, m)
    assert float(wc[2:].abs().max()) < 1e-6 and wc[0] > 0 and wc[1] < 0, wc
    _, wb = centred(A + 0.3, m)
    assert torch.allclose(wc, wb, atol=1e-5)


TERMS = ("rec", "cons", "dec", "v", "rew", "dead", "pain", "prog", "imag", "pi", "hold", "out", "place", "inv", "goal", "gpi", "adv", "ev", "step", "cf")


def move_of(bits):
    from couch.agent.one import MOVE, move_code
    b = np.asarray(bits).astype(np.int64).reshape(-1, MOVE)
    steps, prev = [], 0
    for v in (b[:, 0] | b[:, 1] << 1 | b[:, 2] << 2).tolist():
        if v and v != prev:
            steps.append(v)
        prev = v
    return move_code(steps)


def only(k):
    return {t: float(t == k) for t in TERMS}


def test_a_death_reaches_the_death_head_in_the_six_seconds_before_it_real_and_imagined():
    from couch.agent.one import HAZ, ahead
    torch.manual_seed(0)
    net, th = Net("S", ctx=16), TwoHot()
    torch.nn.init.normal_(net.rew[-1].weight, std=0.1)
    n, T, d = 2, 121, 90
    x, a, sc, f = seq(T, n)
    bts = []
    for death in (False, True):
        ring = Ring(n * 128, n)
        for t in range(T):
            ring.add(x[:, t].numpy(), a[:, t].numpy(), f[:, t].numpy(), np.full(n, not d <= t < d + 6), np.zeros(n, bool), np.zeros(n, np.uint8), np.zeros(n, np.int32), sc[:, t].numpy())
        if death:
            ring.reward(d, 0, -0.1, death=True)
        ring.jd[:] = True
        bts.append(fetch(ring, np.zeros(n, int), np.arange(n), T - 1, "cpu", rng=np.random.default_rng(0)))
    lab = (ahead(bts[1]["dead"].float(), HAZ) > 0)[0]
    assert lab[d - HAZ:d].all() and not lab[:d - HAZ].any() and not lab[d:].any()
    for term in ("dead", "rew"):
        l0, l1 = (float(train_loss(net, th, bt, P=8, w=only(term), S=32, KD=4, gen=torch.Generator().manual_seed(1))[0].detach()) for bt in bts)
        assert abs(l1 - l0) > 1e-3, (term, l0, l1)
    g = []
    for bt in bts:
        net.zero_grad()
        train_loss(net, th, bt, P=8, w=only("imag"), S=32, KD=4, gen=torch.Generator().manual_seed(1))[0].backward()
        g.append(torch.cat([p.grad.flatten() for p in net.dead.parameters()]))
    assert float((g[1] - g[0]).abs().max()) > 1e-4


def test_lambda_returns_carry_a_pay_back_to_earlier_rows_through_a_new_life_and_bootstrap_at_the_end():
    r = torch.zeros(1, 6)
    r[0, 4] = 1.0
    G = lam_returns(r, torch.zeros(1, 6), lam=1.0)
    assert abs(float(G[0, 2]) - GAMMA ** 2) < 1e-6 and abs(float(G[0, 0]) - GAMMA ** 4) < 1e-6 and float(G[0, 5]) == 0.0
    G = lam_returns(torch.zeros(1, 6), torch.full((1, 6), 2.0), lam=0.0)
    assert torch.allclose(G[:, :-1], torch.full((1, 5), GAMMA * 2.0)) and float(G[0, -1]) == 2.0
    G = lam_returns(r, torch.zeros(1, 6), lam=0.5)
    assert abs(float(G[0, 3]) - GAMMA * 0.5) < 1e-6 and abs(float(G[0, 2]) - GAMMA ** 2 * 0.25) < 1e-6


def test_the_presses_the_policy_sees_are_the_ones_already_made_never_the_one_it_is_choosing():
    a = torch.zeros(1, 12, 1 + NB, dtype=torch.uint8)
    a[0, 3, 1] = 1
    a[0, 5, 3] = 1
    e = eff_of(a).view(1, 12, EFF, NB)
    assert e[0, 3, -1, 0] == 1 and e[0, 4, -2, 0] == 1 and e[0, 2].sum() == 0 and e[0, 3 + EFF, :, 0].sum() == 0
    assert e[0, 5, -1, 2] == 1 and e[0, 5, -3, 0] == 1
    b = a.clone()
    b[0, 6:, 1:] = 1
    assert torch.equal(eff_of(b)[0, :6], eff_of(a)[0, :6])


def test_the_policy_in_imagination_sees_the_presses_its_plan_already_made():
    net, th = small(), TwoHot()
    torch.nn.init.normal_(net.eff.weight, std=1.0)
    with torch.no_grad():
        h = net(*seq(4))[:, -1]
        e0 = torch.zeros(2, EFF * NB)
        e1 = e0.clone()
        e1[:, -NB] = 1.0
        assert not torch.allclose(net.act(h, e0), net.act(h, e1))
        _, t0, _ = plan(net, th, h, n=8, k=3, gen=torch.Generator().manual_seed(0), eff=e0)
        _, t1, _ = plan(net, th, h, n=8, k=3, gen=torch.Generator().manual_seed(0), eff=e1)
    assert not torch.allclose(t0, t1)


def test_forced_still_candidates_never_enter_the_planners_target():
    net, th = small(), TwoHot()
    with torch.no_grad():
        h = net(*seq(4))[:, -1]
        _, target, _ = plan(net, th, h, n=16, k=2, still=0.5, gen=torch.Generator().manual_seed(0))
        p = probs(net.pi(h).float())
    assert torch.allclose(target[:, :25].sum(-1), torch.ones(2), atol=1e-5)
    assert float(target[:, 12].max()) < float(p[:, 12].max()) + 0.25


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
    n, T = 2, 121
    ring = Ring(n * 128, n)
    x, a, sc, f = seq(T, n)
    for t in range(T):
        row = ring.add(x[:, t].numpy(), a[:, t].numpy(), f[:, t].numpy(), np.ones(n, bool), np.zeros(n, bool), np.zeros(n, np.uint8), np.zeros(n, np.int32), sc[:, t].numpy())
        ring.pp[row % ring.c] = np.r_[np.full(25, 1 / 25), np.full(7, 0.5)].astype(np.float16)
        ring.vp[row % ring.c] = np.float16(0.1 * (t % 3))
        ring.rt[row % ring.c] = np.float16(t % 7)
        ring.pl[row % ring.c] = t % 5
        if t % 9 == 4:
            ring.reward(row, 0, 1.0)
            ring.reward(row, 1, -0.5, death=True)
        if t % 11 == 3:
            ring.hurt(row, 1, 2)
        if t == 15:
            ring.reward(row, 0, 0.1, counter=True)
    ring.jd[:] = True
    ring.adv[10:20, 0, :2] = [5, 1 | 512]
    ring.ev[12:30, 1] = 0
    ring.ev[20:23, 1] = 1
    bt = fetch(ring, np.zeros(n, int), np.arange(n), T - 1, "cpu", rng=np.random.default_rng(0))
    loss, st = train_loss(net, th, bt, P=8, w={}, S=4, KD=4, parent=Net("S", ctx=16))
    loss.backward()
    for name, part in [("enc", net.enc), ("blocks", net.blocks), ("dyn", net.dyn), ("dyn2", net.dyn2), ("dec", net.dec), ("pi", net.pi), ("v", net.v), ("rew", net.rew),
                       ("dead", net.dead), ("pain", net.pain), ("prog", net.prog), ("sense", net.sense), ("gn", net.gn), ("goal", net.goal), ("adv", net.adv), ("ev", net.ev),
                       ("place", net.place), ("inv", net.inv), ("eff", net.eff), ("out", net.out), ("win", net.win)]:
        g = sum(float(p.grad.abs().sum()) for p in part.parameters() if p.grad is not None)
        assert g > 0, name
    assert st["prog_pairs"] > 0 and st["place_rows"] > 0 and st["hold"] > 0 and np.isfinite(float(loss))


def test_the_counterfactual_contrast_trains_imagination_and_the_trunk_and_skips_identical_presses():
    torch.manual_seed(0)
    net, th = Net("S", ctx=16), TwoHot()
    n, T = 2, 121
    x, a, sc, f = seq(T, n)
    out = []
    for same in (False, True):
        aa = a.clone()
        if same:
            aa[...] = a[0, 0]
        ring = Ring(n * 128, n)
        for t in range(T):
            ring.add(x[:, t].numpy(), aa[:, t].numpy(), f[:, t].numpy(), np.ones(n, bool), np.zeros(n, bool), np.zeros(n, np.uint8), np.zeros(n, np.int32), sc[:, t].numpy())
        ring.jd[:] = True
        bt = fetch(ring, np.zeros(n, int), np.arange(n), T - 1, "cpu", rng=np.random.default_rng(0))
        net.zero_grad()
        loss, st = train_loss(net, th, bt, P=8, w=only("cf") | {"cf_neg": 3}, S=8, KD=4, gen=torch.Generator().manual_seed(1))
        loss.backward()
        out.append(st)
        if not same:
            for name, part in (("dyn", net.dyn), ("dyn2", net.dyn2), ("cf", net.cf), ("blocks", net.blocks)):
                assert sum(float(p.grad.abs().sum()) for p in part.parameters() if p.grad is not None) > 0, name
            assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in net.pi.parameters())
    assert out[1]["cf_acc"] == 0.0 and out[0]["cf"] - out[1]["cf"] > 1.0
    loss, st = train_loss(net, th, bt, P=8, w=only("cf") | {"cf_neg": 4, "cf_hard": 0.5}, S=8, KD=4, gen=torch.Generator().manual_seed(1))
    assert np.isfinite(float(loss)) and st["cf"] > 0


def step_case(T=300, s=150):
    from couch.agent.one import step_rank
    evl = torch.full((1, T), -1.0)
    evl[0, s:s + 4] = 2.0
    return step_rank, evl, torch.zeros(1, T, dtype=torch.long), torch.ones(1, T, dtype=torch.bool)


def test_a_verified_step_ranks_the_progress_after_it_above_the_progress_before_it():
    step_rank, evl, lid, ok = step_case()
    flat = torch.zeros(1, 300)
    loss, cnt, n_cross, n_lead = step_rank(flat, evl, lid, ok)
    assert float(loss) > 0.9 and n_cross > 0 and n_lead > 0 and cnt[0, 149] == 0 and cnt[0, 150] == 1
    good = torch.zeros(1, 300)
    good[0, 50:150] = torch.linspace(0.0, 2.0, 100)
    good[0, 150:] = 3.5
    assert float(step_rank(good, evl, lid, ok)[0]) < 1e-6
    wrong = good.flip(-1)
    assert float(step_rank(wrong, evl, lid, ok)[0]) > float(loss)


def test_progress_that_only_grows_with_time_alive_does_not_satisfy_the_step_rank():
    step_rank, evl, lid, ok = step_case()
    clock = torch.arange(300, dtype=torch.float32)[None] * 0.002
    assert float(step_rank(clock, evl, lid, ok)[0]) > 0.5


def test_a_step_never_ranks_moments_of_another_life():
    step_rank, evl, lid, ok = step_case()
    lid[0, 154:] = 1
    _, _, n_cross, _ = step_rank(torch.zeros(1, 300), evl, lid, ok)
    assert n_cross == 0


def test_half_the_imagined_rollouts_start_in_the_seconds_before_an_event():
    from couch.agent.one import event_starts
    evl = torch.full((2, 300), -1.0)
    evl[0, 200] = 1.0
    t0 = event_starts(evl, 10, 250, 16, 30, torch.Generator().manual_seed(0))
    assert ((t0[0, :8] >= 170) & (t0[0, :8] < 200)).all() and ((t0 >= 10) & (t0 < 250)).all()
    assert not ((t0[1] >= 170) & (t0[1] < 200)).all()


def test_rating_pairs_across_a_verified_step_are_dropped_and_the_step_trains_the_progress_sense():
    torch.manual_seed(0)
    net, th = Net("S", ctx=16), TwoHot()
    n, T = 2, 121
    ring = Ring(n * 128, n)
    x, a, sc, f = seq(T, n)
    for t in range(T):
        row = ring.add(x[:, t].numpy(), a[:, t].numpy(), f[:, t].numpy() & False, np.ones(n, bool), np.zeros(n, bool), np.zeros(n, np.uint8), np.zeros(n, np.int32), sc[:, t].numpy())
        ring.rt[row % ring.c] = np.float16(t % 7)
    ring.jd[:] = True
    ring.ev[60:63, 0] = 2
    bt = fetch(ring, np.zeros(n, int), np.arange(n), T - 1, "cpu", rng=np.random.default_rng(0))
    off = train_loss(net, th, bt, P=8, w={}, S=4, KD=4)[1]
    on = train_loss(net, th, bt, P=8, w={"step": 1.0}, S=4, KD=4)[1]
    assert on["step_pairs"] > 0 and on["lead_pairs"] > 0 and on["prog_pairs"] < off["prog_pairs"] and "step_pairs" not in off
    net.zero_grad()
    train_loss(net, th, bt, P=8, w=only("step"), S=4, KD=4)[0].backward()
    assert sum(float(p.grad.abs().sum()) for p in net.prog.parameters() if p.grad is not None) > 0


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


def test_damage_is_a_label_never_pay_and_coins_are_kept_apart():
    ring, _ = blank_ring(1, 40)
    ring.reward(10, 0, 0.7)
    assert ring.hurt(12, 0, 3)
    ring.reward(14, 0, 0.1, counter=True)
    ring.reward(30, 0, -0.1, death=True)
    assert float(ring.pain[12, 0]) == 3.0 and float(ring.r[12, 0]) == 0.0 and float(ring.G[11, 0]) > 0.0
    assert abs(float(ring.paid(np.arange(5, 36), 0).sum()) - 0.6) < 1e-6 and abs(float(ring.cnt[14, 0]) - 0.1) < 1e-6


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


def test_every_body_plans_by_default():
    one = drv()
    a = one.play_args(["--run", "x", "--ckpt", "y"])
    assert a.plan == "all" and one.plan_mask(a.plan, 32).all() and not one.plan_mask("off", 32).any()


def test_real_time_play_is_frozen_only():
    one = drv()
    a = one.play_args(["--run", "x", "--ckpt", "y", "--rt", "1", "--frozen", "1"])
    assert a.rt and a.frozen
    with pytest.raises(SystemExit):
        one.play_args(["--run", "x", "--ckpt", "y", "--rt", "1"])


def test_play_reads_every_imported_helper_as_the_helper_in_frozen_play():
    one = drv()
    co = one.play.__code__
    helpers = {k for k, v in vars(one).items() if callable(v) and getattr(v, "__module__", "") == "couch.agent.one"}
    assert "live" in helpers and "live" in co.co_names + co.co_varnames + co.co_cellvars
    assert not helpers & set(co.co_varnames + co.co_cellvars)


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


def test_an_indifferent_search_teaches_exactly_its_policy_not_the_noise_of_its_samples():
    net, th = small(), TwoHot()
    torch.nn.init.zeros_(net.dead[-1].weight)
    with torch.no_grad():
        h = net(*seq(4))[:, -1]
        _, tgt, st = plan(net, th, h, n=64, k=3, gen=torch.Generator().manual_seed(0))
        p = probs(net.pi(h))
    assert st["w_max"] < 0.02 and float((tgt - p).abs().max()) < 1e-5, (tgt - p).abs().max()


def learned_dynamics(net, std=0.02, seed=5):
    torch.manual_seed(seed)
    for o in net.dyn.outs:
        torch.nn.init.normal_(o.weight, std=std)
    net.dyn2.load_state_dict(net.dyn.state_dict())
    return net


def test_search_acts_on_imagined_gaps_that_are_large_for_this_agent():
    net, th = learned_dynamics(small()), TwoHot()
    torch.nn.init.normal_(net.rew[-1].weight, std=0.01)
    with torch.no_grad():
        h = net(*seq(4))[:, -1]
        _, _, st = plan(net, th, h, n=64, k=3, gen=torch.Generator().manual_seed(0))
        _, t1, s1 = plan(net, th, h, n=64, k=3, m=st["m"], gen=torch.Generator().manual_seed(0))
        _, t2, s2 = plan(net, th, h, n=64, k=3, m=st["m"] / 20, gen=torch.Generator().manual_seed(0))
        lg = net.pi(h)
    assert st["spread"] < 0.05 and s2["w_max"] > 3 * s1["w_max"], (st, s1, s2)
    assert float(kl_probs(t2, lg).mean()) > 4 * float(kl_probs(t1, lg).mean())


def test_terra_reviews_relabel_zooms_pays_named_events_and_rates_rows(tmp_path):
    import json
    from concurrent.futures import Future
    from types import SimpleNamespace
    one = drv()
    n = 2
    ring, _ = blank_ring(n, 420, cap=n * 600)
    lives = one.Lives(tmp_path, n)
    (tmp_path / "rubrics").mkdir()
    json.dump({"stars": [{"star": "a star", "milestones": [{"name": "walk", "looks": "a field"}, {"name": "climb", "looks": "a slope"}]}]}, open(tmp_path / "rubrics" / "stars0.json", "w"))

    class S2:
        def ask(self, text, imgs, schema=None, key=None, scale=1):
            f = Future()
            frames = [{"n": k + 1, "place": "field", "progress": 40.0 + k} for k in range(96)]
            f.set_result({"frames": frames, "events": [{"n": 3, "what": "a lasting step"}]} if str(key).startswith("z") else {"frames": frames, "buttons": ["A+Z"]})
            return f

    a = SimpleNamespace(seed=0, bar_need=1, bar_from="", judge_keep=1500.0, min_life=2.0, judge_review=4, judge_frames=24, judge_zoom=2, zoom_before=15.0, zoom_after=5.0,
                        event_pay=1.0, events_max=4, judge_every=0.0)
    th = one.Thinker(a, tmp_path, ring, lives, S2(), "a game", lambda i: 0)
    th.tbar.hist = [30.0]
    frames = np.zeros((n, 48, 64, 3), np.uint8)
    for t in range(400):
        th.tick(t, frames)
        if t == 300:
            lives.end(0, t, "death")
    th.t_next = 0.0
    for t in range(400, 404):
        th.tick(t, frames)
        th.step(t, 0)
    rows = [json.loads(x) for x in open(tmp_path / "judge.jsonl")]
    kinds = [r["kind"] for r in rows]
    assert "review" in kinds and "zoom" in kinds, kinds
    zoom = next(r for r in rows if r["kind"] == "zoom")
    assert zoom["events_paid"] and float(ring.r[zoom["events_paid"][0] % ring.c, 0]) >= 1.0
    assert ring.jd[:300, 0].all() and not ring.jd[:, 1].any()
    assert np.isfinite(ring.rt[:300, 0].astype(np.float32)).sum() >= 8


def test_own_pay_pays_each_new_step_of_a_life_by_the_share_of_recent_lives_that_never_reached_it():
    one = drv()
    pay = one.FrontierPay(1, need=3)
    lit = np.ones(1, bool)
    for peak in (1.0, 2.0, 3.0):
        assert pay(np.array([0.0]), lit) == [] and pay(np.array([peak]), lit) == []
        pay.reset(0)
    assert pay.level() == 2.0
    got = []
    for v in [0.0, 1.5, 2.5, 2.0, 4.0, 3.0, 4.0]:
        got.append(sum(p for _, p in pay(np.array([v]), lit)))
    assert np.allclose(got, [0.0, 0.5 / 3, 0.5, 0.0, 4 / 3, 0.0, 0.0]) and abs(pay.claim[0] - 2.0) < 1e-9
    pay.reset(0)
    assert pay(np.array([0.0]), lit) == [] and pay(np.array([1.0]), lit) == []
    for _ in range(40):
        for v in (0.0, 3.5):
            pay(np.array([v]), lit)
        pay.reset(0)
    assert pay(np.array([0.0]), lit) == [] and sum(p for _, p in pay(np.array([3.4]), lit)) < 0.15


def test_terra_audits_the_lives_that_claim_most_progress_then_the_ones_that_found_new_places():
    one = drv()
    cand = [(b, 0, 0, 100, 0) for b in range(6)]
    spans = {(b, 0): (0, 100, 0.0, "death", c, nw) for b, c, nw in zip(range(6), [0.1, 3.0, 0.2, 2.0, 0.0, 0.0], [0, 0, 0, 0, 5, 0])}
    hot, nov, pick = one.pick_reviews(cand, spans, 4, np.random.default_rng(0))
    assert [q[0] for q in hot] == [1, 3] and [q[0] for q in nov] == [4] and len(pick) == 4 and {1, 3, 4} <= {q[0] for q in pick}


def test_with_own_pay_terra_rates_and_labels_events_and_advice_but_pays_no_progress(tmp_path):
    import json
    from concurrent.futures import Future
    from types import SimpleNamespace
    one = drv()
    n = 2
    ring, _ = blank_ring(n, 420, cap=n * 600)
    lives = one.Lives(tmp_path, n)
    (tmp_path / "rubrics").mkdir()
    json.dump({"stars": [{"star": "a star", "milestones": [{"name": "walk", "looks": "a field"}]}]}, open(tmp_path / "rubrics" / "stars0.json", "w"))

    class S2:
        def ask(self, text, imgs, schema=None, key=None, scale=1):
            f = Future()
            frames = [{"n": k + 1, "place": "field", "progress": 40.0 + k} for k in range(96)]
            f.set_result({"frames": frames, "buttons": ["A+Z", "A then Z"], "events": [{"n": 5, "what": "a stake pounded"}]})
            return f

    a = SimpleNamespace(seed=0, bar_need=1, bar_from="", judge_keep=1500.0, min_life=2.0, judge_review=4, judge_frames=24, judge_zoom=0, zoom_before=15.0, zoom_after=5.0,
                        event_pay=1.0, events_max=4, judge_every=0.0)
    th = one.Thinker(a, tmp_path, ring, lives, S2(), "a game", lambda i: 0)
    th.tbar.hist = [30.0]
    frames = np.zeros((n, 48, 64, 3), np.uint8)
    for t in range(400):
        th.tick(t, frames)
        if t == 300:
            lives.end(0, t, "death")
    th.t_next = 0.0
    for t in range(400, 404):
        th.tick(t, frames)
        th.step(t, 0)
    row = next(json.loads(x) for x in open(tmp_path / "judge.jsonl") if json.loads(x)["kind"] == "review")
    paid = row["events_paid"]
    assert len(paid) == 1 and abs(float(ring.r[:300, 0].sum()) - 1.0) < 1e-6 and float(ring.r[paid[0] % ring.c, 0]) == 1.0
    assert np.isfinite(ring.rt[:300, 0].astype(np.float32)).sum() >= 8
    assert (ring.ev[:300, 0] == 1).sum() == 7 and (ring.ev[:300, 0] == 0).sum() >= 15 and ring.ev[paid[0] % ring.c, 0] == 1
    assert th.advice and th.advice[0][3] == sorted({5, one.move_code([1, 4])})


def test_terra_advice_labels_teach_the_advice_head_its_moves():
    torch.manual_seed(0)
    net, th = Net("S", ctx=16), TwoHot()
    n, T = 2, 41
    ring = Ring(n * 64, n)
    x, a, sc, f = seq(T, n)
    for t in range(T):
        ring.add(x[:, t].numpy(), a[:, t].numpy(), f[:, t].numpy(), np.ones(n, bool), np.zeros(n, bool), np.zeros(n, np.uint8), np.zeros(n, np.int32), sc[:, t].numpy())
    ring.adv[:, :, :2] = [5, 12]
    bt = fetch(ring, np.zeros(n, int), np.arange(n), T - 1, "cpu")
    sgd = torch.optim.SGD(net.adv.parameters(), lr=0.05)
    with torch.no_grad():
        h = net(bt["x"][:, :T - 1], bt["a"][:, :T - 1], bt["sc"][:, :T - 1], bt["f"][:, :T - 1])
    before = net.adv(h).log_softmax(-1)[..., [5, 12]].mean()
    only = {k: 0.0 for k in ("rec", "cons", "dec", "v", "rew", "dead", "pain", "prog", "imag", "pi", "hold", "out", "goal", "gpi", "ev")} | {"adv": 1.0}
    for _ in range(5):
        loss, st = train_loss(net, th, bt, P=8, w=only, S=4, KD=4)
        sgd.zero_grad()
        loss.backward()
        sgd.step()
    after = net.adv(h).log_softmax(-1)[..., [5, 12]].mean()
    assert st["adv_rows"] > 0 and float(after) > float(before) + 0.5


def test_model_surgery_reads_every_part_of_a_saved_run(tmp_path):
    drv()
    import one_surgery as su
    from couch.agent.one import publish
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ring, _ = blank_ring(2, 900)
    ring.jd[:] = True
    for t in range(40, 900, 37):
        ring.reward(t, t % 2, 0.1, counter=True)
    ring.reward(700, 0, 50.0, counter=True)
    ring.win(700, 0)
    ring.rt[100:300:9, 0] = np.float16(5.0)
    ring.pp[:] = np.r_[np.full(25, 1 / 25), np.full(7, 0.5)].astype(np.float16)
    ring.save(tmp_path / "learner_replay.npz")
    torch.manual_seed(0)
    a, b = Net("S", ctx=16), Net("S", ctx=16)
    for p in (a, b):
        publish({"kind": "one", "cfg": p.cfg, "net": p.state_dict(), "updates": 0}, tmp_path / ("ckpt_u0.pt" if p is a else "net.pt"))
    saved = su.Saved(tmp_path / "learner_replay.npz")
    start, s0 = su.load_net(tmp_path / "ckpt_u0.pt", dev)
    end, s1 = su.load_net(tmp_path / "net.pt", dev)
    th = TwoHot().to(dev)
    rng = np.random.default_rng(0)
    w = su.weights(s0["net"], s1["net"])
    assert set(w) >= {"enc", "inp_f", "blocks", "dyn", "dec", "pi", "v"} and w["blocks"] > 0
    end.train()
    pull = su.pulls(end, th, saved, rng, dev, 16, 64, 1)
    assert pull["dyn"] and pull["v"] and pull["enc"] and "inp_f" in pull
    end.eval()
    assert su.dead_units(end, saved, rng, dev, 16, 64)
    hd = su.heads(end, th, saved, rng, dev, 16, 64, 1)
    assert set(hd["auc_executed_vs_shuffled"]) == {"0.9s", "2.1s", "5.1s"} and hd["progress_lives"] >= 1
    cr = su.credit(start, end, saved, dev, samples=40)
    assert "random" in cr and cr["coin_before_3"]["n"] > 0 and "over_random" in cr["coin_before_3"] and "star_before_30" in cr
    assert hd["star_life_rows"] > 0 and "forecast_corr" in hd and "star_life_auc" in hd


def test_an_indifferent_search_toward_a_goal_teaches_exactly_its_policy_even_with_goal_and_still_candidates():
    net, th = small(), TwoHot()
    torch.nn.init.zeros_(net.dead[-1].weight)
    torch.nn.init.zeros_(net.goal[-1].weight)
    with torch.no_grad():
        h = net(*seq(4))[:, -1]
        g = net.gemb(seq(1, seed=3)[0][:, 0])
        _, tgt, st = plan(net, th, h, n=64, k=3, goal=g, gen=torch.Generator().manual_seed(0))
        p = probs(net.pi(h))
    assert st["w_max"] < 0.02 and float((tgt - p).abs().max()) < 1e-5, (tgt - p).abs().max()


def test_hindsight_goals_teach_reach_only_inside_the_goals_own_life_and_body():
    torch.manual_seed(0)
    net, th = Net("S", ctx=16), TwoHot()
    n, T = 2, 41
    ring = Ring(n * 64, n)
    x, a, sc, f = seq(T, n)
    for t in range(T):
        ring.add(x[:, t].numpy(), a[:, t].numpy(), f[:, t].numpy(), np.ones(n, bool), np.zeros(n, bool), np.zeros(n, np.uint8), np.full(n, t // 20, np.int32), sc[:, t].numpy())
    ring.jd[:] = True
    bt = fetch(ring, np.zeros(n, int), np.arange(n), T - 1, "cpu", rng=np.random.default_rng(0))
    bt["goff"][:] = 39
    rows = {}
    for life, tag in ((1, None), (0, None), (7, None), (1, 5)):
        bt["glid"][:] = life
        bt["gtg"][:] = torch.arange(n) if tag is None else tag
        with torch.no_grad():
            rows[(life, tag)] = train_loss(net, th, bt, P=8, w={}, S=4, KD=4)[1]["goal_rows"]
    assert rows[(1, None)] == 19 / 32 and rows[(0, None)] == 12 / 32 and rows[(7, None)] == 0 and rows[(1, 5)] == 0, rows


def test_frontier_keeps_every_new_place_with_its_average_progress_and_terras_best_rated_moment():
    from couch.agent.one import Frontier
    fr = Frontier(cap=3)
    e, x = torch.eye(4), np.zeros((1, 15, 20, 64), np.int8)
    for k, prog in enumerate([1.0, 2.0, 0.5]):
        fr.see(e[[0]], x + k, np.array([prog]), np.array([0]), k)
    assert fr.n == 1 and abs(fr.prog[0] - (0.9 * (0.9 * 1.0 + 0.1 * 2.0) + 0.1 * 0.5)) < 1e-5 and fr.x[0, 0, 0, 0] == 0 and fr.visits[0] == 3
    fr.see(e[[0]], x + 7, np.array([6.0]), np.array([0]), 3, count=False)
    assert fr.x[0, 0, 0, 0] == 7 and fr.visits[0] == 3 and fr.rt[0] == 6.0
    fr.see(e[[0]], x + 9, np.array([4.0]), np.array([0]), 4, count=False)
    assert fr.x[0, 0, 0, 0] == 7 and fr.rt[0] == 6.0
    fr.see(e[[1]], x, np.array([0.0]), np.array([1]), 5)
    fr.see(e[[2]], x, np.array([-1.0]), np.array([0]), 6)
    fr.see(e[[3]], x, np.array([-2.0]), np.array([0]), 7)
    assert fr.n == 3 and fr.star[:3].max() == 1 and fr.x[0, 0, 0, 0] == 7


def test_frontier_choice_can_reach_every_moment_and_leans_to_the_furthest():
    from couch.agent.one import Frontier
    fr = Frontier(cap=64)
    fr.n = 50
    fr.prog[:50] = np.arange(50)
    rng = np.random.default_rng(0)
    picks = np.bincount([fr.pick(rng) for _ in range(20000)], minlength=50)
    assert (picks > 0).all() and picks.argmax() == 49, picks


def test_a_move_is_its_presses_held_presses_merge_and_a_gap_splits_two():
    from couch.agent.one import move_code, move_name
    a, z = [1, 0, 0], [0, 0, 1]
    assert move_name(move_of([a, a, [0, 0, 0], z, [0, 0, 0]])) == "A then Z"
    assert move_name(move_of([a, [0, 0, 0], a])) == "A then A" and move_name(move_of([a, a])) == "A"
    assert move_name(move_of([[1, 0, 1]])) == "A+Z" and move_of(np.zeros((10, 3))) == 0 and move_name(0) == "no press"
    assert move_of([a, z]) == move_code([1, 4]) == move_code([1 | 8, 4 | 16])


def test_every_timing_a_practice_move_is_tried_with_is_that_move_the_timings_differ_and_the_stick_holds_still_as_asked():
    from couch.agent.one import MOVE, move_code, move_still, schedules
    rng = np.random.default_rng(0)
    for steps in ([1, 4], [1, 1, 1], [4, 1], [2], [5]):
        for still in (False, True):
            c = move_code(steps, still)
            sc = schedules(c, 64, 10, rng, tail=3)
            assert sc.shape == (64, 10, MOVE + 1) and move_still(c) == still
            assert all(move_of(x[:, :MOVE]) == move_code(steps) for x in sc), steps
            assert len({x.tobytes() for x in sc}) > 4, steps
            for x in sc:
                pressed = np.flatnonzero(x[:, :MOVE].any(-1))
                tail = x[pressed[-1] + 1:pressed[-1] + 4, MOVE]
                assert tail.all() and (x[:pressed[-1] + 1, MOVE].all() if still else not x[pressed, MOVE].any())


def test_the_planner_keeps_forced_presses_and_still_steps_on_every_candidate_and_returns_its_pick():
    from couch.agent.one import MOVE, STILL, schedules, move_code
    net, th = small(), TwoHot()
    rng = np.random.default_rng(1)
    h = torch.randn(2, net.d)
    F = torch.as_tensor(np.concatenate([schedules(move_code([1, 4], True), 16, 10, rng), schedules(move_code([2]), 16, 10, rng)]))
    with torch.no_grad():
        pad, tgt, st = plan(net, th, h, n=16, k=10, force=F, pw=1.0, still=0.0)
    pick = st["pick"].numpy()
    for b in range(2):
        assert pad[b, 1:1 + MOVE].tolist() == F[b * 16 + pick[b], 0, :MOVE].tolist()
        if F[b * 16 + pick[b], 0, MOVE]:
            assert int(pad[b, 0]) == STILL
    assert torch.allclose(tgt[:, :25].sum(-1), torch.ones(2), atol=1e-4) and np.isfinite(st["gain"])


def test_a_wander_try_holds_its_stick_direction_on_every_candidate_and_leaves_the_buttons_to_the_policy():
    from couch.agent.one import EDGE, MOVE, WANDER, move_name
    net, th = small(), TwoHot()
    h = torch.randn(1, net.d)
    F = torch.zeros(16, 10, MOVE + 2, dtype=torch.uint8)
    F[..., MOVE + 1] = EDGE[3] + 1
    free = torch.ones(16, dtype=torch.bool)
    sticks, presses = set(), set()
    for s in range(24):
        with torch.no_grad():
            pad, _, _ = plan(net, th, h, n=16, k=10, force=F, pw=1.0, still=0.25, free=free, gen=torch.Generator().manual_seed(s))
        sticks.add(int(pad[0, 0]))
        presses.add(tuple(pad[0, 1:1 + MOVE].tolist()))
    assert sticks == {EDGE[3]} and len(presses) > 1 and len(EDGE) == 16 and 12 not in EDGE and move_name(WANDER) == "wander" and move_name(WANDER + 1 + EDGE[3]) == f"wander, stick {EDGE[3]}"


def test_the_policys_own_move_presses_what_the_policy_presses_while_other_moves_stay_forced():
    from couch.agent.one import MOVE, OWN, move_name
    net, th = small(), TwoHot()
    h = torch.randn(2, net.d)
    F = torch.ones(32, 10, MOVE + 1, dtype=torch.uint8)
    F[..., MOVE] = 0
    free = torch.zeros(32, dtype=torch.bool)
    free[16:] = True
    got = []
    for s in range(24):
        with torch.no_grad():
            pad, _, _ = plan(net, th, h, n=16, k=10, force=F, pw=1.0, still=0.0, free=free, gen=torch.Generator().manual_seed(s))
        got.append(pad[:, 1:1 + MOVE].tolist())
    assert all(x[0] == [1, 1, 1] for x in got) and any(x[1] != [1, 1, 1] for x in got) and move_name(OWN) == "own"


def test_practice_picks_the_move_its_act_values_rate_higher_and_follows_the_advice_while_they_are_flat():
    from couch.agent.one import NQ, pick_move, q_index
    rng = np.random.default_rng(0)
    prior = {1: 0.7, 4: 0.1, 5: 0.1, 33: 0.1}
    q = np.zeros(NQ)
    flat = [pick_move(prior, q, rng, mix=0.5) for _ in range(2000)]
    q[q_index(5)] = 1.0
    keen = [pick_move(prior, q, rng, mix=0.3) for _ in range(2000)]
    assert abs(flat.count(1) / 2000 - (0.5 * 0.25 + 0.5 * 0.7)) < 0.04 and keen.count(5) / 2000 > 0.65 and keen.count(1) / 2000 < 0.3, (flat.count(1), keen.count(5))


def test_a_pay_that_reaches_the_rows_of_a_try_after_it_ended_counts_for_its_move():
    from couch.agent.one import Frontier
    fr = Frontier(cap=4)
    fr.n = 1
    ring = Ring(64 * 2, 2)
    for _ in range(40):
        ring.add(np.zeros((2, 15, 20, 64), np.int8), np.zeros((2, 8), np.uint8), np.zeros(2, bool), np.ones(2, bool), np.zeros(2, bool), np.zeros(2, np.uint8),
                 np.zeros(2, np.int32), np.zeros((2, NSC), np.float16))
    fr.record(0, 1, 0, 10, 15, 0.0, 0)
    fr.record(0, 2, 0, 20, 25, 0.0, 0)
    rng = np.random.default_rng(0)
    assert fr.outcomes(ring, 0, 1) == [0.0]
    ring.reward(16, 0, 2.0)
    assert fr.outcomes(ring, 0, 1) == [2.0] and fr.outcomes(ring, 0, 2) == [0.0]


def test_a_spot_taken_over_by_a_new_place_forgets_its_tries_and_its_advice():
    from couch.agent.one import Frontier
    fr = Frontier(cap=2)
    e, x = torch.eye(3), np.zeros((1, 15, 20, 64), np.int8)
    fr.see(e[[0]], x, np.array([5.0]), np.array([0]), 0)
    fr.see(e[[1]], x, np.array([1.0]), np.array([0]), 1)
    low = int(np.argmin(fr.prog[:2]))
    assert fr.record(low, 1, 0, 0, 3, 0.5, fr.born[low])
    fr.advise(low, [1])
    old = int(fr.born[low])
    fr.see(e[[2]], x, np.array([3.0]), np.array([0]), 9)
    assert int(fr.born[low]) == 9 and (low, 1) not in fr.att and low not in fr.moves
    assert not fr.record(low, 1, 0, 0, 3, 0.5, old)


def test_terra_advice_and_tries_at_a_spot_survive_save_and_load_and_show_in_its_notebook(tmp_path):
    from couch.agent.one import Frontier, move_code
    fr = Frontier(cap=4)
    fr.see(torch.eye(2)[[0]], np.zeros((1, 15, 20, 64), np.int8), np.array([1.0]), np.array([0]), 0)
    az = move_code([1, 4])
    fr.advise(0, [az])
    fr.record(0, az, 0, 0, 3, 0.4, 0)
    fr.save(tmp_path / "f.npz")
    g = Frontier(cap=4)
    g.load(tmp_path / "f.npz")
    ring = Ring(64 * 2, 2)
    assert g.moves == {0: [az]} and g.att[(0, az)][0] == 1 and "A then Z: 1 tries, best pay +0.40" in g.note(0, ring)
    live = Ring(64 * 2, 2)
    for _ in range(40):
        live.add(np.zeros((2, 15, 20, 64), np.int8), np.zeros((2, 8), np.uint8), np.zeros(2, bool), np.ones(2, bool), np.zeros(2, bool), np.zeros(2, np.uint8),
                 np.zeros(2, np.int32), np.zeros((2, NSC), np.float16))
    fr.record(0, az, 0, 5, 8, 0.0, 0)
    live.reward(9, 0, 3.0)
    fr.save(tmp_path / "f2.npz", live)
    g.load(tmp_path / "f2.npz")
    later = Ring(64 * 2, 2)
    for _ in range(40):
        later.add(np.zeros((2, 15, 20, 64), np.int8), np.zeros((2, 8), np.uint8), np.zeros(2, bool), np.ones(2, bool), np.zeros(2, bool), np.zeros(2, np.uint8),
                  np.zeros(2, np.int32), np.zeros((2, NSC), np.float16))
    later.reward(6, 0, 50.0)
    assert sorted(g.outcomes(later, 0, az)) == [0.0, 3.0]


def test_a_try_is_filed_under_the_remembered_spot_nearest_to_where_it_starts():
    from couch.agent.one import Frontier
    fr = Frontier(cap=4)
    e = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)
    for k in range(3):
        fr.see(e[[k]], np.zeros((1, 15, 20, 64), np.int8), np.array([float(k)]), np.array([0]), k)
    q = torch.nn.functional.normalize(e[[2, 0]] + 0.05 * torch.randn(2, 8), dim=-1)
    assert fr.n == 3 and fr.nearest(q).tolist() == [2, 0]


def test_a_spot_without_advice_borrows_the_advice_of_the_nearest_advised_spot_in_its_travel_area_only():
    from couch.agent.one import Frontier
    fr = Frontier(cap=4)
    e = torch.nn.functional.normalize(torch.tensor([[1.0, 0, 0], [0.9, 0.44, 0], [0, 0, 1.0]]), dim=-1)
    for k in range(3):
        fr.see(e[[k]], np.zeros((1, 15, 20, 64), np.int8), np.array([float(k)]), np.array([0]), k)
    fr.wide = 0.8
    fr.advise(0, [5])
    assert fr.n == 3 and fr.advice(0, e[0]) == [5] and fr.advice(1, e[1]) == [5] and fr.advice(2, e[2]) == []


def test_the_move_prior_keeps_every_one_press_move_possible_with_the_stick_still_or_not_and_leans_to_terra():
    from couch.agent.one import BASIC, OWN, STILLBIT, TEMPO, move_code, move_prior
    az = move_code([1, 4])
    pr = move_prior([az])
    assert all(pr.get(c, 0) > 0 and pr.get(c | STILLBIT, 0) > 0 for c in BASIC) and abs(sum(pr.values()) - 1) < 1e-9
    assert 0.05 < pr[OWN] < 0.15 and move_prior([])[OWN] > 0.5
    assert sum(pr[v] for v in (az, az | STILLBIT, az | TEMPO, az | STILLBIT | TEMPO)) > 0.4 and pr[az | STILLBIT | TEMPO] > 0.08
    told = move_prior([move_code([1, 4], True)])
    assert told[az | STILLBIT] + told[az | STILLBIT | TEMPO] > 0.4 and told.get(az, 0) < 0.05 and told.get(az | TEMPO, 0) < 0.05
    from couch.agent.one import NQ, WANDER, pick_move, q_index
    walk = move_prior([az], wander=True)
    assert WANDER not in pr and abs(walk[WANDER] - sum(walk[c] for c in BASIC)) < 1e-9 and abs(sum(walk.values()) - 1) < 1e-9 and all(walk[c] < pr[c] for c in pr)
    assert q_index(WANDER) == q_index(WANDER + 7) == q_index(OWN) == NQ - 1 and q_index(5) == 5
    rng, q = np.random.default_rng(0), np.zeros(NQ + 1)
    picks = [pick_move(walk, q, rng) for _ in range(4000)]
    assert 0.05 < np.mean([c == WANDER for c in picks]) < 0.2 and not any(pick_move(pr, q, rng) == WANDER for _ in range(500))


def test_a_quick_move_presses_each_step_one_chunk_after_the_last_and_only_moves_of_several_steps_have_a_tempo():
    from couch.agent.one import STILLBIT, TEMPO, move_code, move_name, move_quick, schedules
    az = move_code([1, 4], True) | TEMPO
    s = schedules(az, 64, 10, np.random.default_rng(0))
    for r in range(64):
        a, z = np.flatnonzero(s[r, :, 0]), np.flatnonzero(s[r, :, 2])
        assert len(a) == 1 and len(z) == 1 and a[0] == 0 and z[0] == 1 and s[r, a[0], 3] == 1
    slow = schedules(az & ~TEMPO, 256, 10, np.random.default_rng(0))
    gaps = {int(np.flatnonzero(slow[r, :, 2])[0] - np.flatnonzero(slow[r, :, 0])[0]) for r in range(256)}
    assert gaps == {1, 2, 3, 4}
    assert move_name(az) == "A then Z, stick still, quick" and not move_quick(move_code([1]) | TEMPO) and move_name(move_code([1]) | TEMPO | STILLBIT) == "A, stick still"


def test_terra_buttons_parse_chords_and_moves_of_several_steps():
    one = drv()
    names = one.BUTTONS[:7]
    m = {n: 1 << j for j, n in enumerate(names)}
    got = one.combo_masks(["A then Z", "A+Z", "B", "A then Q", "a, z"], names)
    assert got == sorted({(m["A"], m["Z"]), (m["A"] | m["Z"],), (m["B"],)}), got


def test_a_life_terra_cannot_answer_still_trains_with_the_pay_it_has(tmp_path):
    import json
    from concurrent.futures import Future
    from types import SimpleNamespace
    one = drv()
    n = 2
    ring, _ = blank_ring(n, 420, cap=n * 600)
    ring.reward(100, 0, 0.1, counter=True)
    lives = one.Lives(tmp_path, n)
    (tmp_path / "rubrics").mkdir()
    json.dump({"stars": [{"star": "a star", "milestones": [{"name": "walk", "looks": "a field"}]}]}, open(tmp_path / "rubrics" / "stars0.json", "w"))

    class S2:
        def ask(self, text, imgs, schema=None, key=None, scale=1):
            f = Future()
            f.set_result(None)
            return f

    a = SimpleNamespace(seed=0, bar_need=1, bar_from="", judge_keep=1500.0, min_life=2.0, judge_review=4, judge_frames=24, judge_zoom=2, zoom_before=15.0, zoom_after=5.0,
                        event_pay=1.0, events_max=4, judge_every=0.0)
    th = one.Thinker(a, tmp_path, ring, lives, S2(), "a game", lambda i: 0)
    th.tbar.hist = [30.0]
    frames = np.zeros((n, 48, 64, 3), np.uint8)
    for t in range(400):
        th.tick(t, frames)
        if t == 300:
            lives.end(0, t, "death")
    th.t_next = 0.0
    for t in range(400, 404):
        th.tick(t, frames)
        th.step(t, 0)
    assert ring.jd[:300, 0].all() and not ring.jd[:, 1].any() and abs(float(ring.r[100, 0]) - 0.1) < 1e-6


def test_surgery_reads_the_value_even_when_one_batch_holds_no_pay(tmp_path, monkeypatch):
    drv()
    import one_surgery as su
    ring, _ = blank_ring(1, 900)
    ring.f[300, 0] = True
    ring.jd[:] = True
    for t in range(600, 900, 37):
        ring.reward(t, 0, 0.3)
    ring.save(tmp_path / "learner_replay.npz")
    saved = su.Saved(tmp_path / "learner_replay.npz")
    torch.manual_seed(0)
    net, th = Net("S", ctx=16).eval(), TwoHot()
    torch.nn.init.normal_(net.v[-1].weight, std=0.1)
    starts = iter([0, 400] * 4)
    monkeypatch.setattr(su, "windows_at", lambda ring, rng, B, T, bodies=None, margin=64: (np.full(B, next(starts)), np.zeros(B, int)))
    hd = su.heads(net, th, saved, np.random.default_rng(0), "cpu", 16, 64, 2)
    assert hd["value_corr"] is not None and np.isfinite(hd["value_corr"]), hd["value_corr"]


def test_frontier_refresh_reads_only_the_moments_it_holds():
    from couch.agent.one import Frontier
    fr = Frontier(cap=600)
    fr.n = 441
    fr.refresh(small(), "cpu")
    assert fr.e.shape[0] == 600 and torch.allclose(fr.e[:441].norm(dim=-1), torch.ones(441)) and float(fr.e[441:].abs().sum()) == 0 and not fr.ready


def test_a_life_terra_rates_flat_still_anchors_the_progress_sense_to_its_scale():
    torch.manual_seed(0)
    net, th = Net("S", ctx=16), TwoHot()
    n, T = 2, 41
    ring = Ring(n * 64, n)
    x, a, sc, f = seq(T, n)
    for t in range(T):
        row = ring.add(x[:, t].numpy(), a[:, t].numpy(), f[:, t].numpy(), np.ones(n, bool), np.zeros(n, bool), np.zeros(n, np.uint8), np.zeros(n, np.int32), sc[:, t].numpy())
        ring.rt[row % ring.c] = np.float16(50.0)
    ring.jd[:] = True
    bt = fetch(ring, np.zeros(n, int), np.arange(n), T - 1, "cpu", rng=np.random.default_rng(0))
    with torch.no_grad():
        st = train_loss(net, th, bt, P=8, w={}, S=4, KD=4)[1]
    assert st["prog"] > 1.0, st["prog"]


def test_the_frontier_forgets_old_failed_returns_and_terra_rated_frames_do_not_count_as_visits():
    from couch.agent.one import Frontier
    fr = Frontier(cap=4)
    fr.see(torch.eye(2)[[0]], np.zeros((1, 15, 20, 64), np.int8), np.array([1.0]), np.array([0]), 0)
    fr.see(torch.eye(2)[[0]], np.zeros((1, 15, 20, 64), np.int8), np.array([9.0]), np.array([0]), 1, count=False)
    assert fr.visits[0] == 1 and fr.prog[0] == 5.0 and fr.rt[0] == 9.0
    for _ in range(16):
        fr.tried(0)
    assert fr.tries[0] == 16
    fr.hits[0] = 4
    fr.tried(0)
    assert fr.tries[0] == 9 and fr.hits[0] == 2


def test_a_fresh_world_model_predicts_no_change_and_once_trained_every_block_hears_the_presses():
    from couch.agent.one import Dyn
    torch.manual_seed(0)
    dyn = Dyn(16, 32)
    h = torch.randn(4, 16)
    a0, a1 = torch.zeros(4, CHUNK, NA), torch.zeros(4, CHUNK, NA)
    a1[:, :, 25] = 1.0
    assert torch.equal(dyn(h, a0), h) and torch.equal(dyn(h, a1), h)
    for o in dyn.outs:
        torch.nn.init.normal_(o.weight, std=0.1)
    for k in range(len(dyn.outs)):
        one_block = Dyn(16, 32)
        one_block.load_state_dict(dyn.state_dict())
        for j, o in enumerate(one_block.outs):
            if j != k:
                torch.nn.init.zeros_(o.weight)
                torch.nn.init.zeros_(o.bias)
        assert float((one_block(h, a1) - one_block(h, a0)).abs().max()) > 1e-4, k


def test_the_progress_sense_learns_on_imagined_states_only_from_ratings_and_the_policy_not_at_all():
    torch.manual_seed(0)
    net, th = learned_dynamics(Net("S", ctx=16)), TwoHot()
    ring, _ = blank_ring(2, 121, cap=2 * 128)
    ring.jd[:] = True
    grads = []
    for rated in (False, True):
        if rated:
            ring.rt[:121] = np.float16(40.0)
        bt = fetch(ring, np.zeros(2, int), np.arange(2), 120, "cpu", rng=np.random.default_rng(0))
        assert torch.isfinite(bt["rt"].float()).any() == rated and float(bt["pp"].float().sum()) == 0.0
        net.zero_grad()
        train_loss(net, th, bt, P=8, w=only("imag"), S=8, KD=4, gen=torch.Generator().manual_seed(1))[0].backward()
        grads.append([sum(float(p.grad.abs().sum()) for p in part.parameters() if p.grad is not None) for part in (net.prog, net.pi)])
    assert grads[0][0] == 0.0 and grads[1][0] > 0 and grads[0][1] == 0.0 and grads[1][1] == 0.0, grads


def test_the_planner_can_hold_the_stick_still_and_reads_the_worse_of_its_two_world_models():
    from couch.agent.one import STILL
    net, th = learned_dynamics(small()), TwoHot()
    with torch.no_grad():
        h = net(*seq(4))[:, -1]
        pad, _, st = plan(net, th, h, n=64, k=3, gen=torch.Generator().manual_seed(0), path=True)
        assert st["unc"] == 0.0 and st["path"].shape == (2, 3, net.d)
        p1, _, _ = plan(net, th, h, n=16, k=3, still=1.0, gen=torch.Generator().manual_seed(0))
        assert (p1[:, 0] == STILL).all()
        for o in net.dyn2.outs:
            torch.nn.init.normal_(o.weight, std=0.05)
        _, _, st2 = plan(net, th, h, n=64, k=3, gen=torch.Generator().manual_seed(0))
    assert st2["unc"] > 0.0


def test_the_heads_that_only_read_imagined_states_do_not_pull_the_world_model():
    torch.manual_seed(0)
    net, th = learned_dynamics(Net("S", ctx=16)), TwoHot()
    ring, _ = blank_ring(2, 121, cap=2 * 128)
    ring.jd[:] = True
    ring.pl[:] = 3
    ring.ev[:] = 0
    ring.hurt(60, 0, 2)
    bt = fetch(ring, np.zeros(2, int), np.arange(2), 120, "cpu", rng=np.random.default_rng(0))
    w = {t: 0.0 for t in TERMS}
    w["imag"] = 1.0
    net.zero_grad()
    for m in (net.v, net.rew, net.dead, net.sense, net.goal):
        torch.nn.init.zeros_(m[-1].weight)
    train_loss(net, th, bt, P=8, w=w, S=8, KD=4, gen=torch.Generator().manual_seed(1))[0].backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0.0 for p in net.dyn.parameters())
    assert sum(float(p.grad.abs().sum()) for m in (net.prog, net.place, net.ev, net.pain) for p in m.parameters() if p.grad is not None) > 0


def test_practice_scores_a_move_by_the_pay_its_own_rows_got_against_the_spots_baseline():
    from couch.agent.one import Frontier
    fr = Frontier(cap=4)
    fr.n = 1
    ring = Ring(64 * 2, 2)
    for _ in range(60):
        ring.add(np.zeros((2, 15, 20, 64), np.int8), np.zeros((2, 8), np.uint8), np.zeros(2, bool), np.ones(2, bool), np.zeros(2, bool), np.zeros(2, np.uint8),
                 np.zeros(2, np.int32), np.zeros((2, NSC), np.float16))
    fr.record(0, 0, 0, 10, 14, 0.0, 0)
    fr.record(0, 1, 0, 30, 34, 0.0, 0)
    ring.reward(32, 0, 0.5)
    assert fr.outcomes(ring, 0, 0) == [0.0] and fr.outcomes(ring, 0, 1) == [0.5] and abs(fr.baseline(ring, 0) - 0.25) < 1e-9


def test_a_body_arrives_only_at_its_goal_never_by_a_coarse_place_name_alone():
    one = drv()
    goal, anchor = np.array([3, 3, 3, 3, -1, 3]), np.zeros(6, bool)
    cos, c1, c3 = np.array([0.99, 0.5, 0.5, 0.85, 0.99, 0.3]), np.array([0.0, 0.9, 0.0, 0.0, 0.9, 0.0]), np.array([0.0, 0.9, 0.0, 0.0, 0.9, 0.0])
    pm = np.array([False, False, False, True, False, True])
    arrive, near = one.arrived(goal, anchor, cos, c1, c3, pm, fine=0.97, wide=0.8)
    assert arrive.tolist() == [True, True, False, True, False, False] and near.tolist() == [True, True, False, True, False, False]
    anchor = np.array([True, True, True, False, False, True])
    _, near = one.arrived(goal, anchor, np.array([0.5, 0.85, 0.5, 0.5, 0.5, 0.3]), np.zeros(6), np.array([0.0, 0.0, 0.6, 0.0, 0.0, 0.0]), pm, 0.97, 0.8)
    assert near.tolist() == [False, True, True, False, False, False]


def test_terra_ratings_spread_over_the_rows_between_them_inside_one_lit_stretch_of_one_life():
    from couch.agent.one import spread
    lit = np.ones(200, bool)
    lit[150:160] = False
    key = np.zeros(200, np.int64)
    key[170:] = 1
    pos, val = spread([10, 40, 100, 140, 165, 180], [10.0, 16.0, 40.0, 41.0, 50.0, 60.0], lit, key, gap=60, near=5, jump=12.0)
    got = dict(zip(pos.tolist(), val.tolist()))
    assert abs(got[25] - 13.0) < 1e-4 and abs(got[120] - 40.5) < 1e-4 and abs(got[145] - 42.8) < 1e-4
    assert got[45] == 16.0 and 46 not in got and got[95] == 40.0 and 94 not in got
    assert not any(150 <= p < 160 for p in got) and got[169] == 50.0 and 170 not in got and 174 not in got and got[175] == 60.0 and got[185] == 60.0 and 186 not in got
    assert got[5] == 10.0 and 4 not in got and not {10, 40, 100, 140, 165, 180} & set(got)


def test_a_resumed_replay_spreads_its_old_ratings_the_same_way_and_never_across_lives():
    from couch.agent.one import densify
    ring, _ = blank_ring(2, 120)
    ring.lid[60:, 0] = 1
    ring.rt[10, 0], ring.rt[30, 0], ring.rt[70, 0] = 20.0, 26.0, 50.0
    assert densify(ring) > 50
    rt = ring.rt[:, 0].astype(np.float32)
    assert abs(rt[20] - 23.0) < 0.05 and rt[50] == 26.0 and np.isnan(rt[51:60]).all() and rt[60] == 50.0 and rt[95] == 50.0 and np.isnan(rt[96])
    assert rt[0] == 20.0 and np.isnan(ring.rt[:, 1].astype(np.float32)).all()


def test_terras_picked_moments_become_the_goals_of_their_milestone_and_survive_save_and_load(tmp_path):
    from couch.agent.one import Frontier
    fr = Frontier(cap=16)
    e, x = torch.eye(8), np.zeros((1, 15, 20, 64), np.int8)
    for k in range(4):
        fr.see(e[[k]], x, np.array([float(k)]), np.array([0]), k)
    fr.mile[1] = 0
    j = fr.pin(e[5], x[0], 8.8, 0, 10, w=1.0, mile=0)
    assert j == 4 and fr.tgw[4] == 1.0 and fr.mile[4] == 0 and abs(fr.prog[4] - 8.8) < 1e-5
    assert fr.pin(e[5], x[0], 9.0, 0, 11, w=0.5, mile=0) == 4 and fr.tgw[4] == 1.0 and fr.n == 5
    rng = np.random.default_rng(0)
    assert {fr.pick(rng, mile=0, share=1.0) for _ in range(100)} == {4}
    assert len({fr.pick(rng, mile=0, share=0.0) for _ in range(300)}) > 2
    fr.save(tmp_path / "f.npz")
    g = Frontier(cap=16)
    g.load(tmp_path / "f.npz")
    assert g.tgw[4] == 1.0 and g.mile[4] == 0 and g.mile[1] == 0
    z = dict(np.load(tmp_path / "f.npz"))
    z.pop("tgw")
    np.savez(tmp_path / "old.npz", **z)
    old = Frontier(cap=16)
    old.load(tmp_path / "old.npz")
    assert (old.mile[:old.n] == -1).all() and (old.tgw == 0).all()


def test_terra_files_its_advice_where_it_points_with_the_stick_still_and_names_the_milestone(tmp_path):
    import json
    from concurrent.futures import Future
    from types import SimpleNamespace
    from couch.agent.one import move_code
    one = drv()
    n = 2
    ring, _ = blank_ring(n, 420, cap=n * 600)
    lives = one.Lives(tmp_path, n)
    (tmp_path / "rubrics").mkdir()
    json.dump({"stars": [{"star": "a star", "milestones": [{"name": "walk", "looks": "a field"}]}]}, open(tmp_path / "rubrics" / "stars0.json", "w"))

    class S2:
        def ask(self, text, imgs, schema=None, key=None, scale=1):
            f = Future()
            frames = [{"n": k + 1, "place": "beside the stake", "progress": 40.0 + k} for k in range(96)]
            f.set_result({"frames": frames, "buttons": ["A then Z"], "events": [], "star": "A", "milestone": "First stake pound", "at": [5, 6], "still": True, "place": 1})
            return f

    a = SimpleNamespace(seed=0, bar_need=1, bar_from="", judge_keep=1500.0, min_life=2.0, judge_review=4, judge_frames=24, judge_zoom=0, zoom_before=15.0, zoom_after=5.0,
                        event_pay=1.0, events_max=4, judge_every=0.0)
    places = one.Places(tmp_path)
    places.canon = ["castle grounds", "chain chomp enclosure", "barred gate"]
    th = one.Thinker(a, tmp_path, ring, lives, S2(), "a game", lambda i: 0, places)
    th.tbar.hist = [30.0]
    frames = np.zeros((n, 48, 64, 3), np.uint8)
    for t in range(400):
        th.tick(t, frames)
        if t == 300:
            lives.end(0, t, "death")
    th.t_next = 0.0
    for t in range(400, 404):
        th.tick(t, frames)
        th.step(t, 0)
    row = next(json.loads(x) for x in open(tmp_path / "judge.jsonl") if json.loads(x)["kind"] == "review")
    i, life, rows_at, codes, mile = th.advice[0]
    assert rows_at == [row["tk"][4], row["tk"][5]] and codes == [move_code([1, 4], True)] and mile == 0 and th.cur_mile == 0
    assert th.miles == {("a star", "first stake pound"): 0} and "beside the stake" in places.pending and len(places.pending["beside the stake"]) >= 8
    assert row.get("place", 1) == 1


def test_terra_place_names_become_place_labels_of_the_rows_through_its_own_canonical_places(tmp_path):
    import json
    one = drv()
    ring, _ = blank_ring(1, 60)
    pl = one.Places(tmp_path)
    assert pl.add(0, 10, "Beside the Chain Chomp!", ring) == -1 and pl.add(0, 11, "beside the chain chomp", ring) == -1 and int(ring.pl[10, 0]) == -1
    assert pl.apply({"canon": ["the chain chomp's stake"], "map": [{"name": "beside the chain chomp", "index": 0}]}, ring) == 1
    assert int(ring.pl[10, 0]) == 0 and int(ring.pl[11, 0]) == 0 and pl.add(0, 20, "Beside the chain chomp", ring) == 0 and int(ring.pl[20, 0]) == 0
    assert json.load(open(tmp_path / "places.json"))["canon"] == ["the chain chomp's stake"]
    assert pl.apply({"canon": ["something else"], "map": [{"name": "x", "index": 0}]}, ring) == 1 and pl.canon == ["the chain chomp's stake"]


def test_the_event_head_and_terra_never_pay_one_moment_twice(tmp_path):
    from types import SimpleNamespace
    one = drv()
    ring, _ = blank_ring(1, 120)
    lives = one.Lives(tmp_path, 1)
    a = SimpleNamespace(seed=0, bar_need=1, bar_from="", judge_keep=1500.0, min_life=2.0, judge_review=4, judge_frames=24, judge_zoom=0, zoom_before=15.0, zoom_after=5.0,
                        event_pay=1.0, events_max=4, judge_every=0.0)
    th = one.Thinker(a, tmp_path, ring, lives, None, "a game", lambda i: 0)
    th.paid_rows[(0, 0)] = {50: 1.0}
    p = {"ticks": list(range(0, 120, 3)), "row_off": 0, "life": 0}
    paid, named = th.events(0, p, {"events": [{"n": 17, "what": "x"}, {"n": 30, "what": "y"}]}, 2)
    assert named == [48, 87] and paid == [87] and float(ring.r[48, 0]) == 0.0 and float(ring.r[87, 0]) == 1.0 and int(ring.ev[48, 0]) == 1
    paid2, _ = th.events(0, p, {"events": [{"n": 30, "what": "y"}]}, 2)
    assert paid2 == [] and float(ring.r[87, 0]) == 1.0


def test_a_non_finite_loss_never_reaches_the_weights():
    one = drv()
    net = torch.nn.Linear(3, 1)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    w0 = net.weight.detach().clone()
    assert one.finite_step(net, opt, net(torch.ones(1, 3)).sum() * float("nan")) is None and torch.equal(net.weight, w0)
    assert one.finite_step(net, opt, net(torch.ones(1, 3)).sum()) is not None and not torch.equal(net.weight, w0)


def test_frontier_layers_keep_star_holders_apart_and_milestone_spots_get_their_share_of_goals():
    from couch.agent.one import Frontier
    fr = Frontier(cap=8)
    e, x = torch.eye(8), np.zeros((1, 15, 20, 64), np.int8)
    for k in range(4):
        fr.see(e[[k]], x, np.array([float(k)]), np.array([0]), k, layer=0)
    fr.see(e[[0]], x, np.array([9.0]), np.array([1]), 5, layer=1)
    assert fr.n == 5 and fr.lay[:5].tolist() == [0, 0, 0, 0, 1] and fr.prog[0] < 1.0
    rng = np.random.default_rng(0)
    assert {fr.pick(rng, layer=1) for _ in range(50)} == {4} and 4 not in {fr.pick(rng, layer=0) for _ in range(200)}
    fr.mile[1] = 3
    assert {fr.pick(rng, mile=3, share=1.0, layer=0) for _ in range(50)} == {1}
    assert fr.nearest(e[[0]], layer=[1]).tolist() == [4]


def test_a_spot_whose_tries_never_pay_loses_goals_to_one_whose_tries_do():
    from couch.agent.one import Frontier
    fr = Frontier(cap=128)
    fr.n = 100
    fr.prog[:100] = np.arange(100)
    for _ in range(200):
        fr.record(99, 1, 0, -10 ** 12, -10 ** 12, 0.0, 0)
    for _ in range(10):
        fr.record(98, 1, 0, -10 ** 12, -10 ** 12, 0.5, 0)
    s = fr.score()
    assert s[98] > 3 * s[99], (s[98], s[99])


def test_milestone_goals_go_to_the_furthest_terra_named_step_this_body_can_reach():
    from couch.agent.one import Frontier
    fr = Frontier(cap=8)
    fr.n = 4
    fr.prog[:4] = [1.0, 2.0, 7.0, 8.0]
    fr.mile[:4] = [1, -1, 0, -1]
    rng = np.random.default_rng(0)
    far = np.bincount([fr.pick(rng, mile="any", share=1.0) for _ in range(400)], minlength=4)
    assert far[1] == far[3] == 0 and far[2] > 0.9 * 400, far
    near_castle = np.array([1.0, 1.0, 1e-3, 1e-3])
    near = np.bincount([fr.pick(rng, w=near_castle, mile="any", share=1.0) for _ in range(400)], minlength=4)
    assert near[1] == near[3] == 0 and near[0] > 0.7 * 400, near
    assert {fr.pick(rng, mile=None, share=1.0) for _ in range(400)} == {0, 1, 2, 3}
    fr.pl[:4] = [5, 9, -1, 9]
    named = np.bincount([fr.pick(rng, mile="any", share=1.0, places={9}) for _ in range(400)], minlength=4)
    assert named[3] > named[1] > 0 and named[3] + named[1] + named[0] + named[2] == 400 and named[3] > named[2]
    e, x = torch.eye(4), np.zeros((1, 15, 20, 64), np.int8)
    seen = Frontier(cap=4)
    seen.see(e[[0]], x, np.array([1.0]), np.array([0]), 0, place=np.array([7]))
    seen.see(e[[0]], x, np.array([1.0]), np.array([0]), 1, place=np.array([8]))
    assert int(seen.pl[0]) == 8


def test_a_goal_is_the_best_next_step_from_here_not_the_highest_spot_out_of_reach(tmp_path):
    from couch.agent.one import Frontier
    fr = Frontier(cap=8)
    fr.n = 4
    fr.prog[:4] = [0.6, 7.0, 7.6, 3.5]
    reach = np.array([0.6, 0.002, 0.002, 0.05])
    rng = np.random.default_rng(0)
    on_grounds = np.bincount([fr.pick(rng, fr.gains(0.05, reach), rank=False) for _ in range(400)], minlength=4)
    assert on_grounds[0] > on_grounds[1] + on_grounds[2] and on_grounds[0] > 0.5 * 400, on_grounds
    at_gate = np.bincount([fr.pick(rng, fr.gains(7.0, np.array([0.001, 0.6, 0.6, 0.01])), rank=False) for _ in range(400)], minlength=4)
    assert at_gate[2] > 3 * at_gate[1] and at_gate[2] > 0.6 * 400, at_gate
    fr.mplaces = [41, 13]
    fr.e = torch.zeros(8, 4)
    fr.save(tmp_path / "f.npz")
    g = Frontier(cap=8)
    g.load(tmp_path / "f.npz")
    assert g.mplaces == [41, 13]


def test_imagined_progress_that_falls_costs_the_planner_more_than_standing_level():
    from couch.agent.one import BINS, STICK

    class Line:
        def __init__(self):
            self.d = 4

        def act(self, h, e):
            return self.pi(h)

        def pi(self, h):
            lg = torch.full((h.shape[0], NA), -30.0)
            lg[:, [0, 12, 24]] = 0.0
            return lg

        def dyn(self, h, ach):
            s = ach[:, 0, :STICK].argmax(-1)
            out = h.clone()
            out[:, 0] += (s == 0).float() - (s == 24).float()
            return out

        dyn2 = dyn

        def prog(self, h):
            return h[:, :1]

        def rew(self, h):
            return torch.zeros(h.shape[0], BINS)

        def dead(self, h):
            return torch.full((h.shape[0], 1), -30.0)

        def pain(self, h):
            return torch.zeros(h.shape[0], 1)

        def values(self, h, th):
            return torch.zeros(h.shape[0], 2)

    th = TwoHot()
    with torch.no_grad():
        _, tgt, _ = plan(Line(), th, torch.zeros(1, 4), n=96, k=3, pw=1.0, still=0.0, m=0.5, gen=torch.Generator().manual_seed(0))
    assert float(tgt[0, 0]) > float(tgt[0, 12]) > float(tgt[0, 24]) * 1.5, tgt[0, [0, 12, 24]]


def test_saves_land_whole_or_not_at_all(tmp_path):
    one = drv()
    ring, _ = blank_ring(1, 40)
    one.atomic(ring.save, tmp_path / "r.npz")
    assert (tmp_path / "r.npz").exists() and not list(tmp_path.glob("*.tmp.npz"))

    def broken(p):
        raise OSError("disk full")
    try:
        one.atomic(broken, tmp_path / "r.npz")
    except OSError:
        pass
    assert int(np.load(tmp_path / "r.npz")["t"]) == 40


def test_the_current_milestone_is_the_one_the_furthest_lives_work_on_not_the_most_common(tmp_path):
    from types import SimpleNamespace
    one = drv()
    ring, _ = blank_ring(1, 20)
    th = one.Thinker(SimpleNamespace(seed=0, bar_need=1, bar_from="", judge_keep=1500.0), tmp_path, ring, one.Lives(tmp_path, 1), None, "a game", lambda i: 0)
    for _ in range(7):
        th.milestone("Summit", "Enter the castle", 5.0)
    for _ in range(3):
        th.milestone("Gate", "First stake pound", 40.0)
    assert th.cur_mile == th.miles[("gate", "first stake pound")]
    for _ in range(24):
        th.milestone("Summit", "Enter the castle", 5.0)
    assert th.cur_mile == th.miles[("summit", "enter the castle")]


def test_each_body_heads_for_the_next_step_terra_picked_and_terras_picks_keep_their_level():
    from couch.agent.one import Frontier
    fr = Frontier(cap=16)
    e, x = torch.eye(8), np.zeros((1, 15, 20, 64), np.int8)
    for k in range(3):
        fr.see(e[[k]], x, np.array([float(k)]), np.array([0]), k)
    door = fr.pin(e[5], x[0], 1.5, 0, 10, w=1.0, mile=1)
    stake = fr.pin(e[6], x[0], 10.0, 0, 11, w=1.0, mile=0)
    rng = np.random.default_rng(0)
    on_grounds = np.bincount([fr.pick(rng, fr.gains(0.3, np.r_[np.full(3, 0.5), 1.0, 0.01]), mile=0, share=1.0, rank=False) for _ in range(400)], minlength=5)
    in_course = np.bincount([fr.pick(rng, fr.gains(7.5, np.r_[np.full(3, 0.5), 0.001, 1.0]), mile=0, share=1.0, rank=False) for _ in range(400)], minlength=5)
    assert on_grounds[door] > 0.85 * 400 and in_course[stake] > 0.95 * 400, (on_grounds, in_course)
    fr.see(e[[6]], x, np.array([3.0]), np.array([0]), 12)
    fr.see(e[[6]], x + 1, np.array([30.0]), np.array([0]), 13, count=False)
    assert abs(fr.prog[stake] - 10.0) < 1e-5 and fr.visits[stake] == 1 and (fr.x[stake] == 0).all()


def test_a_review_of_a_life_that_practised_at_terras_spot_looks_closely_at_the_practice():
    one = drv()
    ks = list(range(0, 3000, 3))
    kk = one.Thinker.frames_for(ks, 64, [2400, 2700])
    near = [k for k in kk if 2400 <= k <= 2430 or 2700 <= k <= 2730]
    assert len(kk) >= 56 and len(near) >= 20 and min(kk) == 0 and max(kk) == 2997
    flat = one.Thinker.frames_for(ks, 64, [])
    assert len(flat) == 64 and sum(2400 <= k <= 2430 or 2700 <= k <= 2730 for k in flat) <= 2


def test_practice_at_terras_frontier_spot_starts_where_the_body_is_as_far_along_as_a_typical_life():
    one = drv()
    goal, anchor = np.array([4, 4, 4, 4]), np.zeros(4, bool)
    cos, c1, c3 = np.array([0.75, 0.75, 0.3, 0.75]), np.zeros(4), np.zeros(4)
    ahead = np.array([True, False, True, True])
    arrive, near = one.arrived(goal, anchor, cos, c1, c3, np.zeros(4, bool), 0.97, 0.7, ahead, np.array([True, True, True, False]))
    assert arrive.tolist() == [True, False, False, True] and near.tolist() == [True, False, False, False]


def test_a_death_the_planner_foresees_costs_it_even_where_every_value_is_negative():
    from couch.agent.one import BINS, STICK

    class Pit:
        def __init__(self):
            self.d = 4

        def act(self, h, e):
            return self.pi(h)

        def pi(self, h):
            lg = torch.full((h.shape[0], NA), -30.0)
            lg[:, [0, 24]] = 0.0
            return lg

        def dyn(self, h, ach):
            out = h.clone()
            out[:, 0] += (ach[:, 0, :STICK].argmax(-1) == 0).float()
            return out

        dyn2 = dyn

        def prog(self, h):
            return torch.zeros(h.shape[0], 1)

        def rew(self, h):
            return torch.zeros(h.shape[0], BINS)

        def dead(self, h):
            return 60.0 * h[:, :1] - 30.0

        def pain(self, h):
            return torch.zeros(h.shape[0], 1)

        def values(self, h, th):
            return torch.full((h.shape[0], 2), -0.5)

    th = TwoHot()
    with torch.no_grad():
        _, old, _ = plan(Pit(), th, torch.zeros(1, 4), n=96, k=3, still=0.0, m=0.1, gen=torch.Generator().manual_seed(0))
        _, new, _ = plan(Pit(), th, torch.zeros(1, 4), n=96, k=3, still=0.0, m=0.1, gen=torch.Generator().manual_seed(0), death=1.0)
    assert float(old[0, 0]) > float(old[0, 24]), old[0, [0, 24]]
    assert float(new[0, 24]) > 2 * float(new[0, 0]), new[0, [0, 24]]


def check_thinker(tmp_path, n=1, T=200):
    from concurrent.futures import Future
    from types import SimpleNamespace
    one = drv()
    ring, _ = blank_ring(n, T)
    lives = one.Lives(tmp_path, n)
    a = SimpleNamespace(seed=0, bar_need=1, bar_from="", judge_keep=1500.0, min_life=2.0, judge_review=4, judge_frames=24, judge_zoom=0, zoom_before=15.0, zoom_after=5.0,
                        event_pay=1.0, events_max=4, judge_every=0.0, check_pay=3.0, ev_pay=1.0, check_frames=15, check_rate=10.0, check_inflight=8)
    th = one.Thinker(a, tmp_path, ring, lives, None, "a game", lambda i: 0)
    th.notes[0] = [{"star": "S", "milestones": [{"name": "Reach it", "looks": "near"}, {"name": "Hit it", "looks": "it sinks"}, {"name": "Hit it again", "looks": "it sinks more"}]}]
    th.mile_text[0], th.cur_mile, th.votes = ("S", "Hit it", "it sinks"), 0, {(): 0}
    jpg = __import__("cv2").imencode(".jpg", np.zeros((24, 32, 3), np.uint8))[1]
    for t in range(0, T, 2):
        f = Future()
        f.set_result(jpg)
        for i in range(n):
            th.clipbuf[i].append((t, 0, f))
    return one, ring, th


def test_each_try_logs_how_far_the_agents_own_progress_sense_rose_across_it(tmp_path):
    one, ring, th = check_thinker(tmp_path)
    n = len(th.clipbuf)
    for k in range(60, 160, 3):
        th.phit[k] = np.full(n, 1.0 if k < 100 else 2.5 if k >= 112 else 1.7, np.float32)
        th.lid[k] = np.zeros(n, np.int64)
    th.phit[99][0] = 5.0
    th.lid[99][0] = 7
    th.anchor(0, 100, 0, 0.9)
    th.anchor(0, 112, 0, 0.95)
    th.step(150, 0)
    made = [json.loads(x) for x in open(tmp_path / "clips.jsonl") if '"made"' in x]
    assert len(made) == 1 and abs(made[0]["rise"] - 1.5) < 1e-6


def test_a_try_the_agent_itself_sees_as_nothing_skips_terra_unless_it_is_an_audit(tmp_path):
    one, ring, th = check_thinker(tmp_path, n=2)
    for k in range(60, 200, 3):
        th.phit[k] = np.array([1.0, 2.0 if k >= 132 else 1.0], np.float32)
        th.lid[k] = np.zeros(2, np.int64)
    th.a.screen, th.a.audit = 0.5, 0.0
    th.anchor(0, 100, 0, 0.9)
    th.anchor(1, 120, 0, 0.9)
    th.step(160, 0)
    assert len(th.cq) == 1 and th.cq[0]["body"] == 1 and th.stats["screened"] == 1
    th.anchor(0, 168, 1, 0.9)
    th.step(199, 0)
    assert len(th.cq) == 2 and th.stats["screened"] == 1
    one, ring, th = check_thinker(tmp_path / "audit")
    for k in range(60, 200, 3):
        th.phit[k], th.lid[k] = np.ones(1, np.float32), np.zeros(1, np.int64)
    th.a.screen, th.a.audit = 0.5, 1.0
    th.anchor(0, 100, 0, 0.9)
    th.step(150, 0)
    made = [json.loads(x) for x in open(tmp_path / "audit" / "clips.jsonl") if '"made"' in x]
    assert len(th.cq) == 1 and made[-1]["audit"] is True


def test_presses_within_two_seconds_make_one_try_shown_with_a_frame_from_before_it_and_3_s_after(tmp_path):
    one, ring, th = check_thinker(tmp_path)
    th.anchor(0, 100, 0, 0.9)
    th.anchor(0, 112, 0, 0.95)
    th.step(150, 0)
    assert len(th.cq) == 1
    c = th.cq[0]
    assert c["ctx"] == 1 and c["ticks"][0] <= 80 and c["ticks"][1] >= 90 and c["ticks"][-1] <= 142 and len(c["ticks"]) <= 16 and c["near"] == 0.95
    th.anchor(0, 196, 0)
    th.step(199, 0)
    assert th.stats["check_dropped"] == 0 and len(th.cq) == 1
    th.anchors.clear()
    th.clipbuf[0].clear()
    th.anchor(0, 100, 0)
    th.step(150, 0)
    assert th.stats["check_dropped"] == 1 and len(th.cq) == 1


def test_a_try_during_which_the_event_sense_rose_is_checked_before_plain_presses(tmp_path):
    one, ring, th = check_thinker(tmp_path, n=2)
    th.anchor(0, 100, 0, 9.0)
    th.anchor(1, 100, 0, 5.0)
    th.lift(1, 0.8)
    th.step(150, 0)
    kinds = sorted((c["kind"], c["body"]) for c in th.cq)
    assert kinds == [(0, 0), (1, 1)]
    th.cq.sort(key=lambda c: (c["kind"], c["near"], c["born"]))
    assert th.cq[-1]["body"] == 1
    th.anchor(0, 160, 0, 9.0)
    th.lift(0, 0.9, 2)
    th.step(200, 0)
    assert max(c["kind"] for c in th.cq if c["body"] == 0) == 2


def test_a_try_terra_finds_done_pays_once_labels_the_event_sense_and_pins_the_spot(tmp_path):
    one, ring, th = check_thinker(tmp_path)
    th.anchor(0, 100, 0, 0.9)
    th.step(150, 0)
    c = th.cq.pop()
    ring.kw[np.arange(90, 133), 0] = 0.0
    n = c["ticks"].index(110) + 1
    th.verdict(c, {"done": True, "milestone": "hit it", "frame": n, "what": "it sank"})
    assert float(ring.r[110, 0]) == 3.0 and int(ring.ev[110, 0]) == 2 and int(ring.ev[100, 0]) == 0 and int(ring.ev[120, 0]) == 0
    assert float(ring.kw[95, 0]) == 1.0 and th.stats["check_done"] == 1
    th.verdict(c, {"done": True, "milestone": "Hit it", "frame": n, "what": "it sank"})
    assert float(ring.r[110, 0]) == 3.0
    th.verdict(dict(c), {"done": True, "milestone": "Fly away", "frame": n, "what": "?"})
    assert th.stats["check_done"] == 2


def test_a_try_terra_finds_not_done_takes_back_the_event_senses_pay_inside_it_only(tmp_path):
    one, ring, th = check_thinker(tmp_path)
    for q in (104, 170):
        ring.reward(q, 0, 1.0)
        th.ev_rows.setdefault((0, 0), set()).add(q)
    th.anchor(0, 100, 1, 1.0)
    th.step(150, 0)
    th.verdict(th.cq.pop(), {"done": False, "milestone": "", "frame": 0, "what": "missed"})
    assert float(ring.r[104, 0]) == 0.0 and float(ring.r[170, 0]) == 1.0 and th.ev_rows[(0, 0)] == {170} and th.stats["check_reverted"] == 1
    assert int(ring.ev[104, 0]) == 0


def test_a_confirmed_event_sense_pay_is_topped_up_to_the_check_pay_not_paid_twice(tmp_path):
    one, ring, th = check_thinker(tmp_path)
    ring.reward(108, 0, 1.0)
    th.ev_rows.setdefault((0, 0), set()).add(108)
    th.anchor(0, 100, 1, 1.0)
    th.step(150, 0)
    c = th.cq.pop()
    th.verdict(c, {"done": True, "milestone": "Hit it again", "frame": c["ticks"].index(110) + 1, "what": "it sank"})
    assert float(ring.r[108, 0]) + float(ring.r[110, 0]) == 3.0 and th.ev_rows[(0, 0)] == set() and int(ring.ev[110, 0]) == 2


def test_old_deaths_are_charged_once_when_a_free_death_replay_is_resumed():
    one = drv()
    ring, _ = blank_ring(1, 80)
    ring.reward(50, 0, 0.0, death=True)
    ring.reward(40, 0, 0.5)
    assert one.reprice(ring, 1.0) == 1 and one.reprice(ring, 1.0) == 0
    assert float(ring.r[50, 0]) == -1.0 and abs(float(ring.G[49, 0]) + 1.0) < 1e-6 and abs(float(ring.G[39, 0]) - (0.5 - 0.997 ** 10)) < 1e-4


def test_a_step_toward_another_star_keeps_the_event_senses_pay_without_the_milestone_pay(tmp_path):
    one, ring, th = check_thinker(tmp_path)
    ring.reward(108, 0, 1.0)
    th.ev_rows.setdefault((0, 0), set()).add(108)
    th.anchor(0, 100, 1, 1.0)
    th.step(150, 0)
    c = th.cq.pop()
    th.verdict(c, {"done": False, "milestone": "", "other": True, "frame": c["ticks"].index(110) + 1, "what": "took a coin"})
    assert float(ring.r[108, 0]) == 1.0 and float(ring.r[110, 0]) == 0.0 and th.pins_out == [] and th.stats["check_reverted"] == 0 and th.stats.get("check_other") == 1
    assert 108 in th.paid_rows[(0, 0)] and int(ring.ev[110, 0]) == 1


def test_the_current_milestone_survives_a_resume_and_the_furthest_lives_outvote_many_shallow_ones(tmp_path):
    import json
    from types import SimpleNamespace
    one = drv()
    ring, _ = blank_ring(1, 40)
    lives = one.Lives(tmp_path, 1)
    old = tmp_path / "old.jsonl"
    old.write_text("".join(json.dumps({"kind": "review", "mile": m, "progress": [p, p, p]}) + "\n" for m, p in [(0, 50.0)] * 3 + [(2, 20.0)] * 6))
    a = SimpleNamespace(seed=0, bar_need=1, bar_from=str(old), judge_keep=1500.0, min_life=2.0, judge_review=4, judge_frames=24, judge_zoom=0, zoom_before=15.0, zoom_after=5.0,
                        event_pay=1.0, events_max=4, judge_every=0.0)
    th = one.Thinker(a, tmp_path, ring, lives, None, "a game", lambda i: 0)
    assert th.cur_mile == 0
    th.miles = {("B", "first stake pound"): 0, ("B", "enter bob-omb battlefield"): 2}
    for _ in range(4):
        th.milestone("B", "Enter Bob-omb Battlefield", 20.0)
    assert th.cur_mile == 0
    th2 = one.Thinker(a, tmp_path, ring, lives, None, "a game", lambda i: 0)
    assert th2.mile_hist == th.mile_hist and th2.cur_mile == 0


def test_a_resumed_thinker_knows_its_milestones_words_and_ladder_before_any_new_review(tmp_path):
    import json
    from types import SimpleNamespace
    one = drv()
    ring, _ = blank_ring(1, 40)
    lives = one.Lives(tmp_path, 1)
    (tmp_path / "rubrics").mkdir()
    (tmp_path / "rubrics" / "stars0.json").write_text(json.dumps({"stars": [{"star": "Summit", "milestones": [{"name": "Climb", "looks": "path"}]},
                                                                            {"star": "Gate", "milestones": [{"name": "Reach it", "looks": "near"}, {"name": "First pound", "looks": "it sinks"},
                                                                                                             {"name": "Second pound", "looks": "lower"}]}]}))
    (tmp_path / "milestones.json").write_text(json.dumps({"B|first pound": 0, "B|reach it": 1}))
    (tmp_path / "mile_hist.json").write_text(json.dumps([[0, 50.0], [1, 20.0], [1, 20.0]]))
    a = SimpleNamespace(seed=0, bar_need=1, bar_from="", judge_keep=1500.0, min_life=2.0, judge_review=4, judge_frames=24, judge_zoom=0, zoom_before=15.0, zoom_after=5.0,
                        event_pay=1.0, events_max=4, judge_every=0.0)
    th = one.Thinker(a, tmp_path, ring, lives, None, "a game", lambda i: 0)
    assert th.cur_mile == 0 and th.mile_text[0] == ("Gate", "first pound", "it sinks")
    assert [n for n, _ in th.ladder(0, 0)] == ["First pound", "Second pound"]


def test_the_frontier_milestone_is_the_furthest_step_several_lives_work_on_even_when_dying_lives_name_an_earlier_one(tmp_path):
    import json
    from types import SimpleNamespace
    one = drv()
    ring, _ = blank_ring(1, 40)
    lives = one.Lives(tmp_path, 1)
    (tmp_path / "rubrics").mkdir()
    ms = [{"name": n, "looks": ""} for n in ("Enter Bob-omb Battlefield", "Start the course", "Reach Chain Chomp", "First stake pound", "Second stake pound")]
    (tmp_path / "rubrics" / "stars0.json").write_text(json.dumps({"stars": [{"star": "Summit", "milestones": [{"name": "Enter the castle", "looks": ""}]}, {"star": "Gate", "milestones": ms}]}))
    (tmp_path / "milestones.json").write_text(json.dumps({"B|first stake pound": 0, "A|enter the castle": 1, "B|enter bob-omb battlefield": 2, "B|second stake pound": 3}))
    (tmp_path / "mile_hist.json").write_text(json.dumps([[2, 43.7], [0, 43.0], [2, 56.0], [2, 50.0], [0, 40.3], [2, 49.7], [0, 47.3], [0, 41.0], [2, 41.0], [0, 43.0], [0, 46.3], [0, 47.3], [0, 45.7], [2, 50.0], [0, 46.7], [2, 53.0], [2, 40.3], [2, 42.3], [2, 42.3], [0, 40.3], [2, 46.7], [0, 47.0], [2, 49.3], [1, 5.7]]))
    a = SimpleNamespace(seed=0, bar_need=1, bar_from="", judge_keep=1500.0, min_life=2.0, judge_review=4, judge_frames=24, judge_zoom=0, zoom_before=15.0, zoom_after=5.0,
                        event_pay=1.0, events_max=4, judge_every=0.0)
    th = one.Thinker(a, tmp_path, ring, lives, None, "a game", lambda i: 0)
    assert th.miles == {("gate", "first stake pound"): 0, ("summit", "enter the castle"): 1, ("gate", "enter bob-omb battlefield"): 2, ("gate", "second stake pound"): 3}
    assert json.load(open(tmp_path / "milestones.json"))["gate|second stake pound"] == 3
    assert th.cur_mile == 0
    th.milestone("Gate", "Second stake pound", 60.0)
    assert th.cur_mile == 0
    for _ in range(2):
        th.milestone("Gate", "Second stake pound", 60.0)
    assert th.cur_mile == 3


def test_terras_most_advised_move_gets_the_largest_share_of_practice():
    from couch.agent.one import STILLBIT, TEMPO, move_code, move_prior
    az, aaz = move_code([1, 4]), move_code([1, 1, 4])
    pr = move_prior([az, aaz])
    fam = lambda c: sum(pr.get(v, 0.0) for v in (c, c | STILLBIT, c | TEMPO, c | STILLBIT | TEMPO))
    assert fam(az) > 1.8 * fam(aaz) and fam(az) + fam(aaz) > 0.6


def test_terras_ratings_of_a_checked_try_label_and_fill_its_rows_inside_its_own_life(tmp_path):
    one, ring, th = check_thinker(tmp_path)
    th.anchor(0, 100, 0, 0.9)
    th.step(150, 0)
    c = th.cq.pop()
    fr = [{"n": n + 1, "progress": 40.0 + n} for n in range(len(c["ticks"]))]
    th.verdict(c, {"frames": fr, "done": False, "milestone": "", "other": False, "frame": 0, "what": "missed"})
    t1, t2 = c["ticks"][1], c["ticks"][2]
    assert abs(float(ring.rt[t1, 0]) - 41.0) < 0.1 and abs(float(ring.rt[t2, 0]) - 42.0) < 0.1 and np.isfinite(float(ring.rt[t1 + 1, 0]))
    assert th.stats["check_rated"] == len(c["ticks"])


def test_goals_picked_for_terras_milestones_stay_with_the_star_it_works_on():
    from couch.agent.one import Frontier
    fr = Frontier(cap=16)
    fr.n = 4
    fr.tgw[:4], fr.mile[:4] = 1.0, [0, 2, 5, 6]
    rng = np.random.default_rng(0)
    got = {fr.pick(rng, mile=0, share=1.0, rank=False, allow={0, 2}) for _ in range(200)}
    assert got == {0, 1}
    assert {fr.pick(rng, mile=0, share=1.0, rank=False) for _ in range(200)} == {0, 1, 2, 3}


def test_a_body_near_terras_spot_for_the_frontier_milestone_starts_practice_there_without_a_close_view_match():
    one = drv()
    z = lambda v: np.array(v, float)
    goal, anchor = np.array([3, 3, 3]), np.zeros(3, bool)
    cos, close1, close3 = z([0.82, 0.82, 0.5]), z([0.1, 0.1, 0.1]), z([0.2, 0.2, 0.2])
    arrive, near = one.arrived(goal, anchor, cos, close1, close3, np.zeros(3, bool), 0.9, 0.8, None, None, np.array([True, False, True]))
    assert arrive.tolist() == [True, False, False] and near.tolist() == [True, False, False]


def test_each_body_plans_with_its_own_price_of_death():
    from couch.agent.one import BINS, STICK

    class Pit:
        def __init__(self):
            self.d = 4

        def act(self, h, e):
            return self.pi(h)

        def pi(self, h):
            lg = torch.full((h.shape[0], NA), -30.0)
            lg[:, [0, 24]] = 0.0
            return lg

        def dyn(self, h, ach):
            out = h.clone()
            out[:, 0] += (ach[:, 0, :STICK].argmax(-1) == 0).float()
            return out

        dyn2 = dyn

        def prog(self, h):
            return torch.zeros(h.shape[0], 1)

        def rew(self, h):
            return torch.zeros(h.shape[0], BINS)

        def dead(self, h):
            return 60.0 * h[:, :1] - 30.0

        def pain(self, h):
            return torch.zeros(h.shape[0], 1)

        def values(self, h, th):
            return torch.full((h.shape[0], 2), 0.3)

    with torch.no_grad():
        _, tgt, _ = plan(Pit(), TwoHot(), torch.zeros(2, 4), n=96, k=3, still=0.0, m=0.1, gen=torch.Generator().manual_seed(0), death=torch.tensor([2.0, 0.0]))
    assert float(tgt[0, 24]) > 2 * float(tgt[0, 0]) and float(tgt[0, 24]) / float(tgt[0, 0]) > float(tgt[1, 24]) / float(tgt[1, 0])


def test_on_resume_every_stored_death_costs_the_full_price_once():
    one = drv()
    ring, _ = blank_ring(1, 80)
    ring.reward(50, 0, -0.2, death=True)
    ring.reward(30, 0, -1.0, death=True)
    ring.reward(10, 0, 0.0, death=True)
    assert one.reprice(ring, 1.0) == 2 and one.reprice(ring, 1.0) == 0
    assert all(abs(float(ring.r[q, 0]) + 1.0) < 1e-6 for q in (10, 30, 50))


def test_a_terra_goal_out_of_reach_gives_way_to_the_best_reachable_step():
    from couch.agent.one import Frontier
    fr = Frontier(cap=16)
    fr.n = 4
    fr.tgw[:4], fr.mile[:4] = [1.0, 1.0, 0.0, 0.0], 0
    rng = np.random.default_rng(0)
    far = np.array([0.001, 0.001, 1.0, 0.01])
    got = [fr.pick(rng, w=far, mile=0, share=1.0, rank=False, reach_frac=0.05) for _ in range(300)]
    assert np.mean(np.array(got) == 2) > 0.8
    near = np.array([0.5, 0.4, 1.0, 0.01])
    assert {fr.pick(rng, w=near, mile=0, share=1.0, rank=False, reach_frac=0.05) for _ in range(200)} <= {0, 1}


def test_a_body_at_its_own_frontier_tries_moves_wherever_its_goal_is():
    from one import frontier_tries
    ref = np.linspace(0.0, 10.0, 101)
    phis = np.array([9.0, 9.0, 9.0, 5.0, 9.0])
    lit = np.array([True, True, False, True, True])
    busy = np.array([False, True, False, False, False])
    thr = np.full(5, np.quantile(ref, 0.75))
    got = np.mean([frontier_tries(phis, thr, lit, busy, 0.7, np.random.default_rng(s)) for s in range(400)], 0)
    assert abs(got[0] - 0.7) < 0.08 and abs(got[4] - 0.7) < 0.08
    assert got[1] == 0 and got[2] == 0 and got[3] == 0
    assert not frontier_tries(phis, np.full(5, np.nan), lit, busy, 0.7, np.random.default_rng(0)).any()


def test_a_body_far_below_the_frontier_that_stops_improving_is_lost():
    from one import lost_bodies
    thr = np.full(3, np.quantile(np.linspace(0.0, 10.0, 101), 0.1))
    best, t_best = np.full(3, -np.inf), np.zeros(3, int)
    lit, first = np.ones(3, bool), np.zeros(3, bool)
    lost, best, t_best = lost_bodies(np.array([0.5, 0.5, 6.0]), best, t_best, 0, thr, lit, first, 1800)
    assert not lost.any()
    for t in range(1, 1800, 100):
        lost, best, t_best = lost_bodies(np.array([0.4, 0.5 + t / 1000, 5.0]), best, t_best, t, thr, lit, first, 1800)
        assert not lost.any()
    lost, best, t_best = lost_bodies(np.array([0.4, 0.5, 5.0]), best, t_best, 1800, thr, lit, first, 1800)
    assert lost.tolist() == [True, False, False]
    assert t_best[0] == 1800
    lost, _, _ = lost_bodies(np.array([0.4, 0.5, 5.0]), best, t_best, 1801, thr, lit, np.array([True, False, False]), 1800)
    assert not lost[0]


def step_ring(n=1, T=121):
    ring = Ring(n * 128, n)
    x, a, sc, f = seq(T, n)
    for t in range(T):
        ring.add(x[:, t].numpy(), a[:, t].numpy(), f[:, t].numpy(), np.ones(n, bool), np.zeros(n, bool), np.zeros(n, np.uint8), np.zeros(n, np.int32), sc[:, t].numpy())
    ring.jd[:] = True
    ring.ev[90:94, 0] = 2
    return fetch(ring, np.zeros(n, int), np.arange(n), T - 1, "cpu", rng=np.random.default_rng(0))


def test_the_trunk_never_sees_pads_pressed_after_its_tick():
    bt = step_ring()
    torch.manual_seed(0)
    net = Net("S", ctx=16)
    a2 = bt["a"].clone()
    a2[:, 61:, 1:] = 1 - a2[:, 61:, 1:]
    with torch.no_grad():
        h1, h2 = (net(bt["x"][:, :120], aa[:, :120], bt["sc"][:, :120], bt["f"][:, :120]) for aa in (bt["a"], a2))
    assert torch.allclose(h1[:, :61], h2[:, :61]) and not torch.allclose(h1[:, 61:], h2[:, 61:])


def mem_batch(T=121):
    ring = Ring(2 * 128, 2)
    x, a, sc, f = seq(T, 2)
    for t in range(T):
        ring.add(x[:, t].numpy(), a[:, t].numpy(), f[:, t].numpy(), np.ones(2, bool), np.zeros(2, bool), np.zeros(2, np.uint8), np.zeros(2, np.int32), sc[:, t].numpy())
    ring.jd[:] = True
    return ring, fetch(ring, np.zeros(2, int), np.arange(2), T - 1, "cpu", rng=np.random.default_rng(0))


def test_memory_changes_nothing_until_its_read_out_learns():
    from couch.agent.one import NMEM, state, with_mem
    torch.manual_seed(0)
    net = Net("S", ctx=16)
    h = torch.randn(2, 7, net.d)
    assert torch.equal(with_mem(net, h, torch.randn(2, NMEM)), h)
    _, bt = mem_batch()
    with torch.no_grad():
        assert torch.equal(state(net, bt, 120), net(bt["x"][:, :120], bt["a"][:, :120], bt["sc"][:, :120], bt["f"][:, :120]))


def test_the_memory_played_tick_by_tick_is_the_memory_the_learner_unrolls():
    from couch.agent.one import NMEM, mem_tick, with_mem
    torch.manual_seed(0)
    net = Net("S", ctx=16)
    with torch.no_grad():
        net.mem_out.weight.normal_(std=0.1)
    h, m0 = torch.randn(3, 9, net.d), torch.randn(3, NMEM)
    m, played, stored = m0, [], []
    with torch.no_grad():
        for t in range(9):
            stored.append(m)
            o, m = mem_tick(net, h[:, t], m)
            played.append(o)
        unrolled = with_mem(net, h, m0)
    assert torch.allclose(torch.stack(played, 1), unrolled, atol=1e-5)
    with torch.no_grad():
        later = with_mem(net, h[:, 4:], stored[4])
    assert torch.allclose(later, unrolled[:, 4:], atol=1e-5)


def test_the_memory_at_a_tick_holds_only_earlier_ticks():
    from couch.agent.one import NMEM, with_mem
    torch.manual_seed(0)
    net = Net("S", ctx=16)
    with torch.no_grad():
        net.mem_out.weight.normal_(std=0.1)
    h, m0 = torch.randn(2, 12, net.d), torch.zeros(2, NMEM)
    h2 = h.clone()
    h2[:, 6:] += 5.0
    with torch.no_grad():
        a, b = with_mem(net, h, m0) - h, with_mem(net, h2, m0) - h2
    assert torch.allclose(a[:, :7], b[:, :7], atol=1e-6) and not torch.allclose(a[:, 7:], b[:, 7:])


def test_the_learner_trains_the_memory_only_when_asked_and_its_read_out_can_start_learning():
    torch.manual_seed(0)
    _, bt = mem_batch()
    bt["mem"] = torch.randn_like(bt["mem"].float()).to(bt["mem"].dtype)
    out = []
    for m in (0.0, 1.0):
        torch.manual_seed(0)
        net, th = Net("S", ctx=16), TwoHot()
        loss, _ = train_loss(net, th, bt, P=8, w={t: 0.0 for t in TERMS} | {"rec": 1.0, "dead": 1.0, "mem": m}, S=4, KD=4, gen=torch.Generator().manual_seed(1))
        loss.backward()
        out.append((float(loss), float(net.mem_out.weight.grad.abs().sum()) if net.mem_out.weight.grad is not None else 0.0))
    assert out[0][0] == out[1][0] and out[0][1] == 0.0 and out[1][1] > 0


def test_replays_keep_the_memory_and_old_replays_start_it_empty(tmp_path):
    from couch.agent.one import keep
    ring, _ = mem_batch()
    ring.mem[:120, 0] = 0.5
    res = Ring(1024, 1)
    assert keep(res, ring, 0, 100, 0) == 101 and (res.mem[:101, 0] == 0.5).all()
    ring.add(*[np.zeros_like(v) for v in (ring.x[0], ring.a[0])], np.zeros(2, bool), np.ones(2, bool), np.zeros(2, bool), np.zeros(2, np.uint8), np.zeros(2, np.int32), np.zeros_like(ring.sc[0]))
    assert (ring.mem[(ring.t - 1) % ring.c] == 0).all()
    ring.save(tmp_path / "new.npz")
    back = Ring(2 * 128, 2)
    back.load(tmp_path / "new.npz")
    assert (back.mem[:120, 0] == 0.5).all()


def thinker_stub(tmp_path, held=None):
    from types import SimpleNamespace
    from scripts.one import Thinker
    plan0 = [{"star": "Big Bob-omb on the Summit", "milestones": [{"name": "climb", "looks": "path"}]},
             {"star": "Behind Chain Chomp's Gate", "milestones": [{"name": "first stake pound", "looks": "post sinks"}]}]
    plan1 = [{"star": "Bob-omb Battlefield: Behind Chain Chomp\u2019s Gate", "milestones": [{"name": "first stake pound", "looks": "post sinks"}]},
             {"star": "Find the 8 Red Coins", "milestones": [{"name": "first red coin", "looks": "a red coin"}]}]
    (tmp_path / "rubrics").mkdir(exist_ok=True)
    json.dump({"stars": plan0}, open(tmp_path / "rubrics" / "stars0.json", "w"))
    json.dump({"stars": plan1}, open(tmp_path / "rubrics" / "stars1.json", "w"))
    me = SimpleNamespace(run=tmp_path, saves=tmp_path, star_ids={"big bobomb on the summit": 0, "behind chain chomps gate": 1}, held_names=held or {},
                         notes={0: plan0, 1: plan1}, mile_text={}, miles={}, stats={}, mile_hist=[], cur_mile=-1, lives=SimpleNamespace(n=10, lid=np.zeros(10, int)),
                         bm=np.full(10, -1), bm_done=np.full(10, -1), bm_life=np.full(10, -1), votes={(): -1}, goal_of=lambda i: "", gvotes={})
    for f in ("canon", "star_of", "plan_for", "took", "name_mile", "rank", "mkey", "vote", "regroup", "vote_miles", "body_miles"):
        setattr(me, f, getattr(Thinker, f).__get__(me))
    me.book = lambda h, names=(): me.notes.get(h)
    return me, plan0, plan1


def test_terras_letter_becomes_the_stars_name_through_the_list_it_was_shown(tmp_path):
    me, plan0, plan1 = thinker_stub(tmp_path)
    chomp, coins = "behind chain chomps gate", "find the 8 red coins"
    assert me.star_of("B", plan0) == chomp and me.star_of("A", plan1) == chomp and me.star_of("b", plan1) == coins and me.star_of("?", plan1) == "" and me.star_of("C", plan1) == ""
    assert me.canon("Find the 8  Red Coins") == coins and me.canon("Bob-omb Battlefield: Behind Chain Chomp's Gate") == chomp and json.load(open(tmp_path / "star_ids.json"))[coins] == 2


def test_old_letter_keys_move_to_the_star_whose_plan_lists_that_milestone_and_moving_twice_changes_nothing(tmp_path):
    from scripts.one import by_name
    thinker_stub(tmp_path)
    old = {("B", "first stake pound"): 0, ("A", "first stake pound"): 3, ("B", "first red coin"): 1, ("A", "climb"): 2, ("E", "odd"): 4}
    me, _, _ = thinker_stub(tmp_path)
    new = by_name(old, tmp_path / "rubrics", me.canon)
    chomp = "behind chain chomps gate"
    assert new == {(chomp, "first stake pound"): 0, ("find the 8 red coins", "first red coin"): 1, ("big bobomb on the summit", "climb"): 2, ("e", "odd"): 4}
    assert by_name(new, tmp_path / "rubrics", me.canon) == new


def test_milestone_ids_stay_unique_after_old_keys_merge_and_a_duplicate_on_load_gets_a_new_id(tmp_path):
    from scripts.one import Thinker, unique_ids
    me, _, _ = thinker_stub(tmp_path)
    me.mile_text, me.name_mile = {}, lambda *a: None
    me.miles = {("behind chain chomps gate", "first stake pound"): 0, ("behind chain chomps gate", "reach chain chomp"): 2}
    m = Thinker.mile_id.__get__(me)("Big Bob-omb on the Summit", "climb", 0)
    assert m == 3 and sorted(me.miles.values()) == [0, 2, 3]
    me.cur_mile, me.mile_hist, me.regroup = -1, [], lambda: None
    k = Thinker.milestone.__get__(me)("Find the 8 Red Coins", "first red coin")
    assert k == 4 and len(set(me.miles.values())) == len(me.miles) == 4
    fixed = unique_ids({("a", "x"): 25, ("b", "y"): 25, ("c", "z"): 7})
    assert fixed == {("a", "x"): 25, ("b", "y"): 26, ("c", "z"): 7}


def test_a_milestone_finds_its_star_by_name_in_any_plan_and_ranks_by_name(tmp_path):
    me, plan0, plan1 = thinker_stub(tmp_path)
    me.name_mile(7, "find the 8 red coins", "first red coin", 1)
    assert me.mile_text[7] == ("Find the 8 Red Coins", "first red coin", "a red coin")
    me.name_mile(8, "behind chain chomps gate", "first stake pound", 0)
    assert me.mile_text[8] == ("Behind Chain Chomp's Gate", "first stake pound", "post sinks")
    me.name_mile(11, "behind chain chomps gate", "first stake pound", 1)
    assert me.mile_text[11][0] == "Bob-omb Battlefield: Behind Chain Chomp\u2019s Gate"
    me.miles = {("behind chain chomps gate", "first stake pound"): 8, ("big bobomb on the summit", "climb"): 9, ("q", "nothing"): 10}
    assert me.rank(8)[1] == 0 and me.rank(9)[1] == 0 and me.rank(10)[1] == -1


def test_a_body_is_shown_only_stars_it_does_not_hold_and_records_the_star_it_takes(tmp_path):
    me, plan0, plan1 = thinker_stub(tmp_path, held={9: ["Behind Chain Chomp's Gate"]})
    assert [s["star"] for s in me.plan_for(9, 1)] == ["Find the 8 Red Coins"] and len(me.plan_for(3, 1)) == 2 and len(me.plan_for(9, 0)) == 2
    me.held_names[4] = ["behind chain chomps gate", "find the 8 red coins"]
    assert [s["star"] for s in me.plan_for(4, 1)] == ["Find the 8 Red Coins"]
    me.mile_text = {5: ("Big Bob-omb on the Summit", "climb", "")}
    me.body_miles = lambda: np.array([5] * 10)
    me.took(2)
    me.took(2)
    me.mile_text = {5: ("Bob-omb Battlefield: Big Bob-omb on the Summit", "climb", "")}
    me.took(2)
    assert me.held_names[2] == ["big bobomb on the summit"] and json.load(open(tmp_path / "held.json"))["2"] == ["big bobomb on the summit"]



def test_every_body_works_toward_the_milestone_voted_by_reviews_of_bodies_holding_as_many_stars_never_a_star_it_holds(tmp_path):
    chomp, summit, coins = "behind chain chomps gate", "big bobomb on the summit", "find the 8 red coins"
    me, _, _ = thinker_stub(tmp_path, held={9: [chomp]})
    me.miles = {(chomp, "first stake pound"): 0, (summit, "climb"): 1, (coins, "first red coin"): 2}
    me.mile_hist = [(2, 50.0, 0)] * 10 + [(0, 45.0, 0)] * 14 + [(1, 20.0, 1)] * 3
    me.regroup()
    assert me.cur_mile == 0 and me.body_miles().tolist() == [0] * 9 + [1]
    me.mile_hist = me.mile_hist + [(1, 99.0, 0)] * 2
    me.regroup()
    assert me.cur_mile == 0 and me.body_miles()[9] == 1
    me.mile_hist = [(m, q, -1) for m, q, _ in me.mile_hist]
    me.regroup()
    assert me.body_miles()[9] == 2
    me.held_names[9].append(summit)
    me.regroup()
    assert me.body_miles()[9] == 2 and me.body_miles()[3] == 0
    me.held_names = {}
    me.mile_text = {0: ("Behind Chain Chomp's Gate", "first stake pound", "")}
    me.mile_hist = [(0, 45.0, 0)] * 5 + [(1, 20.0, 1)] * 3
    me.regroup()
    me.took(4)
    assert me.held_names[4] == [chomp] and me.body_miles()[4] == 1 and me.body_miles()[5] == 0


def test_a_milestone_few_lives_reached_still_wins_the_vote_when_terra_rates_those_lives_far_along(tmp_path):
    chomp, summit = "behind chain chomps gate", "big bobomb on the summit"
    me, plan0, plan1 = thinker_stub(tmp_path, held={9: [chomp]})
    plan0[0]["milestones"] = [{"name": n, "looks": ""} for n in ("castle grounds", "enter the castle", "enter bob-omb battlefield", "select the summit star")]
    me.miles = {(chomp, "first stake pound"): 0, (summit, "enter the castle"): 1, (summit, "select the summit star"): 22, (chomp, "reach chain chomp"): 3}
    assert me.rank(1)[1] == 1 and me.rank(22)[1] == 3 and me.rank(0)[1] == 0
    me.mile_hist = [(1, 3.0, 1)] * 4 + [(22, 39.0, 1)] + [(0, 45.0, 0)] * 15 + [(3, 27.0, 0)] * 3
    me.regroup()
    assert me.cur_mile == 0 and me.body_miles()[9] == 22
    me.mile_hist = [(1, 3.0, 1)] * 4 + [(22, 1.0, 1)] + [(0, 45.0, 0)] * 15
    me.regroup()
    assert me.body_miles()[9] == 1


def test_a_star_counts_only_once_the_screen_shows_it_for_30_s_and_held_names_follow_the_steady_count(tmp_path):
    from couch.agent.hud import Ledger
    from scripts.one import Thinker
    chomp = "behind chain chomps gate"
    me, _, _ = thinker_stub(tmp_path, held={3: [chomp], 5: [chomp]})
    me.unheld = Thinker.unheld.__get__(me)
    me.miles, me.mile_hist = {(chomp, "first stake pound"): 0, ("big bobomb on the summit", "climb"): 1}, [(0, 40.0, 0)] * 3 + [(1, 20.0, 1)] * 3
    me.regroup()
    L, s = Ledger(8), np.zeros(8, int)
    s[5] = 1
    ev = []

    def play(t0, t1):
        for t in range(t0, t1):
            ev.extend(L.step(t, [-1] * 8, s, [False] * 8, [False] * 8))
        return [me.unheld(int(i), int(L.star_ref[i])) for i in np.flatnonzero(L.steady())]

    assert play(0, 200) == [] and me.held_names[3] == [chomp]
    play(200, 320)
    assert me.held_names == {3: [], 5: [chomp]} and me.body_miles()[3] == 0 and me.body_miles()[5] == 1
    assert json.load(open(tmp_path / "held.json")) == {"3": [], "5": [chomp]}
    s[6] = 1
    play(320, 325)
    s[6] = 0
    play(325, 640)
    assert ev == [] and L.held(6) == 0
    s[6] = 1
    play(640, 900)
    assert ev == [] and L.held(6) == 0
    play(900, 960)
    assert ev == [(6, 639, "star", 1)] and L.held(6) == 1 and L.held(5) == 1 and L.held(3) == 0


def test_a_star_confirmed_after_its_life_ended_marks_that_life_and_no_other(tmp_path):
    from scripts.one import Lives
    lv = Lives(tmp_path, 2)
    lv.end(0, 100, "restart")
    lv.end(0, 250, "death")
    lv.end(1, 90, "death")
    lv.mark_star(0, 120)
    assert lv.spans[(0, 0)][3] == "restart" and lv.spans[(0, 1)][3] == "star" and lv.spans[(1, 0)][3] == "death"
    assert lv.spans[(0, 1)][2] - lv.spans[(0, 0)][2] == 1e6 and lv.spans[(0, 1)][4] - lv.spans[(0, 0)][4] == 1e6


def test_the_next_milestones_come_from_a_plan_that_names_the_star_differently(tmp_path):
    from scripts.one import Thinker
    me, plan0, plan1 = thinker_stub(tmp_path)
    plan1[0]["milestones"].append({"name": "second stake pound", "looks": "post sinks more"})
    me.ladder = Thinker.ladder.__get__(me)
    me.mile_text = {4: ("Behind Chain Chomp's Gate", "first stake pound", "post sinks")}
    assert [n for n, _ in me.ladder(4, 1)] == ["first stake pound", "second stake pound"]


def test_the_plan_prompt_names_the_stars_held():
    from couch.agent.judge import game_rubric_prompt
    assert "holds 1 stars - among them behind chain chomp's gate - so leave those out. From the manual" in game_rubric_prompt("brief", 1, names=["behind chain chomp's gate"])
    assert "holds 0 stars. From the manual" in game_rubric_prompt("brief", 0)


def test_one_plan_per_star_count_lists_every_star_and_each_body_leaves_out_only_its_own(tmp_path):
    from types import SimpleNamespace
    from scripts.one import Thinker
    asked = []
    s2 = SimpleNamespace(ask=lambda text, imgs, schema=None, key=None: asked.append(text))
    (tmp_path / "rubrics").mkdir()
    me = SimpleNamespace(run=tmp_path, notes={}, asks={}, s2=s2, brief="b", held=lambda i: {3: 1, 4: 0, 5: 1}[i],
                         held_names={3: ["behind chain chomps gate"], 4: ["big bobomb on the summit"], 5: ["behind chain chomps gate"]}, goal_of=lambda i: "")
    assert Thinker.book.__get__(me)(1) is None
    assert len(asked) == 1 and "leave those out" not in asked[0] and "up to 8" in asked[0]


def test_old_steps_paid_as_the_current_stars_are_relabelled_and_other_steps_are_not():
    one = drv()
    ring, _ = blank_ring(1, 80)
    ring.ev[20:24, 0] = 1
    ring.reward(21, 0, 3.0)
    ring.ev[50:54, 0] = 1
    ring.reward(51, 0, 1.0)
    ring.ev[60:62, 0] = 1
    ring.reward(65, 0, 2.0)
    assert one.relabel_steps(ring, 3.0) == 6
    assert (ring.ev[20:24, 0] == 2).all() and (ring.ev[50:54, 0] == 1).all() and (ring.ev[60:62, 0] == 2).all()
    assert one.relabel_steps(ring, 3.0) == 0


def test_a_tries_score_counts_the_current_stars_step_and_deaths_but_not_other_stars_steps():
    from couch.agent.one import Frontier, own_pay
    ring, _ = blank_ring(1, 80)
    ring.reward(20, 0, 0.3)
    ring.ev[18:24, 0] = 1
    ring.reward(30, 0, 3.0)
    ring.ev[28:34, 0] = 2
    ring.reward(40, 0, -0.2, death=True)
    assert abs(own_pay(ring, 15, 45, 0) - 2.8) < 1e-5
    assert own_pay(ring, 15, 25, 0) == 0.0
    fr = Frontier(cap=8)
    fr.n, fr.born[0] = 1, 0
    assert fr.record(0, 9, 0, 15, 22, 0.3, 0) and fr.outcomes(ring, 0, 9) == [0.0]
    assert fr.record(0, 9, 0, 15, 26, 0.3, 0) and fr.outcomes(ring, 0, 9) == [0.0, 3.0]


def test_vault_windows_hold_a_current_star_step_in_the_trained_part_within_one_kept_life():
    from couch.agent.one import keep, step_rows, step_windows
    ring, _ = blank_ring(1, 900)
    vault = Ring(4000, 1)
    ring.ev[150:154, 0] = 1
    assert keep(vault, ring, 0, 419, 0) == 420
    ring.ev[600:604, 0] = 2
    assert keep(vault, ring, 300, 719, 0) == 420
    rows = step_rows(vault)
    assert rows.tolist() == [720]
    s, b = step_windows(vault, np.random.default_rng(0), 4, 200, 50, rows)
    assert (b == 0).all() and ((720 - s >= 50) & (720 - s < 200)).all()
    assert (vault.seg[s % vault.c, 0] == vault.seg[(s + 200) % vault.c, 0]).all()
    assert step_windows(Ring(4000, 1), np.random.default_rng(0), 4, 200, 50, step_rows(Ring(4000, 1))) is None


def test_frontier_windows_put_the_highest_rated_moments_in_the_trained_part():
    from couch.agent.one import front_rows, front_windows
    ring, _ = blank_ring(2, 600, cap=2 * 600)
    ring.rt[:, :] = np.float16(np.nan)
    ring.rt[100:500, :] = np.float16(10.0)
    ring.rt[300:303, 1] = np.float16(90.0)
    rows = front_rows(ring, 1.0 - 3 / 800)
    assert {tuple(r) for r in rows.tolist()} == {(300, 1), (301, 1), (302, 1)}
    assert len(front_rows(ring, 0.9)) == 80
    s, b = front_windows(ring, np.random.default_rng(0), 8, 200, 50, rows)
    assert (b == 1).all() and ((300 - s >= 50) & (302 - s < 200)).all()
    assert front_rows(Ring(1200, 2), 0.9) is None
    wide = front_rows(ring, 0.9)
    s, b = front_windows(ring, np.random.default_rng(0), 16, 200, 50, wide)
    assert (b == 0).sum() >= 4
    s, b = front_windows(ring, np.random.default_rng(0), 16, 200, 50, wide, tau=5.0)
    assert (b == 1).all() and ((300 - s >= 50) & (302 - s < 200)).all()


def ladder_thinker(tmp_path, n=2, T=400):
    one, ring, th = check_thinker(tmp_path, n=n, T=T)
    th.notes[0] = [{"star": "S", "milestones": [{"name": "Reach it", "looks": "near"}, {"name": "Hit it", "looks": "it sinks"}, {"name": "Hit it again", "looks": "it sinks more"},
                                                {"name": "Take it", "looks": "a star"}]}]
    th.miles = {("s", "hit it"): 0}
    return one, ring, th


def clip_at(th, i, t):
    from concurrent.futures import Future
    f = Future()
    f.set_result(__import__("cv2").imencode(".jpg", np.zeros((24, 32, 3), np.uint8))[1])
    th.clipbuf[i].clear()
    th.clipbuf[i].extend((k, int(th.lives.lid[i]), f) for k in range(t - 50, t + 60, 2))
    th.anchor(i, t, 0, 0.9)
    th.step(t + 50, 0)
    return th.cq.pop()


def verify(th, i, t, name, c=None):
    c = c or clip_at(th, i, t)
    th.verdict(c, {"done": True, "milestone": name, "frame": c["ticks"].index(t + 10) + 1, "what": "it sank"})
    return c


def test_a_try_toward_a_star_the_body_already_holds_never_reaches_terra(tmp_path):
    one, ring, th = ladder_thinker(tmp_path)
    th.held_names[0] = ["s"]
    with pytest.raises(IndexError):
        clip_at(th, 0, 100)
    assert th.stats["held_skip"] == 1 and any(json.loads(x).get("why") == "held" for x in open(tmp_path / "clips.jsonl"))
    assert clip_at(th, 1, 100)["body"] == 1


def test_a_milestones_terra_spots_are_its_goals_and_without_them_any_spot_is():
    from couch.agent.one import Frontier
    fr = Frontier(cap=16)
    e, x = torch.eye(8), np.zeros((1, 15, 20, 64), np.int8)
    for k in range(3):
        fr.see(e[[k]], x, np.array([float(k) + 5.0]), np.array([0]), k)
    post = fr.pin(e[6], x[0], 9.0, 0, 11, w=1.0, mile=0)
    rng = np.random.default_rng(0)
    w = fr.gains(1.0, np.ones(fr.n))
    assert fr.pick(rng, w, mile=1, share=1.0, rank=False, allow={1}) >= 0
    assert {fr.pick(rng, w, mile=0, share=1.0, rank=False, allow={0}) for _ in range(50)} == {post}
    gate = fr.pin(e[5], x[0], 3.0, 0, 12, w=1.0, mile=1)
    w = fr.gains(1.0, np.ones(fr.n))
    assert {fr.pick(rng, w, mile=1, share=1.0, rank=False, allow={1}) for _ in range(50)} == {gate}


def test_a_spot_where_a_step_succeeded_stays_marked_through_save_and_load_until_its_slot_is_reused(tmp_path):
    from couch.agent.one import Frontier
    fr = Frontier(cap=4)
    e, x = torch.eye(8), np.zeros((1, 15, 20, 64), np.int8)
    j = fr.pin(e[0], x[0], 9.0, 0, 1, w=1.0, mile=21, place=6, won=True)
    k = fr.pin(e[1], x[0], 9.0, 0, 2, w=1.0, mile=21, place=6)
    fr.save(tmp_path / "f.npz")
    g = Frontier(cap=4)
    g.load(tmp_path / "f.npz")
    assert g.won[j] and not g.won[k] and g.mile[j] == 21
    g.forget(j)
    assert not g.won[j]


def test_a_body_ahead_chooses_only_among_the_spots_it_is_given():
    from couch.agent.one import Frontier
    fr = Frontier(cap=16)
    e, x = torch.eye(8), np.zeros((1, 15, 20, 64), np.int8)
    a = fr.pin(e[0], x[0], 9.0, 0, 1, w=1.0, mile=21, place=1)
    b = fr.pin(e[1], x[0], 6.0, 0, 2, w=1.0, mile=21, place=6)
    c = fr.see(e[[2]], x, np.array([6.5]), np.array([0]), 3, place=np.array([6]))[0]
    fr.pin(e[3], x[0], 9.0, 0, 4, w=1.0, mile=20, place=41)
    rng, w = np.random.default_rng(0), np.ones(fr.n)
    tg, mm, pl = fr.tgw[:fr.n] > 0, fr.mile[:fr.n], fr.pl[:fr.n]
    assert {fr.choose_in(rng, w, tg & (mm == 21) & np.isin(pl, [6])) for _ in range(40)} == {b}
    assert {fr.choose_in(rng, w, np.isin(pl, [6])) for _ in range(80)} == {b, c}
    assert {fr.choose_in(rng, w, tg & (mm == 21)) for _ in range(80)} == {a, b}
    assert fr.choose_in(rng, w, np.zeros(fr.n, bool)) == -1


def test_terras_pick_for_a_later_step_at_the_same_place_gets_its_own_spot_and_leaves_the_earlier_ones_alone():
    from couch.agent.one import Frontier
    fr = Frontier(cap=16)
    e, x = torch.eye(8), np.zeros((1, 15, 20, 64), np.int8)
    first = fr.pin(e[6], x[0], 9.0, 0, 11, w=1.0, mile=0)
    second = fr.pin(e[6], x[0], 9.5, 0, 12, w=1.0, mile=1)
    assert second != first and fr.mile[first] == 0 and fr.mile[second] == 1 and fr.tgw[first] == 1.0
    assert fr.pin(e[6], x[0], 9.7, 0, 13, w=0.5, mile=1) == second and fr.pin(e[6], x[0], 9.1, 0, 14, w=0.5, mile=0) == first
    fr.tgw[first] = 0.0
    assert fr.pin(e[6], x[0], 9.2, 0, 15, w=1.0, mile=2) == first and fr.mile[first] == 2


def test_counter_ledger_pays_each_new_coin_once_and_ignores_flicker_and_jumps():
    from couch.agent.hud import Ledger
    L = Ledger(1)
    seq = [0, 0, 0, 1, 1, 1, 7, 1, 1, 1, 2, 2, 2, 40, 40, 40, 3, 3, 3]
    ev = [e for t, c in enumerate(seq) for e in L.step(t, [c], [0], [True], [False])]
    assert [(k, n) for _, _, k, n in ev] == [("coin", 1), ("coin", 1), ("coin", 1)]
    assert [tick for _, tick, _, _ in ev] == [2, 9, 15]
    S = Ledger(1, star_sure=3)
    stars = [0] * 6 + [1] * 8 + [3] * 8 + [2] * 8
    ev = [e for t, s in enumerate(stars) for e in S.step(t, [-1], [s], [False], [False])]
    assert [(tick, k, n) for _, tick, k, n in ev] == [(5, "star", 1), (21, "star", 1)] and S.held(0) == 2
    B = Ledger(1, star_sure=3)
    held = [B.held(0) for t, s in enumerate([0] * 6 + [1] * 5 + [0] * 10) if not B.step(t, [-1], [s], [False], [False])]
    assert len(held) == 21 and max(held) == 0 and B.star_ref[0] == 0


def plain_ring(T=121, n=1):
    ring = Ring(n * 128, n)
    x, a, sc, f = seq(T, n)
    for t in range(T):
        row = ring.add(x[:, t].numpy(), a[:, t].numpy(), f[:, t].numpy(), np.ones(n, bool), np.zeros(n, bool), np.zeros(n, np.uint8), np.zeros(n, np.int32), sc[:, t].numpy())
        ring.pp[row % ring.c] = np.r_[np.full(25, 1 / 25), np.full(7, 0.5)].astype(np.float16)
    ring.jd[:] = True
    return ring


def test_one_huge_outcome_in_a_batch_does_not_mute_every_other_decision():
    m = torch.ones(64)
    A = torch.linspace(-0.5, 0.5, 64)
    A[0] = 50.0
    _, wc = centred(A, m)
    assert float(wc[0]) > 15 and float(wc[-1]) > 1.0 and float(wc[1]) < -0.5


def test_the_event_sense_learns_verified_steps_and_ignores_other_named_events():
    torch.manual_seed(0)
    net, th = Net("S", ctx=16), TwoHot()
    ring = plain_ring()
    ring.ev[12:30, 0] = 0
    ring.ev[20:23, 0] = 1
    bt = fetch(ring, np.zeros(1, int), np.arange(1), 120, "cpu", rng=np.random.default_rng(0))
    st = train_loss(net, th, bt, P=8, w=only("ev"), S=4, KD=4)[1]
    assert st["ev_rows"] == 15 and st["ev_pos"] == 0
    ring.ev[20:23, 0] = 2
    bt = fetch(ring, np.zeros(1, int), np.arange(1), 120, "cpu", rng=np.random.default_rng(0))
    st = train_loss(net, th, bt, P=8, w=only("ev"), S=4, KD=4)[1]
    assert st["ev_rows"] == 18 and st["ev_pos"] == 3


def test_a_frozen_read_refuses_any_training_memory(tmp_path):
    one = drv()
    for extra in (["--resume-from", str(tmp_path)], ["--places-from", str(tmp_path / "p.json")], ["--pay-from", str(tmp_path / "l.jsonl")]):
        a = one.play_args(["--run", str(tmp_path / "r"), "--ckpt", "fresh:S", "--frozen", "1", "--envs", "1"] + extra)
        with pytest.raises(SystemExit):
            one.play(a)


def test_a_star_holders_own_pay_and_lost_rule_use_lives_of_bodies_holding_as_many_stars():
    one = drv()
    pay = one.FrontierPay(2, need=3)
    lit = np.ones(2, bool)
    for peak in (6.0, 7.0, 8.0):
        pay(np.array([peak, 0.0]), lit)
        pay.reset(0)
    pay.lay = np.array([0, 1])
    assert pay.thr(0.5)[0] == 7.0 and np.isnan(pay.thr(0.5)[1])
    for peak in (1.0, 2.0, 3.0):
        pay(np.array([0.0, peak]), lit)
        pay.reset(1)
    assert pay.thr(0.5).tolist() == [7.0, 2.0]
    assert pay(np.array([0.0, 0.0]), lit) == []
    got = pay(np.array([0.0, 2.5]), lit)
    assert got and got[0][0] == 1 and abs(got[0][1] - (0.5 + 1.5) / 3) < 1e-9


def test_a_teacher_cut_off_by_the_weekly_cap_comes_back_after_the_meter_resets(tmp_path):
    from types import SimpleNamespace
    one, ring, th = check_thinker(tmp_path)
    reads = []
    th.s2 = SimpleNamespace(capped=True, max_weekly=98.0, meter=lambda: (reads.append(1), 99.0)[1], spent=lambda: False)
    th.step(10, 0)
    assert th.stats["capped"] and th.s2.capped and len(reads) == 1
    th.step(20, 0)
    assert len(reads) == 1
    th.t_meter = 0.0
    th.s2.meter = lambda: (reads.append(1), None)[1]
    th.step(30, 0)
    assert th.s2.capped and len(reads) == 2
    th.t_meter = 0.0
    th.s2.meter = lambda: (reads.append(1), 0.0)[1]
    th.step(40, 0)
    assert not th.s2.capped and not th.stats["capped"] and len(reads) == 3


def test_a_later_review_never_lowers_a_checked_step_to_an_other_event(tmp_path):
    one, ring, th = check_thinker(tmp_path)
    ring.ev[105:115, 0] = 2
    p = {"row_off": 0, "ticks": list(range(100, 130, 3)), "life": 0}
    th.events(0, p, {"events": [{"n": 3, "what": "pounded"}]}, 3)
    assert (ring.ev[105:110, 0] == 2).all() and int(ring.ev[103, 0]) == 1


def test_own_pay_never_exceeds_ten_units_in_one_life_whatever_the_progress_head_does():
    one = drv()
    pay = one.FrontierPay(1, need=3)
    lit = np.ones(1, bool)
    for peak in (1.0, 2.0, 3.0):
        pay(np.array([0.0]), lit)
        pay(np.array([peak]), lit)
        pay.reset(0)
    pay(np.array([0.0]), lit)
    total = sum(g for v in (50.0, 500.0, 5000.0) for _, g in pay(np.array([v]), lit))
    assert abs(total - 10.0) < 1e-9 and abs(pay.claim[0] - 10.0) < 1e-9


def test_a_resumed_run_keeps_each_star_counts_own_pay_reference(tmp_path):
    one = drv()
    rows = [{"peak": 8.0 + 0.1 * k, "lay": 0} for k in range(25)] + [{"peak": 2.0 + 0.1 * k, "lay": 1} for k in range(25)] + [{"peak": 5.0}]
    with open(tmp_path / "lives.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    pay = one.FrontierPay(2, need=20)
    one.seed_pay(pay, str(tmp_path / "lives.jsonl"))
    pay.lay = np.array([0, 1])
    thr = pay.thr(0.5)
    assert len(pay.all) == 51 and abs(thr[0] - 9.15) < 1e-6 and abs(thr[1] - 3.2) < 1e-6
    for k in range(25):
        pay(np.array([0.0, 0.0]), np.ones(2, bool))
        pay(np.array([0.5, 0.0]), np.ones(2, bool))
        pay.reset(0)
    assert pay.thr(0.5)[0] >= 5.0


def test_a_resumed_teacher_knows_the_milestones_of_stars_only_holders_chase(tmp_path):
    from types import SimpleNamespace
    one = drv()
    (tmp_path / "rubrics").mkdir()
    json.dump({"stars": [{"star": "Gate Star", "milestones": [{"name": "Pound it", "looks": "sinks"}]}]}, open(tmp_path / "rubrics" / "stars0.json", "w"))
    json.dump({"stars": [{"star": "Summit Star", "milestones": [{"name": "Climb it", "looks": "high up"}]}]}, open(tmp_path / "rubrics" / "stars1.json", "w"))
    json.dump({"gate star|pound it": 0, "summit star|climb it": 1}, open(tmp_path / "milestones.json", "w"))
    ring, _ = blank_ring(1, 40)
    a = SimpleNamespace(seed=0, bar_need=1, bar_from="", judge_keep=1500.0, min_life=2.0, judge_review=4, judge_frames=24, judge_zoom=0, zoom_before=15.0, zoom_after=5.0,
                        event_pay=1.0, events_max=4, judge_every=0.0, check_pay=3.0, ev_pay=1.0, check_frames=15, check_rate=10.0, check_inflight=8)
    th = one.Thinker(a, tmp_path, ring, one.Lives(tmp_path, 1), None, "a game", lambda i: 0)
    assert th.mile_text[1][:2] == ("Summit Star", "climb it") and th.mile_text[0][0] == "Gate Star"


def test_lambda_returns_in_one_matrix_product_equal_the_backward_recursion():
    g = torch.Generator().manual_seed(3)
    r, v = torch.randn(4, 257, generator=g), torch.randn(4, 257, generator=g)
    G = lam_returns(r, v)
    ref = torch.empty_like(r)
    ref[:, -1] = v[:, -1]
    for t in range(255, -1, -1):
        ref[:, t] = r[:, t] + GAMMA * ((1 - 0.98) * v[:, t + 1] + 0.98 * ref[:, t + 1])
    assert torch.allclose(G, ref, atol=1e-4), (G - ref).abs().max()
    with torch.autocast("cpu", torch.bfloat16):
        Gb = lam_returns(r, v)
    assert Gb.dtype == torch.float32 and torch.allclose(Gb, ref, atol=1e-4), (Gb - ref).abs().max()


def test_a_checked_step_pays_its_full_price_whether_terras_review_or_its_check_answers_first(tmp_path):
    for review_first in (True, False):
        one, ring, th = check_thinker(tmp_path / str(review_first))
        th.anchor(0, 100, 0, 0.9)
        th.step(150, 0)
        c = th.cq.pop()
        n = c["ticks"].index(110) + 1
        p = {"row_off": 0, "ticks": list(range(100, 130, 3)), "life": 0}
        if review_first:
            th.events(0, p, {"events": [{"n": 4, "what": "pounded"}]}, 3)
        th.verdict(c, {"done": True, "milestone": "hit it", "frame": n, "what": "it sank"})
        if not review_first:
            th.events(0, p, {"events": [{"n": 4, "what": "pounded"}]}, 3)
        assert abs(float(ring.r[100:130, 0].sum()) - 3.0) < 1e-6, (review_first, float(ring.r[100:130, 0].sum()))


def test_a_replay_saved_while_play_went_on_resumes_after_the_rows_the_save_overwrote(tmp_path):
    ring = Ring(10 * 2, 2)
    for _ in range(25):
        ring.add(np.zeros((2, 15, 20, 64), np.int8), np.zeros((2, 8), np.uint8), np.zeros(2, bool), np.ones(2, bool), np.zeros(2, bool), np.zeros(2, np.uint8),
                 np.zeros(2, np.int32), np.zeros((2, NSC), np.float16))
    real = np.savez

    def slow(path, **kw):
        real(path, **kw)
        for _ in range(3):
            ring.add(np.zeros((2, 15, 20, 64), np.int8), np.zeros((2, 8), np.uint8), np.zeros(2, bool), np.ones(2, bool), np.zeros(2, bool), np.zeros(2, np.uint8),
                     np.zeros(2, np.int32), np.zeros((2, NSC), np.float16))
    np.savez = slow
    try:
        ring.save(tmp_path / "r.npz")
    finally:
        np.savez = real
    back = Ring(10 * 2, 2)
    back.load(tmp_path / "r.npz")
    assert back.t == 25 and back.lo() == 28 - 10 and Ring(10 * 2, 2).lo() == 0


def test_a_taken_star_is_named_from_terras_look_at_the_grab_not_from_the_vote(tmp_path):
    from scripts.one import Thinker
    me, _, _ = thinker_stub(tmp_path, held={2: ["big bobomb on the summit"]})
    named = Thinker.named.__get__(me)
    named(2, "Find the 8 Red Coins", 0)
    assert me.held_names[2] == ["find the 8 red coins"] and json.load(open(tmp_path / "held.json"))["2"] == ["find the 8 red coins"]
    named(2, "Big Bob-omb on the Summit", 1)
    named(2, "", 0)
    assert me.held_names[2] == ["find the 8 red coins"]


def test_act_values_learn_only_the_moves_actually_tried_toward_their_real_return():
    from couch.agent.one import NQ, OWN, q_index
    torch.manual_seed(0)
    net, th = Net("S", ctx=16), TwoHot()
    ring, _ = blank_ring(2, 121, cap=2 * 128)
    ring.jd[:] = True
    ring.h[:] = False
    ring.vp[:] = 0.0
    ring.att[40, 0], ring.att[60, 1] = 5, OWN
    ring.r[41:50, 0] = 1.0
    ring.r[61:66, 1] = -1.0
    bt = fetch(ring, np.zeros(2, int), np.arange(2), 120, "cpu", rng=np.random.default_rng(0))
    net.zero_grad()
    loss, st = train_loss(net, th, bt, P=8, w={t: 0.0 for t in TERMS} | {"q": 1.0}, S=4, KD=4, gen=torch.Generator().manual_seed(1))
    loss.backward()
    g = net.q[2].bias.grad
    moved = sorted(torch.nonzero(g).flatten().tolist())
    assert st["q_rows"] == 2 and {q_index(5), q_index(OWN)} <= set(moved) <= {q_index(5), q_index(OWN), NQ} and g[q_index(5)] < 0 < g[q_index(OWN)], (moved, st["q_rows"])
    assert all(float(p.grad.abs().sum()) == 0.0 for n_, p in net.named_parameters() if p.grad is not None and not n_.startswith("q."))


def test_terra_is_asked_until_the_agents_own_sense_catches_the_steps_it_verifies_then_only_at_the_audit_share():
    import collections
    from types import SimpleNamespace
    from scripts.one import Thinker
    me = SimpleNamespace(a=SimpleNamespace(ask_min=0.05), rng=np.random.default_rng(0), stats={}, rec=collections.deque(maxlen=40), prec=collections.deque(maxlen=40))
    ask = Thinker.ask.__get__(me)
    assert all(ask(0) for _ in range(50)) and all(ask(1) for _ in range(50))
    me.rec.extend([False] * 20)
    assert all(ask(0) for _ in range(50))
    me.rec.extend([True] * 40)
    me.prec.extend([True] * 40)
    quiet, claim = np.mean([ask(0) for _ in range(4000)]), np.mean([ask(1) for _ in range(4000)])
    assert 0.03 < quiet < 0.07 and 0.03 < claim < 0.07, (quiet, claim)
    me.prec.extend([False] * 20 + [True] * 20)
    assert 0.4 < np.mean([ask(1) for _ in range(4000)]) < 0.6


def test_the_frontier_keeps_its_best_places_fine_so_the_top_of_a_thing_is_not_folded_into_beside_it():
    import torch.nn.functional as F
    from couch.agent.one import Frontier
    fr = Frontier(cap=8)
    fr.delta, fr.fine, fr.q_fine, fr.hi = 0.85, 0.95, 0.1, 5.0
    base = F.normalize(torch.randn(16), dim=0)
    other = F.normalize(torch.randn(16), dim=0)
    other = F.normalize(other - (other @ base) * base, dim=0)
    near = F.normalize(0.9 * base + (1 - 0.9 ** 2) ** 0.5 * other, dim=0)
    x = np.zeros((1, 15, 20, 64), np.int8)
    fr.see(base[None], x, np.array([1.0]), np.zeros(1, int), 0)
    assert fr.see(near[None], x, np.array([1.0]), np.zeros(1, int), 1)[0] == 0 and fr.n == 1
    j = fr.see(near[None], x, np.array([9.0]), np.zeros(1, int), 2)[0]
    assert fr.n == 2 and j == 1 and fr.tight[1] and not fr.tight[0]
    assert fr.see(base[None], x, np.array([1.0]), np.zeros(1, int), 3)[0] == 0
    one = drv()
    g, anc, cos = np.array([1, 1]), np.zeros(2, bool), np.array([0.90, 0.97])
    arrive, _ = one.arrived(g, anc, cos, np.array([0.9, 0.0]), np.zeros(2), np.array([True, False]), 0.95, 0.85, tight=np.array([True, True]))
    loose, _ = one.arrived(g, anc, cos, np.array([0.9, 0.0]), np.zeros(2), np.array([True, False]), 0.95, 0.85)
    assert arrive.tolist() == [False, True] and loose.tolist() == [True, True]


def test_a_decision_is_coded_as_the_presses_it_made_in_the_practice_vocabulary():
    from couch.agent.one import STILL, STILLBIT, TEMPO, micro_codes, move_code
    pad = lambda stick, a=0, b=0, z=0: np.array([stick, a, b, z, 0, 0, 0, 0], np.uint8)
    p0 = np.stack([pad(STILL, a=1), pad(STILL, a=1, z=1), pad(3, a=1), pad(STILL), pad(STILL, a=1), pad(STILL, a=1)])
    p1 = np.stack([pad(STILL, z=1), pad(STILL), pad(3, z=1), pad(STILL, z=1), pad(STILL, a=1), pad(STILL, z=1)])
    has1 = np.array([True, True, True, True, True, False])
    got = micro_codes(p0, p1, has1).tolist()
    assert got == [move_code([1, 4], True) | TEMPO, 5 | STILLBIT, move_code([1, 4], False) | TEMPO, STILLBIT, 1 | STILLBIT, 1 | STILLBIT], got


def test_a_body_is_ready_to_try_only_where_its_own_act_values_know_a_better_move():
    from couch.agent.one import q_index, q_ready
    torch.manual_seed(0)
    net = Net("S", ctx=16)
    h = torch.randn(2, net.d)
    assert not q_ready(net, h, 0.15, 0.1).any()
    with torch.no_grad():
        net.q[2].bias[q_index(5)] = 0.5
    assert q_ready(net, h, 0.15, 0.1).all() and not q_ready(net, h, 0.15, 0.6).any()


def test_imagination_never_trains_the_policy_head_toward_its_own_output():
    torch.manual_seed(0)
    net, th = Net("S", ctx=16), TwoHot()
    ring, _ = blank_ring(2, 121, cap=2 * 128)
    ring.jd[:] = True
    ring.h[:] = False
    ring.vp[:] = 0.0
    bt = fetch(ring, np.zeros(2, int), np.arange(2), 120, "cpu", rng=np.random.default_rng(0))
    net.zero_grad()
    train_loss(net, th, bt, P=8, w=only("imag"), S=4, KD=4, gen=torch.Generator().manual_seed(1))[0].backward()
    moved = [p.grad.abs().sum() for p in list(net.pi.parameters()) + list(net.eff.parameters()) if p.grad is not None]
    assert float(sum(moved, torch.zeros(()))) == 0.0
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in net.dyn.parameters())


def test_each_life_records_its_own_coins_and_the_next_life_starts_from_none(tmp_path):
    lives = drv().Lives(tmp_path, 2)
    lives.coins[0] += 3
    lives.coins[1] += 1
    lives.end(0, 50, "death")
    lives.coins[0] += 2
    lives.end(0, 90, "death")
    lives.end(1, 90, "death")
    rows = [json.loads(l) for l in open(tmp_path / "lives.jsonl")]
    assert [(r["body"], r["coins"]) for r in rows] == [(0, 3), (0, 2), (1, 1)]


def credit_ring(T=241, n=2):
    ring = Ring(n * 256, n)
    x, a, sc, f = seq(T, n)
    for t in range(T):
        ring.add(x[:, t].numpy(), a[:, t].numpy(), f[:, t].numpy(), np.ones(n, bool), np.zeros(n, bool), np.zeros(n, np.uint8), np.zeros(n, np.int32), sc[:, t].numpy())
    ring.jd[:], ring.vp[:], ring.wp[:] = True, 0.0, 0.0
    return ring


def conf_of(ring, T=240, P=8):
    from couch.agent.one import confirm
    bt = fetch(ring, np.zeros(ring.n, int), np.arange(ring.n), T, "cpu", rng=np.random.default_rng(0))
    return confirm(bt, P, T), bt


def test_a_coin_credits_only_the_decisions_before_it_in_its_own_life_and_only_above_the_forecast():
    ring, P = credit_ring(), 8
    ring.reward(60, 0, 0.1, counter=True)
    (fol, won, near, conf), _ = conf_of(ring)
    c = conf[0].numpy()
    assert abs(float(fol[0, 59 - P]) - 1.0) < 1e-5 and abs(float(fol[0, 58 - P]) - 0.97) < 1e-5 and float(fol[0, 60 - P]) == 0.0
    assert c[59 - P] > c[50 - P] > c[30 - P] > 0 and (c[60 - P:] == 0).all() and float(conf[1].abs().sum()) == 0 and float(won.sum()) == 0
    ring.vp[:, 0] = 2.0
    assert float(conf_of(ring)[0][3].sum()) == 0
    ring.vp[:, 0] = np.nan
    assert float(conf_of(ring)[0][3].sum()) == 0
    ring.vp[:, 0] = 0.0
    ring.h[45, 0] = True
    assert float(conf_of(ring)[0][3][0, 44 - P]) == 0 and float(conf_of(ring)[0][3][0, 45 - P]) > 0
    ring.lid[40:, 0] = 1
    c2 = conf_of(ring)[0][3][0].numpy()
    assert (c2[:40 - P] == 0).all() and c2[59 - P] > 0


def test_a_death_within_six_seconds_takes_the_credit_back_and_surviving_earns_nothing():
    ring, P = credit_ring(), 8
    ring.reward(60, 0, 0.1, counter=True)
    ring.reward(90, 0, -1.0, death=True)
    ring.reward(150, 1, -1.0, death=True)
    (fol, won, near, conf), _ = conf_of(ring)
    assert float(conf[0, 30 - P:60 - P].sum()) == 0 and float(conf[0, 29 - P]) > 0 and float(fol[0, 40 - P]) > 0
    assert float(conf[1].sum()) == 0 and float(fol[1].abs().sum()) == 0


def test_a_life_that_took_the_star_is_imitated_most_where_the_star_was_least_expected_and_no_other_life_is():
    ring, P = credit_ring(), 8
    ring.lid[100:, 0] = 1
    ring.reward(200, 0, 50.0, counter=True)
    assert ring.win(200, 0) == 101 and ring.won[100:201, 0].all() and not ring.won[:100, 0].any() and not ring.won[201:, 0].any() and not ring.won[:, 1].any()
    ring.vp[:, 0] = 1e4
    ring.wp[100:120, 0], ring.wp[120:, 0] = 0.02, 0.9
    conf = conf_of(ring)[0][3]
    assert float(conf[0, :100 - P].sum()) == 0 and float(conf[1].sum()) == 0
    assert abs(float(conf[0, 110 - P]) - 0.49) < 0.002 and abs(float(conf[0, 130 - P]) - 0.05) < 0.002 and float(conf[0, 141 - P:].sum()) == 0
    ring.vp[:, 0] = 0.0
    assert float(conf_of(ring)[0][3][0, 110 - P]) == 5.0
    ring.vp[:, 0], ring.wp[:, 0] = 1e4, np.nan
    conf = conf_of(ring)[0][3]
    assert float(conf[0, 110 - P]) == 0.5 and float(conf[0, :100 - P].sum()) == 0 and float(conf[1].sum()) == 0


def test_the_policy_moves_only_on_decisions_a_real_event_confirmed_and_the_forecasts_learn_what_followed():
    torch.manual_seed(0)
    net, th = Net("S", ctx=16), TwoHot()
    ring = credit_ring()
    get = lambda: fetch(ring, np.zeros(2, int), np.arange(2), 240, "cpu", rng=np.random.default_rng(0))
    run = lambda k: train_loss(net, th, get(), P=8, w=only(k), S=4, KD=4, gen=torch.Generator().manual_seed(1))
    loss, st = run("pi")
    assert st["conf_rows"] == 0 and float(loss) == 0.0
    ring.reward(60, 0, 0.1, counter=True)
    net.zero_grad()
    loss, st = run("pi")
    loss.backward()
    assert st["conf_rows"] == 52 and float(loss) != 0.0
    moved = {n_.split(".")[0] for n_, p in net.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert moved == {"fast_w", "fast_b"}, moved

    def lp_rows():
        bt = get()
        with torch.no_grad():
            h = net(bt["x"][:, :240], bt["a"][:, :240], bt["sc"][:, :240], bt["f"][:, :240])
            from couch.agent.one import logp
            return logp(net.act(h, eff_of(bt["a"][:, :240])).float(), bt["a"][:, 1:241])
    before = lp_rows()
    sgd = torch.optim.SGD([net.fast_w, net.fast_b], lr=0.5)
    for _ in range(10):
        sgd.zero_grad()
        run("pi")[0].backward()
        sgd.step()
    d = lp_rows() - before
    assert float(d[0, 50:60].mean()) > 0.05 and float(d[0, 50:60].mean()) > 3 * abs(float(d[1, 50:60].mean()))
    net.zero_grad()
    with torch.no_grad():
        torch.nn.init.normal_(net.out[-1].weight, std=0.1)
    run("out")[0].backward()
    moved = {n_.split(".")[0] for n_, p in net.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert "out" in moved and "win" in moved and "blocks" in moved and "pi" not in moved and "fast_w" not in moved
    opt = torch.optim.Adam(list(net.out.parameters()) + list(net.win.parameters()), lr=1e-2)
    ring.lid[100:, 1] = 1
    ring.reward(230, 1, 50.0, counter=True)
    ring.win(230, 1)
    for _ in range(150):
        opt.zero_grad()
        run("out")[0].backward()
        opt.step()
    bt = get()
    with torch.no_grad():
        hh = net(bt["x"][:, :240], bt["a"][:, :240], bt["sc"][:, :240], bt["f"][:, :240])
        fo, wl = net.out(hh).float(), net.win(hh).float()[..., 0]
    from couch.agent.one import confirm, symlog
    fol, won, near, _ = confirm(bt, 8, 240)
    on = near.expand_as(fol) > 0
    assert float(torch.corrcoef(torch.stack([fo[:, 8:, 0][on], symlog(fol)[on]]))[0, 1]) > 0.6
    assert float(wl[:, 8:][won > 0].mean()) > float(wl[:, 8:][won == 0].mean()) + 1.0


def test_a_resumed_replay_keeps_no_old_targets_and_knows_its_star_lives_again():
    from scripts.one import own_terms
    ring = credit_ring()
    ring.lid[100:, 0] = 1
    ring.reward(200, 0, 50.0, counter=True)
    ring.reward(30, 1, 0.1, counter=True)
    ring.pp[:] = 0.5
    ring.wp[:] = np.nan
    assert own_terms(ring, 50.0) == 1
    assert ring.won[100:201, 0].all() and int(ring.won.sum()) == 101 and np.isnan(ring.vp).all() and np.isnan(ring.wp).all() and not ring.pp.any()
    ring.wp[:], ring.vp[:], ring.pp[:], ring.won[:] = 0.5, 0.25, 0.5, False
    assert own_terms(ring, 50.0) == 1 and int(ring.won.sum()) == 101 and (ring.vp[:241] == 0.25).all() and ring.pp[:241].all()


def way_rows(way, n, ticks, dark=(), lives=None, lay=0, seed=0):
    g = np.random.default_rng(seed)
    for t in ticks:
        lit = np.array([(t, i) not in dark for i in range(n)])
        way.add(g.normal(size=(n, way.h.shape[-1])).astype(np.float16), g.integers(0, 2, (n, CHUNK, 1 + NB)).astype(np.uint8),
                np.array([(lives(t, i) if lives else 0) * n + i for i in range(n)]), np.full(n, lay), lit, t * CHUNK)


def test_the_way_keeps_the_life_that_took_the_star_whole_and_links_no_two_lives_or_dark_gaps():
    from couch.agent.one import Way
    way = Way(2, 384, cap=200)
    way_rows(way, 2, range(40), dark={(25, 0)}, lives=lambda t, i: int(t >= 10))
    assert way.played == 79 and way.success(0, 30 * CHUNK + 1) == 20 and way.success(1, -1) == 0
    c = way.past[0]
    assert c["end"] == 1 and len(c["h"]) == 20 and c["link"].sum() == 18 and not c["link"][14] and not c["link"][-1] and (c["life"] == 2).all()
    H, P, key, link, won, end = way.rows(0)[:6]
    assert len(H) == 79 and won.sum() == 20 and (end >= 0).sum() == 1 and end[won][-1] == 1 and len(np.unique(key)) == 5
    same = key[:-1] == key[1:]
    assert not link[:-1][~same].any() and way.rows(1) is None
    assert way.ring(0)[0].size == 19 and way.ring(1)[0].size == 40


def test_the_way_survives_a_save_and_a_load_into_a_run_with_other_bodies(tmp_path):
    from couch.agent.one import Way
    way = Way(2, 384, cap=200)
    way_rows(way, 2, range(40), lives=lambda t, i: int(t >= 10))
    way.success(0, 35 * CHUNK)
    way.save(tmp_path / "way.npz")
    other = Way(5, 384, cap=200)
    other.load(tmp_path / "way.npz")
    a, b = way.rows(0), other.rows(0)
    assert other.played == way.played and len(other.past) == 3 and sum(c["end"] >= 0 for c in other.past) == 1
    assert len(a[0]) == len(b[0]) and a[4].sum() == b[4].sum() and a[3].sum() == b[3].sum() and sorted(a[5].tolist()) == sorted(b[5].tolist())
    small_cap = Way(2, 384, cap=64)
    way_rows(small_cap, 2, range(200))
    small_cap.past += other.past
    small_cap.save(tmp_path / "cut.npz")
    with np.load(tmp_path / "cut.npz") as z:
        assert (z["end"] >= 0).sum() == 1 and z["n"][z["end"] < 0].sum() <= 64


def test_the_value_learns_the_agent_s_own_pay_from_the_memory_and_the_loop_gets_its_weights():
    from couch.agent.one import GAMMA, Way
    torch.manual_seed(0)
    net, th = small(), TwoHot()
    way = Way(4, net.d, cap=2000)
    g = np.random.default_rng(0)
    place = g.normal(size=(3, net.d))
    for t in range(120):
        life, at = t // 60, np.zeros(4, int)
        if t % 60 == 59:
            at[(2 - life) % 4], at[(3 - life) % 4] = 1, 2
        way.add((place[at] + 0.05 * g.normal(size=(4, net.d))).astype(np.float16), np.zeros((4, CHUNK, 1 + NB), np.uint8), np.array([life * 4 + i for i in range(4)]), np.zeros(4), np.ones(4, bool), t * CHUNK)
        if t % 60 == 59:
            way.pay(t * CHUNK + 1, (3 - life) % 4, -1.0, death=True)
            way.success((2 - life) % 4, t * CHUNK)
    data = way.rows(0)
    assert way.val_fit(net, torch.device("cpu"), data, [net.dyn, net.dyn2], k=3, steps=0) is None
    out, st = way.val_fit(net, torch.device("cpu"), data, [net.dyn.float(), net.dyn2.float()], k=3, steps=400, bs=256, lr=1e-3)
    assert st["value_rows"] == 480 and abs(st["return_max"] - 50.0) < 1e-3
    net.v.load_state_dict(out)
    with torch.no_grad():
        v = net.values(torch.as_tensor(place).float(), th).mean(-1).numpy()
    assert v[1] > v[0] + 5.0 and v[2] < v[0] - 0.2
    assert not Way(4, net.d, cap=2000).start(torch.device("cpu"), net, val=20) and way.start(torch.device("cpu"), net, wm=0, val=20, k=3)
    way.job.join(300)
    st, parts = way.reads[0]
    assert set(parts) == {"v"} and st["rows"] == 480 and st["lives_with_the_event"] == 2 and st["deaths"] == 2 and "value_loss" in st


def test_the_wander_try_learns_its_direction_from_the_agent_s_own_held_runs_and_draws_evenly_before_that():
    from couch.agent.one import EDGE, Way
    torch.manual_seed(0)
    net = small()
    way = Way(2, net.d, cap=20000)
    g = np.random.default_rng(0)
    assert sorted({way.stick(torch.zeros(net.d), g) for _ in range(400)}) == sorted(EDGE)
    place = g.normal(size=(2, net.d))
    t, life = 0, 0
    for ep in range(260):
        s = EDGE[ep % 16]
        pad = np.zeros((2, CHUNK, 1 + NB), np.uint8)
        pad[..., 0] = s
        for j in range(10):
            way.add((place[0] + 0.05 * g.normal(size=(2, net.d))).astype(np.float16), pad, np.array([life * 2, life * 2 + 1]), np.zeros(2), np.ones(2, bool), t * CHUNK)
            t += 1
        if s == EDGE[5]:
            way.success(0, (t - 1) * CHUNK)
        rest = np.zeros((2, CHUNK, 1 + NB), np.uint8)
        rest[..., 0] = 12
        way.add(place[[1, 1]].astype(np.float16), rest, np.array([life * 2, life * 2 + 1]), np.zeros(2), np.ones(2, bool), t * CHUNK)
        t, life = t + 1, life + 1
    data = way.rows(0)
    runs = way.held(data, k=10)
    paid = [q for q in runs if q[3] > 1]
    assert len(runs) == 520 and len(paid) == 16 and all(q[2] == 5 and q[1] == -1 and q[4] == 10 for q in paid) and all(q[4] == 10 for q in runs) and sum(q[1] >= 0 for q in runs) == 504
    assert way.run_fit(net, torch.device("cpu"), data, [net.dyn.float(), net.dyn2.float()], k=10, steps=0) is None
    st = way.run_fit(net, torch.device("cpu"), data, [net.dyn.float(), net.dyn2.float()], k=10, steps=40)
    st = way.run_fit(net, torch.device("cpu"), data, [net.dyn.float(), net.dyn2.float()], k=10, steps=300, bs=256)
    assert st["held_runs"] == len(runs) and 0 < st["held_runs_that_speak"] <= 1 and way.qr is not None and way.vr is not None
    picks = [way.stick(torch.as_tensor(place[0]).float(), g) for _ in range(600)]
    assert set(picks) <= set(EDGE) and np.mean([p == EDGE[5] for p in picks]) > 0.3 and len(set(picks)) > 8


def test_one_round_of_learning_from_the_memory_reads_every_layer_s_rows_and_not_the_last_layer_s_alone():
    from couch.agent.one import Way
    net = small()
    way = Way(2, net.d, cap=4000)
    way_rows(way, 2, range(300), lay=0)
    way_rows(way, 2, range(300, 380), lives=lambda t, i: 1, lay=1, seed=1)
    assert len(way.rows(0)[0]) == 600 and len(way.rows(1)[0]) == 160 and len(way.rows()[0]) == 760
    assert way.start(torch.device("cpu"), net, val=5, k=3)
    way.job.join(300)
    st, parts = way.reads[0]
    assert st["rows"] == 760 and st["value_rows"] == 760 and set(way.reads) == {0} and "v" in parts


def test_the_world_model_learns_from_the_remembered_states_and_pads_and_predicts_them_better():
    from couch.agent.one import Way, pad32
    torch.manual_seed(0)
    net = small()
    way = Way(2, net.d, cap=6000)
    g = np.random.default_rng(0)
    drift = g.normal(size=(25, net.d)).astype(np.float32)
    h = g.normal(size=(2, net.d)).astype(np.float32)
    for t in range(600):
        pad = g.integers(0, 2, (2, CHUNK, 1 + NB)).astype(np.uint8)
        pad[:, :, 0] = g.integers(0, 25, (2, 1))
        way.add(h.astype(np.float16), pad, np.array([0, 1]), np.zeros(2), np.ones(2, bool), t * CHUNK)
        h = (0.8 * h + drift[pad[:, 0, 0]]).astype(np.float32)
    data = way.rows(0)
    before = None
    out, st = way.dyn_fit(net, torch.device("cpu"), data, k=3, steps=150, bs=256, lr=1e-3)
    H, P = torch.as_tensor(data[0]).float(), torch.as_tensor(data[1])
    q = torch.arange(0, 500, 7)
    def err(m):
        hh = H[q]
        with torch.no_grad():
            for j in range(3):
                hh = m(hh, pad32(P[q + j]).float())
        return float(((hh - H[q + 3]) ** 2).mean())
    before = err(net.dyn.float())
    net.dyn.load_state_dict(out["dyn"])
    assert st["world_model_rows"] > 1000 and err(net.dyn.float()) < 0.5 * before and set(out) == {"dyn", "dyn2"}


def test_the_way_keeps_pays_that_arrive_before_their_moment_and_moves_a_dark_moment_s_death_to_the_last_lit_one():
    from couch.agent.one import Way
    way = Way(2, 8, cap=200)
    way.pay(4, 0, 0.1)
    way_rows(way, 2, range(3), dark={(1, 1)})
    way.pay(4, 1, -1.0, death=True)
    assert abs(way.r[1, 0] - 0.1) < 1e-6 and way.dead[0, 1] and not way.dead[1, 1] and not way.owed


def test_a_goal_sentence_changes_nothing_until_its_vector_learns_and_then_only_what_reads_it():
    torch.manual_seed(0)
    net, th = Net("S", ctx=16), TwoHot()
    ring = credit_ring()
    ring.reward(60, 0, 0.1, counter=True)
    with torch.no_grad():
        net.words[:2] = torch.nn.functional.normalize(torch.randn(2, net.words.shape[1]), dim=-1)
    loss = lambda k: train_loss(net, th, fetch(ring, np.zeros(2, int), np.arange(2), 240, "cpu", rng=np.random.default_rng(0)), P=8, w=only(k), S=4, KD=4, gen=torch.Generator().manual_seed(1))[0]
    with torch.no_grad():
        torch.nn.init.normal_(net.out[-1].weight, std=0.1)
    plain = float(loss("out"))
    ring.gid[:, 0], ring.gid[:, 1] = 0, 1
    assert float(loss("out")) == plain and float(net.told(torch.tensor([0, 1, -1])).abs().sum()) == 0
    net.zero_grad()
    (loss("pi") + loss("out") + loss("prog")).backward()
    assert float(net.say.weight.grad.abs().sum()) > 0
    with torch.no_grad():
        torch.nn.init.normal_(net.say.weight, std=0.05)
        x, a, sc, f = seq(20)
        h = net(x, a, sc, f)
        g0, g1, none = net.told(torch.tensor([0, 0])), net.told(torch.tensor([1, 1])), net.told(torch.tensor([-1, -1]))
        assert float(none.abs().sum()) == 0 and float((g0 - g1).abs().sum()) > 0
        assert float((net.act(h[:, -1] + g0, None) - net.act(h[:, -1] + g1, None)).abs().max()) > 1e-4
        assert float((net.prog(h[:, -1] + g0) - net.prog(h[:, -1] + g1)).abs().max()) > 1e-5
        hs = h[:, -1]
        for o in list(net.dyn.outs) + list(net.dyn2.outs):
            torch.nn.init.normal_(o.weight, std=0.3)
        torch.nn.init.normal_(net.prog[-1].weight, std=1.0)
        _, _, s0 = plan(net, th, hs, n=16, k=3, pw=1.0, gen=torch.Generator().manual_seed(0))
        _, _, s1 = plan(net, th, hs, n=16, k=3, pw=1.0, gen=torch.Generator().manual_seed(0), say=g0)
    assert float(loss("out")) != plain and abs(s1["spread"] - s0["spread"]) > 1e-6


def test_a_star_life_is_filed_under_the_sentence_of_the_star_it_took_and_kept_lives_carry_it():
    from couch.agent.one import keep
    ring = credit_ring()
    ring.gid[:, 0], ring.gid[:, 1] = 0, 0
    ring.lid[100:, 0] = 1
    ring.reward(200, 0, 50.0, counter=True)
    assert ring.win(200, 0, 3) == 101
    assert (ring.gid[100:201, 0] == 3).all() and (ring.gid[:100, 0] == 0).all() and (ring.gid[201:241, 0] == 0).all() and (ring.gid[:241, 1] == 0).all()
    res = Ring(1024, 1)
    assert keep(res, ring, 120, 200, 0) == 81 and (res.gid[:81, 0] == 3).all() and res.won[:81, 0].all()
    from scripts.one import own_terms
    assert own_terms(ring, 50.0) == 1 and (ring.gid[100:201, 0] == 3).all()


def test_sentences_keep_their_rows_in_the_goal_table_and_a_known_sentence_needs_no_encoder():
    from scripts.one import tell
    net = small()
    asked = []

    def words(sentences, brief):
        asked.append(list(sentences))
        return torch.nn.functional.normalize(torch.arange(len(sentences) * net.words.shape[1], dtype=torch.float32).view(len(sentences), -1) + 1, dim=-1)
    known, ids = tell(net, [], ["Behind Chain Chomp's Gate", "Big Bob-omb on the Summit", "Behind Chain Chomp's Gate"], "the brief", words)
    assert known == ["Behind Chain Chomp's Gate", "Big Bob-omb on the Summit"] and ids.tolist() == [0, 1, 0] and len(asked) == 1 and len(asked[0]) == 2
    row0 = net.words[0].clone()
    known2, ids2 = tell(net, known, ["Big Bob-omb on the Summit"], "the brief", words)
    assert known2 == known and ids2.tolist() == [1] and len(asked) == 1
    known3, ids3 = tell(net, known, ["Find the 8 Red Coins", "Behind Chain Chomp's Gate"], "the brief", words)
    assert ids3.tolist() == [2, 0] and asked[-1] == ["Find the 8 Red Coins"] and torch.equal(net.words[0], row0) and float(net.words[2].abs().sum()) > 0 and float(net.words[3].abs().sum()) == 0


def test_the_teacher_works_on_each_bodys_own_goal_sentence_and_stops_at_its_token_budget(tmp_path):
    from types import SimpleNamespace
    from couch.agent.s2 import S2
    from scripts.one import pick_reviews
    me, plan0, plan1 = thinker_stub(tmp_path)
    me.goal_of = lambda i: "Big Bob-omb on the Summit" if i % 2 == 0 else "Behind Chain Chomp's Gate"
    assert [x["star"] for x in me.plan_for(0, 0)] == ["Big Bob-omb on the Summit"] and [x["star"] for x in me.plan_for(1, 0)] == ["Behind Chain Chomp's Gate"]
    me.goal_of = lambda i: "A star nobody listed"
    assert len(me.plan_for(0, 0)) == 2
    me.goal_of = lambda i: "Big Bob-omb on the Summit" if i % 2 == 0 else "Behind Chain Chomp's Gate"
    me.miles = {("big bobomb on the summit", "climb"): 0, ("behind chain chomps gate", "first stake pound"): 1}
    me.mile_hist = [(1, 40.0, 0)] * 6 + [(0, 20.0, 0)] * 2
    me.regroup()
    v = me.vote_miles()
    assert v[0] == 0 and v[1] == 1 and me.cur_mile == 1
    assert not S2.spent(SimpleNamespace(budget=0, tokens=10 ** 9, flying=5))
    assert not S2.spent(SimpleNamespace(budget=100000, tokens=40000, flying=1)) and S2.spent(SimpleNamespace(budget=100000, tokens=40000, flying=2)) and S2.spent(SimpleNamespace(budget=100000, tokens=80000, flying=0))
    from scripts.one import file_star
    ring = credit_ring()
    ring.gid[:] = 1
    ring.lid[100:, 0] = 1
    ring.reward(200, 0, 50.0, counter=True)
    ring.win(200, 0, 1)
    known = ["Behind Chain Chomp's Gate", "Big Bob-omb on the Summit"]
    assert file_star(ring, known, 0, 0, 240, "behind chain chomps gate") == 101 and (ring.gid[100:201, 0] == 0).all() and (ring.gid[:100, 0] == 1).all() and (ring.gid[201:241, 0] == 1).all()
    assert file_star(ring, known, 0, 0, 240, "a star not in the table") == 0 and (ring.gid[100:201, 0] == 0).all() and (ring.gid[:241, 1] == 1).all()
    cand = [(0, 1, 0, 900, 0), (1, 1, 0, 900, 0), (2, 1, 0, 900, 0), (3, 1, 0, 900, 0)]
    spans = {(0, 1): (0, 900, 0.0, "death", 2.0, 0), (1, 1): (0, 900, 0.0, "death", 0.0, 3), (2, 1): (0, 900, 0.0, "death", 0.0, 0), (3, 1): (0, 900, 0.0, "death", 0.0, 0)}
    rng = np.random.default_rng(0)
    assert len(pick_reviews(cand, spans, 8, rng)[2]) == 4
    assert sorted(q[0] for q in pick_reviews(cand, spans, 8, rng, True)[2]) == [0, 1]


def test_search_counts_the_forecast_of_counter_events_along_each_imagined_future_and_the_forecast_learns_on_imagined_states():
    net, th = small(), TwoHot()
    torch.manual_seed(0)
    with torch.no_grad():
        torch.nn.init.normal_(net.out[-1].weight, std=2.0)
        for o in list(net.dyn.outs) + list(net.dyn2.outs):
            torch.nn.init.normal_(o.weight, std=0.3)
        h = net(*seq(4))[:, -1]
        _, _, s0 = plan(net, th, h, n=16, k=3, gen=torch.Generator().manual_seed(0))
        _, _, s1 = plan(net, th, h, n=16, k=3, gen=torch.Generator().manual_seed(0), fw=0.5)
        hh = h.repeat_interleave(4, 0)
        net.out[-1].bias[0] = 3.0
        lo = plan(net, th, h, n=16, k=3, gen=torch.Generator().manual_seed(0), fw=0.5, path=True)[2]["path"]
    assert abs(s1["spread"] - s0["spread"]) > 1e-3 and lo.shape[:2] == (2, 3)
    ring = credit_ring()
    ring.reward(60, 0, 0.1, counter=True)
    net2 = Net("S", ctx=16)
    with torch.no_grad():
        for o in list(net2.dyn.outs):
            torch.nn.init.normal_(o.weight, std=0.3)
        torch.nn.init.normal_(net2.out[-1].weight, std=0.1)
    bt = fetch(ring, np.zeros(2, int), np.arange(2), 240, "cpu", rng=np.random.default_rng(0))
    net2.zero_grad()
    train_loss(net2, th, bt, P=8, w=only("imag"), S=8, KD=4, gen=torch.Generator().manual_seed(1))[0].backward()
    assert float(net2.out[-1].weight.grad[0].abs().sum()) > 0 and float(net2.dyn.outs[0].weight.grad.abs().sum()) > 0


def test_a_run_that_would_leave_the_box_short_of_memory_does_not_start_and_a_replay_loads_without_a_second_copy(tmp_path):
    from couch.agent.one import mem_gb, npz_memmap, ring_gb
    one = drv()
    ram, shm = mem_gb()
    assert ram > 0 and shm > 0 and 30 < ring_gb(1_800_000) < 45
    with pytest.raises(SystemExit, match="not started"):
        one.play(one.play_args(["--run", str(tmp_path / "r"), "--ckpt", "fresh:S", "--mem-floor", "100000", "--envs", "2"]))
    ring = credit_ring()
    ring.reward(60, 0, 0.1, counter=True)
    ring.save(tmp_path / "ring.npz")
    assert np.array_equal(npz_memmap(tmp_path / "ring.npz", "x"), ring.x) and isinstance(npz_memmap(tmp_path / "ring.npz", "x"), np.memmap)
    back = Ring(2 * 256, 2)
    back.load(tmp_path / "ring.npz")
    assert back.t == ring.t and np.array_equal(back.x, ring.x) and np.array_equal(back.cnt, ring.cnt) and np.array_equal(back.a, ring.a)
    small_ring = Ring(2 * 128, 2)
    small_ring.load(tmp_path / "ring.npz")
    assert not small_ring.x.any()


def test_what_was_learned_before_is_held_at_the_start_networks_reading_and_a_new_sentence_is_not():
    import copy
    torch.manual_seed(0)
    net, th = Net("S", ctx=16), TwoHot()
    with torch.no_grad():
        for m in (net.prog, net.ev, net.adv, net.place, net.pi):
            torch.nn.init.normal_(m[-1].weight, std=0.3)
        net.words[:2] = torch.nn.functional.normalize(torch.randn(2, net.words.shape[1]), dim=-1)
    parent = copy.deepcopy(net)
    ring = credit_ring()
    get = lambda: fetch(ring, np.zeros(2, int), np.arange(2), 240, "cpu", rng=np.random.default_rng(0))
    run = lambda k, **kw: train_loss(net, th, get(), P=8, w=only(k) | kw, S=4, KD=4, gen=torch.Generator().manual_seed(1), parent=parent)
    assert float(run("hold")[0]) < 1e-6 and float(train_loss(net, th, get(), P=8, w=only("hold"), S=4, KD=4)[0]) == 0.0
    with torch.no_grad():
        net.prog[-1].bias += 1.0
        net.pi[-1].bias[3] += 2.0
    net.zero_grad()
    loss = run("hold")[0]
    loss.backward()
    assert float(loss) > 0.9 and float(net.prog[-1].bias.grad) > 0 and float(net.pi[-1].bias.grad[3]) > 0 and (net.fast_b.grad is None or float(net.fast_b.grad.abs().sum()) == 0)
    with torch.no_grad():
        net.pi[-1].bias[3] -= 2.0
    base = float(run("hold")[0])
    net.zero_grad()
    run("imag", hold=1.0)[0].backward()
    g0 = float(net.prog[-1].bias.grad)
    ring.gid[:, :] = 1
    assert base > 0.9 and abs(float(run("hold", taught=[0])[0]) - base) < 1e-6 and abs(float(run("hold", taught=[1], hold_taught=0.0)[0])) < 1e-6
    ring.gid[:, 0] = 0
    part = float(run("hold", taught=[1], hold_taught=0.25)[0])
    assert abs(part - 0.625 * base) < 1e-4
    net.zero_grad()
    run("imag", hold=1.0, taught=[0, 1], hold_taught=0.0)[0].backward()
    assert g0 > 0 and (net.prog[-1].bias.grad is None or abs(float(net.prog[-1].bias.grad)) < 1e-9)
    with torch.no_grad():
        net.prog[-1].bias -= 1.0
        net.pi[-1].bias[3] += 2.0
    whole = float(run("hold")[0])
    ring.lid[100:, 0] = 1
    ring.reward(200, 0, 50.0, counter=True)
    ring.win(200, 0)
    ring.wp[:, 0] = np.nan
    assert 0.2 * whole < float(run("hold")[0]) < whole - 0.01


def test_credit_pairs_each_drawn_pad_with_what_followed_it():
    from couch.agent.one import Credit, pad32
    g = np.random.default_rng(0)
    n, d, H, L, T = 3, 5, 4, 2, 40
    cr = Credit(d, n, torch.device("cpu"), horizon=H, late=L, rho=0.3, pw=2.0)
    h = torch.as_tensor(g.normal(size=(T, n, d)).astype(np.float32))
    pad = np.concatenate([g.integers(0, 25, (T, n, 1)), g.integers(0, 2, (T, n, NB))], -1).astype(np.uint8)
    p = torch.as_tensor(g.uniform(0.01, 0.99, (T, n, NA)).astype(np.float32))
    made = g.random((T, n)) < 0.5
    lid = np.zeros((T, n), int)
    lid[21:, 0] = 1
    lid[30:, 1] = 1
    phis = np.cumsum(g.normal(size=(T, n)), 0).astype(np.float32)
    coins, deaths = {(9, 2): 0.1, (12, 2): 0.2}, {(19, 0): -1.0}
    for t in range(T):
        cr.see(t, h[t], pad[t], p[t], made[t], lid[t], phis[t])
        if t == 10:
            cr.pay(9, 2, 0.1)
        if t == 12:
            cr.pay(12, 2, 0.2)
        if t == 21:
            cr.pay(19, 0, -1.0, death=True)
            cr.pay(1, 1, 5.0)
    S, xy, G, Tn, cnt = 0, 0, 0, 0, 0
    for t in range(T - H - L):
        for i in np.flatnonzero(made[t]):
            pay = sum(v for (k, b), v in coins.items() if b == i and t <= k < t + H)
            dead = any(b == i and t <= k < t + H for (k, b) in deaths)
            if lid[t + H, i] != lid[t, i] and not dead:
                continue
            y = pay + (-1.0 if dead else 2.0 * float(phis[t + H, i] - phis[t, i]))
            x = torch.cat([h[t, i], torch.ones(1)]).double()
            c = (pad32(torch.as_tensor(pad[t, i]).long()) - p[t, i]).double()
            S, xy, G, Tn, cnt = S + torch.outer(x, x), xy + x * y, G + torch.outer(c, x) * y, Tn + torch.einsum("i,j,k->ijk", c, x, x), cnt + 1
    s = cr.s
    assert s["n"] == cnt and cnt > 20
    for a, b in ((s["S"], S), (s["xy"], xy), (s["G"], G), (s["T"], Tn)):
        assert torch.allclose(a, b, atol=1e-6)
    assert int(made[21 - H:21, 0].sum()) > 0 and int((made[30 - H:30, 1]).sum()) > 0
    W, b, st = Credit(d, n, torch.device("cpu"), horizon=H, late=L).solve(1.0, others=[{"S": S, "xy": xy, "G": G, "T": Tn, "n": 2000}])
    eye = torch.eye(d + 1, dtype=torch.float64)
    w = torch.linalg.solve(S + 2.0 * eye, xy)
    A = torch.linalg.solve(S / 2000 + 0.3 * eye, (G - torch.einsum("ijk,k->ij", Tn, w)).T).T
    assert torch.allclose(W.double(), A[:, :d], atol=1e-4) and torch.allclose(b.double(), A[:, d], atol=1e-4) and st["pooled"] == 2000
