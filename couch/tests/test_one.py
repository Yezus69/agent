import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from couch.agent.one import (AWAY, BINS, DARK, DEPTH, EARLY, EASE, EFF, EVENTS, FAR, FIELDS, GRID, HOP, HORIZONS, INTENT, K, LAGS, LEAD, NA, NB, NMEM, NSC, OUTCOMES, REACH, SETTLE, SPAN, STAY, STICK, UNIT, WAYS, WORLD, Cache,
                             Kept, Net, Tape, TwoHot, depth_loss, depths, eased, forecast_loss, forecast_pairs, kl_probs, load_net, logp, logp_probs, mem_tick, outcomes, parts, pick_windows,
                             policy, probs, reach_worth, read_window, returns, rewards, rl_loss, sample, scenes, stack_windows, step, strides, tell_loss, unroll, vtrace)

PRICES = dict(objective=50.0, progress=0.1, hurt=0.2, death=1.0)
STILL_PAD = np.array([12] + [0] * NB, np.uint8)


def tick(tp, t, pad=None, lid=0, lit=True, fresh=True, received=True, settled=None, first=False, tok=None, since=0, way=0, left=0):
    n = tp.n
    tp.open(t)
    tp.fill(t, np.zeros((n, *GRID, K), np.int8) if tok is None else tok, np.tile(STILL_PAD, (n, 1)) if pad is None else pad, np.full((n, NA + 1), 0.5, np.float16),
            np.zeros((n, NMEM), np.float16), np.zeros((n, NSC), np.float16), np.full(n, first), np.full(n, lit), np.full(n, fresh), np.full(n, lid, np.int32),
            np.full(n, since, np.uint8), np.full(n, received), settled, np.full(n, way, np.uint8), np.full(n, left, np.uint8))


def window(tp, body, s, T, P):
    return {k: torch.as_tensor(v) for k, v in stack_windows([read_window(tp, body, s, T, P)]).items()}


def random_window(B, L, seed=0):
    g = torch.Generator().manual_seed(seed)
    pad = torch.cat([torch.randint(0, STICK, (B, L, 1), generator=g), torch.randint(0, 2, (B, L, NB), generator=g)], -1).to(torch.uint8)
    return dict(tok=torch.randint(-127, 128, (B, L, *GRID, K), generator=g, dtype=torch.int8), pad=pad, sc=torch.rand(B, L, NSC, generator=g), first=torch.zeros(B, L, dtype=torch.bool),
                m0=0.1 * torch.randn(B, NMEM, generator=g), lit=torch.ones(B, L, dtype=torch.bool), ok=torch.ones(B, L, dtype=torch.bool), cut=torch.zeros(B, L, dtype=torch.bool),
                lid=torch.zeros(B, L, dtype=torch.long), fresh=torch.rand(B, L, generator=g) < 0.4, since=torch.randint(0, 9, (B, L), generator=g), mu=torch.full((B, L, NA + 1), 0.25),
                ev=torch.zeros(B, L, len(EVENTS)), pg=torch.ones(B, dtype=torch.bool), age=torch.full((B, 3), -1),
                way=torch.randint(0, 2 * WAYS, (B, L), generator=g).to(torch.uint8), left=torch.randint(0, REACH + 1, (B, L), generator=g).to(torch.uint8))


def lively(net):
    """A fresh network starts with a silent memory and button history; give them weight so a test can see them."""
    torch.manual_seed(1)
    for p in (net.mem_out.weight, net.eff.weight, net.hold_b, net.fast_w, net.v[-1].weight):
        torch.nn.init.normal_(p, std=0.1)
    return net


def test_vtrace_on_policy_equals_lambda_return_and_stops_at_terminal():
    r = torch.tensor([[1.0, 0.0, 2.0, 0.0]])
    v = torch.tensor([[0.5, 0.4, 0.3, 0.2, 9.0]])
    disc = torch.tensor([[0.9, 0.9, 0.0, 0.9]])
    vs, _ = vtrace(v, r, disc, torch.ones_like(r), lam=1.0)
    g2 = 2.0
    g1 = 0.0 + 0.9 * g2
    g0 = 1.0 + 0.9 * g1
    g3 = 0.0 + 0.9 * 9.0
    assert torch.allclose(vs, torch.tensor([[g0, g1, g2, g3]]))


def test_the_actor_one_tick_at_a_time_and_the_learner_over_a_window_compute_the_same_state():
    net = lively(Net("S", ctx=16)).eval()
    n, L = 2, 40
    bt = random_window(n, L)
    bt["first"][0, 23] = True
    cache, m, states, memories = Cache(net, n, "cpu", dtype=torch.float32), bt["m0"].clone(), [], []
    for t in range(1, L):
        h, m, was = mem_tick(net, step(net, cache, bt["tok"][:, t], bt["pad"][:, t - 1], bt["sc"][:, t], bt["first"][:, t]), m, bt["first"][:, t])
        states.append(h)
        memories.append(was)
    with torch.no_grad():
        trained = unroll(net, bt)
    played = torch.stack(states, 1)
    assert trained.shape == (n, L, net.d) and not trained[:, 0].any()
    assert torch.allclose(trained[:, 1:], played, atol=2e-4)
    assert not memories[22][0].any() and memories[22][1].any() and memories[21][0].any()
    fresh = {k: (v[:1, 22:].clone() if k not in ("m0", "age", "pg") else v[:1].clone()) for k, v in bt.items()}
    with torch.no_grad():
        alone = unroll(net, fresh)
    assert torch.allclose(alone[:, 1:], trained[:1, 23:], atol=2e-4)
    assert not torch.allclose(played[:, -1], played[:, -2], atol=1e-2)
    ef, since = torch.rand(n, EFF * NB), torch.tensor([3, 0])
    assert torch.allclose(net.act(trained[:, -1], ef, since), net.act(played[:, -1], ef, since), atol=2e-3)


def test_a_checkpoint_from_before_the_unification_plays_as_it_did_at_a_lifes_start(tmp_path):
    net = lively(Net("S", floor=0.002))
    old = {k: v.clone() for k, v in net.state_dict().items() if not k.startswith(WORLD + DEPTH + INTENT)}
    old.update({"rs_pi.weight": torch.randn(512, 3), "rs_pi.bias": torch.randn(512), "rs_v.weight": torch.randn(net.d, 3), "rs_v.bias": 0.1 * torch.randn(net.d),
                "v.2.weight": 0.1 * torch.randn(2 * BINS, 512), "v.2.bias": torch.randn(2 * BINS), "reach.0.weight": torch.randn(4, 4), "wm.0.weight": torch.randn(4, 4),
                "q.0.weight": torch.randn(4, 4), "nov.w1": torch.randn(4, 4)})
    cfg = {"size": "S", "ctx": 256, "onpolicy": True, "button_floor": 0.002}
    torch.save({"cfg": cfg, "net": old, "rl_updates": 7}, tmp_path / "old.pt")
    new, state, fresh = load_net(tmp_path / "old.pt", "cpu")
    assert new.floor == 0.002 and state["rl_updates"] == 7 and fresh and all(k.startswith(WORLD + DEPTH + INTENT) for k in fresh)
    h, ef, since = torch.randn(5, net.d), torch.rand(5, EFF * NB), torch.tensor([0, 1, 4, 9, 40])
    y = F.gelu(F.linear(h, old["pi.0.weight"], old["pi.0.bias"]) + F.linear(ef, old["eff.weight"], old["eff.bias"]) + old["rs_pi.bias"])
    pad = F.linear(y, old["pi.2.weight"], old["pi.2.bias"]) + 4 * torch.tanh((h @ old["fast_w"].T + old["fast_b"]) / 4)
    sw = F.linear(y, old["sw.weight"], old["sw.bias"]) + torch.where(since > 0, old["hold_b"][since.clamp(1, 32) - 1], 0.0)[:, None]
    assert torch.allclose(new.act(h, ef, since), torch.cat([pad, sw], -1), atol=1e-4)
    value = F.linear(F.gelu(F.linear(h + old["rs_v.bias"], old["v.0.weight"], old["v.0.bias"])), old["v.2.weight"][:BINS], old["v.2.bias"][:BINS])
    assert torch.allclose(new.v(h), value, atol=1e-4)
    torch.save({"cfg": cfg | {"objective_prices": [50.0, 0.0]}, "net": old}, tmp_path / "events.pt")
    two_heads, _, fresh = load_net(tmp_path / "events.pt", "cpu")
    assert "v.2.weight" in fresh and not two_heads.v[-1].weight.any()
    torch.save({"cfg": {"size": "S", "ctx": 256}, "net": old}, tmp_path / "fixed.pt")
    with pytest.raises(SystemExit, match="learned hold"):
        load_net(tmp_path / "fixed.pt", "cpu")
    torch.save({"cfg": net.cfg, "net": net.state_dict(), "updates": 3}, tmp_path / "new.pt")
    again, state, fresh = load_net(tmp_path / "new.pt", "cpu")
    assert not fresh and again.floor == 0.002 and all(torch.equal(v, again.state_dict()[k]) for k, v in net.state_dict().items())


def test_pay_at_a_row_credits_the_pad_before_it(tmp_path):
    T = 6
    tp = Tape(tmp_path / "t", 1, 64, create=True)
    for t in range(EFF + T + 1):
        tick(tp, t)
    hit = EFF + 3
    assert tp.pay(hit, 0, EVENTS.index("objective")) and tp.pay(hit, 0, EVENTS.index("progress"), 2)
    bt = window(tp, 0, EFF, T, EFF)
    net = Net("S")
    q = parts(net, TwoHot(), bt, torch.zeros(1, EFF + T + 1, net.d), EFF, PRICES, 0.99)
    assert q["r"][0].nonzero().flatten().tolist() == [hit - EFF - 1] and abs(float(q["r"][0, hit - EFF - 1]) - 50.2) < 1e-4
    assert q["valid"].all() and (q["disc"] == 0.99).all()


def test_end_cuts_the_death_row_and_drops_the_rest_of_that_life(tmp_path):
    tp = Tape(tmp_path / "t", 1, 64, create=True)
    for t in range(EFF + 10):
        tick(tp, t, lid=0 if t < EFF + 9 else 1)
    tp.end(EFF + 4, EFF + 9, 0)
    assert np.asarray(tp.cut)[:, 0].nonzero()[0].tolist() == [EFF + 4]
    assert np.asarray(tp.ok)[EFF:EFF + 10, 0].tolist() == [True] * 5 + [False] * 4 + [True]
    bt = window(tp, 0, EFF, 9, EFF)
    net = Net("S")
    q = parts(net, TwoHot(), bt, torch.zeros(1, EFF + 10, net.d), EFF, PRICES, 0.9)
    assert q["r"][0].tolist() == [0, 0, 0, -1.0, 0, 0, 0, 0, 0]
    assert q["valid"][0].tolist() == [True] * 4 + [False] * 5 and q["disc"][0, 3] == 0 and q["disc"][0, 2] == 0.9


def test_the_one_reward_is_the_tapes_screen_events_at_the_learners_prices():
    ev = torch.tensor([[[1.0, 0, 0], [0, 3, 0], [0, 0, 2], [0, 0, 0]]])
    cut = torch.tensor([[False, False, False, True]])
    assert torch.allclose(rewards(ev, cut, PRICES), torch.tensor([[50.0, 0.3, -0.4, -1.0]]))
    assert not rewards(ev, cut, dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0)).any()
    r = returns(np.array([0.0, 0.0, 5.0, 0.0, 7.0]), np.array([False, False, False, True, False]), np.zeros(5, int), 1.0)
    assert r.tolist() == [5.0, 5.0, 0.0, 0.0, 0.0]


def test_delayed_counter_credit_keeps_play_between_award_and_confirmation(tmp_path):
    from couch.agent.hud import Ledger

    tape = Tape(tmp_path / "t", 1, 64, create=True)
    hud = Ledger(1, star_hold=2, star_sure=12)
    amounts, readiness = [], []
    pad = np.tile(STILL_PAD, (1, 1))
    for t in range(26):
        tape.open(t)
        total = int(t >= 3) + int(t >= 7)
        dark = 10 <= t < 12
        for i, row, kind, amount in hud.step(t, [0], [total], [False], [dark]):
            assert kind == "star"
            amounts.append((row, amount))
            assert tape.pay(row, i, EVENTS.index("objective"))
        pad[0, 1] = t == 9
        tape.fill(t, np.zeros((1, *GRID, K), np.int8), pad, np.zeros((1, NA + 1)), np.zeros((1, NMEM)), np.zeros((1, NSC)), [t == 12], [not dark], [True], [int(t >= 12)], [0], [True],
                  settled=hud.settled(t, 0))
        readiness.append(tape.ready().copy())
    assert amounts == [(3, 1), (7, 1)]
    assert readiness[18] == 3 and readiness[-1] > 12
    assert tape.ok[:tape.t, 0].all() and not tape.cut[:tape.t, 0].any()
    assert tape.pad[9, 0, 1] and tape.lid[9, 0] == 0 and tape.lid[12, 0] == 1
    assert tape.ev[:tape.t, 0, 0].nonzero()[0].tolist() == [3, 7] and not tape.ev[12:tape.t].any()
    r = returns(50.0 * np.asarray(tape.ev[:tape.t, 0, 0], np.float32), tape.cut[:tape.t, 0], tape.lid[:tape.t, 0], 1.0, tape.ok[:tape.t, 0])
    assert r[2] == 100 and r[6] == 50 and r[7] == 0
    reopened = Tape(tmp_path / "t")
    assert reopened.native and reopened.ready() == readiness[-1]


def test_objective_rebound_needs_a_new_session_record():
    from couch.agent.hud import Ledger

    hud = Ledger(1, star_hold=2, star_sure=4)
    awards = []
    for t, count in enumerate(np.repeat([1, 0, 1, 2, 0, 1], 6)):
        if t in (0, 24):
            hud.reset([True])
        awards.extend(hud.step(t, [0], [count], [False], [False], with_levels=True))
        if t == 11:
            assert hud.star_ref[0] == 0
        if t == 15:
            assert hud.settled(t, 0) == [14]
    assert awards == [(0, 18, "star", 2), (0, 30, "star", 1)]


def test_a_count_read_before_the_session_settled_is_not_a_gain_later():
    from couch.agent.hud import Ledger

    hud = Ledger(1, star_hold=2, star_sure=8)
    hud.reset([True])
    awards = []
    for t, count in enumerate(np.r_[np.repeat(1, 5), np.repeat(0, 20), np.repeat(1, 20), np.repeat(2, 20)]):
        awards.extend(hud.step(t, [0], [count], [False], [False], with_levels=True))
    assert awards == [(0, 45, "star", 2)]


def test_unconfirmed_counter_only_holds_its_own_replay_until_wrap(tmp_path):
    from couch.agent.hud import Ledger

    hud = Ledger(2, star_hold=2, star_sure=300)
    tape = Tape(tmp_path / "t", 2, 256, create=True)
    for t in range(200):
        tape.open(t)
        hud.step(t, [0, 0], [int(t >= 4), 0], [True, True], [False, False])
        tape.fill(t, np.zeros((2, *GRID, K), np.int8), np.tile(STILL_PAD, (2, 1)), np.zeros((2, NA + 1)), np.zeros((2, NMEM)), np.array([[0] * NSC, [1] * NSC]), [False] * 2, [True] * 2,
                  [True] * 2, [0, 0], [0, 0], [True, True], settled=hud.settled(t, t - tape.c + 1))
    assert np.array_equal(tape.ready(), [4, 198])
    picks = pick_windows([tape], np.random.default_rng(41), 32, 8, EFF)
    assert {b for _, b, _ in picks} == {1} and all(s - EFF >= 64 and s + 8 < 198 for _, _, s in picks)
    batch = stack_windows([read_window(tp, b, s, 8, EFF) for tp, b, s in picks])
    assert (batch["sc"] == 1).all() and batch["tok"].shape == (32, EFF + 9, *GRID, K) and batch["m0"].shape == (32, NMEM)
    assert hud.settled(469, 206) == [468, 468]


def test_counter_and_death_sources_stay_unsettled_across_darkness():
    from couch.agent.climb import Sense
    from couch.agent.hud import Ledger

    hud, death = Ledger(1, star_hold=3, star_sure=6), Sense(1, 0.1)
    events, awards = [], []
    for t in range(85):
        dark = 10 <= t < 22
        events.extend(death.step(t, [dark], [4 if t < 10 else 3], np.ones((1, 2)), [t == 0]))
        awards.extend(hud.step(t, [0], [int(t >= 7)], [False], [dark]))
        if 7 <= t < 27:
            assert hud.settled(t, 0)[0] <= 7 or bool(awards)
        if 10 <= t < 82:
            assert death.sure(0, t) == 10 and death.sure(0, t, oldest=11) == t + 1
    assert awards == [(0, 7, "star", 1)]
    assert [(e["kind"], e["a"]) for e in events] == [("death", 10)]
    assert death.sure(0, 84) == 85


def test_switch_choice_matches_its_recorded_probabilities_and_starts_at_a_quarter():
    torch.manual_seed(1)
    net = Net("S").eval()
    h, e = torch.randn(4000, net.d), torch.zeros(4000, EFF * NB)
    with torch.no_grad():
        lg = net.act(h, e)
        pad, sw = sample(lg)
        assert abs(float(sw.float().mean()) - 0.25) < 0.03
        assert torch.allclose(logp(lg, pad, sw), logp_probs(probs(lg), pad, sw), atol=1e-4)
        assert torch.allclose(logp(lg[:1], pad[:1], torch.tensor([False])), torch.log(torch.tensor([0.75])), atol=1e-3)
        assert (kl_probs(probs(lg), lg).abs() < 1e-5).all()
        loose = policy(lg, 0.2)[1]
        assert loose.min() >= 0.2 and loose.max() <= 0.8


def test_hold_bias_reproduces_the_four_tick_clock_and_ignores_unknown_holds():
    net = Net("S")
    with torch.no_grad():
        net.hold_b.copy_(torch.tensor([-8.0] * 3 + [8.0] * 29))
        net.sw.weight.zero_()
        net.sw.bias.zero_()
        h = torch.randn(6, net.d)
        s = policy(net.act(h, torch.zeros(6, EFF * NB), torch.tensor([1, 2, 3, 4, 9, 0])))[2]
    assert (s[:3] < 0.011).all() and (s[3:5] > 0.989).all() and abs(float(s[5]) - 0.5) < 1e-3


def test_a_pad_something_else_held_or_drew_teaches_the_switch_nothing():
    torch.manual_seed(3)
    L, P = EFF + 5, EFF
    bt = random_window(1, L)
    bt["fresh"][:] = False
    bt["mu"][0, P, NA] = 0.005
    net, th = lively(Net("S")), TwoHot()
    h = torch.randn(1, L, net.d)
    q = parts(net, th, bt, h, P, PRICES, 0.99)
    assert abs(float(q["lp"][0, 0]) - float(torch.log(torch.tensor(0.99)))) < 1e-3
    assert abs(float(q["lp"][0, 1]) - float(torch.log(1 - policy(q["lg"][0, 1])[2]))) < 1e-5 and float(q["lp"][0, 1]) < -0.02
    grad, = torch.autograd.grad(q["lp"][0, 0], net.sw.bias, retain_graph=True)
    assert grad.abs().sum() == 0
    held = probs(q["lg"]).detach()
    held[0, 0, NA] = 0.005
    assert float(kl_probs(held, q["lg"])[0, 0].abs()) < 1e-5 and float(kl_probs(held, q["lg"] + 1.0)[0, 0]) > 0


def test_forecast_pairs_never_cross_a_death_a_restart_a_dropped_pad_or_a_dark_end():
    B, P, T = 7, 2, 20
    L = P + T + 1
    bt = dict(lid=torch.zeros(B, L, dtype=torch.long), cut=torch.zeros(B, L, dtype=torch.bool), ok=torch.ones(B, L, dtype=torch.bool), first=torch.zeros(B, L, dtype=torch.bool),
              lit=torch.ones(B, L, dtype=torch.bool))
    bt["cut"][1, 6] = True
    bt["lid"][2, 7:] = 1
    bt["ok"][3, 5] = False
    bt["first"][4, 7] = True
    bt["lit"][5, 6] = False
    bt["lit"][6, 4] = False
    rows = torch.full((B, 1), 4)
    at, valid = forecast_pairs(bt, P, rows)
    assert at[0, 0].tolist() == [4 + k for k in HORIZONS] and HORIZONS == (1, 2, 4, 8, 16)
    assert valid[:, 0].tolist() == [[True] * 5, [True, True, False, False, False], [True, True, False, False, False], [True, False, False, False, False],
                                    [True, True, False, False, False], [True, False, True, True, True], [False] * 5]
    late = forecast_pairs(bt, P, torch.full((B, 1), L - 3))[1]
    assert late[0, 0].tolist() == [True, True, False, False, False]


def test_the_forecast_teaches_the_body_the_reward_teaches_only_the_policy_and_critic_and_the_anchor_alone_ties_them():
    torch.manual_seed(0)
    net, th = lively(Net("S", ctx=32)), TwoHot()
    P, T = EFF, 20
    bt = random_window(2, P + T + 1)
    bt["ev"][0, P + 5, 0] = 1
    h = unroll(net, bt)
    loss, st = forecast_loss(net, h, bt, P, anchors=6)
    body = dict(eyes=net.enc[0].weight, brain=net.blocks[0].qkv.weight, memory=net.mem.weight_hh_l0, action_in=net.inp_a.weight, forecaster=net.roll.weight_ih, decoder=net.dec.c3.weight)
    heads = dict(policy=net.pi[2].weight, critic=net.v[2].weight)
    grads = torch.autograd.grad(loss, list(body.values()) + list(heads.values()), allow_unused=True, retain_graph=True)
    assert st["f_pairs"] > 0 and all(g is not None and float(g.abs().sum()) > 0 for g in grads[:len(body)]), st
    assert all(g is None for g in grads[len(body):])
    assert all(f"f{k}" in st and f"c{k}" in st for k in HORIZONS[:4]) and st["f_var"] > 0
    loss, st = rl_loss(net, th, bt, h, P, PRICES)
    grads = torch.autograd.grad(loss, list(body.values())[:4] + list(heads.values()), allow_unused=True, retain_graph=True)
    assert all(g is not None and float(g.abs().sum()) > 0 for g in grads) and st["r_sum"] == 50.0
    unanchored = rl_loss(net, th, bt, h, P, PRICES, kl_w=0.0)[0]
    grads = torch.autograd.grad(unanchored, list(body.values())[:4] + list(heads.values()), allow_unused=True)
    assert all(g is None or not g.any() for g in grads[:4]) and all(g is not None and float(g.abs().sum()) > 0 for g in grads[4:])
    bt["pg"][:] = False
    assert rl_loss(net, th, bt, unroll(net, bt), P, PRICES, ent_w=0.0, kl_w=0.0)[1]["pg"] == 0


def test_a_shuffled_pad_is_another_anchors_pad():
    torch.manual_seed(0)
    net = lively(Net("S", ctx=32)).eval()
    P, T = EFF, 20
    bt = random_window(2, P + T + 1)
    with torch.no_grad():
        h = unroll(net, bt)
        a = forecast_loss(net, h, bt, P, anchors=6, gen=torch.Generator().manual_seed(5))[0]
        b = forecast_loss(net, h, bt, P, anchors=6, gen=torch.Generator().manual_seed(5))[0]
        c = forecast_loss(net, h, bt, P, anchors=6, gen=torch.Generator().manual_seed(5), shuffle=True)[0]
    assert a == b and a != c


def old_tape(path, cap=96, tokens=True, review=True):
    path.mkdir()
    shapes = {k: v for k, v in FIELDS.items() if k != "ev" and (tokens or k != "tok")}
    arrays = {k: np.zeros((cap, 1) + shape, dt) for k, (shape, dt) in shapes.items()} | {"won": np.zeros((cap, 1), np.int32), "screen": np.zeros((cap, 1, 7), np.int16),
                                                                                         "head": np.array([cap - 1, cap - 1], np.int64), "h": np.zeros((cap, 1, 4), np.float16)}
    arrays["ok"][:], arrays["lit"][:] = True, True
    arrays["won"][70, 0], arrays["screen"][71, 0, 4], arrays["screen"][72, 0, 5] = 3, 2, 1
    for k, v in arrays.items():
        np.save(path / f"{k}.npy", v)
    (path / "meta.json").write_text(json.dumps({"n": 1, "d": 4, "cap": cap, "meta": {"id": "before", "brain": True, "tokens": tokens} | ({"record_high_objectives": True} if review else {})}))
    return path


def test_a_tape_from_before_the_unification_gives_the_same_fields_and_no_policy_credit(tmp_path):
    tp = Tape(old_tape(tmp_path / "old"))
    assert not tp.native and tp.key == "before" and tp.ready().tolist() == [95]
    win = read_window(tp, 0, 70, 8, 4)
    assert win["ev"].tolist() == [[0, 0, 0]] * 4 + [[1, 0, 0], [0, 2, 0], [0, 0, 1]] + [[0, 0, 0]] * 6 and not win["pg"]
    assert set(win) == set(FIELDS) - {"m"} | {"m0", "pg", "age"} and win["age"].shape == (3,)
    with pytest.raises(ValueError, match="frame tokens"):
        Tape(old_tape(tmp_path / "blind", tokens=False))
    with pytest.raises(ValueError, match="review"):
        Tape(old_tape(tmp_path / "unreviewed", review=False))


def test_an_objective_outlives_the_ring_and_its_rehearsal_ends_at_the_award(tmp_path):
    tp = Tape(tmp_path / "t", 2, 128, create=True)
    T, P, at = 8, EFF, 100
    for t in range(120):
        tick(tp, t, tok=np.full((2, *GRID, K), t % 100, np.int8), lid=int(t >= 60))
    tp.pay(at, 1, EVENTS.index("objective"))
    kept = Kept(tmp_path / "kept")
    assert kept.offer(tp, 1, at, span=3 * (P + T)) and not kept.offer(tp, 1, at, span=3 * (P + T)) and len(kept) == 1
    assert not kept.offer(tp, 0, 120, span=40) and not kept.offer(tp, 0, 121, span=40)
    for t in range(120, 400):
        tick(tp, t, lid=1)
    assert not tp.live(at)
    kept = Kept(tmp_path / "kept")
    rng, ends = np.random.default_rng(0), set()
    for _ in range(40):
        win = kept.window(rng, T, P)
        assert win["tok"].shape == (P + T + 1, *GRID, K) and win["m0"].shape == (NMEM,) and win["pg"]
        ends.add(int(win["tok"][-1, 0, 0, 0]))
        if ends and win["ev"][-1, 0] == 1:
            assert win["tok"][-1, 0, 0, 0] == 0
    assert 0 in ends and len(ends) > 3
    short = Kept(tmp_path / "short")
    assert short.offer(tp, 0, 399, span=4)
    win = short.window(rng, T, P)
    assert len(win["lit"]) == P + T + 1 and not win["lit"][:P + T - 4].any() and win["lit"][-5:].all() and (win["lid"][:P + T - 4] == -1).all() and not win["m0"].any()
    bt = {k: torch.as_tensor(v) for k, v in stack_windows([win, win]).items()}
    net = Net("S")
    assert rl_loss(net, TwoHot(), bt, unroll(net, bt), P, PRICES)[0].isfinite()


def intents(bt, start=0):
    L = bt["left"].shape[1]
    i = torch.arange(L) - start
    bt["left"][:] = torch.where(i >= 0, REACH - i % REACH, 0).to(torch.uint8)
    bt["way"][:] = (torch.div(i.clamp(min=0), REACH, rounding_mode="floor")[None] + torch.arange(len(bt["way"]))[:, None]).to(torch.uint8) % WAYS
    return bt


def test_an_intent_tilts_the_pad_only_while_it_is_fed_and_each_intent_its_own_way():
    torch.manual_seed(0)
    net = lively(Net("S"))
    h, ef, since = torch.randn(6, net.d), torch.rand(6, EFF * NB), torch.tensor([0, 1, 2, 3, 4, 5])
    plain = net.act(h, ef, since)
    way, left = torch.tensor([3, 3, 3 + WAYS, 7, 3, 3]), torch.tensor([REACH, 0, 5, 1, 1, REACH])
    out = net.act(h, ef, since, way, left)
    tilt = net.hint(h).unflatten(-1, (WAYS, NA + 1))
    assert out.shape == plain.shape == (6, NA + 1) and torch.equal(out[1], plain[1]) and torch.equal(out[2], plain[2])
    assert all(torch.allclose(out[i] - plain[i], tilt[i, k], atol=1e-5) for i, k in ((0, 3), (3, 7), (4, 3), (5, 3)))
    assert WAYS == STICK and torch.allclose(tilt[0], 3.0 * torch.eye(STICK, NA + 1), atol=1e-6) and not net.hint[-1].weight.any() and not net.aim.weight.any()
    p3, p7 = policy(plain[:1] + tilt[:1, 3])[0][0], policy(plain[:1] + tilt[:1, 7])[0][0]
    base = policy(plain[:1])[0][0]
    assert p3[3] > 5 * base[3] and p7[7] > 5 * base[7] and torch.allclose(p3[[0, 1]] / p3[[0, 1]].sum(), base[[0, 1]] / base[[0, 1]].sum(), atol=2e-2)
    batched = net.act(h[None].expand(2, -1, -1), ef[None].expand(2, -1, -1), since[None].expand(2, -1), way[None].expand(2, -1), left[None].expand(2, -1))
    assert torch.allclose(batched[1], out, atol=1e-5)


def test_the_learner_rebuilds_the_pad_odds_the_actor_drew_from_under_an_intent_and_a_clock_one_tick_off_shows():
    torch.manual_seed(0)
    net, th = lively(Net("S", ctx=16)).eval(), TwoHot()
    n, P, T = 3, EFF, 2 * REACH + 9
    L = P + T + 1
    bt = random_window(n, L)
    bt["first"][1, P + 20] = True
    cache, m, way, left, taped = Cache(net, n, "cpu", dtype=torch.float32), bt["m0"].clone(), torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long), []
    gen = torch.Generator().manual_seed(3)
    for t in range(1, L):
        first = bt["first"][:, t]
        h, m, _ = mem_tick(net, step(net, cache, bt["tok"][:, t], bt["pad"][:, t - 1], bt["sc"][:, t], first), m, first)
        turn = (left == 0) | first
        pick = torch.randint(0, WAYS, (n,), generator=gen) + WAYS * (torch.rand(n, generator=gen) < 0.3)
        way[turn], left[turn] = pick[turn], REACH
        ef = (bt["pad"][:, t - EFF:t, 1:] > 0).float().flatten(-2) if t >= EFF else torch.zeros(n, EFF * NB)
        with torch.no_grad():
            taped.append(net.act(h, ef, bt["since"][:, t], way, left))
        bt["way"][:, t], bt["left"][:, t] = way.to(torch.uint8), left.to(torch.uint8)
        left -= 1
    played = torch.stack(taped, 1)[:, P - 1:P - 1 + T]
    bt["mu"] = F.pad(probs(torch.stack(taped, 1)), (0, 0, 1, 0), value=0.25)
    with torch.no_grad():
        rebuilt = parts(net, th, bt, unroll(net, bt), P, PRICES, 0.99)
    fed = (bt["way"][:, P:P + T] < WAYS)
    assert torch.allclose(rebuilt["lg"], played, atol=3e-3) and fed.any() and not fed.all() and (bt["left"][:, P:P + T] == REACH).sum() >= 2 * n
    assert rebuilt["turn"].sum() == (bt["left"][:, P:P + T] == REACH).sum() and bt["left"][1, P + 20] == REACH and float(kl_probs(bt["mu"][:, P:P + T], rebuilt["lg"]).abs().max()) < 1e-3
    late = dict(bt, way=torch.roll(bt["way"], 1, 1))
    with torch.no_grad():
        off = parts(net, th, late, unroll(net, late), P, PRICES, 0.99)
    assert float(kl_probs(bt["mu"][:, P:P + T], off["lg"]).max()) > 0.05
    bare = dict(bt, left=torch.zeros_like(bt["left"]))
    with torch.no_grad():
        plain = parts(net, th, bare, unroll(net, bare), P, PRICES, 0.99)
    assert float(kl_probs(bt["mu"][:, P:P + T], plain["lg"])[fed].mean()) > 0.05


def test_an_intents_worth_is_what_its_reach_brought_beside_the_critic_and_it_stops_at_a_death():
    T = REACH + 4
    r, disc = torch.zeros(2, T), torch.full((2, T), 0.9)
    v = torch.arange(T + 1.0)[None].repeat(2, 1)
    vs = v[:, :-1] + 100
    r[0, 3], r[0, REACH + 1], r[1, 5] = 2.0, 7.0, 1.0
    disc[1, 10] = 0.0
    w = reach_worth(r, disc, v, vs)
    assert w.shape == (2, 5)
    assert abs(float(w[0, 0]) - (0.9 ** 3 * 2.0 + 0.9 ** REACH * (REACH + 100) - 0)) < 1e-3
    assert abs(float(w[0, 2]) - (0.9 * 2.0 + 0.9 ** (REACH - 1) * 7.0 + 0.9 ** REACH * (REACH + 2 + 100) - 2)) < 1e-3
    assert abs(float(w[0, 4]) - (0.9 ** (REACH - 3) * 7.0 + 0.9 ** REACH * (T) - 4)) < 1e-3
    assert abs(float(w[1, 0]) - 0.9 ** 5 * 1.0) < 1e-4 and abs(float(w[1, 4]) - (0.9 * 1.0 - 4)) < 1e-4
    assert reach_worth(r[:, :REACH - 1], disc[:, :REACH - 1], v[:, :REACH], vs[:, :REACH - 1]).shape == (2, 0)
    torch.manual_seed(0)
    net, th = lively(Net("S", ctx=32)), TwoHot()
    P = EFF
    bt = intents(random_window(2, P + T + 1), start=P + 2)
    bt["way"][1] += WAYS
    bt["ev"][0, P + 9, 0] = 1
    loss, st = rl_loss(net, th, bt, unroll(net, bt), P, PRICES, adv_sd=2.0)
    assert st["a_rows"] == 1 and st["a_loss"] > 0
    grad, = torch.autograd.grad(loss, net.aim.weight)
    assert grad.abs().sum() > 0 and (grad.abs().sum(1) > 0).sum() == 1 and float(grad[int(bt["way"][0, P + 2])].abs().sum()) > 0
    assert rl_loss(net, th, bt, unroll(net, bt), P, dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0))[1]["a_sd"] == 0


def test_the_frame_an_intent_ended_on_names_it_from_the_state_before_its_first_pad_and_a_withheld_one_is_only_read():
    torch.manual_seed(0)
    net = lively(Net("S", ctx=32))
    P, T = EFF, 3 * REACH
    bt = intents(random_window(4, P + T + 1), start=P - 5)
    a, b, c = (P - 5 + REACH * k for k in range(3))
    bt["way"][2] += WAYS
    bt["cut"][1, b + 5] = True
    bt["tok"][:, [b, c, c + REACH]] = 0
    bt["tok"][0, c, 0, 0, 0], bt["tok"][1, c, 0, 0, 0], bt["tok"][1, c + REACH, 0, 0, 0], bt["tok"][3, c + REACH, 0, 0, 0] = 3, 3, 3, 5
    h, views = unroll(net, bt, P, views=True)
    assert views.shape == h.shape and not views[:, 0].any() and not net.tell[-1].weight.any()
    loss, st = tell_loss(net, h, bt, views, P)
    assert st["t_pairs"] == 3 and st["t_bare_pairs"] == 2 and abs(st["t_fed"]) < 1e-5 and abs(st["t_fit"]) < 1e-5 and abs(float(loss) - float(np.log(WAYS))) < 1e-5
    assert tell_loss(net, h, bt, views, 0)[1] | {"t_own": st["t_own"]} == st | {"t_bare_pairs": 3} and tell_loss(net, h, bt, views, c + 1)[1] == {}
    torch.nn.init.normal_(net.tell[-1].weight, std=0.05)
    loss, st = tell_loss(net, h, bt, views, P)
    later, state, head = torch.autograd.grad(loss, [views, h, net.tell[0].weight], retain_graph=True)
    fitted = lambda g: sorted(map(tuple, g.abs().sum(-1).nonzero().tolist()))
    assert fitted(later) == [(0, c), (1, c + REACH), (3, c + REACH)] and fitted(state) == [(0, b), (1, c), (3, c)] and float(head.abs().sum()) > 0
    assert "t_bare" in st and "t_fed" in st and forecast_loss(net, h, bt, P, anchors=T, views=views)[1]["t_pairs"] == 3
    with torch.no_grad():
        own = [policy(net.act(h[i, r].float()[None], (bt["pad"][i, r - EFF:r, 1:] > 0).float().flatten()[None], bt["since"][i, r][None]))[0][0, int(bt["way"][i, r])].log() for i, r in ((0, c), (3, b))]
    assert abs(st["t_own"] - float(np.log(WAYS) + torch.stack(own).mean())) < 1e-4
    inside = {k: v.clone() for k, v in bt.items()}
    inside["pad"][:, c:c + REACH] = random_window(4, REACH, seed=9)["pad"]
    h2, views2 = unroll(net, inside, P, views=True)
    assert not torch.allclose(h2[:, c + 5], h[:, c + 5], atol=1e-3) and abs(float(tell_loss(net, h2, inside, views2, P)[0]) - float(loss)) < 1e-5
    with torch.no_grad():
        mixed = tell_loss(net, h, bt, views, P, shuffle=True, gen=torch.Generator().manual_seed(4))[1]
    assert mixed["t_pairs"] == st["t_pairs"] and mixed["t_fit"] != st["t_fit"]
    bt["left"][:] = 0
    assert tell_loss(net, h, bt, views, P)[1] == {} and "t_pairs" not in forecast_loss(net, h, bt, P, anchors=T, views=views)[1]


def test_when_nothing_is_paid_the_policy_is_not_credited_with_the_critics_noise():
    torch.manual_seed(0)
    net, th = lively(Net("S", ctx=32)), TwoHot()
    P, T = EFF, 20
    bt = random_window(2, P + T + 1)
    with torch.no_grad():
        h = unroll(net, bt)
        nothing = dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0)
        st = rl_loss(net, th, bt, h, P, nothing, ent_w=0.0, kl_w=0.0, adv_sd=1e-6)[1]
        assert st["r_sum"] == 0 and st["adv_sd_batch"] > 0 and st["pg"] == 0
        quiet = rl_loss(net, th, bt, h, P, PRICES, ent_w=0.0, kl_w=0.0, adv_sd=1e-6)[1]
        assert quiet["r_sum"] == 0 and abs(quiet["pg"]) < 40 * quiet["adv_sd_batch"] / (0.05 * 0.1)
        bt["ev"][0, P + 5, 0] = 1
        paid = rl_loss(net, th, bt, h, P, PRICES, ent_w=0.0, kl_w=0.0, adv_sd=5.0)[1]
        assert paid["r_sum"] == 50.0 and abs(paid["pg"]) > 1e-3


def test_the_learner_keeps_an_objective_it_finds_on_a_tape_rehearses_it_and_resumes_with_the_replay_it_was_owed(tmp_path):
    from couch.agent.one import PARTS
    from scripts.one import args, learn

    torch.manual_seed(0)
    net = Net("S")
    torch.save({"cfg": net.cfg, "net": net.state_dict(), "updates": 0}, tmp_path / "start.pt")
    pool, rng = tmp_path / "pool", np.random.default_rng(0)
    tp = Tape(pool / "A0", 2, 512, create=True)
    for t in range(260):
        tick(tp, t, tok=rng.integers(-90, 90, (2, *GRID, K), dtype=np.int8), fresh=t % 3 == 0, way=t // REACH % (2 * WAYS), left=REACH - t % REACH)
    tp.pay(200, 1, EVENTS.index("objective"))
    tp.meta["closed"] = True
    tp.write_meta()
    common = ["--learn", "1", "--device", "cpu", "--pool", str(pool), "--burn", "48", "--T", "40", "--bs", "8", "--ratio", "100", "--log-every", "0"]
    learn(args(["--run", str(tmp_path / "learn"), "--ckpt", str(tmp_path / "start.pt"), "--updates", "3", *common]))
    rows = [json.loads(x) for x in (tmp_path / "learn" / "learn.jsonl").read_text().splitlines()]
    assert [r for r in rows if "kept_objective" in r] == [{"kept_objective": "A0", "body": 1, "at": 200}] and len(list((pool / "kept").glob("*.npz"))) == 1
    trained, state, fresh = load_net(tmp_path / "learn" / "net.pt", "cpu")
    assert state["updates"] == 3 and not fresh and state["rows"] == 520 and state["budget"] == 100 * 520 - 3 * 320 and state["prices"]["objective"] == 50.0
    before, after = net.state_dict(), trained.state_dict()
    assert all(sum(float((after[k] - before[k]).abs().sum()) for k in after if k.startswith(pre)) > 0 for pre in PARTS.values())
    published = torch.load(pool / "policy.pt", weights_only=False)
    assert published["updates"] == 3 and all(torch.equal(v, after[k]) for k, v in published["net"].items())
    assert any(r.get("r_sum", 0) >= 50 for r in rows) and all(k in rows[-1] for k in ("f1", "c1", "f4", "kl", "a_loss", "g_body", "g_pi", "g_v", "g_d", "o_hurt", "d_loss", "h_here")) and any("t_fit" in r or "t_fed" in r for r in rows) and any(r.get("a_rows", 0) > 0 for r in rows)
    learn(args(["--run", str(tmp_path / "again"), "--ckpt", str(tmp_path / "learn" / "net.pt"), "--updates", "2", "--objective-pay", "5", *common]))
    again = torch.load(tmp_path / "again" / "net.pt", weights_only=False)
    assert again["updates"] == 5 and again["rows"] == 520 and again["budget"] == state["budget"] - 2 * 320
    assert "v.2 (other prices)" in json.loads((tmp_path / "again" / "config.json").read_text())["newly_initialised"] and len(list((pool / "kept").glob("*.npz"))) == 1


def test_the_forecast_is_asked_what_the_pads_led_to_up_to_a_death_and_never_past_a_seam():
    B, P, T = 5, 2, 20
    L = P + T + 1
    bt = dict(lid=torch.zeros(B, L, dtype=torch.long), cut=torch.zeros(B, L, dtype=torch.bool), ok=torch.ones(B, L, dtype=torch.bool), first=torch.zeros(B, L, dtype=torch.bool),
              lit=torch.ones(B, L, dtype=torch.bool), ev=torch.zeros(B, L, len(EVENTS)))
    bt["ev"][0, 6, EVENTS.index("hurt")] = 2
    bt["ev"][0, 4, EVENTS.index("progress")] = 1
    bt["cut"][1, 7] = True
    bt["lid"][1, 8:] = 1
    bt["ev"][1, 12, EVENTS.index("hurt")] = 1
    bt["first"][2, 6] = True
    bt["ok"][3, 5] = False
    bt["lit"][4, 4] = False
    valid, known = outcomes(bt, torch.full((B, 1), 4))
    hurt, coin, dead = (OUTCOMES.index(k) for k in ("hurt", "progress", "death"))
    assert OUTCOMES == EVENTS + ("death",) and HORIZONS == (1, 2, 4, 8, 16)
    assert valid[0, 0].all() and known[0, 0, :, hurt].tolist() == [0, 1, 1, 1, 1] and not known[0, 0, :, coin].any() and not known[0, 0, :, dead].any()
    assert valid[1, 0].all() and known[1, 0, :, dead].tolist() == [0, 0, 1, 1, 1] and not known[1, 0, :, hurt].any()
    assert valid[2, 0].tolist() == [True, False, False, False, False] and valid[3, 0].tolist() == [True, False, False, False, False] and not valid[4].any()
    assert outcomes(bt, torch.full((B, 1), L - 3))[0][0, 0].tolist() == [True, True, False, False, False]


def test_a_scene_change_is_a_dark_run_and_the_count_starts_at_power_on():
    L = 30
    lit, first = torch.ones(3, L, dtype=torch.bool), torch.zeros(3, L, dtype=torch.bool)
    lit[0, 5:8], lit[0, 12:14], lit[0, 20:26] = False, False, False
    first[1, 10] = True
    lit[1, 15:19] = False
    lit[2, 0:2] = False
    age, cut = torch.tensor([[2, 40, 0], [-1, -1, -1], [1, 7, 1]]), torch.zeros(3, L, dtype=torch.bool)
    cut[0, 27], cut[1, 5] = True, True
    hops, into, known = scenes(lit, first, age, cut)
    assert DARK == 3 and hops[0].tolist() == [2] * 8 + [3] * 18 + [4] * 4 and into[0, :9].tolist() == [41, 42, 43, 44, 45, 46, 47, 48, 0] and into[0, 26:].tolist() == [0, 1, 2, 3]
    assert known[0, :28].all() and not known[0, 28:].any() and known[2].all()
    assert not known[1, :10].any() and known[1, 10:].all() and hops[1, 10:].tolist() == [0] * 9 + [1] * 11 and into[1, 10:20].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 0]
    assert hops[2].tolist() == [1, 1] + [2] * 28 and into[2, :4].tolist() == [8, 9, 0, 1]


def test_a_window_knows_its_scene_count_and_clock_from_the_tape(tmp_path):
    tp = Tape(tmp_path / "t", 2, 64, create=True)
    for t in range(50):
        tick(tp, t, first=t == 0, lit=not (10 <= t < 14 or 30 <= t < 32))
    assert tp.age(30, 0).tolist() == [1, 15, 0] and tp.age(32, 0).tolist() == [1, 17, 2] and tp.age(12, 1).tolist() == [0, 11, 2] and tp.age(0, 0).tolist() == [-1, -1, -1]
    win = read_window(tp, 1, 20, 8, 4)
    assert win["age"].tolist() == [1, 1, 0] and set(win) == set(FIELDS) - {"m"} | {"m0", "pg", "age"}
    bt = {k: torch.as_tensor(v) for k, v in stack_windows([win, read_window(tp, 0, 6, 8, 4)]).items()}
    hops, into, known = scenes(bt["lit"], bt["first"], bt["age"], bt["cut"])
    assert hops[0].tolist() == [1] * 13 and into[0].tolist() == list(range(2, 15)) and known.all() and hops[1, 8:].tolist() == [0, 0, 0, 0, 1] and into[1, -1] == 0
    assert tp.end(40, 50, 0) and tp.age(40, 0).tolist() == [1, 25, 0] and tp.age(41, 0).tolist() == [-1, -1, -1] and tp.age(41, 1).tolist() == [1, 26, 0]
    for t in range(50, 90):
        tick(tp, t)
    assert tp.oldest == 27 and tp.age(60, 0).tolist() == [-1, -1, -1]


def test_depth_counts_scenes_and_the_way_to_the_furthest_is_paid_as_a_stride_that_a_loop_returns():
    torch.manual_seed(0)
    net = Net("S")
    B, L = 3, SPAN + 40
    bt = random_window(B, L)
    bt["age"] = torch.tensor([[-1, -1, -1], [2, 5, 0], [-1, -1, -1]])
    bt["first"][2, 10] = True
    bt["cut"][0, SPAN + 20] = True
    bt["lid"][0, SPAN + 21:] = 1
    bt["lit"][1, SPAN + 5:SPAN + 8] = False
    loss, (y, whole, before, high), st = depth_loss(net, bt)
    come, go, stayed = net.depth.read(y)
    assert y.shape == (B, L, 3) and not whole[:, :SPAN - 1].any() and whole[1, SPAN - 1] and not y.requires_grad and y.dtype == torch.float32 and torch.equal(high, eased(-go, whole))
    k = SPAN + 20
    assert EASE == 8 and EASE < SPAN and torch.allclose(high[2, k], -go[2, k - EASE + 1:k + 1].mean(), atol=1e-5) and torch.allclose(high[1, SPAN - 1], -go[1, SPAN - 1], atol=1e-5)
    assert torch.allclose(high[1, SPAN + 8], -(go[1, SPAN + 1:SPAN + 5].sum() + go[1, SPAN + 8]) / 5, atol=1e-5)
    assert not whole[0, SPAN + 21:SPAN + 21 + SPAN - 1].any() and whole[0, SPAN + 21 + SPAN - 1:].all()
    assert not whole[1, SPAN + 5:SPAN + 8].any() and whole[1, SPAN + 8] and not whole[2, 10:10 + SPAN - 1].any()
    assert st["d_pairs"] > 0 and abs(st["d_timed"] - float((whole[1].sum() + whole[2, 10:].sum()) / (B * L))) < 1e-6 and st["d_early"] > 0
    assert stayed.all() and STAY == 3.0 and not net.depth.read(torch.zeros(1, 3))[2].any()
    assert net.depth.seen == 1 and abs(float(net.depth.far) - float(torch.quantile(come[whole], FAR))) < 1e-5 and st["d_arrived"] == 0 and EARLY == 0.05
    mark = float(net.depth.far)
    net.depth.far.fill_(mark + 10)
    depth_loss(net, bt)
    assert abs(float(net.depth.far) - (mark + 10 - 10 * 0.0005)) < 1e-4
    net.depth.far.fill_(mark - 10)
    depth_loss(net, bt)
    assert abs(float(net.depth.far) - (mark - 10 + 10 * 0.0005)) < 1e-4
    net.depth.far.fill_(mark)
    net.depth.seen.fill_(1)
    wide = y.clone()
    wide[..., 0], wide[..., 1] = 3.4, 0.0
    wide[..., 2] = 0.0
    assert torch.allclose(net.depth.read(wide)[0], torch.full((B, L), 3 * HOP)) and HOP * UNIT == 6000 and not net.depth.read(wide)[2].any()
    wide[..., 1] = 6.0
    assert torch.allclose(net.depth.read(wide)[0], torch.full((B, L), 3 * HOP)) and net.depth.read(wide)[2].all()
    assert torch.allclose(net.depth.read(wide)[1], torch.full((B, L), float(torch.log(torch.tensor(2.0))) * LEAD / UNIT)) and LEAD == 2000.0
    wide[..., 2] = -30.0
    assert (net.depth.read(wide)[1] == AWAY).all() and AWAY == 100.0
    grads = torch.autograd.grad(loss, [net.depth.eye[0].weight, net.depth.time[2].weight, net.depth.out[2].bias, net.enc[0].weight], allow_unused=True)
    assert all(g is not None and float(g.abs().sum()) > 0 for g in grads[:3]) and grads[3] is None and (grads[2][:2] != 0).all()
    again = depths(net, bt)
    assert net.depth.seen == 1 and torch.equal(again[1], whole) and torch.allclose(again[3], high, atol=1e-5)
    gain = strides((y, whole, before, high))
    assert gain.shape == (B, L - 1) and not gain[:, :SPAN - 2].any()
    assert torch.allclose(gain[2, 10 + SPAN - 2:].sum(), high[2, -1] - high[2, 10 + SPAN - 1], atol=1e-4)
    assert gain[1, SPAN + 4:SPAN + 7].abs().sum() == 0 and torch.allclose(gain[1, SPAN + 7], high[1, SPAN + 8] - high[1, SPAN + 4], atol=1e-5)
    assert gain[0, SPAN + 20:SPAN + 21 + SPAN - 2].abs().sum() == 0 and torch.allclose(gain[0, :SPAN + 20].sum(), high[0, SPAN + 20] - high[0, SPAN - 1], atol=1e-4)
    there_and_back = torch.cat([high[2:3, 40:60], high[2:3, 40:60].flip(1)], 1)
    loop = strides((None, torch.ones_like(there_and_back, dtype=torch.bool), torch.zeros_like(there_and_back, dtype=torch.long), there_and_back))
    assert abs(float(loop.sum())) < 1e-4
    star_only = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0)
    quiet = rl_loss(net, TwoHot(), bt, unroll(net, bt), SPAN, star_only, depth=(y, whole, before, high))[1]
    paid = rl_loss(net, TwoHot(), bt, unroll(net, bt), SPAN, star_only | {"depth": 1.0}, depth=(y, whole, before, high))[1]
    assert quiet["r_sum"] == 0 and abs(paid["gain"] - quiet["gain"]) < 1e-6 and LAGS[-1] == 256 and UNIT == 100.0


def test_the_way_there_ends_at_the_furthest_views_and_at_an_objective_and_a_death_costs_the_way_back_from_where_the_next_life_begins():
    torch.manual_seed(1)
    net = Net("S")
    with torch.no_grad():
        net.depth.out[2].weight[0].mul_(32)
    B, L = 2, 3 * SPAN
    bt = random_window(B, L)
    bt["cut"][1, SPAN + 5] = True
    bt["lid"][1, SPAN + 6:] = 1
    bt["ev"][0, SPAN + 30, 0] = 1
    assert round(depth_loss(net, bt)[2]["d_arrived"] * B * L) == 1
    net.depth.seen.fill_(SETTLE + 1)
    loss, (y, whole, before, high), st = depth_loss(net, bt)
    come, go, stayed = net.depth.read(y)
    edge = HOP * (torch.maximum(torch.quantile(come[whole & stayed], FAR), net.depth.far) / HOP).round()
    reached = whole & ((stayed & (come >= edge)) | (bt["ev"][..., 0] > 0))
    assert reached[0, SPAN + 30] and abs(st["d_arrived"] - float(reached.float().mean())) < 1e-6 and st["d_way"] > 0 and 1 < reached.sum() < whole.sum() and len(come.unique()) == 2
    net.depth.far.fill_(float(edge) + 0.4 * HOP)
    assert abs(depth_loss(net, bt)[2]["d_arrived"] - st["d_arrived"]) < 1e-6
    net.depth.far.fill_(float(edge) + 0.6 * HOP)
    assert round(depth_loss(net, bt)[2]["d_arrived"] * B * L) == 1
    with torch.no_grad():
        net.depth.out[2].weight.zero_()
        net.depth.out[2].bias.copy_(torch.tensor([0.0, 0.0, 0.0]))
    net.depth.far.fill_(1e6)
    flat = depth_loss(net, bt)
    pull = torch.autograd.grad(flat[0], net.depth.out[2].bias)[0][2]
    bt["ev"][:] = 0
    died = depth_loss(net, bt)
    late = torch.autograd.grad(died[0], net.depth.out[2].bias)[0][2]
    assert round(flat[2]["d_arrived"] * B * L) == 1 and died[2]["d_arrived"] == 0 and pull < late
    bt["cut"][:] = False
    alive = torch.autograd.grad(depth_loss(net, bt)[0], net.depth.out[2].bias)[0][2]
    back = (SPAN + 6 + SPAN - 1) - (SPAN + 4)
    worth = 0.5 * float(torch.exp(torch.tensor(-back / LEAD)))
    assert 0 < alive < late and abs(float(late - alive) - (0.5 - worth)) < 0.01
