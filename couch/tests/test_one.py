import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from couch.agent.one import (AWAY, BINS, CREDIT, DARK, DEPTH, EARLY, EASE, EFF, EVENTS, FAR, FIELDS, GRID, HOP, HORIZONS, K, LAGS, LEAD, NA, NB, NMEM, NSC, OUTCOMES, SETTLE, SPAN, STAY, STICK, UNIT, WORLD, Cache,
                             Kept, Net, Places, Tape, TwoHot, depth_loss, depths, eased, forecast_loss, forecast_pairs, kl_probs, load_net, logp, logp_probs, mem_tick, outcomes, parts, pick_windows,
                             policy, probs, read_window, returns, rewards, rl_loss, sample, scenes, stack_windows, step, strides, tilted, unroll, vtrace)
from couch.agent.one import HOLD, IMAG, LONG, PLACES, RECENT, STUCK, Ladder, where_at, where_loss

PRICES = dict(objective=50.0, progress=0.1, hurt=0.2, death=1.0)
STILL_PAD = np.array([12] + [0] * NB, np.uint8)


def tick(tp, t, pad=None, lid=0, lit=True, fresh=True, received=True, settled=None, first=False, tok=None, since=0):
    n = tp.n
    tp.open(t)
    tp.fill(t, np.zeros((n, *GRID, K), np.int8) if tok is None else tok, np.tile(STILL_PAD, (n, 1)) if pad is None else pad, np.full((n, NA + 1), 0.5, np.float16),
            np.zeros((n, NMEM), np.float16), np.zeros((n, NSC), np.float16), np.full(n, first), np.full(n, lit), np.full(n, fresh), np.full(n, lid, np.int32),
            np.full(n, since, np.uint8), np.full(n, received), settled)


def window(tp, body, s, T, P):
    return {k: torch.as_tensor(v) for k, v in stack_windows([read_window(tp, body, s, T, P)]).items()}


def random_window(B, L, seed=0):
    g = torch.Generator().manual_seed(seed)
    pad = torch.cat([torch.randint(0, STICK, (B, L, 1), generator=g), torch.randint(0, 2, (B, L, NB), generator=g)], -1).to(torch.uint8)
    return dict(tok=torch.randint(-127, 128, (B, L, *GRID, K), generator=g, dtype=torch.int8), pad=pad, sc=torch.rand(B, L, NSC, generator=g), first=torch.zeros(B, L, dtype=torch.bool),
                m0=0.1 * torch.randn(B, NMEM, generator=g), lit=torch.ones(B, L, dtype=torch.bool), ok=torch.ones(B, L, dtype=torch.bool), cut=torch.zeros(B, L, dtype=torch.bool), went=torch.zeros(B, L),
                lid=torch.zeros(B, L, dtype=torch.long), fresh=torch.rand(B, L, generator=g) < 0.4, since=torch.randint(0, 9, (B, L), generator=g), mu=torch.full((B, L, NA + 1), 0.25),
                ev=torch.zeros(B, L, len(EVENTS)), pg=torch.ones(B, dtype=torch.bool), age=torch.full((B, 3), -1))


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
    old = {k: v.clone() for k, v in net.state_dict().items() if not k.startswith(WORLD + DEPTH)}
    old.update({"rs_pi.weight": torch.randn(512, 3), "rs_pi.bias": torch.randn(512), "rs_v.weight": torch.randn(net.d, 3), "rs_v.bias": 0.1 * torch.randn(net.d),
                "v.2.weight": 0.1 * torch.randn(2 * BINS, 512), "v.2.bias": torch.randn(2 * BINS), "reach.0.weight": torch.randn(4, 4), "wm.0.weight": torch.randn(4, 4),
                "q.0.weight": torch.randn(4, 4), "nov.w1": torch.randn(4, 4)})
    cfg = {"size": "S", "ctx": 256, "onpolicy": True, "button_floor": 0.002}
    torch.save({"cfg": cfg, "net": old, "rl_updates": 7}, tmp_path / "old.pt")
    new, state, fresh = load_net(tmp_path / "old.pt", "cpu")
    assert new.floor == 0.002 and state["rl_updates"] == 7 and fresh and all(k.startswith(WORLD + DEPTH + CREDIT + IMAG) for k in fresh)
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


def test_a_checkpoint_from_the_25_cell_stick_loads_widened_whatever_parts_it_holds(tmp_path):
    from couch.agent.one import widen
    torch.manual_seed(0)
    net = Net("S")
    state = {k: v for k, v in net.state_dict().items()}
    old = {}
    for k, v in state.items():
        if k in ("inp_a.weight", "roll.weight_ih"):
            old[k] = torch.cat([v[:, :25], v[:, STICK:]], 1)
        elif k in ("pi.2.weight", "pi.2.bias", "fast_w", "fast_b", "hind.2.weight", "hind.2.bias", "u.2.weight", "u.2.bias"):
            old[k] = torch.cat([v[:25], v[STICK:]], 0)
        else:
            old[k] = v
    wide, did = widen(old)
    assert did and all(wide[k].shape == state[k].shape for k in state) and torch.equal(wide["pi.2.weight"][:25], old["pi.2.weight"][:25])
    part = {k: v for k, v in old.items() if not k.startswith(("u.", "hind.", "roll."))}
    wide, did = widen(part)
    assert did and wide["inp_a.weight"].shape == state["inp_a.weight"].shape and "u.2.weight" not in wide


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
    assert abs(float(q["lp"][0, 0]) - float(torch.log(1 - policy(q["lg"][0, 0])[2]))) < 1e-5 and float(q["lp"][0, 0]) < -0.02
    assert abs(float(q["lp"][0, 1]) - float(torch.log(1 - policy(q["lg"][0, 1])[2]))) < 1e-5 and float(q["lp"][0, 1]) < -0.02
    played = probs(q["held"]).detach()
    played[0, 0, NA] = 0.005
    grad, = torch.autograd.grad(kl_probs(played, q["held"])[0, 0], net.sw.bias, retain_graph=True)
    assert grad.abs().sum() < 1e-7
    assert float(kl_probs(played, q["held"])[0, 0].abs()) < 1e-5 and float(kl_probs(played, q["held"] + 1.0)[0, 0]) > 0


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


def test_the_forecast_teaches_the_body_the_reward_teaches_the_critic_and_the_credit_head_and_the_anchor_alone_reaches_the_body():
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
    heads["credit"] = net.u[2].weight
    bt["mu"][..., :STICK] = 1 / STICK
    loss, st = rl_loss(net, th, bt, h, P, PRICES)
    grads = torch.autograd.grad(loss, list(body.values())[:4] + list(heads.values()), allow_unused=True, retain_graph=True)
    assert all(g is not None and float(g.abs().sum()) > 0 for g in grads) and st["r_sum"] == 50.0 and st["u_loss"] > 0
    unanchored = rl_loss(net, th, bt, h, P, PRICES, kl_w=0.0)[0]
    grads = torch.autograd.grad(unanchored, list(body.values())[:4] + list(heads.values()), allow_unused=True)
    assert all(g is None or not g.any() for g in grads[:4]) and all(g is not None and float(g.abs().sum()) > 0 for g in grads[4:])
    with torch.no_grad():
        net.u[2].bias.fill_(0.3)
    leaned = rl_loss(net, th, bt, h, P, PRICES, ent_w=0.0)[1]
    assert abs(leaned["kl"] - leaned["kl_played"]) > 0.1
    bt["pg"][:] = False
    blind = rl_loss(net, th, bt, unroll(net, bt), P, PRICES, ent_w=0.0)[1]
    assert blind["u_loss"] == 0 and abs(blind["kl"] - blind["kl_played"]) < 1e-4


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


def test_hindsight_names_the_drawn_pad_from_a_later_frame_and_teaches_the_eyes_through_that_frame():
    torch.manual_seed(0)
    net = lively(Net("S", ctx=32))
    P, T = EFF, 20
    bt = random_window(2, P + T + 1)
    h, views = unroll(net, bt, P, views=True)
    assert views.shape == h.shape and not views[:, 0].any()
    assert not net.hind[-1].weight.any()
    torch.nn.init.normal_(net.hind[-1].weight, std=0.05)
    plain = forecast_loss(net, h, bt, P, anchors=T, gen=torch.Generator().manual_seed(3))
    loss, st = forecast_loss(net, h, bt, P, anchors=T, gen=torch.Generator().manual_seed(3), views=views)
    assert "hind" not in plain[1] and st["hind_pairs"] > 0 and st["hind"] > 0 and st["hind_prior"] > 0 and st["f_loss"] == plain[1]["f_loss"]
    assert abs(float(loss - plain[0]) - st["hind"]) < 1e-4
    later, head = torch.autograd.grad(loss - plain[0], [views, net.hind[0].weight], retain_graph=True)
    assert float(later[:, P + 1:].abs().sum()) > 0 and not later[:, :P].any() and float(head.abs().sum()) > 0
    bt["fresh"][:] = False
    assert "hind" not in forecast_loss(net, h, bt, P, anchors=T, views=views)[1]
    bt["fresh"][:] = True
    with torch.no_grad():
        true = forecast_loss(net, h, bt, P, anchors=T, gen=torch.Generator().manual_seed(4), views=views)[1]
        mixed = forecast_loss(net, h, bt, P, anchors=T, gen=torch.Generator().manual_seed(4), views=views, shuffle=True)[1]
    assert true["hind_pairs"] == mixed["hind_pairs"] and true["hind_prior"] == mixed["hind_prior"] and true["hind"] != mixed["hind"]


def test_when_nothing_is_paid_the_policy_is_not_credited_with_the_critics_noise():
    torch.manual_seed(0)
    net, th = lively(Net("S", ctx=32)), TwoHot()
    P, T = EFF, 20
    bt = random_window(2, P + T + 1)
    with torch.no_grad():
        h = unroll(net, bt)
        net.u[2].bias.fill_(0.3)
        bt["mu"][..., :STICK] = 1 / STICK
        nothing = dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0)
        st = rl_loss(net, th, bt, h, P, nothing, ent_w=0.0, adv_sd=1e-6)[1]
        assert st["r_sum"] == 0 and st["adv_sd_batch"] > 0 and abs(st["kl"] - st["kl_played"]) < 1e-4
        quiet = rl_loss(net, th, bt, h, P, PRICES, ent_w=0.0, adv_sd=1e-6)[1]
        assert quiet["r_sum"] == 0 and quiet["u_loss"] < (40 * quiet["adv_sd_batch"] / (0.05 * 0.1)) ** 2 and abs(quiet["kl"] - quiet["kl_played"]) > 0.1
        bt["ev"][0, P + 5, 0] = 1
        paid = rl_loss(net, th, bt, h, P, PRICES, ent_w=0.0, adv_sd=5.0)[1]
        assert paid["r_sum"] == 50.0 and paid["u_loss"] > 1e-3


def test_the_learner_keeps_an_objective_it_finds_on_a_tape_rehearses_it_and_resumes_with_the_replay_it_was_owed(tmp_path):
    from couch.agent.one import PARTS
    from scripts.one import args, learn

    torch.manual_seed(0)
    net = Net("S")
    torch.save({"cfg": net.cfg, "net": net.state_dict(), "updates": 0}, tmp_path / "start.pt")
    pool, rng = tmp_path / "pool", np.random.default_rng(0)
    tp = Tape(pool / "A0", 2, 512, create=True)
    for t in range(260):
        tick(tp, t, tok=rng.integers(-90, 90, (2, *GRID, K), dtype=np.int8), fresh=t % 3 == 0)
    tp.pay(200, 1, EVENTS.index("objective"))
    tp.meta["closed"] = True
    tp.write_meta()
    common = ["--learn", "1", "--device", "cpu", "--pool", str(pool), "--burn", "48", "--T", "8", "--bs", "8", "--ratio", "100", "--log-every", "0"]
    learn(args(["--run", str(tmp_path / "learn"), "--ckpt", str(tmp_path / "start.pt"), "--updates", "3", *common]))
    rows = [json.loads(x) for x in (tmp_path / "learn" / "learn.jsonl").read_text().splitlines()]
    assert [r for r in rows if "kept_objective" in r] == [{"kept_objective": "A0", "body": 1, "at": 200}] and len(list((pool / "kept").glob("*.npz"))) == 1
    trained, state, fresh = load_net(tmp_path / "learn" / "net.pt", "cpu")
    assert state["updates"] == 3 and not fresh and state["rows"] == 520 and state["budget"] == 100 * 520 - 3 * 64 and state["prices"]["objective"] == 50.0
    before, after = net.state_dict(), trained.state_dict()
    assert all(sum(float((after[k] - before[k]).abs().sum()) for k in after if k.startswith(pre)) > 0 for pre in PARTS.values())
    published = torch.load(pool / "policy.pt", weights_only=False)
    assert published["updates"] == 3 and all(torch.equal(v, after[k]) for k, v in published["net"].items())
    assert any(r.get("r_sum", 0) >= 50 for r in rows) and all(k in rows[-1] for k in ("f1", "c1", "f4", "hind", "kl", "g_body", "g_pi", "g_v", "g_d", "o_hurt", "d_loss", "h_here"))
    learn(args(["--run", str(tmp_path / "again"), "--ckpt", str(tmp_path / "learn" / "net.pt"), "--updates", "2", "--objective-pay", "5", *common]))
    again = torch.load(tmp_path / "again" / "net.pt", weights_only=False)
    assert again["updates"] == 5 and again["rows"] == 520 and again["budget"] == state["budget"] - 2 * 64
    assert json.loads((tmp_path / "again" / "config.json").read_text())["newly_initialised"] == [] and len(list((pool / "kept").glob("*.npz"))) == 1


def test_the_learner_keeps_the_play_that_first_stepped_on_a_rare_place_and_rehearses_it(tmp_path):
    from scripts.one import args, learn

    torch.manual_seed(0)
    net = Net("S")
    torch.save({"cfg": net.cfg, "net": net.state_dict(), "updates": 0}, tmp_path / "start.pt")
    pool, rng = tmp_path / "pool", np.random.default_rng(0)
    tp = Tape(pool / "A0", 2, 512, create=True)
    for t in range(300):
        tick(tp, t, tok=rng.integers(-90, 90, (2, *GRID, K), dtype=np.int8), fresh=t % 3 == 0)
    tp.went[:], tp.rung[:] = 0, 5
    tp.went[60:240:6, 0] = 1.0
    tp.rung[250, 1], tp.went[250, 1] = 9, 1.0
    tp.meta["closed"] = True
    tp.write_meta()
    common = ["--learn", "1", "--device", "cpu", "--pool", str(pool), "--burn", "48", "--T", "8", "--bs", "8", "--ratio", "100", "--log-every", "0", "--front", "20", "--front-wait", "0"]
    learn(args(["--run", str(tmp_path / "learn"), "--ckpt", str(tmp_path / "start.pt"), "--updates", "2", "--place-pay", "1", *common]))
    rows = [json.loads(x) for x in (tmp_path / "learn" / "learn.jsonl").read_text().splitlines()]
    kept = [r for r in rows if "kept_front" in r]
    assert [{k: r[k] for k in ("kept_front", "body", "at", "place")} for r in kept] == [{"kept_front": "A0", "body": 1, "at": 250, "place": 9}] and len(list((pool / "front").glob("*.npz"))) == 1
    assert (pool / "front" / kept[0]["file"]).exists() and rows[-1]["front"] == 0 and rows[-1]["stepped"][5] == 30 and rows[-1]["stepped"][9] == 1
    (pool / "front" / kept[0]["file"]).with_suffix(".ok").write_text("{}")
    assert len(Kept(pool / "front", sure=True)) == 1 and len(Kept(pool / "front")) == 1
    assert torch.load(tmp_path / "learn" / "net.pt", weights_only=False)["stepped"][9] == 1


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


def test_the_ladder_moves_one_place_at_a_time_never_pays_a_look_alike_out_of_turn_and_a_loop_returns_what_it_paid():
    lad, paid = Ladder(1), []

    def see(r, n=1, lit=True, first=False, died=False):
        for i in range(n):
            paid.append(float(lad.step(np.array([r]), np.array([lit]), np.array([first and i == 0]), np.array([died and i == 0]))[0]))
        return int(lad.at[0])

    assert HOLD == 2 and LONG == 50 and STUCK == 60
    assert see(0, 5, first=True) == 0 and see(1, 3) == 1 and sum(paid) == 0
    assert see(2, 3) == 2 and see(3, 3) == 3 and see(4, 1) == 3 and see(4, 1) == 4 and sum(paid) == 3
    assert see(9, 20) == 4 and see(0, 20) == 4 and see(5, 3) == 5 and see(6, 3) == 6 and see(7, 3) == 7 and sum(paid) == 6
    assert see(9, STUCK - 10) == 7 and sum(paid) == 6 and see(8, 2) == 7 and see(7, 1) == 7
    assert see(8, 2) == 8 and see(0, 20) == 8 and see(9, 1, lit=False) == 8 and see(9, 2) == 9 and sum(paid) == 8 and RECENT == 50
    assert see(0, 30) == 9 and see(7, LONG - 1) == 9 and see(7, 1) == 7 and sum(paid) == 6
    assert see(8, 2) == 8 and see(9, 2) == 9 and see(10, 2) == 10 and sum(paid) == 9 and int(lad.top[0]) == 10
    assert see(9, 2) == 9 and see(7, 1) == 9 and see(0, 60) == 9 and see(10, 5) == 9 and see(9, 1) == 9 and see(10, 2) == 10 and sum(paid) == 9
    assert see(4, 3, died=True) == 4 and sum(paid) == 9 and see(5, 2) == 5 and sum(paid) == 10
    assert see(12, 3, died=True) == 5 and see(6, 3) == 6 and sum(paid) == 10
    assert see(4, 3, first=True) == 0 and int(lad.top[0]) == 0 and see(4, STUCK) == 4 and sum(paid) == 10 and see(5, 2) == 5 and sum(paid) == 15
    lad, paid = Ladder(1), []
    see(0, 2, first=True)
    for r in (1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 7, 8, 9, 8, 7, 6, 5, 4, 3, 2, 1):
        see(r, 3)
    assert int(lad.at[0]) == 1 and sum(paid) == 0


def test_a_choice_on_the_ladder_pays_the_right_option_confirmed_two_steps_more_than_a_wrong_one_whatever_the_screen_opened_on():
    # the star-select screen as leg 7 showed it at every course entry: a 4-tick dark run, ~11 lit ticks (the first before the stars show),
    # a 3-tick dark run, the course. Stage 5 is the screen with the goal's option highlighted; any other option (or none yet) reads as the
    # place before the choice (4), so the step on to the landing (6) is paid only from the right option
    def entry(*screen):
        lad, paid = Ladder(1), []
        for r, n, lit in ((0, 2, True), (1, 3, True), (2, 3, True), (3, 3, True), (4, 20, True), (4, 4, False), *screen, (6, 3, False), (6, 30, True)):
            for _ in range(n):
                paid.append(float(lad.step(np.array([r]), np.array([lit]), np.array([not paid]), np.array([False]))[0]))
        return sum(paid) - 3, int(lad.at[0])

    right, wrong = entry((4, 2, True), (5, 9, True)), entry((4, 2, True), (5, 3, True), (4, 6, True))
    fixed, stayed = entry((4, 2, True), (4, 3, True), (5, 6, True)), entry((4, 2, True), (4, 9, True))
    assert right == (2.0, 6) and fixed == (2.0, 6) and wrong == (0.0, 4) and stayed == (0.0, 4)


def test_a_choice_screen_the_teacher_names_goes_in_after_its_place_renumbers_the_store_and_the_reading_and_its_frames_are_drawn_as_often_as_the_rest(tmp_path):
    from scripts.coach import relabel, shift, splice
    know = {"places": [{"name": n, "looks": "", "do": ""} for n in ("lawn", "room", "field")], "not_the_way": [], "last_step": ""}
    pick = {"after": "room", "name": "select", "looks": "star 1 big", "do": "A", "others": "another star big"}
    with pytest.raises(SystemExit):
        splice(know, [pick | {"after": "nowhere"}])
    new, was = splice(know, [pick, pick | {"name": "room"}])
    assert [p["name"] for p in new] == ["lawn", "room", "select", "field"] and was == [0, 1, 2, 0, 3] and new[2]["others"] == "another star big"
    goal = {"star": "a star", "held": [], "know": know}
    (tmp_path / "goal.json").write_text(json.dumps(goal))
    def look(v):
        return np.full((1, *GRID, K), v, np.int8)

    for at, n, kind in ((1, 4, "even"), (2, 40, "even"), (2, 3, "screen"), (3, 4, "even")):
        for j in range(n):
            np.savez(tmp_path / f"{at}-{kind}-{j}.npz", tok=look(10 * at + (kind == "screen")), at=np.int16(at), goal="a star", place="", kind=kind)
    np.savez(tmp_path / "other.npz", tok=look(0), at=np.int16(3), goal="another star", place="", kind="even")
    places = Places(tmp_path)
    places.scan()
    assert places.files[3] == 4
    assert relabel(tmp_path, goal, new, was) == 51 and int(np.load(tmp_path / "3-even-0.npz")["at"]) == 4 and int(np.load(tmp_path / "other.npz")["at"]) == 3
    assert json.load(open(tmp_path / "goal.json"))["was"] == was and len(list(tmp_path.glob("goal-*.json"))) == 1
    places.scan()
    assert places.files[3] == 0 and places.files[4] == 4
    lb = places.batch(np.random.default_rng(0), 600)
    two = lb["at"] == 2
    assert 0.35 < (lb["tok"][two, 0, 0, 0] == 21).mean() < 0.65 and 150 < two.sum() < 250
    net = Net("S")
    with torch.no_grad():
        net.where.eye[-1].weight.copy_(torch.arange(PLACES, dtype=torch.float32)[:, None].expand_as(net.where.eye[-1].weight))
        net.where.eye[-1].bias.copy_(torch.arange(PLACES, dtype=torch.float32))
    torch.save({"net": net.state_dict(), "cfg": net.cfg, "stepped": np.arange(256)}, tmp_path / "in.pt")
    with pytest.raises(SystemExit):
        shift(SimpleNamespace(store=str(tmp_path), ckpt=str(tmp_path / "in.pt"), out=str(tmp_path / "out.pt"), on=""))
    shift(SimpleNamespace(store=str(tmp_path), ckpt=str(tmp_path / "in.pt"), out=str(tmp_path / "out.pt"), on="before"))
    s = torch.load(tmp_path / "out.pt", weights_only=False)
    w, b = s["net"]["where.eye.9.weight"], s["net"]["where.eye.9.bias"]
    assert float(w[4, 0]) == 3 and float(b[4]) == 3 and float(w[2, 0]) == 2 and float(w[3].abs().sum()) == 0 and float(b[3]) == -1 and list(s["stepped"][:5]) == [0, 1, 2, 0, 3]


def test_a_new_goal_starts_every_ladder_over_and_the_learner_renumbers_its_place_reading_on_the_same_goal_and_clears_it_for_a_new_one():
    from couch.agent.one import follow
    lad, paid = Ladder(1), []

    def see(r, n=3, died=False, first=False):
        for i in range(n):
            paid.append(float(lad.step(np.array([r]), np.array([True]), np.array([first and i == 0]), np.array([died and i == 0]))[0]))
        return int(lad.at[0])

    assert see(0, 2, first=True) == 0 and see(1) == 1 and see(2) == 2 and see(3) == 3 and sum(paid) == 2
    lad.reset()
    assert see(12, 3) == 0 and see(9, LONG - 3) == 0 and see(9, 3) == 9 and sum(paid) == 2 and int(lad.top[0]) == 9
    assert see(10) == 10 and sum(paid) == 3 and see(12, died=True) == 10 and see(4) == 4 and sum(paid) == 3 and see(5) == 5 and sum(paid) == 4
    net, stepped = Net("S"), np.arange(256)
    with torch.no_grad():
        net.where.eye[-1].weight.normal_()
        net.where.eye[-1].bias.normal_()
    w = net.where.eye[-1].weight.detach().clone()
    assert follow(net, stepped, ("a star", ("x", "y")), ("a star", ("x", "pick", "y")), {"was": [0, 1, 0, 2]})
    assert torch.equal(net.where.eye[-1].weight[3], w[2]) and float(net.where.eye[-1].weight[2].abs().sum()) == 0 and list(stepped[:5]) == [0, 1, 0, 2, 0]
    w2 = net.where.eye[-1].weight.detach().clone()
    assert not follow(net, stepped.copy(), ("a star", ("x", "q")), ("a star", ("x", "pick", "y")), {"was": [0, 1, 0, 2]}) and float(net.where.eye[-1].weight.abs().sum()) == 0
    with torch.no_grad():
        net.where.eye[-1].weight.copy_(w2)
    assert not follow(net, stepped, ("a star", ("x", "pick", "y")), ("next star", ("u", "v")), {"was": [0, 1, 0, 2]})
    assert float(net.where.eye[-1].weight.abs().sum()) == 0 and stepped.sum() == 0
    assert int(net.where(torch.zeros(2, *GRID, K, dtype=torch.int8)).argmax(-1).max()) == 0


def test_when_the_star_counter_rises_the_teacher_names_the_next_goal_and_writes_its_way_and_the_old_goals_frontier_clips_retire(tmp_path, monkeypatch):
    import concurrent.futures

    import couch.agent.s2
    import scripts.coach as coach

    asked = []

    class Teacher:
        def __init__(self, **kw):
            self.tokens = 0

        def ask(self, text, imgs, schema=None, key="", **kw):
            asked.append(key)
            ans = {"star": {"star_taken": True, "taken": "Big Bob-omb on the Summit", "already_held": False, "star": "Footrace with Koopa the Quick", "course": "Bob-omb Battlefield", "why": "same course"},
                   "know": {"places": [{"name": n, "looks": "", "do": ""} for n in ("lawn", "course")], "not_the_way": [], "last_step": "race"},
                   "stages": {"stages": [{"after": "lawn", "name": "select", "looks": "star 2", "do": "A", "others": "another star"}]}}[key.rstrip("0123456789")]
            f = concurrent.futures.Future()
            f.set_result(ans)
            return f

        def meter(self):
            return 0

        def close(self):
            pass

    monkeypatch.setattr(couch.agent.s2, "S2", Teacher)
    monkeypatch.setattr(coach, "archive", lambda actor: {})
    monkeypatch.setattr(coach, "frames", lambda shots, body, ticks: [np.zeros((240, 320, 3), np.uint8)] * len(ticks))
    run, store = tmp_path / "run", tmp_path / "store"
    (run / "A0").mkdir(parents=True)
    (run / "pool" / "front").mkdir(parents=True)
    for clip in ("c.npz", "d.npz"):
        (run / "pool" / "front" / clip).write_text("")
    (run / "pool" / "front" / "c.ok").write_text("{}")
    store.mkdir()
    (store / "goal.json").write_text(json.dumps({"star": "Big Bob-omb on the Summit", "held": ["Behind Chain Chomp's Gate"], "know": {"places": [], "not_the_way": [], "last_step": ""}}))
    a = SimpleNamespace(run=str(run), store=str(store), game="sm64", model="m", effort="low", know="medium", max_weekly=96, rises=3)
    with pytest.raises(SystemExit):
        coach.progress(a)
    (run / "A0" / "events.jsonl").write_text(json.dumps({"kind": "objective", "tick": 500, "body": 3, "at": 480, "held": 2, "life": 1}) + "\n")
    coach.progress(a)
    goal = json.load(open(store / "goal.json"))
    assert goal["star"] == "Footrace with Koopa the Quick" and goal["held"] == ["Behind Chain Chomp's Gate", "Big Bob-omb on the Summit"]
    assert [p["name"] for p in goal["know"]["places"]] == ["lawn", "select", "course"] and asked == ["star1", "know2", "stages2"]
    assert len(list(store.glob("goal-*.json"))) == 1 and not (run / "pool" / "front" / "c.ok").exists() and (run / "pool" / "front" / "c.ok-1").exists()
    assert (run / "pool" / "front" / "d.no").exists() and json.load(open(run / "teach" / "objective.json")) == {"A0": 1}
    with pytest.raises(SystemExit):
        coach.progress(a)


def test_the_teachers_unanswered_or_repeated_rises_never_move_the_goal_and_wait_or_are_used_up(tmp_path, monkeypatch):
    import concurrent.futures

    import couch.agent.s2
    import scripts.coach as coach

    replies = []

    class Teacher:
        def __init__(self, **kw):
            self.tokens = 0

        def ask(self, text, imgs, schema=None, key="", **kw):
            f = concurrent.futures.Future()
            f.set_result(replies.pop(0) if key.startswith("star") else None)
            return f

        def meter(self):
            return 0

        def close(self):
            pass

    monkeypatch.setattr(couch.agent.s2, "S2", Teacher)
    monkeypatch.setattr(coach, "archive", lambda actor: {})
    monkeypatch.setattr(coach, "frames", lambda shots, body, ticks: [np.zeros((240, 320, 3), np.uint8)] * len(ticks))
    run, store = tmp_path / "run", tmp_path / "store"
    (run / "A0").mkdir(parents=True)
    store.mkdir()
    goal = {"star": "Footrace with Koopa the Quick", "held": ["Big Bob-omb on the Summit (Bob-omb Battlefield)", "Behind Chain Chomp's Gate (Bob-omb Battlefield)"],
            "know": {"places": [{"name": "lawn", "looks": "", "do": ""}], "not_the_way": [], "last_step": ""}}
    (store / "goal.json").write_text(json.dumps(goal))
    (run / "A0" / "events.jsonl").write_text("".join(json.dumps({"kind": "objective", "tick": t, "body": 0, "at": t, "held": 2, "life": 1}) + "\n" for t in (100, 200, 300)))
    a = SimpleNamespace(run=str(run), store=str(store), game="sm64", model="m", effort="low", know="medium", max_weekly=96, rises=3)
    for _ in range(4):
        replies[:] = [None]
        with pytest.raises(SystemExit):
            coach.progress(a)
        assert json.load(open(run / "teach" / "objective.json")) == {} and json.load(open(run / "teach" / "tries.json")) == {}
    replies[:] = [{"star_taken": True, "taken": "Big Bob-omb on the Summit", "already_held": True, "star": "Shoot to the Island in the Sky", "course": "", "why": ""},
                  {"star_taken": True, "taken": "Course 1: behind chain chomp\u2019s gate.", "taken_course": "BoB", "already_held": False, "star": "Shoot to the Island in the Sky",
                   "course": "Bob-omb Battlefield", "why": ""},
                  {"star_taken": False, "taken": "No star was taken", "already_held": False, "star": "Shoot to the Island in the Sky", "course": "", "why": ""}]
    with pytest.raises(SystemExit):
        coach.progress(a)
    assert json.load(open(run / "teach" / "objective.json")) == {"A0": 3} and json.load(open(store / "goal.json")) == goal and not replies
    with open(run / "A0" / "events.jsonl", "a") as fh:
        for t in (400, 500):
            fh.write(json.dumps({"kind": "objective", "tick": t, "body": 0, "at": t, "held": 3, "life": 2}) + "\n")
    replies[:] = [{"star_taken": True, "taken": "Red Coins on the Floating Isle", "already_held": False, "star": "Footrace With Koopa the Quick (Bob-omb Battlefield)", "course": "Course 1",
                   "why": ""},
                  {"star_taken": True, "taken": "Footrace with Koopa the Quick", "already_held": False, "star": "footrace with koopa the quick", "course": "", "why": ""}]
    with pytest.raises(SystemExit):
        coach.progress(a)
    after = json.load(open(store / "goal.json"))
    assert json.load(open(run / "teach" / "objective.json")) == {"A0": 4} and after["star"] == goal["star"] and after["held"] == goal["held"] + ["Red Coins on the Floating Isle"]
    for left in (1, 0):
        replies[:] = [{"star_taken": True, "taken": "Footrace with Koopa the Quick", "already_held": False, "star": "Footrace with Koopa the Quick", "course": "", "why": ""}]
        with pytest.raises(SystemExit):
            coach.progress(a)
        assert json.load(open(run / "teach" / "objective.json")) == {"A0": 4 + (left == 0)}


def test_a_confirmed_clip_files_only_the_frame_the_teacher_saw_and_a_choice_needs_its_own_number(tmp_path, monkeypatch):
    import concurrent.futures

    import couch.agent.s2
    import scripts.coach as coach

    class Teacher:
        def __init__(self, **kw):
            self.tokens = 0

        def ask(self, text, imgs, schema=None, key="", **kw):
            f = concurrent.futures.Future()
            f.set_result({"rows": [{"row": 1, "place": "the painting", "at": 4}, {"row": 2, "place": "the bridge", "at": 6}]})
            return f

        def meter(self):
            return 0

        def close(self):
            pass

    monkeypatch.setattr(couch.agent.s2, "S2", Teacher)
    monkeypatch.setattr(coach, "archive", lambda actor: {})
    monkeypatch.setattr(coach, "frames", lambda shots, body, ticks: [np.zeros((240, 320, 3), np.uint8)] * len(ticks))
    run, store = tmp_path / "run", tmp_path / "store"
    front = run / "pool" / "front"
    front.mkdir(parents=True)
    (run / "learn").mkdir()
    store.mkdir()
    places = [{"name": n, "looks": "", "do": ""} for n in ("lawn", "door", "lobby", "room")] + [{"name": "select", "looks": "", "do": "", "others": "x"}] + [{"name": n, "looks": "", "do": ""} for n in ("landing", "bridge")]
    (store / "goal.json").write_text(json.dumps({"star": "s", "held": [], "know": {"places": places, "not_the_way": [], "last_step": ""}}))
    rows = []
    for name, at, claimed in (("c", 202, 5), ("d", 305, 7), ("e", 405, 7)):
        lit = np.ones(30, bool)
        lit[-12:-8] = False
        np.savez(front / f"{name}.npz", tok=np.arange(30, dtype=np.int8)[:, None, None, None] * np.ones((1, *GRID, K), np.int8), lit=lit)
        rows.append({"kept_front": "A0-x", "body": 0, "at": at, "place": claimed, "file": f"{name}.npz"})
    (front / "e.ok-0").write_text("{}")
    (run / "learn" / "learn.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    coach.confirm(SimpleNamespace(run=str(run), store=str(store), game="sm64", model="m", effort="low", max_weekly=96))
    assert (front / "c.no").exists() and (front / "d.ok").exists() and not (front / "e.ok").exists() and not (front / "e.no").exists()
    with np.load(store / "front-run-c.npz") as z:
        assert int(z["at"]) == 4 and z["tok"].shape[0] == 1 and int(z["tok"][0, 0, 0, 0]) == 29 - 2
    with np.load(store / "front-run-d.npz") as z:
        assert int(z["at"]) == 6 and int(z["tok"][-1, 0, 0, 0]) == 29 - 5 and int(z["tok"][0, 0, 0, 0]) == 29 - 5 - 2 and str(z["ladder"]) == json.dumps([p["name"] for p in places])


def test_a_relabel_can_be_run_again_or_resumed_without_moving_a_frame_twice_and_a_frame_on_another_ladder_is_not_read(tmp_path):
    from scripts.coach import relabel, shift, splice
    know = {"places": [{"name": n, "looks": "", "do": ""} for n in ("lawn", "room", "field")], "not_the_way": [], "last_step": ""}
    goal = {"star": "a star", "held": [], "know": know}
    (tmp_path / "goal.json").write_text(json.dumps(goal))
    for at in (1, 2, 3):
        np.savez(tmp_path / f"f{at}.npz", tok=np.full((1, *GRID, K), at, np.int8), at=np.int16(at), goal="a star", place="", kind="even")
    np.savez(tmp_path / "f9.tmp.npz", tok=np.zeros((1, *GRID, K), np.int8), at=np.int16(1), goal="a star", place="", kind="even")
    new, was = splice(know, [{"after": "Room", "name": "select", "looks": "", "do": "", "others": "x"}])
    assert relabel(tmp_path, goal, new, was) == 3 and not (tmp_path / "f9.tmp.npz").exists() and not (tmp_path / "relabel.json").exists()
    assert [int(np.load(tmp_path / f"f{k}.npz")["at"]) for k in (1, 2, 3)] == [1, 2, 4]
    assert relabel(tmp_path, goal, new, was) == 0 and [int(np.load(tmp_path / f"f{k}.npz")["at"]) for k in (1, 2, 3)] == [1, 2, 4]
    np.savez(tmp_path / "old.npz", tok=np.zeros((1, *GRID, K), np.int8), at=np.int16(3), goal="a star", place="", kind="even", ladder=json.dumps(["lawn", "room", "field"]))
    np.savez(tmp_path / "far.npz", tok=np.zeros((1, *GRID, K), np.int8), at=np.int16(40), goal="a star", place="", kind="even")
    places = Places(tmp_path)
    places.scan()
    assert len(places) == 3 and places.files[4] == 1 and places.files[3] == 0
    net = Net("S")
    torch.save({"net": net.state_dict(), "cfg": net.cfg, "ladder": ("a star", ("lawn", "room", "select", "field"))}, tmp_path / "in.pt")
    with pytest.raises(SystemExit):
        shift(SimpleNamespace(store=str(tmp_path), ckpt=str(tmp_path / "in.pt"), out=str(tmp_path / "out.pt"), on=""))
    torch.save({"net": net.state_dict(), "cfg": net.cfg, "ladder": ("a star", ("lawn", "room", "field"))}, tmp_path / "in.pt")
    shift(SimpleNamespace(store=str(tmp_path), ckpt=str(tmp_path / "in.pt"), out=str(tmp_path / "out.pt"), on=""))
    assert tuple(torch.load(tmp_path / "out.pt", weights_only=False)["ladder"][1]) == ("lawn", "room", "select", "field")


def test_stars_and_places_are_named_as_the_teacher_may_rewrite_them_without_merging_different_ones():
    import concurrent.futures

    from scripts.coach import PLACES, key, same, splice, way_to
    gate = key("Behind Chain Chomp's Gate (Bob-omb Battlefield)")
    assert same(key("Behind Chain Chomp\u2019s Gate", "Bob-omb Battlefield"), gate) and same(key("Course 1: behind chain chomp\u2019s gate."), gate)
    assert not same(key("100 Coins (Bob-omb Battlefield)"), key("100 Coins (Whomp's Fortress)"))
    assert not same(key("Princess's Secret Slide (under 21 seconds)", "Castle Secret Stars"), key("Princess's Secret Slide"))
    assert not same(key("none"), key("")) and not same(key(""), key(""))
    know = {"places": [{"name": n, "looks": "", "do": ""} for n in ("Wooden bridge (first)", "Wooden bridge (second)", "Field")], "not_the_way": [], "last_step": ""}
    new, was = splice(know, [{"after": "wooden bridge (SECOND)", "name": "gate", "looks": "", "do": "", "others": "x"}])
    assert [p["name"] for p in new] == ["Wooden bridge (first)", "Wooden bridge (second)", "gate", "Field"] and was == [0, 1, 2, 0, 3]

    class Teacher:
        def ask(self, text, imgs, schema=None, key="", **kw):
            f = concurrent.futures.Future()
            f.set_result({"places": [{"name": f"p{i}", "looks": "", "do": ""} for i in range(PLACES - 1)], "not_the_way": [], "last_step": ""} if key.startswith("know") else {"stages": []})
            return f

    a = SimpleNamespace(game="sm64", know="medium")
    assert len(way_to(Teacher(), a, {"star": "s", "held": []})["know"]["places"]) == PLACES - 1


def test_a_resumed_renumbering_finishes_the_frames_but_never_overwrites_a_goal_written_meanwhile(tmp_path):
    from scripts.coach import ladder_of, relabel, splice
    know = {"places": [{"name": n, "looks": "", "do": ""} for n in ("lawn", "room", "field")], "not_the_way": [], "last_step": ""}
    goal = {"star": "a star", "held": [], "know": know}
    for at in (1, 2, 3):
        np.savez(tmp_path / f"f{at}.npz", tok=np.full((1, *GRID, K), at, np.int8), at=np.int16(at), goal="a star", place="", kind="even")
    new, was = splice(know, [{"after": "room", "name": "select", "looks": "", "do": "", "others": "x"}])
    (tmp_path / "relabel.json").write_text(json.dumps({"goal": goal, "new": new, "was": was}))
    other = {"star": "next star", "held": ["a star"], "know": {"places": [{"name": "lawn", "looks": "", "do": ""}], "not_the_way": [], "last_step": ""}}
    (tmp_path / "goal.json").write_text(json.dumps(other))
    assert relabel(tmp_path, goal, new, was, write_goal=ladder_of(other) == ladder_of(goal)) == 3
    assert json.load(open(tmp_path / "goal.json")) == other and not (tmp_path / "relabel.json").exists() and int(np.load(tmp_path / "f3.npz")["at"]) == 4


def test_retiring_frontier_clips_under_a_drawing_learner_never_breaks_its_batch(tmp_path):
    front = Kept(tmp_path)
    clip = {k: np.zeros((12,) + FIELDS[k][0], FIELDS[k][1]) for k in FIELDS}
    np.savez(tmp_path / "a.npz", pg=True, **clip)
    (tmp_path / "a.ok").write_text("{}")
    front = Kept(tmp_path, sure=True)
    ready = front.ready()
    (tmp_path / "a.ok").rename(tmp_path / "a.ok-0")
    assert len(front) == 0 and front.window(np.random.default_rng(0), 4, 4, ready)["lit"].shape[0] == 9


def test_a_burst_draws_its_first_tick_uniformly_holds_the_rest_and_marks_both_on_the_tape():
    from couch.agent.one import DRAWN, HELD, Bursts
    n, most = 64, 32
    bu = Bursts(n, 0.3, most, seed=3, half=True)
    lengths, cells, run = [], [], np.zeros(n, np.int64)
    for t in range(6000):
        pad = np.tile(np.array([22] + [1] + [0] * (NB - 1), np.uint8), (n, 1))
        mu = np.full((n, NA + 1), 0.5, np.float16)
        was = bu.left.copy()
        after = bu.after.copy()
        out, fr, busy = bu.step(pad, np.ones(n, bool), mu)
        drawn, hold = mu[:, NA] == np.float16(DRAWN), mu[:, NA] == np.float16(HELD)
        start = drawn & (busy & ~hold)
        redo = drawn & ~busy
        assert not (drawn | hold)[1::2].any() and np.array_equal(out[1::2], pad[1::2]) and fr[1::2].all()
        assert np.array_equal(fr, ~hold) and np.array_equal(busy, start | hold) and np.array_equal(hold, was > 0) and np.array_equal(redo, after & ~busy)
        assert np.allclose(mu[start, :STICK].astype(np.float32), 1 / STICK, atol=1e-4) and (out[start, 1:] == 0).all() and (mu[start, STICK:NA] == 0).all()
        assert np.allclose(mu[~start, :STICK].astype(np.float32), 0.5) and np.array_equal(out[redo], pad[redo]) and redo.sum() <= start.sum() + n
        ended = (run > 0) & ~hold
        lengths += list(run[ended])
        cells += list(out[start, 0])
        run = np.where(start, 1, np.where(hold, run + 1, 0))
    k = np.arange(1, most + 1)
    z = 1.0 / k ** 2 / np.sum(1.0 / k ** 2)
    lengths = np.array(lengths)
    assert len(lengths) > 5000 and lengths.max() <= most and abs(lengths.mean() - (k * z).sum()) < 0.15 and abs((lengths == 1).mean() - z[0]) < 0.03
    assert set(int(c) for c in cells) == set(range(STICK))
    import couch.agent.one as one
    assert one.forced(torch.tensor(float(np.float16(DRAWN)))) and one.forced(torch.tensor(float(np.float16(HELD)))) and not one.forced(torch.tensor(0.99))


def test_a_bursts_first_tick_keeps_its_odds_for_the_correction_while_the_anchor_reads_the_policys_own():
    from couch.agent.one import DRAWN
    torch.manual_seed(0)
    net, th = lively(Net("S", ctx=32)), TwoHot()
    P, T = EFF, 24
    bt = random_window(2, P + T + 1)
    bt["fresh"][:] = False
    with torch.no_grad():
        h = unroll(net, bt)
        own = probs(parts(net, th, bt, h, P, PRICES, 0.995)["held"], net.floor)
    j, b = 5, 0
    cell = int(own[b, j, :STICK].argmin())
    bt["pad"][b, P + j, 0] = cell
    bt["fresh"][b, P + j] = True

    bt["pad"][b, P + j, 1:] = 0

    def run(stick, switch):
        mu = own.clone()
        mu[b, j, :STICK] = stick
        mu[b, j, STICK:NA] = 0.0 if switch == DRAWN else mu[b, j, STICK:NA]
        mu[b, j, NA] = switch
        w = dict(bt, mu=torch.zeros(2, P + T + 1, NA + 1))
        w["mu"][:, P:P + T] = mu.to(torch.float16).float()
        with torch.no_grad():
            q = parts(net, th, w, h, P, PRICES, 0.995)
            return rl_loss(net, th, w, h, P, PRICES, kl_w=1.0, ent_w=0.0, tilt=0.0, q=q)[1], q

    uniform = torch.full((STICK,), 1.0 / STICK)
    st, q = run(uniform, DRAWN)
    s_pi = policy(q["lg"][b, j])[2]
    want = float(s_pi * own[b, j, cell] * (1 - own[b, j, STICK:NA]).prod() * STICK / DRAWN)
    assert st["bursts"] == 1.0 and abs(st["burst_rho"] - want) / want < 0.03 and st["burst_rho"] < 0.5
    st_own, _ = run(own[b, j, :STICK], DRAWN)
    assert abs(st_own["kl"] - st["kl"]) < 1e-6 and st["kl"] < 1e-3
    st_plain, _ = run(uniform, 0.6)
    assert st_plain["bursts"] == 0.0 and st_plain["kl"] > st["kl"] + 1e-3


def test_replayed_play_of_an_earlier_run_holds_the_policy_to_the_start_networks_odds_with_no_lean_and_keeps_its_taped_odds_for_the_correction():
    torch.manual_seed(0)
    net, th = lively(Net("S", ctx=32)), TwoHot()
    torch.nn.init.normal_(net.u[-1].weight, std=0.005)  # a credit head that leans
    P, T = EFF, 24
    bt = random_window(2, P + T + 1)
    with torch.no_grad():
        h = unroll(net, bt)
        q = parts(net, th, bt, h, P, PRICES, 0.995)
        own = probs(q["held"], net.floor)
    start = torch.roll(own, 1, dims=-2)  # another network's odds on the same ticks
    rp = torch.tensor([False, True])
    bt["pg"] = ~rp
    base = rl_loss(net, th, bt, h, P, PRICES, ent_w=0.0, q=q)[1]
    st = rl_loss(net, th, bt, h, P, PRICES, ent_w=0.0, q=q, ref=(rp, start))[1]
    assert st["rho_mean"] == base["rho_mean"] and st["v_loss"] == base["v_loss"]  # the taped odds still correct the critic
    want = kl_probs(start[1], q["held"][1], net.floor)[q["valid"][1] & q["f"][1]].mean()
    assert abs(st["kl_ref"] - float(want)) < 1e-4  # no lean there: the target is the start network's odds
    assert st["kl_ref"] > 0.05 and abs(st["kl"] - base["kl"]) > 1e-3


def test_an_earlier_runs_replayed_play_never_moves_the_deepest_scene():
    torch.manual_seed(0)
    net = Net("S", ctx=32)
    bt = random_window(2, 40)
    net.depth.far.fill_(500.0)
    net.depth.seen.fill_(5)
    bt["rp"] = torch.tensor([True, True])
    depth_loss(net, bt)
    assert float(net.depth.far) == 500.0 and int(net.depth.seen) == 5
    bt["rp"] = torch.tensor([True, False])
    depth_loss(net, bt)
    assert float(net.depth.far) < 500.0 and int(net.depth.seen) == 6


def test_imagination_trains_only_its_correction_and_a_roll_blind_to_the_pads_gives_it_no_push():
    from couch.agent.one import dream_loss
    B, L = 2, 4 * SPAN
    bt = random_window(B, L)
    star = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0, depth=0.5, place=0.5)

    def grads(blind):
        torch.manual_seed(0)
        net, th = lively(Net("S")), TwoHot()
        with torch.no_grad():
            g = torch.Generator().manual_seed(4)
            for m in (net.im.bridge[-1], net.im.vx[-1], net.im.rew[-1], net.im.cont[-1]):
                m.weight.copy_(torch.randn(m.weight.shape, generator=g) * 0.3)
            net.im.roll.weight_ih.mul_(0.0 if blind else 30.0)
        h = unroll(net, bt)
        q = parts(net, th, bt, h, SPAN, star, 0.995, depth_loss(net, bt)[1])
        loss, st = dream_loss(net, th, h, bt, SPAN, q, gen=torch.Generator().manual_seed(5), roots=6, samples=4)
        loss.backward()
        return {n: (p.grad.clone() if p.grad is not None else torch.zeros_like(p)) for n, p in net.named_parameters()}, st

    sighted, st = grads(False)
    blind, st_b = grads(True)
    assert all(float(v.abs().sum()) == 0 for n, v in sighted.items() if not n.startswith("im.delta.")), [n for n, v in sighted.items() if float(v.abs().sum()) and not n.startswith("im.delta.")]
    assert float(sighted["im.delta.2.weight"].abs().sum()) > 0 and st["dr_adv_abs"] > 0
    assert float(blind["im.delta.2.weight"].abs().max()) < 1e-6 and st_b["dr_adv_abs"] < 1e-6 and st_b["dr_spread"] < 1e-4


def test_imagination_pushes_its_correction_toward_the_cell_whose_imagined_pay_is_higher_and_with_no_advantage_its_kl_pulls_it_back():
    from couch.agent.one import dream_loss
    B, L = 2, 4 * SPAN
    bt = random_window(B, L)
    star = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0, depth=0.5, place=0.5)
    torch.manual_seed(0)
    net, th = lively(Net("S")), TwoHot()
    h = unroll(net, bt).detach()
    q = parts(net, th, bt, h, SPAN, star, 0.995, depth_loss(net, bt)[1])
    c = 22

    class Roll(torch.nn.Module):
        def __init__(self, paid):
            super().__init__()
            self.paid = paid

        def forward(self, x, s):
            s = s.clone()
            s[:, 0] = x[:, c] * 4.0 if self.paid else 0.0
            return s

    class Rew(torch.nn.Module):
        def forward(self, s):
            return -(th.bins - torch.log1p(s[..., :1].clamp(min=0) / 4.0)).square() * 50.0

    net.im.rew = Rew()
    net.im.roll = Roll(True)
    loss, st = dream_loss(net, th, h, bt, SPAN, q, gen=torch.Generator().manual_seed(5), roots=8, samples=8)
    g, = torch.autograd.grad(loss, net.im.delta[-1].bias)
    assert st["dr_adv_abs"] > 0 and float(g[c]) < 0 and int(g[:STICK].argmin()) == c, (g[c], g[:STICK].min())
    net.im.roll = Roll(False)
    with torch.no_grad():
        net.im.delta[-1].bias.normal_()
    b0 = net.im.delta[-1].bias.detach().clone()
    loss, st = dream_loss(net, th, h, bt, SPAN, q, gen=torch.Generator().manual_seed(5), roots=8, samples=8)
    g, = torch.autograd.grad(loss, net.im.delta[-1].bias)
    assert st["dr_adv_abs"] < 1e-6 and float((g[:STICK] * (b0[:STICK] - b0[:STICK].mean())).sum()) > 0 and float((g[STICK:] * b0[STICK:]).sum()) > 0


def test_at_no_correction_the_dream_lean_changes_nothing_and_a_correction_leans_only_the_policy():
    B, L = 2, 4 * SPAN
    bt = random_window(B, L)
    star = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0, depth=0.5, place=0.5)

    def grads(w, drawn):
        torch.manual_seed(0)
        net, th = Net("S"), TwoHot()
        if drawn:
            with torch.no_grad():
                net.im.delta[-1].weight.normal_()
                net.im.agree.copy_(torch.tensor([0.05, 0.03]))
        h = unroll(net, bt)
        depth = depth_loss(net, bt)[1]
        q = parts(net, th, bt, h, SPAN, star, 0.995, depth)
        rl_loss(net, th, bt, h, SPAN, star, depth=depth, q=q, w_dream=w)[0].backward()
        return {n: (p.grad.clone() if p.grad is not None else torch.zeros_like(p)) for n, p in net.named_parameters()}

    off, zero, leaned = grads(0.0, False), grads(1.0, False), grads(1.0, True)
    assert all(torch.equal(off[n], zero[n]) for n in off)
    changed = [n for n in off if not torch.allclose(off[n], leaned[n], atol=1e-7)]
    assert changed and all(n.startswith(("pi.", "fast_", "eff.", "sw.", "hold_b", "inp_", "blocks.", "norm.", "mem", "enc.")) for n in changed), changed
    assert any(n.startswith(("pi.", "fast_")) for n in changed)


def test_imagination_leans_real_play_only_as_far_as_its_credit_has_agreed_with_what_really_happened_against_the_credit_heads():
    net = Net("S")
    for got, want in (((0.0, 0.03), 0.0), ((-0.02, 0.03), 0.0), ((0.015, 0.03), 0.5), ((0.06, 0.03), 1.0), ((0.005, -0.01), 0.5)):
        net.im.agree.copy_(torch.tensor(got))
        assert abs(net.im.trust() - want) < 1e-6, (got, net.im.trust())
    B, L = 2, 4 * SPAN
    bt = random_window(B, L)
    star = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0, depth=0.5, place=0.5)
    torch.manual_seed(0)
    net, th = lively(Net("S")), TwoHot()
    with torch.no_grad():
        net.im.delta[-1].weight.normal_()
        net.u[-1].weight.normal_()
    h = unroll(net, bt)
    depth = depth_loss(net, bt)[1]
    q = parts(net, th, bt, h, SPAN, star, 0.995, depth)
    st = rl_loss(net, th, bt, h, SPAN, star, depth=depth, q=q, w_dream=1.0)[1]
    assert 0.0 <= st["dr_trust"] < 0.05 and st["dr_lean_abs"] <= 10.0 * st["dr_trust"] * st["dr_delta_real"] + 1e-6 and st["dr_delta_real"] > 0 and float(net.im.agree.abs().sum()) > 0
    with torch.no_grad():
        net.im.agree.copy_(torch.tensor([-0.04, 0.03]))
    st = rl_loss(net, th, bt, h, SPAN, star, depth=depth, q=q, w_dream=1.0)[1]
    assert st["dr_trust"] == 0.0 and st["dr_lean_abs"] == 0.0


def test_the_model_of_imagination_is_taught_along_the_real_pads_the_pay_of_each_rolled_tick_and_into_the_roll_only_when_asked():
    from couch.agent.one import DREAM, bridge_loss, dream_rows
    torch.manual_seed(0)
    B, L = 2, 4 * SPAN
    bt = random_window(B, L)
    P = SPAN
    T = L - P - 1
    seen = {}

    class Rec(TwoHot):
        def loss(self, logits, x):
            seen.setdefault("x", x.detach().clone())
            return super().loss(logits, x)

    def run(roll):
        net, th = Net("S"), Rec()
        net.im.copy_err.fill_(1.0)
        with torch.no_grad():
            g = torch.Generator().manual_seed(2)
            for m in (net.im.bridge[-1], net.im.rew[-1], net.im.cont[-1]):
                m.weight.copy_(torch.randn(m.weight.shape, generator=g) * 0.1)
        h = unroll(net, bt)
        q = {"rx": torch.arange(T).float()[None].expand(B, T) + 1000 * torch.arange(B)[:, None], "disc": torch.full((B, T), 0.995)}
        seen.clear()
        loss, st = bridge_loss(net, th, h.detach(), bt, P, q, anchors=5, gen=torch.Generator().manual_seed(9), roll=roll)
        loss.backward()
        return {n for n, p in net.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}, st

    moved, st = run(True)
    rows = dream_rows(bt, P, 5, torch.Generator().manual_seed(9))[0]
    x = seen["x"]
    want = (rows - P)[..., None] + torch.arange(DREAM) + 1000 * torch.arange(B)[:, None, None]
    assert torch.equal(x, want.float())
    assert {"im.roll.weight_ih", "im.roll_in.weight"} <= moved and any(n.startswith("im.rew.") for n in moved) and any(n.startswith("im.cont.") for n in moved)
    assert not any(n.startswith(("blocks.", "enc.", "pi.", "im.delta.", "v.", "u.", "roll", "dec.", "guess", "gain", "out.")) for n in moved), moved
    fixed, _ = run(False)
    assert not any(n.startswith(("roll", "im.roll")) for n in fixed) and any(n.startswith("im.rew.") for n in fixed)


def test_the_teacher_refines_the_place_where_the_fleet_stalls_its_frames_go_back_to_it_and_a_learner_keeps_its_place_reading(tmp_path):
    import cv2
    from couch.agent.one import follow
    from scripts.coach import names_of, refined, relabel, requeue
    old = [{"name": n, "looks": "", "do": ""} for n in ("lawn", "door", "path")] + [{"name": "spiral", "looks": "a long climb", "do": "go up"},
                                                                                    {"name": "select", "looks": "star 1", "do": "A", "others": "another star"}, {"name": "fight", "looks": "king", "do": "grab"}]
    found = [{"name": "foot", "looks": "ramp", "do": "turn", "part": 4}, {"name": "north face", "looks": "balls", "do": "dodge", "part": 4},
             {"name": "select it", "looks": "star 1", "do": "A", "part": 5}, {"name": "king", "looks": "king", "do": "grab", "part": 6}]
    new, was = refined({"places": old}, 4, found)
    assert [p["name"] for p in new] == ["lawn", "door", "path", "spiral", "north face", "select", "fight"] and was == [0, 1, 2, 3, 4, 0, 5, 6]
    assert new[3]["looks"] == "foot: ramp" and new[5]["others"] == "another star" and "others" not in new[4]
    for bad in ([dict(found[0], part=5)] + found[1:], found[:3], [found[0], dict(found[1], name="lawn")] + found[2:]):
        with pytest.raises(SystemExit):
            refined({"places": old}, 4, bad)
    goal = {"star": "a star", "held": [], "know": {"places": old, "not_the_way": [], "last_step": ""}}
    (tmp_path / "goal.json").write_text(json.dumps(goal))
    run = tmp_path / "leg"
    (run / "A0" / "archive").mkdir(parents=True)
    jp = [cv2.imencode(".jpg", np.full((24, 32, 3), 10 * k, np.uint8))[1] for k in range(10)]
    np.savez(run / "A0" / "archive" / "a00000000.npz", jpg=np.concatenate(jp), off=np.cumsum([0] + [len(j) for j in jp]), act=np.zeros((10, 1 + NB)), first=np.zeros((10, 1)), n=1, stride=20)
    for name, at, t in (("low.npz", 2, 100), ("high.npz", 4, 100), ("gone.npz", 5, 900)):
        np.savez(tmp_path / name, tok=np.full((2, *GRID, K), at, np.int8), at=np.int16(at), goal="a star", ladder=names_of(goal), place="", run=str(run), actor="A0", body=0, t=t, kind="even")
    np.savez(tmp_path / "offgrid.npz", tok=np.full((2, *GRID, K), 4, np.int8), at=np.int16(4), goal="a star", ladder=names_of(goal), place="", run=str(run), actor="A0", body=0, t=107, kind="even")
    np.savez(tmp_path / "below.npz", tok=np.full((2, *GRID, K), 3, np.int8), at=np.int16(3), goal="a star", ladder=names_of(goal), place="", run=str(run), actor="A0", body=0, t=100, kind="even")
    back, lost, names = requeue(tmp_path, goal, 4)
    assert (back, lost) == (2, 1) and sorted(names) == ["high.npz", "offgrid.npz"] and (tmp_path / "pending" / "high.npz").exists() and not (tmp_path / "high.npz").exists()
    assert (tmp_path / "low.npz").exists() and (tmp_path / "below.npz").exists() and len(list((tmp_path / "requeued").glob("*/*.npz"))) == 3
    (tmp_path / "below.npz").unlink()
    with np.load(tmp_path / "pending" / "high.npz") as z:
        assert z["frames"].shape[0] == 4 and int(z["t"]) == 100 and int(z["tok"][0, 0, 0, 0]) == 4
    assert relabel(tmp_path, goal, new, was) == 1 and int(np.load(tmp_path / "low.npz")["at"]) == 2
    local, lw = refined({"places": old}, 4, found[:2], upto=4)
    assert [p["name"] for p in local] == ["lawn", "door", "path", "spiral", "north face", "select", "fight"] and lw == [0, 1, 2, 3, 4, 0, 5, 6]
    with pytest.raises(SystemExit):
        refined({"places": old}, 4, found, upto=4)
    net, stepped = Net("S"), np.arange(256)
    with torch.no_grad():
        net.where.eye[-1].weight.normal_()
    w = net.where.eye[-1].weight.detach().clone()
    aim = json.load(open(tmp_path / "goal.json"))
    assert follow(net, stepped, ("a star", tuple(p["name"] for p in old)), ("a star", tuple(p["name"] for p in new)), aim)
    assert torch.equal(net.where.eye[-1].weight[4], w[4]) and torch.equal(net.where.eye[-1].weight[6], w[5]) and float(net.where.eye[-1].weight[5].abs().sum()) == 0


def test_imagination_rolls_in_a_copy_of_the_world_models_roll_that_only_its_own_losses_teach(tmp_path):
    from couch.agent.one import act_loss, bridge_loss
    torch.manual_seed(0)
    old = lively(Net("S"))
    state = {k: v for k, v in old.state_dict().items() if not k.startswith(("im.roll_in.", "im.roll."))}
    torch.save({"cfg": old.cfg, "net": state}, tmp_path / "old.pt")
    net, _, fresh = load_net(tmp_path / "old.pt", "cpu")
    assert {"im.roll.weight_ih", "im.roll_in.weight"} <= set(fresh) and torch.equal(net.im.roll.weight_hh, old.roll.weight_hh) and torch.equal(net.im.roll_in.bias, old.roll_in.bias)
    B, L = 2, 4 * SPAN
    bt = random_window(B, L)
    star = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0, depth=0.5, place=0.5)
    th = TwoHot()
    with torch.no_grad():
        for m in (net.im.bridge[-1], net.im.rew[-1], net.im.cont[-1]):
            m.weight.normal_(0.0, 0.1)
        net.im.copy_err.fill_(1.0)
    h = unroll(net, bt)
    q = parts(net, th, bt, h, SPAN, star, 0.995, depth_loss(net, bt)[1])
    loss = bridge_loss(net, th, h, bt, SPAN, q, gen=torch.Generator().manual_seed(1))[0] + act_loss(net, h, bt, SPAN, gen=torch.Generator().manual_seed(2))[0]
    loss.backward()
    moved = {n for n, p in net.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert {"im.roll.weight_ih", "im.roll_in.weight"} <= moved and not any(n.startswith(("roll", "dec.", "guess", "gain", "out.", "blocks.", "enc.")) for n in moved), moved


def test_the_optimizer_carries_over_when_the_imagination_groups_are_new_and_refuses_a_mismatch():
    from scripts.one import GROUPS, carry_opt
    net = Net("S")
    named = dict(net.named_parameters())
    groups = [[p for n, p in named.items() if n.startswith(pre)] for pre in GROUPS]
    old = torch.optim.Adam([{"params": g, "lr": 1e-3} for g in groups[:4]])
    torch.manual_seed(3)
    for _ in range(3):
        for g in groups[:4]:
            for p in g:
                p.grad = torch.randn_like(p)
        old.step()
    saved = old.state_dict()
    new = torch.optim.Adam([{"params": g, "lr": 1e-3} for g in groups])
    assert carry_opt(saved, new) == 4 and len(new.param_groups) == 8
    for g in groups[:4]:
        for p in g:
            assert all(torch.equal(torch.as_tensor(new.state[p][k]), torch.as_tensor(old.state[p][k])) for k in ("exp_avg", "exp_avg_sq", "step"))
    assert all(p not in new.state for g in groups[4:] for p in g)
    with pytest.raises(ValueError):
        carry_opt({"state": {}, "param_groups": saved["param_groups"][:3]}, new)


def test_the_learner_pays_the_steps_the_actor_took_on_the_ladder_at_the_place_price():
    torch.manual_seed(0)
    net = Net("S")
    B, L = 2, 4 * SPAN
    bt = random_window(B, L)
    bt["went"] = torch.zeros(B, L)
    bt["went"][0, SPAN + 10], bt["went"][0, SPAN + 20], bt["went"][1, SPAN + 5] = 1.0, -1.0, 1.0
    bt["lid"][1, SPAN + 5:] = 1
    _, depth, _ = depth_loss(net, bt)
    h = unroll(net, bt)
    star_only = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0)
    q = parts(net, TwoHot(), bt, h, SPAN, star_only | {"place": 2.0}, 0.995, depth=depth)
    assert float(q["r"][0, 9]) == 2.0 and float(q["r"][0, 19]) == -2.0 and float(q["r"][0].abs().sum()) == 4.0 and float(q["r"][1].abs().sum()) == 0
    assert float(parts(net, TwoHot(), bt, h, SPAN, star_only, 0.995, depth=depth)["r"].abs().sum()) == 0
    assert rl_loss(net, TwoHot(), bt, h, SPAN, star_only | {"place": 2.0}, depth=depth)[1]["went_abs"] > 0


def test_placed_frames_of_the_goal_teach_the_place_reading_drawn_evenly_over_the_places(tmp_path):
    (tmp_path / "goal.json").write_text(json.dumps({"star": "a star"}))
    g = torch.Generator().manual_seed(0)
    looks = {k: torch.randint(-60, 60, (*GRID, K), generator=g, dtype=torch.int8).numpy() for k in (0, 3, 9)}
    for i, (at, n) in enumerate(((0, 40), (3, 4), (9, 2))):
        for j in range(n):
            np.savez(tmp_path / f"{i}-{j}.npz", tok=np.stack([looks[at]] * 10), at=np.int16(at), goal="a star", place="somewhere")
    np.savez(tmp_path / "other.npz", tok=np.stack([looks[9]] * 10), at=np.int16(5), goal="another star", place="elsewhere")
    places = Places(tmp_path)
    places.scan()
    places.scan()
    assert len(places) == 460
    rng = np.random.default_rng(0)
    lb = places.batch(rng, 300)
    assert set(np.unique(lb["at"])) == {0, 3}
    np.savez(tmp_path / "2-2.npz", tok=np.stack([looks[9]] * 10), at=np.int16(9), goal="a star", place="somewhere")
    places.scan()
    lb = places.batch(rng, 300)
    counts = np.bincount(lb["at"], minlength=10)
    assert len(lb["at"]) == 300 and set(np.unique(lb["at"])) == {0, 3, 9} and counts[9] > 80 and counts[0] < 120
    net = Net("S")
    opt = torch.optim.Adam(net.where.parameters(), lr=1e-3)
    for _ in range(60):
        lb = {k: torch.as_tensor(v) for k, v in places.batch(rng, 64).items()}
        loss, st = where_loss(net, lb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert st["w_right"] == 1.0 and abs(float(where_at(net.where(torch.as_tensor(looks[9])[None]))[0]) - 9) < 0.5 and PLACES == 32
    (tmp_path / "goal.json").write_text(json.dumps({"star": "another star"}))
    places.scan()
    assert len(places) == 10 and places.batch(rng, 8) is None


def test_the_way_there_ends_at_the_furthest_views_and_at_an_objective_and_a_death_costs_the_way_back_from_where_the_next_life_begins():
    torch.manual_seed(0)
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


def test_the_credit_head_names_the_drawn_button_that_was_paid_and_the_anchor_leans_only_its_odds():
    P, T = EFF, 40
    learned = {}
    for name in ("paid when A is drawn", "the same pay at other ticks"):
        torch.manual_seed(0)
        net, th = lively(Net("S", ctx=32)), TwoHot()
        with torch.no_grad():
            net.v[2].weight.zero_()
        bt = random_window(4, P + T + 1)
        bt["fresh"][:] = True
        pay = (bt["pad"][:, P:P + T, 1] > 0).float() / 50
        bt["ev"][:, P + 1:P + T + 1, 0] = pay if name == "paid when A is drawn" else pay[:, torch.randperm(T, generator=torch.Generator().manual_seed(1))]
        h = unroll(net, bt).detach()
        opt = torch.optim.Adam(net.u.parameters(), 1e-2)
        for _ in range(300):
            opt.zero_grad()
            rl_loss(net, th, bt, h, P, PRICES, lam=0.0, kl_w=0.0, ent_w=0.0)[0].backward()
            opt.step()
        with torch.no_grad():
            q = parts(net, th, bt, h, P, PRICES, 0.995)
        learned[name] = q["u"].mean((0, 1))
        if name == "paid when A is drawn":
            played = bt["mu"][:, P:P + T].float()
            leaned = tilted(played, 2.0 * q["u"])
    u, shuffled = learned["paid when A is drawn"], learned["the same pay at other ticks"]
    others = torch.cat([u[:STICK], u[STICK + 1:NA]])
    assert u[STICK] > 0.6 and others.abs().max() < 0.3 and shuffled[STICK].abs() < 0.3, (u, shuffled)
    assert (leaned[..., STICK] > played[..., STICK] + 0.1).all() and (leaned[..., STICK + 1:NA] - played[..., STICK + 1:NA]).abs().max() < 0.15
    assert torch.allclose(leaned[..., :STICK].sum(-1), torch.ones(4, T), atol=1e-5) and torch.equal(tilted(played, torch.zeros_like(q["u"]))[..., STICK:], played[..., STICK:].clamp(1e-4, 1 - 1e-4))


def test_the_ladder_steps_over_a_place_the_reader_cannot_read_yet_paying_both_and_back_the_same_way():
    lad, paid = Ladder(1), []

    def see(r, n=1):
        for _ in range(n):
            paid.append(float(lad.step(np.array([r]), np.array([True]), np.array([False]), np.array([False]))[0]))
        return int(lad.at[0])

    lad.step(np.array([0]), np.array([True]), np.array([True]), np.array([False]))
    lad.readable([1, 2, 4, 5])
    assert see(1, 3) == 1 and see(2, 3) == 2 and sum(paid) == 1
    assert see(4, 3) == 4 and sum(paid) == 3 and see(5, 3) == 5 and sum(paid) == 4
    assert see(4, 3) == 4 and see(2, 3) == 2 and sum(paid) == 1
    lad.readable([1, 2, 3, 4, 5])
    assert see(4, 10) == 2 and sum(paid) == 1 and see(3, 3) == 3 and see(4, 3) == 4 and sum(paid) == 3
    plain = Ladder(1)
    assert list(plain.nxt[:4]) == [1, 2, 3, 4] and list(plain.prv[:4]) == [-1, 0, 1, 2]
    plain.readable([])
    assert list(plain.nxt[:4]) == [1, 2, 3, 4] and list(plain.prv[:4]) == [-1, 0, 1, 2]
    plain.readable([0, 3])
    assert list(plain.nxt[:5]) == [3, 3, 3, 4, 5] and list(plain.prv[:6]) == [-1, 0, 1, 2, 3, 3]


def test_the_wonder_pay_is_withheld_where_the_picture_does_not_move():
    torch.manual_seed(0)
    net, th = lively(Net("S", ctx=32)), TwoHot()
    B, L = 2, 4 * SPAN
    bt = random_window(B, L)
    still = slice(L // 2, L // 2 + 20)
    bt["tok"][0, still] = bt["tok"][0, L // 2 - 1]
    bt["tok"][1, L // 2:L // 2 + 30] = bt["tok"][1, L // 2 - 1]
    bt["tok"][1, L // 2 + 10] = bt["tok"][1, L // 2 + 10] - 50
    bt["tok"][1, L // 2 + 11:L // 2 + 30] = bt["tok"][1, L // 2 + 10]
    star = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0, depth=0.5, place=0.5, wonder=1.0)
    with torch.no_grad():
        h = unroll(net, bt)
        y, whole, before, high = depths(net, bt)
        net.depth.far.fill_(0.0)
        net.guess_mean.fill_(1.0)
        q = parts(net, th, bt, h, SPAN, star, 0.995, (y, torch.ones_like(whole), before, high))
    T = q["awe"].shape[1]
    frozen_rows = [j for j in range(T) if L // 2 <= SPAN + j < L // 2 + 19]
    moving_rows = [j for j in range(T - 16) if not (L // 2 - 1 <= SPAN + j < L // 2 + 20)]
    assert len(frozen_rows) > 5 and float(q["awe"][0, frozen_rows].abs().max()) == 0.0
    assert float(q["awe"][0, moving_rows].min()) > 0
    toggle = [j for j in range(T) if L // 2 + 9 <= SPAN + j <= L // 2 + 11]
    assert len(toggle) == 3 and float(q["awe"][1, toggle].abs().max()) == 0.0


def test_the_wonder_pay_is_paid_at_the_frontier_of_each_bodys_own_progress_on_the_ladder():
    torch.manual_seed(0)
    net, th = lively(Net("S", ctx=32)), TwoHot()
    B, L = 2, 4 * SPAN
    bt = random_window(B, L)
    bt["rung"] = torch.full((B, L), 9, dtype=torch.int8)
    bt["top"] = torch.full((B, L), 9, dtype=torch.int8)
    bt["rung"][0, L // 2:] = 4
    bt["rung"][1, :] = 8
    star = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0, depth=0.5, place=0.5, wonder=1.0)
    with torch.no_grad():
        h = unroll(net, bt)
        y, whole, before, high = depths(net, bt)
        net.guess_mean.fill_(1.0)
        net.depth.far.fill_(10_000.0)
        q = parts(net, th, bt, h, SPAN, star, 0.995, (y, torch.ones_like(whole), before, high))
    T = q["awe"].shape[1]
    behind = [j for j in range(T - 16) if SPAN + j >= L // 2]
    ahead = [j for j in range(T - 16) if SPAN + j < L // 2 - 1]
    assert behind and ahead and float(q["awe"][0, behind].abs().max()) == 0.0 and float(q["awe"][0, ahead].min()) > 0 and float(q["awe"][1, :T - 16].min()) > 0
    bt["rung"][1, :] = 7
    with torch.no_grad():
        q7 = parts(net, th, bt, h, SPAN, star, 0.995, (y, torch.ones_like(whole), before, high))
    assert float(q7["awe"][1].abs().max()) == 0.0
    with torch.no_grad():
        net.depth.far.fill_(0.0)
        qu = parts(net, th, bt, h, SPAN, star, 0.995, (y, torch.ones_like(whole), before, high))
    assert float(qu["awe"][1].abs().max()) > 0
    bt["top"][:] = 0
    bt["rung"][:] = 0
    with torch.no_grad():
        q0 = parts(net, th, bt, h, SPAN, star, 0.995, (y, torch.ones_like(whole), before, high))
    assert float(q0["awe"][0, behind].min()) > 0


def test_a_long_misread_moves_the_tracker_but_never_the_frontier():
    lad = Ladder(1)

    def see(r, n=1, first=False):
        for i in range(n):
            lad.step(np.array([r]), np.array([True]), np.array([first and i == 0]), np.array([False]))
        return int(lad.at[0]), int(lad.top[0])

    see(0, 2, first=True)
    assert see(1, 3) == (1, 1) and see(2, 3) == (2, 2) and see(3, 3) == (3, 3)
    assert see(9, STUCK + 2) == (9, 3)
    assert see(10, 3) == (10, 10)


def test_a_misread_jump_is_neither_paid_nor_charged_on_the_way_back_and_a_respawn_one_place_on_starts_the_tracker():
    lad, paid = Ladder(1), []

    def see(r, n=1, first=False, died=False):
        for i in range(n):
            paid.append(float(lad.step(np.array([r]), np.array([True]), np.array([first and i == 0]), np.array([died and i == 0]))[0]))
        return int(lad.at[0])

    see(0, 2, first=True)
    for k in range(1, 8):
        see(k, 3)
    assert int(lad.at[0]) == 7 and sum(paid) == 6
    assert see(14, STUCK + 2) == 14 and sum(paid) == 6
    assert see(7, LONG + 2) == 7 and sum(paid) == 6
    assert see(14, STUCK + 2) == 14 and see(15, 3) == 15 and sum(paid) == 14
    assert see(14, 3) == 14 and sum(paid) == 13
    lad, paid = Ladder(1), []
    see(0, 2, first=True)
    assert see(1, 3) == 1 and see(2, 3, died=True) == 2 and sum(paid) == 0 and see(3, 3) == 3 and sum(paid) == 1
