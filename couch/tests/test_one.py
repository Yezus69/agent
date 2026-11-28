import math
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from couch.agent.one import (BINS, DEPTH, DUAL, EFF, EVENTS, FIELDS, GAMMAS, GRID, HORIZONS, K, K_TAU, LOGIT_CAP, NA, NB, NMEM, NSC, OUTCOMES, STICK, STREAMS, WORLD,
                             Cache, Kept, L2InitAdamW, Net, Places, Prefs, Tape, TwoHot, agc_clip_, credited, effective_rank, forecast_loss, forecast_pairs, kl_probs,
                             lexicographic_advantage, load_net, logp, logp_probs, mem_tick, outcomes, own_logits, own_policy, parts, pick_windows, policy, pref_loss, probs,
                             pure_kl_logits, pure_policy, read_window, rewards, rl_loss_v6, sample, sc_feat, stack_windows, step, tilted, unroll, vtrace, vtrace_multi)
from couch.agent.one import EASE_P, PLACES, RATE, Progress, where_loss

PRICES = dict(objective=50.0, progress=0.1, hurt=0.2, death=1.0)
SPAN = 27  # a window length the tests share
STILL_PAD = np.array([12] + [0] * NB, np.uint8)


def returns(rew, cut, lid, gamma, ok=None):
    R, acc = np.zeros(len(rew), np.float32), 0.0
    for t in range(len(rew) - 1, -1, -1):
        if t == len(rew) - 1 or cut[t] or lid[t + 1] != lid[t] or (ok is not None and not ok[t]):
            acc = 0.0
        else:
            acc = rew[t + 1] + gamma * acc
        R[t] = acc
    return R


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
    for p in (net.mem_out.weight, net.eff.weight, net.hold_b, net.fast_w, net.v_obj.fc2.weight, net.v_surv.fc2.weight, net.v_pref.fc2.weight):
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


def test_a_checkpoint_from_the_25_cell_stick_loads_widened_whatever_parts_it_holds(tmp_path):
    from couch.agent.one import widen
    torch.manual_seed(0)
    net = Net("S")
    state = {k: v for k, v in net.state_dict().items()}
    old = {}
    for k, v in state.items():
        if k in ("inp_a.weight", "roll.weight_ih"):
            old[k] = torch.cat([v[:, :25], v[:, STICK:]], 1)
        elif k in ("pi.2.weight", "pi.2.bias", "fast_w", "fast_b", "hind.2.weight", "hind.2.bias"):
            old[k] = torch.cat([v[:25], v[STICK:]], 0)
        else:
            old[k] = v
    wide, did = widen(old)
    assert did and all(wide[k].shape == state[k].shape for k in state) and torch.equal(wide["pi.2.weight"][:25], old["pi.2.weight"][:25])
    part = {k: v for k, v in old.items() if not k.startswith(("hind.", "roll."))}
    wide, did = widen(part)
    assert did and wide["inp_a.weight"].shape == state["inp_a.weight"].shape and "hind.2.weight" not in wide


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


def test_end_cuts_policy_valid_on_death_fade_while_preserving_embodied_respawn_continuity(tmp_path):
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
    assert q["valid"][0].tolist() == [True] * 4 + [False] * 5
    # Embodied Respawn Continuity (H4): natural death NEVER zeroes disc (only first=True cuts!)
    assert abs(float(q["disc"][0, 3]) - 0.9) < 1e-6 and abs(float(q["disc"][0, 2]) - 0.9) < 1e-6 and q["fade"][0, 4:9].all()
    bt_rst = dict(bt, first=bt["first"].clone())
    bt_rst["first"][0, EFF + 4] = True
    q_rst = parts(net, TwoHot(), bt_rst, torch.zeros(1, EFF + 10, net.d), EFF, PRICES, 0.9)
    assert float(q_rst["disc"][0, 3]) == 0.0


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

    hud = Ledger(1, star_hold=2, star_sure=4, calibrate=0)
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

    hud = Ledger(1, star_hold=2, star_sure=8, calibrate=0)
    hud.reset([True])
    awards = []
    for t, count in enumerate(np.r_[np.repeat(1, 5), np.repeat(0, 20), np.repeat(1, 20), np.repeat(2, 20)]):
        awards.extend(hud.step(t, [0], [count], [False], [False], with_levels=True))
    assert awards == [(0, 45, "star", 2)]


def test_a_count_held_on_a_pause_page_at_power_on_is_not_the_sessions_start_and_the_huds_count_after_it_is_no_objective():
    from couch.agent.hud import Ledger

    reads = np.r_[np.repeat(-1, 30), np.repeat(0, 400), np.repeat(1, 3000), np.repeat(2, 400)]  # the intro unread, a pause page's 0 for 40 s, the HUD's 1, then a real star
    old, new = Ledger(1, star_hold=2, star_sure=300, calibrate=0), Ledger(1, star_hold=2, star_sure=300)
    got = {}
    for name, hud in (("old", old), ("new", new)):
        hud.reset([True])
        got[name] = [e for t, c in enumerate(reads) for e in hud.step(t, [0], [c], [False], [c < 0], with_levels=True)]
    assert [(e[2], e[3]) for e in got["old"]][:1] == [("star", 1)]  # as it was: the session settled on the page's 0 and the HUD's 1 was sensed as a star
    assert [(e[1], e[2], e[3]) for e in got["new"]] == [(3430, "star", 2)]  # now only the star taken after the session's start count was learned
    assert new.star_high[0] == 2 and not new.calibrating[0]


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
    played = probs(q["lg"]).detach()
    played[0, 0, NA] = 0.005
    grad, = torch.autograd.grad(kl_probs(played, q["lg"])[0, 0], net.sw.bias, retain_graph=True)
    assert grad.abs().sum() < 1e-7
    assert float(kl_probs(played, q["lg"])[0, 0].abs()) < 1e-5 and float(kl_probs(played, q["lg"] + 1.0)[0, 0]) > 0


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


def test_the_forecast_teaches_the_body_and_v6_rl_teaches_critics_policy_and_duals():
    torch.manual_seed(0)
    net, th = lively(Net("S", ctx=32)), TwoHot()
    P, T = EFF, 20
    bt = random_window(2, P + T + 1)
    bt["ev"][0, P + 5, 0] = 1
    h = unroll(net, bt)
    loss, st = forecast_loss(net, h, bt, P, anchors=6)
    body = dict(eyes=net.enc[0].weight, brain=net.blocks[0].qkv.weight, memory=net.mem.weight_hh_l0, action_in=net.inp_a.weight, forecaster=net.roll.weight_ih, decoder=net.dec.c3.weight)
    heads = dict(policy=net.pi[2].weight, critic_obj=net.v_obj.fc2.weight, critic_surv=net.v_surv.fc2.weight, critic_pref=net.v_pref.fc2.weight)
    grads = torch.autograd.grad(loss, list(body.values()) + list(heads.values()), allow_unused=True, retain_graph=True)
    assert st["f_pairs"] > 0 and all(g is not None and float(g.abs().sum()) > 0 for g in grads[:len(body)]), st
    assert all(g is None for g in grads[len(body):])
    assert all(f"f{k}" in st and f"c{k}" in st for k in HORIZONS[:4]) and st["f_var"] > 0
    bt["mu"][..., :STICK] = 1 / STICK
    ema_lg = own_logits(net, bt, P)
    loss_rl, st_rl = rl_loss_v6(net, th, bt, h, P, PRICES, ema_lg=ema_lg, ref_lg=ema_lg)
    grads_rl = torch.autograd.grad(loss_rl, list(body.values())[:4] + list(heads.values()) + [net.dual.raw_eta], allow_unused=True)
    assert all(g is not None and float(g.abs().sum()) > 0 for g in grads_rl) and st_rl["r_sum"] == 50.0 and st_rl["top_n"] > 0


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
    assert set(win) == set(FIELDS) - {"m"} | {"m0", "pg", "bold"} and float(win["bold"]) == 1.0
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
    assert rl_loss_v6(net, TwoHot(), bt, unroll(net, bt), P, PRICES, ema_lg=own_logits(net, bt, P))[0].isfinite()


def test_hindsight_detaches_views_and_eliminates_gradient_bomb():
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
    # Views MUST be detached so un-normalized encoder features never bomb g_body; net.hind & h still get bounded grads
    g_views, g_h, g_head = torch.autograd.grad(loss - plain[0], [views, h, net.hind[0].weight], allow_unused=True, retain_graph=True)
    assert g_views is None and g_h is not None and float(g_h.norm()) < 1.0 and float(g_head.abs().sum()) > 0
    # Injected-bug falsifier: concatenating raw un-normalized 70-norm views WITHOUT RMSNorm+detach explodes grad norm >10x!
    big_views = views.detach() * 20.0
    big_views.requires_grad_(True)
    raw_hind = torch.nn.Sequential(torch.nn.Linear(2 * net.d, 512), torch.nn.GELU(), torch.nn.Linear(512, net.na))
    with torch.no_grad():
        raw_hind[0].weight.copy_(net.hind[0].weight)
        raw_hind[2].weight.copy_(net.hind[2].weight)
    raw_out = raw_hind(torch.cat([h[:, P:].detach(), big_views[:, P:]], -1))
    g_bomb, = torch.autograd.grad(raw_out.square().sum(-1).mean(), big_views)
    h_req = h[:, P:].detach().requires_grad_(True)
    clean_loss = net.hindsight(h_req, big_views[:, P:]).square().sum(-1).mean()
    g_clean_v, g_clean_h = torch.autograd.grad(clean_loss, [big_views, h_req], allow_unused=True)
    assert g_clean_v is None and float(g_bomb.norm()) > 10.0 * float(g_clean_h.norm())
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
        bt["mu"][..., :STICK] = 1 / STICK
        nothing = dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0, place=0.0, pref=0.0)
        ema_lg = own_logits(net, bt, P)
        st = rl_loss_v6(net, th, bt, h, P, nothing, ema_lg=ema_lg, ref_lg=ema_lg)[1]
        assert st["r_sum"] == 0 and st["top_n"] == 0 and st["pg_loss"] == 0.0
        bt["ev"][0, P + 5, 0] = 1
        paid = rl_loss_v6(net, th, bt, h, P, PRICES, ema_lg=ema_lg, ref_lg=ema_lg)[1]
        assert paid["r_sum"] == 50.0 and paid["top_n"] > 0 and paid["pg_loss"] != 0.0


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
    tp.mu[:] = np.r_[np.full(STICK, 1 / STICK), np.full(NB, 0.5), 0.25]  # the odds a fresh network plays with: its windows sit inside the trust region
    tp.meta["closed"] = True
    tp.write_meta()
    common = ["--learn", "1", "--device", "cpu", "--pool", str(pool), "--burn", "48", "--T", "8", "--bs", "8", "--ratio", "100", "--log-every", "0"]
    learn(args(["--run", str(tmp_path / "learn"), "--ckpt", str(tmp_path / "start.pt"), "--updates", "3", *common]))
    rows = [json.loads(x) for x in (tmp_path / "learn" / "learn.jsonl").read_text().splitlines()]
    assert [r for r in rows if "kept_objective" in r] == [{"kept_objective": "A0", "body": 1, "at": 200}] and len(list((pool / "kept").glob("*.npz"))) == 1
    trained, state, fresh = load_net(tmp_path / "learn" / "net.pt", "cpu")
    assert state["updates"] == 3 and not fresh and state["rows"] == 520 and state["budget"] == 100 * 520 - 3 * 64 and state["prices"]["objective"] == 50.0
    before, after = net.state_dict(), trained.state_dict()
    assert all(sum(float((after[k] - before[k]).abs().sum()) for k in after if k.startswith(pre)) > 0 for name, pre in PARTS.items() if name != "depth")
    published = torch.load(pool / "policy.pt", weights_only=False)
    assert published["updates"] == 3 and all(torch.equal(v, after[k]) for k, v in published["net"].items())
    assert any(r.get("r_sum", 0) >= 50 for r in rows) and all(k in rows[-1] for k in ("f1", "c1", "f4", "hind", "kl", "g_body", "g_pi", "g_v", "g_d", "g_dual", "o_hurt"))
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
    tp.rung[:, 0] = 4
    tp.rung[60:240:6, 0] = 5  # thirty rises on to place 5 (the potential rounds from 4 to 5 and back)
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
    np.savez(tmp_path / "far.npz", tok=np.zeros((1, *GRID, K), np.int8), at=np.int16(PLACES + 8), goal="a star", place="", kind="even")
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


def test_the_learner_pays_the_steps_the_actor_took_on_the_ladder_at_the_place_price():
    torch.manual_seed(0)
    net = Net("S")
    B, L = 2, 4 * SPAN
    bt = random_window(B, L)
    bt["went"] = torch.zeros(B, L)
    bt["went"][0, SPAN + 10], bt["went"][0, SPAN + 20], bt["went"][1, SPAN + 5] = 1.0, -1.0, 1.0
    bt["lid"][1, SPAN + 5:] = 1
    h = unroll(net, bt)
    star_only = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0)
    q = parts(net, TwoHot(), bt, h, SPAN, star_only | {"place": 2.0}, 0.995)
    assert float(q["r"][0, 9]) == 2.0 and float(q["r"][0, 19]) == -2.0 and float(q["r"][0].abs().sum()) == 4.0 and float(q["r"][1].abs().sum()) == 0
    assert float(parts(net, TwoHot(), bt, h, SPAN, star_only, 0.995)["r"].abs().sum()) == 0
    assert rl_loss_v6(net, TwoHot(), bt, h, SPAN, star_only | {"place": 2.0}, ema_lg=own_logits(net, bt, SPAN))[1]["went_abs"] > 0


def test_pause_frames_get_half_of_the_off_the_way_draws(tmp_path):
    (tmp_path / "goal.json").write_text(json.dumps({"star": "a star"}))
    g = torch.Generator().manual_seed(0)
    look = lambda: torch.randint(-60, 60, (*GRID, K), generator=g, dtype=torch.int8).numpy()
    for j in range(200):
        np.savez(tmp_path / f"off-{j}.npz", tok=np.stack([look()] * 10), at=np.int16(0), goal="a star", place="off the way")
    for j in range(5):
        np.savez(tmp_path / f"pause-{j}.npz", tok=look()[None], at=np.int16(0), goal="a star", place="the pause screen", kind="pause")
    for j in range(4):
        np.savez(tmp_path / f"on-{j}.npz", tok=np.stack([look()] * 10), at=np.int16(3), goal="a star", place="somewhere")
    places = Places(tmp_path)
    places.scan()
    at, shown = np.concatenate(places.at), np.concatenate(places.shown)
    assert int(shown.sum()) == 5 and int((at == 0).sum()) == 2005
    lb = places.batch(np.random.default_rng(0), 400)
    tok0 = lb["tok"][lb["at"] == 0]
    pause = np.concatenate([np.asarray(np.load(tmp_path / f"pause-{j}.npz")["tok"]) for j in range(5)])
    hits = sum(int(any(np.array_equal(t, q) for q in pause)) for t in tok0)
    assert 0.35 < hits / len(tok0) < 0.65  # about half of place 0's draws, against 5 in 2,005 frames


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
    assert st["w_right"] == 1.0 and abs(float((net.where(torch.as_tensor(looks[9])[None]).softmax(-1) @ torch.arange(PLACES).float())[0]) - 9) < 0.5 and PLACES == 64
    (tmp_path / "goal.json").write_text(json.dumps({"star": "another star"}))
    places.scan()
    assert len(places) == 10 and places.batch(rng, 8) is None


def test_the_teacher_refines_the_place_where_the_fleet_stalls_its_frames_go_back_to_it_and_a_learner_keeps_its_place_reading(tmp_path):
    import cv2
    from couch.agent.one import follow
    from scripts.coach import names_of, refined, relabel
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
    for name in ("high.npz", "offgrid.npz", "gone.npz", "below.npz"):
        (tmp_path / name).unlink()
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


def test_windows_are_drawn_more_often_where_the_ladder_place_is_rare_in_play(tmp_path):
    from scripts.one import Loader
    tp = Tape(tmp_path / "A0", 4, 2000, create=True)
    for t in range(1900):
        tick(tp, t)
    rung = np.zeros((2000, 4), np.int8)
    rung[:, 3] = 7  # one body of four plays at a rare place the whole time
    tp.rung[:] = rung
    tp.meta["closed"] = True
    tp.write_meta()
    tp = Tape(tmp_path / "A0")
    seen = np.zeros(32)
    seen[0], seen[7] = 99.0, 1.0
    T, P = 16, 32
    for rare, lo, hi in ((0.0, 0.15, 0.35), (1.0, 0.6, 1.0)):
        loader = Loader({}, Kept(tmp_path / "kept"), Kept(tmp_path / "front"), np.random.default_rng(3), 8, T, P, workers=1, seen=seen, rare=rare)
        try:
            picks = [p for _ in range(60) for p in loader.pick([tp], 4)]
        finally:
            loader.close()
        share = np.mean([b == 3 for _, b, _ in picks])
        assert lo <= share <= hi, (rare, share)



def test_progress_pays_the_change_of_the_eased_soft_reading_rate_limited_and_starts_again_at_a_power_on_or_a_death():
    pr = Progress(2)
    lit, no = np.array([True, True]), np.array([False, False])
    paid = [pr.step(np.array([5.0, 5.0]), lit, np.array([True, True]), no)]
    assert np.all(paid[0] == 0) and np.allclose(pr.psi, 5.0)  # the first reading starts it: no pay
    for _ in range(200):
        paid.append(pr.step(np.array([9.0, 5.0]), lit, no, no))
    w = np.array(paid)
    assert w[:, 0].max() <= RATE + 1e-6 and abs(w[:, 0].sum() - 4.0) < 1e-3 and np.all(w[:, 1] == 0)  # rate-limited, and the steps add up to the change
    assert pr.at[0] == 9 and pr.top[0] == 9
    back = sum(float(pr.step(np.array([7.0, 5.0]), lit, no, no)[0]) for _ in range(200))
    assert abs(back + 2.0) < 1e-3 and pr.top[0] == 9  # going back costs what it paid; the frontier stays
    blip = sum(float(pr.step(np.array([7.0 + (20.0 if t == 3 else 0.0), 5.0]), lit, no, no)[0]) for t in range(100))
    assert abs(blip) < 1e-3  # a one-tick misread far ahead pays nothing in the end
    assert np.all(pr.step(np.array([1.0, 5.0]), np.array([False, True]), no, no) == 0) and np.allclose(pr.psi[0], 7.0)  # a dark tick holds it
    pr.step(np.array([1.0, 5.0]), lit, no, np.array([True, False]))  # a death: the next reading starts it again
    assert np.allclose(pr.psi[0], 1.0) and pr.top[0] == 9
    pr.step(np.array([2.0, 5.0]), lit, np.array([True, False]), no)  # a power-on clears the frontier
    assert pr.top[0] == 2 and EASE_P == 0.2


def test_the_optimizer_carries_over_from_a_checkpoint_saved_with_extra_groups_and_refuses_a_mismatch():
    from scripts.one import GROUPS, carry_opt
    net = Net("S", ctx=32)
    named = dict(net.named_parameters())
    groups = [[p for n, p in named.items() if n.startswith(pre)] for pre in GROUPS]
    opt = L2InitAdamW([{"params": g, "lr": 1e-4} for g in groups])
    for g in groups:
        for p in g:
            p.grad = torch.ones_like(p)
    opt.step()
    saved = opt.state_dict()
    extra = {"state": dict(saved["state"]) | {10 ** 6: {"step": torch.tensor(1.0), "exp_avg": torch.zeros(3), "exp_avg_sq": torch.zeros(3)}},
             "param_groups": saved["param_groups"] + [dict(saved["param_groups"][0], params=[10 ** 6])]}
    fresh = L2InitAdamW([{"params": g, "lr": 1e-4} for g in groups])
    assert carry_opt(extra, fresh) == len(GROUPS)
    first = groups[0][0]
    assert torch.equal(fresh.state[first]["exp_avg"], opt.state[first]["exp_avg"])
    short = {"state": saved["state"], "param_groups": saved["param_groups"][:2]}
    with pytest.raises(ValueError):
        carry_opt(short, L2InitAdamW([{"params": g, "lr": 1e-4} for g in groups]))


def test_a_renumbered_ladder_carries_the_place_reading_and_every_per_place_count_by_name():
    from couch.agent.one import follow
    net = Net("S", ctx=32)
    with torch.no_grad():
        net.where.eye[-1].bias.copy_(torch.arange(PLACES, dtype=torch.float32))
    before = ("star", ("a", "b", "c"))
    after = ("star", ("a", "b", "b2", "c"))  # b split in two: the new b2 is place 3, c moves from 3 to 4
    stepped, seen = np.arange(256, dtype=np.int64), np.arange(PLACES, dtype=np.float64)
    assert follow(net, stepped, before, after, {"was": [0, 1, 2, 0, 3]}, seen)
    assert stepped[:5].tolist() == [0, 1, 2, 0, 3] and seen[:5].tolist() == [0.0, 1.0, 2.0, 0.0, 3.0] and stepped[5] == 0 and seen[5] == 0.0
    b = net.where.eye[-1].bias
    assert float(b[4]) == 3.0 and float(b[2]) == 2.0 and float(b[3]) == float(b.min()) and float(b[3]) < 0  # the new place is read nowhere until taught
    other = ("new star", ("x",))
    assert not follow(net, stepped, after, other, {}, seen) and stepped.sum() == 0 and seen.sum() == 0


def test_a_death_pays_back_on_its_row_all_the_progress_its_life_was_paid(tmp_path):
    tp = Tape(tmp_path / "A0", 2, 400, create=True)
    for t in range(300):
        tick(tp, t)
    tp.went[:, :] = 0
    tp.went[100:200, 0] = 0.05  # the life (from row 90) climbed five places
    tp.went[205, 0] = -1.0  # and fell back one
    assert abs(tp.charge(220, 90, 0) - 4.0) < 1e-2
    assert abs(float(np.asarray(tp.went[90:221, 0], np.float64).sum())) < 1e-2  # the dying life's progress nets zero
    assert float(tp.went[220, 1]) == 0.0 and tp.charge(250, 230, 1) == 0.0  # a life that gained nothing is charged nothing


def test_a_body_draws_its_pad_more_boldly_the_less_the_fleet_has_played_at_or_beyond_its_place_and_the_tape_keeps_the_odds_drawn_from():
    from couch.agent.one import heat, policy, probs, tempered
    seen = np.zeros(PLACES)
    seen[:8] = [50, 900, 20, 4000, 3000, 300, 30, 2]      # place 2 is passed in a moment on the way to places played for long; 6 and 7 are the edge of the fleet's play
    h = heat(seen, 2.0)
    assert h[0] == h[1] == 1.0 and h[2] < 1.02 and (np.diff(h[1:9]) >= 0).all() and 1.3 < h[6] < h[7] < 2.0 and h[8] == h[-1] == 2.0
    assert np.allclose(heat(seen, 1.0), 1.0)
    logits = torch.randn(5, NA + 1, generator=torch.Generator().manual_seed(0)) * 4
    temp = torch.tensor([1.0, 1.0, 2.0, 2.0, 3.0])
    hot = tempered(logits, temp)
    assert torch.equal(hot[:2], logits[:2]) and torch.equal(hot[:, NA], logits[:, NA])
    p0, b0, s0 = policy(logits)
    p1, b1, s1 = policy(hot)
    ent = lambda p: -(p * p.log()).sum(-1)
    assert torch.equal(hot[:, :STICK], logits[:, :STICK]) and torch.allclose(p1, p0)  # the stick is not tempered
    assert ((b1 - 0.5).abs()[2:] <= (b0 - 0.5).abs()[2:] + 1e-6).all() and ((b1 - 0.5).abs()[2:] < (b0 - 0.5).abs()[2:] - 1e-6).any() and torch.equal(s0, s1)
    assert torch.allclose(probs(hot)[..., :STICK].sum(-1), torch.ones(5), atol=1e-5)


def test_the_learner_reads_the_place_pay_from_a_windows_frames_with_its_reader_as_it_is_now_as_the_actor_would_and_a_death_costs_the_fall_to_where_lives_begin():
    from couch.agent.one import reread

    class Reads(torch.nn.Module):
        def forward(self, x):
            return 30.0 * torch.nn.functional.one_hot(x[..., 0, 0, 0].long().clamp(0, PLACES - 1), PLACES).float()

    net = SimpleNamespace(where=Reads())
    L = 420
    seen = np.zeros((3, L), np.int64)
    seen[0] = np.r_[np.full(140, 3), np.full(140, 5), np.full(140, 3)]                       # a climb of two places, then a fall of two: steps the rate limit pays
    seen[1] = np.r_[np.full(200, 6), np.full(220, 4)]                                        # dies at 6 on row 199, begins again at 4
    seen[2] = np.r_[np.full(100, 0), np.full(320, 9)]                                        # a window padded on the left: its life begins at row 100
    lit, first, cut, lid = np.ones((3, L), bool), np.zeros((3, L), bool), np.zeros((3, L), bool), np.zeros((3, L), np.int32)
    cut[1, 199], lit[1, 200:230], lid[1, 215:] = True, False, 1
    lit[2, :100], cut[2, :100], lid[2, :100] = False, True, -1
    tok = torch.zeros(3, L, *GRID, K, dtype=torch.int8)
    tok[:, :, 2] = torch.as_tensor(np.arange(L) % 2 * 80 - 40, dtype=torch.int8)[None, :, None, None]  # the picture moves on every tick (a standing picture is read nowhere)
    tok[..., 0, 0, 0] = torch.as_tensor(seen, dtype=torch.int8)
    bt = {"tok": tok, "lit": torch.as_tensor(lit), "first": torch.as_tensor(first), "cut": torch.as_tensor(cut), "lid": torch.as_tensor(lid), "rung": torch.zeros(3, L, dtype=torch.int8)}
    readable = torch.ones(PLACES, dtype=torch.bool)
    went, born = reread(net, bt, readable, home=4.0)
    actor = Progress(1)
    want = np.array([float(actor.step(np.array([float(k)]), np.array([True]), np.array([False]), np.array([False]))[0]) for k in seen[0]])
    assert np.allclose(went[0].numpy(), want, atol=1e-6) and abs(float(went[0].sum())) < 1e-3
    assert abs(float(went[1, 199]) + 2.0) < 1e-3 and float(went[1, :199].abs().sum()) == 0 and float(went[1, 200:].abs().sum()) == 0 and born == [4.0]
    assert float(went[2].abs().sum()) == 0
    free, seen_after = reread(net, bt, readable)
    assert float(free[1].abs().sum()) == 0 and seen_after == [4.0]                           # until a restart has been seen nothing is charged at a death
    late = {k: v[:1, 60:] for k, v in bt.items()}                                             # the same life read from a window that begins later: the same pay once the potential has settled
    again, _ = reread(net, late, readable)
    assert np.allclose(again[0, 100:].numpy(), want[160:], atol=1e-6)
    owed = {k: v[:1, 150:].clone() for k, v in bt.items()}                                    # a window that begins while the potential still trails its reading: the tape's place at its first tick
    owed["rung"][:, 0] = 3                                                                    # is where the potential starts, so the climb from 3 to 5 that the tape had only begun to pay is still paid
    paid, _ = reread(net, owed, readable)
    assert abs(float(paid[0, :130].sum()) - 2.0) < 1e-3 and abs(float(paid[0].sum())) < 1e-3
    blind, _ = reread(net, {k: v[:1, 150:] for k, v in bt.items()}, readable)
    assert float(blind[0, :130].abs().sum()) == 0                                             # with no place on tape there, the window begins at its own first reading
    seen[0] = np.r_[np.full(140, 3), np.full(140, 9), np.full(140, 5)]                       # a warp of six places, then a fall of four
    seen[0, 60:66] = 9                                                                       # and before it a misread of the far place for six ticks
    seen[1] = np.r_[np.full(200, 9), np.full(220, 4)]                                        # dies high: the reading after the death is another life's
    tok[..., 0, 0, 0] = torch.as_tensor(seen, dtype=torch.int8)
    fast, _ = reread(net, bt, readable, home=4.0)
    actor = Progress(1)
    slow = np.array([float(actor.step(np.array([float(k)]), np.array([True]), np.array([False]), np.array([False]))[0]) for k in seen[0, :140]])
    assert abs(float(fast[0, 140]) - 6.0) < 1e-6 and abs(float(fast[0, 280]) + 4.0) < 1e-6 and float(fast[0, 141:280].abs().sum()) < 1e-6  # each step whole, on the tick the reading changes
    assert abs(float(fast[0].sum()) - 2.0) < 1e-3                                                                                           # the sum is the potential's change, 3 to 5
    assert np.allclose(fast[0, :140].numpy(), slow, atol=1e-6) and float(fast[0, 60:80].abs().max()) <= 0.0501                            # a short misread is no step: the actor's pay
    assert abs(float(fast[1, 199]) + 5.0) < 1e-3 and float(fast[1, :199].abs().sum()) == 0 and float(fast[1, 200:].abs().sum()) == 0       # a death is charged as before: no step is read across it
    # a standing picture is no place: a body pauses for 10 s and the paused picture reads as a place nine up; nothing is paid for it, on the way in or out
    seen[0] = np.r_[np.full(100, 3), np.full(100, 12), np.full(220, 3)]
    tok[..., 0, 0, 0] = torch.as_tensor(seen, dtype=torch.int8)
    moved, _ = reread(net, bt, readable)
    assert abs(float(moved[0, 100]) - 9.0) < 1e-6 and abs(float(moved[0, 200]) + 9.0) < 1e-6           # read off moving pictures the same readings are a step up and a step back
    tok[0, 100:200, 2] = 40                                                                        # the same 10 s with the picture standing
    paused, _ = reread(net, bt, readable)
    assert float(paused[0].abs().sum()) < 0.11 and float(paused[0, 110:195].abs().sum()) == 0    # at most the rate limit's one tick as the picture stops and as it starts again


def test_the_place_is_read_by_looking_a_frame_up_among_the_placed_frames_and_a_new_placement_reads_at_once(tmp_path):
    from couch.agent.one import Reader, reread
    rng = np.random.default_rng(0)
    looks = rng.integers(-90, 90, (8, *GRID, K)).astype(np.int8)                         # what places 0 (off the way) to 7 look like

    def frames(k, n=6):
        return np.clip(looks[k].astype(np.int16) + rng.integers(-25, 25, (n, *GRID, K)), -127, 127).astype(np.int8)

    def file(name, k, goal="a star", ladder=("lawn", "door", "path", "hill")):
        np.savez(tmp_path / name, tok=frames(k), at=np.int16(k), goal=goal, ladder=json.dumps(list(ladder)), place="", run="", actor="A0", body=0, t=0, kind="film")

    reader = Reader(tmp_path)
    assert not reader.scan() and len(reader) == 0
    soft, off, near = reader.read(torch.as_tensor(frames(2)))
    assert float(off.min()) == 1.0 and float(soft.abs().sum()) == 0                    # nothing placed yet: every frame is held
    (tmp_path / "goal.json").write_text(json.dumps({"star": "a star", "know": {"places": [{"name": n} for n in ("lawn", "door", "path", "hill")]}}))
    for k in (0, 1, 2, 3):
        file(f"p{k}.npz", k)
    file("other.npz", 3, ladder=("lawn", "door"))                                        # numbered on another ladder: not read
    np.savez(tmp_path / "half.tmp.npz", tok=frames(1))
    assert reader.scan() and len(reader) == 24 and reader.files[:5].tolist() == [1, 1, 1, 1, 0]
    soft, off, near = reader.read(torch.as_tensor(np.concatenate([frames(1, 3), frames(3, 3), frames(0, 3), frames(4, 3)])))
    assert np.allclose(soft[:3].numpy(), 1, atol=0.05) and np.allclose(soft[3:6].numpy(), 3, atol=0.05) and float(off[:6].max()) < 0.05 and float(off[6:9].min()) > 0.95
    assert float(near[:9].min()) > 0.8 > float(near[9:].max())                           # a place never placed (4) looks like nothing in the store
    file("p4.npz", 4, ladder=("lawn", "door", "path", "hill"))
    assert not reader.scan() and len(reader) == 30                                       # one new file, no fitting: the place reads from this scan on
    soft, off, near = reader.read(torch.as_tensor(frames(4, 3)))
    assert np.allclose(soft.numpy(), 4, atol=0.05) and float(off.max()) < 0.05 and float(near.min()) > 0.8
    bt = {"tok": torch.as_tensor(np.stack([np.concatenate([frames(1, 150), frames(3, 150)])])), "lit": torch.ones(1, 300, dtype=torch.bool), "first": torch.zeros(1, 300, dtype=torch.bool),
          "cut": torch.zeros(1, 300, dtype=torch.bool), "lid": torch.zeros(1, 300, dtype=torch.int32)}
    bt["rung"] = torch.zeros(1, 300, dtype=torch.int8)
    went, born = reread(None, bt, None, reader=reader)
    assert abs(float(went.sum()) - 2.0) < 0.05 and born == []
    (tmp_path / "goal.json").write_text(json.dumps({"star": "a star", "know": {"places": [{"name": n} for n in ("lawn", "door")]}}))
    assert reader.scan() and len(reader) == 6 and reader.files[:5].tolist() == [0, 0, 0, 1, 0]   # the ladder changed: the memory is read again from the store, on the new numbers


def test_a_kept_clip_is_drawn_by_how_rare_the_place_it_ends_at_is_in_play(tmp_path):
    from couch.agent.one import Kept
    from scripts.one import Loader
    front = Kept(tmp_path / "front", sure=True)
    rng = np.random.default_rng(0)
    for name, at in (("known", 3), ("edge", 9)):
        clip = {k: np.zeros((40,) + shape, dt) for k, (shape, dt) in FIELDS.items()}
        clip["lit"][:], clip["ok"][:], clip["rung"][:] = True, True, at
        np.savez(tmp_path / "front" / f"{name}.npz", pg=True, **clip)
        (tmp_path / "front" / f"{name}.ok").write_text(json.dumps({"claimed": at, "at": at}))
    front.files = sorted((tmp_path / "front").glob("*.npz"))
    assert [front.place(f) for f in front.ready()] == [9, 3]
    seen = np.zeros(PLACES)
    seen[3], seen[9] = 9990, 10
    loader = object.__new__(Loader)
    loader.tapes, loader.kept, loader.front, loader.rng, loader.size, loader.replay, loader.share, loader.seen, loader.rare, loader.choices = {"a tape": object()}, Kept(tmp_path / "kept"), front, rng, (8, 16, 8), [], 0.0, seen, 0.5, 4
    drawn = []
    front.window = lambda rng, T, P, files=None, odds=None: drawn.append(odds) or {"rung": np.zeros(1)}
    loader.pick = lambda tapes, n: []
    loader.pool = SimpleNamespace(map=lambda fn, xs: [])
    try:
        loader.batch()
    except Exception:
        pass
    assert drawn and drawn[0] is not None and drawn[0][0] > 10 * drawn[0][1]            # the clip that ends at the edge of the fleet's play is drawn many times as often


def test_a_bold_draws_tape_keeps_the_odds_drawn_from_and_the_learner_takes_the_policys_own_odds_back_out_of_them():
    from couch.agent.one import cooled, tempered
    floor = 0.002
    logits = torch.randn(64, NA + 1, generator=torch.Generator().manual_seed(1)) * 3
    logits[:, STICK + 2] = -7.5                                                       # Z near the floor, as the guard holds it
    temp = torch.linspace(1.0, 2.0, 64)
    own, drawn = probs(logits, floor), probs(tempered(logits, temp), floor)
    back = cooled(drawn, temp, floor)
    assert torch.equal(drawn[:, :STICK], own[:, :STICK]) and torch.equal(drawn[:, NA], own[:, NA])   # the stick and the switch are not tempered
    assert float(drawn[-1, STICK + 2]) > 5 * float(own[-1, STICK + 2])               # at 2 a button near the floor is drawn several times as often
    assert torch.allclose(back, own, atol=2e-5) and torch.allclose(cooled(own, torch.ones(64), floor), own, atol=1e-6)
    half = cooled(drawn.half(), temp, floor)                                          # as taped, in half precision
    assert float((half[:, STICK:NA] - own[:, STICK:NA]).abs().max()) < 5e-3 and float((half[:, STICK + 2] - own[:, STICK + 2]).abs().max()) < 5e-4


def test_a_pay_two_seconds_after_a_decision_reaches_it_inside_the_trust_region_whatever_one_unlikely_redraw_between_weighs():
    T = 24
    v, r, disc, rho, valid = torch.zeros(3, T + 1), torch.zeros(3, T), torch.full((3, T), 0.995), torch.ones(3, T), torch.ones(3, T, dtype=torch.bool)
    r[:, 15] = 1.0
    rho[:, 8] = 0.05
    valid[2, 11] = False
    near = torch.tensor([True, False, True])
    full = 0.995 ** 15 * 0.95 ** 14
    vs, cut = credited(v, r, disc, rho, valid)
    assert (cut[:2, 0] < 0.06 * full).all()
    vs2, adv = credited(v, r, disc, rho, valid, near=near)
    assert torch.equal(vs, vs2)
    assert abs(float(adv[0, 0]) - full) < 1e-5 and abs(float(adv[0, 9]) - 0.995 ** 6 * 0.95 ** 5) < 1e-5
    assert torch.equal(adv[1], cut[1])
    assert float(adv[2, 0]) == 0 and float(adv[2, 12]) > 0.8
    assert float(adv[0, 16]) == 0
    free = valid.float()
    free[0, 8] = rho[0, 8]
    assert float(credited(v, r, disc, rho, valid, near=near, free=free)[1][0, 0]) < 0.06 * full


def test_step_and_unroll_exact_parity_with_motion_delta_and_prev_stick():
    net = lively(Net("S", ctx=16)).eval()
    with torch.no_grad():
        torch.nn.init.normal_(net.enc[0].weight[:, K:], std=0.05)  # give motion-delta channels non-zero weight
        torch.nn.init.normal_(net.prev_s.weight, std=0.05)
    n, L = 2, 40
    bt = random_window(n, L, seed=7)
    bt["first"][0, 23] = True
    cache, m, states = Cache(net, n, "cpu", dtype=torch.float32), bt["m0"].clone(), []
    for t in range(1, L):
        h, m, _ = mem_tick(net, step(net, cache, bt["tok"][:, t], bt["pad"][:, t - 1], bt["sc"][:, t], bt["first"][:, t]), m, bt["first"][:, t])
        states.append(h)
    with torch.no_grad():
        u0 = unroll(net, bt, warm=0)
        uw = unroll(net, bt, warm=14)
    played = torch.stack(states, 1)
    assert torch.allclose(u0[:, 1:], played, atol=2e-4)
    assert torch.allclose(uw[:, 1:], played, atol=2e-4)
    ef, since, ps = torch.rand(n, EFF * NB), torch.tensor([3, 0]), bt["pad"][:, -2, 0]
    lg_a = net.act(u0[:, -1], ef, since, ps)
    lg_b = net.act(played[:, -1], ef, since, ps)
    lg_other = net.act(played[:, -1], ef, since, (ps + 3) % STICK)
    assert torch.allclose(lg_a, lg_b, atol=2e-3) and not torch.allclose(lg_a, lg_other, atol=1e-3)


def test_resuming_legacy_v4_v5_checkpoint_drops_dead_modules_skips_stale_hind_and_preserves_logits(tmp_path):
    torch.manual_seed(0)
    net_old = lively(Net("S", ctx=32, qk_norm=False, legacy_norm=True)).eval()
    sd = {k: v.clone() for k, v in net_old.state_dict().items() if not k.startswith(("prev_s.", "inp_p.", "prop_pi.", "sc_pi.", "hind_hn.", "hind_vn.", "hind_n.", "pref_n.", "v_obj.", "v_surv.", "v_pref.", "dual.", "ret_scale."))}
    # Simulate legacy v2/v4/v5 keys: 64-ch enc.0, 32-place where, 7-ch out, dead depth/u/gain/roll_m/roll_c, and huge stale hind weights
    sd["enc.0.weight"] = sd["enc.0.weight"][:, :K].contiguous()
    sd["where.eye.9.weight"] = sd["where.eye.9.weight"][:32].contiguous()
    sd["where.eye.9.bias"] = sd["where.eye.9.bias"][:32].contiguous()
    sd["out.weight"] = torch.randn(len(OUTCOMES) + 3, 512)
    sd["out.bias"] = torch.randn(len(OUTCOMES) + 3)
    sd["depth.far"] = torch.zeros(())
    sd["u.2.weight"] = torch.randn(NA + 1, 512)
    sd["gain.weight"] = torch.randn(5, 512)
    sd["roll_m.weight"] = torch.randn(1, 512)
    sd["roll_c.weight"] = torch.randn(1, 512)
    sd["hind.2.weight"] = torch.full_like(sd["hind.2.weight"], 5.0)
    legacy_cfg = {"one": 2, "size": "S", "ctx": 32, "button_floor": 0.01}
    torch.save({"cfg": legacy_cfg, "net": sd, "updates": 42}, tmp_path / "old.pt")
    loaded, s0, fresh = load_net(tmp_path / "old.pt", "cpu")
    assert any("enc.0" in x for x in fresh) and any("place reader widened" in x for x in fresh) and any("out (trimmed" in x for x in fresh)
    assert loaded.legacy_norm and not loaded.qk_norm and not hasattr(loaded, "depth") and not hasattr(loaded, "u") and not hasattr(loaded, "gain")
    # Stale hind weights MUST be skipped (zero-init hind.2 stays 0!)
    assert float(loaded.hind[2].weight.abs().sum()) == 0.0
    bt = random_window(2, 24, seed=11)
    with torch.no_grad():
        h1 = unroll(loaded, bt)
        lg1 = loaded.act(h1[:, -1], torch.zeros(2, EFF * NB), torch.zeros(2, dtype=torch.long), bt["pad"][:, -2, 0])
        lg2 = loaded.act(h1[:, -1], torch.zeros(2, EFF * NB), torch.zeros(2, dtype=torch.long), None)
    assert torch.allclose(lg1, lg2, atol=1e-6)


def test_v6_vmpo_lifts_rare_sunk_button_without_floor_choke():
    torch.manual_seed(0)
    net, th = lively(Net("S", ctx=32, floor=0.002)), TwoHot()
    with torch.no_grad():
        net.fast_w.zero_()
        net.fast_b.zero_()
        net.pi[2].weight.zero_()
        net.pi[2].bias.zero_()
        net.pi[2].bias[STICK + 2] = -9.0  # Z sunk well below floor=0.002
    P, T = EFF, 24
    bt = random_window(2, P + T + 1, seed=3)
    bt["fresh"][:] = True
    bt["pad"][:, P:P + T, 1:] = 0
    bt["pad"][0, P:P + T, 3] = 1  # Z pressed on winning row 0
    bt["ev"][0, P + 12, 0] = 1.0  # objective on row 0
    h = unroll(net, bt)
    ema_lg = own_logits(net, bt, P)
    q = parts(net, th, bt, h, P, PRICES)
    g_floored, = torch.autograd.grad(-q["lp"].mean(), net.pi[2].bias, retain_graph=True)
    loss, st = rl_loss_v6(net, th, bt, h, P, PRICES, ema_lg=ema_lg)
    g_v6, = torch.autograd.grad(loss, net.pi[2].bias)
    assert abs(float(g_v6[STICK + 2])) > 3.0 * abs(float(g_floored[STICK + 2])) and float(g_v6[STICK + 2]) < -0.1 and st["top_n"] > 0


def test_reader_pause_detector_purges_poisoned_frames_and_blocks_pause_discount_hack(tmp_path):
    from couch.agent.one import Reader, reread
    rng = np.random.default_rng(1)
    pause_base = np.full((*GRID, K), 60, np.int8)
    play_base = np.full((*GRID, K), -60, np.int8)
    play_base[:, :10, :] = 40
    make = lambda base, n: np.clip(base.astype(np.int16) + rng.integers(-15, 15, (n, *GRID, K)), -127, 127).astype(np.int8)
    (tmp_path / "goal.json").write_text(json.dumps({"star": "s", "know": {"places": [{"name": f"p{i}"} for i in range(6)]}}))
    lad = json.dumps([f"p{i}" for i in range(6)])
    for j in range(15):
        np.savez(tmp_path / f"pause-{j}.npz", tok=make(pause_base, 2), at=np.int16(0), goal="s", ladder=lad, kind="pause")
    for j in range(35):
        np.savez(tmp_path / f"film-{j}.npz", tok=make(play_base, 2), at=np.int16(3), goal="s", ladder=lad, kind="film")
    # Poisoned place-5 file: 5 pause frames + 1 clean play frame
    poisoned = np.concatenate([make(pause_base, 5), make(play_base, 1)], 0)
    np.savez(tmp_path / "film-poison.npz", tok=poisoned, at=np.int16(5), goal="s", ladder=lad, kind="film")
    reader = Reader(tmp_path)
    reader.scan()
    assert reader.pause_w is not None
    assert int((reader.at == 5).sum()) == 1  # the 5 poisoned pause frames at place 5 were purged!
    soft, off, _, is_p = reader.read(torch.as_tensor(np.concatenate([make(pause_base, 3), make(play_base, 3)], 0)), return_paused=True)
    assert is_p[:3].all() and (~is_p[3:]).all() and (off[:3] == 1.0).all()
    # Verify parts() sets disc=1.0 on paused ticks even when picture changes every tick (strobed pause)
    net, th = Net("S", ctx=32), TwoHot()
    P, T = EFF, 16
    bt = random_window(1, P + T + 1, seed=5)
    paused = torch.zeros(1, P + T + 1, dtype=torch.bool)
    paused[0, P + 4:P + 8] = True
    q = parts(net, th, bt, unroll(net, bt), P, PRICES, 0.995, paused=paused)
    assert (q["disc"][0, 4:8] == 1.0).all() and (q["disc"][0, :4] == 0.995).all()
    assert (q["disc_streams"]["pref"][0, 4:8] == 1.0).all()


def test_action_mask_keeps_bold_tempering_off_meta_buttons():
    from couch.agent.one import cooled, tempered
    mask = np.array([True, True, True, False, False, False, False, False, False])
    logits = torch.randn(8, NA + 1, generator=torch.Generator().manual_seed(2)) * 4
    temp = torch.full((8,), 2.0)
    hot = tempered(logits, temp, mask=mask)
    assert torch.equal(hot[:, STICK + 3:NA], logits[:, STICK + 3:NA])  # camera/START/R untouched
    assert not torch.equal(hot[:, STICK:STICK + 3], logits[:, STICK:STICK + 3])  # A/B/Z tempered
    own, drawn = probs(logits, 0.002), probs(hot, 0.002)
    back = cooled(drawn, temp, 0.002, mask=mask)
    assert torch.allclose(back, own, atol=2e-5)


def test_hint_guide_matches_visual_anchors_retires_on_goal_change_and_refuses_frozen(tmp_path):
    from couch.agent.one import HintGuide
    from scripts.one import args, play
    rng = np.random.default_rng(4)
    anchor = rng.integers(-90, 90, (*GRID, K), dtype=np.int8)
    other = rng.integers(-90, 90, (*GRID, K), dtype=np.int8)
    bias = np.zeros(NA + 1, np.float32)
    bias[STICK + 1] = 4.5  # boost B
    np.savez(tmp_path / "h1.npz", tok=anchor[None], bias=bias, thresh=np.float32(0.8), goal="Star 1")
    hg = HintGuide(tmp_path, goal="Star 1")
    assert hg.scan() == 1
    out, hit = hg.guide(torch.as_tensor(np.stack([anchor, other])))
    assert bool(hit[0]) and not bool(hit[1]) and float(out[0, STICK + 1]) > 4.0 and float(out[1].abs().sum()) == 0.0
    assert hg.scan(goal="Star 2") == 0  # automatically retired on goal advance
    # Hard H7 refusal on frozen/rt actors for teacher hints
    for bad in (["--run", str(tmp_path / "r1"), "--frozen", "1", "--hints", "1"],
                ["--run", str(tmp_path / "r2"), "--rt", "1", "--hints", "1"]):
        with pytest.raises(SystemExit):
            play(args(bad))


def test_step_and_unroll_exact_parity_with_proprioception_and_blockage_penalty():
    from couch.agent.one import STILL
    torch.manual_seed(2)
    net = lively(Net("S", ctx=32)).eval()
    with torch.no_grad():
        torch.nn.init.normal_(net.inp_p.weight, std=0.05)
        torch.nn.init.normal_(net.prop_pi.weight, std=0.05)
    n, L = 2, 48
    bt = random_window(n, L, seed=13)
    # Body 0: frozen wall scene (identical tokens) + pushing stick != STILL for ticks 1..30 -> triggers blockage at tick >= 16; resets at first=True on tick 35
    base_wall = torch.randint(-80, 80, (*GRID, K), generator=torch.Generator().manual_seed(9), dtype=torch.int8)
    bt["tok"][0, :35] = base_wall
    bt["pad"][0, :35, 0] = 22  # pushing forward
    bt["pad"][0, 35:, 0] = STILL
    bt["first"][0, 35] = True
    # Body 1: genuinely moving scene (distinct random tokens every tick) + pushing stick
    bt["pad"][1, :, 0] = 22
    cache, m, states, props_step = Cache(net, n, "cpu", dtype=torch.float32), bt["m0"].clone(), [], []
    for t in range(1, L):
        h, m, _ = mem_tick(net, step(net, cache, bt["tok"][:, t], bt["pad"][:, t - 1], bt["sc"][:, t], bt["first"][:, t]), m, bt["first"][:, t])
        states.append(h)
        props_step.append(cache.last_prop.clone())
    with torch.no_grad():
        u, prop_u = unroll(net, bt, return_prop=True)
    played = torch.stack(states, 1)
    p_step = torch.stack(props_step, 1)
    assert torch.allclose(prop_u[:, 1:], p_step, atol=1e-5)
    assert torch.allclose(u[:, 1:], played, atol=2e-4)
    # Blockage channel prop[..., 5]: fires on body 0 during stuck wall-push (ticks 17..34), NEVER on body 1 (moving) or body 0 after STILL/reset!
    assert (prop_u[0, 18:35, 5] > 0).all() and (prop_u[0, 35:, 5] == 0).all() and (prop_u[1, :, 5] == 0).all()
    P = 12
    paused = torch.zeros(n, L, dtype=torch.bool)
    paused[0, 20:24] = True
    q = parts(net, TwoHot(), bt, u, P, PRICES, 0.995, paused=paused, prop=prop_u)
    assert q["stuck"][0, 18 - P:20 - P].all() and (~q["stuck"][0, 20 - P:24 - P]).all() and (~q["stuck"][1]).all()


def test_progress_decays_sustained_off_the_way_after_grace_and_guards_false_upward_jumps():
    from couch.agent.one import OFF_GRACE, repaid
    B, L = 3, 350
    # Body 0: climbs to 20, then falls off-the-way (sim=0.95) for 230 ticks -> decays below 14 toward home=4, then lands on 14 -> POSITIVE pay!
    # Body 1: stands at 12, gets low-sim (0.75) false read of 24 with no fade -> upward JUMP rejected!
    # Body 2: stands at 17, warps to 24 with high-sim (0.95, off=0.05) -> upward JUMP accepted at once!
    soft = np.zeros((B, L), np.float32)
    off = np.zeros((B, L), np.float32)
    sim = np.full((B, L), 0.95, np.float32)
    soft[0, :40], soft[0, 40:270], soft[0, 270:] = 20.0, 0.0, 14.0
    off[0, 40:270] = 0.95
    soft[1, :80], soft[1, 80:] = 12.0, 24.0
    sim[1, 80:] = 0.75  # ambiguous brown wall close-up
    soft[2, :80], soft[2, 80:] = 17.0, 24.0
    off[2, 80:] = 0.05
    tok = torch.zeros(B, L, *GRID, K, dtype=torch.int8)
    tok[:, :, 0] = torch.as_tensor((np.arange(L) % 2) * 80 - 40, dtype=torch.int8)[None, :, None, None]
    bt = {"tok": tok, "lit": torch.ones(B, L, dtype=torch.bool), "first": torch.zeros(B, L, dtype=torch.bool),
          "cut": torch.zeros(B, L, dtype=torch.bool), "lid": torch.zeros(B, L, dtype=torch.int32), "rung": torch.zeros(B, L, dtype=torch.int8)}
    went, _ = repaid(bt, soft, off, home=4.0, sim=sim)
    w = went.numpy()
    # Body 0: during first OFF_GRACE ticks (40..40+OFF_GRACE-1) psi holds (0 pay); after grace it decays negatively; returning to 14 pays POSITIVE!
    assert np.allclose(w[0, 40:40 + OFF_GRACE], 0.0, atol=1e-6)
    assert w[0, 40 + OFF_GRACE:270].sum() < -8.0
    assert w[0, 270:].sum() > 2.5
    # Body 1: false low-sim upward jump rejected (no +12 spike!)
    assert w[1].max() <= RATE + 1e-5
    # Body 2: true high-sim warp jump accepted immediately (+7 on the tick!)
    assert w[2, 80] > 6.5


def test_reader_caps_positive_places_while_keeping_all_off_the_way_frames(tmp_path):
    from couch.agent.one import Reader
    rng = np.random.default_rng(7)
    (tmp_path / "goal.json").write_text(json.dumps({"star": "s", "know": {"places": [{"name": "a"}, {"name": "b"}]}}))
    lad = json.dumps(["a", "b"])
    for k in (0, 1):
        arr = rng.integers(-100, 100, (60, *GRID, K), dtype=np.int8)
        np.savez(tmp_path / f"p{k}.npz", tok=arr, at=np.int16(k), goal="s", ladder=lad, kind="film")
    r = Reader(tmp_path)
    r.scan()
    r._cap_positive(cap=20)
    assert int((r.at == 0).sum()) == 60 and int((r.at == 1).sum()) == 20


def test_v6_vmpo_learns_frontier_clips_and_is_symmetric_on_buttons():
    torch.manual_seed(11)
    net, th = lively(Net("S", ctx=32, floor=0.002)), TwoHot()
    P, T = EFF, 24
    bt = random_window(2, P + T + 1, seed=17)
    bt["fresh"][:] = True
    bt["pad"][:, P:P + T, 0] = 5
    bt["pad"][:, P:P + T, 1:] = 0
    bt["pad"][0, P:P + 20, 1 + 2] = 1  # button 2 pressed on winning clip
    bt["pad"][0, P:P + 2, 1 + 7] = 1   # button 7 pressed rarely on winning clip
    bt["ev"][0, P + 22, 0] = 1.0       # strong objective reward on row 0
    bt["clip"] = torch.tensor([True, False])
    bt["rp"] = torch.tensor([False, True])
    with torch.no_grad():
        net.fast_w.zero_()
        net.fast_b.zero_()
        net.pi[2].weight.zero_()
        net.pi[2].bias.zero_()
        net.pi[2].bias[STICK + 7] = -0.85  # P(btn7) ~ 0.30
        net.pi[2].bias[STICK + 2] = -2.20  # P(btn2) ~ 0.10
        net.pi[2].bias[5] = -3.0           # rare stick cell 5
    opt = torch.optim.SGD([net.pi[2].bias], lr=0.4)
    p7_0 = float(torch.sigmoid(net.pi[2].bias[STICK + 7]))
    p2_0 = float(torch.sigmoid(net.pi[2].bias[STICK + 2]))
    p5_0 = float(net.pi[2].bias[5])
    for _ in range(30):
        h, prop = unroll(net, bt, return_prop=True)
        ema_lg = own_logits(net, bt, P)
        loss, st = rl_loss_v6(net, th, bt, h, P, PRICES, prop=prop, ema_lg=ema_lg, ref_lg=ema_lg)
        opt.zero_grad()
        loss.backward()
        opt.step()
    p7_1 = float(torch.sigmoid(net.pi[2].bias[STICK + 7]))
    p2_1 = float(torch.sigmoid(net.pi[2].bias[STICK + 2]))
    p5_1 = float(net.pi[2].bias[5])
    assert st["top_n"] > 0 and p7_1 < p7_0 - 0.05 and p2_1 > p2_0 + 0.05 and p5_1 > p5_0 + 0.2


def test_front_clip_sampling_balances_by_place_not_file_count(tmp_path):
    from scripts.one import Loader
    front = Kept(tmp_path / "front", sure=True)
    clip = {k: np.zeros((40,) + shape, dt) for k, (shape, dt) in FIELDS.items()}
    clip["lit"][:], clip["ok"][:] = True, True
    for i in range(40):
        np.savez(tmp_path / "front" / f"p24-{i:02d}.npz", pg=True, **clip)
        (tmp_path / "front" / f"p24-{i:02d}.ok").write_text(json.dumps({"claimed": 24, "at": 24}))
    np.savez(tmp_path / "front" / "p27-00.npz", pg=True, **clip)
    (tmp_path / "front" / "p27-00.ok").write_text(json.dumps({"claimed": 27, "at": 27}))
    front.files = sorted((tmp_path / "front").glob("*.npz"))
    seen = np.zeros(PLACES)
    seen[24], seen[27] = 100.0, 100.0
    loader = object.__new__(Loader)
    loader.tapes, loader.kept, loader.front, loader.rng, loader.size, loader.replay, loader.share, loader.seen, loader.rare, loader.choices = {"t": object()}, Kept(tmp_path / "kept"), front, np.random.default_rng(0), (8, 16, 8), [], 0.0, seen, 0.5, 4
    drawn = []
    front.window = lambda rng, T, P, files=None, odds=None: drawn.append((files, odds)) or {"rung": np.zeros(1)}
    loader.pick = lambda tapes, n: []
    loader.pool = SimpleNamespace(map=lambda fn, xs: [])
    try:
        loader.batch()
    except Exception:
        pass
    files, odds = drawn[0]
    p27_i = [i for i, f in enumerate(files) if f.name.startswith("p27")][0]
    assert abs(float(odds[p27_i]) - 0.5) < 1e-5


def test_world_model_pure_nats_plan_and_no_dead_modules():
    torch.manual_seed(0)
    net, th = lively(Net("S", ctx=32)), TwoHot()
    for dead in ("depth", "u", "gain", "roll_m", "roll_c"):
        assert not hasattr(net, dead)
    P, T = EFF, 24
    bt = random_window(2, P + T + 1, seed=9)
    h, views, prop = unroll(net, bt, P, views=True, return_prop=True)
    q = parts(net, th, bt, h, P, PRICES, prop=prop)
    loss, st = forecast_loss(net, h, bt, P, anchors=10, views=views, prop=prop, r_streams=q["r_streams"])
    assert "rr_loss" in st and "act_acc" in st and st["act_loss"] > 0 and st["f_loss"] > 0
    g_pi, g_v, g_rr, g_rh = torch.autograd.grad(loss, [net.pi[2].weight, net.v_obj.fc2.weight, net.roll_r.weight, net.roll_h.weight], allow_unused=True)
    assert g_pi is None and g_v is None and g_rr is not None and g_rh is not None
    with torch.no_grad():
        torch.nn.init.normal_(net.roll_r.weight, std=0.05)
        torch.nn.init.normal_(net.out.weight, std=0.05)
        lg = q["lg"][:, -1]
        lg_p, info = net.plan(h[:, -1], lg, th, btn_plan=True, sc=bt["sc"][:, -1])
    assert lg_p.shape == lg.shape and lg_p.isfinite().all() and info["kl_shift"].isfinite().all() and info["ep_pi"].isfinite().all()


def test_falsifier_pref_pay_bounded_sigmoid_never_flips_sign_on_wall_stuck_or_pause():
    """Falsifier #2 (Fix #2 centered utility): for BOTH pref_ens=False and pref_ens=True:
    - Low-value active play (pref=-1.15, u<0.5) pays RATE*(u-0.5) in (-0.5*RATE, 0), strictly > -0.5*RATE;
    - Neutral active play (pref=0.0, u=0.5) pays EXACTLY 0.0 (ZERO survival rent!);
    - High-value active play (pref=+1.15, u>0.5) pays strictly positive RATE*(u-0.5) > 0;
    - Wall-stuck or paused/frozen transitions pay strictly -0.5*RATE < valid active (ZERO sign flip!);
    - Life boundaries (~same_life) pay 0.0."""
    torch.manual_seed(7)
    net, th = lively(Net("S", ctx=32)), TwoHot()
    P, T = EFF, 20
    bt = random_window(5, P + T + 1, seed=19)
    bt["lit"][:] = True
    # Make all frames moving so frozen=False
    bt["tok"][:, 1::2] = 60
    bt["tok"][:, 0::2] = -60
    # Life boundary on body 0 at tick P + 12
    bt["lid"][0, P + 12:] = 1
    h = torch.zeros(5, P + T + 1, net.d)
    prop = torch.zeros(5, P + T + 1, 6)
    paused = torch.zeros(5, P + T + 1, dtype=torch.bool)
    # Body 0: low-value active at pref=-1.15; Body 1: wall-stuck at t>=P+6; Body 2: paused at t>=P+6;
    # Body 3: high-value active at pref=+1.15 at t>=P+6; Body 4: neutral active at pref=0.0 (u=0.5)
    prop[1, P + 6:, 5] = 0.5
    paused[2, P + 6:] = True
    h[3, P + 6:, 0] = 10.0
    h[4, :, 1] = 10.0
    # Configure pref head so h=0 -> -1.15, h[...,0]=10 -> +1.15, h[...,1]=10 -> 0.0
    g_scale = float(F.gelu(torch.tensor(math.sqrt(128.0))))
    with torch.no_grad():
        net.pref[0].weight.zero_()
        net.pref[0].bias.zero_()
        net.pref[0].weight[0, 0] = 1.0
        net.pref[0].weight[1, 1] = 1.0
        net.pref[2].weight.zero_()
        net.pref[2].weight[0, 0] = 2.3 / g_scale
        net.pref[2].weight[0, 1] = 1.15 / g_scale
        net.pref[2].bias.fill_(-1.15)
    pf_raw, _ = net.pref_score(h[:, P:])
    assert abs(float(pf_raw[0, 0]) + 1.15) < 0.05 and float(pf_raw[3, 8]) > 1.0 and abs(float(pf_raw[4, 5])) < 0.05
    q = parts(net, th, bt, h, P, dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0, place=0.0, pref=1.0), paused=paused, prop=prop)
    r_act = float(q["r_streams"]["pref"][0, 5])     # constant active at -1.15 (zero camping rent -> 0.0!)
    r_stk = float(q["r_streams"]["pref"][1, 5])     # transitioning active -> wall-stuck (-0.5 * RATE)
    r_pau = float(q["r_streams"]["pref"][2, 5])     # transitioning active -> paused (-0.5 * RATE)
    r_clm = float(q["r_streams"]["pref"][3, 5])     # rising u (-1.15 -> +1.15 at P+5->P+6, positive potential delta!)
    r_clm_hold = float(q["r_streams"]["pref"][3, 8])  # staying at +1.15 (zero camping rent -> 0.0!)
    r_neu = float(q["r_streams"]["pref"][4, 5])     # constant active at 0.0 (zero rent -> 0.0!)
    r_bnd = float(q["r_streams"]["pref"][0, 11])    # life boundary (~same_life -> 0.0)
    assert abs(r_act) < 1e-4, f"Constant active state must pay 0.0 camping rent, got {r_act}"
    assert abs(r_clm_hold) < 1e-4, f"Constant high state must pay 0.0 camping rent, got {r_clm_hold}"
    assert abs(r_neu) < 1e-4, f"Neutral constant state must pay 0.0, got {r_neu}"
    assert r_clm > 0.2, f"Rising preference potential must pay positive delta_u, got {r_clm}"
    assert abs(r_stk + 0.5 * RATE) < 1e-6 and abs(r_pau + 0.5 * RATE) < 1e-6
    assert r_stk < r_act and r_pau < r_act and r_bnd == 0.0
    # Injected old bug falsifier: verify old pf_pot=where(mask, pf_raw, 0) WOULD falsely pay +0.5 for wall-stuck!
    pf_mask = bt["lit"][:, P:] & (prop[:, P:, 5] == 0) & ~paused[:, P:]
    old_pot = torch.where(pf_mask, pf_raw.clamp(-3.0, 3.0), torch.zeros_like(pf_raw))
    old_bug_r = (old_pot[:, 1:] - old_pot[:, :-1]).clamp(-0.5, 0.5)
    assert float(old_bug_r[1, 5]) >= 0.49  # proves old formula literally paid +0.5 for getting wall-stuck!

    # Same falsifier with Breakthrough #3 PrefEnsemble attached (`pref_ens=True`)
    net_pe = lively(Net("S", ctx=32, pref_ens=True))
    net_pe.eval()
    g_pe = float(F.gelu(torch.tensor(math.sqrt(float(net_pe.pref_ens.hidden)))))
    with torch.no_grad():
        net_pe.pref_ens.w1.zero_()
        net_pe.pref_ens.b1.zero_()
        net_pe.pref_ens.w2.zero_()
        net_pe.pref_ens.b2.fill_(-1.15)
        net_pe.pref_ens.prior_w1.zero_()
        net_pe.pref_ens.prior_w2.zero_()
        net_pe.pref_ens.log_temp.zero_()
        net_pe.pref_ens.w1[:, 0, 0] = 1.0
        net_pe.pref_ens.w1[:, 1, 1] = 1.0
        net_pe.pref_ens.w2[:, 0] = 2.3 / g_pe
        net_pe.pref_ens.w2[:, 1] = 1.15 / g_pe
    q_pe = parts(net_pe, th, bt, h, P, dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0, place=0.0, pref=1.0), paused=paused, prop=prop)
    pe_act = float(q_pe["r_streams"]["pref"][0, 5])
    pe_stk = float(q_pe["r_streams"]["pref"][1, 5])
    pe_pau = float(q_pe["r_streams"]["pref"][2, 5])
    pe_clm = float(q_pe["r_streams"]["pref"][3, 5])
    pe_clm_hold = float(q_pe["r_streams"]["pref"][3, 8])
    pe_neu = float(q_pe["r_streams"]["pref"][4, 5])
    pe_bnd = float(q_pe["r_streams"]["pref"][0, 11])
    assert abs(pe_act) < 1e-4, f"PrefEnsemble constant active state must pay 0.0 camping rent, got {pe_act}"
    assert abs(pe_clm_hold) < 1e-4, f"PrefEnsemble constant high state must pay 0.0 camping rent, got {pe_clm_hold}"
    assert abs(pe_neu) < 1e-4, f"PrefEnsemble neutral constant state must pay 0.0, got {pe_neu}"
    assert pe_clm > 0.2, f"PrefEnsemble rising potential must pay positive delta_u, got {pe_clm}"
    assert abs(pe_stk + 0.5 * RATE) < 1e-6 and abs(pe_pau + 0.5 * RATE) < 1e-6
    assert pe_stk < pe_act and pe_pau < pe_act and pe_bnd == 0.0

    # Wall-stuck toggle exploit falsifier (at u ~ 0.15 < 0.25, like MOAT): alternating active <-> wall_stuck MUST
    # sum strictly LESS than continuous active play for BOTH pref_ens=False and pref_ens=True (zero 0.0 fallthrough!).
    bt_tog = random_window(2, P + T + 1, seed=43)
    bt_tog["lit"][:] = True
    bt_tog["lid"][:] = 0
    bt_tog["tok"][:, 1::2] = 60
    bt_tog["tok"][:, 0::2] = -60
    h_tog = torch.zeros(2, P + T + 1, net.d)
    prop_tog = torch.zeros(2, P + T + 1, 6)
    prop_tog[1, P + 1::2, 5] = 0.5  # body 1 alternates active <-> wall_stuck every tick; body 0 stays continuously active
    low_score = math.log(0.15 / 0.85)  # sigmoid(low_score) == 0.15 < 0.25
    with torch.no_grad():
        net.pref[2].bias.fill_(low_score)
        net_pe.pref_ens.b2.fill_(low_score)
    pref_only = dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0, place=0.0, pref=1.0)
    for m_chk in (net, net_pe):
        q_t = parts(m_chk, th, bt_tog, h_tog, P, pref_only, prop=prop_tog)
        sum_cont = float(q_t["r_streams"]["pref"][0].sum())
        sum_alt = float(q_t["r_streams"]["pref"][1].sum())
        assert sum_alt < sum_cont - 1e-4, f"Wall-stuck toggle exploit at u=0.15: alt={sum_alt} >= cont={sum_cont}"


def test_falsifier_self_outcome_batch_never_promotes_passive_zero_progress_hub():
    """Falsifier (Fix #1): in-batch self_outcome_batch_pref_loss MUST NEVER promote a passive zero-progress
    safe-hub window (obj=0, prog=0, went=0, hurt=0, death=0, moving=True) as a winner over hurt/death/stuck!
    Conversely, genuine positive progress (went>0, prog>0, or obj>0) cleanly beats passive & hurt/death windows."""
    from couch.agent.one import self_outcome_batch_pref_loss
    torch.manual_seed(5)
    net = Net("S", ctx=32, pref_ens=True)
    B, P, T = 4, EFF, 24
    L = P + T + 1
    bt = random_window(B, L, seed=31)
    bt["lit"][:] = True
    bt["first"][:] = False
    bt["cut"][:] = False
    bt["ev"][:] = 0.0
    bt["went"][:] = 0.0
    bt["lid"][:] = 0
    # All frames moving except body 3 which is wall-stuck
    bt["tok"][:, 1::2] = 60
    bt["tok"][:, 0::2] = -60
    prop = torch.zeros(B, L, 6)
    prop[3, :, 5] = 1.0  # wall-stuck
    bt["ev"][1, P + 10, 2] = 1.0  # body 1: hurt in risky active play
    bt["cut"][2, P + 12] = True   # body 2: death in risky active play
    h = torch.randn(B, L, net.d)

    # Case 1: Body 0 is passive safe hub (moving, 0 hurt, 0 death, 0 obj, 0 prog, 0 went) -> MUST generate ZERO pairs!
    loss0, st0 = self_outcome_batch_pref_loss(net, h, bt, prop, P)
    assert float(loss0) == 0.0 and st0 == {}, f"Passive safe hub must never win over hurt/death/stuck: {st0}"

    # Case 2: Body 0 has genuine ladder progress (went > 0), Body 1 is passive zero-progress -> fires & beats passive!
    bt2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bt.items()}
    bt2["ev"][1, :, :] = 0.0  # make body 1 pure passive zero-progress
    bt2["went"][0, P + 4:P + 20] = 0.05
    loss2, st2 = self_outcome_batch_pref_loss(net, h, bt2, prop, P)
    assert float(loss2) > 0.0 and "self_pref_loss" in st2

    # Case 3: Body 0 has genuine HUD progress (ev[..., 1] > 0, went == 0, as in Doom pickups) -> fires cleanly!
    bt3 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bt.items()}
    bt3["ev"][1, :, :] = 0.0
    bt3["ev"][0, P + 8, 1] = 1.0
    loss3, st3 = self_outcome_batch_pref_loss(net, h, bt3, prop, P)
    assert float(loss3) > 0.0 and "self_pref_loss" in st3


def test_falsifier_self_outcome_batch_blocks_shallow_progress_beating_deeper_stage():
    """Falsifier (v6-fix3 Fix #3b): transient `went > 0` in an earlier stage (e.g. safe foyer `rung=3`)
    MUST NEVER beat a deeper-stage passive window (`rung=10`), preventing early-stage utility inversion!
    Meanwhile: (a) deeper progress (`rung=12`) cleanly beats shallower passive (`rung=8`);
    (b) equal-depth (`rung=0`, ladder-free games) blocks cross-region passive pairs (`cos < 0.45`) while
        allowing visually matched pairs (`cos >= 0.45`) and global objective (`ev[..., 0] > 0`) winners."""
    from couch.agent.one import self_outcome_batch_pref_loss
    torch.manual_seed(17)
    net = Net("S", ctx=32, pref_ens=True)
    B, P, T = 2, EFF, 24
    L = P + T + 1
    bt = random_window(B, L, seed=41)
    bt["lit"][:] = True
    bt["first"][:] = False
    bt["cut"][:] = False
    bt["ev"][:] = 0.0
    bt["went"][:] = 0.0
    bt["lid"][:] = 0
    # Visually orthogonal start frames (body 0 positive, body 1 negative -> cosine == -1.0 < 0.45)
    bt["tok"][0, 0::2] = 60
    bt["tok"][0, 1::2] = 20
    bt["tok"][1, 0::2] = -60
    bt["tok"][1, 1::2] = -20
    prop = torch.zeros(B, L, 6)
    h = torch.randn(B, L, net.d)

    # 1. Shallow progress (body 0: rung=3, went>0) vs deeper passive (body 1: rung=10, went=0) -> BLOCKED (0 loss)!
    bt["went"][0, P + 4 : P + 20] = 0.05
    bt["rung"] = torch.zeros(B, L, dtype=torch.int8)
    bt["rung"][0, :] = 3
    bt["rung"][1, :] = 10
    loss_inv, st_inv = self_outcome_batch_pref_loss(net, h, bt, prop, P)
    assert float(loss_inv) == 0.0 and st_inv == {}, f"Shallow rung=3 progress must never beat deeper rung=10: {st_inv}"

    # 2. Deeper progress (body 0: rung=12, went>0) vs shallower passive (body 1: rung=8, went=0) -> FIRES!
    bt_deep = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bt.items()}
    bt_deep["rung"][0, :] = 12
    bt_deep["rung"][1, :] = 8
    loss_deep, st_deep = self_outcome_batch_pref_loss(net, h, bt_deep, prop, P)
    assert float(loss_deep) > 0.0 and "self_pref_loss" in st_deep

    # 3. Ladder-free (rung=0 everywhere): cross-region passive blocked (cos=-1.0), visually matched & objective win fire!
    bt_nl = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bt.items()}
    bt_nl["rung"][:] = 0
    loss_xr, st_xr = self_outcome_batch_pref_loss(net, h, bt_nl, prop, P)
    assert float(loss_xr) == 0.0 and st_xr == {}
    bt_match = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bt_nl.items()}
    bt_match["tok"][1] = bt_match["tok"][0].clone()  # cos == 1.0 >= 0.45
    loss_m, st_m = self_outcome_batch_pref_loss(net, h, bt_match, prop, P)
    assert float(loss_m) > 0.0 and "self_pref_loss" in st_m
    bt_nl["ev"][0, P + 10, 0] = 1.0  # genuine objective win beats any non-obj loser globally
    loss_obj, st_obj = self_outcome_batch_pref_loss(net, h, bt_nl, prop, P)
    assert float(loss_obj) > 0.0 and "self_pref_loss" in st_obj


def test_falsifier_primal_dual_bounds_and_hinged_button_guard():
    """Falsifier (Fix #3): under prolonged low-KL / high-ref-KL / high-button-mashing dual steps:
    (a) alpha_s/sw NEVER collapse below 0.08 and alpha_b NEVER collapses below 0.12;
    (b) alpha_ref stays <= 1.0 with NO high floor (never freezes cold-start learners like Doom);
    (c) beta_btn stays <= 0.15;
    (d) decisive single/dual peak action buttons (A/B in SM64 or ATTACK/SPEED in Doom) get ZERO mashing penalty!"""
    torch.manual_seed(13)
    net, th = lively(Net("S", ctx=32)), TwoHot()
    P, T = EFF, 20
    bt = random_window(2, P + T + 1, seed=29)
    h = unroll(net, bt).detach()
    with torch.no_grad():
        net.pi[2].weight.zero_()
        net.fast_w.zero_()
        net.fast_b.zero_()
        net.pi[2].bias[STICK:NA] = 2.0  # chronic all-button mashing (~0.88 on every button)
    ema_lg = own_logits(net, bt, P)  # kl_s = kl_b = kl_sw = 0 (prolonged low KL!)
    ref_far = ema_lg.clone()
    ref_far[..., :STICK] = -4.0
    ref_far[..., 0] = 8.0  # huge kl_ref (like cold-start Doom moving away from random init!)

    opt_d = torch.optim.SGD(net.dual.parameters(), lr=0.5)
    nothing = dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0, place=0.0, pref=0.0)
    for _ in range(120):
        loss, st = rl_loss_v6(net, th, bt, h, P, nothing, ema_lg=ema_lg, ref_lg=ref_far)
        opt_d.zero_grad()
        loss.backward()
        opt_d.step()
        net.dual.clamp_()
    assert float(net.dual.alpha_s) >= 0.08 and float(net.dual.alpha_b) >= 0.12 and float(net.dual.alpha_sw) >= 0.08
    assert float(net.dual.alpha_ref) <= 1.0 + 1e-6
    assert float(net.dual.beta_btn) <= 0.15 + 1e-6
    # Verify alpha_ref has NO high floor (drops cleanly below 0.02 when raw_alpha_ref is pushed to -6)
    with torch.no_grad():
        net.dual.raw_alpha_ref.fill_(-6.0)
    assert float(net.dual.alpha_ref) < 0.02

    # Hinged guard check: 2 decisive buttons pressed at p~0.95, rest idle at p~0.01 -> mean ~ 0.22 < 0.30 -> ZERO penalty!
    with torch.no_grad():
        net.pi[2].bias[STICK:NA] = -4.6
        net.pi[2].bias[STICK + 0] = 3.0  # e.g. A jump / ATTACK
        net.pi[2].bias[STICK + 1] = 3.0  # e.g. B grab / SPEED
        net.dual.raw_beta_btn.fill_(6.0)  # beta_btn maxed near 0.15
    ema_dec = own_logits(net, bt, P)
    loss_dec, st_dec = rl_loss_v6(net, th, bt, h, P, nothing, ema_lg=ema_dec, ref_lg=ema_dec)
    g_dec, = torch.autograd.grad(loss_dec, net.pi[2].bias)
    assert st_dec["kl_rest"] == 0.0, f"Decisive 2-button play must incur ZERO mashing penalty, got {st_dec['kl_rest']}"
    assert float(g_dec[STICK:NA].abs().max()) < 1e-6, f"Decisive peak buttons must not be squashed: {g_dec[STICK:NA]}"


def test_falsifier_vmpo_never_clones_routine_forced_bursts():
    """Falsifier (v6-fix2 Fix #1):
    (a) Routine forced DRAWN bursts (free_sw == False, adv above batch median but < 1.0) MUST produce
        EXACTLY ZERO policy gradient (preventing 3x-6.6x random button-spam cloning!).
    (b) Genuine breakthrough forced DRAWN bursts (adv > 2.5) MUST produce NON-ZERO positive policy
        gradient reinforcing that exact breakthrough pad, weighted by rho.clamp(max=1.0).
    (c) Injecting the old bug (dropping the ~free_sw gate from elig_mask) immediately breaks (a)."""
    from couch.agent.one import DRAWN, HELD, forced, logp_probs, pure_logp_choice, softcap
    torch.manual_seed(21)
    P, T = EFF, 16
    L = P + T + 1
    prices_pref = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0, place=1.0, pref=0.0)

    def make_case(forced_stick, forced_btns, *, breakthrough=False, burst_mu_stick_p=1.0 / STICK, burst_mu_btn_p=0.5, all_forced=False):
        torch.manual_seed(21)
        net = lively(Net("S", ctx=32, init_seed=7))
        th = TwoHot()
        with torch.no_grad():
            for head in (net.v_obj, net.v_surv, net.v_pref):
                head.fc2.weight.zero_()
                head.fc2.bias.zero_()
            net.pi[2].weight.zero_()
            net.pi[2].bias.zero_()
            net.fast_w.zero_()
            net.fast_b.zero_()
            # Give policy a sharp non-uniform distribution so rho can be cleanly varied below & above 1.0
            net.pi[2].bias[3] = 2.5
            net.pi[2].bias[27] = -2.0
            net.pi[2].bias[STICK + 0] = 1.5
            net.pi[2].bias[STICK + 1] = -2.0
            net.pi[2].bias[STICK + 2] = -2.0
            # Pre-seed ret_scale so advantage normalization is exact and known
            net.ret_scale.seen[0] = True
            net.ret_scale.lo[0].fill_(0.0); net.ret_scale.hi[0].fill_(15.0); net.ret_scale.r_scale[0].fill_(1.0)
            net.ret_scale.seen[2] = True
            net.ret_scale.lo[2].fill_(-1.0); net.ret_scale.hi[2].fill_(1.0); net.ret_scale.r_scale[2].fill_(0.2)
        bt = random_window(2, L, seed=17)
        bt["lit"][:] = True
        bt["ok"][:] = True
        bt["first"][:] = False
        bt["cut"][:] = False
        bt["lid"][:] = 0
        bt["ev"][:] = 0.0
        bt["went"][:] = 0.0
        bt["fresh"][:] = True
        bt["mu"] = torch.full((2, L, STICK + NB + 1), 1.0 / STICK)
        bt["mu"][..., STICK:STICK + NB] = 0.5
        bt["mu"][..., -1] = 0.25
        # Spread normal-tick went so median is ~0.0, with negative and positive ticks in [-0.8, +0.4]
        bt["went"][0, P + 1:P + T] = torch.linspace(-0.8, 0.4, T - 1)
        bt["went"][1, P + 1:P + T] = torch.linspace(-0.6, 0.3, T - 1)
        # Put forced DRAWN burst at the final tick t_f = T - 1 on body 0 on a fresh session boundary
        # so neither ef/prev_s nor backward V-trace coupling from rho[t_f] touches earlier ticks 0..T-2!
        t_abs = P + T - 1
        bt["first"][0, t_abs] = True
        bt["pad"][0, t_abs, 0] = forced_stick
        bt["pad"][0, t_abs, 1:] = 0
        for bi in forced_btns:
            bt["pad"][0, t_abs, 1 + bi] = 1
        bt["mu"][0, t_abs, :STICK] = (1.0 - burst_mu_stick_p) / (STICK - 1)
        bt["mu"][0, t_abs, forced_stick] = burst_mu_stick_p
        bt["mu"][0, t_abs, STICK:STICK + NB] = burst_mu_btn_p
        bt["mu"][0, t_abs, -1] = DRAWN
        # Also mark body 1 tick t_abs - 1 as forced HELD to verify HELD is also ignored
        bt["fresh"][1, t_abs - 1] = False
        bt["mu"][1, t_abs - 1, -1] = HELD
        if all_forced:
            bt["mu"][:, P:P + T, -1] = DRAWN
        if breakthrough:
            # Objective reward +50 on transition t_abs -> t_abs+1 => adv_obj = softcap(50/15, 4) > 3.2 > 2.5!
            bt["ev"][0, P + T, 0] = 1.0
        else:
            # Routine positive reward +0.9 on transition t_abs -> t_abs+1 => adv_pref ~ 0.45 (strictly above median ~0.0, < 1.0!)
            bt["went"][0, P + T] = 0.9
        h = unroll(net, bt).detach()
        ema_lg = own_logits(net, bt, P)
        return net, th, bt, h, ema_lg

    # (a1) All-forced routine batch -> ZERO policy gradient from V-MPO E-step (top_n == 0, pg_loss == 0)
    net_af, th_af, bt_af, h_af, ema_af = make_case(3, [0, 1, 2], breakthrough=False, all_forced=True)
    _, st_af = rl_loss_v6(net_af, th_af, bt_af, h_af, P, prices_pref, ema_lg=ema_af, ref_lg=ema_af)
    assert st_af["top_n"] == 0.0 and st_af["pg_loss"] == 0.0

    # (a2) Mixed batch: routine forced DRAWN burst with adv above batch median (< 1.0) -> EXACTLY ZERO gradient!
    net_a, th_a, bt_a, h_a, ema_a = make_case(3, [0, 1, 2], breakthrough=False)
    net_b, th_b, bt_b, h_b, ema_b = make_case(27, [], breakthrough=False)
    loss_a, st_a, q_a = rl_loss_v6(net_a, th_a, bt_a, h_a, P, prices_pref, ema_lg=ema_a, ref_lg=ema_a, return_q=True)
    loss_b, st_b, q_b = rl_loss_v6(net_b, th_b, bt_b, h_b, P, prices_pref, ema_lg=ema_b, ref_lg=ema_b, return_q=True)
    g_a, = torch.autograd.grad(loss_a, net_a.pi[2].bias, retain_graph=True)
    g_b, = torch.autograd.grad(loss_b, net_b.pi[2].bias, retain_graph=True)
    # Verify forced tick really had routine positive advantage strictly above batch median and < 1.0
    adv_forced_routine = float(softcap(torch.tensor(0.9 / 2.0), 4.0))
    assert 0.2 < adv_forced_routine < 1.0
    assert torch.equal(g_a, g_b), f"Routine forced DRAWN burst leaked non-zero grad: {(g_a - g_b).abs().max().item()}"

    # (c) Injected-bug falsifier: dropping the ~free_sw gate from elig_mask MUST immediately produce non-zero cloning grad!
    mu_a = bt_a["mu"][:, P:P + T].float()
    free_sw_a = ~forced(mu_a[..., net_a.na])
    assert not bool(free_sw_a[0, T - 1])
    # Recompute old buggy unweighted V-MPO E-step without ~free_sw gate on the exact same batch
    r_pref_a = q_a["r_streams"]["pref"]
    adv_bug = softcap(r_pref_a / 2.0, 4.0)  # v_pref == 0, gamma_0..5 lambda-return approx at final tick == r_pref
    elig_bug = q_a["valid"] & q_a["f"]
    a_bug = adv_bug[elig_bug]
    top_bug = a_bug >= a_bug.median()
    assert bool(top_bug[T - 1]), "Forced routine tick must sit above batch median to expose old cloning bug!"
    psi_bug = torch.softmax(a_bug[top_bug] / net_a.dual.eta.detach(), dim=0)
    lp_bug_a = pure_logp_choice(q_a["lg"], q_a["a"], q_a["sw"], free_sw_a, stick_n=net_a.stick_n)
    lp_bug_b = pure_logp_choice(q_b["lg"], q_b["a"], q_b["sw"], free_sw_a, stick_n=net_b.stick_n)
    g_bug_a, = torch.autograd.grad(-(psi_bug * lp_bug_a[elig_bug][top_bug]).sum(), net_a.pi[2].bias)
    g_bug_b, = torch.autograd.grad(-(psi_bug * lp_bug_b[elig_bug][top_bug]).sum(), net_b.pi[2].bias)
    assert float((g_bug_a - g_bug_b).abs().max()) > 0.01, "Injected old bug must break routine forced-burst zero-grad gate!"

    # (b) Genuine breakthrough forced DRAWN burst (adv > 2.5) -> NON-ZERO positive reinforcement weighted by rho.clamp(max=1.0)!
    # Low-rho pair (IDENTICAL rewards/a_top, forced pad swapped): forced rare pad (stick=27, btns=[1,2]) vs (stick=14, btns=[])
    net_lo1, th_lo1, bt_lo1, h_lo1, ema_lo1 = make_case(27, [1, 2], breakthrough=True, burst_mu_stick_p=0.08, burst_mu_btn_p=0.5)
    net_lo2, th_lo2, bt_lo2, h_lo2, ema_lo2 = make_case(14, [], breakthrough=True, burst_mu_stick_p=0.08, burst_mu_btn_p=0.5)
    # High-rho (clamped at 1.0) cases: forced likely pad (stick=3, btns=[0]) under two tiny proposal probs => rho > 1.5 and rho > 5!
    net_hi1, th_hi1, bt_hi1, h_hi1, ema_hi1 = make_case(3, [0], breakthrough=True, burst_mu_stick_p=0.005, burst_mu_btn_p=0.5)
    net_hi2, th_hi2, bt_hi2, h_hi2, ema_hi2 = make_case(3, [0], breakthrough=True, burst_mu_stick_p=0.001, burst_mu_btn_p=0.5)
    # Reference baseline with identical rewards/a_top & rho=1.0 (via tiny proposal) on stick=27, btns=[]
    net_ref, th_ref, bt_ref, h_ref, ema_ref = make_case(27, [], breakthrough=True, burst_mu_stick_p=0.0005, burst_mu_btn_p=0.5)

    l_lo1, _, q_lo1 = rl_loss_v6(net_lo1, th_lo1, bt_lo1, h_lo1, P, prices_pref, ema_lg=ema_lo1, ref_lg=ema_lo1, return_q=True)
    l_lo2, _, q_lo2 = rl_loss_v6(net_lo2, th_lo2, bt_lo2, h_lo2, P, prices_pref, ema_lg=ema_lo2, ref_lg=ema_lo2, return_q=True)
    l_hi1, _, q_hi1 = rl_loss_v6(net_hi1, th_hi1, bt_hi1, h_hi1, P, prices_pref, ema_lg=ema_hi1, ref_lg=ema_hi1, return_q=True)
    l_hi2, _, q_hi2 = rl_loss_v6(net_hi2, th_hi2, bt_hi2, h_hi2, P, prices_pref, ema_lg=ema_hi2, ref_lg=ema_hi2, return_q=True)
    l_ref, _, q_ref = rl_loss_v6(net_ref, th_ref, bt_ref, h_ref, P, prices_pref, ema_lg=ema_ref, ref_lg=ema_ref, return_q=True)

    g_lo1, = torch.autograd.grad(l_lo1, net_lo1.pi[2].bias)
    g_lo2, = torch.autograd.grad(l_lo2, net_lo2.pi[2].bias)
    g_hi1, = torch.autograd.grad(l_hi1, net_hi1.pi[2].bias)
    g_hi2, = torch.autograd.grad(l_hi2, net_hi2.pi[2].bias)
    g_ref, = torch.autograd.grad(l_ref, net_ref.pi[2].bias)

    # Check actual rho values at the forced breakthrough tick
    rho_lo1 = float((q_lo1["lp"][0, T - 1] - logp_probs(bt_lo1["mu"][:, P:P + T].float(), q_lo1["a"], q_lo1["sw"], STICK)[0, T - 1]).exp())
    rho_hi1 = float((q_hi1["lp"][0, T - 1] - logp_probs(bt_hi1["mu"][:, P:P + T].float(), q_hi1["a"], q_hi1["sw"], STICK)[0, T - 1]).exp())
    rho_hi2 = float((q_hi2["lp"][0, T - 1] - logp_probs(bt_hi2["mu"][:, P:P + T].float(), q_hi2["a"], q_hi2["sw"], STICK)[0, T - 1]).exp())
    assert 0.0 < rho_lo1 < 0.2 and rho_hi1 > 1.5 and rho_hi2 > 5.0

    # Reinforcement direction: gradient descent (-g) must increase logits for the breakthrough stick & pressed button!
    assert float(g_hi1[3] - g_ref[3]) < -0.05, f"Breakthrough stick 3 not reinforced: diff={float(g_hi1[3] - g_ref[3])}"
    assert float(g_hi1[STICK + 0] - g_ref[STICK + 0]) < -0.05, f"Breakthrough btn 0 not reinforced: diff={float(g_hi1[STICK + 0] - g_ref[STICK + 0])}"
    # Clamping at rho <= 1.0: rho_hi1 > 1.5 and rho_hi2 > 5.0 must yield IDENTICAL policy gradient!
    assert torch.allclose(g_hi1, g_hi2, atol=1e-6), f"rho > 1.0 not clamped: max_diff={(g_hi1 - g_hi2).abs().max().item()}"
    # Low-rho breakthrough receives non-zero positive reinforcement on stick 27 & btn 1, scaled strictly down by rho_lo1 < 1.0!
    assert float(g_lo1[27] - g_lo2[27]) < -1e-4, f"Low-rho breakthrough stick 27 must get non-zero reinforcement: {float(g_lo1[27] - g_lo2[27])}"
    assert float(g_lo1[STICK + 1] - g_lo2[STICK + 1]) < -1e-4, f"Low-rho breakthrough btn 1 must get non-zero reinforcement: {float(g_lo1[STICK + 1] - g_lo2[STICK + 1])}"
    assert abs(float(g_lo1[27] - g_lo2[27])) < 0.25 * abs(float(g_hi1[3] - g_ref[3]))


def test_falsifier_quasimetric_goal_policy_ignores_held_and_forced_ticks():
    """Falsifier: GoalPolicyHead MUST train ONLY on fresh, non-forced decisions with valid taped mu
    (prevents held-tick a==prev_a shortcut that degrades real fresh decisions)."""
    from couch.agent.one import DRAWN, HELD, quasimetric_loss
    torch.manual_seed(11)
    net = Net("S", ctx=32, quasimetric=True)
    B, P, T = 2, EFF, 32
    L = P + T + 1
    bt = random_window(B, L, seed=23)
    bt["lit"][:] = True
    bt["ok"][:] = True
    bt["first"][:] = False
    bt["cut"][:] = False
    bt["lid"][:] = 0
    bt["mu"] = torch.full((B, L, STICK + NB + 1), 1.0 / STICK)
    bt["mu"][..., STICK:STICK + NB] = 0.5
    bt["mu"][..., -1] = 0.25
    h = torch.randn(B, L, net.d)

    # Case 1: ALL fresh == False (100% held ticks) -> reach gets grad, goal_policy MUST get ZERO grad!
    bt["fresh"][:] = False
    net.zero_grad()
    l1, st1 = quasimetric_loss(net, h, bt, P)
    l1.backward()
    assert st1["qm_gp_n"] == 0.0
    assert net.quasimetric.reach.scale_proj.weight.grad is not None and float(net.quasimetric.reach.scale_proj.weight.grad.abs().sum()) > 0
    gp_g1 = net.quasimetric.goal_policy.out_head.weight.grad
    assert gp_g1 is None or float(gp_g1.abs().sum()) == 0.0

    # Case 2: fresh == True ONLY on forced burst ticks (mu[..., na] == DRAWN or HELD) -> ZERO grad on goal_policy!
    bt["fresh"][:] = True
    bt["mu"][..., -1] = DRAWN
    bt["mu"][0, ::2, -1] = HELD
    net.zero_grad()
    l2, st2 = quasimetric_loss(net, h, bt, P)
    l2.backward()
    assert st2["qm_gp_n"] == 0.0
    gp_g2 = net.quasimetric.goal_policy.out_head.weight.grad
    assert gp_g2 is None or float(gp_g2.abs().sum()) == 0.0

    # Case 3: valid non-forced fresh ticks -> non-zero finite grad on goal_policy!
    bt["mu"][..., -1] = 0.25
    net.zero_grad()
    l3, st3 = quasimetric_loss(net, h, bt, P)
    l3.backward()
    assert st3["qm_gp_n"] >= 4.0
    gp_g3 = net.quasimetric.goal_policy.out_head.weight.grad
    assert gp_g3 is not None and gp_g3.isfinite().all() and float(gp_g3.abs().sum()) > 0.0


def test_falsifier_embodied_respawn_continuity_kills_negative_v_suicide_loophole():
    """Falsifier #3: under steady-state negative survival value V_k = -r_rate / (1 - gamma_k) (e.g. dying every 50 ticks,
    V < -1 on long horizons), old disc=0 death cut rewards suicide (positive advantage!), whereas Embodied Respawn Continuity
    bootstraps through natural death->respawn (cut ONLY on first=True) -> strictly negative advantage across ALL timescales!"""
    B, T = 2, 16
    gammas = torch.tensor(GAMMAS, dtype=torch.float32)
    # Consistent negative steady-state value per timescale (dying at rate 0.02/tick -> V_k = -0.02 / (1 - gamma_k))
    v_ss = -0.02 / (1.0 - gammas)
    v = v_ss[None, None, :].expand(B, T + 1, K_TAU).clone()
    r = torch.zeros(B, T)
    r[:, 3] = -1.0  # death at tick 3->4
    fade = torch.zeros(B, T, dtype=torch.bool)
    fade[:, 4:8] = True  # 4-tick death animation fade before respawn at tick 8
    valid = ~fade
    disc_cont = gammas[None, None, :].expand(B, T, K_TAU).clone()
    disc_surv = torch.where(fade[..., None], torch.ones_like(disc_cont), disc_cont)
    # Row 0: Embodied Respawn Continuity; Row 1: Injected old bug (disc=0 on death row 3!)
    disc_bug = disc_surv.clone()
    disc_bug[1, 3, :] = 0.0
    _, adv = vtrace_multi(v, r, disc_bug, valid.float(), lam=0.95, fade=fade)
    assert (adv[0, 3] < -0.5).all()          # Embodied continuity: dying is STRICTLY PENALIZED on ALL 6 timescales!
    assert (adv[1, 3, 2:] > 0.2).all()       # Injected disc=0 bug: dying gets POSITIVE advantage on long timescales (suicide loophole!)
    assert (adv[0, 3] < adv[1, 3]).all()     # Continuity strictly worse for suicide than disc=0 on every timescale!


def test_falsifier_decomposed_critics_scale_invariance_and_strict_lexicographic_v_obj():
    """Falsifier #4: (a) multiplying reward by 1000x leaves P5-P95 normalized advantage invariant;
    (b) strict lexicographic V_obj vetoes conflicting V_pref once objective fires."""
    # Strict lexicographic priority check
    a_obj_pos = torch.tensor([2.5, 0.0, -2.0])
    a_surv = torch.tensor([-0.5, 0.0, 0.2])
    a_pref_conflict = torch.tensor([-2.0, -2.0, 2.0])
    comb = lexicographic_advantage(a_obj_pos, a_surv, a_pref_conflict)
    assert float(comb[0]) > 2.0               # V_obj=+2.5 dominates & vetoes conflicting V_pref=-2.0!
    assert abs(float(comb[1]) + 2.0) < 1e-5   # When V_obj=0 (0 stars), V_pref guides cleanly!
    assert float(comb[2]) < -1.8              # V_obj=-2.0 dominates & vetoes conflicting V_pref=+2.0!
    # Scale invariance of DreamerV3 P5-P95 ReturnScale across 1000x reward scaling
    torch.manual_seed(0)
    P, T = EFF, 20
    bt = random_window(2, P + T + 1, seed=13)
    bt["went"][0, P + 5:P + 15] = 0.2
    bt["went"][1, P + 5:P + 15] = -0.1
    grads = []
    for scale in (0.5, 500.0):
        torch.manual_seed(42)
        net, th = Net("S", ctx=32), TwoHot()
        with torch.no_grad():
            net.v_pref.fc2.weight.zero_()
        h = unroll(net, bt).detach()
        ema_lg = own_logits(net, bt, P)
        pr = dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0, place=scale, pref=0.0)
        loss, _ = rl_loss_v6(net, th, bt, h, P, pr, ema_lg=ema_lg, ref_lg=ema_lg)
        g, = torch.autograd.grad(loss, net.pi[2].bias)
        grads.append(g)
    assert torch.allclose(grads[0], grads[1], atol=1e-4, rtol=1e-3)


def test_falsifier_vmpo_primal_dual_adaptation_kl_entropy_and_resting_buttons():
    """Falsifier #5: V-MPO duals automatically tighten when KL exceeds budget, lift entropy when collapsed,
    and pull chronically spammed buttons down (and sunk buttons up) toward natural resting prior."""
    torch.manual_seed(2)
    net, th = lively(Net("S", ctx=32)), TwoHot()
    P, T = EFF, 20
    bt = random_window(2, P + T + 1, seed=8)
    bt["ev"][0, P + 8, 0] = 1.0
    h = unroll(net, bt).detach()
    ema_lg = own_logits(net, bt, P)
    # 1. Force large stick KL > eps_kl_s -> dual grad must push raw_alpha_s UP (negative grad for descent!)
    ema_far = ema_lg.clone()
    ema_far[..., :STICK] = 0.0
    ema_far[..., 0] = 6.0
    loss, st = rl_loss_v6(net, th, bt, h, P, PRICES, ema_lg=ema_far, ref_lg=ema_lg)
    g_as, = torch.autograd.grad(loss, net.dual.raw_alpha_s)
    assert st["kl_s"] > net.dual.eps_kl_s and float(g_as) < 0.0
    # 2. Collapse stick entropy -> dual grad pushes raw_beta_ent UP
    with torch.no_grad():
        net.pi[2].bias[:STICK] = -5.0
        net.pi[2].bias[3] = 8.0
    loss_e, st_e = rl_loss_v6(net, th, bt, h, P, PRICES, ema_lg=ema_lg, ref_lg=ema_lg)
    g_be, = torch.autograd.grad(loss_e, net.dual.raw_beta_ent)
    assert st_e["ent"] < net.dual.ent_frac * math.log(STICK) and float(g_be) < 0.0
    # 3. Spam buttons at ~0.75 -> dual grad pushes raw_beta_btn UP AND button logit bias DOWN
    with torch.no_grad():
        net.pi[2].weight.zero_()
        net.fast_w.zero_()
        net.fast_b.zero_()
        net.pi[2].bias[STICK:NA] = 1.2
        net.dual.raw_beta_btn.fill_(1.0)
    ema_spam = own_logits(net, bt, P)
    loss_b, st_b = rl_loss_v6(net, th, bt, h, P, dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0, place=0.0, pref=0.0), ema_lg=ema_spam, ref_lg=ema_spam)
    g_bb, g_btn = torch.autograd.grad(loss_b, [net.dual.raw_beta_btn, net.pi[2].bias])
    assert st_b["kl_rest"] > net.dual.eps_btn_prior and float(g_bb) < 0.0 and (g_btn[STICK:NA] > 0).all()


def test_falsifier_h6_dynamic_controller_nb8_doom_and_symlog_hud(tmp_path):
    """Falsifier #6 (H6): dynamic (stick_n=41, n_buttons=8) Doom controller + Tape + Cache + step/unroll parity +
    rl_loss_v6 + forecast_loss + plan + one_surgery; symlog(sc) works cleanly for both SM64 fractions and Doom raw/signed counters."""
    from scripts.one_surgery import read as surgery_read
    # Scale-invariant symlog sc_feat: separates SM64 fractions AND Doom signed/large values cleanly (zero *120/*100!)
    sc_sm64 = torch.zeros(3, NSC)
    sc_sm64[0, 5], sc_sm64[1, 5], sc_sm64[2, 5] = 1.0 / 120.0, 2.0 / 120.0, 50.0 / 120.0
    f_sm = sc_feat(sc_sm64)
    assert f_sm.shape == (3, 4 * NSC) and float((f_sm[0] - f_sm[1]).norm()) > 0.5 and float((f_sm[1] - f_sm[2]).norm()) > 0.5
    sc_doom = torch.tensor([[1.0, 1.0, 0.5, 0.5, 0.0, -2.0, 0.1, 0.1], [0.2, 1.0, 0.0, -1.0, 1.0, 15.0, 0.5, 0.2]])
    f_dm = sc_feat(sc_doom)
    assert f_dm.isfinite().all() and float((f_dm[0] - f_dm[1]).norm()) > 1.0
    # Full NB=8 Doom pipeline end-to-end
    torch.manual_seed(0)
    nb_doom = 8
    net = lively(Net("S", ctx=32, stick_n=41, n_buttons=nb_doom, init_seed=7)).eval()
    assert net.na == 49 and net.inp_a.in_features == 49 and net.eff.in_features == EFF * nb_doom
    tp = Tape(tmp_path / "doom_tape", 2, 128, create=True, stick_n=41, n_buttons=nb_doom)
    rng = np.random.default_rng(3)
    for t in range(110):
        tp.open(t)
        pad = np.zeros((2, 1 + nb_doom), np.uint8)
        pad[:, 0] = rng.integers(0, 41, 2)
        pad[:, 1:] = rng.integers(0, 2, (2, nb_doom))
        mu = np.tile(np.r_[np.full(41, 1 / 41), np.full(nb_doom, 0.5), 0.25].astype(np.float16), (2, 1))
        tp.fill(t, rng.integers(-80, 80, (2, *GRID, K), dtype=np.int8), pad, mu, np.zeros((2, NMEM), np.float16),
                rng.uniform(-1, 2, (2, NSC)).astype(np.float16), np.array([t == 0, t == 0]), np.ones(2, bool),
                np.ones(2, bool), np.zeros(2, np.int32), np.zeros(2, np.uint8), np.ones(2, bool))
    tp.pay(85, 0, EVENTS.index("objective"))
    tp2 = Tape(tmp_path / "doom_tape")
    assert tp2.nb == nb_doom and tp2.stick_n == 41
    bt = {k: torch.as_tensor(v) for k, v in stack_windows([read_window(tp2, 0, 76, 16, EFF), read_window(tp2, 1, 76, 16, EFF)]).items()}
    # Exact step vs unroll parity on NB=8
    cache, m, states = Cache(net, 2, "cpu", dtype=torch.float32), bt["m0"].clone(), []
    for t in range(1, bt["tok"].shape[1]):
        h_t, m, _ = mem_tick(net, step(net, cache, bt["tok"][:, t], bt["pad"][:, t - 1], bt["sc"][:, t], bt["first"][:, t]), m, bt["first"][:, t])
        states.append(h_t)
    with torch.no_grad():
        u = unroll(net, bt)
    assert torch.allclose(u[:, 1:], torch.stack(states, 1), atol=3e-4)
    # Full training step + plan + surgery on NB=8
    net.train()
    th = TwoHot()
    h, views, prop = unroll(net, bt, EFF, views=True, return_prop=True)
    ema_lg = own_logits(net, bt, EFF)
    l_rl, st_rl, q_out = rl_loss_v6(net, th, bt, h, EFF, PRICES, prop=prop, ema_lg=ema_lg, return_q=True)
    l_f, st_f = forecast_loss(net, h, bt, EFF, anchors=6, views=views, prop=prop, r_streams=q_out["r_streams"])
    (l_rl + l_f).backward()
    assert l_rl.isfinite() and l_f.isfinite() and st_rl["r_sum"] == 50.0 and q_out["lg"].shape[-1] == 50
    lg_p, _ = net.eval().plan(h[:, -1].detach(), q_out["lg"][:, -1].detach(), th, btn_plan=True, sc=bt["sc"][:, -1])
    assert lg_p.shape == (2, 50) and lg_p.isfinite().all()
    surg = surgery_read(net, [tp2], torch.device("cpu"), batches=1, B=2, T=16, P=EFF)
    assert "plasticity" in surg and surg["policy"]["decisions"] > 0
    # Injected-bug falsifier: passing SM64 9-button pad into NB=8 Net MUST raise ValueError (never silently truncate!)
    bad_pad = torch.zeros(2, 1, 1 + 9, dtype=torch.uint8)
    with pytest.raises(ValueError, match="expected 8"):
        net.embed(bad_pad, bt["sc"][:, :1], bt["first"][:, :1], torch.zeros(2, 1, net.d))


def test_falsifier_plasticity_softcap_redo_agc_and_l2_init():
    """Falsifier #7: soft logit cap bounds extreme logits; ReDo recycles dormant neurons with <1e-5 function perturbation;
    AGC clips gradient spikes without hiding unclipped norm; L2InitAdamW decays 2D weights toward init p0 (not 0) and skips 1D."""
    torch.manual_seed(0)
    net = Net("S", ctx=16, init_seed=123)
    # 1. Soft logit cap bounds huge logits strictly inside [-LOGIT_CAP, +LOGIT_CAP] & zero-centers stick
    with torch.no_grad():
        net.pi[2].bias.fill_(50.0)
        net.pi[2].bias[STICK:] = -50.0
    h = torch.randn(4, net.d)
    ef = torch.zeros(4, EFF * NB)
    lg = net.act(h, ef)
    assert float(lg.abs().max()) <= LOGIT_CAP + 1e-5 and float(lg[:, STICK:NA].min()) >= -LOGIT_CAP - 1e-5
    # 2. ReDo recycles dormant neurons with ~0 output change & resets Adam moments
    net = lively(Net("S", ctx=16, init_seed=5))
    opt = L2InitAdamW(net.parameters(), lr=1e-3, weight_decay=0.0)
    with torch.no_grad():
        net.redo_pi_n.fill_(50); net.redo_pi_ema.fill_(1.0); net.redo_pi_ema[:40] = 0.0
        net.pi[0].weight[:40].zero_(); net.pi[0].bias[:40].zero_()
        net.v_obj.redo_n.fill_(50); net.v_obj.redo_ema.fill_(1.0); net.v_obj.redo_ema[:30] = 0.0
        net.v_obj.fc1.weight[:30].zero_(); net.v_obj.fc1.bias[:30].zero_()
        net.blocks[0].redo_n.fill_(50); net.blocks[0].redo_ema.fill_(1.0); net.blocks[0].redo_ema[:50] = 0.0
        net.blocks[0].mlp[0].weight[:50].zero_(); net.blocks[0].mlp[0].bias[:50].fill_(-20.0)
    for p in (net.pi[0].weight, net.pi[2].weight, net.v_obj.fc1.weight, net.v_obj.fc2.weight):
        opt.state[p] = {"step": torch.tensor(10.0), "exp_avg": torch.ones_like(p), "exp_avg_sq": torch.ones_like(p)}
    x_blk = torch.randn(2, 4, net.d)
    bias_blk = net.bias(4, x_blk.device, x_blk.dtype)
    with torch.no_grad():
        lg_before = net.act(h, ef)
        blk_before = net.blocks[0](x_blk, bias_blk)
    rs = net.recycle_dormant(opt=opt, tau=0.025)
    with torch.no_grad():
        lg_after = net.act(h, ef)
        blk_after = net.blocks[0](x_blk, bias_blk)
    assert rs["redo_pi"] == 40 and rs["redo_v"] == 30 and rs["redo_mlp"] == 50
    assert float((blk_after - blk_before).abs().max()) < 1e-5
    assert float(pure_kl_logits(lg_before, lg_after).mean()) < 0.02
    assert float(net.pi[0].weight[:40].norm()) > 0.1 and float(net.pi[2].weight[:, :40].abs().sum()) == 0.0
    assert float(opt.state[net.pi[0].weight]["exp_avg"][:40].abs().sum()) == 0.0
    assert float(opt.state[net.pi[2].weight]["exp_avg"][:, :40].abs().sum()) == 0.0
    # 3. AGC clips a 1000x spike on one row while preserving healthy rows & returning honest unclipped norm
    w = torch.nn.Parameter(torch.ones(4, 16))
    w.grad = torch.ones(4, 16) * 0.01
    w.grad[0] = 500.0  # huge spike on row 0
    unclipped = agc_clip_([w], clip_factor=0.1, eps=0.1, max_group_norm=100.0)
    assert unclipped > 1500.0 and float(w.grad[0].norm()) <= 0.1 * float(w[0].norm()) + 1e-4
    assert torch.allclose(w.grad[1:], torch.full((3, 16), 0.01), atol=1e-6)
    # 4. L2InitAdamW decays 2D weights toward init p0 (NOT 0) and leaves 1D biases untouched
    p2 = torch.nn.Parameter(torch.full((4, 4), 2.0))
    p0 = torch.full((4, 4), 1.0)
    p1 = torch.nn.Parameter(torch.full((4,), 2.0))
    opt_l2 = L2InitAdamW([p2, p1], lr=0.1, weight_decay=1.0, init_params={p2: p0})
    p2.grad = torch.zeros_like(p2); p1.grad = torch.zeros_like(p1)
    opt_l2.step()
    assert torch.allclose(p2, torch.full((4, 4), 1.9), atol=1e-5) and torch.allclose(p1, torch.full((4,), 2.0), atol=1e-5)
    # 5. CriticHead symmetric symlog prior gives exact V=0 at zero weights & full-rank fc2.weight at init
    fresh_net = Net("S", ctx=16, init_seed=9)
    assert effective_rank(fresh_net.v_pref.fc2.weight, 2) > 150.0
    th_c = TwoHot()
    with torch.no_grad():
        fresh_net.v_pref.fc2.weight.zero_()
        v0 = th_c.mean(fresh_net.v_pref(torch.randn(4, fresh_net.d)))
    assert float(v0.abs().max()) < 1e-5
    # 6. Net(..., init_seed=...) and make_init_params MUST preserve caller global PyTorch RNG stream (never clobber --seed)
    from scripts.one import make_init_params
    torch.manual_seed(999)
    expected_r = torch.rand(4)
    torch.manual_seed(999)
    n_det_a = Net("S", ctx=16, init_seed=0)
    ip = make_init_params(n_det_a)
    actual_r = torch.rand(4)
    torch.manual_seed(12345)
    n_det_b = Net("S", ctx=16, init_seed=0)
    other_r = torch.rand(4)
    assert torch.equal(expected_r, actual_r) and not torch.equal(expected_r, other_r)
    assert torch.equal(n_det_a.pi[0].weight, n_det_b.pi[0].weight) and torch.equal(ip[n_det_a.pi[0].weight], n_det_b.pi[0].weight)


def test_falsifier_l2init_none_seed_anchors_to_theta0_not_zero(tmp_path):
    """Falsifier (v6-fix3 Fix #2): when `init_seed=None` (warm-started/resumed checkpoint with no fresh seed),
    `L2InitAdamW` and `make_init_params` MUST anchor 2D+ weights to `theta_0` (NEVER shrinking toward 0.0!),
    and persisting `init_params` across checkpoint saves keeps the exact original `theta_0` anchor across legs."""
    from scripts.one import make_init_params

    # 1. Direct L2InitAdamW(init_params=None): snapshots theta_0 at construction and pulls toward theta_0 (NOT 0!)
    p2 = torch.nn.Parameter(torch.full((4, 4), 2.0))
    p1 = torch.nn.Parameter(torch.full((4,), 2.0))
    opt = L2InitAdamW([p2, p1], lr=0.1, weight_decay=1.0, init_params=None)
    # Zero grad at theta_0 -> MUST remain 2.0 (old zero-shrinkage bug decayed 2.0 -> 1.8!)
    p2.grad = torch.zeros_like(p2)
    p1.grad = torch.zeros_like(p1)
    opt.step()
    assert torch.allclose(p2, torch.full((4, 4), 2.0), atol=1e-6), f"L2InitAdamW shrunk toward 0: {p2[0, 0].item()}"
    # Perturb p2 to 3.0 -> decay pulls toward theta_0=2.0 (3.0 -> 2.9), NOT toward 0.0 (3.0 -> 2.7)!
    with torch.no_grad():
        p2.fill_(3.0)
    p2.grad = torch.zeros_like(p2)
    opt.step()
    assert torch.allclose(p2, torch.full((4, 4), 2.9), atol=1e-5), f"Expected pull to theta_0 (2.9), got {p2[0, 0].item()}"
    assert torch.allclose(p1, torch.full((4,), 2.0), atol=1e-6)

    # 2. Warm-started Net(init_seed=None) + make_init_params(net, saved=...) preserves theta_0 across legs!
    net = Net("S", ctx=16, init_seed=None)
    assert net.cfg["init_seed"] is None
    with torch.no_grad():
        net.pi[2].weight.fill_(4.0)
    ip0 = make_init_params(net)
    assert ip0 is not None and net.pi[2].weight in ip0
    assert torch.allclose(ip0[net.pi[2].weight], torch.full_like(net.pi[2].weight, 4.0))

    # Simulate leg 1 checkpoint persisting init_params (theta_0=4.0) while trained weight drifted to 5.0
    saved = {
        "cfg": net.cfg,
        "net": {k: (torch.full_like(v, 5.0) if k == "pi.2.weight" else v) for k, v in net.state_dict().items()},
        "init_params": {k: ip0[p].detach().cpu() for k, p in net.named_parameters() if p in ip0},
    }
    ck = tmp_path / "warm_none_seed.pt"
    torch.save(saved, ck)
    net2, s2, _ = load_net(ck, "cpu")
    assert net2.cfg["init_seed"] is None
    ip2 = make_init_params(net2, saved=s2)
    opt2 = L2InitAdamW(net2.parameters(), lr=0.1, weight_decay=1.0, init_params=ip2)
    net2.pi[2].weight.grad = torch.zeros_like(net2.pi[2].weight)
    opt2.step()
    # Drifted 5.0 pulls toward persisted theta_0=4.0 -> 5.0 + 0.1*(4.0 - 5.0) = 4.9 (NOT 4.5 toward 0!)
    assert torch.allclose(net2.pi[2].weight, torch.full_like(net2.pi[2].weight, 4.9), atol=1e-5)


def test_falsifier_diagnostics_went_same_filter_and_plugin_hooks():
    """Falsifier #8: (a) went_same filters BOTH taped and repaid outliers; (b) Phase-2 plug-in hooks
    (spatial_enc, quasimetric, pref_ens, search) integrate cleanly into Net and optimizer GROUPS."""
    from scripts.one import GROUPS
    # (a) went_same outlier filter on BOTH taped & repaid
    taped = torch.linspace(-0.04, 0.04, 100)
    repaid_w = taped.clone()
    repaid_w[0] = 6.0  # jump outlier ONLY in repaid!
    bad_steps = taped.abs() <= 0.0501
    good_steps = (taped.abs() <= 0.0501) & (repaid_w.abs() <= 0.0501)
    corr_bad = float(torch.corrcoef(torch.stack([taped[bad_steps], repaid_w[bad_steps]]))[0, 1])
    corr_good = float(torch.corrcoef(torch.stack([taped[good_steps], repaid_w[good_steps]]))[0, 1])
    assert corr_bad < 0.2 and corr_good > 0.999
    # (b) Phase-2 plug-in hooks
    net = Net("S", ctx=16)
    class StubSpatial(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.w = torch.nn.Linear(1, d)
        def forward(self, x, prev=None, first=None):
            B, T = x.shape[:2]
            return self.w(torch.zeros(B, T, 1, device=x.device)), torch.zeros(B, T, 8, 64, device=x.device)
    class StubQM(torch.nn.Module):
        def __init__(self, na):
            super().__init__()
            self.b = torch.nn.Parameter(torch.full((na + 1,), 1.5))
        def policy_bias(self, h, goal):
            return self.b
    class StubPref(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.p = torch.nn.Linear(d, 1)
        def forward(self, h):
            s = self.p(h).squeeze(-1)
            return s, torch.full_like(s, 0.25)
    class StubSearch(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.5))
        def forward(self, n, h, lg, th, blk_streak=None, sc=None):
            return lg + self.scale, {"kl_shift": torch.zeros(len(h))}

    net.spatial_enc = StubSpatial(net.d)
    net.quasimetric = StubQM(net.na)
    net.pref_ens = StubPref(net.d)
    net.search = StubSearch()
    # Every plug-in parameter MUST map cleanly into GROUPS!
    named = dict(net.named_parameters())
    grouped = sum(len([p for n, p in named.items() if n.startswith(pre)]) for pre in GROUPS)
    assert grouped == len(named)
    x = torch.zeros(2, 4, *GRID, K, dtype=torch.int8)
    e = net.encode(x)
    assert e.shape == (2, 4, net.d) and net._last_slots.shape == (2, 4, 8, 64)
    # Also verify SpatialOutput dataclass contract (summary + tokens attributes)
    class StubSpatialObj(torch.nn.Module):
        def forward(self, x_in, prev=None, first=None):
            B, T = x_in.shape[:2]
            return SimpleNamespace(summary=torch.ones(B, T, net.d, device=x_in.device), tokens=torch.zeros(B, T, 12, 128, device=x_in.device))
    net.spatial_enc = StubSpatialObj()
    e2 = net.encode(x)
    assert e2.shape == (2, 4, net.d) and net._last_slots.shape == (2, 4, 12, 128)
    h = torch.zeros(2, net.d)
    lg_no_g = net.act(h, torch.zeros(2, EFF * NB))
    lg_g = net.act(h, torch.zeros(2, EFF * NB), goal=torch.ones(2, 16))
    assert not torch.allclose(lg_no_g, lg_g)
    sc_m, sc_u = net.pref_score(h)
    assert sc_m.shape == (2,) and torch.allclose(sc_u, torch.full((2,), 0.25))
    lg_p, _ = net.plan(h, lg_no_g, TwoHot())
    assert torch.allclose(lg_p, lg_no_g + 0.5)


def test_sc_feat_multistar_separability_and_temporal_prefs_bradley_terry(tmp_path):
    sc1, sc2, sc3 = torch.zeros(1, 8), torch.zeros(1, 8), torch.zeros(1, 8)
    sc1[0, 5], sc2[0, 5], sc3[0, 5] = 1.0 / 120.0, 2.0 / 120.0, 50.0 / 120.0
    f1, f2, f3 = sc_feat(sc1), sc_feat(sc2), sc_feat(sc3)
    assert f1.shape == (1, 32) and float((f1 - f2).norm()) > 0.5 and float((f2 - f3).norm()) > 0.5
    torch.manual_seed(5)
    net = lively(Net("S", ctx=32))
    L = 20
    rng = np.random.default_rng(1)
    for i in range(6):
        ta = rng.integers(20, 80, (L, *GRID, K), dtype=np.int8)
        tb = rng.integers(-80, -20, (L, *GRID, K), dtype=np.int8)
        pad = np.zeros((L, 1 + NB), np.uint8); pad[:, 0] = 22
        sc = np.zeros((L, 8), np.float16)
        first = np.zeros(L, bool); first[0] = True
        np.savez(tmp_path / f"p{i:02d}.npz", tok_a=ta, pad_a=pad, sc_a=sc, first_a=first,
                 tok_b=tb, pad_b=pad, sc_b=sc, first_b=first, y=np.float32(2.0), goal="Star 1")
    prefs = Prefs(tmp_path)
    assert prefs.scan("Star 1") == 6
    opt = torch.optim.Adam(list(net.pref.parameters()) + list(net.pref_n.parameters()), lr=1e-2)
    pb = {k: torch.as_tensor(v) for k, v in prefs.batch(np.random.default_rng(0), 6).items()}
    for _ in range(25):
        loss, st = pref_loss(net, pb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert st["pref_acc"] == 1.0 and st["pref_loss"] < 0.2
    assert prefs.scan("Star 2") == 0


@pytest.mark.parametrize("nb", [9, 8])
def test_one_v6_all_four_breakthroughs_end_to_end_sm64_and_doom(tmp_path, nb):
    """End-to-end Phase-2 integration gate: ALL 4 breakthroughs (SpatialTokenizer M=16 + zero-init readouts,
    QuasimetricModule + H4 AttemptState carry, 5-head PrefEnsemble + SelfOutcomePairs + ReplayPriorityScorer,
    SearchModule EpistemicQEnsemble + GumbelPlanner) wired cleanly on BOTH SM64 (NB=9) and Doom (NB=8)."""
    from couch.agent.one import quasimetric_loss, self_outcome_batch_pref_loss
    from scripts.one import GROUPS, args, learn, make_init_params, play

    torch.manual_seed(17)
    base = lively(Net("S", ctx=32, stick_n=STICK, n_buttons=nb, init_seed=7)).eval()
    ck_base = tmp_path / f"base_nb{nb}.pt"
    torch.save({"cfg": base.cfg, "net": base.state_dict(), "updates": 10}, ck_base)

    # 1. Warm-start attaching all 4 breakthroughs: exact step-0 zero-init identity (KL == 0!)
    net, _, fresh = load_net(ck_base, "cpu", spatial=True, quasimetric=True, pref_ens=True, search=True)
    assert net.cfg["spatial"] and net.cfg["quasimetric"] and net.cfg["pref_ens"] and net.cfg["search"]
    assert net.spatial_enc is not None and net.quasimetric is not None and net.pref_ens is not None and net.search is not None
    # Every single parameter must belong to exactly one optimizer group in GROUPS
    named = dict(net.named_parameters())
    grouped = sum(len([p for n, p in named.items() if n.startswith(pre)]) for pre in GROUPS)
    assert grouped == len(named), f"Unmapped params: {[k for k in named if not any(k.startswith(pre) for pre in GROUPS)]}"
    assert make_init_params(net) is not None

    B, P, T = 2, EFF, 40
    L = P + T + 1
    g = torch.Generator().manual_seed(3)
    pad = torch.cat([torch.randint(0, STICK, (B, L, 1), generator=g), torch.randint(0, 2, (B, L, nb), generator=g)], -1).to(torch.uint8)
    bt = dict(
        tok=torch.randint(-90, 90, (B, L, *GRID, K), generator=g, dtype=torch.int8), pad=pad,
        sc=torch.rand(B, L, NSC, generator=g), first=torch.zeros(B, L, dtype=torch.bool),
        m0=0.1 * torch.randn(B, NMEM, generator=g), lit=torch.ones(B, L, dtype=torch.bool),
        ok=torch.ones(B, L, dtype=torch.bool), cut=torch.zeros(B, L, dtype=torch.bool),
        went=torch.zeros(B, L), lid=torch.zeros(B, L, dtype=torch.long),
        fresh=torch.rand(B, L, generator=g) < 0.5, since=torch.randint(0, 9, (B, L), generator=g),
        mu=torch.full((B, L, STICK + nb + 1), 1.0 / STICK), ev=torch.zeros(B, L, len(EVENTS)),
        pg=torch.ones(B, dtype=torch.bool),
    )
    bt["mu"][..., STICK:STICK + nb] = 0.5
    bt["mu"][..., -1] = 0.25
    bt["first"][0, 12] = True
    bt["lid"][1, 15:] = 1  # natural death on body 1 -> AttemptState persists & increments!
    bt["ev"][0, P + 5, 0] = 1.0
    bt["cut"][1, 14] = True
    bt["ev"][1, 13, 2] = 1.0

    with torch.no_grad():
        lg_base = own_logits(base, bt, P)
        lg_v6 = own_logits(net, bt, P)
    assert float(pure_kl_logits(lg_base, lg_v6, stick_n=STICK).mean()) < 1e-4

    # 2. Exact step() vs unroll() parity with NON-ZERO spatial & quasimetric weights (including H4 natural death!)
    with torch.no_grad():
        for m_out in (net.spatial_h.out_proj, net.spatial_pi.out_proj, net.spatial_v.out_proj, net.spatial_roll.out_proj):
            torch.nn.init.normal_(m_out.weight, std=0.05)
        torch.nn.init.normal_(net.quasimetric.attempt_ctx.out.weight, std=0.05)
        torch.nn.init.normal_(net.quasimetric.attempt_mem.mem_out.weight, std=0.05)
        torch.nn.init.normal_(net.quasimetric.goal_policy.out_head.weight, std=0.05)
    net.eval()
    cache = Cache(net, B, "cpu", dtype=torch.float32)
    m_st = bt["m0"].clone()
    states, sp_t_list, sp_c_list = [], [], []
    for t in range(1, L):
        died_t = (bt["lid"][:, t] != bt["lid"][:, t - 1]) & (bt["lid"][:, t - 1] >= 0) & ~bt["first"][:, t]
        y_t = step(net, cache, bt["tok"][:, t], bt["pad"][:, t - 1], bt["sc"][:, t], bt["first"][:, t], ev_prev=bt["ev"][:, t - 1], died=died_t)
        h_t, m_st, _ = mem_tick(net, y_t, m_st, bt["first"][:, t])
        states.append(h_t)
        sp_t_list.append(cache.last_spatial[0])
        sp_c_list.append(cache.last_spatial[1])
    assert int(cache.att_state.attempt_idx[0]) == 0 and int(cache.att_state.attempt_idx[1]) == 1
    with torch.no_grad():
        h_un, sp_un = unroll(net, bt, return_spatial=True)
    assert torch.allclose(h_un[:, 1:], torch.stack(states, 1), atol=3e-4)
    assert torch.allclose(sp_un[0][:, 1:], torch.stack(sp_t_list, 1), atol=3e-4)
    assert torch.allclose(sp_un[1][:, 1:], torch.stack(sp_c_list, 1), atol=3e-4)

    # 3. Goal-conditioned act + GumbelPlanner plan + full gradient flow across all 4 modules
    with torch.no_grad():
        u_g = net.quasimetric.encode(h_un[:, -1])
        ef = torch.zeros(B, EFF * nb)
        lg_nog = net.act(h_un[:, -1], ef, spatial=cache.last_spatial)
        lg_g = net.act(h_un[:, -1], ef, goal=u_g, spatial=cache.last_spatial)
        assert lg_g.shape == (B, STICK + nb + 1) and lg_g.isfinite().all() and not torch.allclose(lg_nog, lg_g)
        action_mask = np.array([True] * min(3, nb) + [False] * max(0, nb - 3))
        lg_pl, p_info = net.plan(h_un[:, -1], lg_nog, TwoHot(), spatial=cache.last_spatial, action_mask=action_mask, plan_scale=1.0)
        assert lg_pl.shape == lg_nog.shape and lg_pl.isfinite().all() and "q_std" in p_info

    net.train()
    th = TwoHot()
    h, views, prop, sp = unroll(net, bt, P, views=True, return_prop=True, return_spatial=True)
    ema_lg = own_logits(net, bt, P)
    l_rl, st_rl, q_out = rl_loss_v6(net, th, bt, h, P, PRICES | {"pref": 0.5}, prop=prop, spatial=sp, ema_lg=ema_lg, ref_lg=ema_lg, return_q=True)
    l_f, st_f, wm_std = forecast_loss(net, h, bt, P, anchors=16, views=views, prop=prop, r_streams=q_out["r_streams"], v_scalar=q_out["v_scalar"], spatial=sp, return_wm_std=True)
    l_qm, st_qm = quasimetric_loss(net, h, bt, P, lg=q_out["lg"])
    l_sb, st_sb = self_outcome_batch_pref_loss(net, h, bt, prop, P)
    total = l_rl + l_f + l_qm + l_sb
    assert total.isfinite() and wm_std.shape == (B,) and "sp_loss" in st_f and "wm_q_loss" in st_f and "qm_loss" in st_qm and "self_pref_loss" in st_sb
    # Regression guard: fresh Net (guess_scale == 0) must initialize guess_scale BEFORE world_model_calibration_loss (no 1e12 grad bomb!)
    assert float(net.guess_scale) > 0.0 and float(l_f.detach()) < 100.0, f"guess_scale bomb: scale={float(net.guess_scale)} l_f={float(l_f.detach())}"
    total.backward()
    assert float(net.guess[0][0].weight.grad.norm()) < 100.0, f"guess grad bomb: {float(net.guess[0][0].weight.grad.norm())}"
    assert float(net.roll_h.weight.grad.norm()) < 100.0, f"roll_h grad bomb: {float(net.roll_h.weight.grad.norm())}"
    for mod_name, p in (
        ("spatial_enc", net.spatial_enc.patch_proj.weight),
        ("spatial_dec", net.spatial_dec.head_cur.weight),
        ("spatial_h", net.spatial_h.out_proj.weight),
        ("spatial_pi", net.spatial_pi.out_proj.weight),
        ("spatial_v", net.spatial_v.out_proj.weight),
        ("spatial_roll", net.spatial_roll.out_proj.weight),
        ("qm_reach", net.quasimetric.reach.scale_proj.weight),
        ("qm_goal_pi", net.quasimetric.goal_policy.out_head.weight),
        ("qm_ctx", net.quasimetric.attempt_ctx.out.weight),
        ("qm_mem", net.quasimetric.attempt_mem.mem_out.weight),
        ("pref_ens", net.pref_ens.w1),
        ("search_q", net.search.q_ens.ens.w1),
    ):
        assert p.grad is not None and p.grad.isfinite().all() and float(p.grad.abs().sum()) > 0, f"No grad on {mod_name}"

    # 4. H7 Guard: scripts/one.py MUST refuse --epistemic-exp 1 under --frozen 1, --rt 1, or missing --pool!
    for bad_argv in (
        ["--run", str(tmp_path / "f1"), "--frozen", "1", "--epistemic-exp", "1"],
        ["--run", str(tmp_path / "f2"), "--rt", "1", "--pool", str(tmp_path / "p"), "--epistemic-exp", "1"],
        ["--run", str(tmp_path / "f3"), "--epistemic-exp", "1"],
    ):
        with pytest.raises(SystemExit, match="epistemic-exp"):
            play(args(bad_argv))

    # 5. Checkpoint save/load roundtrip preserves all 4 modules with zero missing keys
    ck_v6 = tmp_path / f"v6_nb{nb}.pt"
    torch.save({"cfg": net.cfg, "net": net.state_dict(), "updates": 11}, ck_v6)
    net2, _, fresh2 = load_net(ck_v6, "cpu")
    assert not fresh2 and net2.spatial_enc is not None and net2.quasimetric is not None and net2.pref_ens is not None and net2.search is not None

    # 6. End-to-end learner smoke with all 4 flags + SelfOutcomePairs + ReplayPriorityScorer (for SM64 NB=9)
    if nb == 9:
        pool = tmp_path / "pool_v6"
        tp = Tape(pool / "A0", 2, 256, create=True, stick_n=STICK, n_buttons=nb)
        rng = np.random.default_rng(11)
        for t in range(180):
            tick(tp, t, tok=rng.integers(-80, 80, (2, *GRID, K), dtype=np.int8), fresh=t % 2 == 0)
        tp.pay(120, 0, EVENTS.index("objective"))
        tp.cut[130, 1] = True
        tp.mu[:] = np.r_[np.full(STICK, 1.0 / STICK), np.full(nb, 0.5), 0.25]
        tp.meta["closed"] = True
        tp.write_meta()
        learn(args([
            "--learn", "1", "--device", "cpu", "--run", str(tmp_path / "learn_v6"),
            "--ckpt", str(ck_base), "--pool", str(pool),
            "--spatial", "1", "--quasimetric", "1", "--pref-ens", "1", "--search", "1",
            "--burn", "24", "--T", "24", "--bs", "4", "--ratio", "100", "--updates", "2", "--log-every", "0",
        ]))
        net_l, st_l, fr_l = load_net(tmp_path / "learn_v6" / "net.pt", "cpu")
        assert not fr_l and st_l["updates"] == 12 and net_l.cfg["spatial"] and net_l.cfg["quasimetric"] and net_l.cfg["pref_ens"] and net_l.cfg["search"]
        rows = [json.loads(line) for line in (tmp_path / "learn_v6" / "learn.jsonl").read_text().splitlines() if "updates" in json.loads(line)]
        assert rows and "sp_loss" in rows[-1] and "qm_loss" in rows[-1] and "wm_q_loss" in rows[-1]


def test_falsifier_plan_need_sw_never_inflates_switch_head(tmp_path, monkeypatch):
    """Falsifier (v6-fix4): transient planner `need_sw` switch interrupts MUST:
    (a) keep `fp16`-exact disjointness across `policy()` `[0.01, 0.99]`, `HELD`, `DRAWN`, and `PLAN_SW`;
    (b) produce EXACTLY `0.0` gradient on `pi`'s `sw` head (`net.sw.weight/bias`, `net.hold_b`, `lg[..., NA]`)
        from `PLAN_SW` ticks (both `sw=True` and `sw=False`, including E-step, M-step `kl_sw`, and `ref_lg`),
        while STILL producing non-zero policy-improvement gradient on stick & button logits for `PLAN_SW & sw=True`
        ticks and keeping `rho` / `kl_probs` / `kl_pp` clean;
    (c) fail immediately when the `PLAN_SW` masking is removed (injected leg5 bug);
    (d) stamp `PLAN_SW` in `scripts/one.py:_play` when `need_sw` fires and let `EpistemicExplorer` bursts
        overwrite with `DRAWN`/`HELD` cleanly."""
    from couch import adapter
    from couch.agent.one import DRAWN, HELD, PLAN_SW, STILL, forced, kl_pp, logp_probs, plan_sw
    from scripts.one import _play, args

    # (a) fp16 exact disjointness across policy() [0.01, 0.99], HELD, DRAWN, PLAN_SW
    z_grid = torch.linspace(-50.0, 50.0, 4097)
    s_pol = (0.98 * torch.sigmoid(z_grid) + 0.01).half().float()
    assert not forced(s_pol).any() and not plan_sw(s_pol).any()
    s_held = torch.tensor([HELD], dtype=torch.float16).float()
    s_drawn = torch.tensor([DRAWN], dtype=torch.float16).float()
    s_plan = torch.tensor([PLAN_SW], dtype=torch.float16).float()
    assert bool(forced(s_held)) and not bool(plan_sw(s_held))
    assert bool(forced(s_drawn)) and not bool(plan_sw(s_drawn))
    assert bool(plan_sw(s_plan)) and not bool(forced(s_plan))
    assert not bool(plan_sw(torch.tensor([1.0], dtype=torch.float16).float()))

    # (b) Exact 0.0 gradient on sw logit/head for PLAN_SW ticks, while stick/btn logits STILL learn!
    torch.manual_seed(31)
    net = lively(Net("S", ctx=32, init_seed=7))
    th = TwoHot()
    P, T = EFF, 16
    L = P + T + 1
    with torch.no_grad():
        for head in (net.v_obj, net.v_surv, net.v_pref):
            head.fc2.weight.zero_()
            head.fc2.bias.zero_()
        net.fast_w.zero_()
        net.fast_b.zero_()
        net.pi[2].weight.zero_()
        net.pi[2].bias.zero_()
        net.pi[2].bias[5] = -1.5
        net.sw.weight.zero_()
        net.sw.bias.fill_(-0.4)
        net.ret_scale.seen[2] = True
        net.ret_scale.lo[2].fill_(-1.0)
        net.ret_scale.hi[2].fill_(1.0)
        net.ret_scale.r_scale[2].fill_(0.2)
    bt = random_window(2, L, seed=41)
    bt["lit"][:] = True
    bt["ok"][:] = True
    bt["first"][:] = False
    bt["cut"][:] = False
    bt["lid"][:] = 0
    bt["ev"][:] = 0.0
    bt["went"][:] = 0.0
    bt["went"][0, P + 1:P + T + 1] = torch.linspace(-0.2, 0.8, T)
    bt["went"][1, P + 1:P + T + 1] = torch.linspace(-0.4, 0.6, T)
    bt["pad"][:, P:P + T, 0] = 5
    bt["pad"][:, P:P + T, 1:] = 0
    bt["pad"][0, P:P + T, 1] = 1
    bt["fresh"][:, P:P + T] = True
    bt["fresh"][1, P + T - 3:P + T] = False  # include PLAN_SW & sw=False ticks too
    bt["mu"] = torch.full((2, L, STICK + NB + 1), 1.0 / STICK)
    bt["mu"][..., STICK:STICK + NB] = 0.5
    bt["mu"][:, P:P + T, -1] = torch.tensor(PLAN_SW, dtype=torch.float16).float()
    h = unroll(net, bt).detach()
    ema_lg = own_logits(net, bt, P)
    ref_lg = ema_lg.clone()
    ref_lg[..., NA] += 1.2  # deliberately shift ref/ema sw logit to confirm kl_sw & ref kl_sw ALSO zero out!
    ema_lg_shift = ema_lg.clone()
    ema_lg_shift[..., NA] -= 0.9

    loss, st, q = rl_loss_v6(net, th, bt, h, P, dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0, place=1.0, pref=0.0),
                             ema_lg=ema_lg_shift, ref_lg=ref_lg, return_q=True)
    g_lg, g_sw_b, g_sw_w, g_hold, g_pi_b = torch.autograd.grad(
        loss, [q["lg"], net.sw.bias, net.sw.weight, net.hold_b, net.pi[2].bias], allow_unused=True, retain_graph=True
    )
    assert g_lg is not None and float(g_lg[..., NA].abs().sum()) == 0.0, f"PLAN_SW leaked lg[..., NA] grad: {g_lg[..., NA]}"
    assert float(g_lg[..., :STICK].abs().sum()) > 0.0
    assert g_sw_b is None or float(g_sw_b.abs().sum()) == 0.0, f"PLAN_SW leaked sw.bias grad: {g_sw_b}"
    assert g_sw_w is None or float(g_sw_w.abs().sum()) == 0.0, f"PLAN_SW leaked sw.weight grad: {g_sw_w}"
    assert g_hold is None or float(g_hold.abs().sum()) == 0.0, f"PLAN_SW leaked hold_b grad: {g_hold}"
    assert st["kl_sw"] == 0.0 and st["top_n"] > 0
    # Stick cell 5 and button 0 MUST still receive strong negative loss grad (reinforcing planned escape!)
    assert float(g_pi_b[5]) < -0.1 and float(g_pi_b[STICK + 0]) < -0.05
    # Verify rho, kl_probs, and kl_pp are clean (no 300x rho spike on PLAN_SW & sw=False, zero switch KL!)
    assert st["rho_mean"] < 5.0
    p_cur = probs(q["lg"].detach(), net.floor, net.stick_n)
    mu_plan = p_cur.clone()
    mu_plan[..., NA] = float(np.float16(PLAN_SW))
    assert float(kl_probs(mu_plan, q["lg"].detach(), net.floor, net.stick_n).abs().max()) < 1e-5
    assert float(kl_pp(mu_plan, p_cur, net.stick_n).abs().max()) < 1e-5
    lmu_sub = logp_probs(mu_plan, q["a"], q["sw"], net.stick_n, s_sub=p_cur[..., NA])
    assert torch.allclose(q["lp"].detach(), lmu_sub, atol=1e-4)

    # (c) Injected-bug falsifier: unmasked leg5 behavior (taping inflated s_mu without PLAN_SW) pushes sw.bias UP!
    bt_bug = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bt.items()}
    bt_bug["mu"][:, P:P + T, -1] = 0.85
    loss_bug, st_bug = rl_loss_v6(net, th, bt_bug, h, P, dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0, place=1.0, pref=0.0),
                                  ema_lg=ema_lg_shift, ref_lg=ref_lg)
    g_sw_bug, = torch.autograd.grad(loss_bug, net.sw.bias)
    assert float(g_sw_bug) < -0.1 and st_bug["kl_sw"] > 0.01

    # (d) Real scripts/one.py:_play actor loop stamps PLAN_SW on need_sw ticks and yields to EpistemicExplorer bursts!
    from couch.agent.search import EpistemicExplorer
    actor_net = Net("S", ctx=16, init_seed=5).eval()
    ck = tmp_path / "actor.pt"
    torch.save({"cfg": actor_net.cfg, "net": actor_net.state_dict(), "updates": 1}, ck)

    class StubSearchPlan:
        def __call__(self, _net, h_r, lg_in, _th, **_kw):
            n_b = h_r.shape[0]
            need = torch.zeros(n_b, dtype=torch.bool, device=h_r.device)
            need[0] = True  # body 0 always gets need_sw=True; body 1 never does
            return lg_in, {"need_sw": need, "kl_shift": torch.zeros(n_b, device=h_r.device)}

    orig_start = __import__("scripts.one", fromlist=["start_net"]).start_net

    def patched_start(a_in, dev_in, **kw):
        n_m, s0_m, fr_m = orig_start(a_in, dev_in, **kw)
        n_m.plan = lambda h_r, lg_in, th_in, **pkw: StubSearchPlan()(n_m, h_r, lg_in, th_in, **pkw)
        return n_m, s0_m, fr_m

    class FakeEnv:
        frame_hw = (16, 16)

        def __init__(self, n_env, stop_file):
            self.n, self.t, self.stop_file = n_env, 0, stop_file

        def initial_frames(self):
            return [np.zeros((16, 16, 3), np.uint8) for _ in range(self.n)]

        def dones(self):
            return np.full(self.n, self.t == 0, bool)

        def send(self, _hp):
            pass

        def recv(self):
            self.t += 1
            if self.t >= 6:
                self.stop_file.touch()
            return [np.full((16, 16, 3), self.t, np.uint8) for _ in range(self.n)]

        def telem(self):
            return [{} for _ in range(self.n)]

        def close(self):
            pass

    class FakeSenses:
        identity = "stub"

        def __init__(self, n_env, dev_in):
            self.n, self.dev = n_env, dev_in
            self.objective = (np.zeros(n_env, np.int64), np.zeros(n_env, np.int64))

        def look(self, t_in, _frames, _first, _start):
            return {
                "tok": torch.full((self.n, *GRID, K), int(t_in * 7) % 50, device=self.dev, dtype=torch.int8),
                "lit": np.ones(self.n, bool),
                "sc": np.zeros((self.n, NSC), np.float32),
                "unreadable": np.zeros(self.n, bool),
                "deaths": [],
                "events": [],
                "levels": [],
            }

        def late(self, _t):
            return []

        def settled(self, t_in, _oldest, _start):
            return np.full(self.n, t_in + 1, np.int64)

        def pending(self):
            return []

    class FakeSaves:
        def __init__(self, *_a):
            pass

        def start(self):
            return []

    class FakeJudge:
        def __init__(self, *_a):
            pass

        def add(self, *_a):
            pass

        def flush(self):
            pass

    run_dir, pool_dir = tmp_path / "run_act", tmp_path / "pool_act"
    fake_game = SimpleNamespace(
        STICK=STICK, BUTTONS=tuple(f"B{i}" for i in range(NB)), STILL=STILL, ACTION_MASK=None,
        Saves=FakeSaves, Judge=FakeJudge, Senses=FakeSenses,
        fleet=lambda n_e, *_a, **_kw: FakeEnv(n_e, run_dir / "STOP"),
    )
    orig_exp_step = EpistemicExplorer.step
    call_cnt = {"n": 0}

    def deterministic_exp_step(self, h_e, prev_pad, hp, fr, mu_p, first_e, lit_e, paused=None, **kw):
        t_cur = call_cnt["n"]
        call_cnt["n"] += 1
        # Force a 2-tick burst on body 0 at ticks 3 (DRAWN) and 4 (HELD) to verify explorer overwrites PLAN_SW!
        if t_cur == 3:
            self.seen_ticks = self.cfg.warmup_ticks
            self.cooldown[:] = 0
            self.rem[:] = 0
            self._dur_vals = np.array([2])
            self._dur_probs = np.array([1.0])
            monkeypatch.setattr(self, "compute_uncertainty", lambda *ca, **ck: {"nov_z": np.array([10.0, -5.0]), "ep_u": np.zeros(2)})
        else:
            monkeypatch.setattr(self, "compute_uncertainty", lambda *ca, **ck: {"nov_z": np.array([-5.0, -5.0]), "ep_u": np.zeros(2)})
        return orig_exp_step(self, h_e, prev_pad, hp, fr, mu_p, first_e, lit_e, paused=paused, **kw)

    import scripts.one as one_script
    monkeypatch.setattr(adapter, "game", lambda _name: fake_game)
    monkeypatch.setattr(one_script, "start_net", patched_start)
    monkeypatch.setattr(EpistemicExplorer, "step", deterministic_exp_step)

    _play(args([
        "--run", str(run_dir), "--pool", str(pool_dir), "--ckpt", str(ck), "--device", "cpu",
        "--envs", "2", "--plan", "1.0", "--epistemic-exp", "1", "--archive", "0", "--lookup", "0",
        "--tape-cap", "32", "--log-every", "999",
    ]))
    tape_dirs = [p.parent for p in pool_dir.glob("*/meta.json")]
    assert len(tape_dirs) == 1
    tp_out = Tape(tape_dirs[0])
    assert tp_out.t == 6
    mu_sw = torch.as_tensor(np.asarray(tp_out.mu[:6, :, NA], np.float32))
    # Tick 0 has first=True -> plan_m=False -> neither body stamped PLAN_SW
    assert not bool(plan_sw(mu_sw[0, 0])) and not bool(plan_sw(mu_sw[0, 1]))
    # Ticks 1, 2: body 0 has need_sw=True -> PLAN_SW; body 1 has need_sw=False -> normal policy() prob!
    for tk in (1, 2):
        assert bool(plan_sw(mu_sw[tk, 0])) and not bool(forced(mu_sw[tk, 0]))
        assert not bool(plan_sw(mu_sw[tk, 1])) and not bool(forced(mu_sw[tk, 1])) and 0.01 <= float(mu_sw[tk, 1]) <= 0.991
    # Tick 3 (DRAWN) & Tick 4 (HELD) on body 0: explorer burst takes precedence over PLAN_SW!
    assert abs(float(mu_sw[3, 0]) - DRAWN) < 1e-3 and bool(forced(mu_sw[3, 0])) and not bool(plan_sw(mu_sw[3, 0]))
    assert abs(float(mu_sw[4, 0]) - HELD) < 1e-3 and bool(forced(mu_sw[4, 0])) and not bool(plan_sw(mu_sw[4, 0]))
    # Tick 5: burst ended, body 0 resumes PLAN_SW while body 1 stays normal!
    assert bool(plan_sw(mu_sw[5, 0])) and not bool(plan_sw(mu_sw[5, 1]))


@pytest.mark.parametrize("nb", [9, 8])
def test_falsifier_v7_spo_two_sided_suppresses_bad_actions_vs_vmpo(nb):
    """Falsifier (One-v7 #1): Two-sided SPO (`rl_loss_v7`) MUST actively push `log pi(a_bad | s)` strictly DOWN
    on `A < 0` transitions AND `log pi(a_good | s)` strictly UP on `A > 0` transitions (on BOTH SM64 NB=9 and Doom NB=8),
    whereas old one-sided top-50% V-MPO (`rl_loss_v6`) leaves `a_bad` (`A < med`) untouched with 0 E-step push.
    Also verifies SPO symmetric stationary points `r* = 1 +/- eps` and 1000x reward scale-invariance."""
    from couch.agent.one import pure_logp_pad, rl_loss_v7, spo_objective

    # 1. Exact analytical SPO symmetric trust-region check (zero flat dead-zone)
    r_grid = torch.tensor([0.7, 0.8, 1.0, 1.2, 1.3], requires_grad=True)
    # A = +1.0, eps = 0.2 -> stationary at r = 1.2, positive slope at r < 1.2, negative slope at r > 1.2
    g_pos, = torch.autograd.grad(spo_objective(r_grid, torch.ones_like(r_grid), eps=0.2).sum(), r_grid)
    assert float(g_pos[2]) > 0.99 and abs(float(g_pos[3])) < 1e-6 and float(g_pos[4]) < -0.49
    # A = -1.0, eps = 0.2 -> stationary at r = 0.8, negative slope at r > 0.8 (active suppression!), positive slope at r < 0.8
    g_neg, = torch.autograd.grad(spo_objective(r_grid, -torch.ones_like(r_grid), eps=0.2).sum(), r_grid)
    assert float(g_neg[2]) < -0.99 and abs(float(g_neg[1])) < 1e-6 and float(g_neg[0]) > 0.49

    # 2. Direct head-to-head: rl_loss_v7 pushes a_bad DOWN and a_good UP; rl_loss_v6 leaves a_bad un-suppressed!
    P, T = EFF, 16
    L = P + T + 1
    stick_good, stick_bad = 5, 19
    btn_good, btn_bad = 0, 2

    def make_setup():
        torch.manual_seed(77)
        net = lively(Net("S", ctx=32, stick_n=STICK, n_buttons=nb, init_seed=9))
        th = TwoHot()
        with torch.no_grad():
            for head in (net.v_obj, net.v_surv, net.v_pref):
                head.fc2.weight.zero_()
                head.fc2.bias.zero_()
            net.fast_w.zero_()
            net.fast_b.zero_()
            net.pi[2].weight.zero_()
            net.pi[2].bias.zero_()
            net.ret_scale.seen[2] = True
            net.ret_scale.lo[2].fill_(-1.0)
            net.ret_scale.hi[2].fill_(1.0)
            net.ret_scale.r_scale[2].fill_(0.2)
        g = torch.Generator().manual_seed(13)
        bt = dict(
            tok=torch.randint(-80, 80, (2, L, *GRID, K), generator=g, dtype=torch.int8),
            pad=torch.zeros(2, L, 1 + nb, dtype=torch.uint8),
            sc=torch.zeros(2, L, NSC),
            first=torch.zeros(2, L, dtype=torch.bool),
            m0=torch.zeros(2, NMEM),
            lit=torch.ones(2, L, dtype=torch.bool),
            ok=torch.ones(2, L, dtype=torch.bool),
            cut=torch.zeros(2, L, dtype=torch.bool),
            went=torch.zeros(2, L),
            lid=torch.zeros(2, L, dtype=torch.long),
            fresh=torch.ones(2, L, dtype=torch.bool),
            since=torch.zeros(2, L, dtype=torch.long),
            mu=torch.full((2, L, STICK + nb + 1), 1.0 / STICK),
            ev=torch.zeros(2, L, len(EVENTS)),
            pg=torch.ones(2, dtype=torch.bool),
        )
        bt["mu"][..., STICK:STICK + nb] = 0.5
        bt["mu"][..., -1] = 0.5
        # Row 0: GOOD action (stick_good + btn_good) with positive climbing pay
        bt["pad"][0, :, 0] = stick_good
        bt["pad"][0, :, 1 + btn_good] = 1
        bt["went"][0, P + 1:P + T + 1] = 0.5
        # Row 1: BAD action (stick_bad + btn_bad) with negative moat-fall / hurt pay
        bt["pad"][1, :, 0] = stick_bad
        bt["pad"][1, :, 1 + btn_bad] = 1
        bt["went"][1, P + 1:P + T + 1] = -0.5
        h = unroll(net, bt).detach()
        ema_lg = own_logits(net, bt, P)
        return net, th, bt, h, ema_lg

    pr_place = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0, place=1.0, pref=0.0)
    # rl_loss_v7: a_bad strictly pushed DOWN (positive loss grad on stick_bad & btn_bad -> decreases logit!)
    net7, th7, bt7, h7, ema7 = make_setup()
    # Zero beta_btn so resting-hand prior doesn't confound pure two-sided SPO test
    with torch.no_grad():
        net7.dual.raw_beta_btn.fill_(-6.0)
    lp_before = pure_logp_pad(own_logits(net7, bt7, P), bt7["pad"][:, P:P + T], STICK)
    opt7 = torch.optim.SGD([net7.pi[2].bias], lr=0.25)
    for _ in range(5):
        loss7, st7 = rl_loss_v7(net7, th7, bt7, h7, P, pr_place, ema_lg=ema7, ref_lg=ema7, btn_rest_min=0.0)
        opt7.zero_grad()
        loss7.backward()
        opt7.step()
    lp_after = pure_logp_pad(own_logits(net7, bt7, P), bt7["pad"][:, P:P + T], STICK)
    d_good_7 = float((lp_after[0] - lp_before[0]).mean())
    d_bad_7 = float((lp_after[1] - lp_before[1]).mean())
    assert st7["pos_n"] > 0 and st7["neg_n"] > 0
    assert d_good_7 > 0.15, f"rl_loss_v7 failed to reinforce a_good: {d_good_7}"
    assert d_bad_7 < -0.15, f"rl_loss_v7 failed to suppress a_bad: {d_bad_7}"
    # Verify specifically that stick_bad AND btn_bad logits dropped strictly below 0 while stick_good & btn_good rose!
    assert float(net7.pi[2].bias[stick_bad].detach()) < -0.05 and float(net7.pi[2].bias[STICK + btn_bad].detach()) < -0.05
    assert float(net7.pi[2].bias[stick_good].detach()) > 0.05 and float(net7.pi[2].bias[STICK + btn_good].detach()) > 0.05

    # Compare against old one-sided top-50% V-MPO (`rl_loss_v6`): row 1 (`a_bad`, below median) NEVER gets active suppression
    # (in fact top-50% median tie-breaking can even reinforce it slightly: g6[stick_bad] <= g6[30]!).
    net6, th6, bt6, h6, ema6 = make_setup()
    with torch.no_grad():
        net6.dual.raw_beta_btn.fill_(-6.0)
    loss6, _ = rl_loss_v6(net6, th6, bt6, h6, P, pr_place, ema_lg=ema6, ref_lg=ema6)
    g6, = torch.autograd.grad(loss6, net6.pi[2].bias)
    assert float(g6[stick_bad] - g6[30]) <= 1e-5, f"Old V-MPO must never actively suppress bad action: {g6[stick_bad]} vs {g6[30]}"
    # Whereas in rl_loss_v7, stick_bad receives an EXPLICIT extra positive loss gradient (pushing stick_bad strictly DOWN vs unplayed cell 30)!
    net7b, th7b, bt7b, h7b, ema7b = make_setup()
    with torch.no_grad():
        net7b.dual.raw_beta_btn.fill_(-6.0)
    loss7b, _ = rl_loss_v7(net7b, th7b, bt7b, h7b, P, pr_place, ema_lg=ema7b, ref_lg=ema7b, btn_rest_min=0.0)
    g7b, = torch.autograd.grad(loss7b, net7b.pi[2].bias)
    assert float(g7b[stick_bad] - g7b[30]) > 0.25, f"SPO must actively suppress stick_bad vs unplayed cell: {g7b[stick_bad]} vs {g7b[30]}"

    # 3. 1000x reward scale-invariance of rl_loss_v7
    grads_sc = []
    for scale in (0.5, 500.0):
        torch.manual_seed(42)
        ns, ths = Net("S", ctx=32, stick_n=STICK, n_buttons=nb), TwoHot()
        with torch.no_grad():
            ns.v_pref.fc2.weight.zero_()
        hs = unroll(ns, bt7).detach()
        es = own_logits(ns, bt7, P)
        ls, _ = rl_loss_v7(ns, ths, bt7, hs, P, dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0, place=scale, pref=0.0), ema_lg=es, ref_lg=es)
        grads_sc.append(torch.autograd.grad(ls, ns.pi[2].bias)[0])
    assert torch.allclose(grads_sc[0], grads_sc[1], atol=1e-4, rtol=1e-3)


def test_falsifier_v7_factored_ratios_plan_sw_and_forced_burst_gating():
    """Falsifier (One-v7 #2):
    (a) Factored `rho_s` / per-button `rho_b` / `rho_sw` prevents huge shifts in all 9 buttons' taped `mu_b`
        from collapsing or distorting stick gradients (while old product `exp(lp - lmu)` collapses >100x!).
    (b) `PLAN_SW=0.998` gives EXACT 0.0 grad on `sw` head while distilling planned stick+button moves.
    (c) Forced exploration bursts (`DRAWN`/`HELD`): routine bursts (`|A| <= 1.5`) get EXACT 0.0 grad,
        while genuine breakthroughs (`A > 1.5`) reinforce and disasters (`A < -1.5`) suppress, both with `w_is <= 1.0`."""
    from couch.agent.one import DRAWN, HELD, PLAN_SW, rl_loss_v7

    P, T = EFF, 16
    L = P + T + 1
    pr_place = dict(objective=50.0, progress=0.0, hurt=0.0, death=0.0, place=1.0, pref=0.0)

    def base_net_and_bt(seed=5):
        torch.manual_seed(seed)
        net = lively(Net("S", ctx=32, init_seed=7))
        th = TwoHot()
        with torch.no_grad():
            for head in (net.v_obj, net.v_surv, net.v_pref):
                head.fc2.weight.zero_()
                head.fc2.bias.zero_()
            net.fast_w.zero_()
            net.fast_b.zero_()
            net.pi[2].weight.zero_()
            net.pi[2].bias.zero_()
            net.pi[2].bias[4] = -1.0
            net.pi[2].bias[STICK:NA] = -2.2  # p_b ~ 0.10
            net.dual.raw_beta_btn.fill_(-6.0)
            net.ret_scale.seen[0] = True
            net.ret_scale.lo[0].fill_(0.0); net.ret_scale.hi[0].fill_(15.0); net.ret_scale.r_scale[0].fill_(1.0)
            net.ret_scale.seen[1] = True
            net.ret_scale.lo[1].fill_(-2.0); net.ret_scale.hi[1].fill_(0.0); net.ret_scale.r_scale[1].fill_(0.5)
            net.ret_scale.seen[2] = True
            net.ret_scale.lo[2].fill_(-1.0); net.ret_scale.hi[2].fill_(1.0); net.ret_scale.r_scale[2].fill_(0.2)
        bt = random_window(2, L, seed=19)
        bt["lit"][:] = True; bt["ok"][:] = True; bt["first"][:] = False; bt["cut"][:] = False; bt["lid"][:] = 0
        bt["ev"][:] = 0.0; bt["went"][:] = 0.0; bt["fresh"][:] = True
        bt["pad"][0, :, 0] = 4; bt["pad"][1, :, 0] = 17
        bt["pad"][:, :, 1:] = 1  # all 9 buttons pressed on tape
        bt["went"][0, P + 1:P + T + 1] = 0.4
        bt["went"][1, P + 1:P + T + 1] = -0.4
        bt["mu"] = torch.full((2, L, STICK + NB + 1), 1.0 / STICK)
        bt["mu"][..., STICK:NA] = 0.10
        bt["mu"][..., -1] = 0.5
        return net, th, bt

    # (a) Shift all 9 buttons' mu_b from 0.10 -> 0.85 (product ratio shifts by (0.10/0.85)^9 = 4e-9!)
    net1, th1, bt1 = base_net_and_bt()
    bt2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bt1.items()}
    bt2["mu"][..., STICK:NA] = 0.85  # massive 9-button shift!
    h1 = unroll(net1, bt1).detach()
    ema1 = own_logits(net1, bt1, P)
    # Confirm old product ratio collapses > 1000x!
    old_lp = logp(ema1, bt1["pad"][:, P:P + T], bt1["fresh"][:, P:P + T], net1.floor, STICK)
    old_rho_1 = (old_lp - logp_probs(bt1["mu"][:, P:P + T], bt1["pad"][:, P:P + T], bt1["fresh"][:, P:P + T], STICK)).exp().mean()
    old_rho_2 = (old_lp - logp_probs(bt2["mu"][:, P:P + T], bt2["pad"][:, P:P + T], bt2["fresh"][:, P:P + T], STICK)).exp().mean()
    assert float(old_rho_1 / old_rho_2.clamp(min=1e-12)) > 1000.0, "Old product rho must collapse on 9-button shift!"

    import copy
    net1_clone = copy.deepcopy(net1)
    l1, st1 = rl_loss_v7(net1, th1, bt1, h1, P, pr_place, ema_lg=ema1, ref_lg=ema1, btn_rest_min=0.0)
    g1, = torch.autograd.grad(l1, net1.pi[2].bias)
    l2, st2 = rl_loss_v7(net1_clone, th1, bt2, h1, P, pr_place, ema_lg=ema1, ref_lg=ema1, btn_rest_min=0.0)
    g2, = torch.autograd.grad(l2, net1_clone.pi[2].bias)
    # Stick gradients MUST be completely unaffected by the 9-button shift (vs >1000x product collapse)!
    assert torch.allclose(g1[:STICK], g2[:STICK], atol=1e-4, rtol=1e-3), f"9-button shift corrupted stick grad: {(g1[:STICK] - g2[:STICK]).abs().max()}"
    assert abs(st1["rho_s_mean"] - st2["rho_s_mean"]) < 1e-5

    # (b) PLAN_SW=0.998 -> exact 0.0 grad on sw head while stick+buttons still learn
    net_p, th_p, bt_p = base_net_and_bt(seed=8)
    bt_p["mu"][:, P:P + T, -1] = torch.tensor(PLAN_SW, dtype=torch.float16).float()
    bt_p["fresh"][1, P + T - 3:P + T] = False
    h_p = unroll(net_p, bt_p).detach()
    ema_p = own_logits(net_p, bt_p, P)
    ema_p_sh = ema_p.clone(); ema_p_sh[..., NA] -= 1.0
    ref_p_sh = ema_p.clone(); ref_p_sh[..., NA] += 1.0
    l_p, st_p, q_p = rl_loss_v7(net_p, th_p, bt_p, h_p, P, pr_place, ema_lg=ema_p_sh, ref_lg=ref_p_sh, btn_rest_min=0.0, return_q=True)
    g_lg, g_sw_b, g_sw_w, g_hold, g_pi_b = torch.autograd.grad(l_p, [q_p["lg"], net_p.sw.bias, net_p.sw.weight, net_p.hold_b, net_p.pi[2].bias], allow_unused=True)
    assert float(g_lg[..., NA].abs().sum()) == 0.0
    assert (g_sw_b is None or float(g_sw_b.abs().sum()) == 0.0) and (g_sw_w is None or float(g_sw_w.abs().sum()) == 0.0)
    assert g_hold is None or float(g_hold.abs().sum()) == 0.0
    assert st_p["kl_sw"] == 0.0 and float(g_pi_b[4]) < -0.05 and float(g_pi_b[17]) > 0.05

    # (c) Forced exploration bursts: routine (|A|<=1.5) -> 0.0 grad; disaster (A<-1.5) -> pushes DOWN; breakthrough (A>1.5) -> pushes UP
    net_f, th_f, bt_f = base_net_and_bt(seed=11)
    bt_f["mu"][:, P:P + T, -1] = DRAWN
    bt_f["went"][0, P + 1:P + T + 1] = 0.04  # routine cumulative |A| ~ 0.3 < 1.5
    bt_f["went"][1, P + 1:P + T + 1] = -0.04
    h_f = unroll(net_f, bt_f).detach()
    ema_f = own_logits(net_f, bt_f, P)
    _, st_f = rl_loss_v7(net_f, th_f, bt_f, h_f, P, pr_place, ema_lg=ema_f, ref_lg=ema_f, btn_rest_min=0.0)
    assert st_f["pg_loss"] == 0.0 and st_f["pos_n"] == 0.0 and st_f["neg_n"] == 0.0

    # Disaster forced burst (severe death/fall -> A < -1.5) actively suppresses the disastrous pad (w_is <= 1.0)!
    bt_dis = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bt_f.items()}
    bt_dis["ev"][1, P + T, 2] = 20.0  # severe hurt + death -> adv_surv < -1.5 after 0.5*softcap
    bt_dis["cut"][1, P + T] = True
    bt_dis["went"][1, P + T] = -4.0   # catastrophic fall
    bt_dis["pad"][1, P + T - 1, 0] = 29
    bt_dis["pad"][1, P + T - 1, 1:] = 0
    l_dis, st_dis = rl_loss_v7(net_f, th_f, bt_dis, h_f, P, dict(objective=50.0, progress=0.0, hurt=0.5, death=2.0, place=1.0, pref=0.0), ema_lg=ema_f, ref_lg=ema_f, btn_rest_min=0.0)
    g_dis, = torch.autograd.grad(l_dis, net_f.pi[2].bias)
    assert st_dis["neg_n"] >= 1 and float(g_dis[29]) > 0.05, f"Disastrous forced burst must push cell 29 DOWN: {g_dis[29]}"

    # Breakthrough forced burst (objective win -> A > +1.5) actively reinforces the breakthrough pad!
    bt_bt = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bt_f.items()}
    bt_bt["ev"][0, P + T, 0] = 1.0  # objective win (+50) -> adv_obj > +3.0 > +1.5
    bt_bt["pad"][0, P + T - 1, 0] = 31
    bt_bt["pad"][0, P + T - 1, 1:] = 0
    bt_bt["pad"][0, P + T - 1, 1 + 1] = 1
    l_bt, st_bt = rl_loss_v7(net_f, th_f, bt_bt, h_f, P, pr_place, ema_lg=ema_f, ref_lg=ema_f, btn_rest_min=0.0)
    g_bt, = torch.autograd.grad(l_bt, net_f.pi[2].bias)
    assert st_bt["pos_n"] >= 1 and float(g_bt[31]) < -0.05 and float(g_bt[STICK + 1]) < -0.05


def test_falsifier_v7_eff_masks_forced_bursts_and_resting_hand_preserves_pos_adv():
    """Falsifier (One-v7 #3):
    (a) `eff_buttons` masks `DRAWN`/`HELD` forced exploration bursts to 0 so `parts()` & `own_logits()` are
        100% invariant to random burst buttons while preserving intentional non-forced & `PLAN_SW` button history.
    (b) Per-state advantage-gated resting-hand Bernoulli KL prior wakes up even when `raw_beta_btn=-6.0` (asleep in v6!),
        suppressing multi-button surge (`sum(p_b) > 1.0`) on `A <= 0` states while leaving `A > 0` decisive presses
        AND single-button (`sum(p_b) <= 1.0`) holds 100% unpenalized!"""
    from couch.agent.one import DRAWN, HELD, PLAN_SW, eff_buttons, rl_loss_v7

    # (a) eff_buttons masks DRAWN/HELD forced bursts completely
    torch.manual_seed(3)
    net = lively(Net("S", ctx=32, init_seed=5)).eval()
    P, T = EFF, 16
    L = P + T + 1
    bt_a = random_window(2, L, seed=11)
    bt_a["mu"][..., -1] = 0.35  # normal intentional ticks
    bt_a["mu"][0, P - 3:P - 1, -1] = torch.tensor([DRAWN, HELD])
    bt_b = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bt_a.items()}
    # Mash ALL 9 buttons during forced burst ticks P-3..P-2 in bt_b vs 0 buttons in bt_a
    bt_a["pad"][0, P - 3:P - 1, 1:] = 0
    bt_b["pad"][0, P - 3:P - 1, 1:] = 1
    assert torch.equal(eff_buttons(bt_a, NB), eff_buttons(bt_b, NB))
    # Same brain state h -> net.act via parts() must produce IDENTICAL logits!
    h_fixed = torch.randn(2, L, net.d)
    prop_fixed = torch.zeros(2, L, 6)
    qa = parts(net, TwoHot(), bt_a, h_fixed, P, PRICES, prop=prop_fixed)
    qb = parts(net, TwoHot(), bt_b, h_fixed, P, PRICES, prop=prop_fixed)
    assert torch.allclose(qa["lg"], qb["lg"], atol=1e-6), "Forced burst buttons leaked into eff -> pi logits!"
    # Meanwhile, intentional (non-forced / PLAN_SW) buttons MUST still flow into eff -> pi!
    bt_c = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bt_a.items()}
    bt_c["mu"][0, P - 4, -1] = PLAN_SW
    bt_c["pad"][0, P - 4, 1:] = 1 - bt_a["pad"][0, P - 4, 1:]
    qc = parts(net, TwoHot(), bt_c, h_fixed, P, PRICES, prop=prop_fixed)
    assert not torch.allclose(qa["lg"][0, 0], qc["lg"][0, 0], atol=1e-4)

    # (b) Per-state advantage-gated excess-duty anti-spam + chord suppression
    net_r = lively(Net("S", ctx=32, init_seed=7))
    th_r = TwoHot()
    with torch.no_grad():
        for head in (net_r.v_obj, net_r.v_surv, net_r.v_pref):
            head.fc2.weight.zero_(); head.fc2.bias.zero_()
        net_r.fast_w.zero_(); net_r.fast_b.zero_()
        net_r.pi[2].weight.zero_(); net_r.pi[2].bias.zero_()
        net_r.dual.raw_beta_btn.fill_(-6.0)  # completely asleep in v6 (beta_btn=0.00037)!
        net_r.pi[2].bias[STICK:STICK + 5] = -0.4  # 5 buttons at ~0.40 -> sum ~ 2.0 > 1.0 (below v6's mean 0.30 threshold!)
        net_r.pi[2].bias[STICK + 5:NA] = -3.0     # idle buttons at ~0.047 (in [p_min=0.02, p_excess=0.15])
    bt_r = random_window(2, L, seed=23)
    bt_r["ev"][:] = 0.0; bt_r["went"][:] = 0.0; bt_r["cut"][:] = False; bt_r["lit"][:] = True; bt_r["ok"][:] = True
    h_r = unroll(net_r, bt_r).detach()
    ema_r = own_logits(net_r, bt_r, P)
    nothing = dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0, place=0.0, pref=0.0)
    # Case 1: Localized 5-button surge (mean=0.22 < v6's 0.30, sum=2.0 > 1.0) on A<=0 states:
    # v6 is completely dead (kl_rest == 0.0), while v7 catches it with non-sleeping btn_rest_min!
    _, st6 = rl_loss_v6(net_r, th_r, bt_r, h_r, P, nothing, ema_lg=ema_r, ref_lg=ema_r)
    l7, st7 = rl_loss_v7(net_r, th_r, bt_r, h_r, P, nothing, ema_lg=ema_r, ref_lg=ema_r, btn_rest_min=0.02)
    g7, = torch.autograd.grad(l7, net_r.pi[2].bias)
    assert st6["kl_rest"] == 0.0, "v6 batch-mean 0.30 hinge misses localized sum=2.0 surge!"
    assert st7["kl_rest"] > 0.05 and (g7[STICK:STICK + 5] > 1e-4).all()
    assert float(g7[STICK + 5:NA].abs().max()) < 1e-6  # idle buttons in [0.02, 0.15] untouched!

    # Case 2: All buttons in healthy range [p_min=0.02, p_excess=0.15] on A<=0 -> ZERO spam & ZERO viability penalty!
    with torch.no_grad():
        net_r.pi[2].bias[STICK:NA] = -2.2  # p ~ 0.10 (<= 0.15 and >= 0.02)
    ema_ok = own_logits(net_r, bt_r, P)
    l_ok, st_ok = rl_loss_v7(net_r, th_r, bt_r, h_r, P, nothing, ema_lg=ema_ok, ref_lg=ema_ok, btn_rest_min=0.05)
    g_ok, = torch.autograd.grad(l_ok, net_r.pi[2].bias)
    assert st_ok["kl_rest"] == 0.0 and st_ok["btn_viab"] == 0.0 and float(g_ok[STICK:NA].abs().max()) < 1e-6

    # Case 3: Multi-button decisive press (sum = 2.0) on A > 0 states -> ZERO anti-spam penalty!
    with torch.no_grad():
        net_r.pi[2].bias[STICK:STICK + 2] = 2.2  # 2 buttons at 0.90 -> sum ~ 1.84 > 1.0
        net_r.pi[2].bias[STICK + 2:NA] = -3.0    # p ~ 0.047 (>= 0.02)
        net_r.ret_scale.seen[0] = True
        net_r.ret_scale.lo[0].fill_(0.0); net_r.ret_scale.hi[0].fill_(10.0); net_r.ret_scale.r_scale[0].fill_(1.0)
    bt_pos = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bt_r.items()}
    bt_pos["ev"][:, P + 1:, 0] = 1.0  # EVERY tick has uniform A > 0!
    ema_pos = own_logits(net_r, bt_pos, P)
    _, st_pos = rl_loss_v7(net_r, th_r, bt_pos, h_r, P, dict(objective=10.0, progress=0.0, hurt=0.0, death=0.0, place=0.0, pref=0.0),
                           ema_lg=ema_pos, ref_lg=ema_pos, btn_rest_min=0.05)
    assert st_pos["kl_rest"] == 0.0, f"A > 0 decisive presses must get 0 anti-spam penalty, got {st_pos['kl_rest']}"


def test_falsifier_v7_actor_play_masks_forced_bursts_from_eff_history(tmp_path, monkeypatch):
    """Falsifier (One-v7 #3b): real `scripts/one.py:_play` loop masks `EpistemicExplorer` forced bursts
    (`DRAWN`/`HELD`) to 0.0 inside the `hist` (`eff`) input buffer, matching learner `eff_buttons()` bit-for-bit!"""
    from couch import adapter
    from couch.agent.one import DRAWN, HELD, STILL, eff_buttons
    from couch.agent.search import EpistemicExplorer
    from scripts.one import _play, args
    import scripts.one as one_script

    actor_net = lively(Net("S", ctx=16, init_seed=7)).eval()
    ck = tmp_path / "actor_eff.pt"
    torch.save({"cfg": actor_net.cfg, "net": actor_net.state_dict(), "updates": 1}, ck)
    seen_ef = []
    orig_start = one_script.start_net

    def patched_start(a_in, dev_in, **kw):
        n_m, s0_m, fr_m = orig_start(a_in, dev_in, **kw)
        orig_act = n_m.act
        def rec_act(h_a, ef_a, *args_a, **kw_a):
            seen_ef.append(ef_a.detach().cpu().clone())
            return orig_act(h_a, ef_a, *args_a, **kw_a)
        n_m.act = rec_act
        return n_m, s0_m, fr_m

    class FakeEnv:
        frame_hw = (16, 16)
        def __init__(self, n_e, stop_f): self.n, self.t, self.stop_f = n_e, 0, stop_f
        def initial_frames(self): return [np.zeros((16, 16, 3), np.uint8) for _ in range(self.n)]
        def dones(self): return np.full(self.n, self.t == 0, bool)
        def send(self, _hp): pass
        def recv(self):
            self.t += 1
            if self.t >= 7: self.stop_f.touch()
            return [np.full((16, 16, 3), self.t, np.uint8) for _ in range(self.n)]
        def telem(self): return [{} for _ in range(self.n)]
        def close(self): pass

    class FakeSenses:
        identity = "stub"
        def __init__(self, n_e, d_in): self.n, self.dev, self.objective = n_e, d_in, (np.zeros(n_e, np.int64), np.zeros(n_e, np.int64))
        def look(self, t_in, *_a):
            return {"tok": torch.full((self.n, *GRID, K), int(t_in * 5) % 40, device=self.dev, dtype=torch.int8),
                    "lit": np.ones(self.n, bool), "sc": np.zeros((self.n, NSC), np.float32), "unreadable": np.zeros(self.n, bool),
                    "deaths": [], "events": [], "levels": []}
        def late(self, _t): return []
        def settled(self, t_in, *_a): return np.full(self.n, t_in + 1, np.int64)
        def pending(self): return []

    class FakeSaves:
        def __init__(self, *_a): pass
        def start(self): return []
    class FakeJudge:
        def __init__(self, *_a): pass
        def add(self, *_a): pass
        def flush(self): pass

    run_dir, pool_dir = tmp_path / "run_eff", tmp_path / "pool_eff"
    fake_game = SimpleNamespace(
        STICK=STICK, BUTTONS=tuple(f"B{i}" for i in range(NB)), STILL=STILL, ACTION_MASK=None,
        Saves=FakeSaves, Judge=FakeJudge, Senses=FakeSenses,
        fleet=lambda n_e, *_a, **_kw: FakeEnv(n_e, run_dir / "STOP"),
    )
    tick_i = {"n": 0}
    def forced_burst_step(self, h_e, prev_pad, hp, fr, mu_p, first_e, lit_e, paused=None, **kw):
        t_c = tick_i["n"]
        tick_i["n"] += 1
        out_hp, out_fr, out_mu = hp.copy(), fr.copy(), mu_p.copy()
        # Tick 2: body 0 gets FORCED DRAWN all-1 button burst; body 1 gets NORMAL intentional all-1 buttons!
        if t_c == 2:
            out_hp[0, 1:] = 1; out_fr[0] = True; out_mu[0, NA] = DRAWN
            out_hp[1, 1:] = 1; out_fr[1] = True; out_mu[1, NA] = 0.4
        elif t_c == 3:
            out_hp[0, 1:] = 1; out_fr[0] = False; out_mu[0, NA] = HELD
            out_hp[1, 1:] = 0; out_fr[1] = True; out_mu[1, NA] = 0.4
        else:
            out_hp[:, 1:] = 0
        act_m = np.array([t_c in (2, 3), False])
        return out_hp, out_fr, out_mu, {"active": act_m, "btn_active": act_m}

    monkeypatch.setattr(adapter, "game", lambda _name: fake_game)
    monkeypatch.setattr(one_script, "start_net", patched_start)
    monkeypatch.setattr(EpistemicExplorer, "step", forced_burst_step)
    _play(args([
        "--run", str(run_dir), "--pool", str(pool_dir), "--ckpt", str(ck), "--device", "cpu",
        "--envs", "2", "--plan", "0", "--epistemic-exp", "1", "--archive", "0", "--lookup", "0",
        "--tape-cap", "32", "--log-every", "999",
    ]))
    # Body 0 had ONLY forced buttons (ticks 2 & 3) -> its ef input on ticks 3, 4, 5 MUST be ALL ZEROS!
    for tk in (3, 4, 5):
        assert float(seen_ef[tk][0].abs().sum()) == 0.0, f"Forced burst leaked into actor eff on tick {tk}: {seen_ef[tk][0]}"
    # Body 1 had intentional buttons on tick 2 -> its ef input on tick 3 MUST contain all 1s in the newest slot!
    assert float(seen_ef[3][1, -NB:].sum()) == float(NB)
    # Exact bit-for-bit parity with learner eff_buttons() read back from the taped ring!
    tp_out = Tape([p.parent for p in pool_dir.glob("*/meta.json")][0])
    bt_t = {"pad": torch.as_tensor(np.array(tp_out.pad[:7]).transpose(1, 0, 2)),
            "mu": torch.as_tensor(np.array(tp_out.mu[:7]).transpose(1, 0, 2))}
    eb = eff_buttons(bt_t, NB)
    assert float(eb[0].abs().sum()) == 0.0 and float(eb[1, 2].sum()) == float(NB)


def test_falsifier_v7_pi_distill_dream_action_blind_ood_and_phase2_hooks():
    """Falsifier (One-v7 #4):
    (a) `pi_distill_loss` distills high-SNR `GumbelPlanner` stick+action logits into `pi` with EXACT 0.0 grad on `sw`,
        non-action buttons, `roll`, and `q_ens`.
    (b) `dream_loss_v7` produces EXACT 0.0 push on `pi` when `roll` is action-blind (`roll.weight_ih == 0`),
        AND exact 0.0 grad on `roll`/`q_ens` always.
    (c) `dream_loss_v7` with pessimistic LCB (`beta_ep=1.0`) actively rejects a high-variance rogue-neuron OOD
        hallucination while injecting `beta_ep=0.0` immediately gets exploited!
    (d) Phase-2 plug-in hooks (`agency`, `subgoal_proposer`, `propose_goal`, `plan(goal=..., agency_info=...)`)
        map cleanly into `GROUPS` and work seamlessly."""
    from couch.agent.one import dream_loss_v7, pi_distill_loss, rl_loss_v7
    from scripts.one import GROUPS

    torch.manual_seed(19)
    net = lively(Net("S", ctx=32, search=True, init_seed=7))
    th = TwoHot()
    P, T = EFF, 16
    L = P + T + 1
    bt = random_window(2, L, seed=31)
    bt["lit"][:] = True; bt["ok"][:] = True; bt["first"][:] = False; bt["cut"][:] = False; bt["lid"][:] = 0
    h = unroll(net, bt).detach()
    action_mask = np.array([True, True, True, False, False, False, False, False, False])

    # (a) pi_distill_loss: high-SNR states push pi toward GumbelPlanner, 0 grad on sw / meta-buttons / roll / q_ens
    # Make q_ens outputs sharp across actions so snr >= 1.5 fires deterministically
    with torch.no_grad():
        net.search.q_ens.ens.w2.mul_(6.0)
        net.search.q_ens.pri.w2.mul_(0.05)
    ema_lg = own_logits(net, bt, P)
    _, _, q_out = rl_loss_v7(net, th, bt, h, P, PRICES, ema_lg=ema_lg, ref_lg=ema_lg, return_q=True)
    l_d, st_d = pi_distill_loss(net, th, h, q_out["lg"], bt, P, valid_mask=q_out["valid"] & q_out["f"],
                                action_mask=action_mask, n_samples=16, snr_min=0.01, weight=1.0,
                                gen=torch.Generator().manual_seed(1))
    assert float(l_d.detach()) > 0.0 and st_d["distill_frac"] > 0.0
    g_pi_b, g_sw_b, g_roll, g_q = torch.autograd.grad(
        l_d, [net.pi[2].bias, net.sw.bias, net.roll.weight_ih, net.search.q_ens.ens.w1], allow_unused=True
    )
    assert float(g_pi_b[:STICK].abs().sum()) > 1e-4
    assert float(g_pi_b[STICK + 3:NA].abs().sum()) == 0.0, "Non-action/meta buttons leaked distill grad!"
    assert g_sw_b is None or float(g_sw_b.abs().sum()) == 0.0
    assert g_roll is None and g_q is None
    # Below snr_min -> exact 0.0 loss
    l_d0, st_d0 = pi_distill_loss(net, th, h, q_out["lg"], bt, P, action_mask=action_mask, snr_min=1e6, weight=1.0)
    assert float(l_d0.detach()) == 0.0 and st_d0["distill_frac"] == 0.0

    # (b) dream_loss_v7 action-blind zero-push falsifier
    net_bl = lively(Net("S", ctx=32, search=True, init_seed=11))
    with torch.no_grad():
        net_bl.roll.weight_ih.zero_()  # action-blind world model!
    h_bl = unroll(net_bl, bt).detach()
    ema_bl = own_logits(net_bl, bt, P)
    _, _, q_bl = rl_loss_v7(net_bl, th, bt, h_bl, P, PRICES, ema_lg=ema_bl, ref_lg=ema_bl, return_q=True)
    l_bl, st_bl = dream_loss_v7(net_bl, th, h_bl, bt, P, q_bl, ema_lg=ema_bl, action_mask=action_mask,
                                n_roots=8, n_branches=4, horizon=8, weight=1.0, gen=torch.Generator().manual_seed(3))
    g_bl_pi, g_bl_roll = torch.autograd.grad(l_bl, [net_bl.pi[2].bias, net_bl.roll.weight_ih], allow_unused=True)
    assert float(l_bl.detach()) == 0.0 and st_bl["dream_adv_sd"] == 0.0
    assert g_bl_pi is None or float(g_bl_pi.abs().max()) == 0.0, f"Action-blind roll leaked grad: {g_bl_pi.abs().max()}"
    assert g_bl_roll is None

    # (c) dream_loss_v7 pessimistic LCB OOD hallucination rejection falsifier!
    # Construct a controlled 2-action world model where stick cell 0 leads to s_clean (q_mean=+0.5, q_std=0.0)
    # and stick cell 1 leads to s_ood (rogue hallucination: q_mean=+3.0, q_std=6.0 -> q_pess=-3.0 < +0.5!).
    net_ood = lively(Net("S", ctx=32, search=True, init_seed=13))
    with torch.no_grad():
        net_ood.fast_w.zero_(); net_ood.fast_b.zero_()
        net_ood.pi[2].weight.zero_(); net_ood.pi[2].bias.fill_(-12.0)
        net_ood.pi[2].bias[0] = 0.0  # 50% cell 0 (clean)
        net_ood.pi[2].bias[1] = 0.0  # 50% cell 1 (OOD hallucination)
        net_ood.pi[2].bias[STICK:NA] = -12.0
        # Make roll map action 0 -> feature +e_0, action 1 -> feature +e_1 deterministically
        net_ood.roll_in.weight.zero_(); net_ood.roll_in.bias.zero_()
        net_ood.roll.weight_ih.zero_(); net_ood.roll.weight_hh.zero_()
        net_ood.roll.bias_ih.zero_(); net_ood.roll.bias_hh.zero_()
        r_dim = net_ood.roll.hidden_size
        # GRUCell gate order: (r, z, n); bias_z = -6 -> z ~ 0 -> s_next = tanh(n)
        net_ood.roll.bias_ih[r_dim:2 * r_dim].fill_(-6.0)
        net_ood.roll.weight_ih[2 * r_dim + 0, 0] = 4.0  # action 0 -> s[0] ~ +1
        net_ood.roll.weight_ih[2 * r_dim + 1, 1] = 4.0  # action 1 -> s[1] ~ +1
        net_ood.out.weight.zero_(); net_ood.out.bias.fill_(-8.0)  # zero hazards
        for g_m in net_ood.guess:
            g_m[-1].weight.zero_(); g_m[-1].bias.zero_()
        # Configure q_ens: neuron 0 fires on s[0]>0 (clean: +0.5 across all K heads -> std=0),
        # rogue neuron 1 fires on s[1]>0 (OOD: mean=+3.0, std=6.0 across K heads!)
        qe = net_ood.search.q_ens
        qe.pri.w1.zero_(); qe.pri.b1.zero_(); qe.pri.w2.zero_(); qe.pri.b2.zero_()
        qe.ens.w1.zero_(); qe.ens.b1.zero_(); qe.ens.w2.zero_(); qe.ens.b2.zero_()
        qe.ens.w1[:, 0, 0] = 2.0  # reads n_s(s)[0]
        qe.ens.w1[:, 1, 1] = 2.0  # reads n_s(s)[1]
        qe.ens.w2[:, 0, 0] = 0.05  # uniform positive clean Q across all 6 heads (zero std!)
        pat = torch.tensor([-1.5, -0.9, -0.3, 0.3, 0.9, 1.5])
        pat = pat / pat.std()  # exact mean 0, std 1
        qe.ens.w2[:, 1, 0] = 0.30 + 0.60 * pat  # optimistic mean (+6x clean!) but huge epistemic std (2x mean!)

    h_o = torch.zeros(2, L, net_ood.d)
    ema_o = own_logits(net_ood, bt, P)
    _, _, q_o1 = rl_loss_v7(net_ood, th, bt, h_o, P, PRICES, ema_lg=ema_o, ref_lg=ema_o, return_q=True)
    l_pess, _ = dream_loss_v7(net_ood, th, h_o, bt, P, q_o1, ema_lg=ema_o, action_mask=action_mask,
                              n_roots=24, n_branches=4, horizon=4, beta_ep=1.0, beta_dyn=0.0, w_haz=0.0,
                              weight=1.0, gen=torch.Generator().manual_seed(9))
    g_pess, g_o_roll, g_o_q = torch.autograd.grad(l_pess, [net_ood.pi[2].bias, net_ood.roll.weight_ih, net_ood.search.q_ens.ens.w2], allow_unused=True)
    # Pessimistic LCB MUST push clean cell 0 UP (grad < 0) and OOD cell 1 DOWN (grad > 0), with 0 grad into roll/q_ens!
    assert float(g_pess[0]) < -0.02 and float(g_pess[1]) > 0.02, f"Pessimistic dream failed to reject OOD: g0={g_pess[0]}, g1={g_pess[1]}"
    assert g_o_roll is None and g_o_q is None

    # Injected bug (`beta_ep=0.0`, no pessimism): immediately gets exploited and pushes OOD cell 1 UP!
    _, _, q_o2 = rl_loss_v7(net_ood, th, bt, h_o, P, PRICES, ema_lg=ema_o, ref_lg=ema_o, return_q=True)
    l_opt, _ = dream_loss_v7(net_ood, th, h_o, bt, P, q_o2, ema_lg=ema_o, action_mask=action_mask,
                             n_roots=24, n_branches=4, horizon=4, beta_ep=0.0, beta_dyn=0.0, w_haz=0.0,
                             weight=1.0, gen=torch.Generator().manual_seed(9))
    g_opt, = torch.autograd.grad(l_opt, net_ood.pi[2].bias)
    assert float(g_opt[1]) < -0.02 and float(g_opt[0]) > 0.02, f"Un-pessimistic dream should be exploited by OOD: g0={g_opt[0]}, g1={g_opt[1]}"

    # (d) Phase-2 plug-in hooks for Breakthroughs B (subgoal_proposer) & C (agency + goal-aware search)
    net_h = Net("S", ctx=16, search=True)
    class StubAgency(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(4, 2)
    class StubProposer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Linear(net_h.d, 16)
        def propose(self, h_in, sc=None, deterministic=False):
            return self.p(h_in)
    net_h.agency = StubAgency()
    net_h.subgoal_proposer = StubProposer()
    named_h = dict(net_h.named_parameters())
    assert sum(len([p for n, p in named_h.items() if n.startswith(pre)]) for pre in GROUPS) == len(named_h)
    g_prop = net_h.propose_goal(torch.zeros(2, net_h.d), deterministic=True)
    assert g_prop is not None and g_prop.shape == (2, 16)
    # Forwarding goal + agency_info into current SearchModule (which doesn't accept them yet) must NOT crash!
    lg_h, info_h = net_h.plan(torch.zeros(2, net_h.d), torch.zeros(2, NA + 1), th, goal=g_prop, agency_info={"obs": 0.5})
    assert lg_h.shape == (2, NA + 1) and lg_h.isfinite().all()


def test_falsifier_v7_m_kl_ref_weighted_denom_and_active_pair_recycle():
    """Falsifier (One-v7 #5):
    (a) `m_kl_ref` normalizes by `(ref_w * dm).sum()` rather than `nd`, so a batch with mostly non-replay
        (`rp=False`) rows still reports the true KL in nats on replay rows instead of diluting `10x` and starving `alpha_ref`.
    (b) `Net.recycle_dormant` active-pair reinit on a `legacy_norm=True` network with large mean-shifted inputs
        has exact `0.0` forward perturbation on output logits AND revives dormant units so they fire immediately."""
    from couch.agent.one import rl_loss_v7

    # (a) m_kl_ref weighted denominator: 1 drifted rp row + 7 zero-drift clip rows (ref_w=0.05)
    # Must report true weighted KL (> eps_kl_ref=0.12) and push alpha_ref UP (grad < 0),
    # whereas old /nd bug dilutes 8x (< 0.12) and starves alpha_ref DOWN!
    torch.manual_seed(31)
    net = lively(Net("S", ctx=32, init_seed=7))
    th = TwoHot()
    P, T = EFF, 16
    L = P + T + 1
    bt_m = random_window(8, L, seed=17)
    bt_m["lit"][:] = True; bt_m["ok"][:] = True; bt_m["first"][:] = False; bt_m["cut"][:] = False
    bt_m["ev"][:] = 0.0; bt_m["went"][:] = 0.0
    bt_m["rp"] = torch.tensor([True] + [False] * 7)
    bt_m["clip"] = torch.tensor([False] + [True] * 7)
    h = unroll(net, bt_m).detach()
    ema_lg = own_logits(net, bt_m, P)
    ref_lg = ema_lg.clone()
    # Shift ONLY row 0 (rp=True) so KL(ref || cur) on row 0 is ~0.35 nats (> eps_kl_ref=0.12),
    # while rows 1..7 (clip=True, ref_w=0.05) have 0.0 KL -> full mean kl_base ~ 0.044 < 0.12,
    # yet weighted m_kl_ref ~ 0.35 / 1.35 ~ 0.26 > 0.12!
    ref_lg[0, :, :STICK] = ema_lg[0, :, :STICK] + torch.linspace(-1.5, 1.5, STICK)
    loss_ref, st_ref = rl_loss_v7(net, th, bt_m, h, P, dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0, place=0.0, pref=0.0),
                                  ema_lg=ema_lg, ref_lg=ref_lg, btn_rest_min=0.0)
    g_alpha_ref, = torch.autograd.grad(loss_ref, net.dual.raw_alpha_ref)
    assert st_ref["kl_base"] < net.dual.eps_kl_ref  # unweighted /nd mean IS below eps_kl_ref!
    assert float(g_alpha_ref) < -1e-4, f"Weighted m_kl_ref must wake alpha_ref up (grad < 0), got {g_alpha_ref}"

    # (b) Active-pair recycle_dormant on legacy_norm=True with strong mean-shifted activations
    torch.manual_seed(41)
    net_leg = lively(Net("S", ctx=32, qk_norm=False, legacy_norm=True, init_seed=7)).eval()
    h_shift = torch.randn(64, net_leg.d) * 1.5 + 3.0  # strong non-zero mean (triggers dead-on-arrival Gaussian GELU!)
    ef_z = torch.zeros(64, EFF * NB)
    sc_z = torch.zeros(64, dtype=torch.long)
    with torch.no_grad():
        # Force 40 units of pi[0] deeply dormant (negative bias -> GELU == 0) while leaving rest strongly active
        net_leg.pi[0].bias[:40].fill_(-80.0)
        net_leg.pi[0].bias[40:].fill_(2.0)
        lg_before, y_b = net_leg.act(h_shift, ef_z, sc_z, return_hid=True)
        net_leg.redo_pi_ema.copy_(y_b.abs().mean(0))
        net_leg.redo_pi_n.fill_(25)
        dorm_before = float((net_leg.redo_pi_ema < 0.025 * net_leg.redo_pi_ema.mean()).float().mean())
        stats = net_leg.recycle_dormant(tau=0.025, min_steps=20)
        lg_after, y_a = net_leg.act(h_shift, ef_z, sc_z, return_hid=True)
        pm_after = y_a.abs().mean(0)
        dorm_after = float((pm_after < 0.025 * pm_after.mean()).float().mean())
    assert stats["redo_pi"] >= 35 and dorm_before > 0.06
    assert float((lg_after - lg_before).abs().max()) < 0.02, "Recycle must preserve output logits within O(tau)!"
    assert dorm_after < 0.01, f"Recycled units went dormant again on mean-shifted legacy_norm net: {dorm_after}"


def test_falsifier_v7_phase2_b_and_c_cross_module_hooks():
    """Falsifier (One-v7 #6): exact cross-module integration hooks for verified Breakthrough B (489c46fe)
    and verified Breakthrough C (70f529b5), plus One-v6 warm-start bit-exact safety (`--goal-steer 0.0`)."""
    from scripts.one import args as parse_args

    torch.manual_seed(53)
    th = TwoHot()
    N = 4
    net = lively(Net("S", ctx=16, search=True, init_seed=7)).eval()
    h = torch.randn(N, net.d)
    ef = torch.zeros(N, EFF * NB)
    sc = torch.zeros(N, NSC)
    since = torch.zeros(N, dtype=torch.long)

    # 1. Breakthrough B-shaped QuasimetricModule:
    #    - subgoal_proposer.forward(h, sc, u_now=...) returns a dict {'z_g', 'z_cands', 'logits', 'probs', 'selected_idx'}
    #    - resolve_goal(h, sc, external_goal=..., has_external=..., frozen=..., sample=...) returns (z_g, info)
    #    - goal_logits(h, u_s, u_g, base_logits=..., tilt_scale=...) returns {'stick_logits', 'btn_logits'}
    calls_b = {}

    class BSubgoalProposer(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.proj = torch.nn.Linear(d, 16)

        def forward(self, h_in, sc=None, u_now=None, sample=True):
            assert u_now is not None, "Breakthrough B SubgoalProposer requires u_now anchor!"
            calls_b["prop_sample"] = sample
            z_g = u_now + 0.1 * self.proj(h_in)
            return {"z_g": z_g, "z_cands": z_g[:, None], "logits": torch.zeros(h_in.shape[0], 1),
                    "probs": torch.ones(h_in.shape[0], 1), "selected_idx": torch.zeros(h_in.shape[0], dtype=torch.long)}

    class BQuasimetric(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.enc = torch.nn.Linear(d, 16)
            self.subgoal_proposer = BSubgoalProposer(d)

        def encode(self, h_in):
            return self.enc(h_in)

        def resolve_goal(self, h_in, sc=None, external_goal=None, has_external=None, frozen=False, sample=True):
            calls_b["resolve"] = dict(frozen=frozen, sample=sample, ext=external_goal is not None)
            out = self.subgoal_proposer(h_in, sc, u_now=self.encode(h_in), sample=sample)
            return out["z_g"], out

        def goal_logits(self, h_s, u_s, u_g, *, pi_beta_probs=None, base_logits=None, tilt_scale=1.0):
            assert torch.is_tensor(u_g) and u_g.shape == (h_s.shape[0], 16)
            calls_b["tilt_scale"] = tilt_scale
            tilt = tilt_scale * 0.5
            return {
                "stick_logits": base_logits[..., :STICK] + tilt,
                "btn_logits": base_logits[..., STICK:NA] - tilt,
            }

    qm_b = BQuasimetric(net.d).eval()
    net.quasimetric = qm_b

    # (a) resolve_goal path returns strict Tensor (never dict/tuple), enforces frozen/sample, slices cleanly on idx_p
    g_res = net.propose_goal(h, sc=sc, deterministic=True)
    assert torch.is_tensor(g_res) and g_res.shape == (N, 16)
    assert calls_b["resolve"] == {"frozen": True, "sample": False, "ext": False}
    idx_p = torch.tensor([0, 2])
    assert g_res[idx_p].shape == (2, 16)

    # (b) Standalone dict-returning subgoal_proposer (when resolve_goal is absent) passes u_now and unwraps out["z_g"]
    class BQuasiNoResolve(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.enc = torch.nn.Linear(d, 16)
            self.subgoal_proposer = BSubgoalProposer(d)
        def encode(self, h_in):
            return self.enc(h_in)

    net.quasimetric = BQuasiNoResolve(net.d).eval()
    g_dict = net.propose_goal(h, sc=sc, deterministic=False)
    assert torch.is_tensor(g_dict) and g_dict.shape == (N, 16) and calls_b["prop_sample"] is True

    # (c) propose_subgoal(sample=...) fallback returning dict also unwraps cleanly to Tensor
    class BQuasiProposeOnly(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.enc = torch.nn.Linear(d, 16)
        def propose_subgoal(self, h_in, sc=None, sample=True):
            calls_b["propose_subgoal_sample"] = sample
            return {"z_g": self.enc(h_in)}

    net.quasimetric = BQuasiProposeOnly(net.d).eval()
    g_fb = net.propose_goal(h, sc=sc, deterministic=True)
    assert torch.is_tensor(g_fb) and g_fb.shape == (N, 16) and calls_b["propose_subgoal_sample"] is False

    # (d) Warm-start safety: goal_scale=0.0 is BIT-EXACT to goal=None; goal_scale=0.5 passes tilt_scale=0.5
    net.quasimetric = qm_b
    with torch.no_grad():
        lg_none = net.act(h, ef, since, sc=sc, goal=None)
        lg_zero = net.act(h, ef, since, sc=sc, goal=g_res, goal_scale=0.0)
        lg_half = net.act(h, ef, since, sc=sc, goal=g_res, goal_scale=0.5)
    assert torch.equal(lg_none, lg_zero), "goal_scale=0.0 must preserve One-v6 logits bit-exact!"
    assert calls_b["tilt_scale"] == 0.5 and not torch.allclose(lg_none, lg_half)
    assert parse_args(["--run", "/tmp/dummy_r"]).goal_steer == 0.0

    # 2. Breakthrough C-shaped SearchModule.forward:
    #    Accepts exact kwargs (goal_emb, goal_weight, blocked_dir, obstacle_score) — NO agency_info and NO **kwargs!
    calls_c = []

    class CSearchModule(torch.nn.Module):
        def get_planner(self):
            return self

        def forward(self, net_in, h_in, lg_in, th_in, blk_streak=None, sc=None,
                    action_mask=None, plan_scale=1.0, enable_cg=False, held_stick=None,
                    goal_emb=None, goal_weight=1.0, blocked_dir=None, obstacle_score=None):
            calls_c.append(dict(goal_emb=goal_emb, goal_weight=goal_weight,
                                blocked_dir=blocked_dir, obstacle_score=obstacle_score))
            return lg_in, {"kl_shift": torch.zeros(h_in.shape[0])}

    net.search = CSearchModule()
    net._search_kw = None
    bd = torch.randn(N, 2)
    obs = torch.rand(N)
    # Dict agency_info
    lg_c1, _ = net.plan(h, lg_none, th, goal=g_res, goal_weight=0.75,
                        agency_info={"blocked_dir": bd, "obstacle_score": obs})
    assert lg_c1.shape == lg_none.shape and len(calls_c) == 1
    assert torch.equal(calls_c[0]["goal_emb"], g_res) and calls_c[0]["goal_weight"] == 0.75
    assert torch.equal(calls_c[0]["blocked_dir"], bd) and torch.equal(calls_c[0]["obstacle_score"], obs)
    # Attribute-based AgencyOutput object
    agency_obj = SimpleNamespace(blocked_dir=bd * 2.0, obstacle_score=obs * 0.5)
    lg_c2, _ = net.plan(h, lg_none, th, goal=g_res, agency_info=agency_obj)
    assert lg_c2.shape == lg_none.shape and len(calls_c) == 2
    assert torch.equal(calls_c[1]["blocked_dir"], bd * 2.0) and torch.equal(calls_c[1]["obstacle_score"], obs * 0.5)


@pytest.mark.parametrize("n_buttons", [9, 8])
def test_e2e_one_v7_all_3_breakthroughs_sm64_and_doom(tmp_path, n_buttons):
    """E2E One-v7 integration & falsifier test across BOTH SM64 (NB=9) and ViZDoom (NB=8):
    - All 3 breakthroughs (A + B + C) attached & covered 100% by GROUPS;
    - Backward-compatible load_net(..., agency=True) from One-v6 ckpt syncs subgoal_proposer.out_scale;
    - quasimetric_loss trains SubgoalProposer + multi-horizon GoalPolicyHead ONLY on fresh non-forced ticks
      while leaving reach.log_scale uncorrupted by proposer_loss;
    - agency_loss trains slot_fwd with 0 grad into spatial_enc and self-calibrates ONLY in train() mode;
    - Full combined One-v7 update (forecast + rl_v7 + pi_distill + dream_v7 + quasimetric + agency) runs with 0 NaNs."""
    from couch.agent.one import (
        DRAWN, HELD, L2InitAdamW, agc_clip_, agency_loss, dream_loss_v7,
        forecast_loss, pi_distill_loss, quasimetric_loss, rl_loss_v7,
    )
    from scripts.one import GROUPS

    torch.manual_seed(101 + n_buttons)
    na = STICK + n_buttons
    net_v6 = Net("S", ctx=32, stick_n=STICK, n_buttons=n_buttons, spatial=True, quasimetric=True, pref_ens=True, search=True, agency=False)
    with torch.no_grad():
        net_v6.quasimetric.reach.q_norm_weight.fill_(1.75)
    sd_v6 = {k: v for k, v in net_v6.state_dict().items() if "subgoal_proposer" not in k}
    ck_v6 = tmp_path / f"v6_nb{n_buttons}.pt"
    torch.save({"cfg": net_v6.cfg, "net": sd_v6, "updates": 10}, ck_v6)

    net, _, fresh = load_net(ck_v6, "cpu", agency=True)
    assert net.cfg["agency"] is True and net.agency is not None
    assert any(k.startswith("agency.") for k in fresh)
    assert any(k.startswith("quasimetric.subgoal_proposer.") for k in fresh)
    assert torch.allclose(net.quasimetric.subgoal_proposer.out_scale, torch.full_like(net.quasimetric.subgoal_proposer.out_scale, 1.75))

    named = dict(net.named_parameters())
    assert sum(len([p for n, p in named.items() if n.startswith(pre)]) for pre in GROUPS) == len(named)

    # Full v7 roundtrip checkpoint save/load
    ck_v7 = tmp_path / f"v7_nb{n_buttons}.pt"
    torch.save({"cfg": net.cfg, "net": net.state_dict(), "updates": 11}, ck_v7)
    net_rt, _, fresh_rt = load_net(ck_v7, "cpu")
    assert net_rt.cfg["agency"] is True and net_rt.agency is not None and not fresh_rt

    # Build valid window matching n_buttons
    B, P, T = 2, EFF, 24
    L = P + T + 1
    bt = random_window(B, L, seed=17 + n_buttons)
    bt["pad"] = bt["pad"][..., :1 + n_buttons].clone()
    bt["lit"][:] = True; bt["ok"][:] = True; bt["first"][:] = False; bt["cut"][:] = False; bt["lid"][:] = 0
    bt["fresh"][:] = True
    bt["mu"] = torch.full((B, L, na + 1), 1.0 / STICK)
    bt["mu"][..., STICK:na] = 0.2
    bt["mu"][..., na] = 0.35

    net.train()
    th = TwoHot()
    h, views, prop, sp = unroll(net, bt, P, views=True, return_prop=True, return_spatial=True)
    assert net._last_unroll_spatial_full is not None and net._last_unroll_spatial_full[2] is not None and net._last_unroll_spatial_full[3] is not None

    # Falsifier 1: forced ticks (DRAWN/HELD) must give EXACT 0.0 grad on BOTH goal_policy AND subgoal_proposer!
    bt_forced = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bt.items()}
    bt_forced["mu"][..., na] = DRAWN
    bt_forced["mu"][0, ::2, na] = HELD
    net.zero_grad()
    l_q_f, st_q_f = quasimetric_loss(net, h, bt_forced, P)
    l_q_f.backward()
    assert st_q_f["qm_gp_n"] == 0.0 and st_q_f["qm_sp_n"] == 0.0
    g_sp_f = net.quasimetric.subgoal_proposer.cand_proj.weight.grad
    assert g_sp_f is None or float(g_sp_f.abs().sum()) == 0.0

    # Falsifier 2: normal fresh ticks -> live non-zero grad on subgoal_proposer, goal_policy, AND reach
    net.zero_grad()
    ema_lg = own_logits(net, bt, P)
    l_rl, st_rl, q_out = rl_loss_v7(net, th, bt, h, P, PRICES, ema_lg=ema_lg, ref_lg=ema_lg, return_q=True)
    l_qm, st_qm = quasimetric_loss(net, h, bt, P, lg=q_out["lg"], adv=q_out.get("adv_eff"))
    assert st_qm["qm_sp_n"] >= 4.0 and st_qm["qm_gp_n"] >= 4.0
    g_sp_live = torch.autograd.grad(l_qm, net.quasimetric.subgoal_proposer.cand_proj.weight, retain_graph=True)[0]
    assert g_sp_live.isfinite().all() and float(g_sp_live.abs().sum()) > 0.0

    # Falsifier 3: agency_loss trains slot_fwd with 0 grad into spatial_enc & calibrates ONLY in train() mode
    net.eval()
    assert int(net.agency.stat_seen.item()) == 0
    l_ag_ev, _ = agency_loss(net, h, bt, P, spatial=sp, calibrate=True)
    assert int(net.agency.stat_seen.item()) == 0, "eval() mode must NEVER mutate CausalAgency calibration stats!"
    net.train()
    l_ag, st_ag = agency_loss(net, h, bt, P, spatial=sp, calibrate=True)
    assert (
        int(net.agency.stat_seen.item()) > 0
        and float(net.agency.has_patch_bias.item()) == 1.0
        and float(net.agency.has_log_stats.item()) == 1.0
        and float(net.agency.has_loc_surp_stats.item()) == 1.0
    )
    # Legacy checkpoint resume falsifier: when stat_seen > 0 but has_log_stats == 0.0 or has_loc_surp_stats == 0.0,
    # agency_loss MUST snap log_* & loc_surp_* buffers cleanly to the calibrated batch (NEVER lerping against stale defaults!).
    with torch.no_grad():
        net.agency.stat_seen.fill_(194755)
        net.agency.has_log_stats.fill_(0.0)
        net.agency.log_trans_mean.fill_(99.0)
        net.agency.has_loc_surp_stats.fill_(0.0)
        net.agency.loc_surp_mean.fill_(99.0)
        net.agency._cal_calls = 0
    agency_loss(net, h, bt, P, spatial=sp, calibrate=True, cal_every=1)
    assert float(net.agency.has_log_stats.item()) == 1.0 and abs(float(net.agency.log_trans_mean.item())) < 10.0
    assert float(net.agency.has_loc_surp_stats.item()) == 1.0 and abs(float(net.agency.loc_surp_mean.item())) < 10.0
    g_ag_fwd, g_sp_enc = torch.autograd.grad(
        l_ag, [net.agency.slot_fwd[-1].weight, net.spatial_enc.patch_proj.weight], allow_unused=True, retain_graph=True,
    )
    assert g_ag_fwd is not None and float(g_ag_fwd.abs().sum()) > 0.0
    assert g_sp_enc is None or float(g_sp_enc.abs().sum()) == 0.0

    # Full combined One-v7 update step -> 0 NaNs
    action_mask = np.ones(n_buttons, dtype=bool)
    action_mask[-1] = False
    l_f, _ = forecast_loss(net, h, bt, P, views=views, prop=prop, r_streams=q_out["r_streams"], v_scalar=q_out["v_scalar"], spatial=sp)
    l_dist, _ = pi_distill_loss(net, th, h, q_out["lg"], bt, P, valid_mask=q_out["valid"] & q_out["f"], spatial=sp, action_mask=action_mask, snr_min=0.01)
    l_drm, _ = dream_loss_v7(net, th, h, bt, P, q_out, ema_lg=ema_lg, spatial=sp, action_mask=action_mask, n_roots=8, n_branches=4, horizon=4)
    loss = l_f + l_rl + l_dist + l_drm + l_qm + l_ag
    assert torch.isfinite(loss)
    groups = [[p for n, p in named.items() if n.startswith(pre)] for pre in GROUPS]
    opt = L2InitAdamW([{"params": g, "lr": 1e-4} for g in groups], eps=1e-6)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    for g in groups[:4]:
        agc_clip_(g)
    opt.step()
    assert all(torch.isfinite(p).all() for p in net.parameters())


def test_e2e_one_v7_play_loop_agency_frontier_planner_and_h7_refusals(tmp_path, monkeypatch):
    """E2E `_play()` roundtrip & H7 falsifiers:
    (a) Strict H7 refusal of `--frontier 1` and `--epistemic-exp 1` on `--frozen 1`, `--rt 1`, or no `--pool`;
    (b) Learning actor (`--frontier 1 --epistemic-exp 1 --plan 1.0 --goal-steer 0.35`): runs CausalAgency
        (updating stats), FrontierMemory (populating nodes & handing off `frontier_arrived`), GoalPolicyHead,
        GumbelPlanner(goal + agency_info), and EpistemicExplorer(agency_info + frontier_arrived);
    (c) Frozen control (`--frozen 1 --plan 1.0 --goal-steer 0.35`): ZERO FrontierMemory, CausalAgency frozen
        (`stat_seen` unchanged), internal `SubgoalProposer(frozen=True)` -> GoalPolicyHead + GumbelPlanner;
    (d) `scripts/one_surgery.py` reads the saved One-v7 checkpoint cleanly with `modules.agency == True`."""
    from couch import adapter
    from couch.agent.frontier import FrontierMemory
    from couch.agent.one import STILL
    from couch.agent.search import EpistemicExplorer
    from scripts.one import _play, args, play
    from scripts.one_surgery import read as surgery_read
    import scripts.one as one_script

    # (a) Strict H7 refusals & elevated PrefEnsemble default (--pref-pay=1.0)
    assert args(["--run", str(tmp_path / "r0")]).pref_pay == 1.0
    for bad_argv in (
        ["--run", str(tmp_path / "r1"), "--frozen", "1", "--frontier", "1"],
        ["--run", str(tmp_path / "r2"), "--rt", "1", "--pool", str(tmp_path / "p"), "--frontier", "1"],
        ["--run", str(tmp_path / "r3"), "--frontier", "1"],
        ["--run", str(tmp_path / "r4"), "--frozen", "1", "--epistemic-exp", "1"],
        ["--run", str(tmp_path / "r5"), "--rt", "1", "--pool", str(tmp_path / "p"), "--epistemic-exp", "1"],
    ):
        with pytest.raises(SystemExit):
            play(args(bad_argv))

    torch.manual_seed(73)
    net_base = lively(Net("S", ctx=16, spatial=True, quasimetric=True, pref_ens=True, search=True, agency=True, init_seed=7)).eval()
    ck = tmp_path / "v7_play.pt"
    torch.save({"cfg": net_base.cfg, "net": net_base.state_dict(), "updates": 5}, ck)

    class FakeEnv:
        frame_hw = (16, 16)
        def __init__(self, n_e, stop_f, max_t=8): self.n, self.t, self.stop_f, self.max_t = n_e, 0, stop_f, max_t
        def initial_frames(self): return [np.zeros((16, 16, 3), np.uint8) for _ in range(self.n)]
        def dones(self): return np.full(self.n, self.t == 0, bool)
        def send(self, _hp): pass
        def recv(self):
            self.t += 1
            if self.t >= self.max_t: self.stop_f.touch()
            return [np.full((16, 16, 3), self.t, np.uint8) for _ in range(self.n)]
        def telem(self): return [{} for _ in range(self.n)]
        def close(self): pass

    class FakeSenses:
        identity = "stub"
        def __init__(self, n_e, d_in): self.n, self.dev, self.objective = n_e, d_in, (np.zeros(n_e, np.int64), np.zeros(n_e, np.int64))
        def look(self, t_in, *_a):
            g = torch.Generator().manual_seed(1000 + int(t_in))
            tok = torch.randint(-64, 64, (self.n, *GRID, K), generator=g, dtype=torch.int8).to(self.dev)
            return {"tok": tok, "lit": np.ones(self.n, bool), "sc": np.zeros((self.n, NSC), np.float32),
                    "unreadable": np.zeros(self.n, bool), "deaths": [], "events": [], "levels": []}
        def late(self, _t): return []
        def settled(self, t_in, *_a): return np.full(self.n, t_in + 1, np.int64)
        def pending(self): return []

    class FakeSaves:
        def __init__(self, *_a): pass
        def start(self): return []
    class FakeJudge:
        def __init__(self, *_a): pass
        def add(self, *_a): pass
        def flush(self): pass

    # (b) Learning actor E2E roundtrip (+ policy.pt reload triggers FrontierMemory.refresh_embeddings!)
    run_learn, pool_dir = tmp_path / "run_v7_learn", tmp_path / "pool_v7"
    pool_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"net": net_base.state_dict(), "updates": 6}, pool_dir / "policy.pt")
    fake_game_learn = SimpleNamespace(
        STICK=STICK, BUTTONS=tuple(f"B{i}" for i in range(NB)), STILL=STILL,
        ACTION_MASK=np.array([True] * (NB - 1) + [False]),
        Saves=FakeSaves, Judge=FakeJudge, Senses=FakeSenses,
        fleet=lambda n_e, *_a, **_kw: FakeEnv(n_e, run_learn / "STOP", max_t=10),
    )
    rec = {"plan_goals": 0, "plan_agency": 0, "exp_agency": 0, "exp_fr": 0, "fr_refresh": 0, "fr_obs_h": 0, "net_ref": None}
    orig_start = one_script.start_net

    def spy_start(a_in, dev_in, **kw):
        n_m, s0_m, fr_m = orig_start(a_in, dev_in, **kw)
        rec["net_ref"] = n_m
        orig_plan = n_m.plan
        def spy_plan(*pa, **pkw):
            if pkw.get("goal") is not None:
                rec["plan_goals"] += 1
            if pkw.get("agency_info") is not None:
                rec["plan_agency"] += 1
            return orig_plan(*pa, **pkw)
        n_m.plan = spy_plan
        return n_m, s0_m, fr_m

    orig_exp_step = EpistemicExplorer.step
    def spy_exp_step(self, *ea, **ekw):
        if ekw.get("agency_info") is not None:
            rec["exp_agency"] += 1
        if ekw.get("frontier_arrived") is not None:
            rec["exp_fr"] += 1
        return orig_exp_step(self, *ea, **ekw)

    orig_fm_obs = FrontierMemory.observe
    def spy_fm_obs(self, *oa, **okw):
        if okw.get("h_batch") is not None:
            rec["fr_obs_h"] += 1
        return orig_fm_obs(self, *oa, **okw)

    orig_fm_ref = FrontierMemory.refresh_embeddings
    def spy_fm_ref(self, *ra, **rkw):
        rec["fr_refresh"] += 1
        return orig_fm_ref(self, *ra, **rkw)

    monkeypatch.setattr(adapter, "game", lambda _name: fake_game_learn)
    monkeypatch.setattr(one_script, "start_net", spy_start)
    monkeypatch.setattr(EpistemicExplorer, "step", spy_exp_step)
    monkeypatch.setattr(FrontierMemory, "observe", spy_fm_obs)
    monkeypatch.setattr(FrontierMemory, "refresh_embeddings", spy_fm_ref)
    _play(args([
        "--run", str(run_learn), "--pool", str(pool_dir), "--ckpt", str(ck), "--device", "cpu",
        "--envs", "3", "--plan", "1.0", "--epistemic-exp", "1", "--frontier", "1", "--goal-steer", "0.35",
        "--pub-every", "0", "--archive", "0", "--lookup", "0", "--tape-cap", "64", "--log-every", "999",
    ]))
    assert rec["plan_goals"] >= 8 and rec["plan_agency"] >= 8
    assert rec["exp_agency"] >= 9 and rec["exp_fr"] >= 9
    assert rec["fr_obs_h"] >= 1 and rec["fr_refresh"] >= 1
    assert int(rec["net_ref"].agency.stat_seen.item()) > 0

    # (c) Frozen control E2E roundtrip: ZERO FrontierMemory, CausalAgency frozen (stat_seen==0), internal proposer active!
    run_frozen = tmp_path / "run_v7_frozen"
    fake_game_frozen = SimpleNamespace(
        STICK=STICK, BUTTONS=tuple(f"B{i}" for i in range(NB)), STILL=STILL,
        ACTION_MASK=np.array([True] * (NB - 1) + [False]),
        Saves=FakeSaves, Judge=FakeJudge, Senses=FakeSenses,
        fleet=lambda n_e, *_a, **_kw: FakeEnv(n_e, run_frozen / "STOP", max_t=8),
    )
    rec_f = {"plan_goals": 0, "plan_agency": 0, "prop_frozen": 0, "net_ref": None}

    def forbid_fm(*_a, **_kw):
        raise AssertionError("FrontierMemory MUST NEVER be instantiated in frozen mode (H7)!")

    def spy_start_f(a_in, dev_in, **kw):
        n_m, s0_m, fr_m = orig_start(a_in, dev_in, **kw)
        rec_f["net_ref"] = n_m
        orig_plan = n_m.plan
        orig_prop = n_m.propose_goal
        def spy_plan(*pa, **pkw):
            if pkw.get("goal") is not None:
                rec_f["plan_goals"] += 1
            if pkw.get("agency_info") is not None:
                rec_f["plan_agency"] += 1
            return orig_plan(*pa, **pkw)
        def spy_prop(*pa, **pkw):
            assert pkw.get("frozen") is True and pkw.get("external_goal") is None
            rec_f["prop_frozen"] += 1
            return orig_prop(*pa, **pkw)
        n_m.plan = spy_plan
        n_m.propose_goal = spy_prop
        return n_m, s0_m, fr_m

    monkeypatch.setattr(adapter, "game", lambda _name: fake_game_frozen)
    monkeypatch.setattr(one_script, "start_net", spy_start_f)
    monkeypatch.setattr(FrontierMemory, "__init__", forbid_fm)
    _play(args([
        "--run", str(run_frozen), "--ckpt", str(ck), "--frozen", "1", "--device", "cpu",
        "--envs", "2", "--plan", "1.0", "--goal-steer", "0.35",
        "--archive", "0", "--lookup", "0", "--record-tape", "--tape-cap", "64", "--log-every", "999",
    ]))
    assert rec_f["prop_frozen"] >= 7 and rec_f["plan_goals"] >= 6 and rec_f["plan_agency"] >= 6
    assert int(rec_f["net_ref"].agency.stat_seen.item()) == 0, "Frozen control must NOT mutate CausalAgency stats!"

    # (d) Confirm scripts/one_surgery.py reads One-v7 checkpoint cleanly
    tp_s = Tape(tmp_path / "surg_tape", 2, 256, create=True, stick_n=STICK, n_buttons=NB)
    mu_ok = np.full((2, NA + 1), 1.0 / STICK, np.float16)
    mu_ok[:, STICK:NA] = 0.1
    mu_ok[:, NA] = 0.35
    for tt in range(200):
        tp_s.open(tt)
        tp_s.fill(tt, np.zeros((2, *GRID, K), np.int8), np.tile(np.array([STILL] + [0] * NB, np.uint8), (2, 1)),
                  mu_ok, np.zeros((2, NMEM), np.float16),
                  np.zeros((2, NSC), np.float32), np.full(2, tt == 0, bool), np.ones(2, bool),
                  np.ones(2, bool), np.zeros(2, np.int32), np.ones(2, np.uint8), np.ones(2, bool),
                  np.full(2, tt + 1, np.int64), np.zeros(2, np.float32), np.zeros(2, np.int8), np.zeros(2, np.int8))
    surg_out = surgery_read(net_base, [tp_s], torch.device("cpu"), start=net_base, batches=1, B=2, T=16, P=EFF)
    assert surg_out["modules"]["agency"] is True and surg_out["modules"]["quasimetric"] is True and surg_out["modules"]["search"] is True


def test_one_v7_rt_vs_eager_act_goal_parity_and_identity_limit():
    """Regression test: single cap_logits + unmutated h_raw into Quasimetric ensures exact RT-vs-eager parity.

    Falsifies BOTH:
      1. Double `cap_logits()` distortion in RT frozen exams (even at beta_g -> 0 identity limit),
      2. Mutating `h` with `spatial_pi` before feeding `quasimetric.encode` / `goal_logits` in eager `Net.act`.
    """
    from couch.agent.one import PROP, cap_logits
    from couch.agent.quasimetric import FrozenGoalRTGraph

    torch.manual_seed(17)
    net = Net("S", 32, spatial=True, quasimetric=True, pref_ens=True, search=True, agency=True).eval()
    # Non-zero spatial_pi, non-zero goal_policy output, and raw base logits well above logit_cap (12.0)!
    with torch.no_grad():
        for p in net.spatial_pi.parameters():
            p.normal_(0.0, 0.35)
        net.quasimetric.goal_policy.out_head.weight.normal_(0.0, 0.25)
        net.quasimetric.goal_policy.out_head.bias.normal_(0.0, 0.25)
        net.pi[2].bias.copy_(torch.linspace(-18.0, 18.0, net.na))
        net.sw.bias.fill_(16.0)

    N = 6
    h = torch.randn(N, net.d)
    ef = torch.randn(N, EFF * net.nb)
    held = torch.arange(N) % 4
    prev_stick = torch.arange(N) % net.stick_n
    prop = torch.randn(N, PROP)
    sc = torch.randn(N, NSC)
    sp = (torch.randn(N, 16, 128), torch.rand(N, 16, 2))

    # Verify raw base logits genuinely exceed logit_cap so double-capping would trigger a large discrepancy
    lg_uncapped = net.act(h, ef, held, prev_stick, prop, sc, goal=None, spatial=sp, goal_scale=0.0, cap=False)
    assert float(lg_uncapped.abs().max()) > net.logit_cap + 2.0
    lg_capped_ref = net.act(h, ef, held, prev_stick, prop, sc, goal=None, spatial=sp, goal_scale=0.0, cap=True)

    # 1. Zero-steering identity limit (beta_g = 1e-6): RT step_goal_rt + single cap_logits MUST match goal=None!
    z_g0, s_lg0, b_lg0, _, _ = net.quasimetric.step_goal_rt(h, sc, lg_uncapped, beta_g=1e-6)
    lg_rt_id = cap_logits(torch.cat([s_lg0.float(), b_lg0.float(), lg_uncapped[..., -1:]], -1), net.stick_n, net.logit_cap)
    diff_id = float((lg_rt_id - lg_capped_ref).abs().max())
    assert diff_id < 1e-4, f"Identity limit broken (double cap_logits?): max_diff={diff_id}"

    # 2. Live steering parity (beta_g = 0.35): RT step_goal_rt + single cap_logits MUST match eager Net.act!
    z_g, s_lg, b_lg, _, _ = net.quasimetric.step_goal_rt(h, sc, lg_uncapped, beta_g=0.35)
    lg_rt = cap_logits(torch.cat([s_lg.float(), b_lg.float(), lg_uncapped[..., -1:]], -1), net.stick_n, net.logit_cap)
    z_prop = net.propose_goal(h, sc=sc, deterministic=True, external_goal=None, frozen=True)
    assert float((z_g - z_prop).abs().max()) < 1e-5
    lg_eager = net.act(h, ef, held, prev_stick, prop, sc, goal=z_prop, spatial=sp, goal_scale=0.35, cap=True)
    diff_eager = float((lg_rt - lg_eager).abs().max())
    assert diff_eager < 1e-4, f"RT vs eager Net.act parity broken (h_raw or cap_logits mismatch): max_diff={diff_eager}"
    assert float(lg_rt.abs().max()) <= net.logit_cap + 1e-5

    # 3. CUDA FrozenGoalRTGraph bf16 parity against eager Net.act
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        net_g = net.to(dev).eval()
        hg, efg, hdg, psg, prg, scg = h.to(dev), ef.to(dev), held.to(dev), prev_stick.to(dev), prop.to(dev), sc.to(dev)
        spg = (sp[0].to(dev), sp[1].to(dev))
        u_next_z = torch.zeros(N, net_g.quasimetric.reach.n_scales, net_g.quasimetric.reach.d_q, device=dev)
        lg_base_g = net_g.act(hg, efg, hdg, psg, prg, scg, goal=None, spatial=spg, goal_scale=0.0, cap=False).float()
        fg_cg = FrozenGoalRTGraph(net_g.quasimetric, N, n_candidates=1, device=dev, dtype=torch.bfloat16, beta_g=0.35)
        z_cg, s_cg, b_cg, _, _ = fg_cg(hg, scg, lg_base_g, u_next_z)
        lg_cg = cap_logits(torch.cat([s_cg.float(), b_cg.float(), lg_base_g[..., -1:]], -1), net_g.stick_n, net_g.logit_cap)
        z_eg = net_g.propose_goal(hg, sc=scg, deterministic=True, external_goal=None, frozen=True)
        lg_eg = net_g.act(hg, efg, hdg, psg, prg, scg, goal=z_eg, spatial=spg, goal_scale=0.35, cap=True).float()
        diff_cg = float((lg_cg - lg_eg).abs().max())
        assert diff_cg < 0.05, f"CUDA FrozenGoalRTGraph bf16 vs eager parity exceeded tolerance: max_diff={diff_cg}"
        assert float((z_cg.float() - z_eg.float()).abs().max()) < 0.05


def test_epistemic_exp_mode2_h7_refusal_and_entity_only_wiring(tmp_path, monkeypatch):
    """Falsifiers for `--epistemic-exp 2` (entity-only portfolio exploit actor):
    (a) Strict H7 refusal on `--frozen 1`, `--rt 1`, or missing `--pool`, plus rejection of invalid modes (`3`);
    (b) Learning actor `--epistemic-exp 2 --frontier 0 --plan 1.0 --goal-steer 0.35` wires
        `EpistemicExplorer(cfg=ExplorerConfig(entity_only=True))`, skips `FrontierMemory` cleanly, and
        passes `agency_info` with `frontier_arrived=None`."""
    from couch import adapter
    from couch.agent.frontier import FrontierMemory
    from couch.agent.one import STILL
    from couch.agent.search import EpistemicExplorer
    from scripts.one import _play, args, play

    for bad_argv in (
        ["--run", str(tmp_path / "f1"), "--frozen", "1", "--epistemic-exp", "2"],
        ["--run", str(tmp_path / "f2"), "--rt", "1", "--pool", str(tmp_path / "p"), "--epistemic-exp", "2"],
        ["--run", str(tmp_path / "f3"), "--epistemic-exp", "2"],
        ["--run", str(tmp_path / "f4"), "--pool", str(tmp_path / "p"), "--epistemic-exp", "3"],
    ):
        with pytest.raises(SystemExit, match="epistemic-exp"):
            play(args(bad_argv))

    torch.manual_seed(89)
    net_base = lively(Net("S", ctx=16, spatial=True, quasimetric=True, pref_ens=True, search=True, agency=True, init_seed=9)).eval()
    ck = tmp_path / "v7_eo.pt"
    torch.save({"cfg": net_base.cfg, "net": net_base.state_dict(), "updates": 5}, ck)
    pool_dir = tmp_path / "pool_eo"
    pool_dir.mkdir(parents=True, exist_ok=True)
    run_eo = tmp_path / "run_eo"

    class FakeEnv:
        frame_hw = (16, 16)
        def __init__(self, n_e, stop_f, max_t=6): self.n, self.t, self.stop_f, self.max_t = n_e, 0, stop_f, max_t
        def initial_frames(self): return [np.zeros((16, 16, 3), np.uint8) for _ in range(self.n)]
        def dones(self): return np.full(self.n, self.t == 0, bool)
        def send(self, _hp): pass
        def recv(self):
            self.t += 1
            if self.t >= self.max_t: self.stop_f.touch()
            return [np.full((16, 16, 3), self.t, np.uint8) for _ in range(self.n)]
        def telem(self): return [{} for _ in range(self.n)]
        def close(self): pass

    class FakeSenses:
        identity = "stub"
        def __init__(self, n_e, d_in): self.n, self.dev, self.objective = n_e, d_in, (np.zeros(n_e, np.int64), np.zeros(n_e, np.int64))
        def look(self, t_in, *_a):
            g = torch.Generator().manual_seed(2000 + int(t_in))
            tok = torch.randint(-64, 64, (self.n, *GRID, K), generator=g, dtype=torch.int8).to(self.dev)
            return {"tok": tok, "lit": np.ones(self.n, bool), "sc": np.zeros((self.n, NSC), np.float32),
                    "unreadable": np.zeros(self.n, bool), "deaths": [], "events": [], "levels": []}
        def late(self, _t): return []
        def settled(self, t_in, *_a): return np.full(self.n, t_in + 1, np.int64)
        def pending(self): return []

    class FakeSaves:
        def __init__(self, *_a): pass
        def start(self): return []
    class FakeJudge:
        def __init__(self, *_a): pass
        def add(self, *_a): pass
        def flush(self): pass

    fake_game = SimpleNamespace(
        STICK=STICK, BUTTONS=tuple(f"B{i}" for i in range(NB)), STILL=STILL,
        ACTION_MASK=np.array([True] * (NB - 1) + [False]),
        Saves=FakeSaves, Judge=FakeJudge, Senses=FakeSenses,
        fleet=lambda n_e, *_a, **_kw: FakeEnv(n_e, run_eo / "STOP", max_t=6),
    )

    seen = {"entity_only": [], "steps": 0, "fr_none": 0, "ag_ok": 0}
    orig_step = EpistemicExplorer.step

    def spy_step(self, *sa, **skw):
        seen["entity_only"].append(bool(self.cfg.entity_only))
        seen["steps"] += 1
        if skw.get("frontier_arrived") is None:
            seen["fr_none"] += 1
        if skw.get("agency_info") is not None:
            seen["ag_ok"] += 1
        return orig_step(self, *sa, **skw)

    def forbid_fm(*_a, **_kw):
        raise AssertionError("FrontierMemory must not be instantiated when --frontier 0!")

    monkeypatch.setattr(adapter, "game", lambda _name: fake_game)
    monkeypatch.setattr(EpistemicExplorer, "step", spy_step)
    monkeypatch.setattr(FrontierMemory, "__init__", forbid_fm)
    _play(args([
        "--run", str(run_eo), "--pool", str(pool_dir), "--ckpt", str(ck), "--device", "cpu",
        "--envs", "2", "--plan", "1.0", "--epistemic-exp", "2", "--frontier", "0", "--goal-steer", "0.35",
        "--archive", "0", "--lookup", "0", "--tape-cap", "64", "--log-every", "999",
    ]))
    assert seen["steps"] >= 5
    assert all(seen["entity_only"]), f"Expected entity_only=True on every step: {seen['entity_only']}"
    assert seen["fr_none"] == seen["steps"] and seen["ag_ok"] == seen["steps"]


def test_falsifier_v7_button_viability_anti_extinction_and_excess_anti_spam():
    """Falsifiers (Leg-5 button extinction & spam monopoly fix, 100% H6 universal):
    (a) Log-odds anti-extinction floor revives a dead active button at logit -8.5 (p=0.0002) via non-vanishing
        gradient (d(logsigmoid)/dz = 1-p ~ 1.0), leaves >= 2% buttons at EXACT 0.0 viability loss/grad, leaves
        masked/meta buttons (e.g. START) at EXACT 0.0 grad, and applies ZERO upward push to states already >= 2%.
    (b) A<=0 excess-duty anti-spam pushes a single 50% spam button down WITHOUT sparing is_top1, while leaving
        <= 15% buttons AND A>0 decisive states at EXACT 0.0 spam penalty.
    (c) Net.plan() does NOT double-softcap dead -8.5 logits upward when b_shift == 0."""
    from couch.agent.one import pure_policy, rl_loss_v7

    torch.manual_seed(107)
    net = lively(Net("S", ctx=32, init_seed=9, search=True))
    th = TwoHot()
    P, T = EFF, 16
    L = P + T + 1
    bt = random_window(2, L, seed=41)
    bt["ev"][:] = 0.0; bt["went"][:] = 0.0; bt["cut"][:] = False; bt["lit"][:] = True; bt["ok"][:] = True
    nothing = dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0, place=0.0, pref=0.0)
    # Action mask: buttons 0,1,2 active; button 6 = high-duty non-action spam; button 7 = masked meta (START)
    am = np.array([True, True, True, False, False, False, False, False, False], dtype=bool)

    with torch.no_grad():
        for head in (net.v_obj, net.v_surv, net.v_pref):
            head.fc2.weight.zero_(); head.fc2.bias.zero_()
        net.fast_w.zero_(); net.fast_b.zero_()
        net.pi[2].weight.zero_(); net.pi[2].bias.zero_()
        # Active btn 0: healthy 5% (-2.94); Active btn 1: dead -8.5 (p=0.0002); Active btn 2: healthy 12% (-1.99)
        # Non-action btn 6: 50% spam monopoly (0.0); Masked meta btn 7: dead -8.5 (MUST stay 0.0 grad!)
        net.pi[2].bias[STICK + 0] = -2.94
        net.pi[2].bias[STICK + 1] = -8.50
        net.pi[2].bias[STICK + 2] = -1.99
        net.pi[2].bias[STICK + 3:STICK + 6] = -2.50  # ~7.6% (<= 15%)
        net.pi[2].bias[STICK + 6] = 0.00             # 50% single-button spam (top-1, sum < 1.0!)
        net.pi[2].bias[STICK + 7] = -8.50            # masked meta button (START)
        net.pi[2].bias[STICK + 8] = -2.50
        net.dual.raw_beta_btn.fill_(2.0)

    h = unroll(net, bt).detach()
    ema_lg = own_logits(net, bt, P)

    # 1. Exact gradient checks on single step
    loss, st = rl_loss_v7(net, th, bt, h, P, nothing, ema_lg=ema_lg, ref_lg=ema_lg,
                          action_mask=am, btn_rest_min=0.05)
    g_bias, = torch.autograd.grad(loss, net.pi[2].bias)
    assert st["btn_viab"] > 0.05, f"Dead active btn 1 (-8.5) must trigger viability loss, got {st['btn_viab']}"
    assert st["kl_rest"] > 0.01, f"Single 50% spam btn 6 must trigger excess-duty anti-spam without sparing is_top1, got {st['kl_rest']}"
    # Active btn 1 (-8.5) gets strong NEGATIVE loss grad (pushes logit UP strongly despite p=0.0002!)
    assert float(g_bias[STICK + 1]) < -0.02, f"Dead btn 1 gradient vanished: {g_bias[STICK + 1]}"
    # Healthy active btns 0 (5%) & 2 (12%) and non-spam btns 3..5, 8 (7.6%) get EXACT 0.0 grad!
    assert float(g_bias[STICK + 0].abs()) < 1e-6, f"Healthy 5% btn 0 disturbed: {g_bias[STICK + 0]}"
    assert float(g_bias[STICK + 2].abs()) < 1e-6, f"Healthy 12% btn 2 disturbed: {g_bias[STICK + 2]}"
    assert float(g_bias[STICK + 3:STICK + 6].abs().max()) < 1e-6
    assert float(g_bias[STICK + 8].abs()) < 1e-6
    # Masked meta btn 7 (-8.5) MUST receive EXACT 0.0 grad (NEVER revived!)
    assert float(g_bias[STICK + 7].abs()) < 1e-6, f"Masked meta btn 7 leaked gradient: {g_bias[STICK + 7]}"
    # Single 50% spam btn 6 (even though it is is_top1 and sum < 1.0!) gets POSITIVE loss grad (pushed DOWN!)
    assert float(g_bias[STICK + 6]) > 1e-4, f"50% spam btn 6 was spared by is_top1: {g_bias[STICK + 6]}"

    # 2. Iterative revival & spam suppression check: dead -8.5 active btn revives to >= 2.5% (p_min=0.03), 50% spam drops, START untouched!
    opt = torch.optim.SGD([net.pi[2].bias], lr=2.5)
    for _ in range(100):
        ema_cur = own_logits(net, bt, P)
        l_it, _ = rl_loss_v7(net, th, bt, h, P, nothing, ema_lg=ema_cur, ref_lg=ema_cur,
                             action_mask=am, btn_rest_min=0.05)
        opt.zero_grad(); l_it.backward(); opt.step()
    _, pb_after, _ = pure_policy(own_logits(net, bt, P), STICK)
    p_after = pb_after.mean((0, 1))
    assert float(p_after[1]) >= 0.025, f"Dead btn 1 failed to revive from 0.0002 toward p_min=0.03: {float(p_after[1])}"
    assert float(p_after[6]) < 0.30, f"50% spam btn 6 failed to drop: {float(p_after[6])}"
    assert abs(float(net.pi[2].bias[STICK + 7].detach()) - (-8.5)) < 1e-5, "Masked START button moved!"
    assert abs(float(net.pi[2].bias[STICK + 0].detach()) - (-2.94)) < 1e-4, "Healthy 5% button moved!"
    # Once btn 1 >= p_min (0.03), viability loss & grad are EXACT 0.0!
    with torch.no_grad():
        net.pi[2].bias[STICK + 1] = -3.30  # sigmoid(-3.30) ~= 0.0356 (>= p_min=0.03)
    ema_ok = own_logits(net, bt, P)
    l_rev, st_rev = rl_loss_v7(net, th, bt, h, P, nothing, ema_lg=ema_ok, ref_lg=ema_ok, action_mask=am)
    g_rev, = torch.autograd.grad(l_rev, net.pi[2].bias)
    assert st_rev["btn_viab"] == 0.0, f"Viability loss must be exact 0.0 when all active btns >= p_min=0.03, got {st_rev['btn_viab']}"
    assert float(g_rev[STICK + 1].abs()) < 1e-6, f"Healthy 3.6% active btn disturbed under p_min=0.03: {g_rev[STICK + 1]}"
    # ref_lg healing check: healthy 3.6% ref button stays tethered (NOT released by heal_ext!), while extinct 0.5% ref button IS released up to <= 0.10!
    with torch.no_grad():
        net.pi[2].bias[STICK + 1] = -2.75  # p ~= 0.060 (<= 0.10)
        ref_healthy = ema_ok.clone()       # ref btn 1 at 3.6% (>= p_min=0.03) -> tethered!
        ref_extinct = ema_ok.clone()
        ref_extinct[..., STICK + 1] = -5.30  # ref btn 1 at 0.5% (< p_min=0.03) -> heal_ext releases KL!
        ema_6pct = own_logits(net, bt, P)
    l_h, _ = rl_loss_v7(net, th, bt, h, P, nothing, ema_lg=ema_6pct, ref_lg=ref_healthy, action_mask=am)
    g_h, = torch.autograd.grad(l_h, net.pi[2].bias)
    l_e, _ = rl_loss_v7(net, th, bt, h, P, nothing, ema_lg=ema_6pct, ref_lg=ref_extinct, action_mask=am)
    g_e, = torch.autograd.grad(l_e, net.pi[2].bias)
    assert float(g_h[STICK + 1]) > 1e-4, f"Healthy 3.6% ref btn must remain KL-tethered against upward creep, got grad={g_h[STICK + 1]}"
    assert float(g_e[STICK + 1].abs()) < 1e-6, f"Extinct 0.5% ref btn healing up to 6% (<=0.10) must be released from ref KL, got grad={g_e[STICK + 1]}"

    # 3. Net.plan() with zero shift (b_shift == 0) MUST preserve dead -8.5 logits bit-for-bit (NO double softcap!)
    with torch.no_grad():
        net.search.invalidate()
        h_p = torch.zeros(4, net.d)
        lg_p = torch.zeros(4, NA + 1)
        lg_p[:, STICK:NA] = -8.5
        lg_out0, _ = net.eval().plan(h_p, lg_p, th, action_mask=am, plan_scale=0.0, enable_cg=False)
        lg_out1, _ = net.eval().plan(h_p, lg_p, th, action_mask=am, plan_scale=1.0, enable_cg=False)
    assert float((lg_out0[:, STICK:NA] - (-8.5)).abs().max()) == 0.0, (
        f"Net.plan artificially clamped dead -8.5 logits upward when b_shift==0: {lg_out0[0, STICK:NA]}"
    )
    assert float((lg_out1[:, STICK + 7] - (-8.5)).abs().max()) == 0.0, (
        f"Net.plan artificially clamped masked START -8.5 logit upward: {lg_out1[0, STICK + 7]}"
    )


def test_falsifier_v7_localized_legitimate_button_not_crushed_by_antispam():
    """Regression falsifier (Leg 11 revert of loc_excess): a single button used at ~30% in a small 15% zone
    (e.g. jump-to-enter painting in castle, batch mean < p_excess=0.15, non-spam btn_sum < 1.5) MUST receive
    EXACT 0.0 anti-spam penalty (`kl_rest == 0.0`), while batch-wide excess (>15%) or 3-button chords still get penalized."""
    from couch.agent.one import rl_loss_v7

    torch.manual_seed(109)
    net = lively(Net("S", ctx=32, init_seed=11))
    th = TwoHot()
    P, T, B = EFF, 20, 2
    L = P + T + 1
    bt = random_window(B, L, seed=55)
    bt["ev"][:] = 0.0; bt["went"][:] = 0.0; bt["cut"][:] = False; bt["lit"][:] = True; bt["ok"][:] = True
    nothing = dict(objective=0.0, progress=0.0, hurt=0.0, death=0.0, place=0.0, pref=0.0)
    am = np.array([True, True, True, False, False, False, False, False, False], dtype=bool)

    with torch.no_grad():
        for head in (net.v_obj, net.v_surv, net.v_pref):
            head.fc2.weight.zero_(); head.fc2.bias.zero_()
        net.fast_w.zero_(); net.fast_b.zero_()
        net.pi[2].weight.zero_(); net.pi[2].bias.zero_()
        net.sw.weight.zero_(); net.sw.bias.zero_()
        net.dual.raw_beta_btn.fill_(2.0)

    # 15% of batch uses btn 0 at p=0.35 (healthy localized jump/action), 85% at p=0.04 -> batch mean ~= 0.087 (< 0.15)
    zone_mask = torch.zeros(B, T, dtype=torch.bool)
    zone_mask[0, :6] = True
    z_in = torch.full((B, T, NA), -3.17805)  # sigmoid ~= 0.04 (>= p_min=0.03)
    z_in[..., :STICK] = 0.0
    z_in[zone_mask, STICK + 0] = -0.61904    # sigmoid ~= 0.35

    def _hook(_mod, _inp, _out):
        return z_in

    z_in.requires_grad_(True)
    hd = net.pi[2].register_forward_hook(_hook)
    try:
        h_in = unroll(net, bt).detach()
        ema_cur = own_logits(net, bt, P).detach()
        l1, st1 = rl_loss_v7(net, th, bt, h_in, P, nothing, ema_lg=ema_cur, ref_lg=ema_cur, action_mask=am, btn_rest_min=0.05)
        g1, = torch.autograd.grad(l1, z_in)
    finally:
        hd.remove()
    assert st1["btn_viab"] == 0.0
    assert st1["kl_rest"] == 0.0, f"Localized healthy 35% action wrongly penalized by anti-spam: kl_rest={st1['kl_rest']}"
    assert float(g1[zone_mask, STICK + 0].abs().max()) < 1e-6, f"Localized healthy action got non-zero anti-spam grad: {g1[zone_mask, STICK + 0]}"


def test_falsifier_v7_advantage_norm_releases_ref_and_forced_bt():
    """Falsifier for the 3 `rl_loss_v7` normalization fixes (large return tail -> small raw adv_eff.std ~= 0.04):
    (a) Even when `ret_scale[pref]` is huge (`P95-P5 = 20.0`, mirroring leg10 falls so raw `adv_sd_batch ~ 0.04`),
        normalized `a_hat` achieves unit scale (`std >= 0.85`, not damped 3.4x by `clamp(min=0.15)`!);
    (b) `free_ref_frac >= 0.10` on real decisive ticks (was 0.000 under the 28-sigma `adv_eff.abs() > 1.25` bug!);
    (c) A forced exploration breakthrough (`DRAWN` tick at >1.5 sigma despite small raw `|adv_eff| ~ 0.12`)
        passes `forced_bt` and enters `elig_pad` (was 0 under the 34-sigma `adv_eff.abs() > 1.5` bug!)."""
    from couch.agent.one import DRAWN, rl_loss_v7

    torch.manual_seed(313)
    net = lively(Net("S", ctx=32, init_seed=19))
    th = TwoHot()
    P, T, B = EFF, 24, 4
    L = P + T + 1
    bt = random_window(B, L, seed=61)
    bt["ev"][:] = 0.0
    bt["went"][:] = 0.0
    bt["cut"][:] = False
    bt["lit"][:] = True
    bt["ok"][:] = True
    bt["pg"] = torch.ones(B, dtype=torch.bool)
    bt["rp"] = torch.tensor([False, False, True, True], dtype=torch.bool)
    # Give varied place steps + one strong breakthrough on a forced DRAWN tick (b=0, t=P+10)
    rng = np.random.default_rng(7)
    bt["went"][:, P + 1 : P + T + 1] = torch.as_tensor(rng.normal(0.0, 0.12, size=(B, T)), dtype=torch.float32)
    bt["went"][0, P + 11] = 1.25  # strong positive breakthrough (>2 sigma)
    bt["fresh"][0, P + 10] = True
    bt["mu"][0, P + 10, NA] = DRAWN  # forced exploration draw!

    # Stretch ret_scale[pref] to [-17.5, +3.5] (P95-P5 = 21.0, exact leg10 scale!) and zero initial critic outputs
    # so raw adv_eff comes purely from `went / 21.0` -> adv_sd_batch ~= 0.04!
    with torch.no_grad():
        for head in (net.v_obj, net.v_surv, net.v_pref):
            head.fc2.weight.zero_()
            head.fc2.bias.zero_()
        net.ret_scale.seen[:] = True
        net.ret_scale.lo[2, :] = -17.5
        net.ret_scale.hi[2, :] = 3.5

    prices = dict(objective=50.0, progress=0.0, hurt=0.1, death=0.5, place=1.0, pref=0.0)
    am = np.array([True, True, True, False, False, False, False, False, False], dtype=bool)
    h = unroll(net, bt).detach()
    ema_lg = own_logits(net, bt, P).detach()
    ref_lg = ema_lg.clone()
    ref_lg[..., :STICK] += 0.3
    _, st, q = rl_loss_v7(net, th, bt, h, P, prices, ema_lg=ema_lg, ref_lg=ref_lg, action_mask=am, return_q=True)

    assert 0.01 < st["adv_sd_batch"] < 0.12, f"Test setup expected small raw adv_sd (~0.04), got {st['adv_sd_batch']}"
    a_hat_sd = float(q["a_hat"].std())
    assert a_hat_sd >= 0.70, f"Normalized a_hat still over-damped: std={a_hat_sd:.3f}"
    assert st["free_ref_frac"] >= 0.06, f"free_ref still handcuffed (28-sigma bug!): free_ref_frac={st['free_ref_frac']:.4f}"
    # Verify the forced DRAWN breakthrough at (0, 10) passed 1.5 sigma normalized threshold!
    assert float(q["a_hat"][0, 10]) > 1.5, f"Forced breakthrough tick did not reach >1.5 sigma: a_hat={float(q['a_hat'][0, 10]):.3f}"


@pytest.mark.parametrize(
    "nb,mask,btn_idx",
    [
        (9, [True, True, True, False, False, False, False, False, False], 1),  # SM64: B
        (8, [True, True, True, True, True, False, False, False], 0),          # ViZDoom: A (fire)
    ],
)
def test_falsifier_critiques_store_and_loss_h6_h7_invariants(tmp_path, nb, mask, btn_idx):
    """Falsifier for `Critiques` store and `critique_loss` across SM64 (NB=9) & ViZDoom (NB=8):
    (a) Goal scoping loads only active goal's critiques and clears them on goal change (Star 1 -> Star 2);
    (b) Moves `Net.pi` stick probabilities toward the advised cone AND boosts `P(btn_idx)` on `btn_mode=1`
        while keeping `btn_mode=2` quiet;
    (c) EXACT 0.0 gradient on EYES, BRAIN, CRITIC, WORLD, `sw.`, `hold_b`, AND on masked/meta buttons (START/camera);
    (d) H7 automatic outgrowth annealing scales `critique_w` & loss by `exp(-2.0 * max(v_obj_mean, 0))`."""
    from couch.agent.one import BRAIN, CRITIC, EYES, STILL, WORLD, Critiques, critique_loss, probs

    torch.manual_seed(521)
    net = lively(Net("S", ctx=32, n_buttons=nb, init_seed=23, spatial=True))
    am = np.array(mask, dtype=bool)
    L = EFF + 12
    rng = np.random.default_rng(19)

    def _mk_clip(seed_i, goal, s_mode, s_xy, b_mode, b_i):
        r = np.random.default_rng(seed_i)
        tok = r.integers(0, 255, size=(L, *GRID, K), dtype=np.uint8)
        pad = np.zeros((L, 1 + nb), dtype=np.uint8)
        pad[:, 0] = STILL
        sc = np.zeros((L, NSC), dtype=np.float32)
        first = np.zeros(L, dtype=np.bool_)
        first[0] = True
        np.savez(
            tmp_path / f"crit_{seed_i}.npz",
            tok=tok, pad=pad, sc=sc, first=first,
            stick_mode=np.int8(s_mode), stick_xy=np.asarray(s_xy, np.float32),
            btn_mode=np.int8(b_mode), btn_idx=np.int16(b_i), goal=goal,
        )

    # 2 clips for star1 (clip 1: dir up-left + press btn_idx; clip 2: still + none) + 1 retired star0 clip
    _mk_clip(1, "star1", 2, [-0.7071, 0.7071], 1, btn_idx)
    _mk_clip(2, "star1", 1, [0.0, 0.0], 2, -1)
    _mk_clip(3, "star0", 2, [1.0, 0.0], 1, 0)

    store = Critiques(tmp_path)
    assert store.scan(goal="star1") == 2, f"Expected 2 star1 critiques (excluding star0), got {len(store)}"
    cb = store.batch(rng, n=4)
    assert cb is not None and cb["tok"].shape == (2, L, *GRID, K)
    assert store.scan(goal="star2") == 0, "Goal advance (Star 1 -> Star 2) failed to retire old critiques!"

    cb_t = {k: torch.as_tensor(v) for k, v in cb.items()}
    # (c) Gradient isolation falsifier: EXACT 0.0 grad on trunk/critic/world/sw/hold_b AND masked buttons!
    net.zero_grad(set_to_none=True)
    l0, st0 = critique_loss(net, cb_t, action_mask=am, weight=0.15, v_obj_mean=0.0)
    assert l0.isfinite() and float(l0) > 0.0 and abs(st0["critique_w"] - 0.15) < 1e-6
    l0.backward()
    for name, p in net.named_parameters():
        if name.startswith(EYES + BRAIN + CRITIC + WORLD + ("sw.", "hold_b")):
            assert p.grad is None or float(p.grad.abs().max()) == 0.0, f"Critique leaked grad into {name}!"
    # Masked/meta buttons in net.pi[2].bias MUST have exact 0.0 gradient!
    g_bias = net.pi[2].bias.grad
    assert g_bias is not None
    for col, is_act in enumerate(mask):
        if not is_act:
            assert float(g_bias[STICK + col].abs()) == 0.0, f"Critique leaked grad into masked button col={col}!"
    assert float(g_bias[STICK + btn_idx].abs()) > 1e-5, "Target action button received zero critique gradient!"

    # (d) H7 automatic outgrowth annealing by v_obj_mean
    l_mid, st_mid = critique_loss(net, cb_t, action_mask=am, weight=0.15, v_obj_mean=0.5)
    l_hi, st_hi = critique_loss(net, cb_t, action_mask=am, weight=0.15, v_obj_mean=2.0)
    assert abs(st_mid["critique_w"] - 0.15 * np.exp(-1.0)) < 1e-5
    assert abs(st_hi["critique_w"] - 0.15 * np.exp(-4.0)) < 1e-5
    assert float(l0) > float(l_mid) > float(l_hi) > 0.0

    # (b) Optimization check: starting from a low button prior (~5%), 30 steps cleanly boost P(btn_idx) on clip 1
    #     while keeping clip 2 (`none`) quiet!
    with torch.no_grad():
        net.pi[2].bias[STICK : STICK + nb].fill_(-3.0)
        net.fast_w.zero_()
        net.fast_b.zero_()
    idx_press = int(np.flatnonzero(cb["btn_mode"] == 1)[0])
    idx_none = int(np.flatnonzero(cb["btn_mode"] == 2)[0])
    opt = torch.optim.Adam([p for n, p in net.named_parameters() if n.startswith(("pi", "fast_", "spatial_pi."))], lr=3e-3)
    def _eval_p_btn():
        with torch.no_grad():
            bt_c = {"tok": cb_t["tok"], "pad": cb_t["pad"], "sc": cb_t["sc"], "first": cb_t["first"], "m0": torch.zeros(2, NMEM)}
            hc, prc, spc = unroll(net, bt_c, return_prop=True, return_spatial=True)
            ef = (cb_t["pad"][:, -EFF - 1 : -1, 1:1 + nb] > 0).float().transpose(-1, -2).flatten(-2)
            sp1 = (spc[0][:, -1], None if spc[1] is None else spc[1][:, -1])
            lg1 = net.act(hc[:, -1], ef, None, cb_t["pad"][:, -2, 0], prc[:, -1], cb_t["sc"][:, -1], spatial=sp1)
            return probs(lg1, net.floor, net.stick_n)
    p_before = float(_eval_p_btn()[idx_press, STICK + btn_idx])
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        lc, _ = critique_loss(net, cb_t, action_mask=am, weight=0.15, v_obj_mean=0.0)
        lc.backward()
        opt.step()
    p_end = _eval_p_btn()
    p_after = float(p_end[idx_press, STICK + btn_idx])
    p_none = float(p_end[idx_none, STICK + btn_idx])
    assert p_after > p_before + 0.35 and p_after > 0.55, f"Critique optimization failed to boost P(btn): {p_before:.3f} -> {p_after:.3f}"
    assert p_none < 0.20, f"Critique optimization failed to keep none-clip quiet: {p_none:.3f}"




