import copy
import errno
import itertools
import json
import math
import multiprocessing
import os
import shutil
import re
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import stick_cell
from couch.agent.hud import Relabel, decode
from couch.agent.learn import GAMMA, Learner, advising, credit, met, nstep, reach, twohot
from couch.agent.novelty import Novelty, jpeg
from couch.agent.play import PIECE, Recorder
from couch.agent.policy import COUNTERS, Policy, counters
from couch.agent.replay import HOST, Replay, Tokens, move
from couch.agent.review import ASK, BODY, HEAD, NOTE, STICKS, Review, keyed, prompt, schema, stretches
from couch.agent.reward import Reward


def small(factors=(5, 2, 2), z=4):
    torch.manual_seed(0)
    return Policy(factors, grid=(2, 3), d=8, k=4, ch=8, emb=16, hid=16, z=z, width=32)


def test_sampling_matches_logp():
    net = small()
    lg, hd = torch.randn(1, 9) * 2, torch.randn(1, 3)
    prev = torch.tensor([[3, 1, 0]])
    gen = torch.Generator().manual_seed(1)
    a = net.sample(lg.expand(100000, -1), hd.expand(100000, -1), prev.expand(100000, -1), gen)
    for act in itertools.product(range(5), range(2), range(2)):
        emp = float((a == torch.tensor(act)).all(-1).float().mean())
        p = float(net.logp(lg, hd, torch.tensor([act]), prev).exp())
        assert abs(emp - p) < 4 * math.sqrt(p * (1 - p) / 100000) + 1e-3, (act, emp, p)


def test_candidates_mix_actor_and_fixed_prior_and_logp_is_exact():
    net = small()
    lg, hd, prev = torch.randn(3, 4, 9), torch.randn(3, 4, 3), torch.randint(0, 2, (3, 4, 3))
    E = lambda x: x.expand(7, *x.shape)
    cand = net.candidates(lg, hd, prev, 7)
    lp = net.logp(E(lg), E(hd), cand, E(prev))
    assert cand.shape == (7, 3, 4, 3) and all(torch.allclose(lp[k], net.logp(lg, hd, cand[k], prev)) for k in range(7))
    lg, hd, prev = torch.tensor([50.0, -50, -50, -50, -50, 0, 0, 0, 0]).expand(2000, 9), torch.full((2000, 3), -50.0), torch.full((2000, 3), 1)
    cand = net.candidates(lg, hd, prev, 2)
    assert float((cand[0, :, 0] == 0).float().mean()) > 0.95 and 0.85 < float((cand[1, :, 0] == 1).float().mean()) < 0.97 and 0.15 < float((net.candidates(lg, hd, prev, 2, fresh=True)[1, :, 0] == 1).float().mean()) < 0.28 and "prior" not in dict(net.named_parameters())


def test_support_bound():
    net = small()
    lg, hd = torch.tensor([[50.0, -50, -50, -50, -50, 50, -50, -50, 50]]), torch.tensor([[50.0, 50, 50]])
    prev = torch.tensor([[0, 0, 1]])
    worst = min(float(net.logp(lg, hd, torch.tensor([act]), prev)) for act in itertools.product(range(5), range(2), range(2)))
    assert worst >= 3 * math.log(0.02 * 0.004 / 5) - 1e-4
    total = sum(float(net.logp(lg, hd, torch.tensor([act]), prev).exp()) for act in itertools.product(range(5), range(2), range(2)))
    assert abs(total - 1) < 1e-5


def test_fresh_buttons_rarely_pressed_zero_critics_and_save_load(tmp_path):
    net = small((25, 2, 2))
    net.tokens.fit(torch.randn(500, 8))
    h = net.step(net.tokens.decode(net.tokens.encode(torch.randn(1, 6, 8))), torch.tensor([[12, 0, 0]]), counters([[-1, 0, 4, 8]]))
    c = net.ctx(torch.zeros(1, 4), torch.tensor([2]))
    with torch.no_grad():
        qs, keep = net.dist(*net.policy(h[0], c))
        q = net.value(net.q(h[0], torch.tensor([[3, 1, 0]]), c))
    assert 0.02 < float(qs[1][0, 1]) < 0.04 and abs(float(qs[0][0, 0]) - 1 / 25) < 1e-6 and 0.85 < float(keep[0, 0]) < 0.9
    assert float(q.abs().max()) < 1e-6
    net.save(tmp_path / "p.pt")
    back = Policy.load(tmp_path / "p.pt")
    assert bool(back.tokens.ready) and all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), back.state_dict().values()))


def test_first_resets_state():
    net = small()
    tok, prev, cnt = torch.randn(6, 2, 2, 3, 4), torch.zeros(6, 2, 3, dtype=torch.long), torch.zeros(6, 2, 2 * len(COUNTERS))
    first = torch.zeros(6, 2, dtype=torch.bool)
    first[3, 1] = True
    y, _ = net.features(tok, prev, cnt, None, first, [3])
    y2, _ = net.features(tok[3:, 1:], prev[3:, 1:], cnt[3:, 1:])
    assert torch.allclose(y[3:, 1:], y2, atol=1e-5)
    y3, _ = net.features(tok[:, :1], prev[:, :1], cnt[:, :1])
    assert torch.allclose(y[:, :1], y3, atol=1e-5)


def test_tokens_round_trip():
    torch.manual_seed(0)
    x = (torch.randn(6000, 6) * torch.tensor([9.0, 7, 5, 3, 2, 1])) @ torch.linalg.qr(torch.randn(32, 32))[0][:6] + 0.01 * torch.randn(6000, 32) + 5
    tk = Tokens(32, 6, (2, 3), need=3000, per=10 ** 6)
    patches = x.view(-1, 6, 32)
    assert not tk.offer(patches[:100]) and tk.offer(patches[100:600])
    q, y = tk.encode(patches), (patches - tk.mean) @ tk.proj
    inside = y.abs() < 4
    err = (tk.decode(q).view_as(y) - y).abs()
    assert q.dtype == torch.int8 and q.shape == (len(patches), 2, 3, 6) and tk.kept > 0.99
    assert float(err[inside].max()) <= 2 / 127 + 1e-5 and torch.allclose(y.flatten(0, 1).std(0), torch.ones(6), atol=0.05)


def filled(ticks=25, cap=10, n=2, boots=(), cmd=lambda t: -1):
    rp = Replay(n, cap, (5, 2), grid=(1, 1), k=2, d=4, hid=3)
    for t in range(ticks):
        rp.add(t, torch.zeros(n, 1, 1, 2, dtype=torch.int8), torch.full((n, 4), float(t)), torch.full((n, 2), t % 5), torch.zeros(n, 8), torch.full((n,), t in boots),
               torch.zeros(n), torch.full((n,), float(t)), torch.zeros(n, 3), torch.full((n,), cmd(t)), None)
    return rp


def test_replay_wraps_and_windows_stay_written():
    rp = filled()
    assert rp.bytes == 2 + 8 + 2 + 16 + 1 + 4 + 4 + 6 + 4 + 4 + 4 + 4 + 1 and rp.added() == 50
    assert sorted(rp.r_nov[:, 0].tolist()) == list(range(15, 25))
    assert rp.settle([(1, 20, 2.0)])[0] == 20
    torch.manual_seed(0)
    b = rp.sample(300, 4, 3, skip=1, later=(1, 5), hot=0.0, margin=0)
    t = b["r_nov"]
    assert bool((t[1:] - t[:-1] == 1).all()) and int(t[0].min()) == 16 and int(t[-1].max()) == 24
    assert torch.equal(b["pad0"][:, 0].long(), (t[0] - 1).long() % 5)
    tt, ok = t[0] + torch.arange(7)[:, None], b["ok"]
    assert torch.equal(ok, tt < 25) and torch.equal(b["cls"][..., 0][ok], tt[ok].half())
    hot = rp.sample(300, 4, 3, skip=1, later=(1, 5), hot=1.0, margin=0)
    assert bool((hot["r_task"][2:] == 2.0).any(0).all())
    assert rp.sample(1, 10, 0, margin=0) is None and rp.sample(1, 4, 0, margin=6) is None
    assert int(filled(ticks=60, cap=50).sample(300, 4, 0, later=(1, 5), margin=32)["r_nov"][0].min()) == 10 + 1 + 32


def test_hindsight_goal_stays_in_life_and_ahead_masked_at_boots():
    rp = filled(ticks=40, cap=40, n=1, boots=(20,))
    torch.manual_seed(0)
    b = rp.sample(500, 6, 4, skip=2, later=(1, 30), hot=0.0, margin=0)
    s0, goal = b["r_nov"][0], b["goal"][:, 0]
    assert bool(((goal > s0 + 2) | (goal == s0 + 2)).all()) and bool(((s0 + 2 >= 20) | (goal < 20)).all()) and bool((goal <= 39).all())
    assert torch.equal(b["hind"], goal > s0 + 2) and not bool(b["hind"][s0 + 2 == 19].any()) and bool((s0 + 2 == 19).any())
    first, ok = b["first"], b["ok"]
    assert b["cuts"] == first.any(-1).nonzero().flatten().tolist() and len(b["cuts"]) > 0
    m = reach(first, ok, 0, torch.arange(1, 10)[:, None].expand(9, 500), torch.arange(500))
    tick = s0 + torch.arange(1, 10)[:, None]
    assert torch.equal(m, ((tick < 20) | (s0 >= 20)) & (tick < 40))


def test_credit_spreads_each_intervals_value_over_its_ticks_ignores_the_first_skips_overwritten_ticks_a_later_review_replaces_it_and_sample_returns_it():
    rp = filled()
    assert rp.credit(1, [12, 16, 20, 24], [5.0, 0.8, -0.4, 0.2]) == 10 and rp.credit(0, [16, 18], [5.0, 0.4]) == 2 and rp.credit(1, [18, 20], [9.0, 0.6]) == 2 and rp.credit(1, [18, 22], [9.0, 2.0], over=False) == 4
    want = torch.tensor([[0, 0, 0.2, 0.2, 0, 0, 0, 0, 0, 0], [0.2, 0.2, -0.1, -0.1, 0.3, 0.3, 0.05, 0.05, 0.05, 0.05]]).T
    assert torch.allclose(rp.r_rev[torch.arange(15, 25) % 10], want)
    rp.r_nov[:, 1] += 100
    torch.manual_seed(0)
    b = rp.sample(300, 4, 3, skip=1, later=(1, 5), hot=0.0, margin=0)
    t, e = b["r_nov"].long() % 100, (b["r_nov"] >= 100).long()
    assert bool(e.any()) and not bool(e.all()) and torch.allclose(b["r_rev"], want[t - 15, e])
    rp.add(25, *(getattr(rp, f)[0] for f in rp.fields), None)
    assert float(rp.r_rev[5].abs().sum()) == 0


def test_hot_sampling_draws_star_ticks_and_credited_ticks_in_equal_shares():
    rp = filled()
    assert rp.settle([(1, 20, 2.0)])[0] == 20
    rp.credit(0, [17, 18], [0.0, 0.5])
    torch.manual_seed(0)
    b = rp.sample(300, 4, 3, skip=1, later=(1, 5), hot=1.0, margin=0)
    star, rev = (b["r_task"][2:] != 0).any(0), (b["r_rev"][2:] != 0).any(0)
    assert bool((star ^ rev).all()) and 0.4 < float(star.float().mean()) < 0.6
    assert rp.settle([(1, 20, -2.0)])[0] == 20
    assert bool((rp.sample(300, 4, 3, skip=1, later=(1, 5), hot=1.0, margin=0)["r_rev"][2:] != 0).any(0).all())


def test_nstep_cuts_at_wipes_and_arrival():
    g = torch.Generator().manual_seed(0)
    T, n = 6, 4
    r, stop, v = torch.randn(T + n - 1, 2, 3, generator=g), torch.rand(T + n - 1, 2, 3, generator=g) < 0.25, torch.randn(T, 2, 3, generator=g)
    gamma = torch.tensor([0.9997, 0.9995, 0.99])
    out = nstep(r, stop, v, gamma, n)
    for t, b, s in itertools.product(range(T), range(2), range(3)):
        acc, live = 0.0, 1.0
        for j in range(n):
            acc += live * float(gamma[s]) ** j * float(r[t + j, b, s])
            live *= 0.0 if stop[t + j, b, s] else 1.0
        assert abs(float(out[t, b, s]) - (acc + live * float(gamma[s]) ** n * float(v[t, b, s]))) < 1e-5
    stop[:] = False
    stop[0, 0, 1] = True
    assert float(nstep(r, stop, v, gamma, n)[0, 0, 1]) == pytest.approx(float(r[0, 0, 1]))


def test_goal_stream_boot_before_arrival_is_worse_than_any_arrival():

    gamma, n = torch.tensor(GAMMA), 10
    step, fail = -0.01, -0.01 / (1 - GAMMA[1])
    r, stop, v = torch.full((n, 2, 4), step), torch.zeros(n, 2, 4, dtype=torch.bool), torch.zeros(1, 2, 4)
    r[0, 0, 1], stop[0, 0, 1], stop[n - 1, 1, 1] = fail, True, True
    out = nstep(r, stop, v, gamma, n)[0, :, 1]
    assert float(out[0]) == pytest.approx(fail) and float(out[0]) < float(out[1]) < 0


def test_twohot_round_trips_in_value_space_and_uniform_logits_decode_to_exactly_zero():
    net, x = small(), torch.tensor([-20.0, -3.5, -0.013, 0.0, 0.004, 1.0, 7.3, 20.0, 500.0, 8000.0])
    t = twohot(x, net.bins)
    assert torch.allclose(t.sum(-1), torch.ones(10)) and int((t > 0).sum(-1).max()) <= 2 and float(net.bins[-1]) == pytest.approx(math.expm1(9))
    assert torch.allclose(net.value(t.log()), x, rtol=1e-5, atol=1e-4) and float(twohot(torch.tensor([1e10]), net.bins)[0, -1]) == 1.0
    assert float(net.value(torch.zeros(3, len(net.bins))).abs().max()) == 0


def test_a_tenth_chance_of_20_decodes_to_2_and_outranks_a_certain_1():
    net = small()
    t = twohot(torch.tensor([20.0, 0.0, 1.0]), net.bins)
    v = net.value(torch.stack([0.1 * t[0] + 0.9 * t[1], t[2]]).log())
    assert float(v[0]) == pytest.approx(2.0, rel=1e-5) and float(v[1]) == pytest.approx(1.0, rel=1e-5) and float(v[0]) > float(v[1])


def tiny(n=1, **kw):
    return Novelty(n, d=8, z=4, tau=0.3, beta=1.0, window=3, ring=64, pairs=512, cap=64, device="cpu", **kw)


def test_novelty_warms_then_pays_once_per_cell_per_episode_with_count_decay():
    torch.manual_seed(0)
    nv, no, yes = tiny(warm=300), np.zeros(1, bool), np.ones(1, bool)
    walk = torch.randn(300, 1, 8)
    assert all(float(nv(walk[k], no, no)[0]) == 0 for k in range(299)) and nv.loss is None
    nv(walk[299], no, no)
    assert nv.loss is not None and nv.kept > 256 and nv.frozen is not nv.phi
    x = torch.randn(1, 8) * 10
    pays = [float(nv(x, no, no)[0]) for _ in range(3)]
    assert pays[0] > 0 and pays[1] == pays[2] == 0
    assert float(nv(x, yes, yes)[0]) == 0
    nv.seen[:] = False
    assert float(nv(x, no, no)[0]) == pytest.approx(1 / math.sqrt(3), rel=1e-4)


def test_recluster_merges_counts_and_seen():
    torch.manual_seed(0)
    nv = tiny(n=2, warm=10 ** 9)
    base = torch.randn(6, 8)
    nv.protos[:6] = torch.cat([base[:3], base[:3] + 1e-3]).half()
    nv.count[:6] = torch.tensor([1.0, 2, 3, 4, 5, 6])
    nv.seen[0, 3], nv.seen[1, 1], nv.size = True, True, 6
    nv.recluster()
    assert nv.size == 3 and nv.merged == 3 and torch.allclose(nv.count[:3], torch.tensor([5.0, 7, 9])) and float(nv.count[3:6].abs().max()) == 0
    assert bool(nv.seen[0, 0]) and bool(nv.seen[1, 1]) and int(nv.seen.sum()) == 2
    z = nv.zp[:3]
    assert float((z @ z.T).fill_diagonal_(-1).max()) < 1 - nv.tau


def test_pick_skips_the_own_cell_and_follows_count_decay():
    torch.manual_seed(0)
    nv = tiny(n=2, warm=10 ** 9)
    assert bool((nv.pick(torch.eye(4)[[0]], k=4) == -1).all())
    nv.size, nv.count[:4] = 4, 0
    nv.zp[:4] = torch.eye(4)
    nv.count[2] = 99
    picks = nv.pick(torch.eye(4)[[0]].expand(3000, 4), k=4)
    share = torch.bincount(picks, minlength=4).float() / 3000
    assert share[0] == 0 and abs(float(share[2] / share[1]) - 0.1) < 0.05 and abs(float(share[3] / share[1]) - 1) < 0.15


def test_reservoir_pairs_stay_inside_episodes():
    torch.manual_seed(0)
    nv = tiny(warm=10 ** 9)
    for k in range(200):
        nv(torch.full((1, 8), float(k)), np.zeros(1, bool), np.array([k % 10 == 0]))
    m = min(nv.kept, nv.M)
    a, b = nv.pa[:m, 0].float(), nv.pb[:m, 0].float()
    assert m > 100 and bool(((b - a >= 1) & (b - a <= 3) & (a // 10 == b // 10)).all())


def test_novelty_shuffle_routes_another_envs_pay():
    torch.manual_seed(0)
    a = tiny(n=2, warm=300)
    torch.manual_seed(0)
    b = tiny(n=2, warm=300, shuffle=True)
    walk = torch.randn(300, 2, 8)
    for k in range(300):
        a(walk[k], np.zeros(2, bool), np.zeros(2, bool))
        b(walk[k], np.zeros(2, bool), np.zeros(2, bool))
    x = torch.randn(2, 8) * 10
    assert torch.allclose(a(x, np.zeros(2, bool), np.zeros(2, bool)).flip(0), b(x, np.zeros(2, bool), np.zeros(2, bool)))


def test_temporal_embedding_learns_neighbours():
    torch.manual_seed(0)
    nv = Novelty(4, d=16, z=8, window=5, ring=400, pairs=4000, warm=10 ** 9, device="cpu")
    places = torch.randn(40, 16)
    for k in range(400):
        nv(places[(k // 10) % 40].expand(4, -1) + 0.3 * torch.randn(4, 16), np.zeros(4, bool), np.zeros(4, bool))
    nv.fit(300, batch=64)
    z, z2 = nv.embed(places + 0.3 * torch.randn(40, 16)), nv.embed(places + 0.3 * torch.randn(40, 16))
    assert float((z * z2).sum(1).mean()) > float((z @ z2.T).fill_diagonal_(0).sum() / (40 * 39)) + 0.3


def test_a_resumed_novelty_archive_keeps_cells_counts_pairs_and_its_refit_clock():
    torch.manual_seed(0)
    nv, no = tiny(warm=300, every=500), np.zeros(1, bool)
    walk = torch.randn(700, 1, 8) + 1
    for k in range(400):
        nv(walk[k], no, np.array([k % 50 == 0]))
    back = tiny(warm=300, every=500)
    back.load(nv.state())
    m = min(nv.kept, nv.M)
    assert nv.loss is not None and nv.size > 1 and back.size == nv.size and torch.equal(back.count[:back.size], nv.count[:nv.size]) and torch.equal(back.protos[:back.size], nv.protos[:nv.size])
    assert (back.kept, back.t, back.next) == (nv.kept, nv.t, nv.next) and torch.equal(back.pa[:m], nv.pa[:m]) and torch.equal(back.pb[:m], nv.pb[:m])
    assert back.opt.state_dict()["state"][0]["step"] == nv.opt.state_dict()["state"][0]["step"]
    for k in range(400, 700):
        back(walk[k], no, np.array([k % 50 == 0]))
    assert back.next == nv.next == 800 and back.kept > nv.kept and bool((back.pa[:min(back.kept, back.M)].float().abs().sum(-1) > 0).all())


def star(net, ticks, tasks, replay=None, shuffle=False, pick=0, commit=1, edge=4, n=8, arms=4, depth=2, limit=(24, 24), seed=0):
    g, size = torch.Generator().manual_seed(1), 1 + arms * depth
    views, cls = torch.randn(size, 6, 16, generator=g), torch.linalg.qr(torch.randn(16, 16, generator=g))[0][:size].contiguous()
    gen, task, still = torch.Generator().manual_seed(seed), torch.arange(n) < tasks, torch.tensor([2, 0])
    pos, left, goal, shown, run, held = (torch.zeros(n, dtype=torch.long) for _ in range(6))
    h, prev, boot = torch.zeros(1, n, net.cfg["hid"]), still.repeat(n, 1), torch.ones(n, dtype=torch.bool)
    wins, arrivals, starts = 0, 0, torch.zeros(2)
    for t in range(ticks):
        goal = torch.where(boot, 1 + torch.randint(size - 1, (n,), generator=gen), goal)
        shown = torch.where(boot, 1 + (goal + torch.randint(size - 2, (n,), generator=gen)) % (size - 1) if shuffle else goal, shown)
        pos, left, starts = torch.where(boot, 0, pos), torch.where(boot, torch.where(task, *limit), left), starts + torch.stack([(boot & task).sum(), (boot & ~task).sum()])
        h, prev = h * ~boot[None, :, None], torch.where(boot[:, None], still, prev)
        r, hit = (task & (pos == depth)).float(), ~task & (pos == goal)
        wins, arrivals = wins + int(r.sum()), arrivals + int(hit.sum())
        patches = views[pos] + 0.05 * torch.randn(n, 6, 16, generator=gen)
        if not bool(net.tokens.ready):
            net.tokens.offer(patches)
        tok, mode = net.tokens.encode(patches), torch.where(task, 0, 1)
        h2 = net.step(net.tokens.decode(tok), prev, torch.zeros(n, 8), h)
        due = (held <= 0) | boot
        act = torch.where(due[:, None], net.act(h2[0], net.ctx(cls[shown] * ~task[:, None], mode), mode, prev, gen, pick), prev)
        held = torch.where(due, commit, held) - 1
        if replay is not None:
            replay.add(t, tok, cls[pos], act, torch.zeros(n, 8), boot, r, torch.zeros(n), h[0], torch.full((n,), -1), None)
        k = act[:, 0]
        run = torch.where(k == prev[:, 0], run + 1, 1)
        h, prev, go = h2, act, run >= edge
        arm, a, d = k - (k > 2).long(), (pos - 1).clamp(min=0) // depth, (pos - 1).clamp(min=0) % depth + 1
        d = torch.where(pos == 0, (k != 2).long(), torch.where(k == 2, d, torch.where(arm == a, (d + 1).clamp(max=depth), d - 1)))
        pos, run = torch.where(go, torch.where(d == 0, 0, 1 + torch.where(pos == 0, arm, a) * depth + d - 1), pos), torch.where(go, 0, run)
        left -= 1
        boot = (left == 0) | (r > 0) | hit
    return wins / max(float(starts[0]), 1), arrivals / max(float(starts[1]), 1)


KW = {"device": "cpu", "B": 16, "burn": 4, "train": 12, "n": 5, "K": 8, "near": 3, "far": (6, 10), "later": (2, 20), "commit": 4, "lr": 1e-3, "warm": 400}


def toy(seed=0, goals=False):
    torch.manual_seed(seed)
    net = Policy((5, 2), grid=(2, 3), d=16, k=4, ch=8, emb=32, hid=32, z=16, width=64)
    net.tokens.need = 400
    rp = Replay(8, 4000, (5, 2), grid=(2, 3), k=4, d=16, hid=32)
    learner = Learner(net, rp, seed=seed, goals=goals, **KW)
    learner.bank = (nn.Identity(), torch.linalg.qr(torch.randn(16, 16, generator=torch.Generator().manual_seed(1)))[0][:9], 0.3)
    return net, rp, learner


def trained(tasks, ticks, updates, seed=0, goals=False):
    net, rp, learner = toy(seed, goals)
    behaviour = copy.deepcopy(net)
    fresh = star(behaviour, ticks, tasks, rp, seed=seed)
    net.tokens.load_state_dict(behaviour.tokens.state_dict())
    for _ in range(updates):
        learner.update()
    return net, fresh


def test_toy_learner_climbs_the_task_stream():
    net, fresh = trained(8, 1500, 250)
    task = star(net, 300, 8, seed=2)[0]
    assert task >= max(0.6, fresh[0] + 0.3)


def test_toy_learner_follows_true_goals_twice_as_often_as_shuffled():
    net, fresh = trained(0, 2500, 1200, goals=True)
    goal, shuffled = star(net, 600, 0, pick=8, commit=4, seed=2)[1], star(net, 600, 0, shuffle=True, pick=8, commit=4, seed=2)[1]
    assert goal >= 2 * shuffled and goal >= fresh[1] + 0.3


def blank(learner, rp):
    b = rp.sample(learner.B, learner.L, learner.ahead, learner.burn, learner.later)
    for k in ("r_task", "r_nov", "first"):
        b[k].zero_()
    return b | {"cuts": []}


def credited(spikes, at, boot=None, lost=None):
    net, rp, learner = toy()
    star(copy.deepcopy(net), 500, 8, rp)
    b = blank(learner, rp)
    b["r_task"][at] = torch.tensor(spikes)
    if lost is not None:
        b["r_rev"][lost], learner.updates = -1.0, 1000
    if boot is not None:
        b["first"][boot], b["cuts"] = True, [boot]
    x = torch.full((learner.train, 2 * learner.B), -1.0, requires_grad=True)
    net.logps = lambda *a: x[..., None]
    loss, stats = learner.losses(b)
    loss.backward()
    return -x.grad[:, :learner.B] * x.numel(), learner, stats


def test_a_pad_is_credited_against_the_value_of_the_belief_that_chose_it_not_the_next_one_which_already_holds_it():
    g = 0.99
    for a in (1.0, 0.0):
        A = credit(torch.tensor([0.0, a, 0.0, 0.0])[:, None], torch.zeros(4, 1, dtype=torch.bool), torch.tensor([g * 0.5, a, 0.0, 0.0, 0.0])[:, None], g, 2)
        assert abs(float(A[0]) - g * (a - 0.5)) < 1e-6


def test_the_pad_logged_at_row_t_is_credited_from_the_td_error_of_its_own_row_onward():
    w, learner, _ = credited([1.0] * 16, 12)
    bu = learner.burn
    t = 12 - 1 - bu
    assert bool((w.argmax(0) == t).all()) and bool((w[:t + 1].diff(dim=0) > 0).all()) and 1.5 < float(w[t, 0]) < 20
    assert torch.allclose(w[t + 1:], torch.ones_like(w[t + 1:]), atol=1e-4) and torch.allclose(w, w[:, :1].expand_as(w))


def test_actor_weights_rise_with_the_advantage_and_are_capped_at_20():
    w, learner, _ = credited([-1.0] + [float(k) for k in range(14)] + [1000.0], 12)
    bu = learner.burn
    assert bool((w[12 - 1 - bu].diff() > 0).all()) and float(w[12 - 1 - bu, 0]) < 1 and float(w.max()) == 20 and float(w[12 - 1 - bu, -1]) == 20


def test_a_tick_system_2_judged_a_loss_pushes_the_pad_two_rows_before_it_down_by_its_loss_in_sigma_units_capped_at_3_and_no_other():
    w, learner, stats = credited([0.0] * 16, 12, lost=14)
    t, p = 14 - 2 - learner.burn, math.exp(-1)
    assert float(stats["lost"]) > 0 and bool((w[t] < 0).all()) and bool((w[:t] > 0).all()) and bool((w[t + 1:] > 0).all())
    assert abs(float(w[t - 1, 0] - w[t, 0]) - 3 * p / (1 - p)) < 0.25 and torch.allclose(w[t], w[t, :1].expand_as(w[t]))


def test_the_two_pads_the_pipeline_discards_before_a_new_game_get_no_actor_weight_and_the_new_games_first_pad_owns_its_td_error():
    w, learner, _ = credited([1000.0] * 16, 16, boot=15)
    t = 15 - learner.burn
    assert bool((w[t - 2:t] == 0).all()) and float(w[0, 0]) > 0 and torch.allclose(torch.cat([w[:t - 2], w[t + 1:]]), torch.full((len(w) - 3, 16), float(w[0, 0])), rtol=1e-4)
    assert bool((w[t] > w[0, 0]).all())


def test_every_stream_scores_a_held_pad_by_its_c_step_return_bootstrapped_with_the_picked_candidate_and_unheld_rows_are_masked(monkeypatch):
    import couch.agent.learn as learn

    net, rp, learner = toy()
    star(copy.deepcopy(net), 500, 8, rp)
    B, bu, tr, C, L, hid = learner.B, learner.burn, learner.train, learner.commit, learner.L, net.cfg["hid"]
    b = blank(learner, rp)
    b["pad"][:] = torch.tensor([2, 0], dtype=torch.int8)
    b["pad"][9:, :2] = torch.tensor([3, 0], dtype=torch.int8)
    b["first"][9, 1], b["cuts"] = True, [9]
    b["r_task"][[6, 8, 10, 12]] = torch.tensor([1.0, -0.5, 2.0, 0.25])[:, None]
    one = torch.tensor([[0.1, -1.0, 6.0, 0.6], [0.5, -0.2, 0.1, -0.3], [0.2, -0.8, 0.2, 0.5], [0.9, -0.9, 0.3, -0.1], [1.0, -0.5, 0.4, 0.8]])
    two = one.clone()
    two[:, 0] = torch.tensor([0.2, 0.4, 0.3, 0.7, 0.2])
    learner.target = [lambda x, tab=tab: twohot(tab[x[..., hid:hid + 5].argmax(-1)], net.bins).log().flatten(-2) for tab in (one, two)]
    cand = torch.tensor([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [0, 1], [1, 1], [2, 1]])
    net.candidates = lambda lg, hd, prev, k, gen=None, fresh=False: cand[:, None, None].expand(k, *prev.shape[:-1], 2)
    goal = torch.arange(2 * B) >= B
    learner.context = lambda b: (torch.zeros(2 * B, net.z), goal.long(), torch.zeros(L, 2 * B, dtype=torch.bool), torch.zeros(B, dtype=torch.long), torch.zeros(2 * B, net.text), torch.zeros(B, dtype=torch.bool))
    q, leaf, seen = net.q, [], []
    net.q = lambda h, a, c, critics=None: q(h, a, c, critics) if critics is not None else leaf.append(torch.zeros(*a.shape[:-1], 2, 4, len(net.bins), requires_grad=True)) or leaf[0]
    monkeypatch.setattr(learn, "twohot", lambda x, bins: seen.append(x) or twohot(x, bins))
    loss, _ = learner.losses(b)
    loss.backward()
    G, fit = seen[0], leaf[0].grad.abs().sum((-3, -1)) > 0
    for t, e in itertools.product(range(tr), range(2 * B)):
        acc, live = 0.0, True
        for j in range(C):
            acc += live * GAMMA[0] ** j * float(b["r_task"][bu + 1 + t + j, e % B])
            live = live and not bool(b["first"][bu + 1 + t + j, e % B])
        assert float(G[t, e, 0]) == pytest.approx(acc + live * GAMMA[0] ** C * (0.4 if e >= B else 0.7), abs=1e-4)
        assert float(G[t, e, 2]) == pytest.approx(live * GAMMA[2] ** C * (0.1 if e >= B else 0.3), abs=1e-4)
        assert float(G[t, e, 3]) == pytest.approx(live * GAMMA[3] ** C * (-0.3 if e >= B else -0.1), abs=1e-4)
    want = torch.ones(tr, 2 * B, 4, dtype=torch.bool)
    want[2:5, [0, B]] = False
    want[:, :B, 1] = False
    assert torch.equal(fit, want) and float(net.pay[0]) > 1e-7 and float(net.pay[1]) > 1e-7 and float(net.pay[2]) == float(net.pay[3]) == 0


def test_the_task_return_runs_through_a_death_and_stops_at_a_process_start(monkeypatch):
    import couch.agent.learn as learn

    net, rp, learner = toy()
    star(copy.deepcopy(net), 500, 8, rp)
    b, fake, seen = blank(learner, rp), Fake(1), []
    rw = Reward(1, fake, {"stars": "objective"}, sure=3, agree=1)
    for t in range(learner.L):
        fake.v["lives"][:], fake.v["stars"][:] = 4 - (t >= 8), int(t >= 9)
        r, _, died = rw(None, np.array([t == 0]))
        assert bool(died[0]) == (t == 8) and float(r[0]) == (t == 11)
        b["r_task"][t, :2], b["first"][t, :2] = float(r[0]), t == 0
    b["first"][10, 1], b["cuts"] = True, [0, 10]
    learner.target = [lambda x: x.new_zeros(*x.shape[:-1], 4 * len(net.bins))] * 2
    monkeypatch.setattr(learn, "twohot", lambda x, bins: seen.append(x) or twohot(x, bins))
    learner.losses(b)
    t = 8 - learner.burn - 1
    assert float(seen[0][t, 0, 0]) == pytest.approx(GAMMA[0] ** 3, abs=1e-4) and float(seen[0][t, 1, 0]) == 0


def test_soft_is_one_distribution_per_factor_and_mimic_of_a_one_hot_target_is_minus_logp():
    net, g = small(), torch.Generator().manual_seed(0)
    soft = net.soft(net.advice(torch.randn(6, 8, generator=g)))
    assert [tuple(s.shape) for s in soft] == [(6, 5), (6, 2), (6, 2)] and all(torch.allclose(s.sum(-1), torch.ones(6)) and bool((s > 0).all()) for s in soft)
    lg, hd, act, prev = torch.randn(6, 9, generator=g), torch.randn(6, 3, generator=g), torch.randint(0, 2, (6, 3), generator=g), torch.randint(0, 2, (6, 3), generator=g)
    assert torch.allclose(net.mimic(lg, hd, prev, [F.one_hot(act[:, j], k).float() for j, k in enumerate(net.factors)]), -net.logp(lg, hd, act, prev))


def advised():
    net, rp, learner = toy()
    star(copy.deepcopy(net), 500, 8, rp)
    learner.review, learner.need = Review(None, "", 1, ("A",), d=16), 40
    learner.review.store(1, torch.randn(40, 16), list(range(40)), [0] * 40, [[3, 1]] * 40)
    return net, rp, learner


def test_the_advice_term_is_zero_before_need_labels_reaches_only_the_explore_rows_and_leaves_the_belief_alone():
    net, rp, learner = advised()
    B, L, outs = learner.B, learner.L, []
    mode = torch.cat([torch.zeros(B, dtype=torch.long), 1 + torch.arange(B) % 2])
    learner.context = lambda b: (torch.zeros(2 * B, net.z), mode, torch.zeros(L, 2 * B, dtype=torch.bool), torch.full((B,), 2), torch.zeros(2 * B, net.text), torch.zeros(B, dtype=torch.bool))
    b = rp.sample(B, L, learner.ahead, learner.burn, learner.later)
    assert learner.losses(b)[1]["advice"].item() == 0

    def spy(h, c):
        lg, hd = Policy.policy(net, h, c)
        if lg.requires_grad:
            lg.retain_grad()
            outs.append((c, lg))
        return lg, hd

    net.policy, learner.told_labels = spy, 40
    with torch.no_grad():
        net.actor[-1].weight.normal_(0, 0.1)
    stats = learner.losses(b)[1]
    net.zero_grad()
    stats["advice"].backward()
    got = torch.cat([c[lg.grad.abs().sum((0, 2)) > 0, net.z:net.z + 3].argmax(-1) for c, lg in outs if lg.grad is not None])
    assert stats["advice"].item() > 0 and got.tolist() == [2] * (B // 2) and net.gru.weight_hh_l0.grad is None and net.eye[0].weight.grad is None and float(net.actor[0].weight.grad.abs().sum()) > 0


def test_two_hundred_updates_raise_the_explore_actors_probability_of_the_advice_heads_pad():
    probs = []
    for weight in (1.0, 0.0):
        net, rp, learner = advised()
        learner.advice, learner.snap = weight, 0.0
        for _ in range(200):
            learner.update()
        torch.manual_seed(5)
        b = rp.sample(learner.B, learner.L, learner.ahead, learner.burn, learner.later)
        with torch.no_grad():
            u, head = learner.unroll(b), net.soft(learner.told(b["cls"].float()))
            lg, hd = net.policy(u[5], net.ctx(torch.zeros(learner.B, net.z), torch.full((learner.B,), 2)))
            probs.append(float(net.logp(lg, hd, torch.tensor([3, 1]).expand(*lg.shape[:2], 2), u[3][learner.burn:learner.burn + learner.train]).exp().mean()))
        assert bool((head[0].argmax(-1) == 3).all()) and bool((head[1][..., 1] > 0.5).all()) and learner.told_labels == 40
    assert probs[0] > max(0.05, 20 * probs[1])


def test_the_progress_streams_reward_is_the_rings_credit_and_rev_share_is_positive_only_when_credit_exists(monkeypatch):
    import couch.agent.learn as learn

    net, rp, learner = toy()
    star(copy.deepcopy(net), 500, 8, rp)
    P, seen = slice(learner.burn + 1, learner.L), []
    monkeypatch.setattr(learn, "nstep", lambda r, *a: seen.append(r) or nstep(r, *a))
    s = learner.losses(rp.sample(learner.B, learner.L, learner.ahead, learner.burn, learner.later))[1]
    assert float(s["rev_share"]) == 0 and not seen[-1][..., 3].any()
    for e in range(8):
        rp.credit(e, [0, 250, 499], [0.0, 0.5, -0.3])
    b = rp.sample(learner.B, learner.L, learner.ahead, learner.burn, learner.later)
    s = learner.losses(b)[1]
    assert bool(b["r_rev"][P].all()) and torch.equal(seen[-1][..., 3], torch.cat([b["r_rev"][P]] * 2, 1)) and float(s["rev_share"]) > 0


def test_two_hundred_updates_raise_the_explore_actors_probability_of_a_pad_sequence_that_precedes_credit():
    logp = []
    for paid in (True, False):
        net, rp, learner = toy()
        star(copy.deepcopy(net), 500, 8, rp)
        s = torch.arange(40, 490, 25)
        for k in range(4):
            rp.pad[s + k] = torch.tensor([3, 1], dtype=torch.int8)
        for e in range(8 * paid):
            rp.credit(e, [x for t in s.tolist() for x in (t + 1, t + 5)], [0.0, 0.5] * len(s))
        for _ in range(200):
            learner.update()
        torch.manual_seed(5)
        b = rp.sample(64, learner.L, learner.ahead, learner.burn, learner.later, hot=0.0)
        with torch.no_grad():
            u, T = learner.unroll(b), slice(learner.burn, learner.burn + learner.train)
            lg, hd = net.policy(u[5], net.ctx(torch.zeros(64, net.z), torch.full((64,), 2)))
            on = (u[2][T] == torch.tensor([3, 1])).all(-1)
            logp.append(float(net.logp(lg, hd, u[2][T], u[3][T])[on].mean()))
    assert 4 * (logp[0] - logp[1]) > math.log(10)


def test_exploit_plays_stars_explore_plays_stars_novelty_and_progress_and_an_unpaid_stream_contributes_exactly_zero():
    net = small()
    net.pay.copy_(torch.tensor([1e-3, 0.0, 1.0, 1.0]))
    net.sigma.copy_(torch.tensor([0.5, 2.0, 0.25, 4.0]))
    g = torch.Generator().manual_seed(0)
    adv, mode = torch.randn(6, 5, 4, generator=g), torch.tensor([0, 1, 2, 0, 2])
    out, z = net.combine(adv, mode), adv / net.sigma
    want = (z * torch.tensor([[1.0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0.3, 1], [1, 0, 0, 0], [1, 0, 0.3, 1]])).sum(-1)
    other = adv + 1e4 * torch.randn(6, 5, 4, generator=g) * torch.tensor([[0.0, 1, 1, 1], [1, 1, 1, 1], [0, 1, 0, 0], [0, 1, 1, 1], [0, 1, 0, 0]])
    assert torch.allclose(out, want) and torch.allclose(net.combine(other, mode), out)
    net.pay[3] = 0
    assert torch.allclose(net.combine(adv, mode)[:, 2], z[:, 2, 0] + 0.3 * z[:, 2, 2])


def test_a_resumed_learner_makes_the_same_next_update_as_an_uninterrupted_one():
    net, rp, learner = toy()
    star(copy.deepcopy(net), 500, 8, rp)
    for _ in range(3):
        learner.update()
    twin = copy.deepcopy(net)
    back = Learner(twin, rp, seed=7, **KW)
    back.bank = learner.bank
    back.load(learner.state())
    b = rp.sample(learner.B, learner.L, learner.ahead, learner.burn, learner.later)
    one, two = learner.update(b), back.update(b)
    assert all(torch.equal(one[k], two[k]) for k in one) and all(torch.equal(p, q) for p, q in zip(net.state_dict().values(), twin.state_dict().values()))
    assert (back.updates, back.trained) == (learner.updates, learner.trained) and torch.equal(back.var, learner.var)
    assert {"dormant_actor", "dormant_critic", "gru_saturated", "belief_srank", "ln_eye", "ln_critic", "w_actor", "w_critic", "w_gru"} <= set(learner.stats())


def test_a_learner_that_fails_to_start_raises_its_error_from_stats():
    _, _, learner = toy()
    learner.dev = torch.device("cuda")
    with pytest.raises(ValueError, match="specified index"):
        learner.run()
    with pytest.raises(ValueError, match="specified index"):
        learner.stats()


class Fake:
    def __init__(self, n):
        self.v = {"coins": np.full(n, -1), "stars": np.full(n, -1), "lives": np.full(n, 4), "health": np.full(n, 8), "black": np.zeros(n, bool)}

    def __call__(self, frames):
        return {k: v.copy() for k, v in self.v.items()}


def run(rw, fake, stars, ticks, boot=False):
    total = 0.0
    for t in range(ticks):
        fake.v["stars"][:] = stars
        total += float(rw(None, np.array([boot and t == 0]))[0][0])
    return total


def test_the_ledger_takes_its_first_reading_as_the_baseline_pays_signed_changes_and_is_used_after_a_restart(tmp_path):
    fake = Fake(1)
    rw = Reward(1, fake, {"stars": "objective", "coins": "progress"}, tmp_path / "l.json")
    assert run(rw, fake, 0, 40) == 0 and rw.L[0] == 0
    assert run(rw, fake, 1, 40) == pytest.approx(1.0)
    assert [run(rw, fake, s, 40) for s in (0, 1)] == pytest.approx([-1.0, 1.0])
    assert run(rw, fake, 40, 20) == 0 and run(rw, fake, 1, 40, boot=True) == 0 and (rw.gained, rw.refunded) == (2, 1)
    rw.save()
    back = Reward(1, fake, {"stars": "objective"}, tmp_path / "l.json")
    assert back.L[0] == 1 and run(back, fake, 1, 40, boot=True) == 0 and run(back, fake, 2, 40) == pytest.approx(1.0)
    assert Reward(2, Fake(2), {"stars": "objective"}, tmp_path / "l.json").L.tolist() == [-1, -1]
    fresh = Reward(1, fake, {"stars": "objective"})
    assert run(fresh, fake, 7, 40, boot=True) == 0 and fresh.L[0] == 7


def test_death_is_a_lives_drop_of_one_outside_boots():
    fake = Fake(1)
    rw = Reward(1, fake, {"stars": "objective"})

    def go(lives, ticks, boot=False, black=False):
        fake.v["lives"][:], fake.v["black"][:] = lives, black
        return sum(bool(rw(None, np.array([boot and t == 0]))[2][0]) for t in range(ticks))

    assert go(4, 10) == 0 and go(3, 10) == 1 and go(3, 10) == 0
    assert go(3, 5, black=True) == 0 and go(2, 10) == 1
    assert go(1, 10, boot=True) == 0 and go(3, 10) == 0 and go(1, 10) == 0


class Teacher:
    def __init__(self, *reads, hold=()):
        self.reads, self.hold, self.asked, self.held = list(reads), hold, [], []

    def ask(self, text, frames, key=None):
        f, reads = Future(), self.reads.pop(0)
        answer = None if reads is None else [{"frame": j + 1, "stars": s} for j, s in enumerate(reads)]
        self.asked.append((text, frames[0]))
        if len(self.asked) - 1 in self.hold:
            self.held.append((f, answer))
        else:
            f.set_result(answer)
        return f

    def release(self):
        for f, a in self.held:
            f.set_result(a)


def taught(tmp_path, teacher, stars, ticks, ledger=None, **kw):
    fake, rl = Fake(1), Relabel(teacher, "{n}", [], tmp_path / "hud", **{"rate": 0.0, "calls": 0} | kw)
    rw, paid = Reward(1, fake, {"stars": "objective"}, ledger, rl, sure=3, agree=1), []
    for t in range(ticks):
        fake.v["stars"][:] = stars(t)
        assert rw(np.full((1, 16, 16, 3), 3 * t, np.uint8), np.array([t == 0]), t)[0][0] == 0
        paid += [(t, *x) for x in rw.late]
    return rw, rl, paid


def test_with_a_teacher_its_first_verdict_is_the_baseline_and_pays_nothing_and_a_later_change_pays_against_it(tmp_path):
    teacher = Teacher([3, 3], [4, 4])
    rw, rl, paid = taught(tmp_path, teacher, lambda t: 6 if t < 20 else 4, 40)
    assert paid == [(24, 0, 22, 1.0)] and rw.L.tolist() == [4] and rw.moved.tolist() == [22] and len(teacher.asked) == 2
    assert {k: v["stars"] for k, v in rl.rows.items()} == {"live0:0": 3, "live2:0": 3, "live12:0": 4, "live22:0": 4} and (rw.claims, rw.false, rw.gained, rw.refunded) == (2, 0, 1, 0)


def test_a_false_star_claim_pays_nothing_and_is_not_resent_while_the_student_keeps_reading_it(tmp_path):
    teacher = Teacher([0, 0], [0, 0])
    rw, rl, paid = taught(tmp_path, teacher, lambda t: 6 * (t >= 10), 60)
    assert paid == [] and rw.L.tolist() == [0] and [a[0] for a in teacher.asked] == ["2", "2"] and not rw.open[0]
    assert {k: v["stars"] for k, v in rl.rows.items()} == {"live0:0": 0, "live2:0": 0, "live12:0": 0} and [abs(decode(rl.jpgs[f"live{t}:0"]).mean() - 3 * t) < 2 for t in (2, 12)] == [True, True]
    assert rw.stats() == {"stars_gained": 0, "stars_refunded": 0, "deaths": 0, "ledger": 0, "claims": 2, "claims_false": 1, "claims_dropped": 0}


def test_disagreeing_or_failed_reads_are_retried_once_on_the_same_frames_then_dropped_and_the_reading_is_claimed_again(tmp_path):
    teacher = Teacher([0, 0], [0, 6], None, [0, 0])
    rw, rl, paid = taught(tmp_path, teacher, lambda t: 6 * (t >= 10), 60)
    a = [x[1] for x in teacher.asked]
    assert paid == [] and rw.L.tolist() == [0] and len(a) == 4 and np.array_equal(a[1], a[2]) and not np.array_equal(a[2], a[3]) and not rw.open[0]
    assert {"live5:0", "live15:0"} <= set(rl.rows) and rw.claimed.tolist() == [6] and (rw.claims, rw.false, rw.dropped) == (3, 1, 1)


def test_a_sampled_label_that_differs_from_the_ledger_opens_a_claim_whose_verdict_moves_the_ledger(tmp_path):
    (tmp_path / "l.json").write_text("[0]")
    teacher = Teacher([1], [1, 1], [1, 1])
    rw, rl, paid = taught(tmp_path, teacher, lambda t: 0, 20, tmp_path / "l.json", rate=1.0, per=1, calls=1, cap=1)
    assert paid == [(3, 0, 1, 1.0)] and rw.L.tolist() == [1] and [a[0] for a in teacher.asked] == ["1", "2", "2"]
    assert set(rl.rows) == {"live0:0", "live1:0", "live3:0"} and (rw.claims, rw.false, rw.dropped, rw.gained) == (2, 1, 0, 1)


def test_a_confirmed_claim_pays_at_its_row_and_an_expired_claim_only_moves_the_ledger(tmp_path, monkeypatch):
    import couch.agent.play as play

    net, fake, teacher, clock = small((5, 2)), Fake(2), Teacher([0, 0], [0, 0], [1, 1], [2, 2], hold=(3,)), [-1]
    net.tokens.fit(torch.randn(500, 8))
    rw, rp = Reward(2, fake, {"stars": "objective"}, relabel=Relabel(teacher, "{n}", [], tmp_path / "hud", rate=0.0, calls=0), sure=3, agree=1), ring(tmp_path)

    def step(pad):
        clock[0] += 1
        fake.v["stars"][:] = int(clock[0] >= 15), 2 * (clock[0] >= 20)
        if clock[0] == 45:
            teacher.release()
        if clock[0] == 47:
            (tmp_path / "STOP").touch()
        return np.full((2, 32, 48, 3), clock[0], np.uint8)

    env = SimpleNamespace(n=2, frame_hw=(32, 48), factors=[5, 2], step=step, dones=lambda: np.full(2, clock[0] == 0), live=lambda: np.ones(2, bool))
    monkeypatch.setattr(play, "Eyes", lambda *a, **kw: eyes)
    assert play.fly(env, tmp_path, 1, net, rw, replay=rp, device="cpu")["ticks"] == 47
    assert rw.L.tolist() == [1, 2] and rw.moved.tolist() == [17, 22] and set(rw.relabel.rows) == {f"live{t}:{e}" for e in (0, 1) for t in (0, 2)} | {"live7:0", "live17:0", "live12:1", "live22:1"}
    assert sorted(p.name for p in (tmp_path / "stars").iterdir()) == ["e00_000000017.npz"]
    d = np.load(tmp_path / "stars" / "e00_000000017.npz")
    assert d["tick"].tolist() == list(range(18)) and d["r_task"].tolist() == [0] * 17 + [1]
    assert rp.r_task.abs().sum() == 0
    assert json.loads((tmp_path / "log.jsonl").read_text().splitlines()[-1]) == {"expired_payment_env": 1, "tick": 22, "value": 2.0}



def test_a_claim_open_at_a_stop_is_paid_at_its_own_row_before_the_checkpoint_is_written(tmp_path, monkeypatch):
    import couch.agent.play as play

    net, fake, teacher, clock = small((5, 2)), Fake(2), Teacher([0, 0], [0, 0], [1, 1], hold=(2,)), [-1]
    net.tokens.fit(torch.randn(500, 8))
    rw, rp = Reward(2, fake, {"stars": "objective"}, tmp_path / "ledger.json", Relabel(teacher, "{n}", [], tmp_path / "hud", rate=0.0, calls=0), sure=3, agree=1), ring(tmp_path)

    def step(pad):
        clock[0] += 1
        fake.v["stars"][:] = int(clock[0] >= 15), 0
        if clock[0] == 20:
            (tmp_path / "STOP").touch()
            threading.Timer(0.5, teacher.release).start()
        return np.full((2, 32, 48, 3), clock[0], np.uint8)

    env = SimpleNamespace(n=2, frame_hw=(32, 48), factors=[5, 2], step=step, dones=lambda: np.full(2, clock[0] == 0), live=lambda: np.ones(2, bool))
    monkeypatch.setattr(play, "Eyes", lambda *a, **kw: eyes)
    t0 = time.time()
    assert play.fly(env, tmp_path, 1, net, rw, tiny(2), Learner(copy.deepcopy(net), rp, **KW), rp, save=tmp_path / "policy.pt", device="cpu")["ticks"] == 20 and time.time() - t0 < 30
    saved = torch.load(tmp_path / "replay.pt", weights_only=False)
    assert json.loads((tmp_path / "ledger.json").read_text()) == [1, 0] and saved["head"] == 20 and rp.r_task[:, 0].nonzero().flatten().tolist() == [17] and float(rp.r_task[17, 0]) == 1 and not any(f in saved for f in HOST)
    z = np.load(tmp_path / "stars" / "e00_000000017.npz")
    assert sorted(p.name for p in (tmp_path / "stars").iterdir()) == ["e00_000000017.npz"] and z["tick"].tolist() == list(range(18)) and z["r_task"].tolist() == [0] * 17 + [1]

    rp.close()
    back = ring(tmp_path, tokens=net.tokens)
    assert not back.load(tmp_path / "replay.pt") and back.ledger == [1, 0]
    (tmp_path / "ledger.json").write_text("[0, 0]")
    rw2 = Reward(2, fake, {"stars": "objective"}, tmp_path / "ledger.json", sure=1)
    play.fly(env, tmp_path, 1, net, rw2, replay=back, device="cpu")
    assert rw2.L.tolist() == [1, 0] and back.r_task.sum() == 1
    back.close()


def test_key_frames_hold_40_to_48_at_least_two_seconds_apart():
    rng = np.random.default_rng(0)
    for n in (200, 900, 4000):
        k = keyed(np.cumsum(rng.normal(size=(n, 16)), 0) + 20)
        assert 40 <= len(k) <= 48 and k[0] == 0 and min(np.diff(k)) >= 2
    assert len(keyed(np.cumsum(rng.normal(size=(70, 16)), 0) + 20)) < 40


class Judge:
    def __init__(self, plan, gate, add=0):
        self.plan, self.gate, self.asked, self.weekly, self.add = plan, gate, [], 7, add

    def ask(self, text, frames, **kw):
        self.asked.append((text, frames, kw))
        f, m, short = Future(), len(kw["key"]["ticks"]), self.plan[kw["key"]["env"]].pop(0)
        answer = {"frames": [{"i": i + 1, "place": f"place {i % 3}", "togo": 2 * i + self.add, "credit": i % 3 - 1, "state": "ok", "stick": STICKS[i % 10], "tilt": ("full", "half")[i % 20 >= 10], "buttons": [["A"], ["B"], [], ["B", "A"]][i % 4]}
                             for i in range(m - short)], "events": [{"i": 1, "what": "took a coin"}], "next": "go on"}
        threading.Thread(target=lambda: (self.gate.wait(), f.set_result(answer)), daemon=True).start()
        return f

    def meter(self):
        return self.weekly


def told(i):
    return [-1 if i % 10 == 9 else stick_cell(STICKS[i % 10], i % 20 >= 10), int(i % 4 in (0, 3)), int(i % 4 in (1, 3))]


def reviewed(plan, shuffle=False, rows=120, seed=0, span=120):
    gate, n = threading.Event(), len(plan)
    judge = Judge([list(x) for x in plan], gate)
    rv = Review(judge, "BRIEF", n, ("A", "B"), span=span, d=16, shuffle=shuffle, seed=seed)
    walk = torch.tensor(np.cumsum(np.random.default_rng(1).normal(size=(rows, n, 16)), 0) + 20, dtype=torch.float32)
    jp, t0 = [jpeg(f) for f in np.random.default_rng(2).integers(0, 255, (n, 24, 32, 3), dtype=np.uint8)], time.time()
    for t in range(10 * rows + 1):
        rv.offer(jp, walk[min(t // 10, rows - 1)], np.full(n, int(t >= 5 * rows)), t, np.full(n, t == 10 * rows), t / 10)
    took, flying, before = time.time() - t0, rv.flying, len(rv.set["togo"])
    gate.set()
    while rv.flying:
        time.sleep(0.01)
    return rv, judge, walk, (took, flying, before)


def test_review_stores_time_to_go_and_advised_pads_retries_an_incomplete_answer_once_and_never_blocks():
    rv, judge, walk, (took, flying, before) = reviewed(((0,), (1, 0), (1, 1)))
    assert took < 2 and flying == 3 and before == 0 and (rv.calls, rv.done, rv.failed) == (3, 2, 1)
    assert [sum(a[2]["key"]["env"] == e for a in judge.asked) for e in range(3)] == [1, 2, 2]
    text, frames, kw = next(a for a in judge.asked if a[2]["key"]["env"] == 0)
    keep = [keyed(walk[:, e].half().float().numpy()) for e in range(2)]
    assert text == "BRIEF\n" + BODY.replace("Below are N frames", f"Below are {len(keep[0])} frames") + "\nTOLD: nothing." and kw["schema"] == schema(("A", "B")) and (kw["model"], kw["effort"]) == ("gpt-6.1-sol", "medium")
    assert kw["schema"]["properties"]["frames"]["items"]["properties"]["buttons"]["items"]["enum"] == ["A", "B"] and "unknown = the frame does not show which way to go" in text
    assert len(frames) == -(-len(keep[0]) // 12) and frames[0].shape[1] == 4 * 640 and kw["key"]["ticks"] == [10 * k for k in keep[0]]
    s = rv.set
    for call, a, m in s["blocks"].tolist():
        k = keep[call]
        assert m == len(k) and torch.equal(s["togo"][a:a + m], torch.arange(m) * 2 / 100) and s["stars"][a:a + m].tolist() == [int(r >= 60) for r in k]
        assert torch.equal(s["cls"][a:a + m], walk[k, call].half()) and s["pad"][a:a + m].tolist() == [told(j) for j in range(m)] and s["pad"].dtype == torch.int8
    assert sorted(s["blocks"][:, 0].tolist()) == [0, 1] and rv.count(True) == len(keep[0]) and rv.count() == len(keep[1])
    assert s["pad"][:10].tolist() == [[12, 1, 0], [22, 0, 1], [24, 0, 0], [14, 1, 1], [4, 1, 0], [2, 0, 1], [0, 0, 0], [10, 1, 1], [20, 1, 0], [-1, 0, 1]]
    assert rv.stats()["review_flying"] == 0 and rv.stats()["s2_weekly"] == 7


def test_review_shuffle_permutes_time_to_go_and_advised_pads_together_within_a_call():
    rv, _, walk, _ = reviewed(((0,),), shuffle=True)
    keep, s = keyed(walk[:, 0].half().float().numpy()), rv.set
    src = (s["togo"] * 50).round().long().tolist()
    assert sorted(src) == list(range(len(keep))) and src != list(range(len(keep))) and s["pad"].tolist() == [told(i) for i in src]
    assert torch.equal(s["cls"], walk[keep, 0].half()) and rv.count(True) == len(keep)


def test_a_long_life_is_reviewed_in_windows_of_span_rows_and_a_window_of_one_key_frame_is_reviewed():
    rv, judge, walk, _ = reviewed(((0, 0, 0),), rows=70, span=30)
    ticks = [a[2]["key"]["ticks"] for a in sorted(judge.asked, key=lambda a: a[2]["key"]["call"])]
    assert (rv.calls, rv.done, rv.skipped) == (3, 3, 0) and [(t[0], t[-1] <= z) for t, z in zip(ticks, (290, 590, 690))] == [(0, True), (300, True), (600, True)]
    assert rv.count() + rv.count(True) == len(sum(ticks, [])) == len(rv.set["pad"])
    rv, judge, _, _ = reviewed(((0,),), rows=1)
    assert (rv.done, rv.skipped, judge.asked[0][2]["key"]["ticks"], rv.set["togo"].tolist(), rv.set["pad"].tolist()) == (1, 0, [0], [0.0], [[12, 1, 0]])
    rv.store(1, torch.randn(2, 16), [-5, 250], [0, 0], [[12, 0, 0], [2, 1, 1]])
    assert rv.set["togo"][-2:].tolist() == [0.0, 2.5] and rv.set["pad"][-2:].tolist() == [[12, 0, 0], [2, 1, 1]]


def test_pads_draws_train_labels_with_their_cls_and_weights_each_button_by_the_square_root_of_its_on_rate_over_the_whole_set():
    rv, x = Review(None, "", 1, ("A", "B"), d=8), torch.randn(40, 8)
    pads = [[-1 if j % 7 == 0 else j % 25, int(j % 4 == 0), int(j == 3)] for j in range(40)]
    rv.store(10, torch.randn(40, 8), [0] * 40, [0] * 40, [[0, 0, 0]] * 40)
    assert rv.pads() is None
    rv.store(1, x, [0] * 40, [0] * 40, pads)
    cls, pad, w = rv.pads()
    hit, rate = cls[:, None] == x.half(), torch.tensor([10 / 80, 1 / 80])
    i = hit.all(-1).float().argmax(1)
    assert len(cls) == 256 and bool(hit.all(-1).any(1).all()) and len(set(i.tolist())) > 30 and torch.equal(pad, torch.tensor(pads, dtype=torch.int8)[i])
    assert torch.allclose(w, torch.stack([(0.5 / rate) ** 0.5, (0.5 / (1 - rate)) ** 0.5]))


class Ring:
    def span(self, e, a, z, step):
        t = [x for x in range(a, z, step) if x >= 0]
        return t, [np.zeros((24, 32, 3), np.uint8) for _ in t], torch.randn(len(t), 16).half()

    def credit(self, e, ticks, vals, over=True):
        return 0

    def shown(self, e, ticks):
        return [-1] * len(ticks)

    def judge(self, e, a, z, gid, at=None):
        return 0


def test_a_review_that_reaches_the_lowest_tenth_of_time_to_go_is_followed_by_a_closer_one_of_the_ring_around_that_frame():
    gate = threading.Event()
    gate.set()
    judge = Judge([[0] * 6], gate)
    rv = Review(judge, "BRIEF", 1, ("A", "B"), span=30, d=16, ring=Ring())
    walk = torch.tensor(np.cumsum(np.random.default_rng(1).normal(size=(70, 1, 16)), 0) + 20, dtype=torch.float32)
    jp = [jpeg(np.zeros((24, 32, 3), np.uint8))]
    for t in range(701):
        rv.offer(jp, walk[min(t // 10, 69)], np.zeros(1, int), t, np.full(1, t == 700), t / 10)
        while rv.flying:
            time.sleep(0.005)
    ticks = [a[2]["key"]["ticks"] for a in judge.asked]
    assert (rv.calls, rv.done, rv.closer, len(rv.near)) == (4, 4, 1, 1) and ticks[2] == list(range(240, 360, 3)) and ticks[0][0] == 0 and ticks[1][0] == 300 and ticks[3][0] == 600
    (a, m), = [(a, m) for c, a, m in rv.set["blocks"].tolist() if c == judge.asked[2][2]["key"]["call"]]
    assert rv.near[0][0] == 0 and rv.near[0][2] == 600 and m == 40 and rv.set["pad"][a:a + m].tolist() == [told(j) for j in range(40)]
    assert rv.count() + rv.count(True) == len(sum(ticks, [])) == len(rv.set["pad"]) and rv.stats()["review_closer"] == 1


def test_windows_beyond_four_reviews_in_flight_wait_for_a_free_call_and_only_a_window_replaced_by_its_envs_next_one_is_skipped():
    waiting = set()
    for seed in range(6):
        rv, judge, _, (_, flying, _) = reviewed([(0,)] * 6, seed=seed)
        assert flying == 4 and (rv.calls, rv.done, rv.skipped) == (4, 4, 0) and len(rv.ready) == 2
        waiting |= set(rv.ready)
    assert len(waiting) >= 4
    rv, judge, _, _ = reviewed([(0, 0)] * 6, rows=70, span=30)
    assert (rv.calls, rv.done, rv.skipped, len(rv.ready)) == (4, 4, 8, 6)
    rv.offer(None, None, None, 1, np.zeros(6, bool), 0.0)
    while rv.flying:
        time.sleep(0.01)
    assert (rv.calls, rv.done, len(rv.ready)) == (8, 8, 2) and all(a[2]["key"]["ticks"][0] == 600 for a in judge.asked[4:])


def test_every_stored_review_is_remembered_at_the_runs_clock_and_a_coachs_note_heads_every_later_review():
    gate = threading.Event()
    gate.set()
    judge, jp = Judge([[0, 0]], gate), [jpeg(np.zeros((24, 32, 3), np.uint8))]
    rv = Review(judge, "BRIEF", 1, ("A", "B"), span=30, d=16)
    walk = torch.tensor(np.cumsum(np.random.default_rng(1).normal(size=(60, 1, 16)), 0) + 20, dtype=torch.float32)
    for t in range(601):
        if t == 400:
            rv.note = "Cross the bridge."
        rv.offer(jp, walk[min(t // 10, 59)], np.zeros(1, int), t, np.full(1, t == 600), 1000 + t / 10)
        while rv.flying:
            time.sleep(0.005)
    m = [len(a[2]["key"]["ticks"]) for a in judge.asked]
    assert [a[0] for a in judge.asked] == ["BRIEF\n" + BODY.replace("N frames", f"{m[0]} frames") + "\nTOLD: nothing.", "BRIEF\n" + HEAD + "Cross the bridge.\n" + BODY.replace("N frames", f"{m[1]} frames") + "\nTOLD: nothing."]
    assert rv.memo == [(1000 + t / 10, [f"place {i % 3}" for i in range(k)], [2 * i for i in range(k)], ["took a coin"], "go on", "") for t, k in zip((291, 591), m)]


class Coach:
    def __init__(self, *notes):
        self.notes, self.asked, self.weekly = list(notes), [], 7

    def ask(self, text, frames, **kw):
        self.asked.append((text, frames, kw))
        f = Future()
        f.set_result(self.notes.pop(0))
        return f


def note(k, switch=False):
    return {"note": f"note {k}", "objective": f"objective {k}", "switch": switch}


def remember(rv, seconds, place="lawn", togo=(30, 40, 50), objective=""):
    rv.memo += [(s, [place] * len(togo), list(togo), [f"event at {s}"], f"next at {s}", objective) for s in seconds]


def coached(rv, seconds, stars):
    rv.coach(seconds, stars)
    while rv.coaching:
        time.sleep(0.005)
    return [rv.note, rv.objective, rv.noted, rv.at, rv.since, len(rv.s2.asked)]


def test_the_coach_waits_for_20_reviews_writes_one_note_an_hour_retries_a_failed_call_a_minute_later_and_writes_at_once_when_the_count_changes():
    rv = Review(Coach(note(1), None, note(2), note(3)), "BRIEF", 2, ("A",), d=8)
    remember(rv, range(100, 119))
    assert coached(rv, 200, 0) == ["", "", 0.0, 0, 0, 0]
    remember(rv, [119])
    assert coached(rv, 200, 0) == coached(rv, 3799, 0) == ["note 1", "objective 1", 200, 0, 0, 1]
    text, frames, kw = rv.s2.asked[0]
    assert text.startswith("BRIEF\n") and text.endswith("\n" + ASK) and frames == [] and (kw["schema"], kw["effort"], kw["model"]) == (NOTE, "high", "gpt-6.1-sol")
    assert coached(rv, 3800, 0) == ["note 1", "objective 1", 200, 0, 0, 2] and coached(rv, 3860, 0) == ["note 2", "objective 2", 3860, 0, 0, 3]
    assert coached(rv, 3870, 1) == ["note 3", "objective 3", 3870, 1, 0, 4] and coached(rv, 3880, 1)[-1] == 4


def test_a_switch_starts_a_label_epoch_that_alone_feeds_count_and_pads_drops_labels_made_under_the_old_note_and_a_kept_objective_or_a_new_count_keeps_it():
    rv = Review(Coach(note(1), note(2, True), note(3), note(4)), "", 1, ("A",), d=16, every=10.0)
    rv.store(1, torch.randn(40, 16), list(range(40)), [0] * 40, [[3, 1]] * 40)
    rv.store(10, torch.randn(40, 16), list(range(40)), [0] * 40, [[3, 1]] * 40)
    remember(rv, range(20))
    assert coached(rv, 100, 0)[:5] == ["note 1", "objective 1", 100, 0, 0] and (rv.count(), rv.count(True)) == (40, 40)
    assert coached(rv, 200, 0)[:5] == ["note 2", "objective 2", 200, 0, 80] and (rv.count(), rv.count(True), rv.pads()) == (0, 0, None)
    x = torch.randn(40, 16)
    rv.store(9, x, list(range(40)), [0] * 40, [[7, 0]] * 40, 0)
    assert len(rv.set["togo"]) == 80
    rv.store(2, x, list(range(40)), [0] * 40, [[7, 0]] * 40, 80)
    assert rv.count() == 40 and bool((rv.pads()[0][:, None] == x.half()).all(-1).any(1).all()) and bool((rv.pads()[1][:, 0] == 7).all())
    assert coached(rv, 300, 0)[:5] == ["note 3", "objective 3", 300, 0, 80] and coached(rv, 310, 1)[:5] == ["note 4", "objective 4", 310, 1, 80] and rv.count() == 40 and len(rv.set["togo"]) == 120


def test_closer_reviews_follow_the_lowest_tenth_of_the_current_epochs_time_to_go_and_none_follow_while_the_epoch_is_empty():
    gate = threading.Event()
    gate.set()
    rv = Review(Judge([[0] * 3], gate, add=50), "", 1, ("A", "B"), d=16, ring=Ring())
    rows = [(jpeg(np.zeros((24, 32, 3), np.uint8)), x, 0, 10 * t) for t, x in enumerate(torch.randn(30, 16).half())]
    rv.store(1, torch.randn(40, 16), [0] * 40, [0] * 40, [[0, 0, 0]] * 40)
    rv.review(1, 0, rows, None, 0.0)
    rv.since = len(rv.set["togo"])
    rv.review(2, 0, rows, None, 0.0)
    assert (rv.done, len(rv.near)) == (2, 0)
    rv.since = len(rv.set["togo"])
    rv.store(3, torch.randn(40, 16), [100] * 40, [0] * 40, [[0, 0, 0]] * 40)
    rv.review(4, 0, rows, None, 0.0)
    assert (rv.done, len(rv.near)) == (3, 1) and float(torch.quantile(rv.set["togo"][-20000:], 0.1)) < 0.5


def test_a_review_pays_its_credits_on_the_reviewed_ticks_of_the_ring_a_shuffled_one_on_other_intervals_and_one_built_under_an_older_note_pays_nothing():
    rows, rp, gate = [(jpeg(np.zeros((24, 32, 3), np.uint8)), x, 0, 10 * t) for t, x in enumerate(torch.randn(30, 16).half())], filled(ticks=300, cap=300, n=1), threading.Event()
    rv = Review(Judge([[0, 0, 0]], gate), "", 1, ("A", "B"), d=16, ring=rp)
    old = threading.Thread(target=rv.review, args=(1, 0, rows, None, 0.0))
    old.start()
    while not rv.s2.asked:
        time.sleep(0.005)
    rv.since = 1
    gate.set()
    old.join()
    assert rv.done == 1 and not rp.r_rev.any() and len(rv.set["togo"]) == 0
    rv.review(2, 0, rows, None, 0.0)
    t, want = rv.s2.asked[1][2]["key"]["ticks"], torch.zeros(300)
    for j in range(1, len(t)):
        want[t[j - 1] + 1:t[j] + 1] = (j % 3 - 1) / 100 / (t[j] - t[j - 1])
    assert len(t) > 5 and t[0] == 0 and torch.allclose(rp.r_rev[:, 0], want) and bool(want.any())
    rv.shuffle, rp.r_rev[:] = True, 0
    rv.review(3, 0, rows, None, 0.0)
    got = [round(float(rp.r_rev[a + 1:b + 1, 0].sum()) * 100) for a, b in zip(t, t[1:])]
    assert sorted(got) == sorted(j % 3 - 1 for j in range(1, len(t))) and got != [j % 3 - 1 for j in range(1, len(t))]


def test_from_the_first_snapshot_after_a_switch_the_learner_gives_no_advice_until_the_new_epoch_holds_need_labels():
    net, rp, learner = advised()
    rv, learner.snap = learner.review, 0.0
    rv.s2 = Coach(note(1, True))
    learner.update()
    assert learner.update()["advice"] > 0
    remember(rv, range(20))
    coached(rv, 100, 0)
    assert rv.since == 40 and learner.update()["advice"] > 0 and learner.told_labels == 0
    s = learner.update()
    assert float(s["advice"]) == float(s["advice_fit"]) == 0
    rv.store(1, torch.randn(39, 16), list(range(39)), [0] * 39, [[3, 1]] * 39)
    learner.update()
    s = learner.update()
    assert float(s["advice"]) == 0 and bool(s["advice_fit"] > 0) and learner.told_labels == 39
    rv.store(1, torch.randn(1, 16), [0], [0], [[3, 1]])
    learner.update()
    assert learner.update()["advice"] > 0 and learner.told_labels == 40


def test_the_coachs_memory_note_and_epoch_round_trip_through_a_checkpoint_and_an_older_state_without_them_loads(tmp_path):
    rv = Review(None, "", 1, ("A",), d=8)
    rv.store(1, torch.randn(40, 8), list(range(40)), [0] * 40, [[12, 0]] * 40)
    remember(rv, [5.0, 6.0])
    rv.since, rv.note, rv.objective, rv.noted, rv.at, rv.notes = 40, "n", "o", 6.0, 2, [(6.0, "o")]
    torch.save(rv.state(), tmp_path / "labels.pt")
    s = torch.load(tmp_path / "labels.pt", weights_only=False)
    back, old = Review(None, "", 1, ("A",), d=8), Review(None, "", 1, ("A",), d=8)
    back.load(s)
    old.load({k: v for k, v in s.items() if k not in ("since", "note", "objective", "noted", "at", "notes")} | {"memo": [r[:5] for r in rv.memo]})
    assert (back.since, back.note, back.objective, back.noted, back.at, back.memo, back.notes, back.count()) == (40, "n", "o", 6.0, 2, rv.memo, [(6.0, "o")], 0)
    assert (old.since, old.note, old.objective, old.noted, old.at, old.memo, old.notes, old.count()) == (0, "", "", 0.0, 0, rv.memo, [], 40) and all(torch.equal(old.set[k], v) for k, v in rv.set.items())


def test_the_digest_holds_the_previous_note_three_hourly_lines_of_time_to_go_and_no_place_older_than_3_hours():
    rv, t = Review(Coach(note(2)), "BRIEF", 24, ("A",), d=8), 4 * 3600.0
    remember(rv, [t - 3 * 3600 - 60], place="old place")
    for k, togo in ((2, (100, 90, 80)), (1, (60, 50, 40)), (0, (30, 20, 10))):
        remember(rv, [t - 3600 * k - 600 - s for s in range(7)], place=f"place {k}", togo=togo, objective="the gate" if k == 2 else "the tower")
    rv.note, rv.objective, rv.noted, rv.notes = "Keep left.", "the tower", t - 7200, [(t - 10800, "the gate"), (t - 7200, "the tower")]
    coached(rv, t, 0)
    text = rv.s2.asked[0][0]
    assert "\nYour previous coach's note, written 120 minutes ago, named the objective \"the tower\": Keep left.\n" in text and "old place" not in text and len(rv.memo) == 21
    assert "\nhours 1.0 to 2.0: median 90 s, lowest tenth 80 s, lowest 80 s\nhours 2.0 to 3.0: median 50 s, lowest tenth 40 s, lowest 40 s\nhours 3.0 to 4.0: median 20 s, lowest tenth 10 s, lowest 10 s\n" in text
    assert "(21 reviewed recordings in the last 3 hours across 24 parallel sessions of the same player)" in text and "\n- place 0: 21 frames, 20 s\n" in text
    assert "\nThe objective each of your notes named (hours of play when it was written): 1.0 h \"the gate\"; 2.0 h \"the tower\"\n" in text
    assert "\n- \"the gate\" from 1.8 h to 1.8 h: 90 s, 80 s, 80 s\n- \"the tower\" from 2.8 h to 3.8 h: 35 s, 10 s, 10 s\n" in text


def test_the_advice_head_presses_a_button_advised_once_in_200_labels_in_that_view_and_nowhere_else_and_not_with_unit_weights():
    out = []
    for unit in (False, True):
        torch.manual_seed(0)
        rv, head, x = Review(None, "", 1, ("A",), d=16), Policy((5, 2), grid=(2, 3), d=16, k=4, ch=8, emb=16, hid=16, z=4, width=32).advice, torch.randn(40, 16).repeat_interleave(5, 0)
        rv.store(1, x, [0] * 200, [0] * 200, [[j % 5, int(j == 2)] for j in range(200)])
        opt = torch.optim.Adam(head.parameters(), 1e-3)
        for _ in range(400):
            cls, pad, w = rv.pads()
            loss = advising(head, cls, pad, torch.ones_like(w) if unit else w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            out.append(torch.sigmoid(head.eval()(x)[:, -1]))
    assert float(out[0][2]) > 0.5 and float(out[0][5:].max()) < 0.05 and float(out[1][2]) < 0.5


def eyes(f):
    x = torch.as_tensor(np.ascontiguousarray(f)).float()
    return (x.view(len(f), 6, -1)[..., :8] / 255).half(), (x.view(len(f), 8, -1).mean(-1) / 255).half()


def pictures(rng):
    return [jpeg(np.repeat(np.repeat(rng.integers(0, 255, (8, 12, 3), dtype=np.uint8), 4, 0), 4, 1)) for _ in range(2)]


def ring(tmp_path, cap=20, tokens=None):
    return Replay(2, cap, (5, 2), grid=(2, 3), k=4, d=8, hid=16, frames=tmp_path / "frames.npy", slot=3000, tokens=tokens)


def test_replay_frames_host_columns_tokens_cls_and_beliefs_survive_a_restart_without_refill(tmp_path):
    net = small((5, 2))
    net.tokens.fit(torch.randn(500, 8))
    rng, make = np.random.default_rng(0), lambda: ring(tmp_path, tokens=net.tokens)
    rp, h, prev, start, seen = make(), torch.zeros(1, 2, 16), torch.tensor([[2, 0], [2, 0]]), torch.tensor([2, 0]), []
    for t in range(30):
        jp = pictures(rng)
        seen.append(np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1] for b in jp]))
        patches, cls = eyes(seen[-1])
        first, act, cnt = torch.tensor([t in (0, 12), t in (0, 17)]), torch.randint(0, 2, (2, 2)), torch.full((2, 8), 0.5)
        h, prev = h * ~first[None, :, None], torch.where(first[:, None], start, prev)
        tok = net.tokens.encode(patches)
        h2 = net.step(net.tokens.decode(tok), prev, cnt, h)
        rp.add(t, tok, cls, act, cnt, first, torch.randn(2), torch.rand(2), h[0], torch.full((2,), -1), jp)
        h, prev = h2, act
    rp.save(tmp_path / "replay.pt")
    rp.close()
    back = make()
    assert not back.load(tmp_path / "replay.pt")
    assert (back.lo, back.head) == (0, 30) and all(torch.equal(getattr(back, f), getattr(rp, f)) for f in HOST)
    assert all(np.array_equal(back.frame(t, e), seen[t][e]) for t in range(10, 30) for e in range(2))
    assert back.refill(lambda _: pytest.fail("matching resume must not read JPEGs"), net) == 0 and torch.equal(back.tok, rp.tok) and torch.equal(back.cls, rp.cls)
    assert all(torch.allclose(back.h[t % 20, e].float(), rp.h[t % 20, e].float(), atol=1e-3) for e, t0 in ((0, 12), (1, 17)) for t in range(t0, 30))


def test_a_checkpoint_older_than_the_frame_ring_moves_lo_past_the_rows_written_after_it(tmp_path):
    net = small((5, 2))
    net.tokens.fit(torch.randn(500, 8))
    rng, rp = np.random.default_rng(0), ring(tmp_path)
    for t in range(35):
        if t == 30:
            rp.save(tmp_path / "replay.pt")
        rp.add(t, torch.zeros(2, 2, 3, 4, dtype=torch.int8), torch.zeros(2, 8), torch.zeros(2, 2), torch.zeros(2, 8), torch.full((2,), t == 0), torch.full((2,), float(t == 14)),
               torch.full((2,), float(t)), torch.zeros(2, 16), torch.full((2,), -1), pictures(rng))
    rp.close()
    back, read = ring(tmp_path), []
    back.load(tmp_path / "replay.pt")
    back.frame = lambda t, e: read.append(t) or Replay.frame(back, t, e)
    assert (back.lo, back.head) == (15, 30) and back.refill(eyes, net) == 0 and read == []
    torch.manual_seed(0)
    b = back.sample(300, 4, 3, skip=1, later=(1, 5), hot=1.0, margin=0)
    assert int(b["r_nov"].min()) == 16 and not b["cls"].any() and not b["goal"].any() and not b["h"].any()


def test_a_star_keeps_the_ticks_up_to_it_that_the_ring_still_holds_at_full_rate_through_a_death(tmp_path):
    fake, rp, rec, rng = Fake(2), ring(tmp_path, cap=25), Recorder(tmp_path, 2, 0), np.random.default_rng(0)
    rw, kept = Reward(2, fake, {"stars": "objective"}, sure=3, agree=1), []
    for t in range(33):
        fake.v["lives"][:], fake.v["stars"][:] = (4 - (t >= 8), 4), (int(t >= 20), int(t >= 30))
        r, counts, died = rw(None, np.full(2, t == 0))
        jp, pad, cnt = pictures(rng), torch.randint(0, 2, (2, 2)), counters(counts)
        rp.add(t, torch.zeros(2, 2, 3, 4, dtype=torch.int8), torch.zeros(2, 8), pad, cnt, torch.full((2,), t == 0), torch.as_tensor(r), torch.zeros(2), torch.zeros(2, 16), torch.full((2,), -1), jp)
        kept.append((jp, pad, cnt.half()))
        for i in np.flatnonzero(r > 0):
            rec.star(rp, i, t - PIECE + 1, t)
    rec.saver.shutdown()
    assert sorted(p.name for p in rec.stars.iterdir()) == ["e00_000000022.npz", "e01_000000032.npz"]
    for e, ticks in ((0, range(0, 23)), (1, range(8, 33))):
        z = np.load(rec.stars / f"e{e:02d}_{ticks[-1]:09d}.npz")
        rows = np.split(z["jpg"], np.cumsum(z["size"])[:-1])
        assert z["tick"].tolist() == list(ticks) and z["r_task"].tolist() == [0] * (len(ticks) - 1) + [1] and z["first"].tolist() == [t == 0 for t in ticks]
        assert len(rows) == len(ticks) and all(a.tobytes() == kept[t][0][e] for a, t in zip(rows, ticks))
        assert np.array_equal(z["pad"], np.stack([kept[t][1][e].numpy() for t in ticks])) and np.array_equal(z["counts"], np.stack([kept[t][2][e].numpy() for t in ticks]))


def test_every_checkpoint_carries_the_review_labels_it_started_from_when_no_reviewer_runs(tmp_path, monkeypatch):
    import couch.agent.play as play

    rv, net = Review(None, "", 2, ("A",), d=8), small((5, 2))
    rv.store(1, torch.randn(40, 8), list(range(40)), [0] * 40, [[12, 0]] * 40)
    env = SimpleNamespace(n=2, frame_hw=(32, 48), factors=[5, 2], step=lambda pad: np.zeros((2, 32, 48, 3), np.uint8), dones=lambda: np.ones(2, bool), live=lambda: np.ones(2, bool))
    monkeypatch.setattr(play, "Eyes", lambda *a, **kw: eyes)
    (tmp_path / "STOP").touch()
    labels = rv.state()
    for _ in range(2):
        rp = ring(tmp_path, tokens=net.tokens)
        play.fly(env, tmp_path, 1, net, Reward(2, Fake(2), {"stars": "objective"}), tiny(2), Learner(copy.deepcopy(net), rp, **KW), rp, save=tmp_path / "policy.pt", labels=labels, device="cpu")
        labels = torch.load(tmp_path / "policy.pt", weights_only=False)["labels"]
        assert labels["calls"] == rv.calls and all(torch.equal(labels[k], v) for k, v in rv.set.items())
        rp.close()


class Phrases:
    def __init__(self):
        self.texts = []

    def ids(self, texts):
        self.texts += [t for t in dict.fromkeys(texts) if t not in self.texts]
        return [self.texts.index(t) for t in texts]

    def state(self):
        return {"texts": list(self.texts)}

    def load(self, s):
        self.ids(s["texts"])


class Marks(Ring):
    def __init__(self):
        self.got = []

    def segment(self, e, a, z, gid):
        self.got.append((e, a, z, gid))


class Teller:
    def __init__(self, cut=lambda m: [(1, 3), (4, m - 1), (m, m), (0, 2), (5, m + 1)]):
        self.cut, self.asked, self.weekly = cut, [], 7

    def ask(self, text, frames, **kw):
        t = kw["key"]["ticks"]
        self.asked.append(t)
        f = Future()
        f.set_result({"frames": [{"i": i + 1, "place": "lawn", "togo": 10, "credit": 0, "state": "ok", "stick": "up", "tilt": "full", "buttons": []} for i in range(len(t))], "events": [], "next": "go on",
                      "goal": f"goal from {t[0]}", "segments": [{"from": a, "to": z, "did": f"did {a}-{z}"} for a, z in self.cut(len(t))]})
        return f

    def meter(self):
        return self.weekly


def rows_from(t0, k=30):
    return [(jpeg(np.zeros((24, 32, 3), np.uint8)), x, 0, t0 + 10 * t) for t, x in enumerate(torch.randn(k, 16, generator=torch.Generator().manual_seed(t0)).half())]


def test_the_schema_requires_a_goal_and_segments_that_tile_the_frames():
    import jsonschema

    s, frame = schema(("A", "B")), {"i": 1, "place": "lawn", "togo": 5, "credit": 0, "state": "ok", "stick": "up", "tilt": "full", "buttons": ["A"]}
    good = {"frames": [frame], "events": [], "next": "go", "goal": "cross the wooden bridge", "segments": [{"from": 1, "to": 1, "did": "wander on the grass"}], "told": [{"from": 1, "to": 1, "done": 0}]}
    jsonschema.validate(good, s)
    jsonschema.validate(good | {"told": []}, s)
    for bad in ({k: v for k, v in good.items() if k != "goal"}, {k: v for k, v in good.items() if k != "segments"}, good | {"segments": [{"from": 1, "to": 1}]}, good | {"segments": [{"from": 1, "to": 1, "did": "x", "why": "y"}]},
                {k: v for k, v in good.items() if k != "told"}, good | {"told": [{"from": 1, "to": 1}]}):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(bad, s)
    assert "Then goal:" in BODY and "Then segments:" in BODY and "Then told:" in BODY and "N frames" in BODY


def test_a_review_labels_each_valid_segments_ticks_in_the_ring_up_to_the_next_segment_and_a_closer_one_labels_its_finer_stretches_without_commanding():
    ring, words = Marks(), Phrases()
    rv = Review(Teller(), "", 2, ("A", "B"), d=16, ring=ring, words=words)
    rv.review(0, 1, rows_from(0), None, 0.0)
    t, m = rv.s2.asked[0], len(rv.s2.asked[0])
    want = {"did 1-3": (t[0], t[3] - 1), f"did 4-{m - 1}": (t[3], t[m - 1] - 1), f"did {m}-{m}": (t[m - 1], t[m - 1] + 9)}
    assert m > 5 and t[0] == 0 and [(e, a, z, words.texts[g]) for e, a, z, g in ring.got] == [(1, a, z, d) for d, (a, z) in want.items()]
    assert rv.command.tolist() == [-1, words.texts.index("goal from 0")] and rv.stats()["goals"] == len(words.texts) == 6 and rv.stats()["commands"] == 1
    ring.got = []
    rv.review(1, 1, 0, 300, 0.0)
    t = rv.s2.asked[1]
    assert t == list(range(240, 360, 3)) and [(a, z) for _, a, z, _ in ring.got] == [(240, 248), (249, 356), (357, 359)]
    assert rv.command.tolist() == [-1, words.texts.index("goal from 0")] and rv.done == 2


def test_the_command_moves_only_to_a_review_of_later_ticks_and_survives_a_checkpoint_and_an_older_one_without_it_loads():
    rv = Review(Teller(), "", 1, ("A", "B"), d=16, ring=Marks(), words=Phrases())
    for t0, goal in ((300, "goal from 300"), (0, "goal from 300"), (600, "goal from 600")):
        rv.review(0, 0, rows_from(t0), None, 0.0)
        assert rv.words.texts[rv.command[0]] == goal
    back = Review(Teller(), "", 1, ("A",), d=16, words=Phrases())
    back.load(rv.state())
    assert back.words.texts == rv.words.texts and back.command.tolist() == rv.command.tolist() and back.stats()["commands"] == 1
    old = {k: v for k, v in rv.state().items() if k not in ("words", "command")}
    for r in (Review(Teller(), "", 1, ("A",), d=16, words=Phrases()), Review(Teller(), "", 1, ("A",), d=16)):
        r.load(old)
        assert r.command.tolist() == [-1] and r.stats()["goals"] == 0
        with pytest.raises(ValueError, match="command phrase ID.*vocabulary"):
            r.load(old | {"command": [0]})


def test_a_shuffled_review_writes_the_same_stretches_with_its_segment_ids_permuted():
    every = lambda m: [(i, i) for i in range(1, m + 1)]
    plain, mixed = Marks(), Marks()
    for ring, shuffle in ((plain, False), (mixed, True)):
        Review(Teller(every), "", 1, ("A", "B"), d=16, ring=ring, words=Phrases(), shuffle=shuffle).review(0, 0, rows_from(0), None, 0.0)
    assert [x[:3] for x in plain.got] == [x[:3] for x in mixed.got] and sorted(x[3] for x in mixed.got) == [x[3] for x in plain.got] != [x[3] for x in mixed.got]


@pytest.mark.skipif(not torch.cuda.is_available() or not __import__("os").path.isdir(__import__("os").path.expanduser("~/models/embeddinggemma-2")), reason="needs CUDA and the embedding model")
def test_words_dedupes_canonical_phrases_grows_past_its_capacity_keeps_ids_and_reloads_them():
    from couch.agent.words import Words

    w = Words("cuda:0")
    assert w.ids(["  Cross the   wooden bridge.", "cross the wooden bridge", "pause the game"]) == [0, 0, 1] and w.texts == ["cross the wooden bridge", "pause the game"]
    v, view = w.vectors.float(), w.vectors
    assert v.shape == (2, 256) and w.vectors.dtype == torch.float16 and torch.allclose(v.norm(dim=1), torch.ones(2, device=v.device), atol=1e-2)
    i = w.ids(["walk over the wooden bridge"])[0]
    assert i == 2 and float(w.vectors[i].float() @ v[0]) > float(w.vectors[i].float() @ v[1]) + 0.2
    more = w.ids([f"jump onto platform {i}" for i in range(100)])
    assert more == list(range(3, 103)) and len(w.vectors) == 103 and len(w.table) >= 103 and torch.equal(w.vectors[:2], view) and w.ids(["Pause the game."]) == [1]
    back = Words("cuda:0")
    back.load(w.state())
    assert back.texts == w.texts and back.ids(["jump onto platform 7", "cross the wooden bridge"]) == [10, 0] and float((back.vectors.float() * w.vectors.float()).sum(1).min()) > 0.999


def test_a_judgment_marks_the_ticks_its_command_was_shown_until_the_accomplishing_tick_marks_that_tick_only_after_them_and_resets_with_the_slot():
    rp = filled(ticks=30, cap=40, n=1, cmd=lambda t: 7 if 5 <= t <= 14 or 18 <= t <= 21 else 9 if t >= 22 else -1)
    assert rp.shown(0, [3, 6, 29, 30, -1]) == [-1, 7, 9, -1, -1] and bool((rp.told == -1).all())
    assert rp.judge(0, 2, 25, 7, 20) == 12 and rp.judge(0, 22, 35, 9) == 8 and rp.judge(0, 0, 4, 7, 3) == 0 and rp.judge(0, 23, 29, 9, 23) == 0
    want = torch.full((30,), -1, dtype=torch.int8)
    want[5:15], want[18:20], want[20], want[22] = 0, 0, 1, 0
    assert torch.equal(rp.told[:30, 0], want)
    torch.manual_seed(0)
    b = rp.sample(200, 6, 2, skip=1, later=(1, 3), hot=0.0, margin=0)
    assert torch.equal(b["told"], want[b["r_nov"].long()])
    for t in range(30, 46):
        rp.add(t, *(getattr(rp, f)[0] for f in rp.fields), None)
    assert bool((rp.told[torch.arange(30, 46) % 40] == -1).all()) and rp.told[20 % 40, 0] == 1 and rp.judge(0, 0, 7, 7) == 2


def test_met_is_a_one_whose_last_judged_tick_carried_the_command():
    told = torch.tensor([[-1, 0, 0, 1, -1, 0, 1, 0, 1, 1]]).T.expand(10, 3)
    gcmd = torch.tensor([[-1, 4, 4, 5, -1, 5, -1, 4, 4, 4]], dtype=torch.int32).T.expand(10, 3)
    got = met(told, gcmd, torch.tensor([4, 5, 6], dtype=torch.int32))
    assert got[:, 0].tolist() == [False, False, False, True, False, False, False, False, True, True] and got[:, 1].nonzero().flatten().tolist() == [6] and not got[:, 2].any()


def test_stretches_list_each_commanded_run_through_the_key_frame_after_it_and_the_prompt_names_them():
    assert stretches([-1, 3, 3, -1, 3, 5, 5]) == [(2, 3, 4, 3), (5, 5, 6, 3), (6, 7, 7, 5)] and stretches([-1, -1]) == []
    assert prompt("BRIEF", "", 7, [(2, 4, "cross the wooden bridge"), (6, 7, "ride the lift")]) == "BRIEF\n" + BODY.replace("N frames", "7 frames") + '\nTOLD:\n- frames 2-4: "cross the wooden bridge"\n- frames 6-7: "ride the lift"'
    assert prompt("BRIEF", "note", 3, []) == "BRIEF\n" + HEAD + "note\n" + BODY.replace("N frames", "3 frames") + "\nTOLD: nothing."


class Hearer(Teller):
    def __init__(self, rule):
        super().__init__(lambda m: [(1, m)])
        self.rule, self.texts = rule, []

    def ask(self, text, frames, **kw):
        self.texts.append(text)
        listed = [(int(a), int(b)) for a, b in re.findall(r"\n- frames (\d+)-(\d+):", text)]
        f = Future()
        f.set_result(super().ask(text, frames, **kw).result() | {"told": [{"from": p, "to": q, "done": d} for (p, q), d in zip(listed, self.rule(listed))] + [{"from": 99, "to": 100, "done": 99}]})
        return f


def heard(tmp_path=None, shuffle=False, seed=0):
    words = Phrases()
    words.ids(["cross the wooden bridge", "ride the lift", "pound the post"])
    rp = filled(ticks=600, cap=1000, n=1, cmd=lambda t: -1 if t < 100 else 0 if t < 250 else 1 if t < 400 else 2)
    rv = Review(Hearer(lambda listed: [listed[0][1], 0, listed[2][1] + 3]), "", 1, ("A", "B"), d=16, ring=rp, words=words, archive=tmp_path, shuffle=shuffle, seed=seed)
    rv.review(0, 0, rows_from(0, 60), None, 0.0)
    return rv, rp


def test_a_review_lists_the_commands_shown_at_its_key_frames_and_writes_each_valid_judgment_into_the_ring_with_an_earlier_arrival_kept_over_a_later_command(tmp_path):
    rv, rp = heard(tmp_path)
    t, text = rv.s2.asked[0], rv.s2.texts[0]
    cmds = [-1 if x < 100 else 0 if x < 250 else 1 if x < 400 else 2 for x in t]
    (p0, l0, q0, _), (p1, l1, q1, _), (p2, l2, q2, _) = stretches(cmds)
    assert text.endswith(f'\nTOLD:\n- frames {p0}-{q0}: "cross the wooden bridge"\n- frames {p1}-{q1}: "ride the lift"\n- frames {p2}-{q2}: "pound the post"') and q0 == l0 + 1 == p1
    want = torch.full((600,), -1, dtype=torch.int8)
    want[100:400] = 0
    want[t[q0 - 1]] = 1
    assert t[q0 - 1] >= 250 and torch.equal(rp.told[:600, 0], want) and (rv.stats()["told_ranges"], rv.stats()["told_done"]) == (2, 1)
    assert json.loads(str(np.load(tmp_path / "0000000.npz")["told"])) == [[p0, q0, "cross the wooden bridge"], [p1, q1, "ride the lift"], [p2, q2, "pound the post"]]


def test_a_shuffled_review_moves_its_judgments_between_the_listed_commands():
    got = set()
    for seed in range(8):
        rv, rp = heard(shuffle=True, seed=seed)
        ones = (rp.told[:600, 0] == 1).nonzero().flatten().tolist()
        assert rv.stats()["told_done"] == 1 and len(ones) == 1
        got.add(int(rp.told[399, 0]))
    assert got == {0, -1}


def told_batch(learner, rp, groups):
    b = blank(learner, rp)
    b["pad"][:] = torch.tensor([2, 0], dtype=torch.int8)
    b["gdid"][:], b["gcmd"][:], b["told"][:] = -1, -1, -1
    for cols, gcmd, told in groups:
        b["gcmd"][:, cols], b["told"][:, cols] = torch.tensor(gcmd, dtype=torch.int32)[:, None], torch.tensor(told, dtype=torch.int8)[:, None]
    return b


def test_told_rows_train_the_goal_critic_under_the_shown_command_on_judged_ticks_until_its_arrival_failures_included():
    net, rp, learner = toy()
    star(copy.deepcopy(net), 500, 8, rp)
    learner.words, learner.drop = SimpleNamespace(vectors=F.normalize(torch.randn(3, net.text), dim=-1)), 0.0
    B, bu, tr, L = learner.B, learner.burn, learner.train, learner.L
    one = [-1] * bu + [0] * 6 + [1] + [-1] * (L - bu - 7)
    two = [-1] * bu + [0] * 4 + [-1] * 4 + [0] * (L - bu - 8)
    b = told_batch(learner, rp, [(slice(0, B // 2), [2] * L, one), (slice(B // 2, B), [2] * (bu + 4) + [-1] * 4 + [2] * (L - bu - 8), two)])
    g, mode, arrived, kind, text, src = learner.context(b)
    assert bool((src == 2).all()) and bool((mode[B:] == 1).all()) and torch.allclose(text[B:], learner.G[2].expand(B, -1)) and not text[:B].any() and not g.any()
    assert arrived[:, B:B + B // 2].float().mean(1).tolist() == [0.0] * (bu + 6) + [1.0] * (L - bu - 6) and not arrived[:, B + B // 2:].any()
    q, leaf = net.q, []
    net.q = lambda h, a, c, critics=None: q(h, a, c, critics) if critics is not None else leaf.append(torch.zeros(*a.shape[:-1], 2, 4, len(net.bins), requires_grad=True)) or leaf[0]
    learner.context = lambda b: (g, mode, arrived, kind, text, src)
    learner.losses(b)[0].backward()
    fit = leaf[0].grad.abs().sum((-3, -1))[..., 1] > 0
    assert not fit[:, :B].any() and fit[:, B:B + B // 2].float().mean(1).tolist() == [1.0] * 6 + [0.0] * (tr - 6)
    assert fit[:, B + B // 2:].float().mean(1).tolist() == [1.0] * 4 + [0.0] * 4 + [1.0] * (tr - 8)


def test_a_row_with_a_judged_command_and_a_hindsight_phrase_trains_one_of_them_at_even_odds():
    net, rp, learner = toy()
    star(copy.deepcopy(net), 500, 8, rp)
    learner.words, learner.B = SimpleNamespace(vectors=F.normalize(torch.randn(3, net.text), dim=-1)), 400
    b = told_batch(learner, rp, [(slice(None), [1] * learner.L, [0] * learner.L)])
    b["gdid"][:] = 0
    src = learner.context(b)[5]
    said, heard_, none = float((src == 1).float().mean()), float((src == 2).float().mean()), float((src == 0).float().mean())
    assert 0.33 < said < 0.47 and 0.33 < heard_ < 0.47 and 0.12 < none < 0.28


def obeyed(comply, var=0.01):
    net, rp, learner = toy()
    star(copy.deepcopy(net), 500, 8, rp)
    learner.words, learner.drop, learner.comply, learner.var[1] = SimpleNamespace(vectors=F.normalize(torch.randn(3, net.text), dim=-1)), 0.0, comply, var
    B, bu, L = learner.B, learner.burn, learner.L
    come = [-1] * (bu + 1) + [0] * 7 + [1] + [-1] * (L - bu - 9)
    never = [-1] * (bu + 1) + [0] * (L - bu - 1)
    b = told_batch(learner, rp, [(slice(0, 4), [1] * L, come), (slice(4, 8), [1] * L, never), (slice(8, 12), [1] * L, [-1] * L)])
    learner.target = [lambda x: twohot(torch.tensor([0.0, -0.5, 0.0, 0.0]).expand(*x.shape[:-1], 4), net.bins).log().flatten(-2)] * 2
    x = torch.full((learner.train, 2 * B), -1.0, requires_grad=True)
    net.logps = lambda *a: x[..., None]
    loss, stats = learner.losses(b)
    loss.backward()
    return -x.grad * x.numel(), stats, learner


def test_compliance_adds_the_goal_streams_advantage_under_the_shown_command_on_its_judged_explore_ticks_and_nowhere_else():
    w, stats, learner = obeyed(1.0)
    B = learner.B
    assert torch.allclose(w[:, :B], torch.ones(learner.train, B)) and torch.allclose(w[:, B + 8:], torch.ones(learner.train, B - 8))
    assert torch.allclose(w[0, B:B + 8], torch.ones(8)) and bool((w[1:7, B:B + 4] > 1.3).all()) and bool((w[1:7, B + 4:B + 8] < 0.95).all())
    assert float(w[6, B]) == pytest.approx(math.exp(-0.01 + 0.5 * (1 - GAMMA[1]) + GAMMA[1] * 0.95 * 0.49), rel=1e-3)
    assert float(stats["obey"]) > 0 and torch.allclose(obeyed(0.0)[0], torch.ones_like(w)) and torch.allclose(obeyed(1.0, var=0.0)[0], torch.ones_like(w))


def memory_sample(self, B, L, ahead, skip=0, later=(10, 1200), hot=0.25, margin=32):
    with self.lock:
        lo, hi, head, cap, n = max(self.lo, self.head - self.cap) + 1 + margin, self.head - L, self.head, self.cap, self.n
        if hi < lo:
            return None
        s, e = torch.randint(lo, hi + 1, (B,)), torch.randint(n, (B,))
        nz, m = [x.nonzero() for x in (self.r_task, self.r_rev) if x.any()], int(hot * B)
        if nz and m:
            nz = torch.cat([x[torch.randint(len(x), (m,))] for x in nz])[torch.randperm(m * len(nz))[:m]]
            t = head - 1 - (head - 1 - nz[:, 0]) % cap
            a, b = torch.maximum(t - L + 1, torch.tensor(lo)), torch.minimum(t - skip - 1, torch.tensor(hi))
            ok = a <= b
            s[:m] = torch.where(ok, a + (torch.rand(m) * (b - a + 1).clamp(min=1)).long(), s[:m])
            e[:m] = torch.where(ok, nz[:, 1], e[:m])
    t = s[None] + torch.arange(L + ahead)[:, None]
    idx = (t % cap) * n + e
    row = lambda f, i: getattr(self, f).flatten(0, 1).index_select(0, i.flatten()).view(*i.shape, *getattr(self, f).shape[2:])
    t0 = s + skip
    tt = t0[:, None] + torch.arange(1, later[1] + 1)
    stop = row("first", (tt % cap) * n + e[:, None]) | (tt >= head)
    kmax = torch.where(stop.any(1), stop.int().argmax(1), later[1])
    k = torch.minimum((later[0] * (later[1] / later[0]) ** torch.rand(B)).long(), kmax)
    out = {f: row(f, idx) for f in ("pad", "first")} | {f: row(f, idx[:L]) for f in ("counts", "r_task", "r_nov", "r_rev", "gdid", "gcmd", "told")}
    out |= {"ok": t < head, "pad0": row("pad", ((s - 1) % cap) * n + e), "hind": kmax > 0}
    cuts = out["first"].any(-1).nonzero().flatten().tolist()
    i, w, g = move(torch.cat([idx.flatten(), (s % cap) * n + e, ((t0 + k) % cap) * n + e]), self.dev).split([idx.numel(), B, B])
    out = {f: move(v, self.to) for f, v in (out | {"cls": row("cls", i.view(idx.shape)), "tok": row("tok", i.view(idx.shape)[:L]), "h": row("h", w), "goal": row("cls", g)}).items()}
    return out | {"cuts": cuts}


@pytest.mark.parametrize("cap,ticks", [(45, 36), (41, 65), (1400, 1701)])
@pytest.mark.parametrize("hot", [0.0, 0.25, 1.0])
def test_disk_sample_is_identical_to_the_ram_sampler_with_the_same_rng(tmp_path, cap, ticks, hot):
    torch.manual_seed(5)
    rp = Replay(3, cap, (5, 2), grid=(1, 2), k=2, d=4, hid=3, frames=tmp_path / "frames.npy")
    for t in range(ticks):
        rp.add(t, torch.randint(-127, 128, (3, 1, 2, 2), dtype=torch.int8), torch.randn(3, 4), torch.randint(0, 2, (3, 2)), torch.randn(3, 8), torch.rand(3) < 0.1,
               torch.randn(3) * (torch.rand(3) < 0.2), torch.arange(3) + 3.0 * t, torch.randn(3, 3), torch.full((3,), 2), None)
    for e in range(3):
        rp.credit(e, [max(0, ticks - cap), ticks - 10, ticks - 1], [0.0, 1.0, -2.0])
        rp.segment(e, ticks - 20, ticks - 5, 7)
        rp.judge(e, ticks - 20, ticks - 5, 2, ticks - 7)
    rp.writer.submit(lambda: None).result()
    ram = SimpleNamespace(**{f: getattr(rp, f).clone().contiguous() for f in set(rp.fields) | set(HOST)},
                          lock=threading.Lock(), lo=rp.lo, head=rp.head, cap=cap, n=3, dev=torch.device("cpu"), to=torch.device("cpu"))
    state = torch.random.get_rng_state()
    expected = memory_sample(ram, 64, 8, 5, skip=2, later=(1, 19), hot=hot, margin=0)
    after = torch.random.get_rng_state()
    torch.random.set_rng_state(state)
    got = rp.sample(64, 8, 5, skip=2, later=(1, 19), hot=hot, margin=0)
    assert torch.equal(torch.random.get_rng_state(), after)
    assert got.keys() == expected.keys()
    for f in got:
        assert got[f] == expected[f] if f == "cuts" else torch.equal(got[f], expected[f]), f
    assert rp.maps["tok"].shape == (3, cap, 1, 2, 2) and rp.dev.type == "cpu"
    assert all(not np.shares_memory(getattr(rp, f).numpy(), rp.maps[f]) for f in HOST)
    rp.close()


def test_add_invalidates_stamps_before_columns_and_overwrite_removes_hot_ticks(tmp_path, monkeypatch):
    rp = ring(tmp_path)
    for t in range(20):
        rp.add(t, torch.full((2, 2, 3, 4), t, dtype=torch.int8), torch.full((2, 8), t), torch.zeros(2, 2), torch.zeros(2, 8), torch.zeros(2, dtype=torch.bool),
               torch.zeros(2), torch.full((2,), t), torch.zeros(2, 16), torch.full((2,), -1), None)
    rp.settle([(0, 0, 2)])
    rp.credit(1, [-1, 0], [0.0, 1.0])
    assert rp.hot_counts.sum() == 2
    copy = torch.Tensor.copy_
    pointers = {getattr(rp, f)[0].data_ptr() for f in rp.fields if f in HOST}
    seen = []

    def checked(dst, src, *a, **kw):
        if dst.data_ptr() in pointers:
            seen.append(int(rp.stamp[0]))
        return copy(dst, src, *a, **kw)

    monkeypatch.setattr(torch.Tensor, "copy_", checked)
    rp.add(20, torch.zeros(2, 2, 3, 4, dtype=torch.int8), torch.zeros(2, 8), torch.zeros(2, 2), torch.zeros(2, 8), torch.zeros(2, dtype=torch.bool),
           torch.zeros(2), torch.full((2,), 20), torch.zeros(2, 16), torch.full((2,), -1), None)
    assert seen == [-1] * len(pointers) and rp.stamp[0] == 20 and rp.hot_counts.sum() == 0
    assert rp.settle([(0, 0, 9)])[0] == -1 and rp.r_task.sum() == 0
    rp.settle([(1, 19, 1)])
    rp.r_task[19, 1] = 0
    assert rp.heated(0, 4) is None and rp.hot_counts.sum() == 0
    rp.close()


def test_a_window_overwritten_during_pread_is_resampled(tmp_path, monkeypatch):
    rp = Replay(1, 30, (5, 2), grid=(1, 1), k=2, d=4, hid=3, frames=tmp_path / "frames.npy")

    def add(t):
        rp.add(t, torch.full((1, 1, 1, 2), t, dtype=torch.int8), torch.full((1, 4), t), torch.zeros(1, 2), torch.zeros(1, 8), torch.zeros(1, dtype=torch.bool),
               torch.zeros(1), torch.full((1,), t), torch.zeros(1, 3), torch.full((1,), -1), None)

    for t in range(30):
        add(t)
    import weakref

    gather, calls, buffers = rp.gather, [], []

    def racing(*args):
        out = gather(*args)
        if len(calls) % 4 == 0:
            assert all(ref() is None for ref in buffers)
            buffers.append(weakref.ref(out))
            if len(calls) < 12:
                for t in range(rp.head, rp.head + 30):
                    add(t)
        calls.append(args[0])
        return out

    monkeypatch.setattr(rp, "gather", racing)
    got = rp.sample(16, 6, 3, later=(1, 9), margin=0)
    assert len(calls) == 16 and got["r_nov"].min() >= 91
    assert torch.equal(got["cls"][..., 0][got["ok"]], (got["r_nov"][0] + torch.arange(9)[:, None])[got["ok"]].half())
    rp.close()


@pytest.mark.parametrize("legacy,cap", [(True, 11), (True, 20), (True, 27), (False, 11), (False, 27)])
def test_migration_relocates_retained_absolute_ticks_then_refills_once(tmp_path, legacy, cap, monkeypatch):
    net = small((5, 2))
    net.tokens.fit(torch.randn(500, 8))
    rp, rng = ring(tmp_path, tokens=net.tokens), np.random.default_rng(12)
    for t in range(7, 43):
        jp = pictures(rng)
        rp.add(t, torch.zeros(2, 2, 3, 4, dtype=torch.int8), torch.zeros(2, 8), torch.randint(0, 2, (2, 2)), torch.randn(2, 8), torch.full((2,), t % 5 == 0),
               torch.full((2,), float(t == 30)), torch.full((2,), t), torch.zeros(2, 16), torch.full((2,), 7), jp)
    rp.credit(1, [25, 40], [0.0, 1.0])
    rp.segment(0, 27, 39, 8)
    rp.judge(1, 24, 39, 7, 36)
    rp.writer.submit(lambda: None).result()
    want = {f: getattr(rp, f).clone() for f in (*HOST, "tok", "cls", "h")}
    jpg = rp.jpg.copy()
    if legacy:
        torch.save({f: want[f] for f in HOST} | {"lo": rp.lo, "head": rp.head}, tmp_path / "replay.pt")
        np.save(tmp_path / "frames.npy", jpg)
        rp.writer.submit(lambda: None).result()
        np.save(tmp_path / "frames.tick.npy", rp.stamp)
        rp.close()
    else:
        rp.save(tmp_path / "replay.pt")
    rp.close()
    back = ring(tmp_path, cap=cap, tokens=net.tokens)
    assert back.load(tmp_path / "replay.pt") == legacy
    if legacy:
        assert not back.tok.any()
    if legacy and cap == 11:
        with monkeypatch.context() as patch:
            patch.setattr(back, "frame", lambda *a: (_ for _ in ()).throw(RuntimeError("refill interrupted")))
            with pytest.raises(RuntimeError, match="interrupted"):
                back.refill(eyes, net)
        back.close()
        back = ring(tmp_path, cap=cap, tokens=net.tokens)
        assert back.load(tmp_path / "replay.pt") and (tmp_path / "frames.npy").exists()
    ticks = list(range(max(23, 43 - cap), 43))
    assert max(back.lo, back.head - cap) == ticks[0]
    for t in ticks:
        assert back.stamp[t % cap] == t
        assert all(torch.equal(getattr(back, f)[t % cap], x[t % 20]) for f, x in want.items() if f in HOST or not legacy)
        assert all(np.array_equal(back.jpg[t % cap, e, :int(back.size[t % cap, e])], jpg[t % 20, e, :int(want["size"][t % 20, e])]) for e in range(2))
    read, frame = [], back.frame
    back.frame = lambda t, e: read.append(t) or frame(t, e)
    assert (back.refill(eyes, net, chunk=4) > 0) == legacy
    assert sorted(set(read)) == (sorted(t % cap for t in ticks) if legacy else [])
    if legacy:
        for t in ticks:
            patches, cls = eyes(np.stack([frame(t, e) for e in range(2)]))
            assert torch.equal(back.tok[t % cap], net.tokens.encode(patches)) and torch.equal(back.cls[t % cap], cls)
    back.save(tmp_path / "replay.pt")
    back.close()
    again = ring(tmp_path, cap=cap, tokens=net.tokens)
    assert not again.load(tmp_path / "replay.pt") and again.refill(lambda _: pytest.fail("refilled twice"), net) == 0
    assert all(torch.equal(getattr(again, f), getattr(back, f)) for f in (*HOST, "tok", "cls", "h"))
    rp.close()
    back.close()
    again.close()


def test_replay_refuses_a_different_pca_and_insufficient_disk_and_reserves_every_column(tmp_path, monkeypatch):
    import couch.agent.replay as replay

    net = small((5, 2))
    net.tokens.fit(torch.randn(500, 8))
    rp = ring(tmp_path, cap=200, tokens=net.tokens)
    assert all(p.stat().st_blocks * 512 >= p.stat().st_size for p in rp.directory.iterdir())
    rp.save(tmp_path / "replay.pt")
    rp.close()
    net.tokens.mean.add_(1)
    with pytest.raises(ValueError, match="PCA identity differs"):
        ring(tmp_path, tokens=net.tokens)
    with pytest.raises(ValueError, match="PCA identity differs"):
        rp.load(tmp_path / "replay.pt")
    monkeypatch.setattr(replay.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(ValueError, match="reduce --cap"):
        ring(tmp_path / "full")
    rp.close()


def test_checkpoint_flush_runs_off_the_controller_and_final_labels_are_flushed(tmp_path, monkeypatch):
    import couch.agent.play as play

    net, rp = small((5, 2)), ring(tmp_path)
    net.tokens.fit(torch.randn(500, 8))
    entered, release, calls, threads, now = threading.Event(), threading.Event(), [], [], [0.0]
    save, controller, fsync, synced = rp.save, threading.get_ident(), os.fsync, []

    def sync(fd):
        synced.append(threading.get_ident())
        fsync(fd)

    monkeypatch.setattr(os, "fsync", sync)

    def blocked(path, wait=True):
        if not wait:
            return save(path, wait=False)
        threads.append(threading.get_ident())
        entered.set()
        assert release.wait(3)
        save(path)

    def step(pad):
        calls.append(pad)
        now[0] += 61
        if len(calls) == 3:
            assert entered.wait(3)
            release.set()
            (tmp_path / "STOP").touch()
        return np.zeros((2, 32, 48, 3), np.uint8)

    learner = SimpleNamespace(net=copy.deepcopy(net), lock=threading.Lock(), busy=threading.Lock(), state=lambda: {}, begin=lambda: None, close=lambda: None,
                              behind=lambda _: False, stats=lambda: {})
    env = SimpleNamespace(n=2, frame_hw=(32, 48), factors=[5, 2], step=step, dones=lambda: np.ones(2, bool), live=lambda: np.ones(2, bool))
    monkeypatch.setattr(rp, "save", blocked)
    monkeypatch.setattr(play, "Eyes", lambda *a, **kw: eyes)
    monkeypatch.setattr(play, "time", SimpleNamespace(time=lambda: now[0], sleep=lambda _: None))
    assert play.fly(env, tmp_path, 10, net, Reward(2, Fake(2), {"stars": "objective"}), tiny(2), learner, rp, save=tmp_path / "policy.pt", snap=0, device="cpu")["ticks"] == 2
    assert len(threads) >= 2 and all(t != controller for t in threads)
    assert synced and all(t != controller for t in synced)
    assert torch.load(tmp_path / "replay.pt", weights_only=False)["head"] == 2
    rp.close()



def test_appends_do_not_retry_masked_future_rows(tmp_path, monkeypatch):
    rp = ring(tmp_path, cap=40)
    def add(t):
        rp.add(t, torch.full((2, 2, 3, 4), t, dtype=torch.int8), torch.full((2, 8), t), torch.zeros(2, 2), torch.zeros(2, 8), torch.zeros(2, dtype=torch.bool),
               torch.zeros(2), torch.full((2,), t), torch.zeros(2, 16), torch.full((2,), -1), None)
    for t in range(30):
        add(t)
    gather, calls = rp.gather, []
    def racing(*args):
        out = gather(*args)
        if not calls:
            add(30)
        calls.append(args[0])
        return out
    monkeypatch.setattr(rp, "gather", racing)
    got = rp.sample(64, 8, 20, later=(1, 10), margin=0)
    assert len(calls) == 4 and (~got["ok"]).any()
    rp.close()


def test_staged_features_and_jpegs_are_readable_while_the_writer_is_blocked(tmp_path, monkeypatch):
    rp = ring(tmp_path, cap=40)
    entered, release, write = threading.Event(), threading.Event(), rp.write
    def blocked(*args):
        entered.set()
        assert release.wait(5)
        write(*args)
    monkeypatch.setattr(rp, "write", blocked)
    jpgs = pictures(np.random.default_rng(2))
    try:
        for t in range(30):
            rp.add(t, torch.full((2, 2, 3, 4), t, dtype=torch.int8), torch.full((2, 8), t), torch.zeros(2, 2), torch.zeros(2, 8), torch.zeros(2, dtype=torch.bool),
                   torch.zeros(2), torch.full((2,), t), torch.zeros(2, 16), torch.full((2,), -1), jpgs)
        assert entered.wait(3) and len(rp.pending) == 30
        got = rp.sample(16, 8, 0, later=(1, 10), margin=0)
        assert torch.equal(got["tok"][..., 0, 0, 0].float(), got["r_nov"])
        assert torch.equal(got["cls"][..., 0].float(), got["r_nov"])
        assert np.array_equal(rp.frame(29, 0), decode(jpgs[0]))
        ticks, frames, cls = rp.span(0, 10, 20, 2)
        assert ticks == [10, 12, 14, 16, 18] and cls[:, 0].tolist() == ticks and len(frames) == 5
    finally:
        release.set()
        rp.close()


def interrupt_replay(path, change):
    import couch.agent.replay as replay

    rp, jpgs = ring(path, cap=40), pictures(np.random.default_rng(2))
    def add(t):
        rp.add(t, torch.full((2, 2, 3, 4), t, dtype=torch.int8), torch.full((2, 8), t), torch.full((2, 2), t % 2), torch.full((2, 8), t / 32), torch.full((2,), t == 0),
               torch.zeros(2), torch.full((2,), t), torch.full((2, 16), t), torch.full((2,), 7), jpgs)
    for t in range(30):
        add(t)
    rp.settle([], [0, 0])
    rp.save(path / "replay.pt")
    if change == "labels":
        rp.credit(0, [18, 22], [0.0, -1.0])
        rp.segment(1, 15, 24, 8)
        rp.judge(1, 15, 24, 7, 23)
    else:
        add(30)
        saved = replay.store
        def stop(state, target):
            if change == "after":
                saved(state, target)
            os._exit(23)
        if change != "drained":
            replay.store = stop
        rp.settle([(0, 30, 1)], [1, 0])
    rp.writer.submit(os._exit, 23).result()


@pytest.mark.parametrize("change", ["labels", "before", "after", "drained"])
def test_late_labels_and_post_checkpoint_payment_survive_process_interruptions(tmp_path, change):
    process = multiprocessing.get_context("spawn").Process(target=interrupt_replay, args=(tmp_path, change))
    process.start()
    process.join(30)
    if process.is_alive():
        process.kill()
        process.join()
    assert process.exitcode == 23
    for _ in range(2):
        back = ring(tmp_path, cap=40)
        assert not back.load(tmp_path / "replay.pt")
        paid, tick = change in ("after", "drained"), 30
        assert back.head == 30 + paid and back.ledger == [int(paid), 0] and back.r_task.sum() == int(paid)
        if change == "labels":
            assert torch.equal(back.r_rev[19:23, 0], torch.full((4,), -0.25)) and back.hot_counts.sum() == 4
            assert (back.gdid[15:25, 1] == 8).all() and (back.told[15:23, 1] == 0).all() and back.told[23, 1] == 1 and back.told[24, 1] == -1
        if paid:
            assert back.r_task[tick, 0] == 1 and back.hot_counts.sum() == 1 and back.stamp[tick] == tick
            assert (back.tok[tick] == tick).all() and (back.cls[tick] == tick).all() and (back.h[tick] == tick).all() and (back.counts[tick] == tick / 32).all()
            assert np.array_equal(back.frame(tick, 0), decode(pictures(np.random.default_rng(2))[0]))
            torch.manual_seed(0)
            assert back.sample(64, 8, 0, later=(1, 10), hot=1.0, margin=0)["r_task"].sum(0).eq(1).all()
        back.save(tmp_path / "replay.pt")
        back.close()


def test_vocabulary_is_durable_before_ids_are_published_and_an_older_checkpoint_keeps_the_prefix(tmp_path, monkeypatch):
    from couch.agent.words import Words
    import couch.agent.words as words

    model = SimpleNamespace()
    model.to, model.eval = lambda _: model, lambda: model
    monkeypatch.setattr(words.AutoTokenizer, "from_pretrained", lambda _: None)
    monkeypatch.setattr(words.AutoModel, "from_pretrained", lambda *a, **kw: SimpleNamespace(language_model=model))
    monkeypatch.setattr(Words, "embed", lambda self, texts: torch.ones(len(texts), self.dim))
    journal = tmp_path / "words.pt"
    w = Words("cpu", dim=4, journal=journal)
    assert w.ids(["cross the bridge"]) == [0]
    old, save = w.state(), words.store
    def checked(state, path):
        assert w.texts == ["cross the bridge"] and "reach the platform" not in w.index
        save(state, path)
    with monkeypatch.context() as patch:
        patch.setattr(words, "store", checked)
        assert w.ids(["reach the platform"]) == [1]
    back = Words("cpu", dim=4, journal=journal)
    back.load(old)
    assert back.texts == ["cross the bridge", "reach the platform"] and back.ids(["reach the platform"]) == [1]
    with pytest.raises(ValueError, match="phrase IDs"):
        back.load({"texts": ["different meaning"]})
    with monkeypatch.context() as patch:
        patch.setattr(words, "store", lambda *a: (_ for _ in ()).throw(OSError("interrupted vocabulary")))
        with pytest.raises(OSError, match="interrupted"):
            back.ids(["new phrase"])
    assert len(back.texts) == 2 and "new phrase" not in back.index
    back.ids([f"phrase {i}" for i in range(300)])
    def interrupted(self, texts):
        if texts[0] == "phrase 254":
            raise OSError("interrupted restore")
        return torch.ones(len(texts), self.dim)
    monkeypatch.setattr(Words, "embed", interrupted)
    with pytest.raises(OSError, match="restore"):
        Words("cpu", dim=4, journal=journal)
    assert len(torch.load(journal, weights_only=False)["texts"]) == 302


def test_a_cold_feature_read_does_not_hold_the_controller_lock(tmp_path, monkeypatch):
    rp = filled(ticks=30, cap=40)
    entered, release, pread, errors = threading.Event(), threading.Event(), os.pread, []
    def blocked(*args):
        entered.set()
        assert release.wait(5)
        return pread(*args)
    def sample():
        try:
            rp.sample(16, 8, 2, later=(1, 10), margin=0)
        except Exception as exc:
            errors.append(exc)
    monkeypatch.setattr("couch.agent.replay.os.pread", blocked)
    worker = threading.Thread(target=sample)
    worker.start()
    try:
        assert entered.wait(3)
        rp.add(30, torch.zeros(2, 1, 1, 2, dtype=torch.int8), torch.zeros(2, 4), torch.zeros(2, 2), torch.zeros(2, 8), torch.zeros(2, dtype=torch.bool),
               torch.zeros(2), torch.zeros(2), torch.zeros(2, 3), torch.full((2,), -1), None)
        assert rp.head == 31
    finally:
        release.set()
        worker.join(5)
        rp.close()
    assert not worker.is_alive() and not errors


def test_a_checkpoint_cannot_pair_new_host_rows_with_old_feature_stamps(tmp_path, monkeypatch):
    rp = ring(tmp_path)
    def add(t):
        rp.add(t, torch.full((2, 2, 3, 4), t, dtype=torch.int8), torch.full((2, 8), t), torch.zeros(2, 2), torch.zeros(2, 8), torch.zeros(2, dtype=torch.bool),
               torch.zeros(2), torch.full((2,), t), torch.zeros(2, 16), torch.full((2,), -1), None)
    for t in range(30):
        add(t)
    from couch.agent.replay import store as save
    def racing(state, path):
        for t in range(30, 35):
            add(t)
        assert rp.maps["stamp"][10] == 10 and rp.maps["r_nov"][10, 0] == rp.cls[10, 0, 0] == 10
        save(state, path)
    with monkeypatch.context() as patch:
        patch.setattr("couch.agent.replay.store", racing)
        rp.save(tmp_path / "replay.pt")
    rp.writer.submit(lambda: None).result()
    rp.close()
    back = ring(tmp_path)
    back.load(tmp_path / "replay.pt")
    assert (back.lo, back.head) == (15, 30)
    assert all(back.r_nov[t % 20, 0] == t and back.cls[t % 20, 0, 0] == t for t in range(15, 30))
    rp.close()
    back.close()


def test_failed_reservation_removes_partial_migration_and_the_source_resumes(tmp_path, monkeypatch):
    rp = ring(tmp_path)
    rp.save(tmp_path / "replay.pt")
    source = rp.directory
    rp.close()
    allocate = os.posix_fallocate
    def full(fd, offset, size):
        if os.readlink(f"/proc/self/fd/{fd}").endswith("/jpg.npy"):
            raise OSError(errno.ENOSPC, "reservation full")
        allocate(fd, offset, size)
    with monkeypatch.context() as patch:
        patch.setattr(os, "posix_fallocate", full)
        with pytest.raises(OSError, match="reservation full") as error:
            ring(tmp_path, cap=30)
        assert error.value.errno == errno.ENOSPC
    assert list(tmp_path.glob("replay-*")) == [source]
    back = ring(tmp_path)
    assert not back.load(tmp_path / "replay.pt") and back.directory == source
    back.close()


def abandon_migration(path):
    rp = ring(path, cap=30)
    rp.load(path / "replay.pt")
    os._exit(23)


def test_unadopted_stores_are_removed_on_close_and_after_a_crash_with_an_active_store_protected(tmp_path):
    rp = ring(tmp_path)
    rp.save(tmp_path / "replay.pt")
    source = rp.directory
    with pytest.raises(ValueError, match="already open"):
        ring(tmp_path, cap=30)
    assert source.exists()
    rp.close()
    for _ in range(2):
        bench = ring(tmp_path, cap=30)
        bench.load(tmp_path / "replay.pt")
        bench.close()
        assert list(tmp_path.glob("replay-*")) == [source]
    process = multiprocessing.get_context("spawn").Process(target=abandon_migration, args=(tmp_path,))
    process.start()
    process.join(30)
    if process.is_alive():
        process.kill()
        process.join()
    assert process.exitcode == 23 and len(list(tmp_path.glob("replay-*"))) == 2
    back = ring(tmp_path)
    assert list(tmp_path.glob("replay-*")) == [source] and not back.load(tmp_path / "replay.pt")
    back.close()


def interrupt_fly(path, fresh):
    import couch.agent.play as play

    net, now, calls = small((5, 2)), [0.0], [0]
    net.tokens.need = 1
    if not fresh:
        net.tokens.fit(torch.randn(500, 8))
        net.save(path / "policy.pt")
    rp = ring(path, tokens=net.tokens)
    rp.ledger = [-1.0, -1.0]
    learner = Learner(copy.deepcopy(net), rp, **KW)
    learner.begin = lambda: None
    def step(pad):
        calls[0] += 1
        now[0] += 31
        if calls[0] == 3:
            rp.credit(0, [-1, 0], [0.0, 1.0])
            rp.segment(1, 0, 0, 0)
        if calls[0] == 5:
            rp.writer.submit(lambda: None).result()
            os._exit(23)
        return np.arange(2 * 32 * 48 * 3, dtype=np.uint8).reshape(2, 32, 48, 3)
    play.Eyes = lambda *a, **kw: eyes
    play.time = SimpleNamespace(time=lambda: now[0], sleep=lambda _: None)
    env = SimpleNamespace(n=2, frame_hw=(32, 48), factors=[5, 2], step=step, dones=lambda: np.ones(2, bool), live=lambda: np.ones(2, bool))
    play.fly(env, path, 10, net, Reward(2, Fake(2), {"stars": "objective"}), tiny(2), learner, rp, save=path / "policy.pt", device="cpu")


@pytest.mark.parametrize("fresh", [False, True])
def test_minute_meta_keeps_rows_and_late_labels_after_a_hard_crash_before_the_first_periodic_policy_save(tmp_path, fresh):
    process = multiprocessing.get_context("spawn").Process(target=interrupt_fly, args=(tmp_path, fresh))
    process.start()
    process.join(30)
    if process.is_alive():
        process.kill()
        process.join()
    assert process.exitcode == 23
    net = Policy.load(tmp_path / "policy.pt")
    back = ring(tmp_path, tokens=net.tokens)
    assert not back.load(tmp_path / "replay.pt") and back.head == 3
    assert back.r_rev[0, 0] == 1 and back.gdid[0, 1] == 0
    if fresh:
        assert torch.load(tmp_path / "policy.pt", weights_only=False)["clock"]["tick"] == 0
    back.close()


def test_resume_refuses_phrase_ids_above_the_loaded_vocabulary(tmp_path):
    rp = ring(tmp_path)
    rp.add(0, torch.zeros(2, 2, 3, 4, dtype=torch.int8), torch.zeros(2, 8), torch.zeros(2, 2), torch.zeros(2, 8), torch.ones(2, dtype=torch.bool),
           torch.zeros(2), torch.zeros(2), torch.zeros(2, 16), torch.full((2,), 3), None)
    rp.segment(0, 0, 0, 4)
    rp.save(tmp_path / "replay.pt")
    for vocab in (0, 4):
        with pytest.raises(ValueError, match="phrase ID 4.*vocabulary"):
            rp.load(tmp_path / "replay.pt", vocab=vocab)
    assert not rp.load(tmp_path / "replay.pt", vocab=5)
    rp.close()


@pytest.mark.parametrize("vocab", [0, 1])
def test_controller_refuses_unknown_commands_even_with_an_empty_vocabulary(tmp_path, monkeypatch, vocab):
    import couch.agent.play as play

    net = small((5, 2))
    net.tokens.fit(torch.randn(500, 8))
    review = SimpleNamespace(command=np.array([vocab, -1]), offer=lambda *a: None, close=lambda: None, state=lambda: {})
    words = SimpleNamespace(vectors=torch.zeros(vocab, net.text))
    env = SimpleNamespace(n=2, frame_hw=(32, 48), factors=[5, 2], step=lambda pad: np.zeros((2, 32, 48, 3), np.uint8), dones=lambda: np.zeros(2, bool), live=lambda: np.ones(2, bool))
    monkeypatch.setattr(play, "Eyes", lambda *a, **kw: eyes)
    with pytest.raises(ValueError, match="Command phrase ID.*vocabulary"):
        play.fly(env, tmp_path, 1, net, Reward(2, Fake(2), {"stars": "objective"}), review=review, words=words, device="cpu")


def test_a_published_store_survives_a_save_error_after_the_meta_replace(tmp_path, monkeypatch):
    import couch.agent.replay as replay

    rp, store = ring(tmp_path), replay.store
    def fail(state, path):
        store(state, path)
        raise OSError("directory fsync failed")
    with monkeypatch.context() as patch:
        patch.setattr(replay, "store", fail)
        with pytest.raises(OSError, match="directory fsync"):
            rp.save(tmp_path / "replay.pt")
    rp.close()
    back = ring(tmp_path)
    assert back.directory == rp.directory and not back.load(tmp_path / "replay.pt")
    back.close()


def test_the_world_model_predicts_frame_t_plus_k_only_from_pads_that_can_reach_it():
    net, rp, learner = toy()
    star(copy.deepcopy(net), 500, 8, rp)
    b = blank(learner, rp)
    with torch.no_grad():
        y = learner.unroll(b)[5]
        pad = b["pad"].long()
        near = learner.near
        torch.manual_seed(1)
        a = learner.world(y, pad, b["cls"], b["first"], b["ok"])[1]
        torch.manual_seed(1)
        c = learner.world(y, torch.randint_like(pad, 2), b["cls"], b["first"], b["ok"])[1]
    assert float(a["cos_1"]) == float(c["cos_1"]) and float(a[f"cos_{near}"]) != float(c[f"cos_{near}"])


def _script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"s4_{name}", Path(__file__).resolve().parents[2] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bodies_specs():
    from couch.agent.play import bodies
    assert bodies("all", 4).tolist() == [True] * 4
    assert bodies("none", 4).tolist() == [False] * 4 and bodies("", 3).tolist() == [False] * 3
    assert bodies("even", 5).tolist() == [True, False, True, False, True]
    assert bodies("odd", 5).tolist() == [False, True, False, True, False]
    assert bodies("1,3", 5).tolist() == [False, True, False, True, False]
    with pytest.raises(IndexError):
        bodies("7", 4)


def test_drive_writes_s4_arms(tmp_path):
    drive = _script("drive")
    out = drive.s4_arms(SimpleNamespace(envs=4, arm_restart="even", arm_brake="1,3", crl_arms="K,C", seed=0), tmp_path)
    assert out == {"brake": [1, 3], "restart": [0, 2]}
    assert json.load(open(tmp_path / "s4_arms.json")) == out


def test_funnel_two_body_fixture(tmp_path):
    funnel = _script("funnel")
    T, n, IDLE, SWIM = 3000, 2, 0x0C400201, 0x300020C0
    lv, pos = np.full((T, n), 9, np.int16), np.zeros((T, n, 3), np.float32)
    hp, act = np.full((T, n), 0x880, np.int16), np.full((T, n), IDLE, np.uint32)
    pos[:, 0] = (-6558, 1000, 6464)
    pos[300:350, 0], pos[350:400, 0], pos[400:520, 0], pos[520:850, 0] = (1957, 768, 4886), (1000, 768, 3000), (310, 950, 1920), (-2000, 0, -2000)
    lv[:100, 0], lv[850:1100, 0] = 6, 6
    act[455:458, 0], act[458, 0] = funnel.GP, funnel.GP_LAND
    hp[700:, 0], hp[800:, 0] = 0x780, 0x000
    hp[1100:, 0] = 0x880
    pos[:, 1] = (3000, 0, 0)
    act[150:260, 1], hp[200:, 1] = SWIM, 0x780
    (tmp_path / "telem").mkdir()
    np.savez(tmp_path / "telem" / "t00000000.npz", level=lv, pos=pos, health=hp, action=act, stars=np.zeros((T, n), np.int16), has=np.zeros((T, n), bool),
             cam=np.zeros((T, n, 3), np.float32), focus=np.zeros((T, n, 3), np.float32), goal=np.zeros((T, n, 2), np.float32))
    jl = lambda f, rows: (tmp_path / f).write_text("".join(json.dumps(r) + "\n" for r in rows))
    jl("chain.jsonl", [{"kind": "advance", "tick": 310, "env": 0, "why": "verified", "wp": "fence_at_ramp"}])
    jl("events.jsonl", [{"kind": "death", "tick": 815, "env": 0}, {"kind": "hit", "tick": 705, "env": 0}, {"kind": "hit", "tick": 200, "env": 1}])
    jl("experiments.jsonl", [{"kind": "delay", "what": "gap", "env": 0, "tick": 450, "delay": 5}])
    (tmp_path / "s4_arms.json").write_text(json.dumps({"brake": [0]}))
    res, text = funnel.funnel(tmp_path, draw=False)
    assert set(res["arms"]) == {"all", "brake:on", "brake:off"}
    a, b = res["arms"]["brake:on"]["rows"][-1], res["arms"]["brake:off"]["rows"][-1]
    assert (a["death_t"], a["hit_t"], a["fence_own"], a["fence_tel"], a["first_fence"], a["ff900"], a["approach"], a["visits"], a["low_exit"]) == (1, 2, 1, 1, 1, 1, 1, 1, 1)
    assert a["reent_d"] == 25.1 and a["gp:gap4-7"] == 1 and a["fire:gap4-7"] == 1 and a["gp/fire:gap4-7"] == 1 and a["top_land"] == 1
    assert a["death_s"] == 1 and a["hit_s"] == 1 and a["far_east"] == 0 and a["top_s"] == 12.0
    assert b.get("hit_t", 0) == 0 and b.get("hit_s", 0) == 0 and b["far_east"] == 1.0 and b["course"] == 1.0
    assert res["sensed"]["death_precision"] == (1.0, 1) and res["sensed"]["hit_precision"] == (1.0, 1)
    assert (tmp_path / "ALERTS.txt").exists() and (tmp_path / "funnel.txt").exists()



def test_funnel_sensed_window_starts_at_launch(tmp_path):
    funnel = _script("funnel")
    T = 3000
    lv, pos = np.full((T, 1), 9, np.int16), np.zeros((T, 1, 3), np.float32)
    hp, act = np.full((T, 1), 0x880, np.int16), np.full((T, 1), 0x0C400201, np.uint32)
    hp[500:1000], lv[550:1000], hp[2000:], lv[2050:] = 0, 6, 0, 6
    (tmp_path / "telem").mkdir()
    np.savez(tmp_path / "telem" / "t00000000.npz", level=lv, pos=pos, health=hp, action=act, stars=np.zeros((T, 1), np.int16), has=np.zeros((T, 1), bool),
             cam=np.zeros((T, 1, 3), np.float32), focus=np.zeros((T, 1, 3), np.float32), goal=np.zeros((T, 1, 2), np.float32))
    (tmp_path / "events.jsonl").write_text("".join(json.dumps({"kind": "death", "tick": k, "env": 0}) + "\n" for k in (560, 2030)))
    res, _ = funnel.funnel(tmp_path, draw=False)
    assert res["sensed"]["death_recall"] == (0.5, 2) and res["sensed_from"] == 0
    (tmp_path / "log.jsonl").write_text(json.dumps({"tick": 2900, "start_tick": 1500}) + "\n")
    res, text = funnel.funnel(tmp_path, draw=False)
    assert res["sensed"]["death_recall"] == (1.0, 1) and res["sensed"]["death_precision"] == (1.0, 1) and res["sensed_from"] == 1500 and "from tick 1500" in text
