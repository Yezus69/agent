import copy
import importlib.util
import inspect
import itertools
import math
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.learn import Learner, nstep, ranking, reach, shaped, twohot
from couch.agent.novelty import Novelty
from couch.agent.play import Stall, fly
from couch.agent.policy import COUNTERS, W, Policy, counters, symexp, symlog
from couch.agent.replay import Replay, Tokens
from couch.agent.review import BODY, SCHEMA, Review, keyed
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
    y, _ = net.features(tok, prev, cnt, None, first)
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


def filled(ticks=25, cap=10, n=2, boots=()):
    rp = Replay(n, cap, (5, 2), grid=(1, 1), k=2, d=4, hid=3)
    for t in range(ticks):
        rp.add(t, torch.zeros(n, 1, 1, 2, dtype=torch.int8), torch.full((n, 4), float(t)), torch.full((n, 2), t % 5), torch.zeros(n, 8), torch.full((n,), t in boots),
               torch.zeros(n, dtype=torch.bool), torch.zeros(n), torch.full((n,), float(t)), torch.zeros(n, 3), torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool))
    return rp


def test_replay_wraps_and_windows_stay_written():
    rp = filled()
    assert rp.bytes == 2 + 8 + 2 + 16 + 1 + 1 + 4 + 4 + 6 + 1 + 1 and rp.added() == 50
    assert sorted(rp.r_nov[:, 0].tolist()) == list(range(15, 25))
    rp.r_task[0, 1] = 2.0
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
    m = reach(first, ok, 0, torch.arange(1, 10)[:, None].expand(9, 500), torch.arange(500))
    tick = s0 + torch.arange(1, 10)[:, None]
    assert torch.equal(m, ((tick < 20) | (s0 >= 20)) & (tick < 40))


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
    from couch.agent.learn import GAMMA

    gamma, n = torch.tensor(GAMMA), 10
    step, fail = -0.01, -0.01 / (1 - GAMMA[1])
    r, stop, v = torch.full((n, 2, 4), step), torch.zeros(n, 2, 4, dtype=torch.bool), torch.zeros(1, 2, 4)
    r[0, 0, 1], stop[0, 0, 1], stop[n - 1, 1, 1] = fail, True, True
    out = nstep(r, stop, v, gamma, n)[0, :, 1]
    assert float(out[0]) == pytest.approx(fail) and float(out[0]) < float(out[1]) < 0


def test_twohot_symlog_round_trip():
    x = torch.tensor([-20.0, -3.5, -0.013, 0.0, 0.004, 1.0, 7.3, 20.0])
    bins = small().bins
    t = twohot(x, bins)
    assert torch.allclose(t.sum(-1), torch.ones(8)) and int((t > 0).sum(-1).max()) <= 2
    assert torch.allclose(symexp((t * bins).sum(-1)), x, atol=1e-4) and torch.allclose(symexp(symlog(x)), x, atol=1e-5)
    assert float(twohot(torch.tensor([500.0]), bins)[0, -1]) == 1.0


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


def star(net, ticks, tasks, replay=None, shuffle=False, learner=None, pick=0, commit=1, edge=4, n=8, arms=4, depth=2, limit=(24, 24), seed=0):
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
            replay.add(t, tok, cls[pos], act, torch.zeros(n, 8), boot, boot, r, torch.zeros(n), h[0], torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool))
        k = act[:, 0]
        run = torch.where(k == prev[:, 0], run + 1, 1)
        h, prev, go = h2, act, run >= edge
        arm, a, d = k - (k > 2).long(), (pos - 1).clamp(min=0) // depth, (pos - 1).clamp(min=0) % depth + 1
        d = torch.where(pos == 0, (k != 2).long(), torch.where(k == 2, d, torch.where(arm == a, (d + 1).clamp(max=depth), d - 1)))
        pos, run = torch.where(go, torch.where(d == 0, 0, 1 + torch.where(pos == 0, arm, a) * depth + d - 1), pos), torch.where(go, 0, run)
        left -= 1
        boot = (left == 0) | (r > 0) | hit
        if learner is not None and replay.added() >= learner.warm:
            learner.update()
    return wins / max(float(starts[0]), 1), arrivals / max(float(starts[1]), 1)


def toy(seed=0):
    torch.manual_seed(seed)
    net = Policy((5, 2), grid=(2, 3), d=16, k=4, ch=8, emb=32, hid=32, z=16, width=64)
    net.tokens.need = 400
    rp = Replay(8, 4000, (5, 2), grid=(2, 3), k=4, d=16, hid=32)
    learner = Learner(net, rp, device="cpu", B=16, burn=4, train=12, n=5, K=8, near=3, far=(6, 10), later=(2, 20), commit=4, lr=1e-3, warm=400, seed=seed)
    learner.bank = (nn.Identity(), torch.linalg.qr(torch.randn(16, 16, generator=torch.Generator().manual_seed(1)))[0][:9], 0.3)
    return net, rp, learner


def trained(tasks, ticks, updates, seed=0, learner=None):
    net, rp, made = toy(seed)
    learner = learner(net, rp) if learner else made
    behaviour = copy.deepcopy(net)
    fresh = star(behaviour, ticks, tasks, rp, seed=seed)
    net.tokens.load_state_dict(behaviour.tokens.state_dict())
    for _ in range(updates):
        learner.update()
    return net, fresh


def online(seed, ticks=1100, learner=None):
    net, rp, made = toy(seed)
    learner = learner(net, rp) if learner else made
    star(net, ticks, 0, rp, learner=learner, pick=8, commit=4, seed=seed)
    return star(net, 600, 0, pick=8, commit=4, seed=2)[1], star(net, 600, 0, shuffle=True, pick=8, commit=4, seed=2)[1]


def test_toy_learner_climbs_the_task_stream():
    net, fresh = trained(8, 1500, 250)
    task = star(net, 300, 8, seed=2)[0]
    assert task >= max(0.6, fresh[0] + 0.3)


def test_toy_learner_follows_true_goals_twice_as_often_as_shuffled():
    net, fresh = trained(0, 2500, 800)
    goal, shuffled = star(net, 600, 0, pick=8, commit=4, seed=2)[1], star(net, 600, 0, shuffle=True, pick=8, commit=4, seed=2)[1]
    assert goal >= 2 * shuffled and goal >= fresh[1] + 0.3


def credited(spikes, at, wipe=None, prog=False):
    net, rp, learner = toy()
    star(copy.deepcopy(net), 500, 8, rp)
    b = rp.sample(learner.B, learner.L, learner.ahead, learner.burn, learner.later)
    for k in ("r_task", "r_nov", "cut", "first"):
        b[k].zero_()
    f = torch.zeros_like(b["r_task"][learner.burn + 1:learner.L])
    (f[at - learner.burn - 1] if prog else b["r_task"][at]).copy_(torch.tensor(spikes))
    learner.bonus = lambda b: (f, f)
    if wipe is not None:
        b["first"][wipe] = b["cut"][wipe] = True
    x = torch.ones(learner.train, 2 * learner.B, requires_grad=True)
    net.logp = lambda *a: x
    loss, stats = learner.losses(b)
    loss.backward()
    return -x.grad[:, :learner.B] * x.numel(), learner, stats


def test_the_pad_logged_at_row_t_is_credited_from_the_reward_stored_at_row_t_plus_2():
    w, learner, _ = credited([1.0] * 16, 12)
    bu = learner.burn
    t = 12 - 2 - bu
    assert bool((w.argmax(0) == t).all()) and bool((w[:t + 1].diff(dim=0) > 0).all()) and 1.5 < float(w[t, 0]) < 20
    assert torch.allclose(w[t + 1:], torch.ones_like(w[t + 1:]), atol=1e-4) and torch.allclose(w, w[:, :1].expand_as(w))


def test_actor_weights_rise_with_the_advantage_and_are_capped_at_20():
    w, learner, _ = credited([-1.0] + [float(k) for k in range(14)] + [1000.0], 12)
    bu = learner.burn
    assert bool((w[12 - 2 - bu].diff() > 0).all()) and float(w[12 - 2 - bu, 0]) < 1 and float(w.max()) == 20 and float(w[12 - 2 - bu, -1]) == 20


def test_the_two_pads_the_pipeline_discards_before_a_new_game_get_no_actor_weight_and_no_say_in_sigma():
    w, learner, _ = credited([1000.0] * 16, 16, wipe=15)
    t = 15 - learner.burn
    assert bool((w[t - 2:t] == 0).all()) and float(w[0, 0]) > 0 and torch.allclose(torch.cat([w[:t - 2], w[t:]]), torch.full((len(w) - 2, 16), float(w[0, 0])))
    assert float(learner.net.sigma[0]) < 1e-3


def test_progress_pay_lands_in_the_prog_stream_and_the_game_counters_in_the_task_stream():
    _, _, paid = credited([1.0] * 16, 12, prog=True)
    _, _, game = credited([1.0] * 16, 12)
    assert float(paid["adv_task"]) < 1e-6 and float(paid["adv_prog"]) > 0.1 and float(game["adv_prog"]) < 1e-6 and float(game["adv_task"]) > 0.1


def test_the_prog_advantage_of_a_pad_discounts_at_0_99():
    w, learner, _ = credited([1.0] * 16, 12, prog=True)
    a = w[:12 - 2 - learner.burn + 1].log()
    assert bool((a > 0.5).all()) and torch.allclose(a[:-1] / a[1:], torch.full_like(a[1:], 0.99 * 0.95), atol=1e-4)


def test_every_stream_scores_a_held_pad_by_its_c_step_return_bootstrapped_with_the_picked_candidate_and_unheld_rows_are_masked(monkeypatch):
    import couch.agent.learn as learn
    from couch.agent.learn import GAMMA

    net, rp, learner = toy()
    star(copy.deepcopy(net), 500, 8, rp)
    B, bu, tr, C, L, hid = learner.B, learner.burn, learner.train, learner.commit, learner.L, net.cfg["hid"]
    b = rp.sample(B, L, learner.ahead, bu, learner.later)
    for k in ("r_task", "r_nov", "cut", "first"):
        b[k].zero_()
    b["pad"][:] = torch.tensor([2, 0], dtype=torch.int8)
    b["pad"][9:, :2] = torch.tensor([3, 0], dtype=torch.int8)
    b["cut"][9, 1] = True
    b["r_task"][[6, 8, 10, 12]] = torch.tensor([1.0, -0.5, 2.0, 0.25])[:, None]
    one = torch.tensor([[0.1, -1.0, 6.0, 0.05], [0.5, -0.2, 0.1, 0.15], [0.2, -0.8, 0.2, 0.25], [0.9, -0.9, 0.3, 0.35], [1.0, -0.5, 0.4, 0.45]])
    two = one.clone()
    two[:, 0] = torch.tensor([0.2, 0.4, 0.3, 0.7, 0.2])
    learner.target = [lambda x, tab=tab: twohot(tab[x[..., hid:hid + 5].argmax(-1)], net.bins).log().flatten(-2) for tab in (one, two)]
    cand = torch.tensor([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [0, 1], [1, 1], [2, 1]])
    net.candidates = lambda lg, hd, prev, k, gen=None, fresh=False: cand[:, None, None].expand(k, *prev.shape[:-1], 2)
    goal = torch.arange(2 * B) >= B
    learner.context = lambda b: (torch.zeros(2 * B, net.z), goal.long(), torch.zeros(L, 2 * B, dtype=torch.bool), torch.zeros(B, dtype=torch.long))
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
            live = live and not bool(b["cut"][bu + 1 + t + j, e % B])
        assert float(G[t, e, 0]) == pytest.approx(acc + live * GAMMA[0] ** C * (0.4 if e >= B else 0.7), abs=1e-4)
    assert torch.allclose(G[..., 2], torch.where(goal, 0.1, 0.3).expand(tr, -1) * GAMMA[2] ** C, atol=1e-4)
    want = torch.ones(tr, 2 * B, 4, dtype=torch.bool)
    want[2:5, [0, B]] = False
    want[2:5, [1, B + 1], 1:3] = False
    want[:, :B, 1] = False
    assert torch.equal(fit, want) and float(net.pay[0]) > 1e-7 and float(net.pay[1]) > 1e-7 and float(net.pay[2]) == 0 == float(net.pay[3])


def test_an_unpaid_stream_contributes_exactly_zero_to_combine():
    net = small()
    net.pay.copy_(torch.tensor([1e-3, 0.0, 5e-8, 1.0]))
    net.sigma.copy_(torch.tensor([0.5, 2.0, 0.01, 1.5]))
    g = torch.Generator().manual_seed(0)
    adv, mode = torch.randn(6, 5, 4, generator=g), torch.tensor([0, 1, 2, 0, 2])
    noise, paid = adv.clone(), adv.clone()
    noise[..., 1:3] = 1e4 * torch.randn(6, 5, 2, generator=g)
    paid[..., 0] += 1.0
    out = net.combine(adv, mode)
    assert torch.equal(out, net.combine(noise, mode)) and torch.allclose(out, (adv / net.sigma * W[mode] * torch.tensor([1.0, 0, 0, 1])).sum(-1)) and bool((out[:, mode == 1] == 0).all())
    assert bool((net.combine(paid, mode) != out)[:, mode != 1].all())


class Fake:
    def __init__(self, n):
        self.v = {"coins": np.full(n, -1), "stars": np.full(n, -1), "lives": np.full(n, 4), "health": np.full(n, 8), "black": np.zeros(n, bool), "shown": np.ones((n, 4), bool)}

    def __call__(self, frames):
        return {k: v.copy() for k, v in self.v.items()}


def run(rw, fake, stars, ticks, boot=False, wiped=False, coins=None):
    total = 0.0
    for t in range(ticks):
        fake.v["stars"][:] = stars
        if coins is not None:
            fake.v["coins"][:] = coins[t % len(coins)]
        total += float(rw(None, np.array([boot and t == 0]), np.array([wiped and t == 0]))[0][0])
    return total


def test_star_ledger_pays_once_refunds_and_wipes(tmp_path):
    fake = Fake(1)
    rw = Reward(1, fake, {"stars": "objective", "coins": "progress"}, tmp_path / "l.json")
    assert run(rw, fake, 3, 40) == pytest.approx(3.0)
    assert run(rw, fake, 4, 40) == pytest.approx(1.0)
    assert run(rw, fake, 4, 40) == 0
    assert run(rw, fake, 40, 20) == 0
    assert run(rw, fake, 4, 40) == 0
    assert run(rw, fake, 3, 40, boot=True) == pytest.approx(-1.0)
    assert run(rw, fake, 0, 40, boot=True, wiped=True) == 0
    rw.save()
    assert Reward(1, fake, {"stars": "objective"}, tmp_path / "l.json").L[0] == 0


def test_death_is_a_lives_drop_of_one_outside_boots():
    fake = Fake(1)
    rw = Reward(1, fake, {"stars": "objective"})

    def go(lives, ticks, boot=False, black=False):
        fake.v["lives"][:], fake.v["black"][:] = lives, black
        return sum(bool(rw(None, np.array([boot and t == 0]), np.array([False]))[3][0]) for t in range(ticks))

    assert go(4, 10) == 0 and go(3, 10) == 1 and go(3, 10) == 0
    assert go(3, 5, black=True) == 0 and go(2, 10) == 1
    assert go(1, 10, boot=True) == 0 and go(3, 10) == 0 and go(1, 10) == 0


def test_task_return_stops_at_a_death():
    fake = Fake(1)
    rw = Reward(1, fake, {"stars": "objective"})
    died = []
    for lives in [4] * 10 + [3] * 10:
        fake.v["lives"][:] = lives
        died.append(bool(rw(None, np.array([False]), np.array([False]))[3][0]))
    D, n, cut = died.index(True), 6, torch.tensor(died)
    G = nstep(torch.ones(19, 1), cut[1:, None], torch.full((14, 1), 100.0), 1.0, n)
    assert sum(died) == 1 and float(G[D - 3, 0]) == 3 and float(G[D - n - 1, 0]) == n + 100


def test_coin_flicker_cannot_farm():
    fake = Fake(1)
    rw = Reward(1, fake, {"stars": "objective", "coins": "progress"}, gamma=0.9997)
    run(rw, fake, 0, 40)
    total = run(rw, fake, 0, 600, coins=[6, 6, 6, 0, 0, 0])
    assert total <= 0.0


def test_wipe_deletes_both_copies_and_skips_sync(tmp_path):
    from couch.adapter.fleet import SAVE, quiet_close, sync_saves

    class Shut:
        n = 2

        def close(self):
            pass

        def _reset(self, j):
            raise AssertionError(j)

    for d in ("old", "new"):
        for j in range(2):
            (tmp_path / d / f"sim{j}").mkdir(parents=True)
    (tmp_path / "old" / "sim1" / SAVE).write_bytes(b"x" * 0x70)
    assert sync_saves(tmp_path / "old", tmp_path / "new", Shut(), skip=[1]) == []
    quiet_close(Shut(), [tmp_path / "old" / "sim1" / SAVE])
    assert not (tmp_path / "old" / "sim1" / SAVE).exists()


def test_key_frames_hold_40_to_48_at_least_two_seconds_apart():
    rng = np.random.default_rng(0)
    for n in (200, 900, 4000):
        k = keyed(np.cumsum(rng.normal(size=(n, 16)), 0) + 20)
        assert 40 <= len(k) <= 48 and k[0] == 0 and min(np.diff(k)) >= 2
    assert len(keyed(np.cumsum(rng.normal(size=(70, 16)), 0) + 20)) < 40


class Judge:
    def __init__(self, plan, gate):
        self.plan, self.gate, self.asked, self.weekly = plan, gate, [], 7

    def ask(self, text, frames, **kw):
        self.asked.append((text, frames, kw))
        f, m, short = Future(), len(kw["key"]["ticks"]), self.plan[kw["key"]["env"]].pop(0)
        answer = {"frames": [{"i": i + 1, "place": "", "progress": 2 * i, "state": "ok"} for i in range(m - short)], "events": [], "next": ""}
        threading.Thread(target=lambda: (self.gate.wait(), f.set_result(answer)), daemon=True).start()
        return f

    def meter(self):
        return self.weekly


def reviewed(plan, shuffle=False, rows=120, seed=0):
    gate, n = threading.Event(), len(plan)
    judge = Judge([list(x) for x in plan], gate)
    rv = Review(judge, "BRIEF", n, d=16, shuffle=shuffle, seed=seed)
    walk = torch.tensor(np.cumsum(np.random.default_rng(1).normal(size=(rows, n, 16)), 0) + 20, dtype=torch.float32)
    frames, t0 = np.random.default_rng(2).integers(0, 255, (n, 24, 32, 3), dtype=np.uint8), time.time()
    for t in range(10 * rows + 1):
        rv.offer(frames, walk[min(t // 10, rows - 1)], np.full(n, int(t >= 5 * rows)), t, np.full(n, t == 10 * rows))
    took, flying, before = time.time() - t0, rv.flying, len(rv.set["y"])
    gate.set()
    while rv.flying:
        time.sleep(0.01)
    return rv, judge, walk, (took, flying, before)


def test_review_stores_labels_retries_an_incomplete_answer_once_and_never_blocks():
    rv, judge, walk, (took, flying, before) = reviewed(((0,), (1, 0), (1, 1)))
    assert took < 2 and flying == 3 and before == 0 and (rv.calls, rv.done, rv.failed) == (3, 2, 1)
    assert [sum(a[2]["key"]["env"] == e for a in judge.asked) for e in range(3)] == [1, 2, 2]
    text, frames, kw = next(a for a in judge.asked if a[2]["key"]["env"] == 0)
    keep = [keyed(walk[:, e].half().float().numpy()) for e in range(2)]
    assert text == "BRIEF\n" + BODY.replace("Below are N frames", f"Below are {len(keep[0])} frames") and kw["schema"] == SCHEMA and (kw["model"], kw["effort"]) == ("gpt-6.1-sol", "medium")
    assert len(frames) == -(-len(keep[0]) // 12) and frames[0].shape[1] == 4 * 640 and kw["key"]["ticks"] == [10 * k for k in keep[0]]
    s = rv.set
    for call, a, m in s["blocks"].tolist():
        k = keep[call]
        assert m == len(k) and torch.equal(s["y"][a:a + m], torch.arange(m) * 2 / 100) and s["stars"][a:a + m].tolist() == [int(r >= 60) for r in k]
        assert torch.equal(s["cls"][a:a + m], walk[k, call].half())
    assert sorted(s["blocks"][:, 0].tolist()) == [0, 1] and rv.count(True) == len(keep[0]) and rv.count() == len(keep[1])
    assert rv.stats()["review_flying"] == 0 and rv.stats()["s2_weekly"] == 7


def test_review_shuffle_permutes_progress_within_a_call():
    rv, _, walk, _ = reviewed(((0,),), shuffle=True)
    keep, s = keyed(walk[:, 0].half().float().numpy()), rv.set
    assert torch.equal(s["y"].sort().values, torch.arange(len(keep)) * 2 / 100) and not torch.equal(s["y"], torch.arange(len(keep)) * 2 / 100)
    assert torch.equal(s["cls"], walk[keep, 0].half()) and rv.count(True) == len(keep)


def test_short_games_are_reviewed_down_to_12_key_frames_and_shorter_ones_skipped():
    for rows, done in ((50, 1), (20, 0)):
        rv, judge, walk, _ = reviewed(((0,),), rows=rows)
        k = keyed(walk[:, 0].half().float().numpy())
        assert (rv.done, rv.skipped, len(judge.asked)) == (done, 1 - done, done) and (12 <= len(k) < 40 if done else len(k) < 12)
        assert rv.count(True) == done * len(k) and (not done or len(judge.asked[0][2]["key"]["ticks"]) == len(k))


def test_games_ending_beyond_four_reviews_in_flight_are_skipped_at_random_across_envs():
    skipped = set()
    for seed in range(6):
        rv, judge, _, (_, flying, _) = reviewed([(0,)] * 6, seed=seed)
        assert flying == 4 and (rv.calls, rv.done, rv.skipped) == (4, 4, 2)
        skipped |= set(range(6)) - {a[2]["key"]["env"] for a in judge.asked}
    assert len(skipped) >= 4


def test_a_stalled_env_restarts_once_and_its_clock_resets_a_rising_one_never_and_a_death_restarts_the_clock():
    clock, fired = Stall(4, 50), []
    for t in range(100):
        p = np.array([0.5, 0.011 * t, 0.5, 0.5 + 0.02 * (t % 2)])
        fired += [(t, int(i)) for i in clock(p, np.array([False, False, t == 40, False]))]
        if t == 51:
            assert clock.still[0] == 0 and clock.top[0] == -np.inf
    assert fired == [(51, 0), (51, 3), (91, 2)] and clock.count == 3
    assert inspect.signature(fly).parameters["stall"].default == 0
    spec = importlib.util.spec_from_file_location("play_script", Path(__file__).resolve().parents[2] / "scripts" / "play.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.arguments().parse_args(["--run", "x"]).stall == 0


def ranks(x):
    return x.argsort().argsort().float()


def test_progress_network_learns_an_ordering_from_noisy_labels_and_not_from_shuffled():
    g = torch.Generator().manual_seed(0)
    u = F.normalize(torch.randn(32, generator=g), dim=0)
    scene = lambda z: 10 * z[:, None] * u + torch.randn(len(z), 32, generator=g)
    rho, acc = [], []
    for shuffle in (False, True):
        torch.manual_seed(0)
        rv = Review(None, "", 1, d=32, shuffle=shuffle)
        for call in range(40):
            z = torch.rand(44, generator=g).sort().values
            rv.store(call, scene(z), ((z + 0.15 * torch.randn(44, generator=g)) * 100).round().tolist(), [0] * 44)
        phi = Policy((5, 2), grid=(2, 3), d=32, k=4, ch=8, emb=16, hid=16, z=4, width=32).progress
        opt = torch.optim.Adam(phi.parameters(), 1e-3)
        for _ in range(200):
            loss = ranking(phi, *rv.batch(128))
            opt.zero_grad()
            loss.backward()
            opt.step()
        z = torch.rand(500, generator=g)
        phi.eval()
        with torch.no_grad():
            rho.append(float(torch.corrcoef(torch.stack([ranks(phi(scene(z)).squeeze(-1)), ranks(z)]))[0, 1]))
        acc.append(rv.accuracy(phi))
    assert rho[0] > 0.8 and abs(rho[1]) < 0.3 and acc[0] > 0.75


def test_progress_pay_masks_new_games_stars_and_the_death_window_and_forfeits():
    T, no = 400, torch.zeros(1, dtype=torch.bool)
    rp = Replay(1, 500, (5, 2), grid=(1, 1), k=2, d=4, hid=3)
    for t in range(T):
        rp.add(t, torch.zeros(1, 1, 1, 2, dtype=torch.int8), torch.zeros(1, 4), torch.zeros(1, 2), torch.zeros(1, 8), torch.tensor([t in (0, 200, 350)]), no, torch.zeros(1), torch.zeros(1),
               torch.zeros(1, 3), torch.tensor([t == 50]), torch.tensor([t in (150, 215, 330)]))
    want = torch.zeros(T, dtype=torch.bool)
    want[80:181], want[200:246], want[260:350] = True, True, True
    assert torch.equal(rp.dead[:T, 0], want)
    p = (torch.arange(T) / 1000 + 0.5 * (torch.arange(T) >= 170))[:, None]
    f = shaped(p, rp.first[:T], rp.up[:T], rp.dead[:T])[:, 0]
    into = lambda t: float(f[t - 1])
    assert into(50) == into(200) == into(350) == 0 and into(80) == pytest.approx(-0.08) and into(260) == pytest.approx(-0.76) and into(201) == 0
    assert all(into(t) == 0 for t in (*range(81, 182), *range(202, 247), *range(261, 351)))
    assert all(into(t) == pytest.approx(0.001, abs=1e-6) for t in (*range(1, 50), *range(51, 80), *range(182, 200), *range(247, 260), *range(351, T)))
    assert float(f[79:181].sum()) == pytest.approx(-0.08) and float(shaped(p, rp.first[:T], rp.up[:T], rp.dead[:T], 0.5)[9, 0]) == pytest.approx(0.005 - 0.009)


def test_progress_pay_starts_at_480_training_labels_from_a_snapshot():
    net, rp, learner = toy()
    star(copy.deepcopy(net), 500, 8, rp)
    rv = Review(None, "", 1, d=16)
    learner.review, learner.snap = rv, 0.0
    for call in (*range(1, 10), *range(11, 14)):
        rv.store(call, torch.randn(40 - (call == 13), 16), list(range(40 - (call == 13))), [0] * (40 - (call == 13)))
    learner.update()
    b = rp.sample(learner.B, learner.L, learner.ahead, learner.burn, learner.later)
    assert rv.count() == learner.paid_labels == 479 and learner.bonus(b)[1] is None and float(learner.bonus(b)[0].abs().sum()) == 0
    rv.store(14, torch.randn(1, 16), [50], [0])
    learner.update()
    assert learner.paid_labels == 480 and learner.bonus(b)[1] is not None and float(learner.bonus(b)[0].abs().sum()) > 0
    assert {"dormant_actor", "dormant_critic", "gru_saturated", "belief_srank", "ln_eye", "ln_critic"} <= set(learner.stats())
