import copy
import itertools
import math
import time

import numpy as np
import pytest
import torch
import torch.nn as nn

from couch.agent.learn import Learner, nstep, reach, twohot
from couch.agent.novelty import Novelty
from couch.agent.policy import COUNTERS, Policy, counters, symexp, symlog
from couch.agent.replay import Replay, Tokens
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
               torch.zeros(n, dtype=torch.bool), torch.zeros(n), torch.full((n,), float(t)), torch.zeros(n, 3))
    return rp


def test_replay_wraps_credits_only_inside_and_windows_stay_written():
    rp = filled()
    assert rp.bytes == 2 + 8 + 2 + 16 + 1 + 1 + 4 + 4 + 6 and rp.added() == 50
    assert sorted(rp.r_nov[:, 0].tolist()) == list(range(15, 25))
    assert not rp.credit(1, 14, 1.0) and not rp.credit(0, 25, 1.0) and rp.credit(1, 20, 2.0) and float(rp.r_task[0, 1]) == 2.0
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
    r, stop, v = torch.full((n, 2, 3), step), torch.zeros(n, 2, 3, dtype=torch.bool), torch.zeros(1, 2, 3)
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


def test_novelty_warms_then_pays_once_per_cell_per_episode_times_promise():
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
    nv.seen[:], nv.promise[:nv.size] = False, 0.5
    assert float(nv(x, no, no)[0]) == pytest.approx(0.5 / 2, rel=1e-4)


def test_promise_head_weighs_a_cell_when_it_is_created():
    nv = tiny()
    nv.loss, d = 0.0, nv.protos.shape[1]
    nv.head = (torch.zeros(d, 3), torch.tensor([5.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 2.0]))
    pay = nv(torch.randn(1, d), np.zeros(1, bool), np.zeros(1, bool))
    assert nv.size == 1 and float(nv.promise[0]) == 0.0 and float(pay[0]) == 0.0
    nv.head = (torch.zeros(d, 3), torch.tensor([0.0, 0.0, 5.0]), torch.tensor([0.0, 1.0, 2.0]))
    pay = nv(-nv.protos[:1].float(), np.zeros(1, bool), np.zeros(1, bool))
    assert nv.size == 2 and float(nv.promise[1]) == 2.0 and float(pay[0]) == pytest.approx(2 * nv.beta)


def test_recluster_merges_counts_seen_and_survivors_keep_uid_jpg_promise():
    torch.manual_seed(0)
    nv = tiny(n=2, warm=10 ** 9)
    base = torch.randn(6, 8)
    nv.protos[:6] = torch.cat([base[:3], base[:3] + 1e-3]).half()
    nv.count[:6], nv.chosen[:6], nv.promise[:6] = torch.tensor([1.0, 2, 3, 4, 5, 6]), torch.tensor([1.0, 0, 0, 0, 2, 0]), torch.tensor([1.0, 1, 0.2, 1, 1, 3])
    nv.seen[0, 3], nv.seen[1, 1], nv.size, nv.jpg = True, True, 6, {11: b"one", 14: b"four"}
    nv.uid[:6], nv.uids = torch.arange(10, 16), 16
    nv.recluster()
    assert nv.size == 3 and nv.merged == 3 and torch.allclose(nv.count[:3], torch.tensor([5.0, 7, 9])) and torch.allclose(nv.chosen[:3], torch.tensor([1.0, 2, 0]))
    assert nv.uid[:3].tolist() == [10, 11, 12] and nv.jpg == {11: b"one"} and nv.promise[:3].tolist() == pytest.approx([1.0, 1, 0.2]) and float(nv.promise[3:6].min()) == 1.0
    assert bool(nv.seen[0, 0]) and bool(nv.seen[1, 1]) and int(nv.seen.sum()) == 2
    z = nv.zp[:3]
    assert float((z @ z.T).fill_diagonal_(-1).max()) < 1 - nv.tau


def test_new_cells_keep_their_jpeg_and_pick_follows_weights():
    torch.manual_seed(0)
    nv = tiny(n=2, warm=100)
    for k in range(100):
        nv(torch.randn(2, 8), np.zeros(2, bool), np.zeros(2, bool))
    frames = np.random.default_rng(0).integers(0, 255, (2, 16, 16, 3), dtype=np.uint8)
    before = nv.size
    nv(torch.randn(2, 8) * 50, np.zeros(2, bool), np.zeros(2, bool), frames)
    assert nv.size > before and nv.uid[before:nv.size].tolist() == list(range(nv.uids - nv.size + before, nv.uids))
    assert all(nv.jpg[int(u)][:2] == b"\xff\xd8" for u in nv.uid[before:nv.size])
    nv.size, nv.count[:4], nv.chosen[:4] = 4, 0, 0
    nv.zp[:4] = torch.eye(4)
    nv.promise[:4] = torch.tensor([1.0, 0.0, 1.0, 1.0])
    nv.count[2] = 99
    picks = nv.pick(torch.eye(4)[[0]].expand(3000, 4), k=4)
    share = torch.bincount(picks, minlength=4).float() / 3000
    assert share[0] == 0 and share[1] == 0 and abs(float(share[2] / share[3]) - 0.1) < 0.05 and float(nv.chosen[3]) == float((picks == 3).sum())
    nv.promise[:4] = 0
    assert bool((nv.pick(torch.eye(4)[[0]], k=4) == -1).all())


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
            replay.add(t, tok, cls[pos], act, torch.zeros(n, 8), boot, boot, r, torch.zeros(n), h[0])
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
