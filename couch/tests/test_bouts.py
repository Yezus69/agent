import collections
import types

import numpy as np
import torch

from couch.agent.one import GAMMA, NA, Net, pad32, probs
from scripts.one import Bouts, Surprise, load_net, switch_chance


def small():
    torch.manual_seed(0)
    return Net("S", ctx=8).eval()


def learner(net, n, **kw):
    a = types.SimpleNamespace(write=1.0, write_progress=1, write_shuffle=0, write_keep=240, write_every=100, write_warm=200, write_feats=64, write_lam=0.8, write_lam_v=0.95,
                              write_ridge=1.0, write_cap=1e9, write_step=1e9, write_window=6000.0, write_window_v=36000.0, write_min=0.5, write_prior=1000.0, write_prior_v=1e9, write_life=0.0, write_long=0.0, write_agree=0.0, pool="", pool_id=0, pool_lead=0, write_groups=2, write_ridges="1", write_eig=1, write_elite=0.0, write_elite_step=0.15, write_elite_ridge=10.0, write_elite_floor=1.0, bout=0.1, seed=0)
    a.__dict__.update(kw)
    return Bouts(net, n, torch.device("cpu"), a)


def layer(net):
    return torch.cat([net.fast_w, net.fast_w2, net.fast_b[:, None]], 1)


def still(n):
    p = np.zeros((n, 8), np.uint8)
    p[:, 0] = 12
    return p


def see(w, net, row, keys, pad, made, sw=None, free=None, lid=None):
    n = len(keys)
    none = np.zeros(n, bool)
    w.see(row, keys, pad, net.act(keys, None), none if made is None else made, None, np.zeros(n, np.int64) if lid is None else lid,
          sw=none if sw is None else sw, p_sw=np.full(n, 0.1), free=none if free is None else free)


def warm(w, net, g, n):
    r = 0
    while not w.ready:
        see(w, net, r, torch.randn(n, net.d, generator=g), still(n), np.ones(n, bool))
        r += 1
    assert r < 200 and not w.buf


def drain(w):
    while len(w.buf) >= 2:
        w.step()


def on(n, *bodies):
    m = np.zeros(n, bool)
    m[list(bodies)] = True
    return m


def test_a_held_decision_is_credited_across_its_whole_hold_and_fades_once_per_later_decision_not_per_tick():
    net, n = small(), 4
    d = net.d
    go, other = still(n), still(n)
    go[:, 0], go[:, 1] = 5, 1
    other[:, 0] = 20
    out = {}
    for second in (False, True):
        g = torch.Generator().manual_seed(1)
        w = learner(net, n)
        warm(w, net, g, n)
        keys = {r: torch.randn(n, d, generator=g) for r in range(200, 232)}
        for r in range(200, 232):
            dec = r == 200 or (second and r == 215)
            see(w, net, r, keys[r], go if r == 200 else other if dec else still(n), on(n, 0) if dec else None)
        w.outcome(229, 0, 1.0, counter=True)
        drain(w)
        psi = lambda r, p: (pad32(torch.as_tensor(p).long()) - probs(net.act(keys[r], None)).float())[0]
        a0 = lambda r: w.keys(keys[r])[1][0]
        first = torch.outer(psi(200, go), a0(200))
        want = GAMMA ** 29 * first if not second else 0.8 * GAMMA ** 29 * first + GAMMA ** 14 * torch.outer(psi(215, other), a0(215))
        got = w.Bc[0, :NA].float()
        assert torch.allclose(got, want, rtol=1e-4, atol=1e-5), (got - want).abs().max()
        assert float(w.Bc[1].abs().sum()) == 0.0, "the other half of the bodies made no decision and was not paid"
        out[second] = (got, first)
        for wrong in (GAMMA ** 28, GAMMA ** 30, 0.8 ** 29 * GAMMA ** 29):
            if not second:
                assert not torch.allclose(got, wrong * first, rtol=1e-4, atol=1e-5), "an off-by-one tick or a per-tick fade must not pass"
    assert not torch.allclose(out[True][0], out[False][0], rtol=1e-3)


def event(shuffle=0, pays=(1.0, 1.0), write=1.0, **kw):
    net, n = small(), 4
    g = torch.Generator().manual_seed(2)
    w = learner(net, n, write_shuffle=shuffle, write=write, **kw)
    if shuffle:
        w.perm = torch.tensor([2, 3, 0, 1])
    warm(w, net, g, n)
    k = torch.randn(1, net.d, generator=g)
    rnd = lambda: torch.randn(n, net.d, generator=g)
    go = still(n)
    go[:, 0], go[:, 1] = 5, 1
    see(w, net, 200, torch.cat([k, k, rnd()[2:]]), go, on(n, 0, 1))
    for r in range(201, 300):
        see(w, net, r, rnd(), still(n), None)
    for b, v in enumerate(pays):
        w.outcome(205, b, v, counter=True)
    for r in range(300, 560):
        see(w, net, r, rnd(), still(n), np.ones(n, bool), free=np.ones(n, bool))
    return net, w, k


def test_a_step_is_written_only_when_both_halves_of_the_bodies_agree_and_the_shuffled_control_writes_none():
    net, w, k = event()
    b = net.act(k, None)[0].clone()
    w.solve()
    gain = net.act(k, None)[0] - b
    assert w.stats["agree"] > 0.9 and gain[5] > 1e-4 and gain[NA - 7] > 1e-4, (w.stats, gain[5])
    assert gain[5] == gain[:25].max()
    net2, w2, k2 = event(pays=(1.0, -1.0))
    b2 = net2.act(k2, None)[0].clone()
    w2.solve()
    assert w2.stats["agree"] < 0 and torch.equal(net2.act(k2, None)[0], b2), "credit that does not replicate across the halves is not written"
    net3, w3, k3 = event(shuffle=1)
    b3 = net3.act(k3, None)[0].clone()
    w3.solve()
    assert (net3.act(k3, None)[0] - b3).abs().max() < 0.05 * gain[5], "credit given to other bodies' decisions writes nothing here"


def test_steps_add_up_and_each_solve_moves_the_policy_at_most_its_share_of_the_window():
    net, w, k = event(write=1e6, write_step=0.5)
    ra = float(np.exp(-100 / 6000.0))
    xs = torch.cat([b[1][1][b[3]] for b in w.buf])
    f0 = layer(net).clone()
    w.solve()
    f1 = layer(net).clone()
    rms1 = float((xs @ (f1 - f0).T).pow(2).mean().sqrt())
    assert abs(rms1 - 0.5 * (1 - ra) * 2 * w.stats["agree"] / (1 + w.stats["agree"])) < 1e-4, rms1
    w.solve()
    f2 = layer(net)
    s1, s2 = (f1 - f0).flatten(), (f2 - f1).flatten()
    assert float(torch.dot(s1, s2) / (s1.norm() * s2.norm())) > 0.999 and abs(float(s2.norm() / s1.norm()) - 1.0) < 0.02, "the same credit a solve later moves the layer by the same step again: steps add up"
    assert w.stats["steps"] == 2
    net3, w3, k3 = event(write=1e6, write_step=0.5, write_cap=0.004)
    xs3 = torch.cat([b[1][1][b[3]] for b in w3.buf])
    w3.solve()
    w3.solve()
    assert float((xs3 @ layer(net3).T).pow(2).mean().sqrt()) <= 0.004 + 1e-6
    frozen_net, wf, kf = event(write_step=0.0)
    b = frozen_net.act(kf, None)[0].clone()
    wf.solve()
    assert torch.equal(frozen_net.act(kf, None)[0], b) and frozen_net.fast_v.numel() == frozen_net.d + 1, "step 0 freezes the actor; the critic still learns"


def tempo_case(sw):
    net, n = small(), 4
    g = torch.Generator().manual_seed(3)
    w = learner(net, n, write_step=0.5)
    warm(w, net, g, n)
    k = torch.randn(1, net.d, generator=g)
    rnd = lambda: torch.randn(n, net.d, generator=g)
    see(w, net, 200, torch.cat([k, k, rnd()[2:]]), still(n), None, sw=on(n, 0, 1) if sw else None, free=on(n, 0, 1))
    for r in range(201, 300):
        see(w, net, r, rnd(), still(n), None)
    w.outcome(203, 0, 1.0, counter=True)
    w.outcome(203, 1, 1.0, counter=True)
    for r in range(300, 560):
        see(w, net, r, rnd(), still(n), np.ones(n, bool), free=np.ones(n, bool))
    w.solve()
    return float(net.tempo(k)[0]), w


def test_the_tempo_learns_to_switch_where_switching_was_followed_by_pay_and_to_hold_where_holding_was():
    up, w = tempo_case(True)
    down, _ = tempo_case(False)
    assert up > 1e-5 and down < -1e-5 and max(up, -down) < 3.9, (up, down)
    assert w.net.fast_h.shape == (w.da - 1,) and w.net.fast_hb.shape == (1,) and w.stats["agree_tempo"] > 0.9


def test_surprise_lowers_the_chance_of_a_switch_when_things_go_better_than_expected_and_raises_it_when_worse():
    s = Surprise(3, 0.99)
    lit, born = np.ones(3, bool), np.zeros(3, bool)
    assert not s(np.zeros(3), np.zeros(3), lit, born, warm=1).any()
    gate = s(np.array([1.0, -1.0, 0.0]), np.zeros(3), lit, born, warm=1)
    p = switch_chance(0.1, np.zeros(3), gate, 1.0)
    assert gate[0] > 0 > gate[1] and p[0] < p[2] < p[1] and abs(p[2] - 0.1) < 1e-9
    assert np.allclose(switch_chance(0.1, np.zeros(3), gate, 0.0), 0.1), "gate strength 0 leaves the innate chance"
    assert switch_chance(0.1, np.array([1.0]), np.zeros(1), 1.0)[0] > 0.1
    assert np.allclose(switch_chance(np.array([0.03, 0.3]), np.zeros(2), np.zeros(2), 1.0), [0.03, 0.3]), "each held decision keeps the switch chance it drew"
    s = Surprise(2, 0.99)
    s(np.zeros(2), np.array([1.0, 0.0]), np.ones(2, bool), np.zeros(2, bool), warm=1)
    gate = s(np.zeros(2), np.zeros(2), np.ones(2, bool), np.zeros(2, bool), warm=1)
    assert gate[0] > 0 and gate[1] == 0, "the pay logged on a tick counts in the surprise of the step that follows it"
    gate = s(np.zeros(2), np.zeros(2), np.ones(2, bool), np.array([True, False]), warm=1)
    assert gate[0] == 0, "a new life starts without the old life's surprise"
    dark = s(np.ones(2), np.zeros(2), np.zeros(2, bool), np.zeros(2, bool), warm=1)
    after = s(np.ones(2) * 5, np.zeros(2), np.ones(2, bool), np.zeros(2, bool), warm=1)
    assert np.allclose(after, dark * 0.8), "a step out of a dark frame is not a surprise"


def test_a_saved_held_decision_learner_resumes_with_its_window_and_writes_the_same_step(tmp_path):
    net, w, k = event()
    drain_to = len(w.buf)
    w.save(tmp_path / "writer.pt")
    torch.save({"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": 0}, tmp_path / "net.pt")
    net2, _ = load_net(tmp_path / "net.pt", torch.device("cpu"))
    w2 = learner(net2, 4, write_from=str(tmp_path / "writer.pt"))
    assert w2.ready and w2.N == w.N and w2.rows == w.rows and w2.lived == w.lived and w2.nc == w.nc and len(w.buf) == drain_to
    for name in ("Av", "bv", "Ga", "Fa", "Bc", "T", "ng", "ngs"):
        assert torch.equal(getattr(w, name), getattr(w2, name)), name
    w2.buf = collections.deque(list(w.buf))
    w.solve()
    w2.solve()
    assert torch.allclose(net.fast_w, net2.fast_w, atol=1e-6) and torch.allclose(net.fast_w2, net2.fast_w2, atol=1e-6)
    assert float(net.fast_w2.abs().sum()) > 0 and float(net.fast_b.abs().sum()) > 0
    torch.save({"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": 0}, tmp_path / "net3.pt")
    net3, _ = load_net(tmp_path / "net3.pt", torch.device("cpu"))
    h = torch.randn(5, net.d)
    assert torch.allclose(net.worth(h), net3.worth(h), atol=1e-6) and torch.allclose(net.tempo(h), net3.tempo(h), atol=1e-6)
    x = (h - net.fast_mu) / net.fast_sd
    assert torch.allclose(net.worth(h), (torch.cat([x, torch.ones(5, 1)], -1).double() @ w.w).float(), atol=1e-5), "the value the gate reads is the critic's"


def test_a_held_decision_learner_starts_from_a_lifetime_writer_keeping_its_critic_and_key_statistics(tmp_path):
    from scripts.one import Writer
    net = small()
    n, g = 4, torch.Generator().manual_seed(5)
    a = types.SimpleNamespace(write=1.0, write_progress=1, write_shuffle=0, write_keep=240, write_every=100, write_warm=200, write_feats=64, write_lam=0.9, write_lam_v=0.95,
                              write_ridge=1.0, write_cap=1e9, seed=0)
    old = Writer(net, n, torch.device("cpu"), a)
    for r in range(600):
        k = torch.randn(n, net.d, generator=g)
        old.see(r, k, still(n), net.act(k, None), np.ones(n, bool), None, np.zeros(n, np.int64))
        if r % 9 == 0:
            old.outcome(r, 0, 1.0, counter=True)
    old.solve()
    old.save(tmp_path / "writer.pt")
    w = learner(net, n, write_from=str(tmp_path / "writer.pt"), write_prior=50.0)
    assert w.ready and torch.equal(w.Av, old.Av) and torch.equal(w.bv, old.bv) and w.rows == float(old.rows)
    assert torch.allclose(w.Ga[:-1, :-1], old.Ga * 50.0 / old.N) and float(w.Ga[-1, -1]) == 50.0 and float(w.Ga[-1, :-1].abs().sum()) == 0.0 and w.nc == 50.0 and w.Fa.shape == (NA + 1,)
    assert float(w.Bc.abs().sum()) == 0.0 and w.T.shape == (2, NA + 1, w.da, w.dc), "old credit under dithered decisions does not enter the new window"
    w2 = learner(net, n, write_from=str(tmp_path / "writer.pt"), write_prior_v=240.0)
    assert torch.allclose(w2.Av, old.Av * 240.0 / old.rows) and abs(w2.rows - 240.0) < 1e-6, "the old pay's critic is a prior the new pay soon outweighs"


def test_where_pools_the_frame_tokens_so_a_shifted_view_of_the_same_scene_reads_as_the_same_place():
    from couch.agent.one import where
    g = torch.Generator().manual_seed(0)
    x = torch.randint(-60, 60, (2, 15, 20, 64), generator=g).to(torch.int8)
    mu, sd = torch.zeros(64), torch.ones(64)
    a, b = where(x, mu, sd), where(torch.roll(x, 3, 2), mu, sd)
    assert a.shape == (2, 64) and torch.allclose(a.norm(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(a, b, atol=1e-5) and float((a[0] * a[1]).sum()) < 0.9


def test_a_memory_with_a_floor_keeps_taking_new_states_at_any_age():
    from scripts.one import Novelty
    took = {}
    for floor in (0.0, 0.5):
        nov = Novelty(1, torch.device("cpu"), cap=64, k=4, every=1, floor=floor)
        nov.R = torch.zeros(64, 8)
        nov.m, nov.seen = 64, 10 ** 9
        nov.add(torch.ones(400, 8))
        took[floor] = int((nov.R.sum(-1) > 0).sum())
    assert took[0.0] == 0 and took[0.5] > 40, took


def test_selection_among_whole_lives_credits_what_a_better_paid_life_chose_long_before_its_pay():
    out = {}
    for life in (1.0, 0.0):
        net, n = small(), 4
        g = torch.Generator().manual_seed(4)
        w = learner(net, n, write_life=life)
        w.life_need, w.life_min = 2, 1
        warm(w, net, g, n)
        k_good, k_bad = torch.randn(1, net.d, generator=g), torch.randn(1, net.d, generator=g)
        rnd = lambda: torch.randn(n, net.d, generator=g)
        go, other = still(n), still(n)
        go[:, 0], other[:, 0] = 5, 20
        row, lid = 200, np.zeros(n, np.int64)
        for k in range(8):
            good = k % 2 == 0
            see(w, net, row, torch.cat([k_good if good else k_bad] * 2 + [rnd()[2:]]), go if good else other, on(n, 0, 1), lid=lid)
            for r in range(row + 1, row + 60):
                see(w, net, r, rnd(), still(n), on(n, 0, 1) if r < row + 40 else None, lid=lid)
            if good:
                w.outcome(row + 58, 0, 1.0, counter=True)
                w.outcome(row + 58, 1, 1.0, counter=True)
            row, lid = row + 60, lid + np.array([1, 1, 0, 0])
        for r in range(row, row + 300):
            see(w, net, r, rnd(), still(n), np.ones(n, bool), free=np.ones(n, bool), lid=lid)
        b = [net.act(k, None)[0].clone() for k in (k_good, k_bad)]
        w.solve()
        out[life] = (float((net.act(k_good, None)[0] - b[0])[5]), float((net.act(k_bad, None)[0] - b[1])[20]), dict(w.stats))
    on_, off = out[1.0], out[0.0]
    assert on_[2]["lives"] == 14 and on_[2]["agree_life"] > 0.02, on_[2]
    assert on_[0] > 1e-4 and on_[1] < -1e-4, on_[:2]
    assert on_[0] > 20 * abs(off[0]), "forty decisions before the pay, the per-decision credit has faded; the life's fitness still reaches the choice"
    assert off[2]["lives"] == 0 and off[2]["agree_life"] == 0.0


def test_a_life_too_short_or_before_peers_exist_is_not_selected_and_the_control_credits_another_body():
    net, n = small(), 4
    g = torch.Generator().manual_seed(6)
    w = learner(net, n, write_life=1.0, write_shuffle=1)
    w.perm = torch.tensor([2, 3, 0, 1])
    w.life_need, w.life_min = 1, 2
    warm(w, net, g, n)
    w.S[2] += 1.0
    w.S[0] += 5.0
    w.cd[:], w.R[0] = 3.0, 1.0
    w.life(0)
    assert float(w.Bl.abs().sum()) == 0.0 and list(w.past) == [1.0], "the first life only sets what peers earn"
    w.cd[0], w.R[0] = 3.0, 4.0
    w.past.append(0.0)
    w.life(0)
    assert float(w.Bl[0].sum()) > 0 and torch.allclose(w.Bl[0].float(), w.Bl[0, 0, 0].float() * torch.ones_like(w.S[2])), "the shuffled twin credits body 2's choices with body 0's fitness"
    before = w.Bl.clone()
    w.cd[1], w.R[1] = 1.0, 9.0
    w.life(1)
    assert torch.equal(w.Bl, before) and float(w.S[1].abs().sum()) == 0.0 and len(w.past) == 3


def test_the_long_trace_credits_a_decision_with_pay_that_follows_minutes_later_past_many_other_decisions():
    net, n = small(), 4
    g = torch.Generator().manual_seed(8)
    w = learner(net, n, write_long=1800.0)
    warm(w, net, g, n)
    k = torch.randn(n, net.d, generator=g)
    go = still(n)
    go[:, 0] = 5
    see(w, net, 200, k, go, on(n, 0))
    for r in range(201, 502):
        see(w, net, r, torch.randn(n, net.d, generator=g), still(n), None)
    w.outcome(500, 0, 1.0, counter=True)
    while w.buf[0][0] <= 500:
        w.step()
    psi = (pad32(torch.as_tensor(go).long()) - probs(net.act(k, None)).float())[0]
    want = float(np.exp(-300 / 1800.0)) * torch.outer(psi, w.keys(k)[1][0])
    got = w.Bm[0, :NA].float()
    assert torch.allclose(got, want, rtol=1e-3, atol=1e-5), (got - want).abs().max()
    assert float(w.Bm[1].abs().sum()) == 0.0 and float(w.Bc[0, :NA].abs().max()) > 0, "the per-decision credit, with no later decision, also holds; the other half was not paid"
    assert not torch.allclose(got, float(np.exp(-300 / 900.0)) * torch.outer(psi, w.keys(k)[1][0]), rtol=1e-3, atol=1e-5), "another memory must not pass"


def test_an_open_rarity_scale_keeps_telling_rarer_from_rare_beyond_its_usual_range():
    from scripts.one import Novelty
    out = {}
    for top in (1.0, 100.0):
        nov = Novelty(3, torch.device("cpu"), cap=256, k=4, every=10 ** 9, top=top)
        g = torch.Generator().manual_seed(0)
        base = torch.nn.functional.normalize(torch.randn(1, 16, generator=g), dim=-1)
        near = lambda s: torch.nn.functional.normalize(base + s * torch.randn(1, 16, generator=g), dim=-1)
        nov.R, nov.m, nov.seen = torch.cat([near(0.05) for _ in range(256)]), 256, 256
        nov.raw.extend((1.0 - (torch.cat([near(0.05) for _ in range(500)]) @ nov.R.T).topk(4, -1).values.mean(-1)).tolist())
        out[top] = nov(torch.cat([near(0.05), near(1.0), near(5.0)]), np.ones(3, bool), 100)
    assert out[1.0][1] == out[1.0][2] == 10.0 and out[1.0][0] < 10.0, out[1.0]
    assert out[100.0][2] > out[100.0][1] > 10.0 > out[100.0][0], out[100.0]


def test_agreement_is_averaged_over_solves_so_one_lucky_solve_writes_almost_nothing_and_steady_agreement_builds():
    net, w, k = event(write=1e6, write_step=0.5, write_agree=1000.0)
    f0 = layer(net).clone()
    w.solve()
    first = float((layer(net) - f0).norm())
    seen = [w.stats["agree"]]
    for _ in range(30):
        w.solve()
        seen.append(w.stats["agree"])
    net2, w2, k2 = event(write=1e6, write_step=0.5)
    g0 = layer(net2).clone()
    w2.solve()
    instant = float((layer(net2) - g0).norm())
    assert 0 < seen[0] < 0.11 and first < 0.25 * instant, (seen[0], first, instant)
    assert all(b > a for a, b in zip(seen, seen[1:])) and seen[-1] > 0.9, seen[::10]


def test_processes_learn_as_one_through_a_pool_the_lead_steps_on_everyones_credit_and_the_rest_play_its_policy(tmp_path):
    pool = str(tmp_path / "pool")
    lead_net, lead, k = event(pool=pool, pool_id=0, pool_lead=1)
    net, w, _ = event(pool=pool, pool_id=1)
    f0 = layer(net).clone()
    w.solve()
    assert torch.equal(layer(net), f0) and w.stats["steps"] == 0, "a follower takes no step of its own"
    b = lead_net.act(k, None)[0].clone()
    lead.solve()
    gain = float((lead_net.act(k, None)[0] - b)[5])
    assert lead.stats["pool"] == 2 and lead.stats["agree"] > 0.5 and gain > 1e-4, (lead.stats, gain)
    w.solve()
    assert torch.equal(layer(net), layer(lead_net)) and not torch.equal(layer(net), f0) and w.stats["steps"] == 1, "it plays the lead's policy"
    assert w.stats["policy_mark"] == lead.stats["policy_mark"] > 0
    part = torch.load(tmp_path / "pool" / "part_1.pt", weights_only=False)
    assert part["td"].shape[0] == 2 and part["ng"].shape == (2,)
    part["time"] -= 1000.0
    torch.save(part, tmp_path / "pool" / "part_1.pt")
    lead.solve()
    assert lead.stats["pool"] == 1, "a process that stopped writing is not counted"
    pool2 = str(tmp_path / "pool2")
    lead_net2, lead2, k2 = event(pool=pool2, pool_id=0, pool_lead=1)
    _, against, _ = event(pays=(-1.0, -1.0), pool=pool2, pool_id=1)
    against.solve()
    b2 = lead_net2.act(k2, None)[0].clone()
    lead2.solve()
    assert lead2.stats["pool"] == 2 and lead2.stats["agree"] < 0 and torch.equal(lead_net2.act(k2, None)[0], b2), "credit the other process's bodies contradict is not written"


def test_with_more_than_two_groups_agreement_counts_less_its_own_error_so_one_lucky_pair_writes_nothing():
    net, n = small(), 8
    out = {}
    for name, paid in (("all", (0, 1, 2, 3)), ("pair", (0, 1))):
        g = torch.Generator().manual_seed(2)
        w = learner(net if name == "all" else small(), n, write_groups=4, write_min=0.5)
        warm(w, w.net, g, n)
        k = torch.randn(1, w.net.d, generator=g)
        rnd = lambda: torch.randn(n, w.net.d, generator=g)
        go = still(n)
        go[:, 0] = 5
        see(w, w.net, 200, torch.cat([k] * 4 + [rnd()[4:]]), go, on(n, 0, 1, 2, 3))
        for r in range(201, 300):
            see(w, w.net, r, rnd(), still(n), None)
        for b in paid:
            w.outcome(205, b, 1.0, counter=True)
        for b in set(range(4)) - set(paid):
            w.outcome(205, b, -1.0, counter=True)
        for r in range(300, 560):
            see(w, w.net, r, rnd(), still(n), np.ones(n, bool), free=np.ones(n, bool))
        b0 = w.net.act(k, None)[0].clone()
        w.solve()
        out[name] = (w.stats["agree"], float((w.net.act(k, None)[0] - b0)[5]), w.K)
    assert out["all"][2] == 4 and out["all"][0] > 0.5 and out["all"][1] > 1e-4, out["all"]
    assert out["pair"][0] <= 0 and out["pair"][1] == 0.0, out["pair"]


def test_the_bias_lets_a_press_that_pays_everywhere_rise_everywhere_and_the_ridge_is_the_one_the_groups_agree_on_most():
    net, n = small(), 8
    g = torch.Generator().manual_seed(11)
    w = learner(net, n, write_groups=4, write_ridges="1,30", write=1e3, write_step=0.5)
    warm(w, net, g, n)
    rnd = lambda: torch.randn(n, net.d, generator=g)
    press = still(n)
    press[:, 1] = 1
    row = 200
    for k in range(12):
        see(w, net, row, rnd(), press if k % 2 == 0 else still(n), np.ones(n, bool))
        for r in range(row + 1, row + 20):
            see(w, net, r, rnd(), still(n), None)
        if k % 2 == 0:
            for b in range(n):
                w.outcome(row + 3, b, 1.0, counter=True)
        row += 20
    for r in range(row, row + 300):
        see(w, net, r, rnd(), still(n), np.ones(n, bool), free=np.ones(n, bool))
    fresh = torch.randn(64, net.d, generator=g)
    b0 = net.act(fresh, None).clone()
    w.solve()
    gain = (net.act(fresh, None) - b0)[:, 25]
    assert float(net.fast_b[25]) > 0 and float(net.fast_b[25]) == float(net.fast_b[25:].max()), net.fast_b[25:]
    assert float((gain > 0).float().mean()) > 0.7 and float(gain.mean()) > 0, "the press that paid in every state rises in states never seen"
    assert w.stats["agree_ridge"] in (1.0, 30.0) and w.stats["bias_rms"] > 0 and w.stats["agree"] > 0
    for rho in (1.0, 30.0):
        assert ("agree", rho) in w.cbar
    assert w.cbar[("agree", w.stats["agree_ridge"])] == max(w.cbar[("agree", 1.0)], w.cbar[("agree", 30.0)])


def elite_case(elite, shuffle=0):
    net, n = small(), 4
    g = torch.Generator().manual_seed(12)
    w = learner(net, n, write_life=1.0, write_elite=elite, write_shuffle=shuffle)
    if shuffle:
        w.perm = torch.tensor([2, 3, 0, 1])
    w.life_need, w.life_min, w.elite_need = 2, 1, 2
    warm(w, net, g, n)
    k_good, k_other = torch.randn(1, net.d, generator=g), torch.randn(1, net.d, generator=g)
    rnd = lambda: torch.randn(n, net.d, generator=g)
    go, other = still(n), still(n)
    go[:, 0], other[:, 0] = 5, 20
    row, lid = 200, np.zeros(n, np.int64)
    for k in range(7):
        best = k == 6
        keys = rnd()
        keys[0], keys[2] = (k_good if best else rnd()[0]), k_other
        pad = still(n)
        pad[0], pad[2] = (go[0] if best else still(n)[0]), other[2]
        see(w, net, row, keys, pad, on(n, 0, 1, 2), lid=lid)
        for r in range(row + 1, row + 60):
            see(w, net, r, rnd(), still(n), on(n, 0, 1) if r < row + 40 else None, lid=lid)
        w.outcome(row + 58, 0, 20.0 if best else 0.1 * (k % 2), counter=True)
        w.outcome(row + 58, 1, 0.1 * ((k + 1) % 2), counter=True)
        row, lid = row + 60, lid + np.array([1, 1, 0, 0])
    for r in range(row, row + 300):
        see(w, net, r, rnd(), still(n), np.ones(n, bool), free=np.ones(n, bool), lid=lid)
    b = [net.act(k, None)[0].clone() for k in (k_good, k_other)]
    w.solve()
    return float((net.act(k_good, None)[0] - b[0])[5]), float((net.act(k_other, None)[0] - b[1])[20]), w


def test_a_life_far_above_its_peers_is_imitated_at_once_though_no_other_group_can_agree_and_only_once():
    off, _, w0 = elite_case(0.0)
    gain, _, w = elite_case(5.0)
    assert w0.ne == 0 and w.ne == 1 and w.stats["elite_used"] == 1, (w.ne, w.stats)
    assert gain > 1e-3 and gain > 10 * abs(off), (gain, off)
    xs = torch.cat([b[1][1][b[3]] for b in w.buf])
    f1 = layer(w.net).clone()
    w.solve()
    assert w.stats["elite_used"] == 1 and float((xs @ (layer(w.net) - f1).T).pow(2).mean().sqrt()) < 0.01, "a life is imitated once"
    own, far, ws = elite_case(5.0, shuffle=1)
    assert ws.ne == 1 and far > 1e-3 and far > 5 * abs(own), "the shuffled twin imitates another body's choices with the same life's fitness"


def test_a_life_is_not_imitated_for_a_few_coins_while_its_peers_have_earned_almost_nothing_or_are_too_few():
    net, n = small(), 4
    g = torch.Generator().manual_seed(13)
    w = learner(net, n, write_life=1.0, write_elite=5.0)
    w.life_need, w.life_min = 1, 1
    warm(w, net, g, n)
    for k in range(60):
        w.past.append(0.1 * (k % 2))
    w.S[0] += 1.0
    w.cd[0], w.R[0] = 5.0, 0.6
    w.life(0)
    assert w.ne == 0 and w.stats["lives"] == 1, "0.6 pay is ten spreads above peers who earned 0.05, and still under five floors"
    w.S[0] += 1.0
    w.cd[0], w.R[0] = 5.0, 50.0
    w.life(0)
    assert w.ne == 1
    w2 = learner(small(), n, write_life=1.0, write_elite=5.0)
    w2.life_need, w2.life_min, w2.ready = 1, 1, True
    for k in range(10):
        w2.past.append(0.0)
    w2.S[0] += 1.0
    w2.cd[0], w2.R[0] = 5.0, 50.0
    w2.life(0)
    assert w2.ne == 0, "with fewer than 50 peer lives nothing is called far above them"


def test_dump_keeps_every_tick_and_every_pay(tmp_path):
    from scripts.one import Dump
    d = Dump(tmp_path, stride=3, every=7)
    rng = np.random.default_rng(0)
    n, hs, toks = 4, [], []
    for t in range(100, 114):
        h, tok = rng.standard_normal((n, 16)).astype(np.float32), rng.integers(-128, 127, (n, 2, 3, 5)).astype(np.int8)
        if t == 103:
            d.pay(t, 2, 0.1, 1)
        hs.append(h)
        toks.append(tok)
        d.add(t, tok, h, still(n), np.full(n, t // 105), np.ones(n, bool), np.zeros(n, bool), np.zeros((n, 8), np.float16), np.full(n, t, np.float32), np.zeros(n, np.float32), np.arange(n) == t % n, np.full(n, 0.5 * t, np.float32))
    d.close()
    files = sorted((tmp_path / "dump").glob("d*.npz"))
    assert [f.name for f in files] == ["d00000100.npz", "d00000107.npz"]
    z0, z1 = (np.load(f) for f in files)
    assert z0["h"].shape == (7, n, 16) and z0["tok"].shape == (3, n, 2, 3, 5) and int(z0["stride"]) == 3
    assert np.allclose(z0["h"], np.stack(hs[:7]).astype(np.float16)) and np.array_equal(z0["tok"], np.stack(toks[0:7:3])) and np.array_equal(z1["tok"], np.stack(toks[7:14:3]))
    assert z0["pay"].tolist() == [[103.0, 2.0, 0.1, 1.0]] and z1["pay"].shape == (0, 4)
    assert z0["phi"][:, 0].tolist() == list(range(100, 107)) and z1["lid"][0, 0] == 1 and z0["fresh"][1].tolist() == [False, True, False, False]
    assert z1["peak"][:, 3].tolist() == [0.5 * t for t in range(107, 114)]
    q = Dump(tmp_path / "bare", stride=-1, every=2)
    for t in range(2):
        q.add(t, toks[t], hs[t], still(n), np.zeros(n), np.ones(n, bool), np.zeros(n, bool), np.zeros((n, 8), np.float16), np.zeros(n), np.zeros(n), np.zeros(n, bool), np.zeros(n))
    q.close()
    assert np.load(tmp_path / "bare" / "dump" / "d00000000.npz")["tok"].size == 0


def test_own_record_pays_each_rise_of_the_lifes_record_and_nothing_for_its_first_reading_or_for_coming_back():
    from scripts.one import OwnRecord
    o = OwnRecord(3)
    lit, none = np.ones(3, bool), np.zeros(3, bool)
    assert o(np.array([1.0, 5.0, 0.0]), lit, np.ones(3, bool)).tolist() == [0.0, 0.0, 0.0], "a life's first reading sets its record and pays nothing"
    assert o(np.array([1.5, 4.0, 9.0]), np.array([True, True, False]), none).tolist() == [0.5, 0.0, 0.0], "a dark tick neither pays nor sets a record"
    assert o(np.array([1.2, 5.5, 0.4]), lit, none).tolist() == [0.0, 0.5, 0.4]
    assert o.state().tolist() == [1.5, 5.5, 0.4000000059604645]
    assert o(np.array([9.0, 9.0, 0.5]), lit, np.array([True, False, False])).round(4).tolist() == [0.0, 3.5, 0.1], "a new life starts its own record"


def test_the_far_critic_credits_a_held_decision_with_the_value_it_led_to_less_the_value_it_started_from():
    net, n = small(), 4
    g = torch.Generator().manual_seed(3)
    w = learner(net, n)
    warm(w, net, g, n)
    w.far, w.far_gi = (lambda x: x[:, -1:].float()), 0
    go = still(n)
    go[:, 0], go[:, 1] = 5, 1
    keys = {r: torch.randn(n, net.d, generator=g) for r in range(200, 232)}
    val = lambda r: 0.25 if r < 215 else 1.0
    none = np.zeros(n, bool)
    for r in range(200, 232):
        w.see(r, keys[r], go if r == 200 else still(n), net.act(keys[r], None), on(n, 0) if r == 200 else none, None, np.zeros(n, np.int64), sw=none, p_sw=np.full(n, 0.1), free=none,
              far_x=torch.cat([keys[r], torch.full((n, 1), val(r))], -1))
    w.outcome(229, 0, 2.0, counter=True)
    drain(w)
    first = torch.outer((pad32(torch.as_tensor(go).long()) - probs(net.act(keys[200], None)).float())[0], w.keys(keys[200])[1][0])
    got = w.Bc[0, :NA].float()
    want = (2.0 * GAMMA ** 29 + GAMMA ** 31 * 1.0 - 0.25) * first
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-5), (got - want).abs().max()
    for wrong in (2.0 * GAMMA ** 29 + GAMMA ** 30 - 0.25, 2.0 * GAMMA ** 29 + GAMMA ** 31 - 1.0, 2.0 * GAMMA ** 29, 2.0 * GAMMA ** 29 + GAMMA ** 31 * 0.25 - 0.25):
        assert not torch.allclose(got, wrong * first, rtol=1e-4, atol=1e-5), "an off-by-one bootstrap, the present value in place of the next, or no critic must not pass"
    assert float(w.T.abs().sum()) == 0.0, "with the far critic the linear critic's term stays out of the credit"


def test_fresh_ground_pays_a_place_once_per_life_and_nothing_for_standing():
    from scripts.one import Fresh
    f = Fresh(2, cap=8, k=2, every=1)
    lit, none = np.ones(2, bool), np.zeros(2, bool)
    a, b = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    assert f(a, lit, np.ones(2, bool), 0).tolist() == [1.0, 1.0], "a life that has been nowhere finds every place new"
    assert f(a, lit, none, 1).tolist() == [1.0, 1.0], "until it holds as many places as it compares against"
    assert np.allclose(f(a, lit, none, 2), [0.0, 0.0], atol=1e-6), "standing where it stood pays nothing"
    out = f(b, lit, none, 3)
    assert np.isclose(out[0], 1.0) and np.isclose(out[1], 0.0, atol=1e-6), "new ground is new, old ground is not"
    assert f(a, np.array([True, False]), np.array([False, True]), 4).tolist()[1] == 0.0, "a dark tick reads nothing"
    assert f(b, lit, none, 5)[1] == 1.0, "a new life has been nowhere, whatever the last one saw"


def test_a_button_switched_off_is_never_credited_and_the_others_are_credited_as_before():
    from couch.agent.one import STICK
    n, out = 4, {}
    for off in ("", "5"):
        net, g = small(), torch.Generator().manual_seed(1)
        w = learner(net, n, pad_off=off)
        warm(w, net, g, n)
        go = still(n)
        go[:, 0], go[:, 1] = 5, 1
        see(w, net, 1000, torch.randn(n, net.d, generator=g), go, np.ones(n, bool))
        out[off] = w.buf[-1][2].clone()
    assert float(out[""][:, STICK + 5].abs().min()) > 0 and float(out["5"][:, STICK + 5].abs().max()) == 0.0
    keep = [j for j in range(out[""].shape[1]) if j != STICK + 5]
    assert torch.equal(out[""][:, keep], out["5"][:, keep])


def test_a_place_pays_once_per_life_less_the_more_every_life_has_stood_there_and_ground_nobody_reached_pays_in_full():
    from scripts.one import Nodes
    nd = Nodes(2, same=0.8, every=10)
    a, b = torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0])
    near, off = torch.nn.functional.normalize(torch.tensor([0.9, 0.3, 0.0]), dim=0), torch.nn.functional.normalize(torch.tensor([0.7, 0.0, 0.72]), dim=0)
    lit, no = np.ones(2, bool), np.zeros(2, bool)
    out = nd(torch.stack([a, a]), lit, no, 0)
    assert out[0] == 1.0 and np.isclose(out[1], 2 ** -0.5), "the first body makes the place, the second is its second visit"
    assert nd(torch.stack([b, b]), lit, no, 5).sum() == 0 and nd.m == 1, "read once a second, not between"
    out = nd(torch.stack([near, b]), lit, no, 10)
    assert out[0] == 0.0 and out[1] == 1.0 and nd.m == 2, "a reading near a place is that place and pays nothing twice in a life; a new place pays in full"
    out = nd(torch.stack([a, b]), lit, np.array([True, False]), 20)
    assert np.isclose(out[0], 4 ** -0.5) and out[1] == 0.0, "a new life is paid again, by how worn the place is"
    assert nd.N[:2].tolist() == [4.0, 2.0]
    out = nd(torch.stack([off, a]), np.array([True, False]), no, 30)
    assert out[0] == 1.0 and out[1] == 0.0 and nd.m == 3 and nd.N[0] == 4.0, "a reading under the match is a new place; a dark body neither pays nor wears a place"
