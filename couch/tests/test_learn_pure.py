import math

import numpy as np
import torch

from couch.learn import losses, rewards
from couch.learn.vtrace import actor_loss, critic_loss, vtrace
from couch.student.heads import bin_centers, symexp, symlog, twohot, twohot_decode

GAMMA = 0.997


def test_twohot_roundtrip():
    x = torch.tensor([-1e6, -300.0, -7.5, -1.0, -0.01, 0.0, 0.3, 2.0, 45.0, 1e4])
    y = twohot_decode(twohot(x).log())
    assert torch.allclose(y, x.clamp(-4.8e8, 4.8e8), rtol=1e-3, atol=1e-3)
    assert torch.allclose(twohot(x).sum(-1), torch.ones(10))


def test_kl_balancing_freebits():
    q = torch.randn(4, 64, 32, requires_grad=True)
    p = (q.detach() + 1e-3 * torch.randn(4, 64, 32)).requires_grad_()
    dyn, rep = losses.kl_balanced(q, p, free_bits=1.0)
    assert dyn.item() == 1.0 and rep.item() == 1.0
    (dyn + rep).backward()
    assert q.grad.abs().sum() == 0 and p.grad.abs().sum() == 0
    q = torch.randn(4, 64, 32, requires_grad=True)
    p = (3 * torch.randn(4, 64, 32)).requires_grad_()
    dyn, rep = losses.kl_balanced(q, p, free_bits=1.0)
    assert dyn.item() > 1.0 and rep.item() > 1.0
    dyn.backward()
    assert q.grad is None and p.grad.abs().sum() > 0
    p.grad = None
    rep.backward()
    assert q.grad.abs().sum() > 0 and p.grad is None


def vtrace_ref(r, v, v_boot, log_ratio, cont, disc, seg_end, lam):
    B, T = r.shape
    tgt = np.zeros((B, T))
    adv = np.zeros((B, T))
    for b in range(B):
        start = 0
        for t in range(T):
            if not seg_end[b, t]:
                continue
            for s in range(start, t + 1):
                acc, w = 0.0, 1.0
                for u in range(s, t + 1):
                    rho = min(1.0, math.exp(log_ratio[b, u]))
                    g = disc[b, u] * cont[b, u]
                    vn = v_boot[b, u] if u == t else v[b, u + 1]
                    acc += w * rho * (r[b, u] + g * vn - v[b, u])
                    w *= g * lam * rho
                tgt[b, s] = v[b, s] + acc
            start = t + 1
        for t in range(T):
            rho = min(1.0, math.exp(log_ratio[b, t]))
            vn = v_boot[b, t] if seg_end[b, t] else tgt[b, t + 1]
            adv[b, t] = rho * (r[b, t] + disc[b, t] * cont[b, t] * vn - v[b, t])
    return tgt, adv


def random_batch(rng, B=3, T=24):
    r = rng.normal(size=(B, T))
    v = rng.normal(size=(B, T))
    v_boot = rng.normal(size=(B, T))
    log_ratio = rng.normal(scale=0.7, size=(B, T))
    disc = GAMMA ** rng.integers(1, 4, size=(B, T))
    seg_end = rng.random((B, T)) < 0.15
    seg_end[:, -1] = True
    cont = np.where(seg_end & (rng.random((B, T)) < 0.5), 0.0, 1.0)
    return r, v, v_boot, log_ratio, cont, disc, seg_end


def test_vtrace_reference():
    rng = np.random.default_rng(0)
    r, v, v_boot, log_ratio, cont, disc, seg_end = random_batch(rng)
    t = [torch.tensor(x) for x in (r, v, v_boot, log_ratio, cont, disc)]
    valid = torch.ones(r.shape, dtype=torch.bool)
    tgt, adv = vtrace(*t, torch.tensor(seg_end), valid, 0.95)
    tgt_ref, adv_ref = vtrace_ref(r, v, v_boot, log_ratio, cont, disc, seg_end, 0.95)
    assert np.allclose(tgt.numpy(), tgt_ref, atol=1e-5) and np.allclose(adv.numpy(), adv_ref, atol=1e-5)
    log0 = torch.zeros_like(t[3])
    tgt, _ = vtrace(t[0], t[1], t[2], log0, t[4], t[5], torch.tensor(seg_end), valid, 1.0)
    B, T = r.shape
    for b in range(B):
        start = 0
        for e in range(T):
            if not seg_end[b, e]:
                continue
            for s in range(start, e + 1):
                g, ret = 1.0, 0.0
                for u in range(s, e + 1):
                    ret += g * r[b, u]
                    g *= disc[b, u] * cont[b, u]
                ret += g * v_boot[b, e]
                assert abs(tgt[b, s].item() - ret) < 1e-5
            start = e + 1
    valid[:, 16:] = False
    seg_end2 = torch.tensor(seg_end)
    seg_end2[:, 15] = False
    tgt2, adv2 = vtrace(*t, seg_end2, valid, 0.95)
    assert (tgt2[:, 16:] == 0).all() and (adv2[:, 16:] == 0).all()
    se = seg_end.copy()
    se[:, 15] = True
    tgt3, _ = vtrace(*[x[:, :16] for x in t], torch.tensor(se[:, :16]), valid[:, :16], 0.95)
    assert torch.allclose(tgt2[:, :16], tgt3, atol=1e-5)


def test_actor_critic_losses():
    B, T = 2, 5
    valid = torch.ones(B, T, dtype=torch.bool)
    v1 = torch.randn(B, T, 255, requires_grad=True)
    v2 = torch.randn(B, T, 255, requires_grad=True)
    tgt = torch.randn(B, T)
    lc = critic_loss(v1, v2, tgt, tgt + 1, tgt - 1, valid)
    lc.backward()
    assert lc.item() > 0 and v1.grad.abs().sum() > 0 and v2.grad.abs().sum() > 0
    logp = torch.randn(B, T, 15, requires_grad=True)
    adv = torch.randn(B, T)
    la = actor_loss(logp, torch.zeros(B, T), adv, 4.0, valid)
    la.backward()
    assert torch.allclose(logp.grad, -(adv / 4.0)[..., None].expand(B, T, 15) / (B * T))


def random_segments(rng, T):
    inst = np.cumsum(rng.random(T) < 0.1)
    completion = (rng.random(T) < 0.08).astype(np.int64)
    life_lost = (rng.random(T) < 0.05).astype(np.int64)
    reset = (rng.random(T) < 0.03).astype(np.int64)
    return inst, completion, life_lost, reset


def test_shaping_telescopes():
    rng = np.random.default_rng(1)
    for _ in range(20):
        T = int(rng.integers(5, 60))
        inst, completion, life_lost, reset = random_segments(rng, T)
        seg, kind = rewards.segments(inst, completion, life_lost, reset)
        phi = rng.random(T + 1)
        F = rewards.shaping(phi, GAMMA, kind)
        for s in np.unique(seg):
            idx = np.flatnonzero(seg == s)
            t0, t1 = idx[0], idx[-1]
            n = t1 - t0 + 1
            total = sum(GAMMA ** (t - t0) * F[t] for t in idx)
            phi_end = 0.0 if kind[t1] else phi[t1 + 1]
            assert abs(total - (GAMMA**n * phi_end - phi[t0])) < 1e-6
            if kind[t1]:
                assert F[t1] == -phi[t1]
    phi = np.array([0.7, 0.7, 0.0, 0.0, 0.0, 0.7, 0.7])
    F = rewards.shaping(phi, GAMMA, np.zeros(6, np.int64))
    total = sum(GAMMA**t * F[t] for t in range(6))
    assert abs(total - (GAMMA**6 * 0.7 - 0.7)) < 1e-6
    assert F[1] < 0 and F[4] > 0


def test_static_trajectory_drains_only_boundary():
    T = 30
    phi = np.full(T + 1, 0.6)
    F = rewards.shaping(phi, GAMMA, np.zeros(T, np.int64))
    assert np.allclose(F, (GAMMA - 1) * 0.6)
    r = rewards.compose(np.zeros(T), F, np.zeros(T), np.zeros(T))
    assert abs(sum(GAMMA**t * r[t] for t in range(T)) - (GAMMA**T * 0.6 - 0.6)) < 1e-6
    kind = np.zeros(T, np.int64)
    kind[-1] = 1
    F = rewards.shaping(phi, GAMMA, kind)
    assert abs(sum(GAMMA**t * F[t] for t in range(T)) + 0.6) < 1e-6
    assert (F[:-1] < 0).all() and F[-1] == -0.6


def test_compose_weights():
    r = rewards.compose(np.array([1.0, 0.0]), np.array([0.1, 0.2]), np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    assert np.allclose(r, [1.1, 0.2 + 5.0 - 0.5])
    assert np.allclose(
        rewards.compose(np.array([1.0]), np.array([0.1]), np.zeros(1), np.zeros(1), w_completion=0), [0.1]
    )


def test_reset_is_terminal():
    inst = np.array([0, 0, 0, 0, 0, 0])
    reset = np.array([0, 0, 1, 0, 0, 0])
    seg, kind = rewards.segments(inst, np.zeros(6), np.zeros(6), reset)
    assert list(seg) == [0, 0, 0, 1, 1, 1] and kind[2] == 3
    phi = np.array([0.3, 0.5, 0.9, 0.2, 0.4, 0.4, 0.4])
    F = rewards.shaping(phi, GAMMA, kind)
    assert F[2] == -0.9
    r = rewards.compose(np.zeros(6), F, np.zeros(6), np.zeros(6))
    assert r[2] == -0.9
    death = np.array([0, 0, 0, 0, 1, 0])
    seg, kind = rewards.segments(inst, np.array([0, 0, 0, 0, 1, 0]), death, reset)
    assert list(seg) == [0, 0, 0, 1, 1, 2] and kind[4] == 2
    r = rewards.compose(np.zeros(6), np.zeros(6), np.zeros(6), death)
    assert r[4] == -0.5
    v = torch.zeros(1, 6) + 3.0
    cont = torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0, 1.0]])
    seg_end = torch.tensor([[False, False, True, False, False, True]])
    disc = torch.full((1, 6), GAMMA)
    tgt, _ = vtrace(
        torch.tensor(r)[None].float(), v, v + 7, torch.zeros(1, 6), cont, disc, seg_end, seg_end | True, 1.0
    )
    assert abs(tgt[0, 2].item() - r[2]) < 1e-6
    assert abs(tgt[0, 5].item() - (r[5] + GAMMA * 10.0)) < 1e-6


def test_masked_reward_to_preceding_decision():
    g = 0.9
    r_L = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    mask = np.array([0, 1, 1, 0, 0, 1])
    seg = np.zeros(6, np.int64)
    r, disc, keep = rewards.carry_forward(r_L, mask, seg, g)
    assert list(keep) == [0, 3, 4]
    assert np.allclose(r, [1.0 + g * 2.0 + g**2 * 3.0, 4.0, 5.0 + g * 6.0])
    assert np.allclose(disc, [g**3, g, g**2])
    seg = np.array([0, 0, 0, 1, 1, 1])
    mask = np.array([0, 0, 1, 1, 0, 0])
    r, disc, keep = rewards.carry_forward(r_L, mask, seg, g)
    assert list(keep) == [0, 1, 4, 5]
    assert np.allclose(r, [1.0, 2.0 + g * 3.0, 5.0 + 4.0, 6.0])
    assert np.allclose(disc, [g, g**2, g, g])
    rng = np.random.default_rng(3)
    for _ in range(20):
        T = int(rng.integers(4, 40))
        inst, completion, life_lost, reset = random_segments(rng, T)
        seg, _ = rewards.segments(inst, completion, life_lost, reset)
        mask = (rng.random(T) < 0.4).astype(np.int64)
        r_L = rng.normal(size=T)
        r, disc, keep = rewards.carry_forward(r_L, mask, seg, 1.0)
        assert (np.diff(keep) > 0).all() and (mask[keep] == 0).all() and np.all(disc == 1.0)
        live = np.isin(seg, seg[keep])
        assert abs(r.sum() - r_L[live].sum()) < 1e-9
        r, disc, keep = rewards.carry_forward(r_L, mask, seg, g)
        ends = [np.flatnonzero(seg == seg[i])[-1] + 1 for i in keep]
        nxt = [keep[n + 1] if n + 1 < len(keep) and seg[keep[n + 1]] == seg[i] else ends[n] for n, i in enumerate(keep)]
        assert np.allclose(disc, [g ** (j - i) for i, j in zip(keep, nxt, strict=True)])


def test_pred_open_plan_idm():
    B, K, P = 2, 5, 12
    F = torch.randn(B, 3, P, 8)
    c = torch.randn(B, 3, 4)
    assert losses.pred_loss(F, F, c, c).item() == 0
    assert abs(losses.pred_loss(F + 1, F, c, c + 1).item() - (8 + 4)) < 1e-5
    valid = torch.ones(B, K, dtype=torch.bool)
    valid[1, 2:] = False
    fk = torch.zeros(B, K, P, 8)
    lo = losses.open_loop_loss(fk + 1, fk, valid)
    assert abs(lo.item() - 8 * (sum(0.5**k for k in range(1, 6)) + 0.5 + 0.25) / 2) < 1e-5
    logits = torch.zeros(4, 32)
    lp = losses.plan_loss(
        logits,
        torch.tensor([1, 2, 3, -1]),
        symlog(torch.tensor([2.0, 3.0, 1.0, 0.0])),
        torch.tensor([2.0, 3.0, 1.0, 5.0]),
        torch.tensor([1, 1, 1, 0]),
    )
    assert abs(lp.item() - math.log(32)) < 1e-5
    a = torch.randint(0, 3, (B, 4, 3))
    a[..., 0] = torch.randint(0, 25, (B, 4))
    li = losses.idm_loss(
        [torch.zeros(B, 4, 25), torch.zeros(B, 4, 3), torch.zeros(B, 4, 3)], a, torch.ones(B, 4, dtype=torch.bool)
    )
    assert abs(li.item() - (math.log(25) + 2 * math.log(3))) < 1e-5


def test_sem_mgr_losses():
    B = 3
    vals = torch.zeros(B, 8)
    vals[:, :3] = symexp(bin_centers()[[140, 127, 100]])
    vals[:, 1] = 0.5
    is_bar = torch.zeros(B, 8, dtype=torch.bool)
    is_bar[:, 1] = True
    val_mask = torch.zeros(B, 8, dtype=torch.bool)
    val_mask[:, :3] = True
    logits = torch.zeros(B, 8, 256)
    logits[:, :, :255] = twohot(vals).log().clamp(min=-30)
    lh = losses.hud_loss(logits, vals, val_mask, is_bar)
    assert abs(lh.item() - math.log(2) / 3) < 1e-4
    P = 10
    tgt = torch.zeros(B, P)
    tgt[:, 3] = 1
    pl = torch.zeros(B, P)
    pl[:, 3] = 30
    visible = torch.ones(B)
    lg = losses.ground_loss(pl, tgt, torch.full((B,), 30.0), visible, torch.ones(B, dtype=torch.bool))
    assert lg.item() < 1e-5
    x = torch.randn(B, 256)
    assert losses.cos_loss(x, x, torch.ones(B, dtype=torch.bool)).item() < 1e-6
    assert abs(losses.cos_loss(x, -x, torch.ones(B, dtype=torch.bool)).item() - 2) < 1e-5
    lc = losses.contract_loss(
        torch.zeros(B, 8),
        torch.zeros(B, 6),
        torch.zeros(B, 9),
        symlog(torch.tensor([8.0, 1.0, 2.0])),
        torch.zeros(B, dtype=torch.long),
        torch.zeros(B, dtype=torch.long),
        torch.zeros(B, dtype=torch.long),
        torch.tensor([8.0, 1.0, 2.0]),
        torch.ones(B),
        torch.ones(B, dtype=torch.bool),
    )
    assert abs(lc.item() - (math.log(8) + math.log(6) + math.log(9))) < 1e-5
    y = symexp(bin_centers()[[127, 150, 90]])
    q = twohot(y).log().clamp(min=-30)
    assert losses.qh_loss(q, q, y).item() < 1e-4
    ls = losses.succ_loss(
        torch.zeros(B, 5), torch.tensor([5.0, 1.0, 9.0]).log(), torch.tensor([0, 1, 0]), torch.tensor([5.0, 3.0, 9.0])
    )
    assert abs(ls.item() - math.log(5)) < 1e-5


def test_masked_terminal_and_truncation_bootstraps():
    gamma = 0.9
    r = np.array([0.0, 0.0, 5.0, 100.0, 1.0, 2.0])
    mask, inst = np.array([0, 1, 1, 0, 1, 0]), np.array([1, 1, 1, 2, 2, 3])
    terminal = np.array([0, 0, 1, 0, 0, 0])
    seg, kind = rewards.segments(inst, terminal, terminal * 0, terminal * 0)
    packed, disc, keep = rewards.carry_forward(r, mask, seg, gamma)
    assert keep.tolist() == [0, 3, 5] and np.allclose(packed, [5 * gamma**2, 100 + gamma, 2])
    next_index = np.array([3, 5, 6])
    cont = kind[next_index - 1] == 0
    args = [torch.tensor(x)[None] for x in (packed, np.zeros(3), np.full(3, 10), np.zeros(3), cont, disc)]
    target, _ = vtrace(*args, torch.ones(1, 3, dtype=torch.bool), torch.ones(1, 3, dtype=torch.bool), 1.0)
    assert np.allclose(target, [[5 * gamma**2, 100 + gamma + gamma**2 * 10, 2 + gamma * 10]])
    leading = rewards.carry_forward(np.array([4.0, 5.0, 6.0]), np.array([1, 1, 0]), np.zeros(3), gamma)
    assert leading[2].tolist() == [2] and leading[0][0] == 6 + 4 + gamma * 5 and leading[1][0] == gamma
