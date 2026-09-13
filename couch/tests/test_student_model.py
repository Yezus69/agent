import time

import pytest
import torch

from couch.configs import load
from couch.student.model import Student, entropy, logprob, sample, split_logits

FACTORS = [("stick_l", "grid", 25), ("btn", "tap_hold", 14)]
P, R, C, S, L, K = 300, 15, 20, 15, 67, 32
SIZES = [25] + [3] * 14
SPEC_GROUPS = {"WM": 107.1, "MEM": 4.5, "PLAN": 10.0, "ACTOR": 8.3, "CRITIC": 15.7, "SEM": 3.7, "MGR": 6.0}


def build(device="cpu"):
    torch.manual_seed(0)
    return Student(P, R, C, FACTORS, load("sm64")["student"]).to(device)


@pytest.fixture(scope="module")
def student():
    return build()


def actions(*shape):
    return torch.stack([torch.randint(0, s, shape) for s in SIZES], -1)


def inputs(*lead, device="cpu"):
    def rn(*s):
        return torch.randn(*lead, *s, device=device)

    def zb(*s):
        return torch.zeros(*lead, *s, dtype=torch.uint8, device=device)

    x = dict(F=rn(P, 128), c=rn(192), hud_feat=rn(8, 128), hud_mask=zb(8), tgt_feat=rn(6, 128), tfeats=rn(6, 8))
    x["tgt_mask"] = zb(6)
    goal = dict(goal_inputs=rn(936), flags=rn(32), ledger_in=rn(8, 520), ledger_mask=zb(8), ledger_flags=rn(16))
    planner = dict(node_desc=rn(K, 256), node_feats=rn(K, 6), adj=zb(K, K), nmask=zb(K), desc_cur=rn(256))
    planner["desc_goal"], planner["goal_is_place"] = rn(256), torch.zeros(*lead, dtype=torch.bool, device=device)
    planner["nmask"][..., : K // 2] = 1
    return x, goal, planner


def test_groups_partition(student):
    g = student.groups()
    assert list(g) == ["WM", "MEM", "PLAN", "ACTOR", "CRITIC", "SEM", "MGR"]
    print()
    for k, ps in g.items():
        n = sum(p.numel() for p in ps) / 1e6
        print(f"group {k:6s} {n:7.2f}M  spec {SPEC_GROUPS[k]:6.1f}M")
        assert abs(n - SPEC_GROUPS[k]) / SPEC_GROUPS[k] < 0.2, k
    student.print_sizes()


def test_step_convention(student):
    x, goal, planner = inputs(1)
    x.update(goal)
    x.update(planner)
    x["a_prev"] = actions(1).to(torch.int16)
    state = student.init_state(1, "cpu")
    ring0 = state["ring"]
    for n in range(3):
        h0, z0 = state["h"].clone(), state["z"].clone()
        with torch.no_grad():
            h_expect = student.rssm.gru(h0, z0, student.rssm.action_emb(x["a_prev"].long()))
        out, state = student.step(x, state)
        assert torch.allclose(out["h"], h_expect) and (state["h"] == out["h"]).all() and (state["z"] == out["z"]).all()
        assert state["ring"] is ring0 and state["t"].item() == n + 1 and state["ring"][3][0, : n + 1].all()
        assert (state["ring"][3][0, n + 1 :] == 0).all() and state["ring"][4].item() == n + 1
        x["a_prev"] = actions(1).to(torch.int16)
    assert [p.shape for p in out["pi_logits"]] == [(1, s) for s in SIZES]
    assert [p.shape for p in out["idm_logits"]] == [(1, s) for s in SIZES]
    assert out["V1"].shape == out["V2"].shape == out["R_L"].shape == (1, 255)
    assert out["D_goal"].shape == out["C_phys"].shape == (1,)
    assert out["loc"].shape == out["intent_next"].shape == out["tnode"].shape == (1, 256)
    assert out["E_pool"].shape == (1, 1024) and out["hud"].shape == (1, 8, 256)
    assert [c.shape for c in out["contract"]] == [(1, 8), (1, 6), (1, 9), (1,)]
    assert out["z"].shape == (1, 2048) and out["z"].view(64, 32).sum(-1).eq(1).all()
    assert (state["E_pool_prev"] == out["E_pool"]).all()
    assert all(torch.isfinite(v).all() for v in out.values() if torch.is_tensor(v))


def test_wm_forward_st(student):
    B, T = 2, 3
    x, _, _ = inputs(B, T)
    a = actions(B, T)
    wm, state = student.wm_forward(x, a, student.init_state(B, "cpu"))
    assert wm["hz"].shape == (B, T, 5120) and wm["E_pool"].shape == (B, T, 1024)
    assert wm["q_logits"].shape == wm["p_logits"].shape == (B, T, 64, 32)
    assert wm["F_hat"].shape == (B, T, P, 128) and wm["c_hat"].shape == (B, T, 192)
    assert wm["cont_logit"].shape == (B, T) and wm["loc"].shape == (B, T, 256)
    assert [p.shape for p in wm["idm_logits"]] == [(B, T - 1, s) for s in SIZES]
    assert state["h"].shape == (B, 3072) and (wm["hz"][:, 0, :3072] == 0).all()
    z = wm["hz"][..., 3072:].detach().view(B, T, 64, 32)
    assert ((z == 0) | (z == 1)).all() and z.sum(-1).eq(1).all()
    ((wm["c_hat"] * torch.randn_like(wm["c_hat"])).sum() + wm["loc"].sum()).backward(retain_graph=True)
    assert student.rssm.post[0].weight.grad.abs().sum() > 0
    assert student.compressor.out[0].weight.grad.abs().sum() > 0
    assert student.compressor.patch.weight.grad.abs().sum() == 0
    assert student.rssm.prior_[0].weight.grad.abs().sum() == 0
    student.zero_grad()
    (wm["F_hat"] * torch.randn_like(wm["F_hat"])).sum().backward()
    assert student.decoder.blocks[0].o.weight.grad.abs().sum() > 0 and student.rssm.post[0].weight.grad.abs().sum() == 0
    student.zero_grad()


def test_open_loop(student):
    B, Kk = 2, 4
    F_hat = student.open_loop(torch.randn(B, 3072), torch.zeros(B, 2048), actions(B, Kk))
    assert F_hat.shape == (B, Kk, P, 128) and torch.isfinite(F_hat).all()


def grads(m):
    return sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)


def test_goal_path_ownership(student):
    B, T = 2, 3
    _, goal, planner = inputs(B, T)
    hz = torch.randn(B, T, 5120, requires_grad=True)
    t = torch.arange(T)[None].repeat(B, 1)
    ring = student.ring.init_state(B, "cpu")
    gi, fl, li, lm = goal["goal_inputs"], goal["flags"], goal["ledger_in"], goal["ledger_mask"]
    out, ring = student.goal_path(hz, t, gi, li, lm, ring)
    u = torch.cat([hz.detach(), out["s_prime"]], -1)
    pl = {k: v.flatten(0, 1) for k, v in planner.items()}
    p, nl, dist = student.plan(pl, out["gctx"].detach().flatten(0, 1), u.detach().flatten(0, 1), 2)
    out.update(p=p.view(B, T, -1), next_logits=nl.view(B, T, -1), dist_symlog=dist.view(B, T))
    out["pi_logits"], out["V1"], out["V2"] = student.policy(u, out["p"], out["gctx"], fl)
    assert out["gctx"].shape == (B, T, 256) and out["s_prime"].shape == (B, T, 512) and out["p"].shape == (B, T, 512)
    assert [p.shape for p in out["pi_logits"]] == [(B, T, s) for s in SIZES]
    assert out["V1"].shape == out["V2"].shape == out["R_L"].shape == (B, T, 255)
    assert out["D_goal"].shape == out["dist_symlog"].shape == (B, T) and out["next_logits"].shape == (B, T, K)
    assert out["lt"].shape == (B, T, 256) and ring[3].sum() == B * T
    sum(p.sum() for p in out["pi_logits"]).backward(retain_graph=True)
    assert grads(student.actor) > 0 and grads(student.goal) > 0 and grads(student.ring) > 0
    assert grads(student.planner) > 0
    assert grads(student.v1) == 0 and grads(student.aux) == 0 and grads(student.r_l) == 0 and hz.grad is None
    student.zero_grad()
    (out["V1"].sum() + out["V2"].sum()).backward(retain_graph=True)
    assert grads(student.v1) > 0 and grads(student.v2) > 0 and grads(student.ring) > 0
    assert grads(student.planner) == 0 and grads(student.goal) == 0 and grads(student.actor) == 0 and hz.grad is None
    student.zero_grad()
    (out["R_L"].sum() + out["D_goal"].sum()).backward(retain_graph=True)
    assert grads(student.aux) > 0 and grads(student.r_l) > 0 and grads(student.d_goal) > 0 and hz.grad.abs().sum() > 0
    assert grads(student.goal) == 0 and grads(student.ring) == 0
    student.zero_grad()
    (out["next_logits"].masked_fill(~torch.isfinite(out["next_logits"]), 0).sum() + out["dist_symlog"].sum()).backward()
    assert grads(student.planner) > 0 and grads(student.ring) == 0 and grads(student.goal) == 0
    student.zero_grad()


def test_sem_mgr_hud(student):
    B = 2
    hz = torch.randn(B, 5120, requires_grad=True)
    e_g, lt, lf = torch.randn(B, 256), torch.randn(B, 256), torch.randn(B, 16)
    force = torch.tensor([[True], [False]])
    sem = student.sem_forward(hz, torch.randn(B, P, 128), e_g, torch.eye(8)[:B], lt, lf, force)
    assert sem["ground_logits"].shape == (B, P) and sem["visible"].shape == (B,)
    assert sem["tnode"].shape == sem["intent"].shape == (B, 256)
    assert sem["type"].shape == (B, 8) and sem["success"].shape == (B, 6)
    assert sem["elem"].shape == (B, 9) and sem["k"].shape == (B,)
    (sem["tnode"].sum() + sem["ground_logits"].sum()).backward()
    assert hz.grad is None and grads(student.sem) > 0 and grads(student.grounder) > 0 and grads(student.aux) == 0
    student.zero_grad()
    mgr = student.mgr_forward(torch.randn(B, 5120), torch.randn(B, 256), lt, lf, torch.randn(B, 3, 256))
    assert mgr["Q_H1"].shape == mgr["Q_H2"].shape == (B, 3, 255)
    assert mgr["P_succ"].shape == (B, 3, 5) and mgr["log_dur"].shape == (B, 3)
    assert student.hud_forward(torch.randint(0, 256, (B, 8, 3, 64, 64), dtype=torch.uint8)).shape == (B, 8, 256)


def test_pi_helpers(student):
    torch.manual_seed(0)
    flat = torch.randn(4, 6, L) * 5
    logits = student.split_logits(flat)
    assert [x.shape[-1] for x in logits] == SIZES
    assert all((a == b).all() for a, b in zip(logits, split_logits(flat, SIZES), strict=True))
    g = torch.Generator().manual_seed(1)
    a = student.sample(logits, g)
    assert a.shape == (4, 6, S) and a.dtype == torch.long
    assert (a[..., 0] < 25).all() and (a[..., 1:] < 3).all() and (a >= 0).all()
    lp = student.logprob(logits, a)
    assert lp.shape == (4, 6, S) and (lp <= 0).all() and (lp >= torch.log(torch.tensor(0.01 / 25))).all()
    p0 = torch.softmax(logits[0].float(), -1) * 0.99 + 0.01 / 25
    assert torch.allclose(lp[..., 0], p0.log().gather(-1, a[..., :1])[..., 0])
    assert torch.allclose(lp, logprob(logits, a))
    ent = student.entropy(logits)
    assert ent.shape == (4, 6, S) and (ent > 0).all() and (ent[..., 0] <= torch.log(torch.tensor(25.0)) + 1e-5).all()
    assert torch.allclose(ent, entropy(logits))
    big = [torch.zeros(1000, s) for s in SIZES]
    big[0][:, 12] = 20
    assert (sample(big, 0.01, g)[:, 0] == 12).float().mean() > 0.97
    g2 = torch.Generator().manual_seed(1)
    assert (student.sample(logits, g2) == a).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_cuda_graph_step():
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    m = build(dev).eval()
    x, goal, planner = inputs(1, device=dev)
    x.update(goal)
    x.update(planner)
    x["a_prev"] = actions(1).to(torch.int16).to(dev)
    state = m.init_state(1, dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(0)
    ac = torch.autocast("cuda", torch.bfloat16, cache_enabled=False)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), ac:
        for _ in range(3):
            m.step(x, state, gen)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    g.register_generator_state(gen)
    with torch.cuda.graph(g), ac:
        out, _ = m.step(x, state, gen)
    t0 = state["t"].item()
    torch.cuda.synchronize()
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    n = 100
    for _ in range(n):
        g.replay()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t1) / n * 1e3
    print(f"\ncuda graph step replay: {ms:.2f} ms/tick")
    assert state["t"].item() == t0 + 110
    assert all(torch.isfinite(v).all() for v in out.values() if torch.is_tensor(v))
    assert all(torch.isfinite(p).all() for p in out["pi_logits"])
    a = m.sample(out["pi_logits"], gen)
    assert a.shape == (1, S)
    assert ms < 20
