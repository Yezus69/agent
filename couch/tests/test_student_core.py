import copy

import pytest
import torch

from couch.student.compressor import Compressor
from couch.student.heads import (
    IDM,
    ActorHead,
    AuxTrunk,
    Bern,
    Critic,
    Decoder,
    HUDHead,
    LedgerTokens,
    Loc,
    MgrHeads,
    SemHeads,
    TwoHotHead,
)
from couch.student.hudcnn import HUDCNN
from couch.student.rssm import RSSM

FACTORS = [("stick_l", "grid", 25), ("btn", "tap_hold", 14)]
P, R, C, B = 300, 15, 20, 2
SIZES = [25] + [3] * 14


@pytest.fixture(scope="module")
def rssm():
    torch.manual_seed(0)
    return RSSM(FACTORS)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def compressor_inputs():
    return (
        torch.randn(B, P, 128),
        torch.randn(B, 192),
        torch.randn(B, 8, 128),
        torch.zeros(B, 8, dtype=torch.uint8),
        torch.randn(B, 6, 128),
        torch.randn(B, 6, 8),
        torch.zeros(B, 6, dtype=torch.uint8),
    )


def test_compressor_shapes():
    E_pool = Compressor(P, R, C)(*compressor_inputs())
    assert E_pool.shape == (B, 1024) and torch.isfinite(E_pool).all()


def test_bf16_streams():
    with torch.autocast("cpu", dtype=torch.bfloat16):
        E_pool = Compressor(P, R, C)(*compressor_inputs())
        F_hat, c_hat = Decoder(P, R, C)(torch.randn(B, 1024))
    assert E_pool.dtype == F_hat.dtype == c_hat.dtype == torch.bfloat16
    assert torch.isfinite(E_pool.float()).all() and torch.isfinite(F_hat.float()).all()


def test_rssm_shapes_st(rssm):
    T = 3
    h0, E_pool = torch.zeros(B, 3072), torch.randn(B, T, 1024)
    a = torch.stack([torch.randint(0, s, (B, T)) for s in SIZES], -1)
    h, z, q, p, h_last = rssm.scan(h0, E_pool, a)
    assert h.shape == (B, T, 3072) and z.shape == (B, T, 2048) and h_last.shape == (B, 3072)
    assert q.shape == (B, T, 64, 32) and p.shape == (B, T, 64, 32)
    assert (h[:, 0] == h0).all()
    zg = z.detach().view(B, T, 64, 32)
    assert ((zg == 0) | (zg == 1)).all() and (zg.sum(-1) == 1).all()
    (z * torch.randn_like(z)).sum().backward()
    assert rssm.post[0].weight.grad.abs().sum() > 0
    assert rssm.prior_[0].weight.grad.abs().sum() == 0
    rssm.zero_grad()


def test_rssm_imagine(rssm):
    h, z0 = torch.randn(B, 3072), torch.zeros(B, 2048)
    a = torch.stack([torch.randint(0, s, (B,)) for s in SIZES], -1)
    h_next, z = rssm.imagine(h, z0, a)
    assert h_next.shape == (B, 3072) and z.shape == (B, 2048) and h_next.dtype == torch.float32
    assert torch.allclose(h_next, rssm.gru(h, z0, rssm.action_emb(a)))


def ref_scan(rssm, h0, E, a):
    hs, zs, qs, ps, h = [], [], [], [], h0
    for t in range(E.shape[1]):
        q, p = rssm.posterior(h, E[:, t]), rssm.prior(h)
        z = rssm.sample(q)
        hs.append(h)
        zs.append(z)
        qs.append(q)
        ps.append(p)
        h = rssm.gru(h, z, rssm.action_emb(a[:, t]))
    return torch.stack(hs, 1), torch.stack(zs, 1), torch.stack(qs, 1), torch.stack(ps, 1), h


@pytest.mark.parametrize("device", ["cpu"] + ["cuda"] * torch.cuda.is_available())
def test_deferred_scan_grads_match_autograd(device):
    torch.manual_seed(0)
    m = RSSM(FACTORS, d_h=48, groups=4, classes=8, emb=4, a_dim=16, e_pool=24).to(device)
    T = 5
    h0 = torch.randn(B, 48, device=device, requires_grad=True)
    E = torch.randn(B, T, 24, device=device, requires_grad=True)
    a = torch.stack([torch.randint(0, s, (B, T), device=device) for s in SIZES], -1)
    w = [torch.randn(B, T, *n, device=device) for n in ((48,), (32,), (4, 8), (4, 8))]
    grads = []
    for scan in (ref_scan, type(m).scan):
        torch.manual_seed(1)
        outs = scan(m, h0, E, a)
        (sum((o * wi).sum() for o, wi in zip(outs[:4], w, strict=True)) + outs[4].sum()).backward()
        grads.append({n: p.grad.clone() for n, p in m.named_parameters()} | {"h0": h0.grad, "E": E.grad})
        m.zero_grad()
        h0.grad = E.grad = None
    assert len(grads[1]) == len(list(m.parameters())) + 2
    for n, g in grads[0].items():
        assert torch.allclose(g, grads[1][n], atol=1e-4, rtol=1e-4), (n, (g - grads[1][n]).abs().max())


def test_gru_dtypes(rssm):
    h, E_pool = torch.randn(B, 3072), torch.randn(B, 1024)
    a = torch.stack([torch.randint(0, s, (B,)) for s in SIZES], -1)
    z = rssm.sample(rssm.posterior(h, E_pool)).detach()
    ref = rssm.gru(h, z, rssm.action_emb(a))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        a_emb = rssm.action_emb(a)
        h_next = rssm.gru(h, z, a_emb)
    assert a_emb.dtype == torch.bfloat16 and h_next.dtype == torch.float32
    assert torch.allclose(h_next, ref, atol=2e-2)
    half = copy.deepcopy(rssm).bfloat16()
    hs, zs, q, p, h_last = half.scan(h, E_pool[:, None].expand(-1, 2, -1), a[:, None].expand(-1, 2, -1))
    assert hs.dtype == h_last.dtype == zs.dtype == torch.float32 and torch.isfinite(h_last).all()
    assert torch.allclose(half.gru(h, z, half.action_emb(a)), ref, atol=2e-2)


def test_action_init_neutral():
    torch.manual_seed(0)
    m = ActorHead(FACTORS)
    logits = m(torch.randn(64, 6432))
    assert [x.shape[-1] for x in logits] == SIZES
    assert (logits[0].argmax(-1) == 12).all()
    pressed = sum(torch.softmax(x, -1)[:, 1:].sum(-1).mean() for x in logits[1:])
    assert 1.0 < pressed.item() < 1.6


def test_hudcnn_shapes():
    m = HUDCNN()
    assert m(torch.randint(0, 256, (B, 8, 3, 64, 64), dtype=torch.uint8)).shape == (B, 8, 128)
    assert m(torch.rand(B, 8, 3, 64, 64)).shape == (B, 8, 128)


def test_idm_sizes():
    m = IDM(FACTORS, R, C)
    out = m(torch.randn(B, P, 128), torch.randn(B, P, 128))
    assert [x.shape for x in out] == [(B, s) for s in SIZES]


def test_heads_shapes():
    A = AuxTrunk()(torch.randn(B, 5120))
    assert A.shape == (B, 1024)
    F_hat, c_hat = Decoder(P, R, C)(A)
    assert F_hat.shape == (B, P, 128) and c_hat.shape == (B, 192)
    x = torch.cat([A, torch.randn(B, 256)], -1)
    assert TwoHotHead(1280)(x).shape == (B, 255)
    assert Bern(1280, 1024)(x).shape == (B, 1) and Bern(1024)(A).shape == (B, 1)
    loc = Loc()(A)
    assert loc.shape == (B, 256) and torch.allclose(loc.norm(dim=-1), torch.ones(B), atol=1e-5)
    assert Critic()(torch.randn(B, 6432)).shape == (B, 255)
    assert HUDHead()(torch.randn(B, 8, 128)).shape == (B, 8, 256)
    lt = LedgerTokens()
    mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0], [0] * 8], dtype=torch.uint8)
    out = lt(torch.randn(B, 8, 520), mask)
    assert out.shape == (B, 256) and (out[1] == 0).all() and out[0].abs().sum() > 0
    flags = torch.randn(B, 16)
    q1, q2, ps, ld = MgrHeads()(torch.randn(B, 5120), torch.randn(B, 256), out, flags, torch.randn(B, 3, 256))
    assert q1.shape == (B, 3, 255) and q2.shape == (B, 3, 255) and ps.shape == (B, 3, 6) and ld.shape == (B, 3)
    sem = SemHeads()
    tn, ty, su, el, k = sem(torch.randn(B, 256), A, out, torch.randn(B, 256))
    it = sem.intent_next(A, out, flags)
    assert tn.shape == (B, 256) and it.shape == (B, 256) and torch.allclose(tn.norm(dim=-1), torch.ones(B), atol=1e-5)
    assert ty.shape == (B, 8) and su.shape == (B, 6) and el.shape == (B, 9) and k.shape == (B,)


def test_print_sizes(rssm):
    rows = [
        ("HUDCNN", HUDCNN(), 0.5),
        ("compressor + pools", Compressor(P, R, C), 10.0),
        ("posterior", rssm.post, 6.3),
        ("prior", rssm.prior_, 5.2),
        ("gru_in", torch.nn.ModuleList([rssm.gru_in, rssm.gru_norm]), 6.7),
        ("LNGRU", torch.nn.ParameterList([rssm.w_ih.weight, rssm.w_hh.weight, rssm.g_i, rssm.g_h, rssm.b]), 56.6),
        ("aux trunk", AuxTrunk(), 6.3),
        ("decoder", Decoder(P, R, C), 10.5),
        ("R_L, D_goal, C_phys, loc", torch.nn.ModuleList([TwoHotHead(1280), Bern(1280, 1024), Bern(1024), Loc()]), 3.3),
        ("IDM", IDM(FACTORS, R, C), 2.5),
        ("actor trunk + heads", ActorHead(FACTORS), 8.0),
        ("critics V1, V2", torch.nn.ModuleList([Critic(), Critic()]), 15.7),
        ("SEM target-node + intent_next + contract heads", SemHeads(), 1.7),
        ("HUD head", HUDHead(), 0.0),
        ("MGR ledger tokens", LedgerTokens(), 0.4),
        ("MGR A_H + Q_H1, Q_H2 + P_succ", MgrHeads(), 5.6),
    ]
    print()
    for name, m, spec in rows:
        n = n_params(m) / 1e6
        print(f"{name:48s} {n:8.2f}M   spec {spec:5.1f}M")
        if spec >= 2.0:
            assert abs(n - spec) / spec < 0.2, name
