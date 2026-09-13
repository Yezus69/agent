import numpy as np
import torch

from couch.student.goal_encoder import GoalEncoder, encode_inputs, pack_flags
from couch.student.grounder import Grounder
from couch.student.kvring import KVRing
from couch.student.planner import Planner, attn_bias


def run_ring(ring, hz, t, state=None):
    state = ring.init_state(hz.shape[0], hz.device) if state is None else state
    return ring(hz, t, state)


def test_kvring_rope_mask():
    torch.manual_seed(0)
    ring, B, T = KVRing(d_in=64, d=32, L=8, heads=4), 2, 6
    hz = torch.randn(B, T, 64)
    t = torch.arange(T)[None].repeat(B, 1)
    s1, state1 = run_ring(ring, hz, t)
    s2, _ = run_ring(ring, hz, t + 1000)
    assert torch.allclose(s1, s2, atol=1e-5)
    k, v, tk, valid, pos = ring.init_state(B, hz.device)
    k[:, 3:], v[:, 3:], tk[:, 3:] = torch.randn(B, 5, 32), torch.randn(B, 5, 32), 7
    valid[:, :3] = True
    k[:, :3], v[:, :3], tk[:, :3] = state1[0][:, :3], state1[1][:, :3], state1[2][:, :3]
    s3, _ = run_ring(ring, hz[:, 3:4], t[:, 3:4], (k, v, tk, valid, torch.full((B,), 3)))
    kc, vc, tkc, validc, posc = ring.init_state(B, hz.device)
    kc[:, :3], vc[:, :3], tkc[:, :3], validc[:, :3] = k[:, :3], v[:, :3], tk[:, :3], True
    s4, _ = run_ring(ring, hz[:, 3:4], t[:, 3:4], (kc, vc, tkc, validc, torch.full((B,), 3)))
    assert torch.allclose(s3, s4, atol=1e-6)
    s0, st0 = run_ring(ring, hz[:, :1], t[:, :1])
    assert torch.isfinite(s0).all() and st0[3][:, 0].all() and (st0[4] == 1).all()
    s0b, _ = run_ring(ring, hz[:, :1], t[:, :1], st0)
    assert torch.allclose(s0, s0b, atol=1e-6)
    hz11, t11 = torch.randn(B, 11, 64), torch.arange(11)[None].repeat(B, 1)
    s11, state = run_ring(ring, hz11, t11)
    k, v, tk, valid, pos = state
    assert (pos == 3).all() and valid.all()
    assert tk[0].tolist() == [8, 9, 10, 3, 4, 5, 6, 7]
    st, out = ring.init_state(B, hz.device), []
    for i in range(11):
        s_i, st = ring.step(hz11[:, i], t11[:, i], st)
        out.append(s_i)
    assert torch.allclose(torch.stack(out, 1), s11, atol=1e-5)
    assert all(torch.allclose(a.float(), b.float(), atol=1e-5) for a, b in zip(st, state, strict=True))


def test_kvring_receives_gradient():
    torch.manual_seed(0)
    ring = KVRing(d_in=64, d=32, L=8, heads=4)
    hz = torch.randn(2, 11, 64, requires_grad=True)
    t = torch.arange(11)[None].repeat(2, 1)
    s, _ = run_ring(ring, hz.detach(), t)
    (s**2).sum().backward()
    ref = {n: p.grad.clone() for n, p in ring.named_parameters()}
    for name, p in ring.named_parameters():
        assert p.grad is not None and p.grad.norm() > 0, name
    assert hz.grad is None
    ring.zero_grad()
    st, out = ring.init_state(2, hz.device), []
    for i in range(11):
        s_i, st = ring.step(hz[:, i].detach(), t[:, i], st)
        out.append(s_i)
    (torch.stack(out, 1) ** 2).sum().backward()
    for name, p in ring.named_parameters():
        assert torch.allclose(p.grad, ref[name], atol=1e-4, rtol=1e-4), name


def planner_inputs(B, K):
    node_desc, node_feats = torch.randn(B, K, 256), torch.randn(B, K, 6)
    adj = (torch.rand(B, K, K) < 0.3).to(torch.uint8)
    nmask = torch.ones(B, K, dtype=torch.uint8)
    nmask[:, K // 2 :] = 0
    return node_desc, node_feats, adj, nmask, torch.randn(B, 256), torch.randn(B, 256), torch.randn(B, 256)


def test_planner_anytime():
    torch.manual_seed(0)
    B, K = 2, 8
    planner = Planner(d=64)
    node_desc, node_feats, adj, nmask, desc_cur, desc_goal, gctx = planner_inputs(B, K)
    u = torch.randn(B, 5632)
    place = torch.tensor([True, False])
    for n_loop in range(1, 7):
        p, nxt, dist = planner(node_desc, node_feats, adj, nmask, desc_cur, desc_goal, gctx, place, u, n_loop)
        assert p.shape == (B, 64) and nxt.shape == (B, K) and dist.shape == (B,)
        assert torch.isfinite(p).all() and torch.isfinite(dist).all()
        assert torch.isfinite(nxt[:, : K // 2]).all() and torch.isinf(nxt[:, K // 2 :]).all()
    p, nxt, dist = planner(node_desc, node_feats, adj, torch.zeros_like(nmask), desc_cur, desc_goal, gctx, place, u, 4)
    assert torch.isfinite(p).all() and torch.isfinite(dist).all() and torch.isinf(nxt).all()
    bias = attn_bias(adj, nmask, 8, 4)
    assert bias.shape == (B, 8, K + 3, K + 3)
    assert (bias[:, :, :, :3] == 0).all() and (bias[:, 4:, :3, 3:][:, :, :, : K // 2] == 0).all()
    edges = adj.bool()[:, None].expand(B, 4, K, K)
    node_block = bias[:, :4, 3:, 3:]
    assert (node_block[edges & nmask.bool()[:, None, None, :]] == 0).all()
    assert (node_block[~edges] <= -1e4).all()
    assert (bias[:, :, :, 3:][:, :, :, K // 2 :] <= -1e4).all()
    assert (bias[:, 4:, 3:, 3:][:, :, :, : K // 2] == 0).all()
    w = torch.softmax(bias[:, :4], -1)
    assert (w[:, :, 3:, 3:][~edges] < 1e-6).all()


def test_goal_encoder_distinguishes_targets():
    torch.manual_seed(0)
    e_g = np.random.randn(256).astype(np.float32)
    a = encode_inputs(e_g, 0, 2, 1, 3.0, np.ones(128, np.float32), 0.4, 0.6, 0.1, None, None, None, None, 0)
    b = encode_inputs(e_g, 0, 2, 1, 3.0, -np.ones(128, np.float32), 0.4, 0.6, 0.1, None, None, None, None, 0)
    assert a.shape == (936,) and a.dtype == np.float32
    assert np.array_equal(a[:256], e_g) and a[256] == 1 and a[259 + 2] == 1 and a[267 + 1] == 1
    assert np.isclose(a[273], np.log1p(3.0)) and a[274] == 1
    assert np.allclose(a[403:407], [0.4, 0.6, 0.1, 1])
    assert a[663] == 0 and a[920] == 0 and a[930] == 0 and a[931] == 1
    assert not np.array_equal(a[275:403], b[275:403]) and np.array_equal(a[403:], b[403:])
    c = encode_inputs(e_g, 1, 0, 0, None, None, 0, 0, 0, e_g, e_g, 2, 5.0, 4)
    assert c[273] == 0 and c[274] == 0 and c[406] == 0 and c[663] == 1 and c[920] == 1
    assert c[921 + 2] == 1 and np.isclose(c[929], np.log1p(5.0)) and c[930] == 1 and c[935] == 1
    enc = GoalEncoder()
    ga, gb = enc(torch.from_numpy(np.stack([a, b])))
    assert ga.shape == (256,) and not torch.allclose(ga, gb)
    f = pack_flags(3, np.arange(8), 1, 2, 0, 0.5, 2, 1, 0, 0, 1, 1, 0)
    assert f.shape == (32,) and f.dtype == np.float32
    assert f[3] == 1 and f[8:16].tolist() == list(range(8)) and f[16] == 1 and f[19] == 1
    assert (
        f[21] == 0.5
        and np.isclose(f[22], 2 / 3)
        and np.isclose(f[23], 1 / 3)
        and f[26] == 1
        and f[27] == 1
        and (f[29:] == 0).all()
    )


def test_bf16_streams():
    torch.manual_seed(0)
    B, K = 2, 8
    planner, g = Planner(d=64), Grounder(P=12, R=3, C=4, d=64)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        p, nxt, dist = planner(*planner_inputs(B, K), torch.tensor([True, False]), torch.randn(B, 5632), 2)
        logits, vis = g(torch.randn(B, 12, 128), torch.randn(B, 256), torch.eye(8)[:B])
    assert p.dtype == nxt.dtype == dist.dtype == logits.dtype == vis.dtype == torch.bfloat16
    assert torch.isfinite(p).all() and torch.isfinite(logits).all()


def test_grounder_shapes():
    torch.manual_seed(0)
    g = Grounder(P=12, R=3, C=4, d=64)
    logits, vis = g(torch.randn(2, 12, 128), torch.randn(2, 256), torch.eye(8)[:2])
    assert logits.shape == (2, 12) and vis.shape == (2,)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert g.row.grad is not None and g.key.weight.grad is not None
