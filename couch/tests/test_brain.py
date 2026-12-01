import ast
import math
import os
from pathlib import Path

import pytest
import torch

from couch.brain.core import LOSSES, MIRROR, ROT90, ROT180, STICK, Brain, encode_pad, identity_xf, random_xf
from couch.brain.perception import StreamNorm, projection

TINY = dict(d=32, layers=2, heads=4, w_layers=2, f_dim=32, f_layers=1, f_heads=4, z_dim=16, tok_dim=32, L=8, H=4,
            dropout=0.0, wm_positions=6, cal_size=64)
NEUTRAL = torch.tensor([12] + [0] * 9)


def world(B=4, T=24, c=32, nb=9, seed=0, per_stream=2, pairs=6, binding=True):
    Wv = torch.randn(16, c, 2, generator=torch.Generator().manual_seed(12345))
    g = torch.Generator().manual_seed(seed)
    Wp, bp = torch.randn(64, c, 2, generator=g) * 1.5, torch.rand(64, c, generator=g) * 2 * math.pi
    rot = torch.randint(0, 4, (B // per_stream,), generator=g).double() * math.pi / 2 * binding
    X, D, Xs = torch.zeros(B, T, 64, c), torch.zeros(B, T, 16, c), torch.zeros(B, T, 64, c)
    pad, prev = torch.zeros(B, T, 1 + nb, dtype=torch.long), torch.zeros(B, T, 1 + nb, dtype=torch.long)
    fresh = torch.zeros(B, T, dtype=torch.bool)
    stream = (torch.arange(B) // per_stream)[:, None].expand(B, T).contiguous()
    for b in range(B):
        th = float(rot[b // per_stream])
        R = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        p, v = torch.randn(2, generator=g), torch.zeros(2)
        cur = None
        for t in range(T):
            if cur is None or torch.rand(1, generator=g) < 0.3:
                cur = torch.cat([torch.randint(0, 41, (1,), generator=g), (torch.rand(nb, generator=g) < 1 / 9).long()])
                fresh[b, t] = True
            pad[b, t] = cur
            prev[b, t] = pad[b, t - 1] if t else NEUTRAL[:1 + nb]
            X[b, t] = torch.sin(Wp @ p + bp)
            D[b, t] = Wv @ v
            Xs[b, t] = X[b, t] + 0.05 * torch.randn(64, c, generator=g)
            v = 0.3 * (R @ STICK[cur[0], :2]) * (1 + cur[1])
            p = p + v
    pa, pp, dt, ps, ai, pi = [], [], [], [], [], []
    for s in range(B // per_stream):
        for _ in range(pairs):
            b = s * per_stream + int(torch.randint(0, per_stream, (1,), generator=g))
            t = int(torch.randint(0, T - 1, (1,), generator=g))
            k = int(torch.randint(1, T - t, (1,), generator=g))
            pa.append(Xs[b, t]), pp.append(Xs[b, t + k]), dt.append(k), ps.append(s), ai.append(b * T + t), pi.append(b * T + t + k)
    return dict(X=X, D=D, Xs=Xs, pad=pad, prev=prev, fresh=fresh, stream=stream, pa=torch.stack(pa), pp=torch.stack(pp),
                pdt=torch.tensor(dt, dtype=torch.float32), pstream=torch.tensor(ps), pa_id=torch.tensor(ai), pp_id=torch.tensor(pi))


def test_shapes():
    torch.manual_seed(0)
    br = Brain(**TINY)
    w = world()
    h, s = br(w["X"], w["D"], w["prev"], w["stream"])
    assert h.shape == (4, 24, 32) and s.shape == (4, 24, 16, 32)
    yl, ym = br.targets(w["X"], w["D"])
    assert yl.shape == (4, 24, 16, 32) and ym.shape == (4, 24, 16, 32)
    torch.testing.assert_close(yl[0, 0, 0], w["X"][0, 0, [0, 1, 8, 9]].mean(0))
    pr = br.predict(h[:, 3], s[:, 3], w["pad"][:, 3:3 + 4], (yl[:, 3], ym[:, 3]))
    assert pr["layout"].shape == (4, 4, 16, 32) and pr["motion"].shape == (4, 4, 16, 32)
    assert pr["phi"].shape == (4, 16) and pr["h"].shape == (4, 32)
    z = br.place(w["Xs"][:, 0])
    assert z.shape == (4, 16)
    assert br.dist(z, z).abs().max() < 1e-6
    total, parts = br.losses(w)
    assert torch.isfinite(total) and set(LOSSES) <= set(parts)
    assert int(parts["place_rows"]) == 12 and 1 / 6 <= float(parts["place_chance"]) < 1 / 2
    torch.manual_seed(0)
    _, parts = br.losses({k: v for k, v in w.items() if k not in ("pa_id", "pp_id")})
    assert abs(float(parts["place_chance"]) - 1 / 6) < 1e-6


def test_wm_prediction_ignores_later_pads():
    torch.manual_seed(0)
    br = Brain(**TINY).eval()
    w = world()
    h, s = br(w["X"], w["D"], w["prev"], w["stream"])
    y0 = br.targets(w["X"][:, 2], w["D"][:, 2])
    a = w["pad"][:, 2:6].clone()
    p1 = br.predict(h[:, 2], s[:, 2], a, y0)
    a[:, 2:, 0] = (a[:, 2:, 0] + 7) % 41
    p2 = br.predict(h[:, 2], s[:, 2], a, y0)
    torch.testing.assert_close(p1["layout"][:, :2], p2["layout"][:, :2])
    assert (p1["layout"][:, 2:] - p2["layout"][:, 2:]).abs().max() > 1e-4


def test_no_future_leak():
    torch.manual_seed(0)
    br = Brain(**TINY).eval()
    w = world(T=14)
    h, s = br(w["X"], w["D"], w["prev"], w["stream"])
    for t in (0, 5, 12):
        X, D, prev, st = w["X"].clone(), w["D"].clone(), w["prev"].clone(), w["stream"].clone()
        X[:, t + 1:] += torch.randn_like(X[:, t + 1:])
        D[:, t + 1:] += torch.randn_like(D[:, t + 1:])
        prev[:, t + 1:, 0] = (prev[:, t + 1:, 0] + 3) % 41
        st[:, t + 1:] += 100
        h2, s2 = br(X, D, prev, st)
        assert (h2[:, :t + 1] - h[:, :t + 1]).abs().max() < 1e-6 and (s2[:, :t + 1] - s[:, :t + 1]).abs().max() < 1e-6
        assert (h2[:, t + 1:] - h[:, t + 1:]).abs().max() > 1e-4


def test_stream_cache_equals_full_recompute():
    torch.manual_seed(0)
    br = Brain(**{**TINY, "layers": 3, "L": 5}).eval()
    T = 17
    w = world(B=2, T=T, per_stream=1)
    stream = w["stream"].clone()
    stream[1, 9:] = 7
    h, s = br(w["X"], w["D"], w["prev"], stream)
    st = br.new_stream(2)
    for t in range(T):
        new = (stream[:, t] != stream[:, t - 1]) if t else torch.ones(2, dtype=torch.bool)
        ht, stt = br.step(st, w["X"][:, t], w["D"][:, t], w["prev"][:, t], new)
        assert (ht - h[:, t]).abs().max() < 1e-4 and (stt - s[:, t]).abs().max() < 1e-4, t
    h_short, _ = br(w["X"][:, T - 5:], w["D"][:, T - 5:], w["prev"][:, T - 5:], stream[:, T - 5:])
    assert (h_short[0, -1] - h[0, -1]).abs().max() > 1e-4


def test_streamnorm_restarts_only_on_new_stream():
    torch.manual_seed(0)
    sn = StreamNorm(2, 4, n0=3)
    sn.restart()
    assert torch.equal(sn.n, torch.zeros(2))
    x0 = torch.randn(1, 5, 4) * 2 + 1
    y = sn(x0, idx=[0])
    torch.testing.assert_close(sn.mean[0], x0[0].double().mean(0))
    assert y.shape == (1, 5, 4)
    for _ in range(20):
        sn(torch.randn(2, 5, 4) + 3, feed=[True, True])
    assert torch.equal(sn.n, torch.tensor([21.0, 20.0], dtype=torch.float64))
    assert float(sn.pn) == 40
    m1 = sn.mean[1].clone()
    sn.restart([True, False])
    torch.testing.assert_close(sn.mean[0], sn.pmean)
    assert float(sn.n[0]) == 3 and float(sn.n[1]) == 20 and torch.equal(sn.mean[1], m1)
    sn(torch.randn(2, 5, 4), update=False)
    assert float(sn.n[0]) == 3 and float(sn.pn) == 40


def test_projection_orthonormal_and_seeded():
    R = projection(0)
    assert R.shape == (1024, 256)
    torch.testing.assert_close(R.T @ R, torch.eye(256), atol=1e-5, rtol=0)
    assert torch.equal(R, projection(0))
    assert (R - projection(1)).abs().max() > 0.01


def test_stick_maps_exact():
    assert torch.equal(ROT90[ROT90], ROT180) and torch.equal(ROT90[ROT180][ROT90], torch.arange(41))
    assert torch.equal(MIRROR[MIRROR], torch.arange(41))
    assert ((ROT90 == torch.arange(41)).nonzero().flatten() == torch.tensor([12])).all()
    torch.testing.assert_close(STICK[ROT90, 0], -STICK[:, 1], atol=1e-6, rtol=0)
    torch.testing.assert_close(STICK[ROT90, 1], STICK[:, 0], atol=1e-6, rtol=0)


def test_cf_alternatives_never_equal_executed():
    torch.manual_seed(0)
    br = Brain(**TINY)
    w = world(B=4, T=24)
    pad, stream = w["pad"].clone(), w["stream"]
    pad[0, :, 0] = 12
    pad[0, :, 1:] = 0
    S = 24 - 4
    b = torch.arange(4).repeat_interleave(S)
    t = torch.arange(S).repeat(4)
    ex = pad[b[:, None], t[:, None] + torch.arange(4)]
    alts, valid = br.alternatives(ex, b, t, pad, stream)
    assert alts.shape == (4 * S, 7, 4, 10) and valid.shape == (4 * S, 7, 4)
    ea, ee = encode_pad(alts), encode_pad(ex)[:, None]
    for k in range(4):
        same_k = (ea[:, :, :k + 1] == ee[:, :, :k + 1]).all(-1).all(-1)
        assert not (same_k & valid[:, :, k]).any()
    assert not valid[:S, :3].any()
    assert valid[S:, :3].float().mean() > 0.5
    assert valid[:, 3:].any()


def test_pad_blind_cf_scores_at_or_below_chance():
    torch.manual_seed(0)
    br = Brain(**TINY).eval()
    zero = torch.nn.Linear(3 + 9, 32)
    torch.nn.init.zeros_(zero.weight)
    torch.nn.init.zeros_(zero.bias)
    br.pad_enc = zero
    w = world(B=8, T=24, per_stream=2)
    _, parts = br.losses(w, update=False)
    for part in ("layout", "motion"):
        assert float(parts[f"cf_acc_{part}_H"]) <= float(parts["cf_chance_H"])
        assert float(parts[f"cf_acc_{part}_mean"]) <= float(parts["cf_chance_H"])
    assert int(parts["cf_rows_H"]) > 20


def test_losses_finite_and_decreasing_on_tiny_overfit():
    torch.manual_seed(0)
    br = Brain(**TINY)
    w = world(B=4, T=24)
    opt = torch.optim.AdamW(br.param_groups(0.01), lr=3e-3)
    hist = {k: [] for k in LOSSES}
    for _ in range(200):
        total, parts = br.losses(w)
        opt.zero_grad()
        total.backward()
        opt.step()
        assert torch.isfinite(total)
        for k in LOSSES:
            hist[k].append(float(parts[k]))
    for k, v in hist.items():
        assert all(math.isfinite(x) for x in v), k
        assert sum(v[-20:]) < sum(v[:20]), (k, sum(v[:20]) / 20, sum(v[-20:]) / 20)
    assert int(br.cal_n) == 64
    d = torch.tensor([0.0, 1.0, 100.0])
    tk = br.ticks(d)
    assert torch.isfinite(tk).all() and (tk[1:] >= tk[:-1]).all()


def test_eight_and_nine_button_pads():
    torch.manual_seed(0)
    br = Brain(**TINY).eval()
    w = world(nb=9)
    w["pad"][..., 9] = 0
    w["prev"][..., 9] = 0
    assert encode_pad(w["pad"][..., :9]).shape == encode_pad(w["pad"]).shape == (4, 24, 12)
    torch.testing.assert_close(encode_pad(w["pad"][..., :9]), encode_pad(w["pad"]))
    h9, s9 = br(w["X"], w["D"], w["prev"], w["stream"])
    h8, s8 = br(w["X"], w["D"], w["prev"][..., :9], w["stream"])
    assert torch.equal(h8, h9) and torch.equal(s8, s9)
    w8 = {**w, "pad": w["pad"][..., :9], "prev": w["prev"][..., :9]}
    torch.manual_seed(1)
    t9, p9 = br.losses(w, update=False)
    torch.manual_seed(1)
    t8, p8 = br.losses(w8, update=False)
    torch.testing.assert_close(t8, t9)
    st = br.new_stream(4)
    br.step(st, w["X"][:, 0], w["D"][:, 0], w["prev"][:, 0, :9])
    br.step(st, w["X"][:, 1], w["D"][:, 1], w["prev"][:, 1])


def test_checkpoint_round_trip_and_any_L_H(tmp_path):
    torch.manual_seed(0)
    br = Brain(**{**TINY, "dropout": 0.1})
    w = world()
    opt = torch.optim.AdamW(br.param_groups(0.01), lr=1e-3)
    for _ in range(3):
        total, _ = br.losses(w)
        opt.zero_grad()
        total.backward()
        opt.step()
    torch.save({"cfg": br.cfg, "brain": br.state_dict(), "opt": opt.state_dict()}, tmp_path / "ck.pt")
    ck = torch.load(tmp_path / "ck.pt", weights_only=False)
    br2 = Brain(**ck["cfg"])
    br2.load_state_dict(ck["brain"])
    opt2 = torch.optim.AdamW(br2.param_groups(0.01), lr=1e-3)
    opt2.load_state_dict(ck["opt"])
    br.eval(), br2.eval()
    for m in (br, br2):
        torch.manual_seed(5)
        m.out = m.losses(w, update=False)
    torch.testing.assert_close(br.out[0], br2.out[0])
    assert torch.equal(br2.lmean, br.lmean) and int(br2.cal_n) == int(br.cal_n) > 0
    br3 = Brain(**{**ck["cfg"], "L": 3, "H": 6})
    br3.load_state_dict(ck["brain"])
    total, parts = br3.losses(w, update=False)
    assert torch.isfinite(total)


def test_nothing_under_brain_touches_telemetry():
    bad = []
    for f in sorted((Path(__file__).resolve().parents[1] / "brain").glob("*.py")):
        for node in ast.walk(ast.parse(f.read_text())):
            names = []
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
                bad += [(f.name, m) for m in mods if m.startswith("couch.sim") or (m.startswith("couch.adapter") and m != "couch.adapter.base")]
                names = mods
            elif isinstance(node, ast.Name):
                names = [node.id]
            elif isinstance(node, ast.Attribute):
                names = [node.attr]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                names = [node.value]
            bad += [(f.name, n) for n in names if "telem" in n.lower()]
    assert not bad, bad


def test_identity_transform_changes_nothing():
    torch.manual_seed(0)
    for mem in (False, True):
        br = Brain(**{**TINY, "w_mem": mem}).eval()
        w = world()
        I = identity_xf(4)
        a, a2 = br(w["X"], w["D"], w["prev"], w["stream"], mem=True), br(w["X"], w["D"], w["prev"], w["stream"], I, mem=True)
        assert all(torch.equal(u, v) for u, v in zip(a, a2))
        t, b = torch.full((4,), 9), torch.arange(4)
        m = br.window(a[2], w["stream"], b, t) if mem else None
        y0 = br.targets(w["X"][:, 9], w["D"][:, 9])
        p1, p2 = br.predict(a[0][:, 9], a[1][:, 9], w["pad"][:, 9:13], y0, None, m), br.predict(a[0][:, 9], a[1][:, 9], w["pad"][:, 9:13], y0, I, m)
        assert all(torch.equal(p1[k], p2[k]) for k in p1)
        torch.manual_seed(1)
        t1, q1 = br.losses(w, update=False)
        torch.manual_seed(1)
        t2, q2 = br.losses({**w, "xf_rot": I[0], "xf_perm": I[1]}, update=False)
        assert torch.equal(t1, t2) and torch.equal(q1["cf_acc_motion_H"], q2["cf_acc_motion_H"])


def _cells(p, tab, perm):
    return torch.cat([tab[p[..., :1]], p[..., 1:][..., perm]], -1)


def test_transformed_sequence_equals_transformed_cells():
    torch.manual_seed(0)
    perm = torch.randperm(9)
    for mem in (False, True):
        br = Brain(**{**TINY, "w_mem": mem}).eval()
        w = world()
        for ang, tab in ((90, ROT90), (180, ROT180)):
            c, s = round(math.cos(math.radians(ang))), round(math.sin(math.radians(ang)))
            xf = (torch.tensor([[c, -s], [s, c]], dtype=torch.float32).expand(4, 2, 2), perm.expand(4, 9))
            a = br(w["X"], w["D"], w["prev"], w["stream"], xf, mem=True)
            a2 = br(w["X"], w["D"], _cells(w["prev"], tab, perm), w["stream"], mem=True)
            for u, v in zip(a, a2):
                torch.testing.assert_close(u, v, atol=1e-5, rtol=0)
            t, b = torch.full((4,), 9), torch.arange(4)
            m = br.window(a[2], w["stream"], b, t) if mem else None
            y0 = br.targets(w["X"][:, 9], w["D"][:, 9])
            cand = w["pad"][:, 9:13]
            p1 = br.predict(a[0][:, 9], a[1][:, 9], cand, y0, xf, m)
            p2 = br.predict(a[0][:, 9], a[1][:, 9], _cells(cand, tab, perm), y0, None, m)
            for k in p1:
                torch.testing.assert_close(p1[k], p2[k], atol=1e-5, rtol=0)
            if ang == 180:
                torch.manual_seed(3)
                t1, q1 = br.losses({**w, "xf_rot": xf[0], "xf_perm": xf[1]}, update=False)
                torch.manual_seed(3)
                t2, q2 = br.losses({**w, "pad": _cells(w["pad"], tab, perm), "prev": _cells(w["prev"], tab, perm)}, update=False)
                torch.testing.assert_close(t1, t2, atol=1e-5, rtol=1e-5)
                for k in ("cf_motion", "cf_layout", "cf_acc_motion_mean", "cf_chance_H"):
                    torch.testing.assert_close(q1[k], q2[k], atol=1e-5, rtol=1e-5)


def test_random_transform_is_orthogonal_and_trains():
    g = torch.Generator().manual_seed(0)
    rot, perm = random_xf(64, generator=g)
    torch.testing.assert_close(rot @ rot.transpose(1, 2), torch.eye(2).expand(64, 2, 2), atol=1e-6, rtol=0)
    det = torch.linalg.det(rot)
    assert (det > 0).any() and (det < 0).any()
    assert torch.equal(perm.sort(-1).values, torch.arange(9).expand(64, 9))
    torch.manual_seed(0)
    br = Brain(**{**TINY, "w_mem": True, "cons": False})
    w = world()
    total, parts = br.losses({**w, "xf_rot": rot[:4], "xf_perm": perm[:4]})
    total.backward()
    assert torch.isfinite(total) and int(parts["cons_rows"]) == 0 and "cons_h" not in parts
    assert br.w_mem[0].kv.weight.grad.abs().sum() > 0 and br.blocks[0].qkv.weight.grad.abs().sum() > 0
    tot, parts = br.losses({**w, "t": torch.full((4, 1), 11)}, update=False)
    assert int(parts["cf_rows_H"]) <= 4


def test_w_memory_streams_like_full_and_has_no_future_leak():
    torch.manual_seed(0)
    br = Brain(**{**TINY, "layers": 3, "L": 5, "w_mem": True}).eval()
    T = 17
    w = world(B=2, T=T, per_stream=1)
    stream = w["stream"].clone()
    stream[1, 9:] = 7
    h, s, m = br(w["X"], w["D"], w["prev"], stream, mem=True)
    st = br.new_stream(2)
    cand = w["pad"][:, :4]
    b = torch.arange(2)
    for t in range(T):
        new = (stream[:, t] != stream[:, t - 1]) if t else torch.ones(2, dtype=torch.bool)
        ht, stt = br.step(st, w["X"][:, t], w["D"][:, t], w["prev"][:, t], new)
        y0 = br.targets(w["X"][:, t], w["D"][:, t])
        pf = br.predict(h[:, t], s[:, t], cand, y0, mem=br.window(m, stream, b, torch.full((2,), t)))
        ps = br.predict(ht, stt, cand, y0, mem=br.memory(st))
        assert (pf["motion"] - ps["motion"]).abs().max() < 1e-4 and (pf["layout"] - ps["layout"]).abs().max() < 1e-4, t
    args = (ht[:1].expand(3, -1), stt[:1].expand(3, -1, -1), cand[:1].expand(3, -1, -1), (y0[0][:1].expand(3, -1, -1), y0[1][:1].expand(3, -1, -1)))
    one = br.predict(*args, mem=tuple(z[:1] for z in br.memory(st)))
    rep = br.predict(*args, mem=tuple(z[:1].expand(3, *z.shape[1:]) for z in br.memory(st)))
    assert one["motion"].shape == (3, 4, 16, 32)
    torch.testing.assert_close(one["motion"], rep["motion"])
    t = 8
    X = w["X"].clone()
    X[:, t + 1:] += torch.randn_like(X[:, t + 1:])
    _, _, m2 = br(X, w["D"], w["prev"], stream, mem=True)
    y0 = br.targets(w["X"][:, t], w["D"][:, t])
    p1 = br.predict(h[:, t], s[:, t], cand, y0, mem=br.window(m, stream, b, torch.full((2,), t)))
    p2 = br.predict(h[:, t], s[:, t], cand, y0, mem=br.window(m2, stream, b, torch.full((2,), t)))
    assert torch.equal(p1["motion"], p2["motion"])
    old = {k: v for k, v in br.cfg.items() if k not in ("w_mem", "cons")}
    assert Brain(**old).cfg["w_mem"] is False and Brain(**old).cfg["cons"] is True


DEV = os.environ.get("BRAIN_TEST_DEVICE", "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")


def _has_vjepa():
    if not torch.cuda.is_available():
        return False
    try:
        from huggingface_hub import try_to_load_from_cache
        from couch.brain.perception import NAME
        return isinstance(try_to_load_from_cache(NAME, "config.json"), str)
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_vjepa(), reason="needs CUDA and the cached V-JEPA 2 weights")


@pytest.fixture(scope="module")
def eyes():
    from couch.brain.perception import Eye
    e1 = Eye(DEV, n_streams=1, feed_prior=True)
    e1b = Eye(DEV, n_streams=1, graph=False, feed_prior=True, model=e1.model)
    e2 = Eye(DEV, n_streams=2, feed_prior=True, model=e1.model)
    return e1, e1b, e2


def _frames(T, seed, n=1):
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(n, 3, 30, 40, generator=g)
    out = []
    for t in range(T):
        img = torch.nn.functional.interpolate(base.roll(t, -1), (240, 320), mode="bilinear", align_corners=False)
        out.append((img.permute(0, 2, 3, 1) * 255).to(torch.uint8))
    return out


@gpu
def test_eye_graph_batched_and_still(eyes):
    e1, e1b, e2 = eyes
    fa, fb = _frames(10, 0), _frames(10, 1)
    for t in range(10):
        new = torch.tensor([t == 0])
        X1, D1 = e1.step(fa[t], new)
        X1b, D1b = e1b.step(fa[t], new)
        X2, D2 = e2.step(torch.cat([fa[t], fb[t]]), torch.tensor([t == 0, t == 0]))
    assert X1.shape == (1, 64, 256) and D1.shape == (1, 16, 256) and X1.dtype == torch.float32
    assert not X1.is_inference() and not X1.requires_grad
    assert (X1 - X1b).abs().max() < 1e-3 and (D1 - D1b).abs().max() < 1e-3
    for a, b in ((X1[0], X2[0]), (D1[0], D2[0])):
        assert torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0) > 0.995
    assert float(e1.norm["x"].n[0]) == 10 and float(e1.norm["x"].pn) == 10
    e1.step(fa[0], torch.tensor([True]))
    assert float(e1.norm["x"].n[0]) == 2
    Xs = e2.still(torch.cat([fa[0], fb[0]]))
    assert Xs.shape == (2, 64, 256) and torch.isfinite(Xs).all()
    assert not any(p.requires_grad for p in e1.model.parameters())
    sd = e1.state_dict()
    assert torch.equal(sd["R"], projection(0)) and float(sd["prior"]["x"][2]) == 11


@gpu
def test_eye_outputs_train_the_brain(eyes):
    _, _, e2 = eyes
    T = 14
    fa, fb = _frames(T, 2), _frames(T, 3)
    X, D, Xs = [], [], []
    for t in range(T):
        f = torch.cat([fa[t], fb[t]])
        x, d = e2.step(f, torch.tensor([t == 0, t == 0]))
        X.append(x), D.append(d), Xs.append(e2.still(f))
    X, D, Xs = torch.stack(X, 1), torch.stack(D, 1), torch.stack(Xs, 1)
    g = torch.Generator().manual_seed(0)
    pad = torch.cat([torch.randint(0, 41, (2, T, 1), generator=g), (torch.rand(2, T, 9, generator=g) < 0.1).long()], -1)
    prev = torch.cat([NEUTRAL.expand(2, 1, 10), pad[:, :-1]], 1)
    ta, dt = torch.tensor([0, 2, 4, 1, 3, 5]), torch.tensor([3, 5, 7, 2, 4, 6])
    bb = torch.tensor([0, 0, 0, 1, 1, 1])
    batch = dict(X=X, D=D, Xs=Xs, pad=pad.to(DEV), prev=prev.to(DEV), stream=torch.tensor([[0] * T, [1] * T], device=DEV),
                 fresh=torch.ones(2, T, dtype=torch.bool, device=DEV), pa=Xs[bb, ta], pp=Xs[bb, ta + dt], pdt=dt.float().to(DEV),
                 pstream=bb.to(DEV))
    br = Brain(**{**TINY, "tok_dim": 256}).to(DEV)
    total, parts = br.losses(batch)
    total.backward()
    assert torch.isfinite(total)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in br.parameters())
    assert br.tok.inp.weight.grad.abs().sum() > 0
