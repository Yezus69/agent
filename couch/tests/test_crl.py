import json

import numpy as np
import torch

from couch.agent.crl import CRL, Source, Windows, boot, losses, spread, spread_rows, take
from couch.agent.motor import Store, onehot

FACT = [25] + [2] * 8


def fake(root, lens=(70, 90), n=6, seed=0, t0s=(0, 0)):
    rng = np.random.default_rng(seed)
    st = Store(root / "store", n, FACT)
    sense, xp = [], []
    for li, R in enumerate(lens):
        for t in range(t0s[li], t0s[li] + R):
            pad = np.stack([rng.integers(0, 25, n)] + [rng.random(n) < 0.3 for _ in range(8)], 1)
            foot = np.concatenate([rng.uniform(0, 300, (n, 2)), rng.random((n, 3))], 1)
            st.add(tok=rng.integers(-60, 60, (n, 15, 20, 64)), foot=foot, pad=pad, y=rng.normal(0, 9, (n, 4, 2)), flag=rng.random(n) < 0.02, count=np.zeros((n, 4)), tick=np.full(n, t))
        s = np.zeros((R + 20, n, 2), np.uint8)
        s[(np.arange(R + 20) % 37) == 5 + li, :, 0] = 255
        sense.append(s)
        o = t0s[li]
        xp += [{"kind": "forced", "env": 1, "tick": 3}, {"kind": "check", "mid": "1:2"}, {"kind": "armed", "env": 0, "tick": 4615}, {"kind": "forced", "env": 5, "tick": 10}, {"kind": "xp", "env": 2, "tick": 40}] if li == 0 else [{"kind": "forced", "env": 3, "tick": o + 2}, {"kind": "maneuver", "env": 0, "tick": o + 5}, {"kind": "forced", "env": 4, "tick": o + 7}]
    st.close()
    np.concatenate(sense).tofile(root / "sense.bin")
    with open(root / "experiments.jsonl", "w") as fh:
        fh.writelines(json.dumps(x) + "\n" for x in xp)
    return root / "store"


def test_launch_segments_align_sense_and_experiments(tmp_path):
    s = Source(fake(tmp_path))
    assert list(s.starts) == [0, 70] and s.sense and s.extra == 0
    for i, (a, R) in enumerate(((0, 70), (70, 90))):
        want = (np.arange(R) % 37) == 5 + i
        want[0] = False
        assert (s.hit[a:a + R, 0].astype(bool) == want).all()
    assert list(zip(*s.forced[:2])) == [(3, 1), (10, 5), (40, 2), (72, 3), (77, 4)]
    r, b = s.ev["forced"]
    assert 5 not in set(b.tolist()) and set(zip(r.tolist(), b.tolist())) == {(3, 1), (40, 2), (72, 3), (77, 4)}
    assert list(zip(*s.ev["xp"])) == [(40, 2)]
    r, b = s.ev["raised"]
    y, A = np.asarray(s.y, np.float32)[r, b, :, 1], s.pad[r[:, None] + np.arange(20), b[:, None], 1] > 0
    assert len(r) and (y <= -25).any(-1).all() and A.any(-1).all() and (b % 6 != 5).all()
    assert s.seg[69, 0] != s.seg[70, 0]


def test_a_resumed_launch_that_continues_the_tick_is_its_own_segment(tmp_path):
    s = Source(fake(tmp_path, lens=(70, 90, 60), t0s=(0, 0, 400)))
    assert list(s.starts) == [0, 70, 160] and s.sense and s.extra == 0
    assert list(zip(*s.forced[:2])) == [(3, 1), (10, 5), (40, 2), (72, 3), (77, 4), (162, 3), (167, 4)]


def test_held_out_bodies_are_never_sampled_and_windows_stay_in_one_launch(tmp_path):
    w = Windows([fake(tmp_path)], ctx=12, warm=4, anchors=4, seed=1, threads=2)
    s = w.src[0]
    for _ in range(3000):
        si, s, b, w0, pos, cat = w.draw(w.rng)
        assert b % 6 != 5 and w.valid(s, b, w0) and (pos >= 4).all() and (pos < 12).all() and (np.diff(pos) >= 0).all()
        k = cat == list(w.MIX).index("raised")
        assert all((s.key["raised"] == b * (s.R + 1) + w0 + p).any() for p in pos[k])
        assert s.seg[w0 - 2, b] == s.seg[w0 - 3 + w.L, b]
    bt = w.batch(3)
    assert (bt["body"] % 6 != 5).all()


def test_with_mix_at_zero_crl_equals_dyn_and_no_input_after_t(tmp_path):
    torch.manual_seed(0)
    w = Windows([fake(tmp_path)], ctx=12, warm=4, anchors=2, seed=2, threads=2)
    bt = w.batch(2)
    m = CRL(FACT).eval()
    tok, foot, pad, flag, pos = bt["tok"], bt["foot"], bt["pad"], bt["flag"], bt["pos"]
    P = tok.shape[1] - 22
    with torch.no_grad():
        e, b = m.context(tok[:, :P + 2], foot[:, :P + 2], pad[:, :P + 2], flag[:, :P + 2])
        a = pos[:, :1]
        tok3, foot3, prev = m.inputs(tok, foot, pad, flag, a)
        fut = take(pad, a + 2 + torch.arange(20)[None])
        p = m.predict(tok3[:, 0], prev[:, 0].long(), foot3[:, 0], fut[:, None], take(b, a - 1)[:, 0])
        pr = m.dyn.rollout(tok3[:, 0], prev[:, 0].long(), foot3[:, 0], fut[:, None], support=True)
        assert torch.allclose(p["pix"], pr[0], atol=1e-5) and torch.allclose(p["sup"], pr[1], atol=1e-5)
        t2, f2, p2, g2 = tok.clone(), foot.clone(), pad.clone(), flag.clone()
        for i in range(2):
            k = int(a[i, 0])
            t2[i, k + 3:] = torch.randint(-100, 100, t2[i, k + 3:].shape, dtype=torch.int8)
            f2[i, k + 3:] += 50
            p2[i, k + 2:, 0] = (p2[i, k + 2:, 0] + 7) % 25
            g2[i, k + 3:] = 1
        e2, b2 = m.context(t2[:, :P + 2], f2[:, :P + 2], p2[:, :P + 2], g2[:, :P + 2])
        assert torch.equal(take(e, a), take(e2, a)) and torch.equal(take(b, a - 1), take(b2, a - 1))
        t2[:, :, :] = 0
        e3, _ = m.context(t2[:, :P + 2], f2[:, :P + 2], p2[:, :P + 2], g2[:, :P + 2])
        assert not torch.equal(take(e, a), take(e3, a))


def test_ensemble_spread_api_bootstrap_and_old_checkpoints(tmp_path):
    torch.manual_seed(1)
    m = CRL(FACT).eval()
    B, S = 3, 5
    tok3, prev, foot3 = torch.randint(-50, 50, (B, 3, 15, 20, 64), dtype=torch.int8), torch.zeros(B, 2, 9, dtype=torch.long), torch.rand(B, 3, 5) * 100
    futs = torch.randint(0, 2, (B, S, 20, 9))
    sp = spread_rows(m, tok3, prev, foot3, futs)
    assert sp.shape == (B, S) and (sp > 0).all()
    e = torch.rand(2, 3, 4, 2, 2)
    want = torch.stack([(e[0, 0, i] - e[0, 0, j]).norm(dim=-1) for i in range(4) for j in range(4) if i != j]).mean()
    assert torch.allclose(spread({"ens": e})[0, 0], want, atol=1e-5)
    E, s0, f = m.ens, torch.randn(S, 256), onehot(futs[0], FACT)
    w = E.gru.weight_hh_l0
    g = torch.autograd.grad(E(s0, f, (19,)).sum(), w)[0]
    assert (g[E.blk == 0] == 0).all() and (w.detach()[E.blk == 0] == 0).all() and (w.detach()[E.blk == 1] != 0).all()
    y = E(s0, f, (9, 19))
    with torch.no_grad():
        E.gru.weight_hh_l0[:128] += 1.0
        E.h0.weight[:128] += 1.0
    y2 = E(s0, f, (9, 19))
    assert not torch.allclose(y[0], y2[0]) and torch.equal(y[1:], y2[1:])
    pix = m.predict(tok3, prev, foot3, futs)["pix"]
    sd = {k: v for k, v in m.state_dict().items() if not k.startswith("ens.")}
    torch.save({"crl": sd | {"ens.w1": torch.zeros(4, 256, 128)}, "factors": FACT, "belief": True}, tmp_path / "old.pt")
    old = CRL.load(tmp_path / "old.pt")
    assert old.ens is None and spread_rows(old, tok3, prev, foot3, futs) is None
    assert torch.equal(old.predict(tok3, prev, foot3, futs)["pix"], pix)
    m.save(tmp_path / "new.pt")
    assert CRL.load(tmp_path / "new.pt").ens is not None
    a, b = boot(7, 3, np.arange(1000)), boot(7, 3, np.arange(1000))
    assert np.array_equal(a, b) and 0.4 < a.mean() < 0.6 and (a[:100] == a[0]).all() and not np.array_equal(a[:, 0], a[:, 1])


def test_xp_arm_keeps_only_that_arms_bodies(tmp_path):
    st = fake(tmp_path)
    json.dump({"A": [2, 4], "U": [3]}, open(tmp_path / "xp_arms.json", "w"))
    assert list(zip(*Source(st, arm="A").ev["xp"])) == [(40, 2)]
    assert len(Source(st, arm="U").ev["xp"][0]) == 0 and len(Source(st).ev["xp"][0]) == 1


def test_losses_are_finite_and_layout_without_labels_masks_foot(tmp_path):
    w = Windows([fake(tmp_path)], ctx=12, warm=4, anchors=2, seed=3, threads=2)
    bt = w.batch(2)
    m = CRL(FACT).train()
    l = losses(m, bt)
    assert all(torch.isfinite(v) for v in l.values())
    g = torch.autograd.grad(l["ens"], [p for k, p in m.named_parameters() if not k.startswith("ens.")], allow_unused=True)
    assert all(x is None for x in g) and float(l["ens"]) > 0
    bt["labels"][:] = False
    l = losses(m, bt)
    assert float(l["foot"]) == 0 and float(l["sup"]) == 0 and float(l["reach"]) == 0 and float(l["ens"]) == 0
    m0 = CRL(FACT, belief=False).train()
    assert all(torch.isfinite(v) for v in losses(m0, bt).values())
