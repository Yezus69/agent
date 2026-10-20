import pytest
import json

import numpy as np
import torch

from couch.agent.crl import CRL, Source, Windows, boot, losses, spread, spread_rows, take
from couch.agent.motor import Store, onehot


@pytest.fixture(autouse=True)
def six_places(monkeypatch):
    monkeypatch.setattr("couch.agent.crl.PLACES", 6)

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
        assert s.mseg[w0 - 2, b] == s.mseg[w0 - 3 + w.L, b]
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


def toy(root, R=120, n=6):
    rng = np.random.default_rng(4)
    st = Store(root / "store", n, FACT)
    for t in range(R):
        pad = np.stack([rng.integers(0, 25, n)] + [rng.random(n) < 0.3 for _ in range(8)], 1)
        foot = np.concatenate([rng.uniform(0, 300, (n, 2)), rng.random((n, 3))], 1)
        st.add(tok=rng.integers(-60, 60, (n, 15, 20, 64)), foot=foot, pad=pad, y=rng.normal(0, 9, (n, 4, 2)), flag=(np.arange(n) == 0) & (t == 50), count=np.zeros((n, 4)), tick=np.full(n, 1000 + t))
    st.close()
    rows = np.arange(0, R, 10)
    p0 = np.where(rows < 40, 1, np.where(rows < 60, 0, 2))
    p1 = np.where(rows < 70, 0, 3)
    p5 = np.where(rows < 30, 4, 5)
    tick, body, place = 1000 + np.r_[rows, rows, rows, [5000]], np.r_[[0] * len(rows), [1] * len(rows), [5] * len(rows), [3]], np.r_[p0, p1, p5, [1]]
    (root / "place").mkdir()
    np.savez(root / "place" / f"{root.name}.npz", tick=tick, body=body.astype(np.int16), place=np.zeros_like(place).astype(np.int8), place2=place.astype(np.int8))
    return root / "store", root / "place"


def test_place_labels_map_ticks_to_rows_and_give_the_td_target(tmp_path):
    st, pl = toy(tmp_path)
    s = Source(st, place=pl)
    assert s.lab[0, 0] == 1 and s.lab[60, 0] == 2 and s.lab[70, 1] == 3 and s.lab[5, 0] == -1 and (s.lab[:, 2] == -1).all() and int((s.lab >= 0).sum()) == 36
    assert s.target(45, 0, 2) == (1, 0.0) and s.target(55, 0, 2) == (1, 1.0) and s.target(55, 1, 3) == (1, 1.0)
    assert s.target(40, 1, 3) == (2, 0.0) and s.target(40, 2, 1) == (0, 0.0) and s.target(110, 1, 3) == (0, 0.0) and s.target(25, 0, 1) == (1, 1.0)
    assert s.hindsight(5, 1) == 3 and s.hindsight(5, 0) is None and s.hindsight(55, 0) == 2 and s.hindsight(75, 1) is None and s.hindsight(5, 2) is None
    r, b = s.ev["place"]
    assert set(b.tolist()) == {0, 1} and (s.lab[r, b] >= 0).all()
    assert (Source(st).lab == -1).all() and "place" in Source(st).ev
    z = dict(np.load(pl / f"{tmp_path.name}.npz"))
    sr = z["tick"] - 1000
    sr[[0, 1, 2]] = [-1, 37, 20]
    np.savez(pl / f"{tmp_path.name}.npz", **(z | {"tick": np.r_[z["tick"][:2], 1020, z["tick"][3:]], "srow": sr}))
    s2 = Source(st, place=pl)
    assert s2.lab[0, 0] == -1 and s2.lab[10, 0] == -1 and s2.lab[37, 0] == -1 and s2.lab[20, 0] == 1 and int((s2.lab >= 0).sum()) == 34
    ev = [("enter", 1, 0), ("leave", 1, 2000), ("enter", 0, 1003), ("enter", 1, 1015), ("enter", 5, 1000), ("leave", 1, 1065), ("enter", 1, 1090), ("leave", 0, 1300)]
    with open(tmp_path / "chain.jsonl", "w") as fh:
        fh.writelines(json.dumps({"kind": k, "env": e, "tick": t}) + "\n" for k, e, t in ev)
    np.savez(pl / f"{tmp_path.name}.npz", **(z | {"place3": z["place2"]}))
    s3 = Source(st, place=pl)
    assert not s3.inside[:3, 0].any() and s3.inside[3:, 0].all() and s3.inside[:, 5].all() and not s3.inside[:, 2].any()
    assert not s3.inside[:15, 1].any() and s3.inside[15:65, 1].all() and not s3.inside[65:90, 1].any() and s3.inside[90:, 1].all()
    assert s3.lab[0, 0] == -1 and s3.lab[10, 0] == 1 and s3.lab[60, 1] == 0 and s3.lab[70, 1] == -1 and s3.lab[80, 1] == -1 and s3.lab[90, 1] == 3
    assert s3.target(50, 1, 3) == (1, 0.0) and s3.target(85, 1, 3) == (0, 0.0) and s3.target(90, 1, 3) == (1, 1.0) and s3.hindsight(20, 1) is None and s3.hindsight(5, 0) == 1


def test_progress_value_head_predict_and_old_checkpoints(tmp_path):
    torch.manual_seed(2)
    m = CRL(FACT).eval()
    B, S = 3, 5
    tok3, prev, foot3 = torch.randint(-50, 50, (B, 3, 15, 20, 64), dtype=torch.int8), torch.zeros(B, 2, 9, dtype=torch.long), torch.rand(B, 3, 5) * 100
    futs = torch.randint(0, 2, (B, S, 20, 9))
    g = torch.nn.functional.normalize(torch.randn(B, 256), dim=-1)
    out = m.predict(tok3, prev, foot3, futs, goal=g)
    assert out["pv"].shape == (B, S) and ((out["pv"] > 0) & (out["pv"] < 1)).all() and "pv" not in m.predict(tok3, prev, foot3, futs)
    with torch.no_grad():
        e = m.embed(tok3, prev, foot3)
        s0 = m.start(e, torch.zeros(B, m.hb))
        h = m.roll(s0[:, None].expand(-1, S, -1).reshape(B * S, -1), futs.flatten(0, 1))
        want = torch.sigmoid(m.value(h[:, -1], g[:, None].expand(-1, S, -1).reshape(B * S, -1))).view(B, S)
    assert torch.allclose(out["pv"], want, atol=1e-6) and m.value(s0, g).shape == (B,)
    sd = {k: v for k, v in m.state_dict().items() if not k.startswith("pv.")}
    torch.save({"crl": sd, "factors": FACT, "belief": True}, tmp_path / "old.pt")
    old = CRL.load(tmp_path / "old.pt")
    assert torch.equal(old.predict(tok3, prev, foot3, futs)["pix"], out["pix"]) and old.predict(tok3, prev, foot3, futs, goal=g)["pv"].shape == (B, S)
    torch.save({"crl": {k: v for k, v in sd.items() if not k.startswith("q.")}, "factors": FACT, "belief": True}, tmp_path / "bad.pt")
    try:
        CRL.load(tmp_path / "bad.pt")
        assert False
    except KeyError:
        pass
    m.save(tmp_path / "new.pt", goals={"a": [0.0] * 256})
    assert torch.equal(CRL.load(tmp_path / "new.pt").pv[0].weight, m.pv[0].weight)


class Rec(torch.nn.Module):
    def forward(self, x):
        self.x = x
        return torch.full((len(x), 1), 0.7)


def test_td_target_bootstraps_from_the_context_state_after_the_chunk(tmp_path):
    st, pl = toy(tmp_path)
    goals = np.eye(6, 256, dtype=np.float32)
    w = Windows([st], ctx=12, warm=4, anchors=4, seed=5, threads=2, place=pl, goals=goals)
    assert w.MIX["place"] == 1.25 and "place" not in Windows.MIX
    for _ in range(50):
        bt = w.batch(4)
        if (bt["pk"] == 2).any() and (bt["pk"] == 1).any():
            break
    assert bt["g"].shape == (4, 4, 256) and set(bt["g"].argmax(-1).flatten().tolist()) <= set(range(6))
    torch.manual_seed(3)
    m = CRL(FACT).eval()
    with torch.no_grad():
        m.pv[2].weight.zero_()
        m.pv[2].bias.fill_(-0.4)
    rec = Rec()
    with torch.no_grad():
        l = losses(m, bt, pvt=rec)
        tok, foot, pad, flag, pos = bt["tok"], bt["foot"], bt["pad"], bt["flag"], bt["pos"]
        e, b = m.context(tok, foot, pad, flag)
        sh = m.start(take(e, pos + 20).flatten(0, 1), take(b, pos + 19).flatten(0, 1))
    assert torch.allclose(rec.x[:, :256], sh, atol=1e-5) and torch.equal(rec.x[:, 256:], bt["g"].flatten(0, 1))
    pk, py = bt["pk"].flatten(), bt["py"].flatten()
    y = torch.where(pk == 2, torch.sigmoid(torch.tensor(0.7)) * 0.995 ** 20, py)
    want = (torch.nn.functional.binary_cross_entropy_with_logits(torch.full_like(y, -0.4), y, reduction="none") * (pk > 0)).sum() / (pk > 0).sum()
    assert torch.allclose(l["pv"], want, atol=1e-5) and torch.allclose(l["pv0"], want, atol=1e-5)
    m = CRL(FACT).train()
    l = losses(m, bt)
    assert all(torch.isfinite(v) for v in l.values()) and float(l["pv"]) > 0
    g = torch.autograd.grad(l["pv"], [p for k, p in m.named_parameters() if k.startswith(("pv.", "dyn.gru."))])
    assert all(torch.isfinite(x).all() and x.abs().sum() > 0 for x in g)
    assert "pk" not in Windows([st], ctx=12, warm=4, anchors=4, seed=5, threads=2).batch(2)
    m0 = CRL(FACT, belief=False).train()
    assert all(torch.isfinite(v) for v in losses(m0, bt).values())


def test_trainer_with_progress_saves_goals_and_target(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    from couch.agent.motor import Dyn
    spec = importlib.util.spec_from_file_location("crl_train", Path(__file__).resolve().parents[2] / "scripts/crl_train.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    st, pl = toy(tmp_path / "x9", R=400)
    monkeypatch.setattr(tr, "stores", lambda: [st])
    monkeypatch.setattr(tr, "goals", lambda chain, dev: {f"w{i}": np.eye(7, 256)[i].tolist() for i in range(7)})
    torch.save({"dyn": Dyn(FACT).state_dict()}, tmp_path / "dyn.pt")
    old = CRL(FACT)
    torch.save({"crl": {k: v for k, v in old.state_dict().items() if not k.startswith("pv.")}, "factors": FACT, "belief": True, "step": 0}, tmp_path / "init.pt")
    monkeypatch.setattr("sys.argv", ["crl_train", "--out", str(tmp_path / "out"), "--dev", "cpu", "--dyn", str(tmp_path / "dyn.pt"), "--init", str(tmp_path / "init.pt"), "--minutes", "0.05", "--windows", "2", "--name", "P", "--progress", str(pl)])
    tr.main()
    log = [json.loads(x) for x in open(tmp_path / "out/crl_P_train.jsonl")]
    assert log[0]["progress"] == str(pl) and log[0]["stores"][str(st)]["places"] == 120 and log[-1]["event"] == "end" and log[-1]["step"] > 0
    ck = torch.load(tmp_path / "out/crl_P.pt", weights_only=False)
    assert list(ck["goals"]) == [f"w{i}" for i in range(7)] and set(ck["pvt"]) == {"0.weight", "0.bias", "2.weight", "2.bias"}
    m = CRL.load(tmp_path / "out/crl_P.pt")
    assert not torch.equal(ck["pvt"]["2.weight"], m.pv[2].weight)


def test_pv_gate_realised_values_and_end_to_end(tmp_path, monkeypatch, capsys):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("crl_pv_gate", Path(__file__).resolve().parents[2] / "scripts/crl_pv_gate.py")
    gt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gt)
    monkeypatch.setattr(gt, "PLACES", 6)
    monkeypatch.setattr(gt, "GROUPS", {"all": np.ones(6, bool), "bridge_deck": np.arange(6) == 0, "others": np.arange(6) > 0})
    st, pl = toy(tmp_path / "x9", R=400)
    with open(tmp_path / "x9/experiments.jsonl", "w") as fh:
        fh.writelines(json.dumps({"kind": "forced", "env": 5, "tick": 1000 + r}) + "\n" for r in (160, 175, 200, 260, 300))
    s = Source(st, place=pl)
    tau, kn = gt.realised(s, 0, [5])
    assert tau[0, 0] == 5 and np.isinf(tau[0, 1:]).all() and np.isinf(kn[0, 1:]).all()
    tau, kn = gt.realised(s, 1, [5, 395])
    assert tau[0, 2] == 65 and kn[0, 2] == 65 and np.isinf(tau[0, [0, 1, 3, 4, 5]]).all() and kn[0, 0] == 385 and kn[1, 0] == 0
    assert gt.current(s, 5, np.array([25, 35, 399])).tolist() == [4, 5, 5]
    assert abs(gt.spearman(np.array([1, 2, 3, 4.0]), np.array([2, 4, 6, 9.0])) - 1) < 1e-9
    CRL(FACT).save(tmp_path / "m.pt", step=7, goals={f"w{i}": np.eye(7, 256)[i].tolist() for i in range(7)})
    monkeypatch.setattr("sys.argv", ["crl_pv_gate", "--ckpt", str(tmp_path / "m.pt"), "--root", str(tmp_path), "--place", str(pl), "--device", "cpu", "--out", str(tmp_path / "g.json")])
    gt.main()
    r = json.load(open(tmp_path / "g.json"))
    assert r["step"] == 7 and r["runs"]["x9"]["held_bodies"] == [5] and r["runs"]["x9"]["b_anchors"] == 5 and r["a"]["all"]["anchors"] == r["runs"]["x9"]["a_anchors"] > 0
    assert r["b"]["all"]["anchors"] == 5 and r["a"]["all"]["pairs"] > 0 and set(r["a"]) == set(r["b"]) == {"all", "bridge_deck", "others"}
