import json

import numpy as np
import torch

from couch.agent.crl import Source
from couch.agent.motor import HIT, Store
from couch.agent.wm import CTX, FACT, KS, L, WM, Data, anchors, enttargets, entq, fetch, losses, prep, stores

N, R = 6, 420


def run(root, seed=0):
    rng = np.random.default_rng(seed)
    st = Store(root / "store", N, FACT)
    for t in range(R):
        pad = np.stack([rng.integers(0, 25, N)] + [rng.random(N) < 0.3 for _ in range(8)], 1)
        foot = np.concatenate([rng.uniform(0, 300, (N, 2)), rng.random((N, 1)) < 0.9, rng.random((N, 2)) * 0.5], 1)
        tok = np.full((N, 15, 20, 64), t % 100, np.int8)
        tok[:, 0, 0, 0] = np.arange(N)
        ev = np.where((t % 37 == 0) & (t > 0), HIT, 0) * np.ones(N, np.uint8)
        ent = np.zeros((N, 8), [("id", "u1"), ("cls", "u1"), ("x", "f2"), ("y", "f2"), ("w", "f2"), ("h", "f2"), ("vx", "f2"), ("vy", "f2"), ("age", "u2"), ("conf", "f2"), ("vis", "u1")])
        ent["id"][:, 0], ent["cls"][:, 0], ent["x"][:, 0], ent["y"][:, 0], ent["w"][:, 0], ent["h"][:, 0], ent["vis"][:, 0] = 1, 1, 100, 100, 20, 30, 1
        ent["id"][:, 1], ent["cls"][:, 1], ent["x"][:, 1], ent["y"][:, 1], ent["w"][:, 1], ent["h"][:, 1], ent["vis"][:, 1] = 2, 2, 50 + t % 200, 80, 30, 30, 1
        ent["id"][:, 2], ent["cls"][:, 2], ent["x"][:, 2], ent["y"][:, 2], ent["vis"][:, 2] = 2, 2, 200, 150, 1
        ent["age"][:, :3] = t
        st.add(tok=tok, foot=foot, pad=pad, y=rng.normal(0, 9, (N, 4, 2)), flag=np.zeros(N), count=np.zeros((N, 4)), tick=np.full(N, t), ev=ev, ent=ent)
    st.close()
    json.dump({"hit": True, "death": True}, open(root / "store" / "ev.json", "w"))
    (root / "experiments.jsonl").write_text("".join(json.dumps({"kind": "forced", "env": b, "tick": t}) + "\n" for t in (60, 90, 200) for b in (0, 1, 5)))
    return root / "store"


def small(mem=CTX):
    torch.manual_seed(0)
    return WM(d=32, slots=4, layers=1, heads=2, mem=mem)


def test_layout_alignment_and_labels(tmp_path):
    root = run(tmp_path / "r")
    assert stores(str(tmp_path)) == [root]
    s = prep(Source(root))
    assert s.ent is not None and s.sensed[0] and s.sensed[1]
    b, w0, pos = 2, 30, np.array([20, 70, 149])
    x = fetch(s, b, w0, pos)
    assert x["tok"].shape == (CTX, 15, 20, 64) and x["tg"].shape == (3, len(KS), 15, 20, 64) and x["pad"].shape == (L + 1, 9)
    assert (x["pad"][0] == s.pad[w0 - 1, b]).all() and (x["pad"][1 + 70] == s.pad[w0 + 70, b]).all()
    assert x["tok"][0, 1, 0, 0] == w0 % 100 and x["tok"][0, 0, 0, 0] == b
    for a, p in enumerate(pos):
        for j, k in enumerate(KS):
            assert x["tg"][a, j, 1, 0, 0] == (w0 + p + k) % 100
            assert x["y"][a, j, 0] == float(s.within(w0 + p, b, 1, 0, k)) and x["y"][a, j, 1] == 0
    assert x["ent"][5, 1, 2] == 50 + (w0 + 5) % 200


def test_data_draws_train_bodies_and_forced(tmp_path):
    for i in range(2):
        run(tmp_path / f"r{i}", seed=i)
    d = Data(stores(str(tmp_path)), A=4, xp=4.0, threads=2)
    info = d.info()
    assert info["stores"] == 2 and info["frames"] == 2 * R * N and info["forced"] == 2 * 4
    bt = d.batch(8)
    assert set(bt["body"].tolist()) <= {0, 1, 2, 3, 4} and bt["pos"].shape == (8, 4)
    assert (bt["pos"][:, -1] == CTX - 1).all() and (bt["pos"] >= 20).all()
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = int(rng.integers(20, CTX))
        a = anchors(rng, 4, p, CTX - 1)
        assert len(a) == 4 and p in a and CTX - 1 in a and (np.diff(a) >= 0).all()
    assert bt["tok"].shape == (8, CTX, 15, 20, 64) and bt["y"].shape == (8, 4, len(KS), 4)


def test_model_shapes_causality_and_twins(tmp_path):
    root = run(tmp_path / "r")
    s = prep(Source(root))
    rows = [fetch(s, b, 20 + 3 * b, np.array([40, 100, 149])) for b in range(3)]
    bt = {k: torch.from_numpy(np.stack([r[k] for r in rows])) for k in rows[0]}
    m = small().eval()
    o = m(bt)
    assert o["grid"].shape == (3, 3, 2, len(KS), 300, 64) and o["foot"].shape == (3, 3, 2, len(KS), 5) and o["out"].shape == (3, 3, 2, len(KS), 4) and o["ent"].shape == (3, 3, 2, len(KS), 8, 3)
    l = losses(o, bt)
    assert all(torch.isfinite(v) for v in l.values())
    sum(l.values()).backward()
    with torch.no_grad():
        bt2 = dict(bt)
        bt2["tok"] = bt["tok"].clone()
        bt2["tok"][:, 120:] = 7
        o2 = m(bt2)
        assert torch.allclose(o["foot"][:, :2], o2["foot"][:, :2], atol=1e-5) and not torch.allclose(o["foot"][:, 2], o2["foot"][:, 2], atol=1e-5)
        bt3 = dict(bt)
        bt3["pad"] = bt["pad"].clone()
        bt3["pad"][:, 150:] = 0
        o3 = m(bt3)
        assert not torch.allclose(o["out"][:, 1], o3["out"][:, 1])
        t0 = small(mem=2).eval()
        a = t0(bt)
        bt4 = dict(bt)
        bt4["tok"] = bt["tok"].clone()
        bt4["tok"][:, :38] = 9
        assert torch.allclose(a["foot"], t0(bt4)["foot"], atol=1e-5)
        perm = torch.tensor([1, 2, 0])
        p1 = m(bt, shuffle=perm)
        bt5 = dict(bt)
        bt5["pad"] = bt["pad"][perm]
        assert torch.allclose(p1["foot"], m(bt5)["foot"], atol=1e-5)
    m.save(tmp_path / "m.pt", step=3)
    m2 = WM.load(tmp_path / "m.pt")
    assert m2.step == 3 and m2.cfg == m.cfg


def gate():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("wm_gate", Path(__file__).resolve().parents[2] / "scripts/wm_gate.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    return g


def test_gate_auc_boot_cells_and_step_match(tmp_path):
    g = gate()
    assert g.auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75 and g.auc([1, 1, 1], [0, 1, 1]) == 0.5
    ci = g.boot([0, 0, 1, 1, 2, 2], lambda sel: float(len(sel)), B=50)
    assert ci == [6.0, 6.0]
    e = np.zeros((8, 11), np.float32)
    e[1, :] = (3, 2, 100, 50, 20, 10, 0, 0, 0, 1, 1)
    m = g.cells(e, False)
    assert m[3, 6] and not m[0, 0] and m.sum() == 4
    e[1, 10] = 0
    assert not g.cells(e, True).any()
    for n, ss in (("wm", (100, 200, 300)), ("t0", (100, 200)), ("ta", (100, 200))):
        for s in ss:
            (tmp_path / f"{n}_s{s}.pt").write_bytes(b"")
    paths, S = g.pick(tmp_path, ["wm", "t0", "ta"])
    assert S == 200 and paths["wm"].endswith("wm_s200.pt")


def test_sensed_mask_follows_label_columns(tmp_path):
    s = Source(run(tmp_path / "r"))
    s.sensed = np.array([True, False, False, False])
    s.death[40, 2] = 1
    s = prep(s)
    x = fetch(s, 2, 30, np.array([5]))
    assert s.evs[..., 0].sum() == 0 and s.evs[40, 2, 1] == 1 and x["sensed"].tolist() == [0, 1, 0, 0]


def test_blind_interval_forces_memory_and_resumes_exactly(tmp_path):
    root = run(tmp_path / "r")
    s = prep(Source(root))
    rows = [fetch(s, b, 20 + 3 * b, np.array([40, 100, 149])) for b in range(3)]
    bt = {k: torch.from_numpy(np.stack([r[k] for r in rows])) for k in rows[0]}
    m = small().eval()
    with torch.no_grad():
        o = m(bt)
        sd = {k: v for k, v in m.state_dict().items() if k.split(".")[0] not in ("mtok", "bemb", "rd", "cq", "ck", "ct")}
        m0 = small().eval()
        m0.load_state_dict(sd, strict=False)
        assert torch.allclose(o["foot"], m0(bt)["foot"], atol=1e-6) and torch.allclose(o["grid"], m0(bt)["grid"], atol=1e-6)
        assert torch.allclose(m.rd(m.encode(bt["tok"], bt["pad"][:, :CTX], bt["foot"][:, :CTX], bt["ev"][:, :CTX], bt["ent"][:, :CTX])[:, -1].flatten(1)), m.encode(bt["tok"], bt["pad"][:, :CTX], bt["foot"][:, :CTX], bt["ev"][:, :CTX], bt["ent"][:, :CTX])[:, -1, -1], atol=1e-6)
        bt["m"] = torch.tensor([0, 10, 60])
        ob = m(bt)
        for k in ("grid", "foot", "out", "ent"):
            assert torch.allclose(o[k][0], ob[k][0], atol=1e-5) and torch.allclose(o[k][1, :2], ob[k][1, :2], atol=1e-5) and torch.allclose(o[k][2, :1], ob[k][2, :1], atol=1e-5)
            assert not torch.allclose(o[k][1, 2], ob[k][1, 2], atol=1e-5) and not torch.allclose(o[k][2, 1:], ob[k][2, 1:], atol=1e-5)
        bt6 = dict(bt)
        bt6["tok"], bt6["ent"] = bt["tok"].clone(), bt["ent"].clone()
        bt6["tok"][2, 90:], bt6["ent"][2, 90:] = 5, 0
        assert torch.allclose(ob["grid"][2], m(bt6)["grid"][2], atol=1e-5) and torch.allclose(ob["ent"][2], m(bt6)["ent"][2], atol=1e-5)
        eq, src = entq(bt)
        assert src.tolist() == [[40, 100, 149], [40, 100, 139], [40, 89, 89]] and torch.equal(eq[1, 2], bt["ent"][1, 139]) and torch.equal(eq[0, 2], bt["ent"][0, 149])
        ok0, hit, dxy = enttargets(bt)
        assert not ok0[..., 0].any() and ok0[0, 0, 1] and ok0[0, 0, 2]
        a0 = bt["ent"][0, 40]
        assert hit[0, 0, :, 1].all() and hit[0, 0, :, 2].all() and not hit[0, 0, :, 3:].any()
        assert torch.allclose(dxy[0, 0, :, 1, 0] * 40, torch.tensor([float((a0[1, 2] - 50 + k) % 200 + 50 - a0[1, 2]) for k in KS])) and (dxy[0, 0, :, 2] == 0).all()
        assert hit[1, 2, 0, 1] and torch.isclose(dxy[1, 2, 0, 1, 0] * 40, bt["ent"][1, 154, 1, 2] - bt["ent"][1, 139, 1, 2])
        bt7 = dict(bt)
        bt7["ent"] = bt["ent"].clone()
        bt7["ent"][0, 45:, 1, 8] = 0
        assert not enttargets(bt7)[1][0, 0, :, 1].any() and enttargets(bt7)[1][0, 0, :, 2].all()
        t0 = small(mem=2).eval()
        a, b = t0(bt), t0(dict(bt, m=torch.zeros(3, dtype=torch.int64)))
        assert torch.allclose(a["foot"][0], b["foot"][0], atol=1e-6) and not torch.allclose(a["foot"][1, 2], b["foot"][1, 2], atol=1e-5)
    m.train()
    torch.manual_seed(1)
    l = losses(m(bt), bt)
    assert all(torch.isfinite(v) for v in l.values())
    with torch.no_grad():
        z0 = dict(bt, m=torch.zeros(3, dtype=torch.int64))
        f1, f2 = m(z0)["grid"], m(z0)["grid"]
        assert not torch.allclose(f1, f2)
        m.q = 0.0
        assert torch.allclose(m(z0)["grid"], m.eval()(z0)["grid"], atol=1e-5)
        m.q = 0.5
        m.train()
    sum(l.values()).backward()
    assert m.mtok.grad is not None and m.rd.weight.grad.abs().sum() > 0
    opt = torch.optim.AdamW([p for n, p in m0.named_parameters() if n in sd], lr=1e-3)
    l0 = losses(m0.train()(bt), bt)
    sum(l0.values()).backward()
    opt.step()
    st = {"model": sd, "opt": opt.state_dict()}
    m1 = small()
    m1.load_state_dict(st["model"], strict=False)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    names = [n for n, _ in m1.named_parameters()]
    old = [n for n in names if n in st["model"]]
    st["opt"]["state"] = {names.index(old[i]): v for i, v in st["opt"]["state"].items()}
    st["opt"]["param_groups"][0]["params"] = list(range(len(names)))
    opt1.load_state_dict(st["opt"])
    assert len(opt1.state) == len(opt.state) and all(opt1.state[p]["step"] == 1 and opt1.state[p]["exp_avg"].shape == p.shape for n, p in m1.named_parameters() if n in old)
    assert all(p not in opt1.state for n, p in m1.named_parameters() if n not in old)
    l1 = losses(m1.train()(bt), bt)
    sum(l1.values()).backward()
    opt1.step()
    d = Data(stores(str(tmp_path)), A=3, threads=2, blind=0.5)
    b8 = d.batch(16)
    assert b8["m"].dtype == torch.int64 and (b8["m"] >= 0).all() and (b8["m"] <= 120).all() and (b8["m"] == 0).any() and (b8["m"] > 0).any()
    assert (b8["pos"][:, -1] == CTX - 1).all() and ((b8["pos"].max(1).values >= CTX - b8["m"]) | (b8["m"] == 0)).all()
    assert all(x == 0 for x in Data(stores(str(tmp_path)), A=3, threads=2, blind=0.0).batch(4)["m"].tolist())
