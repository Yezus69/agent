import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.crl import Source
from couch.agent.wm import CTX, KS, WM, Data, fetch, losses, prep, stack, stores
from couch.tests.test_wm import run, small

HEAD = ("cq", "ck", "ct")


def trainer():
    spec = importlib.util.spec_from_file_location("wm_train", Path(__file__).resolve().parents[2] / "scripts/wm_train.py")
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    return t


def lineage(m, lr=1e-3):
    return {"kind": "none", "m": m.train(), "opt": torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95)), "ema": {}}


def headless():
    m = small()
    for n in HEAD:
        delattr(m, n)
    return m


def window(tmp_path, pos=(40, 100, 149), m=(0, 10, 60)):
    s = prep(Source(run(tmp_path / "r")))
    bt = stack([fetch(s, b, 20 + 3 * b, np.array(pos)) for b in range(3)])
    bt["m"] = torch.tensor(m)
    return bt


def test_contrast_finite_and_learns(tmp_path):
    run(tmp_path / "r")
    d = Data(stores(str(tmp_path)), A=3, threads=2, blind=0.5, seed=1)
    t, x, bt = trainer(), lineage(small()), d.batch(6)
    assert (bt["m"] > 0).any()
    l = [t.update(x, bt, 1e-3, None, 1.0) for _ in range(30)]
    c = np.array([float(r["ctr"].detach()) for r in l])
    assert np.isfinite(c).all() and all(r["acc"].shape == r["tacc"].shape == r["mi"].shape == r["tmi"].shape == (len(KS),) and torch.isfinite(r["mi"]).all() and torch.isfinite(r["tmi"]).all() for r in l)
    assert c[-5:].mean() < c[:5].mean() - 0.06 and c[-5:].mean() < np.log(bt["gm"].numel()) - 0.05, c
    assert set(x["ema"]) == {"grid", "foot", "vis", "sup", "out", "ent", "ent_vis", "ctr", "acc", "tacc", "mi", "tmi", "tau"}


def test_contrast_targets_are_the_unmasked_frames(tmp_path):
    bt = window(tmp_path)
    m = small().eval()
    with torch.no_grad():
        k = m.keys(bt["tg"])
        own = lambda tok, blind=None: F.normalize(m.ck(m.slots(tok, blind).flatten(-2)).float(), dim=-1)
        clear = own(bt["tok"])
        blind = own(bt["tok"], torch.arange(CTX)[None] >= (CTX - bt["m"])[:, None])
        n = 0
        for b in range(3):
            for a, p in enumerate(bt["pos"][b].tolist()):
                for j, kk in enumerate(KS):
                    if p + kk < CTX:
                        assert torch.allclose(k[b, a, j], clear[b, p + kk], atol=1e-5)
                        if p + kk >= CTX - int(bt["m"][b]):
                            assert not torch.allclose(k[b, a, j], blind[b, p + kk], atol=1e-3)
                            n += 1
        assert n >= 3
        c1 = m.contrast(m(bt), bt)
        assert torch.equal(m.keys(bt["tg"]), m.keys(window(tmp_path / "z", m=(0, 0, 0))["tg"]))
        g = dict(bt, tok=bt["tok"].clone(), ent=bt["ent"].clone(), foot=bt["foot"].clone())
        g["tok"][2, 90:], g["ent"][2, 90:], g["foot"][2, 90:CTX] = 5, 0, 7
        c2 = m.contrast(m(g), g)
        assert all(torch.allclose(c1[q], c2[q], atol=1e-5) for q in ("ctr", "acc", "tacc", "mi", "tmi"))
        h = dict(bt, tg=bt["tg"].clone())
        h["tg"][2, 2] = 3
        assert not torch.allclose(c1["ctr"], m.contrast(m(h), h)["ctr"], atol=1e-5)


def test_contrast_off_leaves_training_unchanged(tmp_path):
    run(tmp_path / "r")
    d = Data(stores(str(tmp_path)), A=3, threads=2, blind=0.5, seed=2)
    bts = [d.batch(4) for _ in range(4)]
    t, m, m0 = trainer(), small(), headless()
    extra = {n for n, _ in m.named_parameters()} - {n for n, _ in m0.named_parameters()}
    assert extra and all(n.split(".")[0] in HEAD for n in extra) and {n for n, _ in m0.named_parameters()} <= {n for n, _ in m.named_parameters()}
    init = {n: p.detach().clone() for n, p in m.named_parameters() if n in extra}
    x, x0 = lineage(m), lineage(m0)
    for i, bt in enumerate(bts):
        torch.manual_seed(i)
        l = t.update(x, bt, 1e-3, None, 0.0)
        torch.manual_seed(i)
        l0 = t.update(x0, bt, 1e-3, None, 0.0)
        assert list(l) == list(l0) == list(losses(m(bt), bt)) and all(torch.equal(l[k], l0[k]) for k in l)
    p0 = dict(m0.named_parameters())
    assert all(torch.equal(p, p0[n]) if n in p0 else torch.equal(p, init[n]) for n, p in m.named_parameters())
    assert not any(p in x["opt"].state for n, p in m.named_parameters() if n in extra)


def test_old_checkpoint_loads_and_resumes_with_the_head(tmp_path):
    bt = window(tmp_path)
    t, m0 = trainer(), headless()
    x0 = lineage(m0)
    t.update(x0, bt, 1e-3, None, 0.0)
    m0.save(tmp_path / "old.pt", opt=x0["opt"].state_dict(), step=7)
    m1 = WM.load(tmp_path / "old.pt")
    with torch.no_grad():
        o, o1 = m0.eval()(bt), m1(bt)
    assert all(torch.allclose(o[k], o1[k], atol=1e-6) for k in o)
    m2 = small()
    x2 = lineage(m2)
    assert t.resume(m2, x2["opt"], torch.load(tmp_path / "old.pt", weights_only=False)) == 7
    st = x2["opt"].state
    assert all((p in st) == (n.split(".")[0] not in HEAD) for n, p in m2.named_parameters())
    assert all(torch.equal(st[p]["exp_avg"], x0["opt"].state[q]["exp_avg"]) for (n, p), q in zip([(n, p) for n, p in m2.named_parameters() if n.split(".")[0] not in HEAD], [q for _, q in m0.named_parameters()]))
    l = t.update(x2, bt, 1e-3, None, 0.5)
    assert torch.isfinite(l["ctr"]) and all(p in st for p in m2.parameters())


def test_gate_reports_the_base_lineage():
    spec = importlib.util.spec_from_file_location("wm_gate", Path(__file__).resolve().parents[2] / "scripts/wm_gate.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    rec = [{"run": "r", "b": b, "t": 0, "k": 10, "src": "ent", "n": 1, "wm": 0.5, "base": 0.6, "nochange": 1.0, "cv": 1.5} for b in range(4)]
    r1 = g.g1report(rec, ["wm", "base"], (10,), 0)
    r3 = g.g3report([{"b": b, "o": 0, "t": 0, "k": 5, "wm": 20.0, "base": 25.0, "swapped": 22.0} for b in range(4)], 0)
    txt = g.table({"stamp": "x", "hour": 2, "steps": {"wm": 1, "base": 1}, "matched": True, "G1": r1, "G3": r3, "kill": False})
    assert "1-wm/base +0.1667" in txt and "g_base +0.2000" in txt and "g_twin" not in txt


def test_contrast_query_reads_the_recur_token(tmp_path):
    bt = window(tmp_path)
    torch.manual_seed(0)
    m = WM(d=32, slots=4, layers=1, heads=2, recur=1).train()
    t, x = trainer(), lineage(m)
    wt = {k: 0.0 for k in ("grid", "foot", "vis", "sup", "out", "ent", "ent_vis")}
    for i in range(2):
        torch.manual_seed(i)
        l = t.update(x, bt, 1e-3, None, 1.0, wt)
    assert torch.isfinite(l["ctr"]) and (m.rd.weight[:, 6 * 32:] != 0).any()
    m.zero_grad()
    torch.manual_seed(5)
    m.contrast(m(bt), bt)["ctr"].backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in list(m.rec.parameters()) + list(m.rin.parameters()))
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.ck.parameters())
