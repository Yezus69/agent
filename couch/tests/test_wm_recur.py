import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from couch.agent.crl import Source
from couch.agent.wm import CTX, WM, Data, fetch, losses, prep, resume, stores
from couch.tests.test_wm import run

TREE = Path(__file__).resolve().parents[2]
HEAD = "290512a"


def small(mem=CTX, recur=0, cls=WM):
    torch.manual_seed(0)
    return cls(d=32, slots=4, layers=1, heads=2, mem=mem, **({"recur": recur} if recur else {}))


def batch(tmp_path, m=None):
    s = prep(Source(run(tmp_path / "r")))
    rows = [fetch(s, b, 20 + 3 * b, np.array([40, 100, 149])) for b in range(3)]
    bt = {k: torch.from_numpy(np.stack([r[k] for r in rows])) for k in rows[0]}
    if m is not None:
        bt["m"] = torch.tensor(m)
    return bt


def head_module(tmp_path):
    src = subprocess.run(["git", "-C", str(TREE), "show", f"{HEAD}:couch/agent/wm.py"], capture_output=True, text=True, check=True).stdout
    p = tmp_path / "wm_head.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location("wm_head", p)
    g = importlib.util.module_from_spec(spec)
    sys.modules["wm_head"] = g
    spec.loader.exec_module(g)
    return g


def step(m, opt, bt, seed, lf=losses):
    torch.manual_seed(seed)
    o = m.train()(bt)
    l = lf(o, bt)
    opt.zero_grad(set_to_none=True)
    sum(l.values()).backward()
    opt.step()
    return o, l


def test_recur_off_is_bitwise_head(tmp_path):
    g = head_module(tmp_path)
    run(tmp_path / "r")
    d = Data(stores(str(tmp_path)), A=3, threads=2, blind=0.5, seed=3)
    bts = [d.batch(4) for _ in range(3)]
    assert any((b["m"] > 0).any() for b in bts)
    a, b = small(), small(cls=g.WM)
    for n in ("cq", "ck", "ct"):
        delattr(a, n)
    assert a.cfg == b.cfg and list(a.state_dict()) == list(b.state_dict()) and all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    oa, ob = torch.optim.AdamW(a.parameters(), lr=1e-3), torch.optim.AdamW(b.parameters(), lr=1e-3)
    for i, bt in enumerate(bts):
        xa, la = step(a, oa, bt, i)
        xb, lb = step(b, ob, bt, i, g.losses)
        assert all(torch.equal(xa[k], xb[k]) for k in xb) and all(torch.equal(la[k], lb[k]) for k in la)
        assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
    with torch.no_grad():
        ea, eb = a.eval()(bts[0]), b.eval()(bts[0])
        assert all(torch.equal(ea[k], eb[k]) for k in eb)


def test_recur_token_causal(tmp_path):
    bt = batch(tmp_path)
    m = small(recur=1).eval()
    with torch.no_grad():
        z = m.encode(bt["tok"], bt["pad"][:, :CTX], bt["foot"][:, :CTX], bt["ev"][:, :CTX], bt["ent"][:, :CTX])
        assert z.shape == (3, CTX, 7, 32) and m.nt == 7 and m.state(bt)[0].shape == (3, 3, 7, 32)
        o = m(bt)
        b2 = dict(bt, tok=bt["tok"].clone())
        b2["tok"][:, 120:] = 7
        z2, o2 = m.encode(b2["tok"], bt["pad"][:, :CTX], bt["foot"][:, :CTX], bt["ev"][:, :CTX], bt["ent"][:, :CTX]), m(b2)
        assert torch.allclose(z[:, :120], z2[:, :120], atol=1e-6) and not torch.allclose(z[:, 120:, -1], z2[:, 120:, -1], atol=1e-5)
        for k in ("grid", "foot", "out", "ent"):
            assert torch.allclose(o[k][:, :2], o2[k][:, :2], atol=1e-5) and not torch.allclose(o[k][:, 2], o2[k][:, 2], atol=1e-5)


def test_recur_state_at_blind_anchor_carries_the_past(tmp_path):
    bt = batch(tmp_path, [10, 10, 30])
    m = small(recur=1).eval()
    with torch.no_grad():
        s = m.state(bt)[0][:, 2, -1]
        m.mem = 2
        s0 = m.state(bt)[0][:, 2, -1]
        m.mem = CTX
        assert not torch.allclose(s, s0, atol=1e-3)
        b2 = dict(bt, tok=bt["tok"].clone(), ent=bt["ent"].clone())
        b2["tok"][:, 60:115], b2["ent"][:, 60:115] = 3, 0
        s2 = m.state(b2)[0][:, 2, -1]
        assert all(not torch.allclose(s[i], s2[i], atol=1e-4) for i in range(3))
        b3 = dict(bt, tok=bt["tok"].clone())
        b3["tok"][:, 140:] = 3
        assert torch.allclose(s, m.state(b3)[0][:, 2, -1], atol=1e-6)


def test_old_checkpoint_resumes_into_recur_and_trains(tmp_path):
    bt = batch(tmp_path, [0, 10, 30])
    m0 = small()
    o0 = torch.optim.AdamW(m0.parameters(), lr=1e-3)
    step(m0, o0, bt, 0)
    m0.save(tmp_path / "old.pt", opt=o0.state_dict(), step=7)
    st = torch.load(tmp_path / "old.pt", weights_only=False)
    m1 = small(recur=1)
    o1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    assert resume(m1, o1, st) == 7
    assert m1.rd.weight.shape == (32, 7 * 32) and torch.equal(m1.rd.weight[:, :6 * 32], m0.rd.weight) and (m1.rd.weight[:, 6 * 32:] == 0).all()
    ml = WM.load(tmp_path / "old.pt", recur=1)
    with torch.no_grad():
        for b in (bt, dict(bt, m=torch.zeros(3, dtype=torch.int64))):
            ref, out, ld = m0.eval()(b), m1.eval()(b), ml(b)
            for k in ref:
                assert torch.allclose(ref[k], out[k], atol=1e-6) and torch.allclose(ref[k], ld[k], atol=1e-6)
    ps = dict(m1.named_parameters())
    assert all(o1.state[ps[n]]["exp_avg"].shape == p.shape and o1.state[ps[n]]["step"] == 1 for n, p in ps.items() if n in st["model"] and n.split(".")[0] not in ("cq", "ck", "ct"))
    assert (o1.state[ps["rd.weight"]]["exp_avg"][:, 6 * 32:] == 0).all() and torch.equal(o1.state[ps["rd.weight"]]["exp_avg"][:, :6 * 32], o0.state[dict(m0.named_parameters())["rd.weight"]]["exp_avg"])
    assert all(ps[n] not in o1.state for n in ps if n.split(".")[0] in ("rin", "rec", "rq"))
    _, l = step(m1, o1, bt, 1)
    assert all(torch.isfinite(v) for v in l.values()) and (m1.rd.weight[:, 6 * 32:] != 0).any() and all((r.weight != 0).any() for r in m1.rq)
    torch.manual_seed(2)
    sum(losses(m1.train()(bt), bt).values()).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in list(m1.rec.parameters()) + list(m1.rin.parameters()))
    m1.save(tmp_path / "new.pt", step=8)
    m2 = WM.load(tmp_path / "new.pt")
    assert m2.cfg["recur"] == 1 and m2.nt == 7 and m2.step == 8 and "recur" not in m0.cfg and WM.load(tmp_path / "old.pt").nt == 6


def test_recur_train_step_with_blind_intervals_and_memgate_extract(tmp_path):
    run(tmp_path / "r")
    d = Data(stores(str(tmp_path)), A=3, threads=2, blind=0.5, seed=5)
    bt = d.batch(6)
    assert (bt["m"] > 0).any() and (bt["m"] == 0).any()
    for mem in (CTX, 2):
        m = small(mem=mem, recur=1)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for i in range(2):
            _, l = step(m, opt, bt, i)
            assert all(torch.isfinite(v) for v in l.values()) and all(torch.isfinite(p).all() for p in m.parameters())
    spec = importlib.util.spec_from_file_location("wm_memgate", TREE / "scripts/wm_memgate.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    s = prep(Source(tmp_path / "r" / "store"))
    wins = g.lantern_windows(s, g.chomp(s), 4, 0)[:3]
    z = g.extract({"wm": small(recur=1), "t0": small(mem=2, recur=1)}, s, wins, torch.device("cpu"), 2)
    assert z["wm"].shape == (3, 7 * 32) and z["wm.blind10"].shape == z["t0"].shape == (3, 7 * 32) and not np.allclose(z["wm"], z["wm.blind10"])
