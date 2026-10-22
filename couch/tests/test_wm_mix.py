import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from couch.agent.crl import HELD
from couch.agent.wm import CTX, L, WARM, Data
from couch.tests.test_crl_remap import fake, records


def fixture(tmp):
    xp = [{"kind": "forced", "env": b, "tick": t} for b in (0, 1, 2) for t in range(200, 400, 20)]
    a = fake(tmp / "a", [(0, 800)], xp=xp, seed=1)
    b = fake(tmp / "b", [(0, 900)], records((-2, [(k, 0) for k in range(6)]), (400, [(5, 3), (4, 7)] + [(k, 2) for k in range(4)])), seed=2)
    c = fake(tmp / "heavy", [(0, 600)], seed=3)
    return [a, b, c]


def test_remap_draws_end_in_a_training_map_and_may_contain_a_switch(tmp_path):
    d = Data(fixture(tmp_path), A=4, seed=0, threads=2, remap=1.0)
    s = d.src[1]
    assert len(s.rx) >= 4 * 200 and set(np.unique(s.rx[:, 1])) == {0, 1, 2, 3}
    switches = 0
    for _ in range(3000):
        si, s, b, w0, pos = d.draw(d.rng)
        m = s.map[w0 - 1:w0 + L, b]
        assert si == 1 and b % 6 != 5 and m[-1] > 0 and not np.isin(m, HELD).any() and (m >= 0).all() and d.valid(s, b, w0)
        assert (pos >= WARM).all() and (pos < CTX).all() and len(pos) == 4
        switches += (m != m[-1]).any()
    assert switches > 0


def test_store_weight_and_remap_share_are_realised(tmp_path):
    roots = fixture(tmp_path)
    for F, wt in ((0.0, {}), (0.3, {"heavy": 3.0}), (0.6, {"a": 2.0, "heavy": 0.5})):
        d = Data(roots, A=4, seed=0, threads=2, remap=F, weight=wt)
        f = np.array([wt.get(k, 1.0) for k in ("a", "b", "heavy")])
        assert np.allclose(d.f, f)
        acc = []
        for s in d.src:
            ok = [d.valid(s, b, w0) and not (d.pr and d.mapped(s, b, w0)) for b in s.bodies for w0 in range(1, s.R - L + 1)]
            acc.append(np.mean(ok))
        u = (1 - d.pf) * d.U / d.U.sum() * np.array(acc)
        x = d.pf * d.Fn / d.Fn.sum()
        e = (u + x) / (u + x).sum() * (1 - d.pr)
        e[1] += d.pr
        sh, rm = d.shares(20000)
        got = np.array([sh.get(str(s.root), 0.0) for s in d.src])
        assert (np.abs(got - e) <= 0.1 * e).all(), (F, wt, got, e)
        assert F == 0 or abs(rm - F) <= 0.1 * F
        info = d.info()
        assert info["remap_share"] == F and set(info["drawn_share"]) <= set(info["per_store"])
    assert Data(roots[::2], A=4, seed=0, threads=2, remap=0.5).pr == 0.0


def test_default_draws_are_unchanged(tmp_path):
    roots = fixture(tmp_path)
    d0, d1 = Data(roots, A=4, seed=5, threads=2), Data(roots, A=4, seed=5, threads=2, remap=0.0, weight={})
    for _ in range(200):
        a, b = d0.draw(d0.rng), d1.draw(d1.rng)
        assert a[0] == b[0] and a[2:4] == b[2:4] and (a[4] == b[4]).all()


def test_trainer_resumes_the_step_with_the_new_flags(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("wm_train", Path(__file__).resolve().parents[2] / "scripts/wm_train.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    roots = ",".join(str(r) for r in fixture(tmp_path))
    out = tmp_path / "out"
    args = ["wm_train", "--out", str(out), "--dev", "cpu", "--hours", "0.0002", "--batch", "1", "--anchors", "2", "--threads", "2", "--stores", roots, "--remap-share", "0.5", "--store-weight", "heavy=3"]
    steps = []
    for _ in range(2):
        monkeypatch.setattr("sys.argv", args)
        tr.main()
        ev = [json.loads(x) for x in open(out / "wm_train.jsonl")]
        st, sv = [e for e in ev if e["event"] == "start"][-1], [e for e in ev if e["event"] == "save"][-1]
        steps.append((st["step"], sv["step"]))
        assert st["remap_share"] == 0.5 and st["store_weight"] == {"heavy": 3.0}
        assert torch.load(out / "wm.pt", map_location="cpu", weights_only=False)["step"] == sv["step"]
    assert steps[0][0] == 0 and steps[1][0] == steps[0][1] >= 1 and steps[1][1] > steps[1][0]
    d = [json.loads(x) for x in open(out / "wm_train.jsonl") if '"data"' in x][-1]
    assert d["p_remap"] == 0.5 and d["drawn_remapped"] > 0.3
