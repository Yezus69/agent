import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from couch.agent.crl import CRL, HELD, MAPROW, Source, Windows
from couch.agent.motor import Store
from couch.agent.scorer import FORCED, ROW, XP

FACT = [25] + [2] * 8
spec = importlib.util.spec_from_file_location("crl_adapt", Path(__file__).resolve().parents[2] / "scripts/crl_adapt.py")
ad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ad)


def records(*blocks):
    out = []
    for t, pairs in blocks:
        out += [(t, b, m) for b, m in pairs]
    return np.array(out, MAPROW)


def fake(root, launches, maps=None, plans=(), xp=(), n=6, seed=0):
    rng = np.random.default_rng(seed)
    st = Store(root / "store", n, FACT)
    for t0, R in launches:
        for t in range(t0, t0 + R):
            pad = np.stack([rng.integers(0, 25, n)] + [rng.random(n) < 0.3 for _ in range(8)], 1)
            foot = np.concatenate([rng.uniform(0, 300, (n, 2)), rng.random((n, 1)) < 0.9, rng.random((n, 2)) * 0.5], 1)
            st.add(tok=rng.integers(-60, 60, (n, 15, 20, 64)), foot=foot, pad=pad, y=rng.normal(0, 9, (n, 4, 2)), flag=np.zeros(n), count=np.zeros((n, 4)), tick=np.full(n, t))
    st.close()
    if maps is not None:
        maps.tofile(root / "maps.bin")
    with open(root / "plan.bin", "wb") as fh:
        for ticks, fl in plans:
            rows = np.zeros((len(ticks), n), ROW)
            rows["tick"], rows["flag"] = np.asarray(ticks)[:, None], fl
            fh.write(rows.tobytes())
    with open(root / "experiments.jsonl", "w") as fh:
        fh.writelines(json.dumps(x) + "\n" for x in xp)
    return root / "store"


START = [(b, m) for b, m in enumerate([3, 0, 5, 1, 2, 7])]


def run_with_restarts(root):
    maps = records((-2, START), (100, [(0, 4)]), (120, [(5, 13)]), (150, [(2, 13)]), (278, [(b, 9) for b in range(5)] + [(5, 19)]), (278, START), (350, [(1, 6)]))
    return fake(root, [(0, 300), (280, 200)], maps)


def test_maps_follow_launches_skip_a_crashed_one_and_mark_held_rows(tmp_path):
    s = Source(run_with_restarts(tmp_path))
    assert list(s.starts) == [0, 300]
    want = np.tile(np.array([3, 0, 5, 1, 2, 7]), (500, 1))
    want[100:300, 0], want[120:300, 5], want[150:300, 2], want[300 + 70:, 1] = 4, 13, 13, 6
    assert (s.map == want).all()
    assert (s.bad == np.isin(want, HELD)).all() and s.bad[150, 2] and not s.bad[149, 2]
    assert s.mseg[99, 0] != s.mseg[100, 0] and s.mseg[369, 1] != s.mseg[370, 1] and s.mseg[299, 3] != s.mseg[300, 3]
    assert s.seg[99, 0] == s.seg[100, 0] and s.seg[149, 2] != s.seg[150, 2] and s.cont[149, 2] == s.cont[150, 2]
    assert s.cells == [int(((want == 0) & ~s.bad)[:, s.bodies].sum()), int(((want > 0) & ~s.bad)[:, s.bodies].sum())]
    assert Source(fake(tmp_path / "plain", [(0, 50)])).map is None


def test_windows_stay_inside_one_training_map_and_follow_the_remap_share(tmp_path):
    roots = [run_with_restarts(tmp_path / "m"), fake(tmp_path / "plain", [(0, 400)], seed=1)]
    for share in (0.5, 0.8):
        w = Windows(roots, ctx=30, warm=10, anchors=4, seed=2, threads=2, remap=share, rwarm=3)
        got = []
        for _ in range(4000):
            si, s, b, w0, pos, cat = w.draw(w.rng)
            rows = slice(w0 - 2, w0 - 2 + w.L)
            assert b % 6 != 5 and w.valid(s, b, w0)
            if s.map is not None:
                assert (s.map[rows, b] == s.map[w0 - 2, b]).all() and not s.bad[rows, b].any() and (s.cont[rows, b] == s.cont[w0 - 2, b]).all()
            got.append(s.mapped(w0 - 2, b))
            assert (pos >= (3 if got[-1] else 10)).all() and (pos < 30).all()
        assert abs(np.mean(got) - share) < 0.04
    w = Windows(roots[1:], ctx=30, warm=10, anchors=4, seed=2, threads=2)
    assert not any(w.src[0].mapped(w.draw(w.rng)[3] - 2, 0) for _ in range(50))
    bt = w.batch(2)
    assert not bt["mapped"].any()


def held_run(root, n=6):
    seq = [13, 19, 26, 31]
    maps = records((-2, START), *[(60 + 90 * k, [(0, 1 + k), (5, seq[k])]) for k in range(4)])
    fl = np.zeros((420, n), np.uint8)
    fl[150 + 3:150 + 15, 5] = XP
    fl[240 + 3:240 + 23, 5] = FORCED
    xp = [{"kind": "xp", "env": 5, "tick": 153, "len": 12}, {"kind": "forced", "env": 5, "tick": 243}, {"kind": "forced", "env": 5, "tick": 253}]
    return fake(root, [(0, 400)], maps, plans=[(np.arange(420), fl)], xp=xp)


def test_executed_prefix_from_plan_flags_and_experiment_starts(tmp_path):
    s = Source(held_run(tmp_path))
    fl = ad.flags(s)
    fr, fb, _ = s.forced
    xs = {int(b): np.sort(fr[fb == b]) for b in np.unique(fb)}
    assert list(xs[5]) == [153, 243, 253]
    assert ad.left(fl, xs, 153, 5) == 12 and ad.left(fl, xs, 156, 5) == 9 and ad.left(fl, xs, 152, 5) == 0
    assert ad.left(fl, xs, 243, 5) == 10 and ad.left(fl, xs, 248, 5) == 5 and ad.left(fl, xs, 253, 5) == 10
    assert ad.left(fl, xs, 153, 4) == 0
    t = fake(tmp_path / "two", [(0, 50), (30, 50)], records((-2, START), (28, START)), plans=[(np.arange(-2, 60), np.zeros((62, 6), np.uint8)), (np.arange(28, 100), np.full((72, 6), XP, np.uint8))])
    f2 = ad.flags(Source(t))
    assert not f2[:50].any() and (f2[50:] == XP).all()


def test_trainer_runs_on_mapped_and_plain_stores_and_logs_the_remap_share(tmp_path, monkeypatch):
    from couch.agent.motor import Dyn
    spec = importlib.util.spec_from_file_location("crl_train", Path(__file__).resolve().parents[2] / "scripts/crl_train.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    roots = [run_with_restarts(tmp_path / "m"), fake(tmp_path / "plain", [(0, 400)], seed=1)]
    monkeypatch.setattr(tr, "stores", lambda: roots)
    torch.save({"dyn": Dyn(FACT).state_dict()}, tmp_path / "dyn.pt")
    CRL(FACT).save(tmp_path / "init.pt", step=0)
    monkeypatch.setattr("sys.argv", ["crl_train", "--out", str(tmp_path / "out"), "--dev", "cpu", "--dyn", str(tmp_path / "dyn.pt"), "--init", str(tmp_path / "init.pt"), "--minutes", "0.05", "--windows", "2", "--remap-weight", "0.7"])
    tr.main()
    log = [json.loads(x) for x in open(tmp_path / "out/crl_train.jsonl")]
    assert log[0]["remap_weight"] == 0.7 and log[-1]["event"] == "end" and log[-1]["step"] > 0
    assert log[0]["stores"][str(roots[0])]["cells"][1] > 0 and log[0]["stores"][str(roots[1])]["cells"][1] == 0
    assert CRL.load(tmp_path / "out/crl.pt").belief
