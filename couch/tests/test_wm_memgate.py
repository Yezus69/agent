import importlib.util
from pathlib import Path

import numpy as np
import torch

from couch.agent.crl import Source
from couch.agent.wm import CTX, prep
from couch.tests.test_crl_remap import records
from couch.tests.test_wm import run, small


def gate():
    spec = importlib.util.spec_from_file_location("wm_memgate", Path(__file__).resolve().parents[2] / "scripts/wm_memgate.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    return g


def test_labels_split_extract_probe_table(tmp_path):
    g = gate()
    root = run(tmp_path / "r")
    records((-2, [(b, 1) for b in range(6)]), (200, [(b, 2 + 6 * b) for b in range(1, 6)])).tofile(tmp_path / "r" / "maps.bin")
    s = prep(Source(root))
    d = g.chomp(s)
    assert np.allclose(d[30, 2, 0], np.hypot((50 + 30 % 200 + 200) / 2 - 100, (80 + 150) / 2 - 100), atol=0.1)
    wins = g.lantern_windows(s, d, 40, 0)
    assert {w[0] for w in wins} == {"train", "test"} and all((w[1] % 6 == 5) == (w[0] == "test") for w in wins)
    assert all(CTX <= w[2] < s.R - CTX - 1 for w in wins) and sum(w[0] == "test" for w in wins) == 40
    b, t = np.array([w[1] for w in wins]), np.array([w[2] for w in wins])
    rad, rok, since, hist = g.lantern_labels(d, b, t)
    for i in range(len(b)):
        x = d[t[i] + 10, b[i], 0] - d[t[i], b[i], 0]
        assert rok[i] == (abs(x) >= 3) and (not rok[i] or rad[i] == (x < 0))
    assert set(since.tolist()) <= set(range(5)) and hist.shape == (len(b), 450) and np.allclose(hist[:, 149], d[t, b, 0] / 100)
    dd = np.full((420, 1, 3), np.nan, np.float32)
    dd[:, 0, 0] = 100.0
    dd[300:320, 0, 0] = 100 - 4 * np.arange(20)
    for tt, want in ((304, 0), (310, 1), (340, 2), (390, 3), (299, 4)):
        assert g.lantern_labels(dd, np.array([0]), np.array([tt]))[2][0] == want
    xw = g.x2m_windows(s, 50, 0)
    assert xw and {w[0] for w in xw} == {"train", "test"} and all(w[4] == 2 + 6 * w[1] and w[3] == 200 and w[4] not in g.HELD for w in xw) and {w[1] for w in xw} == {1, 2, 3, 5}
    assert all((w[1] % 6 == 5) == (w[0] == "test") for w in xw) and {w[2] - w[3] for w in xw} == {20, 25, 30, 35, 40}
    models = {"wm": small(), "t0": small(mem=2)}
    z = g.extract(models, s, wins[:5], torch.device("cpu"), 2)
    assert z["wm"].shape == (5, 6 * 32) and z["t0"].shape == z["wm"].shape and not np.allclose(z["wm"], z["wm.blind10"]) and not np.allclose(z["wm"], z["t0"])
    zx = g.extract(models, s, xw[:3], torch.device("cpu"), 2)
    ctl = g.control(zx["pad"], zx["foot"], np.array([w[2] for w in xw[:3]]), np.array([w[3] for w in xw[:3]]))
    assert ctl.shape == (3, 4 * 16) and np.isfinite(ctl).all()
    rng = np.random.default_rng(0)
    n, bb = 600, rng.integers(0, 24, 600)
    split = np.where(bb % 6 == 5, "test", "train")
    y = rng.integers(0, 2, n)
    sig = np.c_[y + rng.normal(0, 0.3, n), rng.normal(0, 1, (n, 5))]
    feats = {"wm": sig, "wm.blind10": sig[:, ::-1].copy(), "t0": rng.normal(0, 1, (n, 6)), "input.x": sig}
    r = g.probe(feats, y, np.ones(n, bool), split, bb, 2)
    assert r["n"] == (split == "test").sum() and r["bodies"] == 4 and r["wm"]["est"] > 0.9 and abs(r["t0"]["est"] - 0.5) < 0.15
    assert r["wm-t0"]["est"] > 0.3 and r["wm-t0"]["ci90"][0] > 0.2 and r["wm.blind10-t0"]["est"] > 0.3
    y5 = rng.integers(0, 5, n)
    r5 = g.probe({k: np.c_[np.eye(5)[y5] + rng.normal(0, 0.3, (n, 5)), v] if k == "wm" else v for k, v in feats.items()}, y5, np.ones(n, bool), split, bb, 5)
    assert r5["wm"]["est"] > 0.9 and r5["t0"]["est"] < 0.4 and r5["chance"] == round(float(np.bincount(y5[split == "test"]).max() / (split == "test").sum()), 3)
    res = {"tag": "prefix", "hour": 3.0, "steps": {"wm": 1, "t0": 1}, "matched": True, "stamp": "x", "seconds": 1.0, "lantern2.since": r5, "lantern2.radial10": r}
    tb = g.table(res)
    assert "## G5 memory PREFIX (hour 3.0" in tb and tb.count("\n| ") == 3 and "lantern2 radial sign 10 ticks, AUC" in tb and "x2M stick" not in tb
    for nm, ss in (("wm", (100, 200, 9000)), ("t0", (100, 200))):
        for st in ss:
            (tmp_path / f"{nm}_s{st}.pt").write_bytes(b"")
    paths, S = g.pick(tmp_path, ["wm", "t0"])
    assert S is None and paths["wm"].endswith("wm_s9000.pt") and paths["t0"].endswith("t0_s200.pt")


def test_control_m2_is_the_same_checkpoint_cut_to_two_frames(tmp_path):
    g = gate()
    s = prep(Source(run(tmp_path / "r")))
    wins = g.lantern_windows(s, g.chomp(s), 4, 0)[:3]
    m = small()
    z = g.extract({"wm": m}, s, wins, torch.device("cpu"), 2)
    assert m.mem == CTX and set(z) >= {"wm", "wm.blind10", "m2"} and "t0" not in z
    m2 = small()
    m2.mem = 2
    zt = g.extract({"wm": small(), "t0": m2}, s, wins, torch.device("cpu"), 2)
    assert np.array_equal(z["m2"], zt["t0"]) and np.array_equal(z["wm"], zt["wm"]) and not np.allclose(z["wm"], z["m2"])
    rng = np.random.default_rng(1)
    n, bb = 600, rng.integers(0, 24, 600)
    split, y = np.where(bb % 6 == 5, "test", "train"), rng.integers(0, 2, 600)
    sig = np.c_[y + rng.normal(0, 0.3, n), rng.normal(0, 1, (n, 5))]
    r = g.probe({"wm": sig, "wm.blind10": sig, "m2": rng.normal(0, 1, (n, 6))}, y, np.ones(n, bool), split, bb, 2)
    assert r["wm-m2"]["est"] > 0.3 and r["wm-m2"]["ci90"][0] > 0.2 and "wm-t0" not in r and r["wm.blind10-m2"]["ci90"] is not None
    tb = g.table({"tag": "a", "hour": 1.0, "steps": {"wm": 5}, "matched": True, "control": "m2", "stamp": "x", "seconds": 1.0, "lantern2.radial10": r})
    assert "| m2 | wm-m2 | wm.blind10-m2 |" in tb and "context cut to 2 frames" in tb and "## G5 memory A" in tb
    (tmp_path / "ref").mkdir()
    for f in ("wm_s100.pt", "wm_s300.pt", "ref/t0_s0.pt"):
        (tmp_path / f).write_bytes(b"")
    paths, S = g.pick(tmp_path, ["wm", "t0"], [tmp_path, tmp_path / "ref"])
    assert S is None and paths["wm"].endswith("wm_s300.pt") and paths["t0"].endswith("ref/t0_s0.pt")
    assert g.pick(tmp_path, ["wm"])[0] == {"wm": str(tmp_path / "wm_s300.pt")}
