import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _funnel():
    spec = importlib.util.spec_from_file_location("w6_funnel", ROOT / "scripts" / "funnel.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(tmp, n=12, W=4, w=600, same=False, k=None):
    T = W * w
    lv, pos = np.full((T, n), 9, np.int16), np.zeros((T, n, 3), np.float32)
    hp, act = np.full((T, n), 0x880, np.int16), np.full((T, n), 0x0C400201, np.uint32)
    pos[:] = (-6558, 1000, 6464)
    for b in range(n):
        for j in range(W):
            c = k if k is not None else j + 1 if b % 2 == 0 or same else 1
            for q in range(c):
                s = j * w + 20 + q * 130
                pos[s:s + 20, b] = (310, 950, 1920)
                if b % 2 or same:
                    hp[s + 5:, b] -= 0x100
    (tmp / "telem").mkdir()
    np.savez(tmp / "telem" / "t00000000.npz", level=lv, pos=pos, health=hp, action=act, stars=np.zeros((T, n), np.int16), has=np.zeros((T, n), bool),
             cam=np.zeros((T, n, 3), np.float32), focus=np.zeros((T, n, 3), np.float32), goal=np.zeros((T, n, 2), np.float32))
    (tmp / "crl_arms.json").write_text(json.dumps({"arms": ["V", "W"], "envs": {"V": list(range(0, n, 2)), "W": list(range(1, n, 2))}}))
    ev = [{"kind": "dealt", "tick": 3 * w + 50 + b, "row_tick": 3 * w + 50 + b, "env": b} for b in range(0, n, 2)] + [{"kind": "milestone", "tick": 3 * w + 99, "env": 0}]
    (tmp / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ev))
    xp = [{"kind": "experiment", "env": 0, "tick": 30, "id": "h1", "variant": 1, "control": False, "bits": {"hit": 1}},
          {"kind": "experiment", "env": 1, "tick": 31, "id": "h1", "variant": 0, "control": True, "bits": {"hit": 0}}, {"kind": "delay", "what": "gap", "env": 2, "tick": 40, "delay": 3}]
    (tmp / "experiments.jsonl").write_text("".join(json.dumps(r) + "\n" for r in xp))
    (tmp / "chain.jsonl").write_text(json.dumps({"kind": "arrived", "tick": 25, "env": 0, "wp": "spot"}) + "\n")
    return w


def test_slope_masks_missing_windows():
    f = _funnel()
    y = np.array([[0.0, 1.0, 2.0, 3.0], [np.nan, 1.0, np.nan, 3.0], [np.nan, np.nan, 5.0, np.nan]])
    s = f.slope(y)
    assert np.allclose(s[:2], 1.0) and np.isnan(s[2])


def test_curve_v_vs_w(tmp_path):
    f = _funnel()
    w = _run(tmp_path)
    res, text = f.curve([tmp_path], hours=w / f.HOUR, B=500, spot="spot", out=str(tmp_path / "curve.json"))
    R = res["runs_out"][str(tmp_path)]
    assert R["pair"] == ["crl:V", "crl:W"] and R["windows"] == 4 and R["partial"] == []
    ap = R["metrics"]["approach_ch"]
    ch = w / f.HOUR * 6
    assert [r["crl:V"][2] for r in ap["per_window"]] == [6, 12, 18, 24] and [r["crl:W"][2] for r in ap["per_window"]] == [6, 6, 6, 6]
    assert abs(ap["per_window"][0]["crl:V"][0] - 6 / ch) < 1e-2 * 6 / ch
    assert ap["slope"]["crl:W"][0] == 0 and ap["slope"]["perm_p"] < 0.01 and ap["verdict"] == "crl:V improves faster than crl:W"
    hd = R["metrics"]["hd_app"]
    assert hd["total"]["crl:W"][0] == 1.0 and hd["total"]["crl:V"][0] == 0.0 and hd["total"]["perm_p"] < 0.01
    assert "too few" not in hd["verdict"] and hd["verdict"].startswith("slopes not separated")
    d = R["metrics"]["dealt_ch"]
    assert [r["crl:V"][2] for r in d["per_window"]] == [0, 0, 0, 6] and d["total"]["crl:W"][0] == 0.0
    assert R["metrics"]["ms_ch"]["per_window"][3]["crl:V"][2] == 1 and R["metrics"]["ms_ch"]["verdict"] == "secondary, no claim"
    assert R["metrics"]["fire_ch"]["total"]["crl:V"][0] > 0 and R["metrics"]["spot_ch"]["per_window"][0]["crl:V"][2] == 1
    assert R["metrics"]["xpv_bit"]["total"]["crl:V"][0] == 1.0 and R["metrics"]["xpc_bit"]["total"]["crl:W"][0] == 0.0
    assert (tmp_path / "curve.json").exists() and (tmp_path / "curve.txt").read_text() == text + "\n"


def test_curve_aa_control_not_separated(tmp_path):
    f = _funnel()
    w = _run(tmp_path, same=True)
    (tmp_path / "crl_arms.json").unlink()
    res, _ = f.curve([tmp_path], hours=w / f.HOUR, B=500, spot="spot")
    R = res["runs_out"][str(tmp_path)]
    assert R["pair"] == ["parity:even", "parity:odd"]
    ap = R["metrics"]["approach_ch"]
    assert ap["slope"]["perm_p"] > 0.5 and ap["verdict"].startswith("slopes not separated") and ap["total"]["perm_p"] > 0.5


def test_curve_counts_deaths_apart_from_hits(tmp_path):
    f = _funnel()
    w = _run(tmp_path, n=4, W=2, k=0)
    z = dict(np.load(tmp_path / "telem" / "t00000000.npz"))
    z["health"][100:, 1] = 0x080
    z["health"][300:, 3] = 0x780
    np.savez(tmp_path / "telem" / "t00000000.npz", **z)
    res, _ = f.curve([tmp_path], hours=w / f.HOUR, B=200, spot="spot")
    M = res["runs_out"][str(tmp_path)]["metrics"]
    n = lambda k: sum(r["crl:W"][2] for r in M[k]["per_window"])
    assert (n("hit_ch"), n("death_ch"), n("hd_ch")) == (2, 1, 3)
    assert sum(r["crl:V"][2] for r in M["hd_ch"]["per_window"]) == 0


def test_cli_curve_and_watch_once(tmp_path):
    w = _run(tmp_path)
    py = os.environ.get("PY", "/home/yezus/venvs/gpu/bin/python")
    out = subprocess.run([py, str(ROOT / "scripts" / "funnel.py"), str(tmp_path), "--curve", str(w / 36000), "--spot", "spot", "--boot", "200"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "crl:V improves faster than crl:W" in out.stdout and (tmp_path / "curve.json").exists()
    (tmp_path / "curve.json").unlink()
    out = subprocess.run([py, str(ROOT / "scripts" / "funnel.py"), str(tmp_path), "--curve", str(w / 36000), "--spot", "spot", "--boot", "200", "--watch", "0.01", "--times", "1", "--draw", "0"],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "curve.json").exists() and (tmp_path / "funnel.json").exists()


def test_frozen_lineage_vs_twin(tmp_path):
    f = _funnel()
    runs = {}
    for lab, k in (("h0", 1), ("h1", 2), ("end", 3), ("twin", 1), ("aa1", 1), ("aa2", 1)):
        (tmp_path / lab).mkdir()
        _run(tmp_path / lab, k=k)
        runs[lab] = tmp_path / lab
    res, text = f.frozen([("h0", runs["h0"], 0), ("h1", runs["h1"], 1), ("end", runs["end"], 3)], ("twin", runs["twin"], 3), B=500, spot="spot", out=str(tmp_path / "frozen.json"))
    ap = res["metrics"]["approach_ch"]
    assert [ap["points"][k][2] for k in ("h0", "h1", "end", "twin")] == [48, 96, 144, 48]
    assert ap["slope"][1][0] > 0 and ap["vs_twin"]["perm_p"] < 0.01 and ap["verdict"].startswith("learning shown")
    assert (tmp_path / "frozen.txt").exists()
    res, _ = f.frozen([("h0", runs["h0"], 0), ("aa1", runs["aa1"], 1), ("aa2", runs["aa2"], 3)], ("twin", runs["twin"], 3), B=500, spot="spot")
    ap = res["metrics"]["approach_ch"]
    assert ap["slope"][0] == 0 and ap["vs_twin"]["perm_p"] > 0.5 and ap["verdict"].startswith("not shown")


def test_summary_sections(tmp_path):
    f = _funnel()
    for lab, k in (("run", None), ("a", 1), ("b", 2), ("t", 1)):
        (tmp_path / lab).mkdir()
        w = _run(tmp_path / lab, k=k)
    f.curve([tmp_path / "run"], hours=w / f.HOUR, B=200, spot="spot", out=str(tmp_path / "curve_run.json"))
    f.frozen([("h0", tmp_path / "a", 0), ("F_end", tmp_path / "b", 2)], ("Fs_end", tmp_path / "t", 2), B=200, spot="spot", out=str(tmp_path / "frozen.json"))
    py = os.environ.get("PY", "/home/yezus/venvs/gpu/bin/python")
    out = subprocess.run([py, str(ROOT / "scripts" / "s4_summary.py"), "--dir", str(tmp_path), "--runs", "a", "--spot", str(tmp_path / "curve_run.json"), "--frozen", str(tmp_path / "frozen.json")],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    md = (tmp_path / "SUMMARY.md").read_text()
    assert "arm V (the full agent) vs arm W" in md and "| approach_ch * |" in md and "Frozen checkpoints of the lineage" in md and "learning shown" in md
