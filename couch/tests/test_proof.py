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


def _run(tmp, n=12, W=4, w=600, same=False):
    T = W * w
    lv, pos = np.full((T, n), 9, np.int16), np.zeros((T, n, 3), np.float32)
    hp, act = np.full((T, n), 0x880, np.int16), np.full((T, n), 0x0C400201, np.uint32)
    pos[:] = (-6558, 1000, 6464)
    for b in range(n):
        for j in range(W):
            k = j + 1 if b % 2 == 0 or same else 1
            for q in range(k):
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
    assert R["pair"] == ["crl:V", "crl:W"] and R["windows"] == 4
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
