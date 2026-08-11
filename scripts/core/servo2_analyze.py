"""CONTRACT — servo2 report-grade diagnostics (offline, report-only;
bars live in servo2.py and are computed there).

Per run dir (servo2a = v4.0 truncated, servo2 = v4.2 primary):
  - per-arm n / P(app>=150) / median / P(>=400) / SL verdicts (echo)
  - start-distance strata (near <4k / mid 4-8k / far >=8k to anchor)
  - min-y quartile strata (the moat question)
  - screen convergence: |offset| first vs last per DET arm
  - live VLM-vs-detector column agreement on VLM repoint ticks
  - end-reason and death histograms; skip counts
Out: runs/phase1c/<run>/analysis.json (+ stdout table).

Run: .venv/Scripts/python.exe scripts/core/servo2_analyze.py [dir]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
P1C = REPO / "runs" / "phase1c"
ANCHOR = np.array([-67.0, 803.0, -3418.0])


def analyze(run_dir: Path) -> dict:
    rows = [json.loads(l) for l in
            (run_dir / "trials.jsonl").open(encoding="ascii")]
    npz = {}
    for f in run_dir.glob("sv2-*.npz"):
        npz[f.stem.split("-", 1)[1]] = np.load(f)
    arms = {}
    for tr in rows:
        a = tr.get("type")
        if a in ("SKIP_NOT_FOUND", "SKIP_VLM_NONE") \
                or "pos_end" not in tr:
            continue
        p0, p1 = np.array(tr["pos_start"]), np.array(tr["pos_end"])
        if not np.any(p0) or not np.any(p1):
            continue
        app = float(np.linalg.norm(p0 - ANCHOR)
                    - np.linalg.norm(p1 - ANCHOR))
        d0 = float(np.linalg.norm(p0 - ANCHOR))
        rec = {"app": app, "d0": d0, "reason": tr["end_reason"]}
        b = npz.get(tr["boot"])
        if b is not None:
            seg = slice(tr["t_start"], tr["t_end"])
            rec["min_y"] = float(b["mario"][seg, 1].min()) \
                if tr["t_end"] > tr["t_start"] else None
            rec["died"] = bool(b["death"][seg].sum() > 0)
        offs = tr.get("offs") or []
        if len(offs) >= 3:
            rec["conv"] = [abs(offs[0]),
                           float(np.mean(np.abs(offs[-3:])))]
        arms.setdefault(a, []).append(rec)

    def stats(v):
        a = np.array([r["app"] for r in v])
        return {"n": len(a),
                "p150": round(float((a >= 150).mean()), 3),
                "median": round(float(np.median(a)), 1),
                "p400": round(float((a >= 400).mean()), 3)} \
            if len(a) else {"n": 0}

    out = {"module": "servo2-analyze", "run": run_dir.name,
           "date": time.strftime("%Y-%m-%d"), "arms": {}}
    for a, v in arms.items():
        e = out["arms"][a] = stats(v)
        e["strata_d0"] = {
            band: stats([r for r in v if lo <= r["d0"] < hi])
            for band, lo, hi in (("near", 0, 4000),
                                 ("mid", 4000, 8000),
                                 ("far", 8000, 1e9))}
        ys = [r for r in v if r.get("min_y") is not None]
        if ys:
            qs = np.quantile([r["min_y"] for r in ys], [0.25, 0.5])
            e["strata_min_y"] = {
                "lowest_q": stats([r for r in ys
                                   if r["min_y"] <= qs[0]]),
                "rest": stats([r for r in ys if r["min_y"] > qs[0]])}
        e["deaths"] = sum(1 for r in v if r.get("died"))
        convs = [r["conv"] for r in v if "conv" in r]
        if convs:
            c = np.array(convs)
            e["offset_first_vs_last"] = [round(float(c[:, 0].mean()), 3),
                                         round(float(c[:, 1].mean()), 3)]
        e["end_reasons"] = {}
        for r in v:
            e["end_reasons"][r["reason"]] = \
                e["end_reasons"].get(r["reason"], 0) + 1
    out["skips"] = {
        "not_found": sum(1 for t in rows
                         if t.get("type") == "SKIP_NOT_FOUND"),
        "vlm_none": sum(1 for t in rows
                        if t.get("type") == "SKIP_VLM_NONE")}
    # live VLM<->det agreement at VLM repoint ticks
    agree, n_cmp = 0, 0
    col_idx = {"L": 0, "C": 1, "R": 2}
    for tr in rows:
        if tr.get("type") != "TRUE_VLM" or "pos_end" not in tr:
            continue
        b = npz.get(tr["boot"])
        if b is None:
            continue
        # repoints occur at state_left % 40 == 0 -> ticks ~ t_start+40k
        for i, col in enumerate(tr.get("cols", [])[1:], start=1):
            t = tr["t_start"] + 40 * i
            if t >= len(b["det_col"]) or b["det_vis"][t] < 0.466:
                continue
            det_c = float(b["det_col"][t])
            det_band = 0 if det_c < -1 / 3 else (2 if det_c > 1 / 3
                                                 else 1)
            n_cmp += 1
            agree += int(det_band == col_idx.get(col, -9))
    out["vlm_det_col_agreement"] = \
        {"n": n_cmp, "agree": round(agree / n_cmp, 3) if n_cmp else None}
    (run_dir / "analysis.json").write_text(
        json.dumps(out, indent=1), encoding="ascii")
    return out


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["servo2a", "servo2"]):
        d = P1C / name
        if (d / "trials.jsonl").exists():
            print(json.dumps(analyze(d), indent=1))
