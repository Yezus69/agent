import json
import sys
from pathlib import Path

import numpy as np

SUMMIT = np.array([3702.0, 4193.0, -3956.0])
CELL = 200.0


def telemetry(run):
    zs, nxt = [], None
    for f in sorted(Path(run).glob("telem/t*.npz")):
        k = int(f.stem[1:])
        if nxt is not None and k != nxt:
            break
        with np.load(f) as z:
            zs.append({c: z[c] for c in ("level", "pos", "stars", "action")})
        nxt = k + len(zs[-1]["level"])
    return {c: np.concatenate([z[c] for z in zs]) for c in zs[0]}


def read(run, win_min=15):
    D = telemetry(run)
    lv, pos, st = D["level"], D["pos"], D["stars"]
    T, B = lv.shape
    y = pos[..., 1]
    c = (lv == 9) & (np.abs(pos[..., 0]) + np.abs(pos[..., 2]) > 0)
    landed = np.zeros_like(c)
    for b in range(B):
        on = False
        for t in range(T):
            if not c[t, b]:
                on = False
            elif not on and y[t, b] <= 50:
                on = True
            landed[t, b] = on
    c = c & landed
    d3 = np.linalg.norm(pos - SUMMIT, axis=-1)
    dh = np.hypot(pos[..., 0] - SUMMIT[0], pos[..., 2] - SUMMIT[2])
    cbh = c.sum() / 36000
    yc = y[c]
    lives = [json.loads(l) for l in open(Path(run) / "lives.jsonl")] if (Path(run) / "lives.jsonl").exists() else []
    ground = (D["action"] & 0x800) == 0
    mount = c & (dh < 5000)
    peak, near, ends, stood = [], [], [], []
    for L in lives:
        s, e, b = max(0, L["start"]), min(T, L["end"]), L["body"]
        m = c[s:e, b]
        if m.any():
            peak.append(float(y[s:e, b][m].max()))
            near.append(float(d3[s:e, b][m].min()))
            ends.append(e)
            stood.append(float(np.where(mount[s:e, b] & ground[s:e, b], y[s:e, b], 0.0).max()))
    peak, near, ends, stood = np.asarray(peak), np.asarray(near), np.asarray(ends), np.asarray(stood)
    cells = set()
    W, curve = int(win_min * 600), []
    for a0 in range(0, T, W):
        m = c[a0:a0 + W]
        p = pos[a0:a0 + W][m]
        new = {(int(u // CELL), int(v // CELL)) for u, v in zip(p[:, 0], p[:, 2])} - cells
        cells |= new
        curve.append({"from_min": round(a0 / 600, 1), "course_bh": round(float(m.sum() / 36000), 2), "max_y": int(y[a0:a0 + W][m].max()) if m.any() else None,
                      "closest_summit": int(d3[a0:a0 + W][m].min()) if m.any() else None, "new_cells": len(new), "cells": len(cells), "lives": int(((ends > a0) & (ends <= a0 + W)).sum()),
                      "lives_peak_above": {str(h): int(((ends > a0) & (ends <= a0 + W) & (peak > h)).sum()) for h in (1600, 2000, 3000)}})
    per = lambda k: round(float(k / max(cbh, 1e-9)), 2)
    return {"run": str(run), "course_body_h": round(float(cbh), 2), "lives_in_course": int(len(peak)),
            "height": {"q99": int(np.percentile(yc, 99)), "q999": int(np.percentile(yc, 99.9)), "max": int(yc.max())},
            "ticks_above_per_course_bh": {str(h): per((yc > h).sum()) for h in (1200, 1600, 2000, 3000)},
            "lives_peak_above": {str(h): int((peak > h).sum()) for h in (1200, 1400, 1600, 2000, 3000)},
            "lives_within_of_summit": {str(r): int((near < r).sum()) for r in (4000, 3000, 2000, 1000)},
            "stood_on_mountain": {"mean_peak": int(stood.mean()) if len(stood) else None, "lives_above": {str(h): int((stood > h).sum()) for h in (1200, 1400, 1600, 2000, 3000)},
                                  "share_of_course_ticks": {"mountain": round(float(mount.sum() / max(c.sum(), 1)), 4), "air": round(float((c & ~ground).sum() / max(c.sum(), 1)), 4)}},
            "closest_summit": int(d3[c].min()), "mountain_max_y": int(y[c & (dh < 5000)].max()) if (c & (dh < 5000)).any() else None,
            "cells_visited": len(cells), "stars": int((st[1:] > st[:-1]).sum()), "curve": curve}


if __name__ == "__main__":
    out = [read(r) for r in sys.argv[1:]]
    print(json.dumps(out if len(out) > 1 else out[0], indent=1))
