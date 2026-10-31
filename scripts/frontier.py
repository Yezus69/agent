import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keeps import fisher_greater, slope
from ladder import HIGH, LAND, NEAR, SUMMIT
from landings import telemetry

LEDGE, LEDGE_R, WEST, HOLD = (2610.0, -2667.0), 800.0, 3000.0, 20


def frontier(D):
    out = []
    for i in range(D["level"].shape[1]):
        pos, act, hp = D["pos"][:, i], D["action"][:, i].astype(np.int64), D["health"][:, i].astype(int)
        on = (D["level"][:, i] == 9) & (act != 0) & (np.abs(pos).sum(-1) > 0)
        dead = np.flatnonzero((hp[:-1] >= 0x100) & (hp[1:] < 0x100) & (act[1:] != 0)) + 1
        pre = np.flatnonzero(on[:dead[0] if len(dead) else len(on)])
        land = pre[pos[pre, 1] <= LAND]
        if not len(land):
            out.append(None)
            continue
        q = pos[pre[pre >= land[0]]]
        near = np.linalg.norm(q - np.array(SUMMIT), axis=1) < NEAR
        x, y, z = q[:, 0], q[:, 1], q[:, 2]
        mount = near & (y >= HIGH)
        ledge = mount & (np.hypot(x - LEDGE[0], z - LEDGE[1]) < LEDGE_R)
        spiral = mount & ~ledge
        out.append({"path": bool((near & (y < HIGH) & (x < WEST)).any()), "mount": bool(mount.any()), "spiral": bool(spiral.sum() >= HOLD),
                    "spiral_high": float(y[spiral].max()) if spiral.any() else 0.0})
    return out


def read_dirs(watch, arm):
    p = Path(watch) / "watch.jsonl"
    R = sorted([json.loads(x) for x in open(p) if x.strip()] if p.exists() else [], key=lambda r: r["updates"])
    out = []
    for r in R:
        if r.get("rc") != 0 or (arm and r["arm"] != arm):
            continue
        d = Path(watch) / f"read_{r['arm']}_u{r['updates']}"
        d = d if (d / "telem").exists() else Path(str(d) + "_retry")
        out.append((r["updates"], d))
    return out


def frozen_dirs(watch):
    return [(0, d) for d in sorted(Path(watch).glob("read_*")) if d.is_dir() and (d / "telem").exists()]


def tally(dirs):
    rows = []
    for u, d in dirs:
        b = frontier(telemetry(d))
        rows.append({"updates": u, "read": d.name, "bodies": len(b), **{k: sum(bool(x and x[k]) for x in b) for k in ("path", "mount", "spiral")},
                     "spiral_high_max": max([x["spiral_high"] for x in b if x] or [0.0]), "per_body": [bool(x and x["path"]) for x in b]})
    return rows


def main():
    ap = argparse.ArgumentParser(description="frontier reads from frozen-play telemetry (evaluation only): path-start reach and spiral climbs before a first death")
    ap.add_argument("--watch", required=True)
    ap.add_argument("--arms", default="learn,control")
    ap.add_argument("--frozen", required=True, help="a watcher directory whose every read is the frozen copy (e.g. Q4-C2-reads)")
    ap.add_argument("--last", type=int, default=4)
    ap.add_argument("--min", type=int, default=24, help="the card's least count of learn's path-start reach on the last reads")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    fz = tally(frozen_dirs(a.frozen))
    res = {"frozen": {"reads": len(fz), **{k: sum(r[k] for r in fz) for k in ("path", "mount", "spiral", "bodies")}}}
    arms = {}
    for name in [x for x in a.arms.split(",") if x]:
        rows = tally(read_dirs(a.watch, name))
        tail = rows[-a.last:]
        arms[name] = rows
        res[name] = {"reads": len(rows), "updates": [r["updates"] for r in rows], **{f"{k}_by_read": [r[k] for r in rows] for k in ("path", "mount", "spiral", "spiral_high_max")},
                     "last": {k: sum(r[k] for r in tail) for k in ("path", "mount", "spiral", "bodies")}}
        if len(rows) >= 3:
            res[name]["path_slope"] = slope(np.array([r["path"] for r in rows], float))
    if "learn" in res and "control" in res:
        L, C, F = res["learn"]["last"], res["control"]["last"], res["frozen"]
        res["test"] = {"learn_vs_frozen_p": fisher_greater(L["path"], L["bodies"], F["path"], F["bodies"]), "learn_vs_control_p": fisher_greater(L["path"], L["bodies"], C["path"], C["bodies"]),
                       "learn_path": L["path"], "min": a.min}
        res["test"]["pass"] = bool(L["path"] >= a.min and res["test"]["learn_vs_frozen_p"] < 0.05 and res["test"]["learn_vs_control_p"] < 0.05)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
