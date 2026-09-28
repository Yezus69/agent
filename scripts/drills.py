import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
W, H = 320, 240
FY = (H / 2) / np.tan(np.radians(22.5))
POUND = (0x008008A9, 0x0080023C)
BINS = ((15, 45), (45, 75), (75, 111))


def rows(run):
    return [json.loads(x) for x in open(Path(run) / "drill.jsonl")]


def ground(px, cam, focus, y):
    f = focus - cam
    f = f / np.linalg.norm(f)
    r = np.cross(f, [0.0, 1.0, 0.0])
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    ray = f + r * (px[0] - W / 2) / FY - u * (px[1] - H / 2) / FY
    return cam + ray * (y - cam[1]) / ray[1] if ray[1] < -1e-3 else None


def audit(run, rs):
    out, traces = [], {}
    for x in rs:
        k = f"e{x['env']:02d}_{x['ep']:05d}.npz"
        p = Path(run) / "eval_trace" / k
        if not p.exists():
            continue
        tr = traces.setdefault(k, np.load(p))
        t0, t1 = x["tick"], x["tick"] + x["ticks"]
        if t1 >= len(tr["x"]):
            continue
        M0 = np.array([tr["x"][t0], tr["y"][t0], tr["z"][t0]], float)
        G = ground(np.array(x["start"]), tr["cam"][t0].astype(float), tr["focus"][t0].astype(float), M0[1])
        if G is None:
            continue
        M1 = np.array([tr["x"][t1], tr["y"][t1], tr["z"][t1]], float)
        path = np.hypot(tr["x"][t0:t1 + 1] - G[0], tr["z"][t0:t1 + 1] - G[2])
        pounded = bool(np.isin(tr["action"][t0:t1 + 1], POUND).any())
        out.append({"env": x["env"], "ep": x["ep"], "how": x["how"], "verb": x["verb"], "miss": float(np.hypot(*(M1 - G)[[0, 2]])), "start": float(np.hypot(*(M0 - G)[[0, 2]])),
                    "closest": float(path.min()), "arrived": float(path.min() < 100 and np.hypot(*(M0 - G)[[0, 2]]) >= 100), "pounded": pounded})
    return out


def boot(a, b, key, rng, n=2000):
    ea, eb = sorted({(x["env"], x["ep"]) for x in a}), sorted({(x["env"], x["ep"]) for x in b})
    ga = {e: [x[key] for x in a if (x["env"], x["ep"]) == e] for e in ea}
    gb = {e: [x[key] for x in b if (x["env"], x["ep"]) == e] for e in eb}
    d = []
    for _ in range(n):
        sa = [v for e in rng.choice(len(ea), len(ea)) for v in ga[ea[e]]]
        sb = [v for e in rng.choice(len(eb), len(eb)) for v in gb[eb[e]]]
        d.append(np.mean(sa) - np.mean(sb))
    return [round(float(np.mean([v for g in ga.values() for v in g]) - np.mean([v for g in gb.values() for v in g])), 3)] + np.percentile(d, [2.5, 97.5]).round(3).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--audit", action="store_true", help="evaluation-only telemetry audit of arrivals (needs eval_trace)")
    p.add_argument("--after", type=int, default=0, help="only goals issued at episode tick >= this")
    a = p.parse_args()
    rng = np.random.default_rng(0)
    allr = {}
    for run in a.runs:
        rs = [x | {"hit": float(x["how"] == "hit")} for x in rows(run) if x["tick"] >= a.after]
        allr[run] = rs
        res = {"run": run, "goals": len(rs), "episodes": len({(x["env"], x["ep"]) for x in rs}), "hit": round(float(np.mean([x["hit"] for x in rs])), 3) if rs else None,
               "lost": round(float(np.mean([x["how"] == "lost" for x in rs])), 3) if rs else None}
        for v in ("go", "jump", "pound"):
            k = [x for x in rs if x["verb"] == v]
            res[v] = {f"{lo}-{hi}": [len(b), round(float(np.mean([x["hit"] for x in b])), 3) if b else None] for lo, hi in BINS for b in [[x for x in k if lo <= x["r0"] < hi]]}
            res[v]["all"] = [len(k), round(float(np.mean([x["hit"] for x in k])), 3) if k else None]
            hits = [x["ticks"] for x in k if x["hit"]]
            res[v]["ticks_med"] = float(np.median(hits)) if hits else None
        if a.audit:
            au = audit(run, rs)
            for how in ("hit", "timeout", "lost"):
                m = [x["miss"] for x in au if x["how"] == how]
                s = [x["start"] for x in au if x["how"] == how]
                res[f"audit_{how}"] = {"n": len(m), "miss_med": round(float(np.median(m)), 1) if m else None, "start_med": round(float(np.median(s)), 1) if s else None}
            ph = [x for x in au if x["verb"] == "pound" and x["how"] == "hit"]
            res["pound_hits_real_pound"] = [sum(x["pounded"] for x in ph), len(ph)]
            far = [x for x in au if x["start"] >= 100]
            res["arrived"] = {"n": len(far), "rate": round(float(np.mean([x["arrived"] for x in far])), 3) if far else None}
            for v in ("go", "jump", "pound"):
                k = [x for x in far if x["verb"] == v]
                res["arrived"][v] = [len(k), round(float(np.mean([x["arrived"] for x in k])), 3) if k else None]
            res["pounds_on_pound_goals"] = round(float(np.mean([x["pounded"] for x in au if x["verb"] == "pound"])), 3) if au else None
            res["pounds_on_other_goals"] = round(float(np.mean([x["pounded"] for x in au if x["verb"] != "pound"])), 3) if au else None
            allr[run + "#audit"] = far
        print(json.dumps(res))
    base = a.runs[0]
    for run in a.runs[1:]:
        row = {"diff": f"{run} - {base}", "hit": boot(allr[run], allr[base], "hit", rng)}
        if a.audit:
            row["arrived"] = boot(allr[run + "#audit"], allr[base + "#audit"], "arrived", rng)
        print(json.dumps(row))


if __name__ == "__main__":
    main()
