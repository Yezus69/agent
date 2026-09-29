import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def rows(run):
    return [json.loads(l) for l in open(Path(run) / "drill.jsonl")]


def funnel(rs, reach=12.0):
    out = {}
    for verb in sorted({r["verb"] for r in rs}):
        g = [r for r in rs if r["verb"] == verb]
        out[verb] = {"n": len(g), "hit": round(sum(r["how"] == "hit" for r in g) / len(g), 3), "lost": round(sum(r["how"] == "lost" for r in g) / len(g), 3),
                     "near": round(sum(r["best"] < reach for r in g) / len(g), 3), "r0_med": round(float(np.median([r["r0"] for r in g])), 1), "ticks_med": round(float(np.median([r["ticks"] for r in g])), 1)}
    return out


def boot(a, b, verb, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    key = lambda r: (r["env"], r["ep"])
    ga, gb = collections.defaultdict(list), collections.defaultdict(list)
    for r in a:
        if r["verb"] == verb:
            ga[key(r)].append(r["how"] == "hit")
    for r in b:
        if r["verb"] == verb:
            gb[key(r)].append(r["how"] == "hit")
    ka, kb = list(ga), list(gb)
    if not ka or not kb:
        return None
    d = []
    for _ in range(n):
        xa = np.concatenate([ga[ka[i]] for i in rng.integers(len(ka), size=len(ka))])
        xb = np.concatenate([gb[kb[i]] for i in rng.integers(len(kb), size=len(kb))])
        d.append(xa.mean() - xb.mean())
    return [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]


def look(run, out, verb="go", k=6, seed=0, offsets=(0, 8, 16, 24, 32)):
    import cv2
    from couch.agent.film import jpegs
    rng = np.random.default_rng(seed)
    rs = [r for r in rows(run) if r["verb"] == verb]
    pick = [r for how in ("hit", "timeout", "lost") for r in rng.permutation([r for r in rs if r["how"] == how])[:k]]
    tiles = []
    for r in pick:
        f = Path(run) / "episodes" / f"e{r['env']:02d}_{r['ep']:05d}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        ticks, g = z["film_tick"], z["film_goal"]
        idx = [int(np.searchsorted(ticks, r["tick"] + d)) for d in offsets] + [int(np.searchsorted(ticks, r["tick"] + r["ticks"]))]
        if max(idx) >= len(ticks):
            continue
        fr = [np.ascontiguousarray(x) for x in jpegs(z, idx)]
        for x, i, d in zip(fr, idx, list(offsets) + ["end"]):
            if g[i, 0] >= 0:
                cv2.circle(x, (int(g[i, 0]), int(g[i, 1])), 6, (255, 0, 0), 2)
            if g[i, 3] >= 0:
                cv2.circle(x, (int(g[i, 3]), int(g[i, 4])), 4, (0, 255, 0), -1)
            cv2.putText(x, f"{r['how']} e{r['env']} t{r['tick']} +{d} r0={r['r0']:.0f} best={r['best']:.0f}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        tiles.append(np.concatenate(fr, 1))
    cv2.imwrite(str(out), np.concatenate(tiles, 0)[..., ::-1])
    return len(tiles)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="name=run_dir")
    p.add_argument("--compare", help="name_a-name_b: episode-bootstrap CI of the hit-rate difference per verb")
    p.add_argument("--look", help="verb: write <run>/look_<verb>.png with hit / timeout / lost goal windows (goal red, feet green)")
    p.add_argument("--split", type=int, help="report envs below and from this index as two arms (name_lo, name_hi)")
    a = p.parse_args()
    if a.look:
        for k, v in (x.split("=") for x in a.runs):
            print(k, look(v, Path(v) / f"look_{a.look}.png", a.look))
        return
    R = {k: rows(v) for k, v in (x.split("=") for x in a.runs)}
    if a.split:
        R = {f"{k}_{h}": [r for r in v if (r["env"] < a.split) == (h == "lo")] for k, v in R.items() for h in ("lo", "hi")}
    out = {k: {"goals": len(v), "funnel": funnel(v)} for k, v in R.items()}
    for k, v in ((k, v) for x in a.runs for k, v in [x.split("=")] if not a.split):
        log = [json.loads(l) for l in open(Path(v) / "log.jsonl")]
        mins = max(r.get("minutes", 0) for r in log)
        ep = [json.loads(l) for l in open(Path(v) / "eval_episodes.jsonl")] if (Path(v) / "eval_episodes.jsonl").exists() else []
        out[k]["minutes"] = mins
        out[k]["course_episodes"] = sum(1 for e in ep if e["course"] >= 0)
        out[k]["course_ticks"] = sum(e["ticks"] - e["course"] for e in ep if e["course"] >= 0)
        out[k]["goals_per_course_min"] = round(len(R[k]) / max(out[k]["course_ticks"] / 600, 1e-9), 2)
    if a.compare:
        x, y = a.compare.split("-")
        out["ci_" + a.compare] = {verb: boot(R[x], R[y], verb) for verb in sorted({r["verb"] for r in R[x]})}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
