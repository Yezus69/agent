import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.film import jpegs
from couch.agent.label import pair, verify

CACHE = Path("runs/s3/cache")
FIRST = "In A Mario jumps; B is 1.5 s later. Did Mario land ON TOP of something raised (a post, box, ledge, platform, step) so that in B he stands higher than where he jumped from in A? Answer yes, no or unsure."
SECOND = "Compare A and B. In B, is Mario standing on top of an object or ledge that is higher than the ground he jumped from in A? Answer yes, no or unsure."
CAPS = ("A: Mario jumps", "B: 1.5 s later")
DELAY = 15


def held():
    return sorted(f for f in CACHE.glob("b*_*.npz") if f.name[:2] in ("b8", "b9") or (f.name[:2] in ("b3", "b4", "b5", "b6", "b7") and re.search(r"_e2[0-3]_", f.name)))


def landings(f):
    run, stem = f.stem.split("_", 1)
    e, tr = np.load(f), np.load(Path("runs/s3") / run / "eval_trace" / f"{stem}.npz")
    pad, feet = e["pad"], e["feet"]
    x, y, z, hp, lv = tr["x"], tr["y"], tr["z"], tr["health"], tr["level"]
    n, seen, ground = len(pad), feet[:, 2] >= 0.5, (tr["action"] & 0x800) == 0
    A = (pad[:, 1] > 0) & ~np.concatenate([[False], pad[:-1, 1] > 0])
    rows = []
    for t in np.flatnonzero(A & seen):
        if lv[t] != 9 or t + 32 >= n:
            continue
        g = np.flatnonzero(ground[t + 3:t + 30])
        if not len(g):
            continue
        l = t + 3 + int(g[0])
        if not (seen[l] and ground[l + 3] and hp[l + 3] == hp[t] and abs(y[l + 3] - y[l]) < 10):
            continue
        rise, dist = float(y[l] - y[t]), float(np.hypot(x[l] - x[t], z[l] - z[t]))
        kind = "raised" if rise >= 80 and rise >= 0.5 * dist else "flat" if abs(rise) < 10 else None
        if kind:
            rows.append({"file": f.name, "t": int(t), "l": int(l), "rise": round(rise, 1), "dist": round(dist, 1), "truth": kind, "ground15": bool(ground[t + DELAY])})
    return rows


def draw(rows, n, rng):
    films = sorted({r["file"] for r in rows})
    order = rng.permutation(len(rows))
    rank, seen = np.zeros(len(rows)), {}
    for i in order:
        rank[i] = seen.get(rows[i]["file"], 0)
        seen[rows[i]["file"]] = rank[i] + 1
    pick = sorted(order, key=lambda i: rank[i])[:n]
    return [rows[i] for i in pick], len(films)


def image(r):
    run, stem = r["file"][:-4].split("_", 1)
    feet = np.load(CACHE / r["file"])["feet"]
    fr = jpegs(np.load(Path("runs/s3") / run / "episodes" / f"{stem}.npz"), [r["t"], r["t"] + DELAY])
    return pair(fr, [feet[i, :2] if feet[i, 2] >= 0.5 else None for i in (r["t"], r["t"] + DELAY)], CAPS)


def rates(rows, f):
    c = {k: 0 for k in ("tp", "fp", "fn", "tn", "dropped")}
    for r in rows:
        p = f(r["answers"])
        c["dropped" if p is None else ("tp" if p else "fn") if r["truth"] == "raised" else ("fp" if p else "tn")] += 1
    raised = sum(r["truth"] == "raised" for r in rows)
    return c | {"precision": c["tp"] / max(1, c["tp"] + c["fp"]), "recall": c["tp"] / max(1, c["tp"] + c["fn"]), "recall_all_raised": c["tp"] / max(1, raised)}


def two(a):
    return None if None in a or "unsure" in a else a == ["yes", "yes"]


def one(a):
    return None if a[0] in (None, "unsure") else a[0] == "yes"


def sheet(rows, imgs, path):
    wrong = sorted([r for r in rows if two(r["answers"]) is not None and two(r["answers"]) != (r["truth"] == "raised")], key=lambda r: r["truth"] == "raised")[:12]
    right = [r for r in rows if two(r["answers"]) is not None and two(r["answers"]) == (r["truth"] == "raised")][:6]
    tiles = []
    for r in wrong + right:
        im = cv2.resize(imgs[(r["file"], r["t"])], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        bar = np.zeros((22, im.shape[1], 3), np.uint8)
        txt = f"{'WRONG' if r in wrong else 'right'} truth={r['truth']} rise={r['rise']:.0f} g15={int(r['ground15'])} luna={'/'.join(map(str, r['answers']))} {r['file'][:-4]} t={r['t']}"
        cv2.putText(bar, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 80, 80) if r in wrong else (120, 255, 120), 1, cv2.LINE_AA)
        tiles.append(np.concatenate([bar, im]))
    tiles += [np.zeros_like(tiles[0])] * (len(tiles) % 2)
    grid = np.concatenate([np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles), 2)])
    cv2.imwrite(str(path), grid[..., ::-1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/e1/land")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--max-calls", type=int, default=400)
    p.add_argument("--max-rise", type=float, default=5.0)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--sheet", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.sheet:
        rows = json.loads((out / "pilot.json").read_text())["rows"]
        return sheet(rows, {(r["file"], r["t"]): image(r) for r in rows}, out / "look.png")
    allrows = [r for f in held() for r in landings(f)]
    rng = np.random.default_rng(0)
    raised, fr = draw([r for r in allrows if r["truth"] == "raised"], a.n, rng)
    flat, ff = draw([r for r in allrows if r["truth"] == "flat"], a.n, rng)
    rows = raised + flat
    pool = {"raised": len(raised), "flat": len(flat), "raised_all": sum(r["truth"] == "raised" for r in allrows), "flat_all": sum(r["truth"] == "flat" for r in allrows), "raised_films": fr, "flat_films": ff,
            "picked_films": len({r["file"] for r in rows}), "ground15_raised": sum(r["ground15"] for r in raised), "ground15_flat": sum(r["ground15"] for r in flat)}
    print(json.dumps(pool), flush=True)
    imgs = {(r["file"], r["t"]): image(r) for r in rows}
    if a.dry:
        for i, r in enumerate(rows[:: len(rows) // 6]):
            cv2.imwrite(str(out / f"dry{i}.png"), imgs[(r["file"], r["t"])][..., ::-1])
        return
    from couch.agent.s2 import S2
    s2 = S2(log=str(out / "s2.jsonl"))
    before, stop, t0 = s2.weekly, [None], time.time()

    def job(r):
        if stop[0] or s2.count >= a.max_calls - 1:
            r["answers"] = [None]
            return
        r["answers"] = verify(s2, imgs[(r["file"], r["t"])], FIRST, SECOND, key=f"{r['file']}:{r['t']}")
        if s2.count % 30 < 2 and before is not None and (s2.meter() or before) - before > a.max_rise:
            stop[0] = f"meter {s2.weekly} rose > {a.max_rise} from {before}"

    try:
        with ThreadPoolExecutor(12) as ex:
            list(ex.map(job, rows))
        after = s2.meter()
    finally:
        s2.close()
    st = s2.stats()
    conf = {t: {k: sum(r["truth"] == t and "/".join(map(str, r["answers"])) == k for r in rows) for k in sorted({"/".join(map(str, r["answers"])) for r in rows})} for t in ("raised", "flat")}
    res = {"pool": pool, "calls": s2.count, "fails": s2.fails, "latency_p50": st["s2_p50"], "latency_p90": st["s2_p90"], "meter_before": before, "meter_after": after, "stopped": stop[0], "minutes": round((time.time() - t0) / 60, 1),
           "two_yes": rates(rows, two), "first_yes": rates(rows, one), "answers_by_truth": conf}
    tw = res["two_yes"]
    res["rule"] = {"precision>=0.85": tw["precision"] >= 0.85, "recall>=0.40": tw["recall"] >= 0.40, "met": tw["precision"] >= 0.85 and tw["recall"] >= 0.40, "met_counting_dropped_as_missed": tw["precision"] >= 0.85 and tw["recall_all_raised"] >= 0.40}
    res["rows"] = rows
    (out / "pilot.json").write_text(json.dumps(res, indent=1))
    sheet(rows, imgs, out / "look.png")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
