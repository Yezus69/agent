import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.lean import Ledger

GROUNDS, CASTLE, COURSE = 16, 6, 9
SUMMIT = np.array([3702.0, 4193.0, -3956.0])


def chunks(run, name):
    fs = sorted((Path(run) / name).glob("t*.npz"))
    parts = [dict(np.load(f)) for f in fs]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}


def score(run, minutes=None):
    run = Path(run)
    T, S = chunks(run, "telem"), chunks(run, "sensed")
    R = min(len(T["level"]), len(S["lives"])) if S else len(T["level"])
    if minutes:
        R = min(R, int(minutes * 600))
    lv, pos, stars_t = T["level"][:R], T["pos"][:R], T["stars"][:R]
    n = lv.shape[1]
    deaths = {}
    for line in open(run / "events.jsonl") if (run / "events.jsonl").exists() else []:
        e = json.loads(line)
        at = e.get("at", e.get("a", 1) - 1)
        if e.get("kind") == "death" and at < R:
            deaths.setdefault(e["body"], []).append(at)
    led = Ledger(n)
    coins = np.zeros(n)
    coin_ticks = [[] for _ in range(n)]
    for t in range(R if S else 0):
        for i, tick, kind, v, cnt in led.step(t, S["coins"][t], S["stars"][t], S["shown"][t], S["dark"][t]):
            if kind == "coin":
                coins[i] += cnt
                coin_ticks[i].append(tick)
    out = {"run": str(run), "bodies": n, "minutes_per_body": round(R / 600, 2), "body_hours": round(R * n / 36000, 2)}
    first_death = np.array([min(deaths.get(i, [R])) for i in range(n)])
    reach = lambda L: np.array([np.flatnonzero(lv[:, i] == L)[0] if (lv[:, i] == L).any() else R for i in range(n)])
    rc, rb = reach(CASTLE), reach(COURSE)
    out["castle_before_first_death"] = int((rc < first_death).sum())
    out["course_before_first_death"] = int((rb < first_death).sum())
    out["course_any"] = int((rb < R).sum())
    out["seconds_to_course_median"] = float(np.median(rb[rb < R]) / 10) if (rb < R).any() else None
    out["deaths"] = int(sum(len(v) for v in deaths.values()))
    out["deaths_per_body_hour"] = round(out["deaths"] / max(out["body_hours"], 1e-9), 2)
    out["coins"] = int(coins.sum())
    out["coins_per_body_hour"] = round(float(coins.sum()) / max(out["body_hours"], 1e-9), 2)
    out["coins_per_course_hour"] = round(float(coins.sum()) / max(float((lv == COURSE).sum()) / 36000, 1e-9), 2)
    out["coins_max_body"] = int(coins.max())
    out["stars_gained_telemetry"] = int(sum(int(stars_t[:, i].max()) - int(stars_t[0, i]) for i in range(n)))
    inc = lv == COURSE
    y = np.where(inc, pos[..., 1], -1e9)
    out["course_max_height_median"] = float(np.median(y.max(0)[inc.any(0)])) if inc.any() else None
    out["course_bodies_above_1600"] = int((y.max(0) >= 1600).sum())
    d = np.where(inc, np.linalg.norm(pos - SUMMIT, axis=-1), 1e9)
    out["closest_to_summit_median"] = float(np.median(d.min(0)[inc.any(0)])) if inc.any() else None
    out["bodies_within_2000_of_summit"] = int((d.min(0) < 2000).sum())
    cells = set()
    per = []
    for i in range(n):
        g = {(int(lv[t, i]), int(pos[t, i, 0] // 400), int(pos[t, i, 2] // 400)) for t in range(0, R, 5) if lv[t, i] in (GROUNDS, CASTLE, COURSE)}
        per.append(len(g))
        cells |= g
    out["grid400_cells_all"] = len(cells)
    out["grid400_cells_per_body_median"] = float(np.median(per))
    course_cells = {c for c in cells if c[0] == COURSE}
    out["grid400_course_cells_all"] = len(course_cells)
    if S:
        out["place_cells_all"] = int(len(np.unique(S["cell"][:R][S["cell"][:R] >= 0])))
        out["press"] = {b: round(float(S["buttons"][:R, :, j].mean()), 4) for j, b in enumerate(("A", "B", "Z", "CL", "CR"))}
        out["keep"] = round(float(S["keep"][:R].mean()), 4)
    return out


def sheet(run, out, bodies=6, cols=8):
    fs = sorted((Path(run) / "frames").glob("f*.npz"))
    if not fs:
        return
    rows = []
    zs = [np.load(f) for f in fs]
    ticks = np.concatenate([z["tick"] for z in zs])
    uniq = np.unique(ticks)
    pick_t = uniq[np.linspace(0, len(uniq) - 1, cols).round().astype(int)]
    n = int(max(z["body"].max() for z in zs)) + 1
    for i in np.linspace(0, n - 1, bodies).round().astype(int):
        row = []
        for t in pick_t:
            img = np.zeros((192, 256, 3), np.uint8)
            for z in zs:
                m = np.flatnonzero((z["tick"] == t) & (z["body"] == i))
                if len(m):
                    j = int(m[0])
                    img = cv2.imdecode(z["jpg"][z["off"][j]:z["off"][j + 1]], cv2.IMREAD_COLOR)
                    break
            cv2.putText(img, f"b{i} t{int(t) // 10}s", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            row.append(img)
        rows.append(np.concatenate(row, 1))
    cv2.imwrite(str(out), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    ap = argparse.ArgumentParser(description="evaluation of a lean run from telemetry (evaluation only) and the agent's own sensed logs")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--minutes", type=float, default=None)
    ap.add_argument("--sheet", type=int, default=1)
    a = ap.parse_args()
    for r in a.runs:
        s = score(r, a.minutes)
        print(json.dumps(s), flush=True)
        with open(Path(r) / "score.json", "w") as fh:
            json.dump(s, fh, indent=1)
        if a.sheet:
            sheet(r, Path(r) / "sheet.jpg")


if __name__ == "__main__":
    main()
