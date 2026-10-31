import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keeps import fisher_greater
from ladder import HIGH, NEAR, SUMMIT
from landings import telemetry

WEST = 3000.0


def regions(pos, level, act):
    x, y = pos[..., 0], pos[..., 1]
    inc = (level == 9) & (act != 0) & (np.abs(pos).sum(-1) > 0)
    near = np.linalg.norm(pos - np.array(SUMMIT), axis=-1) < NEAR
    return {"course": inc, "path": inc & near & (y < HIGH) & (x < WEST), "mount": inc & near & (y >= HIGH), "west": inc & (x < WEST) & ~near,
            "hill": inc & (x >= WEST) & (y > 500)}


def score(segs, D, k0):
    T = len(D["level"])
    lv, pos, act, hp = D["level"], D["pos"], D["action"].astype(np.int64), D["health"].astype(int)
    R = regions(pos, lv, act)
    out = []
    for s in segs:
        i, a, w = s["body"], s["t0"] - 1 - k0, 150
        if a < 1 or a + w >= T:
            continue
        sl = slice(a, a + w)
        y = pos[sl, i, 1]
        died = bool(((hp[a:a + 220, i][:-1] >= 0x100) & (hp[a:a + 220, i][1:] < 0x100) & (act[a + 1:a + 220, i] != 0)).any())
        start = "path" if R["path"][a, i] else "mount" if R["mount"][a, i] else "hill" if R["hill"][a, i] else "west" if R["west"][a, i] else "course" if R["course"][a, i] else "off"
        out.append(s | {"start": start, "dy_max": float(y.max() - y[0]), "dy_end": float(y[-1] - y[0]), "path": bool(R["path"][sl, i].any() and not R["path"][a, i]),
                        "mount": bool(R["mount"][sl, i].any()), "died_tel": died, "y0": float(y[0])})
    return out


def table(rows, key):
    out = {}
    for name in sorted({r[key] for r in rows if r.get(key) is not None}):
        g = [r for r in rows if r[key] == name]
        out[name] = {"n": len(g), "path": int(sum(r["path"] for r in g)), "mount": int(sum(r["mount"] for r in g)), "dy_max": round(float(np.mean([r["dy_max"] for r in g])), 1),
                     "died": round(float(np.mean([r["died_tel"] for r in g])), 3), "y": round(float(np.mean([r["y"] for r in g])), 4)}
    return out


def frames_of(run):
    idx = {}
    for f in sorted((Path(run) / "frames").glob("f*.npz")):
        with np.load(f) as z:
            for k, (t, b) in enumerate(zip(z["tick"].tolist(), z["body"].tolist())):
                idx[(t, b)] = (f, k)
    return idx


def frame(idx, t, b):
    for d in range(10):
        if (t - d, b) in idx:
            f, k = idx[(t - d, b)]
            with np.load(f) as z:
                return cv2.imdecode(z["jpg"][z["off"][k]:z["off"][k + 1]], cv2.IMREAD_COLOR)
    return None


def sheet(run, segs, path, per=8, cols=6):
    idx, tiles = frames_of(run), []
    for s in segs[:per]:
        row = []
        for k in range(cols):
            img = frame(idx, s["t0"] + 20 * k, s["body"])
            img = np.zeros((96, 128, 3), np.uint8) if img is None else cv2.resize(img, (128, 96))
            cv2.putText(img, f"{s['kind'][0]}{s['body']} +{2 * k}s {s.get('family') or ''}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)
            row.append(img)
        tiles.append(np.concatenate(row, 1))
    if tiles:
        cv2.imwrite(str(path), np.concatenate(tiles, 0))


def main():
    ap = argparse.ArgumentParser(description="evaluation only: practice segments scored by telemetry (path start reached, height gained, deaths), practice against control")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--blocks", type=int, default=3)
    a = ap.parse_args()
    run = Path(a.run)
    segs = [json.loads(x) for x in open(run / "practice" / "segments.jsonl")]
    D = telemetry(run)
    k0 = int(sorted((run / "telem").glob("t*.npz"))[0].stem[1:])
    rows = score(segs, D, k0)
    P, C = [r for r in rows if r["kind"] == "practice"], [r for r in rows if r["kind"] == "control"]
    res = {"segments": len(rows), "kind": table(rows, "kind"), "family": table(P, "family"), "start": table(rows, "start")}
    pp, cp = sum(r["path"] for r in P), sum(r["path"] for r in C)
    res["path_practice_vs_control"] = {"practice": [int(pp), len(P)], "control": [int(cp), len(C)], "p_one_sided": fisher_greater(int(pp), len(P), int(cp), len(C)) if P and C else None}
    t0s = sorted(r["t0"] for r in rows)
    if t0s:
        edges = np.linspace(t0s[0], t0s[-1] + 1, a.blocks + 1)
        res["blocks"] = [{"kind": table([r for r in rows if lo <= r["t0"] < hi], "kind")} for lo, hi in zip(edges[:-1], edges[1:])]
    out = Path(a.out or run / "practice")
    json.dump(res, open(out / "report.json", "w"), indent=1)
    best = sorted([r for r in P if r["start"] in ("west", "path")], key=lambda r: -r["dy_max"])
    sheet(run, best, out / "best_practice.jpg")
    sheet(run, sorted([r for r in C if r["start"] in ("west", "path")], key=lambda r: -r["dy_max"]), out / "best_control.jpg")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
