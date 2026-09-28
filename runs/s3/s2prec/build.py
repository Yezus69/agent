import json
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "runs/s3/s2prec")
from episodes import assign
from scripts.film import decode
from scripts.spot import project
from terrain import occluded

POST = np.array([260, 768, 1920.0])
ARMS = ("on", "on2", "on_decoy", "on_decoy2")
HF = np.load("runs/s3/s2prec/heightfield.npy")


def wood(f, pu, pv, tv):
    h = pv - tv
    w = max(2, int(round(0.12 * h)))
    x0, x1, y0, y1 = int(max(0, round(pu) - w)), int(min(320, round(pu) + w + 1)), int(max(0, round(tv))), int(min(240, round(pv)))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    R, G, B = f[y0:y1, x0:x1].reshape(-1, 3).astype(int).T
    return float(((R > G) & (G > B) & (R > 50) & (R < 170) & (G < 0.55 * R) & (B < 0.4 * R)).mean())


def label(f, tr, t, pt):
    cam, foc = tr["cam"][t].astype(float), tr["focus"][t].astype(float)
    pu, pv, zc = project(cam, foc, POST)
    tu, tv, _ = project(cam, foc, POST + [0, 150, 0])
    _, tv2, _ = project(cam, foc, POST + [0, 205, 0])
    lvl = int(tr["level"][t])
    in_view = bool(zc > 50 and 0 <= pu < 320 and tv < 240 and pv >= 0)
    geo = False
    if lvl == 9 and zc > 50:
        for hgt in (40, 110, 190):
            P = POST + [0, hgt, 0]
            u, v, zq = project(cam, foc, P)
            if zq > 50 and 0 <= u < 320 and 0 <= v < 240 and not occluded(HF, cam, P):
                geo = True
                break
    wd = wood(f, pu, pv, tv2) if geo else 0.0
    s = pv - tv2
    hasp = bool(np.isfinite(pt[0]))
    inbox = hasp and zc > 50 and abs(pt[0] - pu) <= max(8, 0.35 * s) and tv2 - max(10, 0.5 * s) <= pt[1] <= pv + max(6, 0.2 * s)
    vis0 = bool(in_view and lvl == 9)
    return {"level": lvl, "cam": cam, "focus": foc, "pu": pu, "pv": pv, "tu": tu, "tv": tv, "tv205": tv2, "zc": zc, "in_view": in_view,
            "vis_orig": vis0, "true_orig": bool(vis0 and hasp and abs(pt[0] - pu) < 30 and tv - 30 <= pt[1] <= pv + 20),
            "geo_visible": geo, "wood": wd, "post_visible": bool(geo and wd >= 0.3), "true": bool(geo and inbox)}


def build(out):
    rec, frames = {}, []
    skipped = 0
    for arm in ARMS:
        base = f"runs/d1/e4/{arm}"
        by = {}
        for r, k, _ in assign(base):
            if r["env"] < 8:
                by.setdefault((r["env"], k), []).append(r)
        for (e, k), rs in sorted(by.items()):
            z = np.load(f"{base}/episodes/e{e:02d}_{k:05d}.npz")
            ft, jp, off = z["film_tick"], z["film_jpg"], z["film_off"]
            tr = {q: v for q, v in np.load(f"{base}/eval_trace/e{e:02d}_{k:05d}.npz").items()}
            pos = {int(t): i for i, t in enumerate(ft)}
            for r in rs:
                t = r["tick"]
                if t not in pos or t >= len(tr["x"]):
                    skipped += 1
                    continue
                a = r["answer"] or {}
                pt = np.array(a["point"], float) / 2 if isinstance(a.get("point"), list) and len(a["point"]) == 2 else np.array([np.nan, np.nan])
                f = decode(jp, off, pos[t])
                row = {"arm": arm, "env": e, "ep": k, "tick": t, "secs": r["secs"], "answer": json.dumps(r["answer"]), "point": pt, "x": tr["x"][t], "y": tr["y"][t], "z": tr["z"][t],
                       "dist": float(np.hypot(tr["x"][t] - POST[0], tr["z"][t] - POST[2]))} | label(f, tr, t, pt)
                for q, v in row.items():
                    rec.setdefault(q, []).append(v)
                frames.append(f)
    arr = {q: np.array(v) for q, v in rec.items()}
    arr["frames"] = np.stack(frames).astype(np.uint8)
    np.savez_compressed(out, **arr)
    hp = np.isfinite(arr["point"][:, 0])
    near = (arr["dist"] < 1500) & (arr["y"] > 600)
    print(json.dumps({"n": len(frames), "skipped_no_film_frame": skipped, "points": int(hp.sum()), "true_orig": int(arr["true_orig"].sum()), "true": int(arr["true"].sum()),
                      "vis_orig": int(arr["vis_orig"].sum()), "geo_visible": int(arr["geo_visible"].sum()), "post_visible": int(arr["post_visible"].sum()),
                      "visible_null": int((arr["post_visible"] & ~hp).sum()), "near_visible_null": int((arr["post_visible"] & ~hp & near).sum()),
                      "near_points": int((hp & near).sum()), "near_true": int((arr["true"] & near).sum())}))


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "runs/s3/s2prec/frames.npz")
