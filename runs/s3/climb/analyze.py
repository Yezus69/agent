import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, ".")
from couch.agent.film import jpegs

D = Path("runs/s3/climb")
M = ("bridge", "fenced_track", "iron_ball")
PLACES = {"spawn": (-6558, 0, 6464), "post": (260, 768, 1920), "chomp_gate": (1456, 768, 446), "elevator": (1612, 300, 4611), "king": (1636, 4242, -5567)}


def ray(cam, foc, x, y, W=320, H=240, fov=45):
    f = foc - cam
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    fl = (H / 2) / np.tan(np.radians(fov / 2))
    d = f + (x - W / 2) / fl * r - (y - H / 2) / fl * u
    return cam, d / np.linalg.norm(d)


def meet(C, Dd):
    A, b = np.zeros((3, 3)), np.zeros(3)
    for c, d in zip(C, Dd):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
    return np.linalg.lstsq(A, b, rcond=None)[0]


def dist(p, C, Dd):
    v = p - C
    t = (v * Dd).sum(1)
    return np.linalg.norm(v - t[:, None] * Dd, axis=1), t


def clusters(C, Dd, rng, tol=300, n=2, tries=400):
    out, left = [], np.arange(len(C))
    for _ in range(n):
        if len(left) < 4:
            break
        best = None
        for _ in range(tries):
            i, j = rng.choice(left, 2, replace=False)
            p = meet(C[[i, j]], Dd[[i, j]])
            e, t = dist(p, C[left], Dd[left])
            k = left[(e < tol) & (t > 0)]
            if best is None or len(k) > len(best[1]):
                best = (p, k)
        p, k = best
        for _ in range(3):
            p = meet(C[k], Dd[k])
            e, t = dist(p, C[left], Dd[left])
            k = left[(e < tol) & (t > 0)]
        out.append({"xyz": np.round(p).astype(int).tolist(), "rays": int(len(k)), "of": int(len(left)), "near": min(PLACES, key=lambda q: np.linalg.norm(np.array(PLACES[q]) - p)), "near_dist": int(min(np.linalg.norm(np.array(v) - p) for v in PLACES.values()))})
        left = np.setdiff1d(left, k)
    return out


def cells(x, z, step=1000, top=6):
    k, c = np.unique(np.stack([np.floor(x / step), np.floor(z / step)], 1).astype(int), axis=0, return_counts=True)
    o = np.argsort(-c)[:top]
    return [[int(k[j, 0] * step), int(k[j, 1] * step), int(c[j])] for j in o]


def sheet(z, sel, m, rng, n=32):
    pick = rng.choice(sel, min(n, len(sel)), replace=False) if len(sel) else []
    tiles, meta = [], []
    for j in pick:
        ep, i = str(z["ep"][j]), int(z["i"][j])
        f = np.ascontiguousarray(jpegs(np.load(ep), [i])[0][..., ::-1])
        u, v, h = float(z[f"{m}_u"][j]), float(z[f"{m}_v"][j]), float(z[f"{m}_h"][j])
        cv2.line(f, (int(u), int(v)), (int(u), int(v - h)), (0, 255, 255), 1)
        cv2.circle(f, (int(u), int(v)), 6, (255, 0, 255), 1)
        cv2.putText(f, f"{len(tiles)} p{z[f'{m}_p'][j]:.2f} {Path(ep).stem}:{int(z['tick'][j])}", (3, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        tiles.append(f)
        meta.append({"i": len(meta), "ep": ep, "film_i": i, "tick": int(z["tick"][j]), "p": round(float(z[f"{m}_p"][j]), 3), "base": [round(u, 1), round(v, 1)]})
    while len(tiles) % 8:
        tiles.append(np.zeros((240, 320, 3), np.uint8))
    if tiles:
        cv2.imwrite(str(D / f"fires_{m}.png"), np.concatenate([np.concatenate(tiles[r:r + 8], 1) for r in range(0, len(tiles), 8)], 0))
    json.dump(meta, open(D / f"fires_{m}.json", "w"), indent=0)


if __name__ == "__main__":
    z = dict(np.load(D / "films_d1e4off.npz"))
    thr = {m: float(torch.load(D / f"{m}.pt", weights_only=False)["thr"]) for m in M}
    course = z["course"].astype(bool)
    traces = {ep: np.load(ep.replace("/episodes/", "/eval_trace/")) for ep in np.unique(z["ep"])}
    T = np.array([[t["level"][min(k, len(t["x"]) - 1)], t["x"][min(k, len(t["x"]) - 1)], t["y"][min(k, len(t["x"]) - 1)], t["z"][min(k, len(t["x"]) - 1)]] for t, k in ((traces[e], int(k)) for e, k in zip(z["ep"], z["tick"]))], float)
    bob = T[:, 0] == 9
    rep = {"frames": int(len(course)), "course_reader": int(course.sum()), "bob_telemetry": int(bob.sum()), "reader_vs_telemetry": {"reader_course_and_bob": int((course & bob).sum()), "reader_course_not_bob": int((course & ~bob).sum()), "bob_not_reader": int((bob & ~course).sum())},
           "agent_where_bob": {"y_quantiles_10_50_90_99": np.round(np.percentile(T[bob, 2], [10, 50, 90, 99])).tolist(), "cells_1000": cells(T[bob, 1], T[bob, 3])}}
    rng = np.random.default_rng(0)
    for m in M:
        p = z[f"{m}_p"]
        fire = p >= thr[m]
        run = np.zeros(len(p), int)
        for j in range(len(p)):
            run[j] = run[j - 1] + 1 if fire[j] and j and z["ep"][j] == z["ep"][j - 1] else int(fire[j])
        held = run >= 2
        f = np.flatnonzero(fire)
        r = {"thr": thr[m], "fires": int(fire.sum()), "per_1000_all": round(1000 * fire.mean(), 2), "per_1000_course_reader": round(1000 * fire[course].mean(), 2), "per_1000_not_course": round(1000 * fire[~course].mean(), 2) if (~course).any() else None,
             "held_2_film_frames_per_1000": round(1000 * held.mean(), 2), "episodes_with_fire": int(len(np.unique(z["ep"][fire]))), "fires_on_bob": int((fire & bob).sum()), "fires_off_bob": int((fire & ~bob).sum())}
        fb = np.flatnonzero(fire & bob)
        if len(fb):
            r["mario_y_quantiles_10_50_90"] = np.round(np.percentile(T[fb, 2], [10, 50, 90])).tolist()
            r["mario_cells_1000"] = cells(T[fb, 1], T[fb, 3])
            C, Dd = [], []
            for j in fb:
                t, k = traces[str(z["ep"][j])], min(int(z["tick"][j]), len(traces[str(z["ep"][j])]["x"]) - 1)
                c, d = ray(t["cam"][k].astype(float), t["focus"][k].astype(float), float(z[f"{m}_u"][j]), float(z[f"{m}_v"][j]))
                C.append(c)
                Dd.append(d)
            C, Dd = np.array(C), np.array(Dd)
            ok = np.isfinite(C).all(1) & np.isfinite(Dd).all(1)
            r["object_xyz_ray_clusters"] = clusters(C[ok], Dd[ok], rng)
        rep[m] = r
        sheet(z, f, m, np.random.default_rng(1))
        print(m, json.dumps(r), flush=True)
    json.dump(rep, open(D / "films_report.json", "w"), indent=1)
