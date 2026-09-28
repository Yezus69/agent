import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "runs/s3/climb")
from couch.agent.film import jpegs
from analyze import cells, clusters, ray

D = Path("runs/s3/mountain")
KING = np.array([1636.0, 4242.0, -5567.0])


def az(dx, dz):
    return np.degrees(np.arctan2(dx, -dz))


def wrap(a):
    return (a + 180) % 360 - 180


def q(a):
    a = np.abs(a)
    return {"n": int(len(a)), "p25_50_75_90": np.round(np.percentile(a, [25, 50, 75, 90]), 1).tolist(), "within_30": round(float((a <= 30).mean()), 3), "within_60": round(float((a <= 60).mean()), 3)} if len(a) else None


def sheet(z, sel, m, rng, err, n=32):
    pick = rng.choice(sel, min(n, len(sel)), replace=False) if len(sel) else []
    tiles, meta = [], []
    for j in pick:
        ep, i = str(z["ep"][j]), int(z["i"][j])
        f = np.ascontiguousarray(jpegs(np.load(ep), [i])[0][..., ::-1])
        u, v, h = float(z[f"{m}_u"][j]), float(z[f"{m}_v"][j]), float(z[f"{m}_h"][j])
        cv2.line(f, (int(u), int(v)), (int(u), int(v - h)), (0, 255, 255), 1)
        cv2.circle(f, (int(u), int(v)), 6, (255, 0, 255), 1)
        e = err.get(int(j))
        cv2.putText(f, f"{len(tiles)} p{z[f'{m}_p'][j]:.2f} {Path(ep).stem}:{int(z['tick'][j])} " + ("" if e is None else f"{e:+.0f}d"), (3, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
        tiles.append(f)
        meta.append({"i": len(meta), "ep": ep, "film_i": i, "tick": int(z["tick"][j]), "p": round(float(z[f"{m}_p"][j]), 3), "base": [round(u, 1), round(v, 1)], "angle_err_deg": None if e is None else round(e, 1)})
    while len(tiles) % 8:
        tiles.append(np.zeros((240, 320, 3), np.uint8))
    if tiles:
        cv2.imwrite(str(D / f"fires_{m}.png"), np.concatenate([np.concatenate(tiles[r:r + 8], 1) for r in range(0, len(tiles), 8)], 0))
    json.dump(meta, open(D / f"fires_{m}.json", "w"), indent=0)


if __name__ == "__main__":
    z = dict(np.load(D / "films_d1e4off.npz"))
    thr = float(torch.load(D / "mountain.pt", weights_only=False)["thr"])
    course = z["course"].astype(bool)
    traces = {ep: np.load(ep.replace("/episodes/", "/eval_trace/")) for ep in np.unique(z["ep"])}
    K = [(traces[e], min(int(k), len(traces[e]["x"]) - 1)) for e, k in zip(z["ep"], z["tick"])]
    T = np.array([[t["level"][k], t["x"][k], t["y"][k], t["z"][k]] for t, k in K], float)
    CAM = np.array([t["cam"][k] for t, k in K], float)
    FOC = np.array([t["focus"][k] for t, k in K], float)
    bob = T[:, 0] == 9
    king_az = az(KING[0] - T[:, 1], KING[2] - T[:, 3])
    cam_err = wrap(az(FOC[:, 0] - CAM[:, 0], FOC[:, 2] - CAM[:, 2]) - king_az)
    rep = {"thr": thr, "frames": int(len(course)), "bob_frames": int(bob.sum()), "control_camera_heading_all_bob_frames": q(cam_err[bob])}
    for m in ("mountain", "shuffled"):
        p = z[f"{m}_p"]
        t = thr if m == "mountain" else float(np.quantile(p[course], 1 - (z["mountain_p"][course] >= thr).mean()))
        fire = p >= t
        run = np.zeros(len(p), int)
        for j in range(len(p)):
            run[j] = run[j - 1] + 1 if fire[j] and j and z["ep"][j] == z["ep"][j - 1] else int(fire[j])
        r = {"thr": round(t, 4), "fires": int(fire.sum()), "per_1000_all": round(1000 * fire.mean(), 2), "per_1000_course_reader": round(1000 * fire[course].mean(), 2), "per_1000_not_course": round(1000 * fire[~course].mean(), 2),
             "held_2_film_frames_per_1000": round(1000 * (run >= 2).mean(), 2), "held_3_film_frames_per_1000": round(1000 * (run >= 3).mean(), 2), "episodes_with_fire": int(len(np.unique(z["ep"][fire]))),
             "fires_on_bob": int((fire & bob).sum()), "fires_off_bob": int((fire & ~bob).sum())}
        fb = np.flatnonzero(fire & bob)
        err = {}
        if len(fb):
            C, Dd = [], []
            for j in fb:
                c, d = ray(CAM[j], FOC[j], float(z[f"{m}_u"][j]), float(z[f"{m}_v"][j]))
                C.append(c)
                Dd.append(d)
            C, Dd = np.array(C), np.array(Dd)
            e = wrap(az(Dd[:, 0], Dd[:, 2]) - king_az[fb])
            err = {int(j): float(x) for j, x in zip(fb, e)}
            r |= {"angle_err_base_ray_vs_mario_to_king": q(e), "control_camera_heading_same_frames": q(cam_err[fb]),
                  "ray_pitch_deg_50": round(float(np.median(np.degrees(np.arcsin(Dd[:, 1])))), 1),
                  "mario_y_10_50_90": np.round(np.percentile(T[fb, 2], [10, 50, 90])).tolist(), "mario_cells_1000": cells(T[fb, 1], T[fb, 3]),
                  "dist_mario_to_king_xz_50": int(np.median(np.hypot(KING[0] - T[fb, 1], KING[2] - T[fb, 3])))}
            ok = np.isfinite(C).all(1) & np.isfinite(Dd).all(1)
            r["object_xyz_ray_clusters"] = clusters(C[ok], Dd[ok], np.random.default_rng(0))
            if m == "mountain":
                rep["angle_err_hist_10deg"] = np.histogram(np.abs(e), bins=np.arange(0, 190, 10))[0].tolist()
        rep[m] = r
        if m == "mountain":
            sheet(z, np.flatnonzero(fire), m, np.random.default_rng(1), err)
        print(m, json.dumps(r), flush=True)
    json.dump(rep, open(D / "films_report.json", "w"), indent=1)
