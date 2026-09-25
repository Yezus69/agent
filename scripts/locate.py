import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

from couch.agent.avatar import Avatar
from couch.agent.film import jpegs
from couch.agent.locate import Locator, dilate, fit
from couch.agent.signals import Eyes


def sim3(A, B):
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


def world_R(cam, foc):
    f = (foc - cam) / np.linalg.norm(foc - cam)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    return np.stack([r, -np.cross(r, f), f], 0)


def tel_yaw(cam, foc):
    f = foc - cam
    return np.degrees(np.arctan2(f[..., 0], f[..., 2]))


def trace(path):
    return np.load(str(path).replace("episodes", "eval_trace"))


def specs(args):
    for a in args:
        if a.endswith(".txt"):
            yield from specs(Path(a).read_text().split())
        else:
            p, _, idx = a.partition("@")
            yield p, [int(i) for i in idx.split(",")] if idx else None


def stats(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return {"n": int(len(v)), "median": round(float(np.median(v)), 1), "p90": round(float(np.percentile(v, 90)), 1), "within300": round(float((v <= 300).mean()), 3)} if len(v) else None


def summary(r, sel):
    if not sel.any():
        return None
    ok, gate = r["inliers"][sel] > 0, r["ok"][sel]
    cam = r["cam_err"][sel]
    return {"n": int(sel.sum()), "pnp_success": round(float(ok.mean()), 3), "gate_accept": round(float(gate.mean()), 3),
            "camera_err_successes": stats(cam[ok]), "camera_err_all_fail_inf": stats(np.where(ok, cam, 1e9)), "camera_err_gated": stats(cam[gate]),
            "gated_wrong_share_gt300": round(float((cam[gate] > 300).mean()), 3) if gate.any() else None,
            "yaw_err_deg_successes": stats(r["yaw_err"][sel][ok]), "shuffled_random_map_camera_err": stats(r["shuffled_err"][sel]),
            "mario_err": stats(r["mario_err"][sel]), "mario_err_horizontal": stats(r["mario_herr"][sel]), "mario_err_feet_found": stats(r["mario_err"][sel & r["found"]]),
            "mario_err_feet_fallback": stats(r["mario_err"][sel & ~r["found"]]), "mario_err_gated": stats(r["mario_err"][sel & r["ok"]]),
            "mario_err_no_pose_median_below_feet": stats(r["mario0_err"][sel]), "mario_err_if_camera_centre": stats(r["cam_as_mario_err"][sel]),
            "feet_found_share": round(float(r["found"][sel].mean()), 3), "mario_point_share": round(float(np.isfinite(r["mario_err"][sel]).mean()), 3)}


def evaluate(loc, avatar, eyes, eps, stride, align, mcam_t, rng):
    s, Rm, t = align
    cols = {k: [] for k in ("ep", "i", "tick", "level", "inliers", "ok", "cam_err", "yaw_err", "est", "true", "foc", "found", "feet", "mario", "mario_true", "mario_err", "mario_herr", "mario0_err", "cam_as_mario_err", "shuffled_err", "map_dist")}
    for path, idx in eps:
        z = np.load(path)
        film = {"film_jpg": z["film_jpg"], "film_off": z["film_off"]}
        tr = trace(path)
        idx = np.asarray(idx if idx is not None else range(0, len(z["film_tick"]), stride))
        for b in range(0, len(idx), 256):
            ii = idx[b:b + 256]
            ims = jpegs(film, ii)
            k = z["film_tick"][ii]
            for c in range(0, len(ii), 32):
                patches = eyes(ims[c:c + 32])[0]
                feet, found = avatar.feet(patches)
                out = loc(patches, dilate(avatar.prob(patches)))
                feet, found = feet.cpu().numpy(), found.cpu().numpy()
                G = loc.mario(out, feet, found)
                G0 = loc.mario(out | {"C": np.full_like(out["C"], np.nan)}, feet, found)
                kk = k[c:c + 32]
                cam, foc = tr["cam"][kk].astype(np.float64), tr["focus"][kk].astype(np.float64)
                mar = np.stack([tr["x"][kk], tr["y"][kk], tr["z"][kk]], 1).astype(np.float64)
                est = s * out["C"] @ Rm.T + t
                fwd = out["R"][:, 2] @ Rm.T
                Gt, G0t = s * G @ Rm.T + t, s * G0 @ Rm.T + t
                cols["ep"] += [str(path)] * len(kk)
                cols["i"] += ii[c:c + 32].tolist()
                cols["tick"] += kk.tolist()
                cols["level"] += tr["level"][kk].tolist()
                cols["inliers"] += out["inliers"].tolist()
                cols["ok"] += out["ok"].tolist()
                cols["cam_err"] += np.linalg.norm(est - cam, axis=1).tolist()
                cols["yaw_err"] += (np.abs((np.degrees(np.arctan2(fwd[:, 0], fwd[:, 2])) - tel_yaw(cam, foc) + 180) % 360 - 180)).tolist()
                cols["est"] += est.tolist()
                cols["true"] += cam.tolist()
                cols["foc"] += foc.tolist()
                cols["mario_true"] += mar.tolist()
                cols["found"] += found.tolist()
                cols["feet"] += feet.tolist()
                cols["mario"] += Gt.tolist()
                cols["mario_err"] += np.linalg.norm(Gt - mar, axis=1).tolist()
                cols["mario_herr"] += np.linalg.norm((Gt - mar)[:, [0, 2]], axis=1).tolist()
                cols["mario0_err"] += np.linalg.norm(G0t - mar, axis=1).tolist()
                cols["cam_as_mario_err"] += np.linalg.norm(est - mar, axis=1).tolist()
                cols["shuffled_err"] += np.linalg.norm(mcam_t[rng.integers(len(mcam_t), size=len(kk))] - cam, axis=1).tolist()
                cols["map_dist"] += np.linalg.norm(cam[:, None] - mcam_t[None], axis=2).min(1).tolist()
        print(json.dumps({"episode": Path(path).name, "frames": len(idx)}), flush=True)
    r = {k: np.array(v) for k, v in cols.items()}
    r["found"] = r["found"].astype(bool)
    r["ok"] = r["ok"].astype(bool)
    return r


def tick_cost(loc, avatar, pool, rng, reps=60):
    out = {}
    for n in (16, 32):
        eyes = Eyes("cuda", (240, 320), batch_size=n)
        for threads in (8, 1):
            lc = Locator(loc.ck, loc.device, threads=threads)
            tt, te = [], []
            for rep in range(reps + 10):
                ims = pool[rng.integers(len(pool), size=n)]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                patches = eyes(ims)[0]
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                feet, found = avatar.feet(patches)
                o = lc(patches, dilate(avatar.prob(patches)))
                lc.mario(o, feet.cpu().numpy(), found.cpu().numpy())
                t2 = time.perf_counter()
                if rep >= 10:
                    tt.append(t2 - t1)
                    te.append(t1 - t0)
            tt, te = np.array(tt) * 1000, np.array(te) * 1000
            out[f"envs{n}_threads{threads}"] = {"locate_ms_median": round(float(np.median(tt)), 2), "locate_ms_p90": round(float(np.percentile(tt, 90)), 2), "locate_ms_max": round(float(tt.max()), 2),
                                               "per_env_ms_median": round(float(np.median(tt)) / n, 2), "eyes_ms_median_already_in_play": round(float(np.median(te)), 2)}
            print(json.dumps({f"envs{n}_threads{threads}": out[f"envs{n}_threads{threads}"]}), flush=True)
    return out


def plot(r, path, gate):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(20, 11))
    n = len(r["ep"])
    cdf = lambda A, v, **k: A.plot(np.sort(np.where(np.isfinite(v), v, 1e9)), np.arange(1, len(v) + 1) / len(v), **k)
    ok = r["inliers"] > 0
    cdf(ax[0, 0], np.where(ok, r["cam_err"], np.nan), color="#1f6fd1", lw=2, label=f"SCR + PnP, all {n} (fail = inf): median of successes {np.nanmedian(r['cam_err']):.0f}")
    cdf(ax[0, 0], np.where(r["ok"], r["cam_err"], np.nan), color="#2a9d3a", lw=1.5, label=f"accepted by gate {gate} ({r['ok'].mean():.0%}), rest = inf")
    cdf(ax[0, 0], r["shuffled_err"], color="#999", ls="--", lw=1, label=f"shuffled: random map camera, median {np.median(r['shuffled_err']):.0f}")
    ax[0, 0].axvline(300, color="k", ls=":", lw=1)
    ax[0, 0].set(xscale="log", xlim=(1, 20000), ylim=(0, 1), xlabel="camera position error after Sim(3) (SM64 units)", ylabel="share of frames", title="Camera position error CDF")
    ax[0, 0].legend(fontsize=8, loc="upper left")
    cdf(ax[0, 1], np.where(ok, r["yaw_err"], np.nan), color="#1f6fd1", lw=2, label=f"yaw about up, median {np.nanmedian(np.where(ok, r['yaw_err'], np.nan)):.2f} deg")
    ax[0, 1].set(xscale="log", xlim=(0.01, 180), ylim=(0, 1), xlabel="camera yaw error (deg; PnP failure = inf)", title="Yaw error CDF")
    ax[0, 1].legend(fontsize=8, loc="upper left")
    for v, lab, col, ls in ((r["mario_err"], "ground point (feet-row ray at same-row depth)", "#c0392b", "-"), (r["mario_err"][r["found"]], "feet detected only", "#8e44ad", "-"),
                            (r["mario_herr"], "horizontal only (x, z)", "#d1731f", "-"), (r["mario0_err"], "no pose: median of points below the feet", "#16a085", "--"),
                            (r["cam_as_mario_err"], "reference: camera centre as Mario", "#999", ":")):
        cdf(ax[0, 2], v, color=col, ls=ls, lw=1.5, label=f"{lab}: median {np.nanmedian(v):.0f}")
    ax[0, 2].axvline(200, color="k", ls=":", lw=1)
    ax[0, 2].set(xscale="log", xlim=(1, 20000), ylim=(0, 1), xlabel="Mario ground point error vs telemetry x,y,z (units)", title="Mario ground point error CDF")
    ax[0, 2].legend(fontsize=8, loc="upper left")
    ax[1, 0].scatter(r["inliers"][ok], r["cam_err"][ok], s=5, c=np.where(r["map_dist"][ok] > 1500, "#555", "#1f6fd1"))
    ax[1, 0].axvline(gate, color="k", ls="--", lw=1)
    ax[1, 0].axhline(300, color="k", ls=":", lw=1)
    ax[1, 0].set(xscale="log", yscale="log", xlabel="PnP inliers", ylabel="camera error", title="Error vs inliers (grey: > 1500 units from any map camera)")
    t, e = r["true"], r["est"]
    far = r["map_dist"] > 1500
    ax[1, 1].scatter(t[~far, 0], t[~far, 2], s=3, c="#bbb", label="true camera")
    for j in np.flatnonzero(ok & ~far):
        ax[1, 1].plot([t[j, 0], e[j, 0]], [t[j, 2], e[j, 2]], color="#d33" if r["cam_err"][j] > 300 else "#1f6fd1", lw=0.6)
    ax[1, 1].set_aspect("equal")
    ax[1, 1].invert_yaxis()
    ax[1, 1].set_title("Top-down x/z: true -> estimated camera (blue <= 300, red > 300)")
    mf = np.isfinite(r["mario_err"]) & ~far
    ax[1, 2].scatter(r["mario"][mf, 0], r["mario"][mf, 2], s=4, c="#c0392b", label="estimated Mario ground point")
    ax[1, 2].set_aspect("equal")
    ax[1, 2].invert_yaxis()
    ax[1, 2].set_title("Top-down x/z: estimated Mario ground points")
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close()


def sheet(r, path, K, n=16):
    import cv2
    j = np.flatnonzero(np.isfinite(r["mario_err"]) & (r["map_dist"] <= 1500))
    j = j[np.argsort(r["mario_err"][j])]
    tiles = []
    for k in j[np.linspace(0, len(j) - 1, n).round().astype(int)] if len(j) else []:
        z = np.load(r["ep"][k])
        im = cv2.resize(np.ascontiguousarray(jpegs(z, [r["i"][k]])[0][..., ::-1]), (640, 480))
        R = world_R(r["true"][k], r["foc"][k])
        for P, col in ((r["mario_true"][k], (0, 220, 0)), (r["mario"][k], (0, 0, 255))):
            x = R @ (P - r["true"][k])
            if x[2] > 0:
                cv2.circle(im, (int(2 * (K[0, 0] * x[0] / x[2] + K[0, 2])), int(2 * (K[1, 1] * x[1] / x[2] + K[1, 2]))), 7, col, 2)
        cv2.drawMarker(im, (int(2 * r["feet"][k][0]), int(2 * r["feet"][k][1])), (0, 255, 255) if r["found"][k] else (128, 128, 128), cv2.MARKER_CROSS, 16, 2)
        for y, t in ((20, f"{Path(r['ep'][k]).stem} f{r['i'][k]}  inliers {r['inliers'][k]}  cam err {r['cam_err'][k]:.0f}  yaw err {r['yaw_err'][k]:.1f}"),
                     (44, f"Mario ground point err {r['mario_err'][k]:.0f} (horizontal {r['mario_herr'][k]:.0f})")):
            cv2.putText(im, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    if tiles:
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
        cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save")
    ap.add_argument("--load")
    ap.add_argument("--steps", type=int, default=9000)
    ap.add_argument("--skip")
    ap.add_argument("--avatar", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("episodes", nargs="+")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = torch.load(a.map, weights_only=False)
    avatar = Avatar(a.avatar, "cuda")
    skip = None
    if a.skip:
        skip = np.load(a.skip)
        skip = np.kron(skip, np.ones((16, 16), bool)) if skip.shape == (15, 20) else skip
    torch.manual_seed(0)
    loc = Locator.load(a.load) if a.load else fit(m, a.steps, skip=skip, avatar=avatar, log=lambda r: print(json.dumps(r), flush=True))
    if a.save:
        loc.save(a.save)
    tel = np.stack([trace(p)["cam"][k] for p, k in m["keys"]]).astype(np.float64)
    align = sim3(np.asarray(m["C"], np.float64), tel)
    mcam_t = align[0] * np.asarray(m["C"]) @ align[1].T + align[2]
    rng = np.random.default_rng(0)
    eyes = Eyes("cuda", (240, 320), batch_size=32)
    r = evaluate(loc, avatar, eyes, list(specs(a.episodes)), a.stride, align, tel, rng)
    np.savez(out / "rows.npz", **r)
    far, near = r["map_dist"] > 1500, r["map_dist"] <= 500
    res = {"map": a.map, "map_label": m.get("label", ""), "map_frames": len(m["keys"]), "locator": a.save or a.load, "train_steps": loc.ck["log"][-1]["step"] + 1, "train_sec": loc.ck["log"][-1]["sec"],
           "train_log": loc.ck["log"], "feet0_fallback_px": np.round(loc.feet0, 1).tolist(), "gate": loc.gate,
           "sim3": {"scale": float(align[0]), "map_camera_residual": stats(np.linalg.norm(mcam_t - tel, axis=1))},
           "episodes": sorted(set(Path(e).name for e in r["ep"])), "all": summary(r, np.ones(len(r["ep"]), bool)), "near_map_le500": summary(r, near), "off_map_gt1500": summary(r, far)}
    if a.time:
        p, i = next(specs(a.episodes))
        pool = torch.from_numpy(jpegs(np.load(p), (i or list(range(64)))[:64])).cuda()
        res["tick_cost"] = tick_cost(loc, avatar, pool, rng)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    plot(r, out / "errors.png", loc.gate)
    sheet(r, out / "sheet.png", loc.K)
    print(json.dumps({k: res[k] for k in ("sim3", "all", "near_map_le500", "off_map_gt1500")} | {"tick_cost": res.get("tick_cost")}, indent=1))
