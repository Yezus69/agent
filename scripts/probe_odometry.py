"""Sealed odometry probe: does path integration from pixels and presses track the avatar?

Input: a recording from scripts/record_stream.py with full-resolution grey frames (``gray``) and sealed x/y/z per
row. The probe runs agent.odometry.Odometry over the stream exactly as the life loop would (frame t, the action
executed from frame t-1, the cut flags), caches every raw flow measurement, and compares - with telemetry the
agent never sees - several ways of reading the flow:

  1. HEADING: per-decision yaw from (far band by phase correlation | far band corners | all corners) against
     the camera yaw recovered from telemetry (probe_steering's method: on rows where babble held one stick for
     3 decisions and Mario moved, yaw = angle(displacement) - stick angle; interpolated). Reported: correlation
     of the per-decision changes, the regression scale (the focal length the flow implies vs the assumption),
     and the heading drift over 50 / 200 decisions.
  2. SPEED: pixel speed candidates (ground residual magnitude | raw ground magnitude | vertical shift |
     expansion) against the true displacement per decision, and the land/water separation (the moat lies
     below y = -100 in the first scene): AUC on held-stick rows.
  3. POSITION: the integrated track (chosen yaw and speed, direction from the stick) against the true xz
     track per continuous segment, after aligning the segment's arbitrary frame by one similarity (rotation,
     scale, and a reflection if the conventions are mirrored): the cosine between odometric and true
     displacements over 10 / 20 / 50-decision windows and the end-point error as a share of path length.

Usage: python scripts/probe_odometry.py runs/agent/rec2 [--hfov 96] [--max-steps N] [--track out.png] [--recompute]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent.actions import N64_ACTIONS  # noqa: E402
from agent.odometry import MEAS, Odometry  # noqa: E402
from agent.replay import FLAG_BLACK, FLAG_CUT  # noqa: E402

M = {k: i for i, k in enumerate(MEAS)}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def wrap(a: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * a))


def run_odometry(z, hfov: float, max_steps: int | None, cache: Path | None) -> dict:
    gray = z["gray"]
    action = z["action"].astype(np.int64)
    flags = z["flags"]
    N = int(z["n_inst"])
    S = int(z["steps"]) if max_steps is None else min(int(z["steps"]), max_steps)
    H, W = gray.shape[1:]
    axis = int(z["axis_head"])
    if cache is not None and cache.exists():
        c = np.load(cache)
        if int(c["S"]) == S and float(c["hfov"]) == hfov:
            log(f"measurements from cache {cache}")
            return {k: c[k] for k in c.files}
    heads = N64_ACTIONS.heads
    cam_head = next((k for k, h in enumerate(heads) if h.kind != "axis" and h.size > 2), None)
    odo = Odometry(N, (H, W), N64_ACTIONS.axis_vectors(), axis=axis, hfov_deg=hfov, camera_head=cam_head)
    out = {k: np.zeros((S, N)) for k in ("x", "z", "psi", "dyaw", "speed", "quality", "conf")}
    out["lost"] = np.zeros((S, N), dtype=bool)
    out["broken"] = np.zeros((S, N), dtype=bool)
    out["meas"] = np.zeros((S, N, len(MEAS)), dtype=np.float32)
    t0 = time.time()
    for s in range(S):
        rows = slice(s * N, (s + 1) * N)
        fl = flags[rows]
        broken = (fl & (FLAG_CUT | FLAG_BLACK)) > 0
        for i in range(N):
            if broken[i]:
                odo.new_frame(i)
        acts = action[(s - 1) * N:s * N] if s > 0 else np.zeros((N, action.shape[1]), dtype=np.int64)
        r = odo.update(gray[rows], acts, broken=broken)
        out["x"][s], out["z"][s], out["psi"][s] = odo.x, odo.z, odo.psi
        out["dyaw"][s], out["speed"][s], out["quality"][s], out["lost"][s] = r.dyaw, r.speed, r.quality, r.lost
        out["conf"][s] = odo.confidence
        out["broken"][s] = broken
        out["meas"][s] = r.meas
        if s % 2000 == 0 and s:
            log(f"odometry: {s}/{S} steps, {(time.time() - t0) / (s * N) * 1000:.2f} ms per decision")
    out["ms_per_decision"] = (time.time() - t0) / max(1, S * N) * 1000
    out["S"], out["N"], out["f"], out["hfov"] = S, N, odo.f, hfov
    out["speed_ref"] = odo.speed_ref
    log(f"odometry ran at {out['ms_per_decision']:.2f} ms per decision; {odo.summary()}")
    if cache is not None:
        np.savez(cache, **out)
    return out


def sealed_yaw(z, S: int) -> tuple[np.ndarray, int]:
    """Camera yaw per (step, inst) from telemetry: held stick + displacement (probe_steering's method), NaN
    where unknown; and the sign convention that best predicts babble's own motion on turn rows."""
    from agent.actions import STICK_TABLE
    N = int(z["n_inst"])
    action = z["action"].astype(np.int64)
    pos = z["pos"].astype(np.float64)
    level = z["level"]
    dead = z["dead"]
    axis = int(z["axis_head"])
    flags = z["flags"]
    dirs = np.array([(0.0, 0.0)] + [(sx, sy) for sx, sy in STICK_TABLE[1:]], dtype=np.float64)
    ang = np.arctan2(dirs[:, 1], dirs[:, 0])
    stick = action[:S * N, axis].reshape(S, N)
    p = pos[:S * N].reshape(S, N, 3)
    play = ((level >= 4) & ~dead)[:S * N].reshape(S, N)
    cut = ((flags & FLAG_CUT) > 0)[:S * N].reshape(S, N)
    best = None
    for sign in (1, -1):
        yaw = np.full((S, N), np.nan)
        for i in range(N):
            for s in range(1, S - 2):
                v = stick[s, i]
                if v == 0 or stick[s - 1, i] != v or stick[s + 1, i] != v:
                    continue
                if not (play[s, i] and play[s + 2, i]) or cut[s:s + 3, i].any():
                    continue
                d = p[s + 2, i] - p[s, i]
                if np.hypot(d[0], d[2]) < 60.0 or abs(d[1]) > 150:
                    continue
                yaw[s, i] = np.arctan2(d[2], d[0]) - sign * ang[v]
        score, n = 0.0, 0
        full = np.full((S, N), np.nan)
        for i in range(N):
            idx = np.flatnonzero(~np.isnan(yaw[:, i]))
            if idx.size < 4:
                continue
            c = np.interp(np.arange(S), idx, np.cos(yaw[idx, i]))
            sn = np.interp(np.arange(S), idx, np.sin(yaw[idx, i]))
            full[:, i] = np.arctan2(sn, c)
            near = np.zeros(S, dtype=bool)
            for j in idx:
                near[max(0, j - 15):j + 16] = True
            for s in range(1, S - 3):
                v = stick[s, i]
                if v == 0 or stick[s - 1, i] == v or not near[s] or cut[s:s + 4, i].any() or not play[s, i]:
                    continue
                d = p[s + 3, i] - p[s, i]
                nn = np.hypot(d[0], d[2])
                if nn < 60.0:
                    continue
                a = full[s, i] + sign * ang[v]
                score += (np.cos(a) * d[0] + np.sin(a) * d[2]) / nn
                n += 1
        sc = score / max(1, n)
        log(f"sealed yaw: sign {sign:+d}: turn-row oracle cosine {sc:.3f} over {n} rows, {int((~np.isnan(yaw)).sum())} samples")
        if best is None or sc > best[0]:
            best = (sc, yaw, sign)
    return best[1], best[2]


def segments(z, S: int) -> np.ndarray:
    """Segment id per (step, inst): a cut or a black frame starts a new one (as the life loop and the odometry do)."""
    N = int(z["n_inst"])
    flags = z["flags"][:S * N].reshape(S, N)
    seg = np.zeros((S, N), dtype=np.int64)
    cur = np.arange(N)
    nxt = N
    for s in range(S):
        for i in range(N):
            if flags[s, i] & (FLAG_CUT | FLAG_BLACK):
                cur[i] = nxt
                nxt += 1
            seg[s, i] = cur[i]
    return seg


def integrate(yaw_px: np.ndarray, speed: np.ndarray, valid: np.ndarray, stick: np.ndarray, broken: np.ndarray,
              f: float, axis_dir: np.ndarray, axis_mag: np.ndarray, lag: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-run the integration in numpy for a variant: yaw shift (px) and speed (fraction) per (step, inst),
    ``valid`` where the decision was measured; direction from the stick executed into the row."""
    S, N = yaw_px.shape
    x = np.zeros((S, N))
    zz = np.zeros((S, N))
    psi = np.zeros((S, N))
    facing = np.tile(np.array([0.0, 1.0]), (N, 1))
    for s in range(1, S):
        for i in range(N):
            if broken[s, i]:
                x[s, i] = zz[s, i] = psi[s, i] = 0.0
                continue
            ps = psi[s - 1, i]
            if valid[s, i]:
                ps = np.angle(np.exp(1j * (ps + yaw_px[s, i] / f)))
            psi[s, i] = ps
            v = stick[s - 1, i]
            if v != 0 and axis_mag[v] > 0:
                fc = facing[i] + lag * (axis_dir[v] - facing[i])
                n = np.linalg.norm(fc)
                facing[i] = fc / n if n > 1e-6 else axis_dir[v]
            sp = speed[s, i] if valid[s, i] else 0.0
            r, fwd = facing[i]
            cs, sn = np.cos(ps), np.sin(ps)
            x[s, i] = x[s - 1, i] + sp * (fwd * cs + r * sn)
            zz[s, i] = zz[s - 1, i] + sp * (fwd * sn - r * cs)
    return x, zz, psi


def score_positions(x: np.ndarray, zz: np.ndarray, pos: np.ndarray, level: np.ndarray, seg: np.ndarray,
                    wins=(10, 20, 50)) -> tuple[dict, list, dict]:
    S, N = x.shape
    results = {w: [] for w in wins}
    endpoint = []
    tracks = {}
    for i in range(N):
        for sid in np.unique(seg[:, i]):
            idx = np.flatnonzero(seg[:, i] == sid)
            if len(idx) < 60 or (level[idx, i] >= 4).mean() < 0.9:
                continue
            ox, oz = x[idx, i], zz[idx, i]
            tx, tz = pos[idx, i, 0], pos[idx, i, 2]
            do = np.stack([np.diff(ox), np.diff(oz)], 1)
            dt = np.stack([np.diff(tx), np.diff(tz)], 1)
            zt = dt[:, 0] + 1j * dt[:, 1]
            best = None
            for refl in (False, True):
                zo = do[:, 0] + (-1j if refl else 1j) * do[:, 1]
                den = (np.abs(zo) ** 2).sum()
                if den < 1e-6:
                    continue
                c = (np.conj(zo) * zt).sum() / den
                fit = float(np.abs(c * zo - zt).sum())
                if best is None or fit < best[0]:
                    best = (fit, c, zo, refl)
            if best is None:
                continue
            _, c, zo, refl = best
            ax, az = np.real(c * zo), np.imag(c * zo)
            aligned = np.stack([np.concatenate([[tx[0]], tx[0] + np.cumsum(ax)]),
                                np.concatenate([[tz[0]], tz[0] + np.cumsum(az)])], 1)
            tracks[(i, int(sid))] = (aligned, np.stack([tx, tz], 1), float(np.abs(c)), refl)
            for w in wins:
                for s in range(0, len(idx) - w, max(1, w // 4)):
                    d_o = aligned[s + w] - aligned[s]
                    d_t = np.array([tx[s + w] - tx[s], tz[s + w] - tz[s]])
                    n_o, n_t = np.linalg.norm(d_o), np.linalg.norm(d_t)
                    if n_t < 40.0:
                        continue
                    results[w].append((float(d_o @ d_t / max(1e-6, n_o * n_t)), float(n_o / n_t)))
            path = float(np.linalg.norm(dt, axis=1).sum())
            if path > 500:
                endpoint.append(float(np.linalg.norm(aligned[-1] - np.array([tx[-1], tz[-1]])) / path))
    return results, endpoint, tracks


def report_positions(name: str, results: dict, endpoint: list, tracks: dict) -> None:
    parts = []
    for w, rs in results.items():
        if rs:
            cos = np.array([r[0] for r in rs])
            parts.append(f"w{w}: cos {cos.mean():.3f} (>0.7: {(cos > 0.7).mean():.2f}, n {len(rs)})")
    refl = np.mean([t[3] for t in tracks.values()]) if tracks else 0.0
    scales = [t[2] for t in tracks.values()]
    ep = f"end-point err/path median {np.median(endpoint):.3f}" if endpoint else ""
    sc = f"unit {np.median(scales):.1f} u/dec (IQR {np.percentile(scales, 25):.1f}-{np.percentile(scales, 75):.1f})" if scales else ""
    print(f"POSITION [{name}] " + "; ".join(parts) + f"; {ep}; {sc}; mirrored {refl:.2f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--hfov", type=float, default=96.0, help="horizontal FOV assumed (SM64 port at 240x90: ~96)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--track", default=None, help="write a PNG of the longest segment: odometric vs true track")
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    run = Path(args.run)
    z = np.load(run / "stream.npz")
    if "gray" not in z.files:
        print("this recording has no grey frames; re-record with the current scripts/record_stream.py")
        return 1
    N = int(z["n_inst"])
    cache = run / f"odometry_meas_hfov{int(args.hfov)}.npz"
    if args.recompute and cache.exists():
        cache.unlink()
    odo = run_odometry(z, args.hfov, args.max_steps, cache)
    S, f = int(odo["S"]), float(odo["f"])
    pos = z["pos"][:S * N].astype(np.float64).reshape(S, N, 3)
    level = z["level"][:S * N].reshape(S, N)
    action = z["action"][:S * N].astype(np.int64).reshape(S, N, -1)
    axis = int(z["axis_head"])
    stick = action[:, :, axis]
    seg = segments(z, S)
    meas = odo["meas"]
    broken = odo["broken"]
    yaw_true, sign = sealed_yaw(z, S)
    ok = ~np.isnan(yaw_true)
    same = np.zeros((S, N), dtype=bool)
    same[1:] = seg[1:] == seg[:-1]

    # ---- 1. heading variants ---------------------------------------------------------------------------------
    d_true = np.zeros((S, N))
    d_true[1:] = wrap(yaw_true[1:] - yaw_true[:-1])
    variants = {
        "far phase": (meas[..., M["far_dx"]], meas[..., M["far_resp"]] >= Odometry.FAR_RESP),
        "far corners": (meas[..., M["far_lk_a"]], meas[..., M["far_lk_n"]] >= 6),
        "all corners": (meas[..., M["glob_a"]], meas[..., M["glob_n"]] >= 8),
    }
    dt3 = np.zeros((S, N))
    m3_base = np.zeros((S, N), dtype=bool)
    for s in range(3, S):
        m3_base[s] = ok[s] & ok[s - 3] & (seg[s] == seg[s - 3])
        dt3[s] = wrap(yaw_true[s] - yaw_true[s - 3])
    m3_base &= np.abs(dt3) < 1.5
    print(f"assumed hfov {args.hfov:.0f} deg -> focal {f:.1f} px; sealed yaw sign {sign:+d}")
    ksign, kscale = 1, 1.0
    for name, (px, valid) in variants.items():
        df3 = np.zeros((S, N))
        m3 = m3_base.copy()
        for s in range(3, S):
            m3[s] &= valid[s - 2:s + 1].all(axis=0)
            df3[s] = px[s - 2:s + 1].sum(axis=0) / f
        if m3.sum() < 50:
            print(f"HEADING [{name}]: too few rows ({int(m3.sum())})")
            continue
        x_, y_ = df3[m3], dt3[m3]
        r = float(np.corrcoef(x_, y_)[0, 1])
        sg = 1 if r >= 0 else -1
        k = float((x_ * sg * y_).sum() / max(1e-9, (x_ * x_).sum()))
        big = np.abs(y_) > np.deg2rad(15)
        r_big = float(np.corrcoef(x_[big], y_[big])[0, 1]) if big.sum() > 30 else float("nan")
        k_big = float((x_[big] * sg * y_[big]).sum() / max(1e-9, (x_[big] ** 2).sum())) if big.sum() > 30 else float("nan")
        print(f"HEADING [{name}] over 3 decisions: n {int(m3.sum())} (valid {valid.mean():.2f}), corr {abs(r):.3f} (sign {sg:+d}), "
              f"scale true/flow {k:.2f} -> implied focal {f / k:.0f} px; on swings > 15 deg: n {int(big.sum())} corr {r_big:.3f} scale {k_big:.2f}; "
              f"|true| {np.degrees(np.abs(y_).mean()):.1f} deg, |flow| {np.degrees(np.abs(x_).mean()):.1f} deg")
        if name == "far phase":
            ksign, kscale = sg, k
        # drift over windows (this variant, fitted scale)
        for win in (50, 200):
            errs = []
            for i in range(N):
                for s in range(win, S, win // 2):
                    if not (ok[s, i] and ok[s - win, i]) or seg[s, i] != seg[s - win, i] or not valid[s - win + 1:s + 1, i].all():
                        continue
                    errs.append(abs(wrap(sg * k * px[s - win + 1:s + 1, i].sum() / f - wrap(yaw_true[s, i] - yaw_true[s - win, i]))))
            if errs:
                print(f"    drift over {win}: n {len(errs)}, median |err| {np.degrees(np.median(errs)):.1f} deg, share < 30 deg {np.mean(np.array(errs) < np.deg2rad(30)):.2f}")

    # ---- 2. speed variants -------------------------------------------------------------------------------------
    disp = np.zeros((S, N))
    disp[1:] = np.linalg.norm(pos[1:, :, [0, 2]] - pos[:-1, :, [0, 2]], axis=-1)
    held = np.zeros((S, N), dtype=bool)
    held[1:] = (stick[:-1] > 0) & same[1:] & (level[1:] >= 4) & ~broken[1:]
    gnd_ok = meas[..., M["gnd_n"]] >= Odometry.MIN_PTS
    water = (level == 16) & (pos[:, :, 1] < -100.0)
    fullstick = held & (stick % 3 == 0) & (stick > 0) & (level == 16)
    speed_variants = {
        "ground residual": meas[..., M["gnd_mag"]],
        "ground raw": meas[..., M["gnd_mag_raw"]],
        "vertical shift": np.abs(meas[..., M["gnd_v"]]),
        "expansion": np.abs(meas[..., M["gnd_exp"]]) * f,
        "shift+expansion": np.hypot(np.hypot(meas[..., M["gnd_u"]], meas[..., M["gnd_v"]]), np.abs(meas[..., M["gnd_exp"]]) * f * 0.5),
    }
    print(f"SPEED: ground corners found on {gnd_ok[held].mean():.2f} of held-stick rows; true disp mean {disp[held].mean():.1f} u/dec "
          f"(water {disp[held & water].mean():.1f}, land {disp[held & ~water & (level == 16)].mean():.1f})")
    best_speed = None
    for name, sp in speed_variants.items():
        mm = held & gnd_ok & (disp < 200)
        r = float(np.corrcoef(sp[mm], disp[mm])[0, 1])
        slope = float((sp[mm] * disp[mm]).sum() / max(1e-9, (sp[mm] ** 2).sum()))
        a, b = sp[fullstick & gnd_ok & water], sp[fullstick & gnd_ok & ~water]
        auc = float("nan")
        if len(a) > 50 and len(b) > 50:
            order = np.argsort(np.concatenate([a, b]))
            ranks = np.empty(len(order))
            ranks[order] = np.arange(1, len(order) + 1)
            auc = (ranks[len(a):].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b))
        still = sp[held & gnd_ok & (disp < 3)].mean()
        run_ = sp[held & gnd_ok & (disp > 25)].mean()
        idle_water = sp[gnd_ok & water & (disp < 3)].mean() if (gnd_ok & water & (disp < 3)).sum() > 20 else float("nan")
        print(f"SPEED [{name}]: corr {r:.3f} with true disp (n {int(mm.sum())}); px when still {still:.2f} / running {run_:.2f}; "
              f"idle in water {idle_water:.2f}; land vs water AUC {auc:.3f} (land {b.mean():.2f} px n {len(b)}, water {a.mean():.2f} px n {len(a)})")
        if best_speed is None or r > best_speed[0]:
            best_speed = (r, name)
    print(f"neutral-stick rows that moved > 20 units: {((stick == 0) & (disp > 20) & same).sum() / max(1, (same & (level >= 4)).sum()):.3f} of rows")

    # ---- 3. position: integrate the chosen variants ------------------------------------------------------------
    axis_dir = N64_ACTIONS.axis_vectors()
    mag = np.linalg.norm(axis_dir, axis=1)
    axis_dir = np.where(mag[:, None] > 1e-6, axis_dir / np.maximum(mag, 1e-6)[:, None], 0.0)
    axis_mag = mag / mag.max()
    ref = odo["speed_ref"] if float(odo["speed_ref"]) > 0 else 1.0
    far_px = meas[..., M["far_dx"]] * ksign
    far_valid = meas[..., M["far_resp"]] >= Odometry.FAR_RESP
    combos = {
        "module (far phase yaw, ground residual)": (odo["x"], odo["z"]),
    }
    for sname in ("ground residual", "ground raw", "vertical shift", "shift+expansion"):
        sp = speed_variants[sname] / ref
        x_, z_, _ = integrate(far_px * kscale, sp, far_valid & gnd_ok, stick, broken, f, axis_dir, axis_mag)
        combos[f"far phase x{kscale:.2f} + {sname}"] = (x_, z_)
    sp = speed_variants["ground residual"] / ref
    x_, z_, _ = integrate(far_px, sp, far_valid & gnd_ok, stick, broken, f, axis_dir, axis_mag)
    combos["far phase x1.00 + ground residual"] = (x_, z_)
    x_, z_, _ = integrate(np.zeros_like(far_px), sp, gnd_ok, stick, broken, f, axis_dir, axis_mag)
    combos["NO yaw (stick only) + ground residual"] = (x_, z_)
    tracks_best = None
    for name, (x_, z_) in combos.items():
        res, ep, tracks = score_positions(x_, z_, pos, level, seg)
        report_positions(name, res, ep, tracks)
        if name.startswith("far phase x1.00"):
            tracks_best = tracks
    if args.track and tracks_best:
        import cv2
        key = max(tracks_best, key=lambda k: len(tracks_best[k][0]))
        al, tr, scale, refl = tracks_best[key]
        allp = np.concatenate([al, tr])
        lo, hi = allp.min(0), allp.max(0)
        span = max(hi - lo) + 1e-6
        img = np.full((800, 800, 3), 255, np.uint8)

        def px_(p):
            q = (p - lo) / span * 760 + 20
            return int(q[0]), int(q[1])
        for k in range(1, len(tr)):
            cv2.line(img, px_(tr[k - 1]), px_(tr[k]), (0, 0, 0), 1)
            cv2.line(img, px_(al[k - 1]), px_(al[k]), (0, 0, 255), 1)
        cv2.putText(img, f"inst {key[0]} seg {key[1]}: black = sealed track, red = path integration ({len(tr)} decisions)",
                    (10, 790), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.imwrite(args.track, img)
        log(f"track image: {args.track}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
