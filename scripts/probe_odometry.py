"""Sealed odometry probe: does path integration from pixels and presses track the avatar?

Input: a recording from scripts/record_stream.py with full-resolution grey frames (``gray``) and sealed x/y/z per
row. The probe runs agent.odometry.Odometry over the stream exactly as the life loop would (frame t, the action
executed from frame t-1, the cut flags, the eye-feature change) and judges it with telemetry the agent never sees.

The reference matters more than the estimator. A camera yaw recovered as "displacement angle minus stick angle"
is wrong precisely on the rows it calls turns: the avatar slides down a bank, bounces off a wall or carries momentum
while the stick is fixed and the camera does not turn (rec2, verified frame by frame). So the reference here is
CLEAN samples only - the stick held for five decisions, steady running (25-40 units per decision), flat land, no
buttons - and every comparison is sample to sample: the flow's yaw summed between two clean samples against their
difference. Windows may span turns; the samples never sit on one.

  1. HEADING: median |error| of the summed flow yaw over 3 / 6 / 12 / 25 / 50-decision windows, the fitted scale
     (the focal length the flow implies), and the same on windows with a turn > 20 degrees.
  2. POSITION: the integrated track against the true xz track per continuous segment after one similarity
     alignment (rotation, scale, reflection): displacement cosine over 10 / 20 / 50 decisions, end-point error.
     Also the ceiling of the direction model itself: the same integration with the clean yaw and true speed.
  3. BEARING LABEL: hindsight pairs (t, t+k) starting on clean rows, scored like probe_steering (the stick's
     implied world direction under the clean yaw at t against the direction to the goal): the odometric bearing
     label versus the mean-stick label and babble's own action, on all pairs and on the bend subset.

Usage: python scripts/probe_odometry.py runs/agent/rec2 [--hfov 70] [--max-steps N] [--track out.png]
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

from agent.actions import N64_ACTIONS, STICK_TABLE  # noqa: E402
from agent.odometry import Odometry, wrap  # noqa: E402
from agent.replay import FLAG_BLACK, FLAG_CUT  # noqa: E402

DIRS = np.array([(0.0, 0.0)] + [(sx, sy) for sx, sy in STICK_TABLE[1:]], dtype=np.float64)
ANG = np.arctan2(DIRS[:, 1], DIRS[:, 0])
MAG = np.linalg.norm(DIRS, axis=1)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def run_odometry(z, hfov: float, max_steps: int | None) -> dict:
    gray = z["gray"]
    action = z["action"].astype(np.int64)
    flags = z["flags"]
    feat = z["feat"]
    N = int(z["n_inst"])
    S = int(z["steps"]) if max_steps is None else min(int(z["steps"]), max_steps)
    H, W = gray.shape[1:]
    axis = int(z["axis_head"])
    odo = Odometry(N, (H, W), N64_ACTIONS.axis_vectors(), axis=axis, hfov_deg=hfov)
    out = {k: np.zeros((S, N)) for k in ("x", "z", "psi", "dyaw", "speed", "quality")}
    out["lost"] = np.zeros((S, N), dtype=bool)
    out["broken"] = np.zeros((S, N), dtype=bool)
    out["frame"] = np.zeros((S, N), dtype=np.int64)
    prev_feat = None
    t0 = time.time()
    for s in range(S):
        rows = slice(s * N, (s + 1) * N)
        fl = flags[rows]
        broken = (fl & (FLAG_CUT | FLAG_BLACK)) > 0
        for i in range(N):
            if broken[i]:
                odo.new_frame(i)
        acts = action[(s - 1) * N:s * N] if s > 0 else np.zeros((N, action.shape[1]), dtype=np.int64)
        f = feat[rows].astype(np.float32)
        fcos = (f * prev_feat).sum(1) if prev_feat is not None else None
        prev_feat = f
        r = odo.update(gray[rows], acts, broken=broken, feat_cos=fcos)
        out["x"][s], out["z"][s], out["psi"][s], out["frame"][s] = odo.x, odo.z, odo.psi, odo.frame
        out["dyaw"][s], out["speed"][s], out["quality"][s], out["lost"][s] = r.dyaw, r.speed, r.quality, r.lost
        out["broken"][s] = broken
        if s % 2000 == 0 and s:
            log(f"odometry: {s}/{S} steps, {(time.time() - t0) / (s * N) * 1000:.2f} ms per decision")
    out["ms_per_decision"] = (time.time() - t0) / max(1, S * N) * 1000
    out["S"], out["N"], out["f"] = S, N, odo.f
    log(f"odometry ran at {out['ms_per_decision']:.2f} ms per decision; {odo.summary()}")
    return out


def segments(z, S: int) -> np.ndarray:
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


def clean_yaw(z, S: int, seg: np.ndarray) -> tuple[np.ndarray, int]:
    """Camera yaw on clean rows (NaN elsewhere) and the sign convention (chosen so the yaw is continuous across
    nearby stick changes)."""
    N = int(z["n_inst"])
    action = z["action"][:S * N].astype(np.int64).reshape(S, N, -1)
    axis = int(z["axis_head"])
    stick = action[:, :, axis]
    pos = z["pos"][:S * N].astype(np.float64).reshape(S, N, 3)
    level = z["level"][:S * N].reshape(S, N)
    disp = np.zeros((S, N))
    disp[1:] = np.linalg.norm(pos[1:, :, [0, 2]] - pos[:-1, :, [0, 2]], axis=-1)
    dy = np.zeros((S, N))
    dy[1:] = np.abs(pos[1:, :, 1] - pos[:-1, :, 1])
    land = (level == 16) & (pos[:, :, 1] > -100)
    buttons = (action[:, :, 1:4] > 0).any(-1)
    nobtn = np.ones((S, N), bool)
    for m in range(0, 9):
        nobtn[m:] &= ~buttons[:S - m]
    best = None
    for sign in (1, -1):
        y = np.full((S, N), np.nan)
        for i in range(N):
            for s in range(2, S - 3):
                v = stick[s, i]
                if v == 0 or not (stick[s - 2:s + 3, i] == v).all():
                    continue
                if not land[s:s + 3, i].all() or not nobtn[s, i] or seg[s - 2, i] != seg[s + 3, i]:
                    continue
                d = disp[s + 1:s + 3, i]
                if not ((d > 25) & (d < 40)).all() or dy[s + 1:s + 3, i].max() > 10:
                    continue
                dv = pos[s + 2, i] - pos[s, i]
                y[s, i] = np.arctan2(dv[2], dv[0]) - sign * ANG[v]
        diffs = []
        for i in range(N):
            idx = np.flatnonzero(~np.isnan(y[:, i]))
            for a, b in zip(idx[:-1], idx[1:]):
                if b - a <= 6 and stick[a, i] != stick[b, i]:
                    diffs.append(abs(wrap(y[b, i] - y[a, i])))
        sc = float(np.median(diffs)) if diffs else 9.0
        if best is None or sc < best[0]:
            best = (sc, y, sign)
    log(f"clean yaw reference: {int((~np.isnan(best[1])).sum())} samples, sign {best[2]:+d}")
    return best[1], best[2]


def integrate(yaw: np.ndarray, speed: np.ndarray, stick: np.ndarray, broken: np.ndarray, axis_dir, axis_mag,
              lag: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The odometry's integration in numpy for a variant: yaw change (rad) and speed (units) per (step, inst)."""
    S, N = yaw.shape
    x = np.zeros((S, N))
    zz = np.zeros((S, N))
    psi = np.zeros((S, N))
    facing = np.tile(np.array([0.0, 1.0]), (N, 1))
    for s in range(1, S):
        for i in range(N):
            if broken[s, i]:
                continue
            ps = float(wrap(psi[s - 1, i] + yaw[s, i]))
            psi[s, i] = ps
            v = stick[s - 1, i]
            if v != 0 and axis_mag[v] > 0:
                fc = facing[i] + lag * (axis_dir[v] - facing[i])
                n = np.linalg.norm(fc)
                facing[i] = fc / n if n > 1e-6 else axis_dir[v]
            r, fwd = facing[i]
            cs, sn = np.cos(ps), np.sin(ps)
            x[s, i] = x[s - 1, i] + speed[s, i] * (fwd * cs + r * sn)
            zz[s, i] = zz[s - 1, i] + speed[s, i] * (fwd * sn - r * cs)
    return x, zz, psi


def score_positions(x, zz, pos, level, seg, wins=(10, 20, 50)):
    S, N = x.shape
    results = {w: [] for w in wins}
    endpoint, tracks = [], {}
    for i in range(N):
        for sid in np.unique(seg[:, i]):
            idx = np.flatnonzero(seg[:, i] == sid)
            if len(idx) < 60 or (level[idx, i] >= 4).mean() < 0.9:
                continue
            do = np.stack([np.diff(x[idx, i]), np.diff(zz[idx, i])], 1)
            tx, tz = pos[idx, i, 0], pos[idx, i, 2]
            dt = np.stack([np.diff(tx), np.diff(tz)], 1)
            zt = dt[:, 0] + 1j * dt[:, 1]
            best = None
            for refl in (1j, -1j):
                zo = do[:, 0] + refl * do[:, 1]
                den = (np.abs(zo) ** 2).sum()
                if den < 1e-6:
                    continue
                c = (np.conj(zo) * zt).sum() / den
                fit = float(np.abs(c * zo - zt).sum())
                if best is None or fit < best[0]:
                    best = (fit, c, zo, refl == -1j)
            if best is None:
                continue
            _, c, zo, refl = best
            al = np.stack([np.concatenate([[tx[0]], tx[0] + np.cumsum(np.real(c * zo))]),
                           np.concatenate([[tz[0]], tz[0] + np.cumsum(np.imag(c * zo))])], 1)
            tracks[(i, int(sid))] = (al, np.stack([tx, tz], 1), float(np.abs(c)), refl)
            for w in wins:
                for s in range(0, len(idx) - w, max(1, w // 4)):
                    d_o = al[s + w] - al[s]
                    d_t = np.array([tx[s + w] - tx[s], tz[s + w] - tz[s]])
                    n_o, n_t = np.linalg.norm(d_o), np.linalg.norm(d_t)
                    if n_t >= 40.0:
                        results[w].append(float(d_o @ d_t / max(1e-6, n_o * n_t)))
            path = float(np.linalg.norm(dt, axis=1).sum())
            if path > 500:
                endpoint.append(float(np.linalg.norm(al[-1] - np.array([tx[-1], tz[-1]])) / path))
    return results, endpoint, tracks


def report_positions(name: str, results, endpoint, tracks) -> None:
    parts = [f"w{w}: cos {np.mean(v):.3f} (>0.7: {np.mean(np.array(v) > 0.7):.2f}, n {len(v)})" for w, v in results.items() if v]
    scales = [t[2] for t in tracks.values()]
    ep = f"end-point err/path median {np.median(endpoint):.3f}" if endpoint else ""
    sc = f"unit {np.median(scales):.1f} u/dec" if scales else ""
    print(f"POSITION [{name}] " + "; ".join(parts) + f"; {ep}; {sc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--hfov", type=float, default=70.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--track", default=None)
    args = ap.parse_args()
    run = Path(args.run)
    z = np.load(run / "stream.npz")
    if "gray" not in z.files:
        print("this recording has no grey frames; re-record with the current scripts/record_stream.py")
        return 1
    N = int(z["n_inst"])
    odo = run_odometry(z, args.hfov, args.max_steps)
    S, f = int(odo["S"]), float(odo["f"])
    pos = z["pos"][:S * N].astype(np.float64).reshape(S, N, 3)
    level = z["level"][:S * N].reshape(S, N)
    action = z["action"][:S * N].astype(np.int64).reshape(S, N, -1)
    axis = int(z["axis_head"])
    stick = action[:, :, axis]
    seg = segments(z, S)
    raw, sign = clean_yaw(z, S, seg)
    have = ~np.isnan(raw)
    broken = odo["broken"]
    valid = ~odo["lost"]
    # ---- 1. heading: sample-to-sample windows ------------------------------------------------------------------
    dpsi = odo["dyaw"] * (-1.0 if sign < 0 else 1.0)     # the sealed frame's handedness
    out = []
    for win in (3, 6, 12, 25, 50):
        xs, ys = [], []
        for i in range(N):
            for a in np.flatnonzero(have[:, i]):
                b = a + win
                if b >= S or not have[b, i] or seg[a, i] != seg[b, i] or not valid[a + 1:b + 1, i].all():
                    continue
                xs.append(dpsi[a + 1:b + 1, i].sum())
                ys.append(wrap(raw[b, i] - raw[a, i]))
        xs, ys = np.array(xs), np.array(ys)
        if len(xs) < 20:
            out.append(f"w{win}: n {len(xs)}")
            continue
        sg = 1.0 if (xs * ys).sum() >= 0 else -1.0
        k = float((sg * xs * ys).sum() / max(1e-9, (xs * xs).sum()))
        e = np.abs(wrap(sg * xs - ys))
        big = np.abs(ys) > np.deg2rad(20)
        out.append(f"w{win}: n {len(xs)} med {np.degrees(np.median(e)):.1f} p90 {np.degrees(np.percentile(e, 90)):.0f} deg, "
                   f"scale {k:.2f} (focal {f / k:.0f} px), turns>20 (n{int(big.sum())}) {np.degrees(np.median(e[big])) if big.any() else float('nan'):.1f} deg")
    print("HEADING (far-band phase yaw vs clean samples) " + " | ".join(out))
    # ---- 2. position ---------------------------------------------------------------------------------------------
    axis_dir = N64_ACTIONS.axis_vectors()
    mg = np.linalg.norm(axis_dir, axis=1)
    axis_dir = np.where(mg[:, None] > 1e-6, axis_dir / np.maximum(mg, 1e-6)[:, None], 0.0)
    axis_mag = mg / mg.max()
    disp = np.zeros((S, N))
    disp[1:] = np.linalg.norm(pos[1:, :, [0, 2]] - pos[:-1, :, [0, 2]], axis=-1)
    # a drift diagnostic only: one alignment per segment, so heading drift over hundreds of decisions
    # dominates the window cosines; the bearing test below is the rotation-invariant measure that matters
    res, ep, tracks = score_positions(odo["x"], odo["z"], pos, level, seg)
    report_positions("drift diagnostic, whole segments", res, ep, tracks)
    # ---- 3. the bearing label ----------------------------------------------------------------------------------
    labels = N64_ACTIONS.heads[axis].labels
    full = np.array([labels.index(d + "++") for d in ("E", "NE", "N", "NW", "W", "SW", "S", "SE")])
    rng = np.random.default_rng(0)
    pairs, tries = [], 0
    while len(pairs) < 6000 and tries < 400000:
        tries += 1
        s = int(rng.integers(8, S - 25))
        i = int(rng.integers(0, N))
        k = int(min(24, max(2, rng.geometric(0.2))))
        g = s + k
        if seg[s, i] != seg[g, i] or seg[s - 8, i] != seg[s, i] or not have[s, i]:
            continue
        if np.linalg.norm(pos[g, i, [0, 2]] - pos[s, i, [0, 2]]) < 120:
            continue
        pairs.append((s, i, k))
    pairs = np.array(pairs)
    if len(pairs) < 50:
        print("too few clean hindsight pairs for the label test")
        return 0
    s_, i_, k_ = pairs.T
    g_ = s_ + k_
    gd = pos[g_, i_][:, [0, 2]] - pos[s_, i_][:, [0, 2]]
    gd /= np.linalg.norm(gd, axis=1, keepdims=True)

    def implied(sv):
        ang = raw[s_, i_] + sign * ANG[sv]
        d = np.stack([np.cos(ang), np.sin(ang)], 1)
        d[MAG[sv] == 0] = 0
        return d

    mom = (implied(stick[s_, i_]) * gd).sum(1)
    off = (mom < 0.5) & (k_ >= 6)

    def score(sv, name):
        cos = (implied(sv) * gd).sum(1)
        hit = (cos > np.cos(np.deg2rad(45))) & (MAG[sv] > 0)
        print(f"LABEL {name:44s} all {cos.mean():+.3f}  bends {cos[off].mean():+.3f} (hit {hit[off].mean():.2f}, n {int(off.sum())})  "
              f"k6-12 {cos[(k_ >= 6) & (k_ <= 12)].mean():+.3f}  k13-24 {cos[k_ > 12].mean():+.3f}")

    best8 = np.stack([(implied(np.full(len(pairs), v)) * gd).sum(1) for v in full], 1).max(1)
    print(f"LABEL {'ceiling: best of 8 sticks':44s} all {best8.mean():+.3f}  bends {best8[off].mean():+.3f} (pairs {len(pairs)})")
    score(stick[s_, i_], "babble's own action (imitation)")
    ms = np.zeros(len(pairs), int)
    for j, (s, i, k) in enumerate(pairs):
        v = DIRS[stick[s:s + k, i]].mean(0)
        if np.linalg.norm(v) >= 0.25 * MAG.max():
            ms[j] = full[int(np.round(np.arctan2(v[1], v[0]) / (np.pi / 4))) % 8]
    score(ms, "mean-stick label (the pilot's heading label)")

    def bearing_label(x, zz, psi):
        out = np.zeros(len(pairs), int)
        for j, (s, i, k) in enumerate(pairs):
            dx, dz = x[s + k, i] - x[s, i], zz[s + k, i] - zz[s, i]
            dist = np.hypot(dx, dz)
            if dist < 1e-6:
                continue
            r, fwd = Odometry.to_camera(dx, dz, psi[s, i])
            cosv = axis_dir @ np.array([r, fwd]) / dist
            cosv[axis_mag < 0.99] = -2
            out[j] = int(np.argmax(cosv))
        return out

    score(bearing_label(odo["x"], odo["z"], odo["psi"]), "odometric bearing (module)")
    xc, zc, pc = integrate(odo["dyaw"], disp / 32.0, stick, broken, axis_dir, axis_mag)
    score(bearing_label(xc, zc, pc), "odometric bearing, flow yaw + TRUE speed")
    if args.track and tracks:
        import cv2
        key = max(tracks, key=lambda k: len(tracks[k][0]))
        al, tr, scale, refl = tracks[key]
        allp = np.concatenate([al, tr])
        lo, span = allp.min(0), max(allp.max(0) - allp.min(0)) + 1e-6
        img = np.full((800, 800, 3), 255, np.uint8)

        def px(p):
            q = (p - lo) / span * 760 + 20
            return int(q[0]), int(q[1])
        for k in range(1, len(tr)):
            cv2.line(img, px(tr[k - 1]), px(tr[k]), (0, 0, 0), 1)
            cv2.line(img, px(al[k - 1]), px(al[k]), (0, 0, 255), 1)
        cv2.putText(img, f"inst {key[0]} seg {key[1]}: black = sealed track, red = path integration ({len(tr)} decisions)",
                    (10, 790), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.imwrite(args.track, img)
        log(f"track image: {args.track}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
