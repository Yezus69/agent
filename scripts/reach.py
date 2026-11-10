import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.adapter.fleet import TELEMS
from couch.adapter.sm64 import BUTTONS, Sm64
from couch.agent.hands import NEUTRAL, NP, RING, Controls, Reach, base_of, dilate, ground, pad_of
from couch.agent.me import Self
from couch.agent.see import CELL, GH, GW, Sight


def vec(stick=12, held=()):
    a = np.zeros(15, np.int64)
    a[0] = stick
    for b in held:
        a[1 + BUTTONS.index(b)] = 2
    return a


def project(te, pos, dy=0.0):
    cam, foc = te["cam"].astype(np.float64), te["focus"].astype(np.float64)
    p = np.array([pos[0], pos[1] + dy, pos[2]], np.float64) - cam
    f = foc - cam
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    z = p @ f
    ty = np.tan(np.radians(45.0) / 2)
    return np.array([160 + 160 * (p @ r) / z / (ty * 4 / 3), 120 - 120 * (p @ u) / z / ty]), z


class Film:
    def __init__(self, path, fps=30):
        self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))

    def add(self, rgb, body=None, p=None, base=None, text=""):
        f = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_NEAREST)
        if body is not None and body.seen:
            cv2.circle(f, (int(body.feet[0] * 2), int(body.feet[1] * 2)), 5, (255, 0, 255), 2)
            cv2.rectangle(f, (int(body.feet[0] * 2 - body.h * 0.6), int((body.feet[1] - body.h) * 2)), (int(body.feet[0] * 2 + body.h * 0.6), int(body.feet[1] * 2)), (255, 0, 255), 1)
        if p is not None:
            cv2.drawMarker(f, (int(p[0] * 2), int(p[1] * 2)), (255, 255, 0), cv2.MARKER_CROSS, 16, 2)
        if base is not None:
            cv2.circle(f, (int(base[0] * 2), int(base[1] * 2)), 6, (0, 255, 255), 2)
        if text:
            cv2.putText(f, text, (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(f, text, (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        self.w.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))

    def close(self):
        self.w.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--trials", type=int, default=30)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    sim = Sm64(out / "sim", a.seed, exclusive=False, gpu=a.gpu)
    see, me, ctl, film = Sight(a.device), Self(a.device, ["A", "B", "Z"]), Controls(), Film(out / "film.mp4")
    te = lambda: np.frombuffer(sim.telem, TELEMS[len(sim.telem)])[0]
    tick, t_wall = 0, time.time()
    log = open(out / "trials.jsonl", "w")

    def step(k, held=None, **draw):
        nonlocal tick
        stick, jump = pad_of(k) if held is None else (12, False)
        sim.set_pad(vec(stick, (["A"] if jump else []) + list(held or [])))
        obs = see(sim.get_frame().rgb.copy())
        tick += 1
        return obs

    obs = step(NEUTRAL)
    while True:
        q = me.discover(obs)
        if q is None:
            break
        obs = step(NEUTRAL, held=[q[0]] if q[1] else [])
        film.add(obs.rgb, text=f"{tick} self-discovery: tap {q[0]}")
    print("self known:", me.known, "after", tick, "ticks", flush=True)
    hud_tok = see.hud_tok(obs)
    body = me.locate(obs, hud_tok)
    order = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15]
    for k in order:
        for i in range(6):
            prev = body
            obs = step(k)
            hud_tok = see.hud_tok(obs)
            body = me.locate(obs, hud_tok)
            ctl.measure(obs, prev, hud_tok)
            if i >= 3:
                ctl.update(k)
            film.add(obs.rgb, body, text=f"{tick} controls: stick {k}")
    print("controls after", tick, "ticks; B =", flush=True)
    print(ctl.B[:16].round(1).tolist(), ctl.n[:16].tolist(), flush=True)
    done = []
    for n in range(a.trials):
        for _ in range(4):
            prev = body
            obs = step(NEUTRAL)
            hud_tok = see.hud_tok(obs)
            body = me.locate(obs, hud_tok)
        if not body.seen:
            continue
        g = ground(obs, body, hud_tok)
        if g is None:
            continue
        yy, xx = np.mgrid[0:GH, 0:GW]
        px = np.stack([xx * CELL + CELL / 2, yy * CELL + CELL / 2], -1)
        base_y = np.array([[base_of(obs, px[i, j], g[0])[1] for j in range(GW)] for i in range(GH)])
        dist = np.hypot(px[..., 0] - body.feet[0], base_y - body.feet[1])
        ok = ~hud_tok & ~dilate(body.mask, 2) & (obs.dtok > 0.05 * obs.dtok.max()) & (dist > 50) & (dist < 160) & (base_y < 228) & (xx > 1) & (xx < GW - 2) & (yy > 1)
        if not ok.any():
            continue
        i, j = np.argwhere(ok)[rng.integers(int(ok.sum()))]
        p0 = px[i, j].copy()
        t0, te0 = tick, te().copy()
        opt = Reach(obs, p0)
        status = None
        while status is None:
            k, status = opt.step(obs, body, ctl, hud_tok, rng)
            prev = body
            obs = step(k)
            hud_tok = see.hud_tok(obs)
            body = me.locate(obs, hud_tok)
            ctl.measure(obs, prev, hud_tok)
            if k == opt.k and k != NEUTRAL:
                ctl.update(k)
            film.add(obs.rgb, body, opt.p, opt.base, f"{tick} trial {n} pad {k} conf {opt.conf:.2f}")
            if tick % 10 == 0:
                me.learn(obs, body, hud_tok, rng)
            if tick % 300 == 0:
                me.fit()
        te1 = te()
        back, z = project(te0, (te1["x"], te1["y"], te1["z"]))
        start, _ = project(te0, (te0["x"], te0["y"], te0["z"]))
        row = {"trial": n, "t0": t0, "status": status, "ticks": tick - t0, "ahead": bool(base_y[i, j] < start[1] + 5), "p0": p0.round(1).tolist(), "base0": [float(p0[0]), float(base_y[i, j])], "end_in_start_view": back.round(1).tolist(), "start_feet": start.round(1).tolist(),
               "err_px": round(float(np.linalg.norm(back - np.array([p0[0], base_y[i, j]]))), 1), "d0_px": round(float(dist[i, j]), 1), "moved_units": round(float(np.hypot(te1["x"] - te0["x"], te1["z"] - te0["z"])), 0), "level": int(te1["level"])}
        done.append(row)
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(row, flush=True)
    film.close()
    sim.close()
    arr = [r for r in done if r["status"] in ("arrived", "under")]
    for name, sel in (("ahead", [r for r in done if r["ahead"]]), ("behind", [r for r in done if not r["ahead"]])):
        ok = [r for r in sel if r["status"] in ("arrived", "under")]
        print(name, "n", len(sel), "arrived", len(ok), "within 20px", sum(r["err_px"] < 20 for r in ok), "within 30px", sum(r["err_px"] < 30 for r in ok), "median err", float(np.median([r["err_px"] for r in ok])) if ok else None)
    print(json.dumps({"trials": len(done), "arrived": len(arr), "arrived_err_median": float(np.median([r["err_px"] for r in arr])) if arr else None, "arrived_within_20px": sum(r["err_px"] < 20 for r in arr),
                      "ticks_total": tick, "ticks_per_s": round(tick / (time.time() - t_wall), 1), "status": {s: sum(r["status"] == s for r in done) for s in set(r["status"] for r in done)}}))


if __name__ == "__main__":
    main()
