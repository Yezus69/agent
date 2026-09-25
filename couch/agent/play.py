import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from couch.agent.pursuit import Body, Pursuit, place, pooled
from couch.agent.signals import Eyes


def jpeg(rgb, quality=80):
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "JPEG", quality=quality)
    return b.getvalue()


def cvjpeg(rgb, quality=80):
    return cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def roundtrip(frames, pool):
    return np.stack(list(pool.map(lambda f: cv2.imdecode(np.frombuffer(cvjpeg(f), np.uint8), cv2.IMREAD_COLOR)[..., ::-1], frames)))


class Babble:
    def __init__(self, n, factors, camera, rate, seed, turn=20, macro=6):
        self.n, self.factors, self.rate, self.turn, self.macro = n, factors, rate, turn, macro
        self.camera = np.asarray(camera, bool)
        self.rng = np.random.default_rng([seed, 7])
        self.on, self.seg, self.left = np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int)
        self.pad, self.hold = np.zeros((n, len(factors)), np.int64), np.zeros((n, len(factors) - 1), bool)

    def __call__(self, pad):
        if self.rate <= 0:
            return pad, np.zeros(self.n, bool)
        r = self.rng
        for i in np.flatnonzero(self.seg <= 0):
            self.on[i] = r.random() < self.rate
            self.seg[i], self.left[i] = r.geometric(1 / self.turn), 0
        for i in np.flatnonzero(self.on & (self.left <= 0)):
            u = r.random(len(self.factors) - 1)
            tap, hold = np.where(self.camera, u < 0.08, u < 0.2), ~self.camera & (u >= 0.2) & (u < 0.3)
            self.pad[i, 0], self.pad[i, 1:], self.hold[i] = r.integers(self.factors[0]), tap | hold, hold
            self.left[i] = r.geometric(1 / self.macro)
        out = np.where(self.on[:, None], self.pad, pad)
        self.pad[:, 1:] &= self.hold
        self.seg -= 1
        self.left -= self.on
        return out, self.on.copy()


class Recorder:
    def __init__(self, run, n, film, stride=5):
        self.path = Path(run) / "episodes"
        self.path.mkdir(parents=True, exist_ok=True)
        self.n, self.film, self.stride = n, film, stride
        self.pool = ThreadPoolExecutor(8)
        self.ep = np.array([1 + max([int(p.stem.split("_")[1]) for p in self.path.glob(f"e{i:02d}_?????.npz")], default=-1) for i in range(n)])
        self.rows = [[] for _ in range(n)]
        self.frames = [[] for _ in range(n)]

    def decision(self, i, tick, x, f, pick, mu, scene, target, frame, why, motion, g, route, ptr, sim, rv):
        self.rows[i].append((tick, x, f, pick, mu, scene, target, jpeg(frame), float(frame[::4, ::4].mean()), why, motion, g, route, ptr, sim, rv))

    def frame(self, i, tick, pad, frame, babble=False, note=(-1, -1, -1.0, -1.0)):
        self.frames[i].append((tick, pad, self.pool.submit(cvjpeg, frame.copy()), babble, note))

    def close(self, i, outcome):
        rows, frames = self.rows[i], self.frames[i]
        if rows:
            jp = [r[7] for r in rows]
            fj = [r[2].result() for r in frames]
            np.savez(self.path / f"e{i:02d}_{self.ep[i]:05d}.npz", tick=np.array([r[0] for r in rows], np.int32), x=np.stack([r[1] for r in rows]).astype(np.float32),
                     f=np.stack([r[2] for r in rows]).astype(np.float16), pick=np.array([r[3] for r in rows], np.int16), mu=np.array([r[4] for r in rows], np.float32),
                     scene=np.array([r[5] for r in rows], "U24"), target=np.array([r[6] for r in rows], "U24"), dark=np.array([r[8] for r in rows], np.float32),
                     why=np.array([r[9] for r in rows], np.int8), motion=np.array([r[10] for r in rows], np.float32), g=np.stack([r[11] for r in rows]).astype(np.float16),
                     route=np.array([r[12] for r in rows], np.int16), ptr=np.array([r[13] for r in rows], np.int16), sim=np.array([r[14] for r in rows], np.float32), rv=np.array([r[15] for r in rows], np.int32),
                     jpg=np.frombuffer(b"".join(jp), np.uint8), off=np.cumsum([0] + [len(x) for x in jp]),
                     film_tick=np.array([r[0] for r in frames], np.int32), film_pad=np.array([r[1] for r in frames], np.int8).reshape(len(frames), -1), film_babble=np.array([r[3] for r in frames], bool), film_note=np.array([r[4] for r in frames], np.float32).reshape(len(frames), 4),
                     film_jpg=np.frombuffer(b"".join(fj), np.uint8), film_off=np.cumsum([0] + [len(x) for x in fj]), outcome=np.array(json.dumps(outcome)))
        self.rows[i], self.frames[i] = [], []
        self.ep[i] += 1


def log(run, row):
    print(json.dumps(row), flush=True)
    with open(Path(run) / "log.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")


def play(env, run, minutes, seed=0, episodes=0, film=4, shuffle=False, lam=1.0, eps=0.1, device="cuda", watch=None, explore=0.0, follow=1.0, frontier=None, stride=5, babble=0.0, nav=None, graph=None, pick="frontier", control=0.0, steer="motor", commit="none", scan=False):
    run, dev = Path(run), torch.device(device)
    n = env.n
    eyes = Eyes(dev, env.frame_hw, batch_size=n)
    body = Body(run / "mind" / "body", dev)
    pol = Pursuit(body, n, seed, lam=lam, eps=eps, shuffle=shuffle, explore=explore, follow=follow, frontier=frontier)
    rec = Recorder(run, n, film, stride)
    ex = None
    if nav:
        from couch.agent.explore import Explorer

        ex = Explorer(nav, graph, n, seed, dev, mode=pick, control=control, steer=steer, commit=commit, scan=scan)
        assert tuple(getattr(env, "buttons", ())) == ex.buttons, (getattr(env, "buttons", None), ex.buttons)
        deepest = body.plan["scenes"][0]["name"]
        was_on = np.zeros(n, bool)

    def flush():
        if ex is not None and ex.log:
            with open(run / "explore.jsonl", "a") as fh:
                for r in ex.log:
                    fh.write(json.dumps(r) + chr(10))
            ex.log = []
    buttons = getattr(env, "buttons", ())
    bab = Babble(n, env.factors, [b.startswith("C_") for b in buttons] + [False] * (len(env.factors) - 1 - len(buttons)), babble, seed)
    torch.manual_seed(seed)
    pad = np.zeros((n, len(env.factors)), np.int64)
    pad[:, 0] = 12
    tick, etick, done, lats, t0 = 0, np.zeros(n, int), 0, [], time.time()
    frames = env.step(pad)
    last = time.time()
    try:
        while time.time() - t0 < minutes * 60 and not (episodes and done >= episodes) and not (run / "STOP").exists():
            d, live = env.dones(), env.live()
            if watch:
                watch(env.telem(), d)
            for i in np.flatnonzero(d):
                if ex is not None:
                    ex.drop(i, etick[i], rec.ep[i])
                    was_on[i] = False
                rec.close(i, {"ticks": int(etick[i])})
                etick[i], done = 0, done + 1
            pol.reset(d)
            patches, cls = eyes(frames)
            f = pooled(patches, cls, env.frame_hw)
            g = place(patches, eyes.hw, body.keep)
            act, info = pol.act(f, live, frames, g)
            pad[:] = 0
            pad[:, :act.shape[1]] = act
            pad[:], babbled = bab(pad)
            note = np.tile(np.float32([-1, -1, -1, -1]), (n, 1))
            if ex is not None:
                on = np.array([sc == deepest for sc in pol.scene]) & live
                for i in np.flatnonzero(was_on & ~on):
                    ex.drop(i, etick[i], rec.ep[i])
                was_on = on
                act_on = on & ~pol.text.cpu().numpy()
                if act_on.any():
                    xp, xi = ex(eyes(roundtrip(frames, rec.pool))[0], act_on, etick, rec.ep)
                    pad[act_on] = 0
                    pad[act_on, :xp.shape[1]] = xp[act_on]
                    babbled = babbled & ~act_on
                    note[act_on] = np.c_[xi["ptr"], np.where(xi["ctrl"], -2 - xi["target"], xi["target"]), xi["goal"]][act_on]
            if "pick" in info:
                pk = info["pick"]
                mu = info["probs"][np.arange(n), pk]
                x, fc, gc = info["x"].cpu().numpy(), f.half().cpu().numpy(), g.half().cpu().numpy()
                for i in np.flatnonzero(info["decide"]):
                    rec.decision(i, etick[i], x[i], fc[i], pk[i], mu[i], pol.scene[i], pol.target[i], frames[i], info["why"][i], info["motion"][i], gc[i], info["route"][i], info["ptr"][i], info["sim"][i], info["rv"])
            for i in range(min(film, n)):
                if live[i] and etick[i] % stride == 0:
                    rec.frame(i, etick[i], pad[i].copy(), frames[i], babbled[i], note[i])
            etick += live
            tick += 1
            frames = env.step(pad)
            lat = env.latency_ms() if hasattr(env, "latency_ms") else None
            if lat is not None:
                lats.extend(lat[np.isfinite(lat)].tolist())
            if time.time() - last >= 60:
                last = time.time()
                body.refresh()
                if ex is not None:
                    ex.reload(etick, rec.ep)
                    flush()
                row = {"minutes": round((last - t0) / 60, 1), "episodes": done, "scenes": {s: pol.scene.count(s) for s in set(pol.scene)}, "targets": {s: pol.target.count(s) for s in set(pol.target)}}
                if hasattr(env, "deadline_stats"):
                    row |= {"deadlines": env.deadline_stats(), "latency_ms": np.percentile(lats, [50, 99]).round(1).tolist() if lats else None}
                log(run, row)
    finally:
        for i in range(n):
            if ex is not None:
                ex.drop(i, etick[i], rec.ep[i])
            rec.close(i, {"ticks": int(etick[i]), "censored": True})
        flush()
    return {"episodes": done, "lat_ms": lats}
