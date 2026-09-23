import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from couch.agent.pursuit import Body, Pursuit, pooled
from couch.agent.signals import Eyes


def jpeg(rgb, quality=80):
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "JPEG", quality=quality)
    return b.getvalue()


class Recorder:
    def __init__(self, run, n, film):
        self.path = Path(run) / "episodes"
        self.path.mkdir(parents=True, exist_ok=True)
        self.n, self.film = n, film
        self.ep = np.array([1 + max([int(p.stem.split("_")[1]) for p in self.path.glob(f"e{i:02d}_?????.npz")], default=-1) for i in range(n)])
        self.rows = [[] for _ in range(n)]
        self.frames = [[] for _ in range(n)]

    def decision(self, i, tick, x, f, pick, mu, scene, target, frame, why, motion):
        self.rows[i].append((tick, x, f, pick, mu, scene, target, jpeg(frame), float(frame[::4, ::4].mean()), why, motion))

    def frame(self, i, tick, pad, frame):
        self.frames[i].append((tick, pad, jpeg(frame, 70)))

    def close(self, i, outcome):
        rows, frames = self.rows[i], self.frames[i]
        if rows:
            jp = [r[7] for r in rows]
            fj = [r[2] for r in frames]
            np.savez(self.path / f"e{i:02d}_{self.ep[i]:05d}.npz", tick=np.array([r[0] for r in rows], np.int32), x=np.stack([r[1] for r in rows]).astype(np.float32),
                     f=np.stack([r[2] for r in rows]).astype(np.float16), pick=np.array([r[3] for r in rows], np.int16), mu=np.array([r[4] for r in rows], np.float32),
                     scene=np.array([r[5] for r in rows], "U24"), target=np.array([r[6] for r in rows], "U24"), dark=np.array([r[8] for r in rows], np.float32),
                     why=np.array([r[9] for r in rows], np.int8), motion=np.array([r[10] for r in rows], np.float32),
                     jpg=np.frombuffer(b"".join(jp), np.uint8), off=np.cumsum([0] + [len(x) for x in jp]),
                     film_tick=np.array([r[0] for r in frames], np.int32), film_pad=np.array([r[1] for r in frames], np.int8).reshape(len(frames), 4),
                     film_jpg=np.frombuffer(b"".join(fj), np.uint8), film_off=np.cumsum([0] + [len(x) for x in fj]), outcome=np.array(json.dumps(outcome)))
        self.rows[i], self.frames[i] = [], []
        self.ep[i] += 1


def log(run, row):
    print(json.dumps(row), flush=True)
    with open(Path(run) / "log.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")


def play(env, run, minutes, seed=0, episodes=0, film=4, shuffle=False, lam=1.0, eps=0.1, device="cuda", watch=None, explore=0.0):
    run, dev = Path(run), torch.device(device)
    n = env.n
    eyes = Eyes(dev, env.frame_hw, batch_size=n)
    body = Body(run / "mind" / "body", dev)
    pol = Pursuit(body, n, seed, lam=lam, eps=eps, shuffle=shuffle, explore=explore)
    rec = Recorder(run, n, film)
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
                rec.close(i, {"ticks": int(etick[i])})
                etick[i], done = 0, done + 1
            pol.reset(d)
            patches, cls = eyes(frames)
            f = pooled(patches, cls, env.frame_hw)
            act, info = pol.act(f, live, frames)
            pad[:] = 0
            pad[:, :act.shape[1]] = act
            if "pick" in info:
                pk = info["pick"]
                mu = info["probs"][np.arange(n), pk]
                x, fc = info["x"].cpu().numpy(), f.half().cpu().numpy()
                for i in np.flatnonzero(info["decide"]):
                    rec.decision(i, etick[i], x[i], fc[i], pk[i], mu[i], pol.scene[i], pol.target[i], frames[i], info["why"][i], info["motion"][i])
            for i in range(min(film, n)):
                if live[i] and etick[i] % 5 == 0:
                    rec.frame(i, etick[i], pad[i].copy(), frames[i])
            etick += live
            tick += 1
            frames = env.step(pad)
            lat = env.latency_ms() if hasattr(env, "latency_ms") else None
            if lat is not None:
                lats.extend(lat[np.isfinite(lat)].tolist())
            if time.time() - last >= 60:
                last = time.time()
                body.refresh()
                row = {"minutes": round((last - t0) / 60, 1), "episodes": done, "scenes": {s: pol.scene.count(s) for s in set(pol.scene)}, "targets": {s: pol.target.count(s) for s in set(pol.target)}}
                if hasattr(env, "deadline_stats"):
                    row |= {"deadlines": env.deadline_stats(), "latency_ms": np.percentile(lats, [50, 99]).round(1).tolist() if lats else None}
                log(run, row)
    finally:
        for i in range(n):
            rec.close(i, {"ticks": int(etick[i]), "censored": True})
    return {"episodes": done, "lat_ms": lats}
