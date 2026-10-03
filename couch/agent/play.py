import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from couch.agent.policy import counters
from couch.perception.encoder import Eyes


def jpeg(rgb, quality=80):
    return cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


class Recorder:
    def __init__(self, run, n, film, stride=1, keep=40):
        self.path = Path(run) / "episodes"
        self.path.mkdir(parents=True, exist_ok=True)
        self.film, self.stride, self.keep, self.off = film, stride, keep, False
        self.pool, self.saver = ThreadPoolExecutor(8), ThreadPoolExecutor(1)
        self.ep = np.array([1 + max([int(p.stem.split("_")[1]) for p in self.path.glob(f"e{i:02d}_?????.npz")], default=-1) for i in range(n)])
        self.rows, self.frames = [[] for _ in range(n)], [[] for _ in range(n)]

    def add(self, i, tick, label, pad, frame):
        if self.off:
            return
        if tick % 10 == 0:
            self.rows[i].append((tick, label, self.pool.submit(jpeg, frame.copy())))
        if i < self.film and tick % self.stride == 0:
            self.frames[i].append((tick, pad.copy(), self.pool.submit(jpeg, frame.copy())))

    def close(self, i, outcome):
        rows, frames, path = self.rows[i], self.frames[i], self.path / f"e{i:02d}_{self.ep[i]:05d}.npz"
        self.rows[i], self.frames[i], self.ep[i] = [], [], self.ep[i] + 1
        if rows:
            self.saver.submit(self.save, rows, frames, path, outcome, i)

    def save(self, rows, frames, path, outcome, i):
        jp, fj = [r[2].result() for r in rows], [r[2].result() for r in frames]
        with open(path.with_suffix(".tmp"), "wb") as fh:
            np.savez(fh, tick=np.array([r[0] for r in rows], np.int32), scene=np.array([r[1] for r in rows], "U24"), target=np.array(["" for _ in rows], "U24"),
                     jpg=np.frombuffer(b"".join(jp), np.uint8), off=np.cumsum([0] + [len(x) for x in jp]), film_tick=np.array([r[0] for r in frames], np.int32),
                     film_pad=np.array([r[1] for r in frames] or np.zeros((0, 0)), np.int8), film_jpg=np.frombuffer(b"".join(fj), np.uint8),
                     film_off=np.cumsum([0] + [len(x) for x in fj]), outcome=np.array(json.dumps(outcome)))
        os.replace(path.with_suffix(".tmp"), path)
        for old in sorted(self.path.glob(f"e{i:02d}_?????.npz"))[:-self.keep]:
            old.unlink(missing_ok=True)


def log(run, row):
    try:
        print(json.dumps(row), flush=True)
        with open(Path(run) / "log.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
    except OSError:
        pass


def fly(env, run, minutes, net, reward, novelty=None, ppo=None, save=None, seed=0, film=4, stride=1, pipe=True, restart=300, retain=40, disk_min=10.0, watch=None, snap=10.0, device="cuda"):
    run, dev, n = Path(run), torch.device(device), env.n
    pipe = pipe and hasattr(env, "send")
    eyes, rec, gen = Eyes(dev, env.frame_hw, batch_size=n), Recorder(run, n, film, stride, retain), torch.Generator(dev).manual_seed(seed)
    start = np.zeros(len(env.factors), np.int64)
    start[0] = 12
    pad, h = np.tile(start, (n, 1)), torch.zeros(1, n, net.cfg["hid"], device=dev)
    prev = torch.as_tensor(pad, device=dev)
    etick, blind, asked = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
    done = total = restarts = 0
    sums = {"r_obj": 0.0, "r_int": 0.0}
    t0 = last = snapped = time.time()
    pending, stats = None, {}
    frames = env.step(pad).copy()
    d = env.dones()
    try:
        while time.time() - t0 < minutes * 60 and not (run / "STOP").exists():
            if not pipe:
                d = env.dones()
            w = env.wiped() if hasattr(env, "wiped") else np.zeros(n, bool)
            live = env.live()
            clear = d & ~asked
            asked &= ~d
            if watch:
                watch(env.telem(), clear)
            if pipe:
                pad[d] = start
                env.send(pad)
            for i in np.flatnonzero(d):
                rec.close(i, {"ticks": int(etick[i])})
                etick[i], done = 0, done + 1
            dm = torch.as_tensor(d, device=dev)
            h = h * ~dm[None, :, None]
            prev = torch.where(dm[:, None], torch.as_tensor(start, device=dev), torch.as_tensor(pad, device=dev) if pipe else prev)
            patches, cls = eyes(frames)
            r, counts, shown = reward(frames, d, w)
            sums["r_obj"] += float(r.sum())
            if novelty is not None:
                ri = novelty(cls, clear, d).cpu().numpy()
                sums["r_int"] += float(ri.sum())
                r = r + ri
            if restart and hasattr(env, "request"):
                blind = np.where(shown | d, 0, blind + 1)
                for i in np.flatnonzero(blind >= restart):
                    env.request(i)
                    blind[i], asked[i], restarts = 0, True, restarts + 1
            cnt = counters(counts).to(dev)
            lg, hd, v, h2 = net.step(patches, prev, cnt, h)
            if ppo is not None and pending is not None and ppo.add(*pending, r, w):
                stats = ppo.update(v)
            act = net.sample(lg, hd, prev, gen)
            if ppo is not None:
                pending = (h, patches, cls, prev, act, net.logp(lg, hd, act, prev), v, cnt, torch.as_tensor(d, device=dev))
            lv = torch.as_tensor(live, device=dev)
            h, prev = torch.where(lv[None, :, None], h2, h), torch.where(lv[:, None], act, prev)
            pad = act.cpu().numpy()
            for i in np.flatnonzero(live):
                rec.add(i, etick[i], f"c{counts[i, 0]}s{counts[i, 1]}", pad[i], frames[i])
            etick += live
            total += int(live.sum())
            if pipe:
                frames, d = env.recv().copy(), env.dones()
            else:
                frames = env.step(pad).copy()
            if time.time() - last >= 60:
                last = time.time()
                free = shutil.disk_usage(run).free / 2 ** 30
                rec.off = free < disk_min
                row = {"minutes": round((last - t0) / 60, 1), "episodes": done, "total": total, "tps": round(total / (last - t0), 1), "restarts": restarts, "disk_free_gb": round(free, 1)}
                row |= {k: round(v, 3) for k, v in sums.items()} | reward.stats() | stats | ({"cells": novelty.size, "merged": novelty.merged, "phi_loss": novelty.loss} if novelty is not None else {})
                if hasattr(env, "deadline_stats"):
                    row["deadlines"] = env.deadline_stats()
                sums, stats = {k: 0.0 for k in sums}, {}
                log(run, row)
                reward.save()
                if save and last - snapped >= snap * 60:
                    snapped = last
                    (run / "ck").mkdir(exist_ok=True)
                    net.save(run / "ck" / f"policy_{round((last - t0) / 60):04d}.pt")
                    net.save(save)
                    if novelty is not None:
                        torch.save(novelty.state(), run / "novelty.pt")
    finally:
        for i in range(n):
            rec.close(i, {"ticks": int(etick[i]), "censored": True})
        rec.saver.shutdown()
        reward.save()
        if save:
            net.save(save)
        if novelty is not None:
            torch.save(novelty.state(), run / "novelty.pt")
    return {"episodes": done}
