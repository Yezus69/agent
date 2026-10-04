import contextlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from couch.agent.novelty import jpeg
from couch.agent.policy import counters, start_pad
from couch.perception.encoder import Eyes


class Recorder:
    def __init__(self, run, n, film, stride=1, keep=40):
        self.path = Path(run) / "episodes"
        self.path.mkdir(parents=True, exist_ok=True)
        self.film, self.stride, self.keep, self.off = film, stride, keep, False
        self.pool, self.saver = ThreadPoolExecutor(8), ThreadPoolExecutor(1)
        self.ep = np.array([1 + max([int(p.stem.split("_")[1]) for p in self.path.glob(f"e{i:02d}_?????.npz")], default=-1) for i in range(n)])
        self.rows, self.frames = [[] for _ in range(n)], [[] for _ in range(n)]

    def add(self, i, tick, label, pad, frame, phi):
        if self.off:
            return
        if tick % 10 == 0:
            self.rows[i].append((tick, label, self.pool.submit(jpeg, frame.copy()), phi))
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
                     film_off=np.cumsum([0] + [len(x) for x in fj]), outcome=np.array(json.dumps(outcome)), phi=np.array([r[3] for r in rows], np.float32))
        os.replace(path.with_suffix(".tmp"), path)
        for old in sorted(self.path.glob(f"e{i:02d}_?????.npz"))[:-self.keep]:
            old.unlink(missing_ok=True)


class Goals:
    def __init__(self, n, task, d, z, novelty=None, near=256, shuffle=False, reach=600, rest=300, device="cuda"):
        self.task, self.novelty, self.near, self.shuffle, self.reach, self.rest, self.z = torch.as_tensor(task, device=device), novelty, near, shuffle, reach, rest, z
        self.mode, self.left = torch.where(self.task, 0, 2), torch.zeros(n, dtype=torch.long, device=device)
        self.target, self.shown = torch.zeros(n, d, device=device), torch.zeros(n, d, device=device)
        self.counts = {"picks": 0, "arrived": 0, "timeouts": 0}

    def __call__(self, dm):
        nv = self.novelty
        on = nv is not None and nv.z is not None
        goal = self.mode == 1
        if on:
            hit = goal & (1 - (nv.z * nv.embed(self.target)).sum(-1) <= nv.tau)
        else:
            hit = torch.zeros_like(goal)
        self.left -= 1
        end = ~self.task & ((self.left <= 0) | dm | hit)
        self.counts["arrived"] += hit.sum()
        self.counts["timeouts"] += (goal & (self.left <= 0) & ~hit & ~dm).sum()
        go = end & ((self.mode == 2) | dm)
        self.mode, self.left = torch.where(end, 2, self.mode), torch.where(end, self.rest, self.left)
        if on and go.any():
            rows = go.nonzero().flatten()
            idx = nv.pick(nv.z[rows], self.near)
            show = nv.pick(nv.z[rows], self.near) if self.shuffle else idx
            ok = (idx >= 0) & (show >= 0) & ((idx == show) | (1 - (nv.zp[idx] * nv.zp[show]).sum(-1) > 2 * nv.tau))
            rows, idx, show = rows[ok], idx[ok], show[ok]
            self.target[rows], self.shown[rows] = nv.protos[idx].float(), nv.protos[show].float()
            self.mode[rows], self.left[rows] = 1, self.reach
            self.counts["picks"] += len(rows)
        goal = self.mode == 1
        return nv.embed(self.shown) * goal[:, None] if on else torch.zeros(len(goal), self.z, device=goal.device), self.mode

    def stats(self):
        out, self.counts = {k: int(v) for k, v in self.counts.items()}, {k: 0 for k in self.counts}
        return out


class Stall:
    def __init__(self, n, ticks, rise=0.02):
        self.ticks, self.rise, self.top, self.still, self.count = ticks, rise, np.full(n, -np.inf), np.zeros(n, int), 0

    def __call__(self, p, reset):
        self.top = np.where(reset, -np.inf, self.top)
        up = p > self.top + self.rise
        self.top, self.still = np.where(up, p, self.top), np.where(up, 0, self.still + 1)
        out = np.flatnonzero(self.still > self.ticks)
        self.top[out], self.still[out], self.count = -np.inf, 0, self.count + len(out)
        return out


def log(run, row):
    try:
        print(json.dumps(row), flush=True)
        with open(Path(run) / "log.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
    except OSError:
        pass


def fly(env, run, minutes, net, reward, novelty=None, learner=None, replay=None, review=None, goals=False, task_envs=None, pick=0, commit=1, near=256, shuffle_goals=False,
        min_ratio=0.0, save=None, seed=0, film=4, stride=1, pipe=True, restart=300, retain=40, disk_min=10.0, watch=None, snap=10.0, stall=0, device="cuda"):
    run, dev, n = Path(run), torch.device(device), env.n
    pipe = pipe and hasattr(env, "send")
    eyes, rec, gen = Eyes(dev, env.frame_hw, batch_size=n), Recorder(run, n, film, stride, retain), torch.Generator(dev).manual_seed(seed)
    start = np.array(start_pad(env.factors))
    pad, h = np.tile(start, (n, 1)), torch.zeros(1, n, net.cfg["hid"], device=dev)
    prev = torch.as_tensor(pad, device=dev)
    ctl = Goals(n, np.arange(n) < (n // 4 if task_envs is None else task_envs), net.d, net.z, novelty if goals else None, near, shuffle_goals, device=dev)
    lock = learner.lock if learner is not None else contextlib.nullcontext()
    clock = Stall(n, 10 * stall) if stall and hasattr(env, "request") else None
    etick, blind, asked, held, born = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool), np.zeros(n, int), np.ones(n, bool)
    done = total = restarts = tick = 0
    sums = {"r_obj": 0.0, "r_int": 0.0}
    ready = bool(net.tokens.ready)
    t0 = last = snapped = time.time()
    frames = env.step(pad).copy()
    d = env.dones()
    if learner is not None:
        learner.bank = (novelty.frozen, novelty.protos[:novelty.size].clone(), novelty.tau)
        learner.begin()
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
                rec.close(i, {"ticks": int(etick[i]), "wiped": bool(born[i])})
                etick[i], born[i], done = 0, w[i], done + 1
            dm = torch.as_tensor(d, device=dev)
            h = h * ~dm[None, :, None]
            prev = torch.where(dm[:, None], torch.as_tensor(start, device=dev), torch.as_tensor(pad, device=dev) if pipe else prev)
            patches, cls = eyes(frames)
            r, counts, shown, died, up = reward(frames, d, w)
            sums["r_obj"] += float(r.sum())
            ri = novelty(cls, clear, d) if novelty is not None else torch.zeros(n, device=dev)
            sums["r_int"] += ri.sum()
            if restart and hasattr(env, "request"):
                blind = np.where(shown | d, 0, blind + 1)
                for i in np.flatnonzero(blind >= restart):
                    env.request(i)
                    blind[i], asked[i], restarts = 0, True, restarts + 1
            if review is not None:
                review.offer(frames, cls, reward.L, tick, w)
            fresh = not ready and net.tokens.offer(patches)
            if fresh:
                ready, h = True, h * 0
                if learner is not None:
                    learner.net.tokens.load_state_dict(net.tokens.state_dict())
            tok = net.tokens.encode(patches) if ready else None
            g, mode = ctl(dm)
            cnt = counters(counts).to(dev)
            with lock, torch.no_grad():
                h2 = net.step(net.tokens.decode(tok) if ready else torch.zeros(n, *net.grid, net.cfg["k"], device=dev), prev, cnt, h)
                act = net.act(h2[0], net.ctx(g, mode), mode, prev, gen, pick)
                prog = net.progress(cls.float()).squeeze(-1)
            due = (held <= 0) | d | ~live
            held = np.where(due, commit, held) - 1
            lv = torch.as_tensor(live, device=dev)
            if learner is not None and not pick:
                act = torch.where(torch.rand(n, 1, device=dev, generator=gen) < 0.2, net.sample(*net.prior.expand(n, -1).split([sum(net.factors), len(net.factors)], -1), prev, gen), act)
            act = torch.where(torch.as_tensor(due, device=dev)[:, None] & lv[:, None], act, prev)
            if ready and replay is not None:
                replay.add(tick, tok, cls, act, cnt, dm | fresh, w | died, r, ri, h[0], up, died)
            h, prev = torch.where(lv[None, :, None], h2, h), act
            pad, prog = act.cpu().numpy(), prog.cpu().numpy()
            if clock is not None and learner is not None and learner.paid_labels >= learner.need:
                for i in clock(prog, d | died):
                    env.request(i, True)
            for i in np.flatnonzero(live):
                rec.add(i, etick[i], f"c{counts[i, 0]}s{counts[i, 1]}", pad[i], frames[i], prog[i])
            etick += live
            total += int(live.sum())
            tick += 1
            if learner is not None:
                if tick % 100 == 0:
                    learner.bank = (novelty.frozen, novelty.protos[:novelty.size].clone(), novelty.tau)
                while learner.behind(min_ratio):
                    time.sleep(0.002)
            if pipe:
                frames, d = env.recv().copy(), env.dones()
            else:
                frames = env.step(pad).copy()
            if time.time() - last >= 60:
                last = time.time()
                free = shutil.disk_usage(run).free / 2 ** 30
                rec.off = free < disk_min
                row = {"minutes": round((last - t0) / 60, 1), "tick": tick, "episodes": done, "total": total, "tps": round(total / (last - t0), 1), "restarts": restarts,
                       "stalls": clock.count if clock is not None else 0, "disk_free_gb": round(free, 1)}
                row |= {k: round(float(v), 3) for k, v in sums.items()} | reward.stats() | ctl.stats() | (learner.stats() if learner is not None else {})
                row |= {"cells": novelty.size, "merged": novelty.merged, "phi_loss": novelty.loss} if novelty is not None else {}
                if review is not None:
                    with lock:
                        row |= review.stats(net.progress)
                if hasattr(env, "deadline_stats"):
                    row["deadlines"] = env.deadline_stats()
                sums = {k: 0.0 for k in sums}
                log(run, row)
                reward.save()
                if save and last - snapped >= snap * 60:
                    snapped = last
                    (run / "ck").mkdir(exist_ok=True)
                    labels = review.state() if review is not None else None
                    with lock:
                        net.save(run / "ck" / f"policy_{round((last - t0) / 60):04d}.pt", labels)
                        net.save(save, labels)
                    if novelty is not None:
                        torch.save(novelty.state(), run / "novelty.pt")
    finally:
        if learner is not None:
            learner.close()
        if review is not None:
            review.close()
        for i in range(n):
            rec.close(i, {"ticks": int(etick[i]), "wiped": bool(born[i]), "censored": True})
        rec.saver.shutdown()
        reward.save()
        if save:
            net.save(save, review.state() if review is not None else None)
        if novelty is not None:
            torch.save(novelty.state(), run / "novelty.pt")
    return {"episodes": done, "ticks": tick}
