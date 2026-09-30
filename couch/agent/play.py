import io
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from couch.agent.ppo import logp
from couch.agent.signals import Eyes


def jpeg(rgb, quality=80):
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "JPEG", quality=quality)
    return b.getvalue()


def cvjpeg(rgb, quality=80):
    return cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


LUMA = torch.tensor([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
                     18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]).view(8, 8)
CHROMA = torch.full((8, 8), 99)
CHROMA[:4, :4] = torch.tensor([[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]])
DCT = torch.tensor([[math.sqrt((1 + (u > 0)) / 8) * math.cos((2 * x + 1) * u * math.pi / 16) for x in range(8)] for u in range(8)])


def dct(p, q):
    n, c, h, w = p.shape
    b = (p - 128).view(n, c, h // 8, 8, w // 8, 8).transpose(3, 4)
    d = DCT.to(p)
    k = (d @ b @ d.T / q).round() * q
    return (d.T @ k @ d + 128).round().clamp(0, 255).transpose(3, 4).reshape(n, c, h, w)


def fancy(c):
    p = F.pad(c, (1, 1, 1, 1), mode="replicate")
    v = torch.stack([3 * p[..., 1:-1, :] + p[..., :-2, :], 3 * p[..., 1:-1, :] + p[..., 2:, :]], -2).flatten(-3, -2)
    return torch.stack([3 * v[..., 1:-1] + v[..., :-2] + 8, 3 * v[..., 1:-1] + v[..., 2:] + 7], -1).flatten(-2).div(16).floor()


def roundtrip(x, quality=80):
    s = 5000 // quality if quality < 50 else 200 - 2 * quality
    ql, qc = (((t * s + 50) // 100).clamp(1, 255).float().to(x.device) for t in (LUMA, CHROMA))
    h, w = x.shape[1:3]
    r, g, b = F.pad(x.permute(0, 3, 1, 2).float(), (0, -w % 16, 0, -h % 16), mode="replicate").unbind(1)
    y = dct((0.299 * r + 0.587 * g + 0.114 * b).round()[:, None], ql)[:, 0]
    c = torch.stack([-0.168736 * r - 0.331264 * g + 0.5 * b, 0.5 * r - 0.418688 * g - 0.081312 * b], 1).add(128).round()
    cb, cr = fancy(dct(F.avg_pool2d(c, 2).round(), qc)).sub(128).unbind(1)
    return torch.stack([y + (1.402 * cr).round(), y + (-0.344136 * cb - 0.714136 * cr + 0.5).floor(), y + (1.772 * cb).round()], -1)[:, :h, :w].clamp(0, 255).to(torch.uint8)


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
    def __init__(self, run, n, film, stride=5, tags=None):
        self.path = Path(run) / "episodes"
        self.path.mkdir(parents=True, exist_ok=True)
        self.n, self.film, self.stride, self.tags = n, film, stride, tags or {}
        self.pool, self.saver = ThreadPoolExecutor(8), ThreadPoolExecutor(1)
        self.ep = np.array([1 + max([int(p.stem.split("_")[1]) for p in self.path.glob(f"e{i:02d}_?????.npz")], default=-1) for i in range(n)])
        self.rows = [[] for _ in range(n)]
        self.frames = [[] for _ in range(n)]

    def decision(self, i, tick, scene, target, frame):
        self.rows[i].append((tick, scene, target, self.pool.submit(jpeg, frame.copy()), float(frame[::4, ::4].mean())))

    def frame(self, i, tick, pad, frame, babble=False):
        self.frames[i].append((tick, pad, self.pool.submit(cvjpeg, frame.copy()), babble))

    def close(self, i, outcome):
        self.saver.submit(self.save, self.rows[i], self.frames[i], self.path / f"e{i:02d}_{self.ep[i]:05d}.npz", outcome)
        self.rows[i], self.frames[i] = [], []
        self.ep[i] += 1

    def save(self, rows, frames, path, outcome):
        if not rows:
            return
        with open(path.with_suffix(".tmp"), "wb") as fh:
            self.write(rows, frames, fh, outcome)
        os.replace(path.with_suffix(".tmp"), path)

    def write(self, rows, frames, path, outcome):
        jp = [r[3].result() for r in rows]
        fj = [r[2].result() for r in frames]
        np.savez(path, tick=np.array([r[0] for r in rows], np.int32), scene=np.array([r[1] for r in rows], "U24"),
                 target=np.array([r[2] for r in rows], "U24"), dark=np.array([r[4] for r in rows], np.float32),
                 jpg=np.frombuffer(b"".join(jp), np.uint8), off=np.cumsum([0] + [len(x) for x in jp]),
                 film_tick=np.array([r[0] for r in frames], np.int32), film_pad=np.array([r[1] for r in frames] or np.zeros((0, 0)), np.int8), film_babble=np.array([r[3] for r in frames], bool),
                 film_jpg=np.frombuffer(b"".join(fj), np.uint8), film_off=np.cumsum([0] + [len(x) for x in fj]), outcome=np.array(json.dumps(outcome)),
                 **{k: np.array(v) for k, v in self.tags.items()})


def log(run, row):
    print(json.dumps(row), flush=True)
    with open(Path(run) / "log.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")


def fly(env, run, minutes, net, seed=0, episodes=0, film=4, stride=1, temperature=1.0, device="cuda", watch=None, eyes=None, ppo=None, task=None, save=None, save_every=20, delay=0, hold=0.0, babble=0.0, world=None, chain=None, refit=0.0, revise=0.0, keep=600, snap=10.0, pipe=False, base=None, explore=None):
    if pipe and (delay or hold):
        raise ValueError("pipe does not combine with delay or hold")
    if explore is not None and (delay or hold):
        raise ValueError("explore does not combine with delay or hold")
    pipe = pipe and hasattr(env, "send") and hasattr(env, "recv")
    run, dev, n = Path(run), torch.device(device), env.n
    buttons = getattr(env, "buttons", ())
    bab = Babble(n, env.factors, [b.startswith("C_") for b in buttons] + [False] * (len(env.factors) - 1 - len(buttons)), babble, seed) if babble else None
    assert tuple(net.buttons) == tuple(env.buttons), (net.buttons, env.buttons)
    eyes = eyes or Eyes(dev, env.frame_hw, batch_size=n)
    rec = Recorder(run, n, film, stride, {"policy": str(getattr(net, "path", "")), "temperature": temperature})
    gen = torch.Generator(dev).manual_seed(seed)
    pad = np.zeros((n, len(env.factors)), np.int64)
    pad[:, 0] = 12
    h = torch.zeros(1, n, net.cfg["hid"], device=dev)
    start = torch.tensor(pad[0, :1 + len(net.buttons)], device=dev)
    prev = start.repeat(n, 1)
    etick, done, lats, t0 = np.zeros(n, int), 0, [], time.time()
    hp, pending, fresh = h.clone(), None, True
    hb = torch.zeros(1, n, base.cfg["hid"], device=dev) if base is not None else None
    goal, ev, stage, total, fitted, snapped, revised = None, np.zeros(n, bool), np.zeros(n, int), 0, time.time(), time.time(), time.time()
    frames = env.step(pad)
    if pipe:
        d, frames = env.dones(), frames.copy()
    babbled = np.zeros(n, bool)
    queue, sent, lag, late = [pad.copy() for _ in range(delay)], pad.copy(), np.random.default_rng(seed + 1), np.zeros(n, bool)
    last = time.time()
    clock = {k: [] for k in ("see", "net", "rec", "step")}
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    try:
        while time.time() - t0 < minutes * 60 and not (episodes and done >= episodes) and not (run / "STOP").exists():
            c0 = time.perf_counter()
            if not pipe:
                d = env.dones()
            live = env.live()
            if watch:
                watch(env.telem(), d)
            if pipe:
                pad[d], pad[d, 0] = 0, 12
                sent = pad.copy()
                sent_babbled = babbled & ~d
                env.send(sent)
                prev = torch.as_tensor(sent[:, :1 + len(net.buttons)], device=dev)
            for i in np.flatnonzero(d):
                rec.close(i, {"ticks": int(etick[i])})
                etick[i], done = 0, done + 1
            dm = torch.as_tensor(d, device=dev)
            hpre, hppre = h, hp
            h, hp = h * ~dm[None, :, None], hp * ~dm[None, :, None]
            hb = hb * ~dm[None, :, None] if hb is not None else None
            prev = torch.where(dm[:, None], start, prev)
            seen = roundtrip(torch.from_numpy(frames).to(dev))
            patches, _ = eyes(seen)
            seen = seen.cpu().numpy()
            sync()
            c1 = time.perf_counter()
            tok = net.tokens(patches)
            confirmations = []
            if task:
                r, end, _ = task(env, seen, patches, d)
                if chain is not None:
                    out = chain(patches, seen, task.hud, end | d, live)
                    rc, ev, g, stage = out[:4]
                    confirmations = out[4] if len(out) == 5 else []
                    r, ev, goal = r + rc, ev | task.hud["star"], torch.as_tensor(g, device=dev)
            st, bt, v, h2 = net.step(tok, prev, goal, h)
            near = chain.phi >= 0.5 if chain is not None else np.ones(n, bool)
            fl = torch.as_tensor(getattr(net, "floor", 0.0) * near, device=dev, dtype=torch.float32)
            sy = torch.as_tensor(getattr(net, "stay", 0.0) * near, device=dev, dtype=torch.float32)
            act = net.sample(st, bt, temperature, gen, fl, prev, sy)
            own = None
            if base is not None:
                sb, bb, _, hb2 = base.step(base.tokens(patches), prev, None, hb)
                own = np.asarray(task.active(), bool) | (chain.free() if chain is not None else False)
                act = torch.where(torch.as_tensor(own, device=dev)[:, None], act, base.sample(sb, bb, temperature, gen))
            if world is not None:
                act = world(act, tok, patches, d, live, seen)
            exploring = np.zeros(n, bool)
            feats = None
            if explore is not None:
                feats = F.normalize(patches.float().mean(1), dim=-1).cpu().numpy()
                for i in range(n):
                    if d[i] or (not near[i] and explore.away[i] >= 5):
                        explore.abort(i)
                    if near[i] and not d[i] and live[i]:
                        explore.propose(i, feats[i])
                    a = explore.act(i)
                    if a is not None and not d[i] and live[i]:
                        act[i] = torch.as_tensor(a, device=dev, dtype=act.dtype)
                        exploring[i] = True
            sync()
            c2 = time.perf_counter()
            if ppo:
                extra = {} if pending is None or len(pending_tail) == 6 else {"imitate": pending_tail[6]}
                ready = pending is not None and ppo.add(*pending, r, end | d, *pending_tail[:2], goal=pending_tail[2], event=ev, h=pending_tail[3], floor=pending_tail[4], stay=pending_tail[5], **extra)
                for i, back, reward in confirmations:
                    if explore is not None:
                        explore.credit(i, back)
                    if ppo.late(i, back, reward):
                        ppo.keep(i, 600)
                    else:
                        log(run, {"late_missed": {"env": int(i), "back": int(back), "reward": float(reward)}})
                if ready:
                    stats = ppo.update(v)
                    fresh = True
                    if stats is not None:
                        log(run, {"minutes": round((time.time() - t0) / 60, 1), "update": ppo.updates} | stats | task.stats())
                        if save and ppo.updates % save_every == 0:
                            net.save(save)
                if pending is not None and chain is not None:
                    immediate = ev.copy()
                    for i, _, _ in confirmations:
                        immediate[i] = task.hud["star"][i]
                    for i in np.flatnonzero((immediate & ((stage >= 2) | task.hud["star"])) | ((np.asarray(task.hud["picks"]) > 0) & near)):
                        ppo.keep(i, keep)
                if fresh:
                    ppo.start(hpre, hppre)
                    fresh = False
                _, _, _, hp2 = ppo.prior.step(tok, prev, goal, hp)
                on = own if own is not None else np.asarray(task.active(), bool) | (stage >= 1)
                tail = (d.copy(), on & ~exploring, goal, h, fl, sy)
                pending, pending_tail = (tok, prev, act, logp(st, bt, act, fl, prev, sy), v), tail if explore is None else tail + (on | exploring,)
            pad[:] = 0
            pad[:, :act.shape[1]] = act.cpu().numpy()
            babbled = np.zeros(n, bool)
            if bab is not None and task is not None:
                pb, bo = bab(pad.copy())
                babbled = bo & np.asarray(task.active(), bool)
                pad[babbled] = pb[babbled]
                act = torch.as_tensor(pad[:, :act.shape[1]], device=dev, dtype=act.dtype)
            if explore is not None:
                for i in range(n):
                    explore.observe(i, feats[i], pad[i, :act.shape[1]], near[i], chain.phi[i])
            lv = torch.as_tensor(live, device=dev)
            h, prev = torch.where(lv[None, :, None], h2, h), torch.where(lv[:, None], act, prev)
            if base is not None:
                hb = torch.where(lv[None, :, None], hb2, hb)
            if ppo:
                hp = torch.where(lv[None, :, None], hp2, hp)
            for i in range(n):
                if live[i] and etick[i] % 10 == 0:
                    scene, target = task.label(i) if task else ("net", "")
                    target += f"k{stage[i]}" if chain is not None else ""
                    rec.decision(i, etick[i], scene, target, frames[i])
                if i < film and live[i] and etick[i] % stride == 0:
                    rec.frame(i, etick[i], (sent if pipe else pad)[i].copy(), frames[i], (sent_babbled if pipe else babbled)[i])
            etick += live
            total += int(live.sum())
            c4 = time.perf_counter()
            if delay or hold:
                queue.append(pad.copy())
                late = (lag.random(n) < hold) & ~d
                sent = np.where(late[:, None], sent, queue.pop(0))
            if pipe:
                frames = env.recv()
                d, frames = env.dones(), frames.copy()
            else:
                frames = env.step(sent if delay or hold else pad)
            for k, a, b in (("see", c0, c1), ("net", c1, c2), ("rec", c2, c4), ("step", c4, time.perf_counter())):
                clock[k].append(b - a)
            lat = env.latency_ms() if hasattr(env, "latency_ms") else None
            if lat is not None:
                lats.extend(lat[np.isfinite(lat)].tolist())
            if time.time() - last >= 60:
                last = time.time()
                row = {"minutes": round((last - t0) / 60, 1), "episodes": done, "ticks": int(etick.sum()), "total": total, "tps": round(total / (last - t0), 1)}
                if chain is not None:
                    row |= {"chain": chain.stats()}
                    if refit and last - fitted >= refit * 60:
                        fitted = last
                        chain.refit(block=False)
                    if revise and last - revised >= revise * 60:
                        revised = last
                        chain.revise()
                if explore is not None:
                    row["explore"] = explore.stats()
                if save and snap and last - snapped >= snap * 60:
                    snapped = last
                    ck = run / "ck"
                    ck.mkdir(exist_ok=True)
                    net.save(ck / f"policy_{round((last - t0) / 60):04d}.pt")
                    if explore is not None:
                        explore.save(run / "explore.pt")
                    if (run / "judge.pt").exists():
                        __import__("shutil").copy(run / "judge.pt", ck / f"judge_{round((last - t0) / 60):04d}.pt")
                if hasattr(env, "deadline_stats"):
                    row |= {"deadlines": env.deadline_stats(), "latency_ms": np.percentile(lats, [50, 99]).round(1).tolist() if lats else None}
                row |= {"loop_ms": {k: np.percentile(v, [50, 99, 100]).__mul__(1000).round(1).tolist() for k, v in clock.items() if v}}
                clock = {k: [] for k in clock}
                log(run, row | (task.stats() if task and not ppo else {}) | (world.stats() | watch.stats() if world is not None else {}))
    finally:
        for i in range(n):
            rec.close(i, {"ticks": int(etick[i]), "censored": True})
        rec.saver.shutdown()
        if world is not None and getattr(world, "record", None):
            for i in range(n):
                world.flush(i)
        if ppo and save:
            net.save(save)
    return {"episodes": done, "lat_ms": lats}
