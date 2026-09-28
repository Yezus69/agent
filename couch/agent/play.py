import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from couch.agent.ppo import logp
from couch.agent.signals import Eyes


def jpeg(rgb, quality=80):
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "JPEG", quality=quality)
    return b.getvalue()


def cvjpeg(rgb, quality=80):
    return cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def roundtrip(rgb):
    return cv2.imdecode(np.frombuffer(cvjpeg(rgb), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]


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

    def decision(self, i, tick, scene, target, frame, why, motion, extra=None):
        self.rows[i].append((tick, scene, target, self.pool.submit(jpeg, frame.copy()), float(frame[::4, ::4].mean()), why, motion, extra or {}))

    def frame(self, i, tick, pad, frame, babble=False, goal=None):
        self.frames[i].append((tick, pad, self.pool.submit(cvjpeg, frame.copy()), babble, goal))

    def close(self, i, outcome):
        self.saver.submit(self.save, self.rows[i], self.frames[i], self.path / f"e{i:02d}_{self.ep[i]:05d}.npz", outcome)
        self.rows[i], self.frames[i] = [], []
        self.ep[i] += 1

    def save(self, rows, frames, path, outcome):
        if rows:
            jp = [r[3].result() for r in rows]
            fj = [r[2].result() for r in frames]
            np.savez(path, tick=np.array([r[0] for r in rows], np.int32), scene=np.array([r[1] for r in rows], "U24"),
                     target=np.array([r[2] for r in rows], "U24"), dark=np.array([r[4] for r in rows], np.float32), why=np.array([r[5] for r in rows], np.int8),
                     motion=np.array([r[6] for r in rows], np.float32), jpg=np.frombuffer(b"".join(jp), np.uint8), off=np.cumsum([0] + [len(x) for x in jp]),
                     film_tick=np.array([r[0] for r in frames], np.int32), film_pad=np.array([r[1] for r in frames] or np.zeros((0, 0)), np.int8), film_babble=np.array([r[3] for r in frames], bool),
                     film_jpg=np.frombuffer(b"".join(fj), np.uint8), film_off=np.cumsum([0] + [len(x) for x in fj]), outcome=np.array(json.dumps(outcome)),
                     **({"film_goal": np.array([r[4] for r in frames], np.float32)} if frames and frames[0][4] is not None else {}),
                     **{k: np.array([r[7][k] for r in rows]) for k in rows[0][7]}, **{k: np.array(v) for k, v in self.tags.items()})


def log(run, row):
    print(json.dumps(row), flush=True)
    with open(Path(run) / "log.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")


def fly(env, run, minutes, net, seed=0, episodes=0, film=4, stride=1, temperature=1.0, device="cuda", watch=None, eyes=None, ppo=None, task=None, save=None, save_every=20, delay=0, hold=0.0, plan=None, H=120, babble=0.0, mpc=None):
    run, dev, n = Path(run), torch.device(device), env.n
    buttons = getattr(env, "buttons", ())
    bab = Babble(n, env.factors, [b.startswith("C_") for b in buttons] + [False] * (len(env.factors) - 1 - len(buttons)), babble, seed) if babble else None
    hist_tok, step = None, 0
    assert tuple(net.buttons) == tuple(env.buttons), (net.buttons, env.buttons)
    eyes = eyes or Eyes(dev, env.frame_hw, batch_size=n)
    rec = Recorder(run, n, film, stride, {"policy": str(getattr(net, "path", "")), "temperature": temperature})
    gen = torch.Generator(dev).manual_seed(seed)
    pool = ThreadPoolExecutor(8)
    pad = np.zeros((n, len(env.factors)), np.int64)
    pad[:, 0] = 12
    h = torch.zeros(1, n, net.hdim, device=dev)
    start = torch.tensor(pad[0, :1 + len(net.buttons)], device=dev)
    prev = start.repeat(n, 1)
    etick, done, lats, t0 = np.zeros(n, int), 0, [], time.time()
    hp, pending, fresh = h.clone(), None, True
    frames = env.step(pad)
    queue, sent, lag, late = [pad.copy() for _ in range(delay)], pad.copy(), np.random.default_rng(seed + 1), np.zeros(n, bool)
    last = time.time()
    clock = {k: [] for k in ("see", "net", "task", "rec", "step")}
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    try:
        while time.time() - t0 < minutes * 60 and not (episodes and done >= episodes) and not (run / "STOP").exists():
            c0 = time.perf_counter()
            d, live = env.dones(), env.live()
            if watch:
                watch(env.telem(), d)
            for i in np.flatnonzero(d):
                rec.close(i, {"ticks": int(etick[i])})
                etick[i], done = 0, done + 1
            dm = torch.as_tensor(d, device=dev)
            hpre, hppre = h, hp
            h, hp = h * ~dm[None, :, None], hp * ~dm[None, :, None]
            prev = torch.where(dm[:, None], start, prev)
            seen = np.stack(list(pool.map(roundtrip, frames)))
            patches, _ = eyes(seen)
            sync()
            c1 = time.perf_counter()
            tok = net.tokens(patches)
            driving = np.zeros(n, bool)
            if task:
                r, end, on = task(env, seen, patches, d)
            goal, gmap = (torch.as_tensor(x, device=dev) for x in task.inputs()) if hasattr(task, "inputs") else (None, None)
            st, bt, v, h2 = net.step(tok, prev, goal, h, gmap)
            act = net.sample(st, bt, temperature, gen)
            if mpc is not None:
                mpc.observe(seen, task.fu, task.fv, task.seen, pad, d)
                aim = task.decoy if task.shuffle else task.goal
                base = task.decoy if task.shuffle else getattr(task, "ground", aim)
                act, _ = mpc(act, tok, [g if task.on[i] and g is not None else None for i, g in enumerate(aim)], [task.verbs[v] for v in task.verb], ground=base)
            if hasattr(task, "acted"):
                act = task.acted(act)
            if plan is not None and hist_tok is None:
                hist_tok, hist_prev, hist_act = (torch.zeros((H,) + tuple(x.shape), device=dev, dtype=x.dtype) for x in (tok, prev, act))
                hist_h, hist_tick = torch.zeros(H, n, h.shape[-1], device=dev), torch.full((H, n), -1, device=dev)
            sync()
            c2 = time.perf_counter()
            if task and plan is not None:
                act, driving = plan(act, frames, patches, d, on)
                r = r + plan.pay
            sync()
            c3 = time.perf_counter()
            if ppo:
                if pending is not None and ppo.add(*pending, r, end | d, *pending_tail):
                    stats = ppo.update(v)
                    fresh = True
                    log(run, {"minutes": round((time.time() - t0) / 60, 1), "update": ppo.updates} | stats | task.stats() | (plan.stats() if plan is not None else {}))
                    if save and ppo.updates % save_every == 0:
                        net.save(save)
                if fresh:
                    ppo.start(hpre, hppre)
                    fresh = False
                _, _, _, hp2 = ppo.prior.step(tok, prev, goal, hp, gmap)
                on = np.asarray(task.active(), bool).copy() & ~driving
                pending, pending_tail = (tok, prev, act, logp(st, bt, act), v), (d.copy(), on, goal, gmap)
                if plan is not None:
                    k = step % H
                    hist_tok[k], hist_prev[k], hist_act[k], hist_h[k], hist_tick[k] = tok, prev, act, hpre[0], torch.as_tensor(etick, device=dev)
                    hist_tick[k][torch.as_tensor(~live, device=dev)] = -1
                    step += 1
                    while plan.confirmed:
                        i, t0s, t1s = plan.confirmed.pop()
                        m = (hist_tick[:, i] >= t0s) & (hist_tick[:, i] <= t1s)
                        if m.sum() >= 4:
                            order = torch.argsort(hist_tick[m, i])
                            ppo.add_demo(hist_tok[m][order][:, i:i + 1], hist_prev[m][order][:, i:i + 1], hist_act[m][order][:, i:i + 1], hist_h[m][order][:1, i:i + 1])
            pad[:] = 0
            pad[:, :act.shape[1]] = act.cpu().numpy()
            babbled = np.zeros(n, bool)
            if bab is not None and task is not None:
                pb, bo = bab(pad.copy())
                babbled = bo & np.asarray(getattr(task, "live", task.active()), bool)
                pad[babbled] = pb[babbled]
                act = torch.as_tensor(pad[:, :act.shape[1]], device=dev, dtype=act.dtype)
            lv = torch.as_tensor(live, device=dev)
            h, prev = torch.where(lv[None, :, None], h2, h), torch.where(lv[:, None], act, prev)
            if ppo:
                hp = torch.where(lv[None, :, None], hp2, hp)
            for i in range(n):
                if live[i] and etick[i] % 10 == 0:
                    scene, target = task.label(i) if task and hasattr(task, "label") else ("net", "")
                    rec.decision(i, etick[i], scene, target + (plan.label(i) if plan is not None else ""), frames[i], 0, 0.0, task.extra(i) if hasattr(task, "extra") else None)
                if i < film and live[i] and etick[i] % stride == 0:
                    rec.frame(i, etick[i], pad[i].copy(), frames[i], babbled[i], goal=list(task.extra(i).values()) if hasattr(task, "extra") else None)
            etick += live
            c4 = time.perf_counter()
            if delay or hold:
                queue.append(pad.copy())
                late = (lag.random(n) < hold) & ~d
                sent = np.where(late[:, None], sent, queue.pop(0))
            frames = env.step(sent if delay or hold else pad)
            for k, a, b in (("see", c0, c1), ("net", c1, c2), ("task", c2, c3), ("rec", c3, c4), ("step", c4, time.perf_counter())):
                clock[k].append(b - a)
            lat = env.latency_ms() if hasattr(env, "latency_ms") else None
            if lat is not None:
                lats.extend(lat[np.isfinite(lat)].tolist())
            if time.time() - last >= 60:
                last = time.time()
                row = {"minutes": round((last - t0) / 60, 1), "episodes": done, "ticks": int(etick.sum())}
                if hasattr(env, "deadline_stats"):
                    row |= {"deadlines": env.deadline_stats(), "latency_ms": np.percentile(lats, [50, 99]).round(1).tolist() if lats else None}
                row |= {"loop_ms": {k: np.percentile(v, [50, 99, 100]).__mul__(1000).round(1).tolist() for k, v in clock.items() if v}}
                clock = {k: [] for k in clock}
                log(run, row | (task.stats() | (plan.stats() if plan is not None else {}) | (mpc.stats() if mpc is not None else {}) if task and not ppo else {}))
    finally:
        for i in range(n):
            rec.close(i, {"ticks": int(etick[i]), "censored": True})
        rec.saver.shutdown()
        pool.shutdown()
        if ppo and save:
            net.save(save)
    return {"episodes": done, "lat_ms": lats}


def play(env, run, minutes, seed=0, episodes=0, film=4, shuffle=False, lam=1.0, eps=0.1, device="cuda", watch=None, stride=5, babble=0.0, course=None):
    from couch.agent.pursuit import Body, Pursuit, pooled

    run, dev = Path(run), torch.device(device)
    n = env.n
    eyes = Eyes(dev, env.frame_hw, batch_size=n)
    body = Body(run / "mind" / "body", dev)
    pol = Pursuit(body, n, seed, lam=lam, eps=eps, shuffle=shuffle)
    rec = Recorder(run, n, film, stride, getattr(course, "tags", None))
    extra = getattr(course, "info", lambda i, on: {})
    buttons = getattr(env, "buttons", ())
    bab = Babble(n, env.factors, [b.startswith("C_") for b in buttons] + [False] * (len(env.factors) - 1 - len(buttons)), babble, seed)
    torch.manual_seed(seed)
    pad = np.zeros((n, len(env.factors)), np.int64)
    pad[:, 0] = 12
    etick, done, lats, t0 = np.zeros(n, int), 0, [], time.time()
    deep, on = np.zeros(n, bool), np.zeros(n, bool)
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
            act, info = pol.act(pooled(patches, cls, env.frame_hw), live, frames)
            pad[:] = 0
            pad[:, :act.shape[1]] = act
            pad[:], babbled = bab(pad)
            if course is not None:
                was, deep = deep, live & (np.array(pol.scene) == body.plan["scenes"][0]["name"])
                on = deep & ~pol.text.cpu().numpy()
                if (on | (deep & ~was)).any():
                    cp = course(frames, patches, on, deep & ~was)
                    pad[on] = 0
                    pad[on, :cp.shape[1]] = cp[on]
                    babbled &= ~on
            for i in np.flatnonzero(info["decide"]):
                rec.decision(i, etick[i], pol.scene[i], pol.target[i], frames[i], info["why"][i], info["motion"][i], extra(i, on[i]))
            for i in range(min(film, n)):
                if live[i] and etick[i] % stride == 0:
                    rec.frame(i, etick[i], pad[i].copy(), frames[i], babbled[i])
            etick += live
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
                log(run, row | getattr(course, "stats", dict)())
    finally:
        for i in range(n):
            rec.close(i, {"ticks": int(etick[i]), "censored": True})
        rec.saver.shutdown()
    return {"episodes": done, "lat_ms": lats}
