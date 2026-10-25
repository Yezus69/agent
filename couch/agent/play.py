import collections
import contextlib
import copy
import inspect
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from couch.agent.attempts import Attempts, number as att_number
from couch.agent.chain import EX, EY
from couch.agent.motor import ACK, ATTEMPT_OK, BACK, DEALT, DEATH, ENTRY, EXIT, FADE, HIT, MILESTONE, THUMB
from couch.agent.novelty import jpeg
from couch.agent.player import toward
from couch.agent.scorer import ACTIVE, ROW, XP
from couch.agent.sense import HIT, outcome as cut
from couch.agent.policy import counters, start_pad
from couch.agent.replay import store
from couch.perception.encoder import Eyes

PIECE, KEY = 9000, 600
EVERY, SHOW, MISS, RATE = 50, 24, 100.0, (1 / 60, 1 / 6)


def dump(path, **cols):
    with open(path.with_suffix(".tmp"), "wb") as fh:
        np.savez(fh, **cols)
    os.replace(path.with_suffix(".tmp"), path)


class Recorder:
    def __init__(self, run, n, film, stride=1, keep=40):
        self.path, self.stars, self.now = Path(run) / "episodes", Path(run) / "stars", Path(run) / "now"
        self.path.mkdir(parents=True, exist_ok=True)
        self.now.mkdir(exist_ok=True)
        self.keys = [[] for _ in range(n)]
        self.film, self.stride, self.keep, self.off = film, stride, keep, False
        self.saver = ThreadPoolExecutor(1)
        self.ep = np.array([1 + max([int(p.stem.split("_")[1]) for p in self.path.glob(f"e{i:02d}_?????.npz")], default=-1) for i in range(n)])
        self.rows, self.frames = [[] for _ in range(n)], [[] for _ in range(n)]

    def add(self, i, tick, label, pad, jpg):
        if self.off:
            return
        if tick % 10 == 0:
            self.rows[i].append((tick, label, jpg))
        if tick % KEY == 0:
            self.keys[i] = self.keys[i][-2:] + [(tick, jpg)]
            self.saver.submit(dump, self.now / f"e{i:02d}.npz", tick=np.array([t for t, _ in self.keys[i]], np.int32), jpg=np.frombuffer(b"".join(j for _, j in self.keys[i]), np.uint8),
                              off=np.cumsum([0] + [len(j) for _, j in self.keys[i]]))
            rows = list(self.rows[i])
            self.saver.submit(dump, self.now / f"e{i:02d}_open.npz", tick=np.array([r[0] for r in rows], np.int32), jpg=np.frombuffer(b"".join(r[2] for r in rows), np.uint8),
                              off=np.cumsum([0] + [len(r[2]) for r in rows]))
        if i < self.film and tick % self.stride == 0:
            self.frames[i].append((tick, pad.copy(), jpg))

    def close(self, i, outcome):
        rows, frames, path = self.rows[i], self.frames[i], self.path / f"e{i:02d}_{self.ep[i]:05d}.npz"
        self.rows[i], self.frames[i], self.ep[i] = [], [], self.ep[i] + 1
        if rows:
            self.saver.submit(self.save, rows, frames, path, outcome, i)

    def save(self, rows, frames, path, outcome, i):
        jp, fj = [r[2] for r in rows], [r[2] for r in frames]
        dump(path, tick=np.array([r[0] for r in rows], np.int32), scene=np.array([r[1] for r in rows], "U24"), target=np.array(["" for _ in rows], "U24"),
             jpg=np.frombuffer(b"".join(jp), np.uint8), off=np.cumsum([0] + [len(x) for x in jp]), film_tick=np.array([r[0] for r in frames], np.int32),
             film_pad=np.array([r[1] for r in frames] or np.zeros((0, 0)), np.int8), film_jpg=np.frombuffer(b"".join(fj), np.uint8),
             film_off=np.cumsum([0] + [len(x) for x in fj]), outcome=np.array(json.dumps(outcome)))
        (self.now / f"e{i:02d}_open.npz").unlink(missing_ok=True)
        for old in sorted(self.path.glob(f"e{i:02d}_?????.npz"))[:-self.keep]:
            old.unlink(missing_ok=True)

    def star(self, replay, i, a, z):
        self.stars.mkdir(exist_ok=True)
        self.saver.submit(lambda: dump(self.stars / f"e{i:02d}_{z:09d}.npz", **replay.life(i, a, z)))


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


def bodies(spec, n):
    spec, i = str(spec).strip(), np.arange(n)
    if spec in ("", "none", "all"):
        return i >= 0 if spec == "all" else i < 0
    if spec in ("even", "odd"):
        return i % 2 == (spec == "odd")
    m = i < 0
    m[[int(b) for b in spec.split(",")]] = True
    return m


def log(run, row):
    try:
        print(json.dumps(row), flush=True)
        with open(Path(run) / "log.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
    except OSError:
        pass


def fly(env, run, minutes, net, reward, novelty=None, learner=None, replay=None, review=None, goals=False, task_envs=None, pick=0, direct=0.0, commit=1, near=256, shuffle_goals=False,
        min_ratio=0.0, save=None, seed=0, film=4, stride=1, pipe=True, retain=40, disk_min=10.0, watch=None, snap=10.0, spent=0.0, labels=None, words=None, rotate=0, blank=0, hz=0.0, reached=0.02, cycle=(), period=6000, device="cuda"):
    run, dev, n = Path(run), torch.device(device), env.n
    pipe = pipe and hasattr(env, "send")
    eyes, rec, gen, pool = Eyes(dev, env.frame_hw, batch_size=n), Recorder(run, n, film, stride, retain), torch.Generator(dev).manual_seed(seed), ThreadPoolExecutor(8)
    flushing, pending = ThreadPoolExecutor(1), None
    if replay is not None:
        replay.tokens = net.tokens
        if replay.ledger is not None:
            reward.L[:] = replay.ledger
    start = np.array(start_pad(env.factors))
    pad, h = np.tile(start, (n, 1)), torch.zeros(1, n, net.cfg["hid"], device=dev)
    prev, own = torch.as_tensor(pad, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
    ctl = Goals(n, np.arange(n) < (n // 2 if task_envs is None else task_envs), net.d, net.z, novelty if goals else None, near, shuffle_goals, device=dev)
    lock = learner.lock if learner is not None else contextlib.nullcontext()
    lives = total = 0
    tick, hour = replay.head if replay is not None else 0, int(spent // 3600)
    first = tick
    etick, held = np.zeros(n, int), np.zeros(n, int)
    sums = {"r_obj": 0.0, "r_int": 0.0, "reached": 0.0}
    fixed = np.array([words.ids([p])[0] if p else -1 for p in cycle]) if cycle else None
    ready = bool(net.tokens.ready)
    t0 = last = snapped = time.time()

    def keep(wait=False):
        nonlocal hour, pending
        if pending is not None:
            if not wait and not pending.done():
                return
            pending.result()
        reward.save()
        nv = copy.deepcopy(novelty.state()) if novelty is not None else None
        if learner is not None:
            with learner.busy:
                twin, state = copy.deepcopy(learner.net), learner.state()
        seconds = spent + time.time() - t0
        saved_labels = copy.deepcopy(review.state() if review is not None else labels)
        clock = {"tick": tick, "seconds": seconds}
        hourly = seconds // 3600 > hour
        hour = int(seconds // 3600)

        def persist():
            if nv is not None:
                store(nv, run / "novelty.pt")
            if learner is not None:
                twin.save(save, labels=saved_labels, learner=state, clock=clock)
                if hourly:
                    (run / "ck").mkdir(exist_ok=True)
                    shutil.copyfile(save, run / "ck" / f"policy_{round(seconds / 60):04d}.pt")
                replay.save(run / "replay.pt")

        pending = flushing.submit(persist)
        if wait:
            pending.result()

    def credit(r):
        payments = reward.late + [(int(e), tick, float(r[e])) for e in np.flatnonzero(r)]
        paid = replay.settle(payments, reward.L)
        reward.late = []
        for (e, t, p), at in zip(payments, paid):
            if at == -1:
                log(run, {"expired_payment_env": int(e), "tick": int(t), "value": float(p)})
            elif p > 0:
                rec.star(replay, e, t - PIECE + 1, t)

    frames = env.step(pad).copy()
    d = env.dones()
    if review is not None:
        review.ring = replay
    if learner is not None:
        learner.bank = (novelty.frozen, novelty.protos[:novelty.size].clone(), novelty.tau)
        learner.begin()
    try:
        while time.time() - t0 < minutes * 60 and not (run / "STOP").exists():
            if pending is not None and pending.done():
                pending.result()
            if not pipe:
                d = env.dones()
            live, enc, tel = env.live(), pool.map(jpeg, frames), env.telem() if watch else None
            if pipe:
                pad[d] = start
                env.send(pad)
            dm = torch.as_tensor(d, device=dev)
            h = h * ~dm[None, :, None]
            prev = torch.where(dm[:, None], torch.as_tensor(start, device=dev), torch.as_tensor(pad, device=dev) if pipe else prev)
            patches, cls = eyes(frames)
            r, counts, _ = reward(frames, d, tick)
            piece = d | (etick >= PIECE)
            sums["r_obj"] += float(r.sum()) + sum(p for _, _, p in reward.late)
            ri = novelty(cls, d, d) if novelty is not None else torch.zeros(n, device=dev)
            sums["r_int"] += ri.sum()
            jp = list(enc)
            if watch:
                watch(tel, piece)
            for i in np.flatnonzero(piece):
                rec.close(i, {"ticks": int(etick[i])})
            etick[piece], lives = 0, lives + int(d.sum())
            if review is not None:
                review.offer(jp, cls, reward.L, tick, d, spent + time.time() - t0)
            fresh = not ready and net.tokens.offer(patches)
            if fresh:
                ready, h = True, h * 0
                if learner is not None:
                    learner.net.tokens.load_state_dict(net.tokens.state_dict())
                    keep(wait=True)
            tok = net.tokens.encode(patches) if ready else None
            g, mode = ctl(dm)
            cnt = counters(counts).to(dev)
            if review is not None:
                review.command[d] = -1
            cmd = review.command if review is not None else np.full(n, -1)
            shown = np.where(np.arange(n) >= n - rotate, np.roll(cmd, rotate), np.where(np.arange(n) >= n - rotate - blank, -1, cmd))
            shown = torch.as_tensor(shown if fixed is None else fixed[(np.arange(n) + (tick - first) // period) % len(fixed)], device=dev)
            vec = words.vectors if words is not None else ()
            if (shown >= len(vec)).any():
                raise ValueError(f"Command phrase ID {int(shown.max())} exceeds loaded vocabulary ({len(vec)} phrases); restore words.pt")
            text, told = torch.where((shown >= 0)[:, None], vec[shown.clamp_min(0)].float(), 0.0) if len(vec) else None, (shown >= 0) & (mode == 2)
            if text is not None:
                text = text * told[:, None]
            with lock, torch.no_grad():
                h2 = net.step(net.tokens.decode(tok) if ready else torch.zeros(n, *net.grid, net.cfg["k"], device=dev), prev, cnt, h)
                c = net.ctx(g, mode, text)
                act = net.act(h2[0], c, mode, prev, gen, pick)
                mine = net.act(h2[0], c, mode, prev, gen) if pick else act
                if text is not None and told.any() and fixed is None:
                    done = told & (net.value(net.q(h2[0], act, net.ctx(g * 0, torch.ones_like(mode), text))).amin(-2)[:, 1] > -reached) & (torch.arange(n, device=dev) < n - rotate)
                    review.command[done.cpu().numpy()] = -1
                    sums["reached"] += float(done.sum())
            due = (held <= 0) | d | ~live
            held = np.where(due, commit, held) - 1
            lv, dt = torch.as_tensor(live, device=dev), torch.as_tensor(due, device=dev)
            if pick:
                own = torch.where(dt, torch.rand(n, device=dev, generator=gen) < direct, own)
            act = torch.where(lv[:, None], torch.where(own[:, None], mine, torch.where(dt[:, None], act, prev)), prev)
            pad = act.cpu().numpy()
            if not pipe:
                frames = env.step(pad).copy()
            if ready and replay is not None:
                replay.add(tick, tok, cls, env.executed_actions() if hasattr(env, "executed_actions") else act, cnt, dm | fresh, np.zeros(n), ri, h[0], torch.where(told, shown, -1).int(), jp)
                credit(r)
            h, prev = torch.where(lv[None, :, None], h2, h), act
            for i in np.flatnonzero(live):
                rec.add(i, etick[i], f"c{counts[i, 0]}s{counts[i, 1]}", pad[i], jp[i])
            etick += live
            total += int(live.sum())
            tick += 1
            if hz:
                time.sleep(max(0.0, t0 + (tick - first) / hz - time.time()))
            if learner is not None:
                if tick % 100 == 0:
                    learner.bank = (novelty.frozen, novelty.protos[:novelty.size].clone(), novelty.tau)
                while learner.behind(min_ratio):
                    time.sleep(0.002)
            if pipe:
                frames, d = env.recv().copy(), env.dones()
            if time.time() - last >= 60:
                last = time.time()
                free = shutil.disk_usage(run).free / 2 ** 30
                rec.off = free < disk_min
                if ready and replay is not None:
                    replay.save(run / "replay.pt", wait=False)
                row = {"minutes": round((spent + last - t0) / 60, 1), "tick": tick, "lives": lives, "total": total, "tps": round(total / (last - t0), 1), "disk_free_gb": round(free, 1)}
                row |= {k: round(float(v), 3) for k, v in sums.items()} | reward.stats() | ctl.stats() | (learner.stats() if learner is not None else {})
                row |= {"cells": novelty.size, "merged": novelty.merged, "phi_loss": novelty.loss} if novelty is not None else {}
                if review is not None:
                    review.coach(spent + last - t0, int(reward.L.clip(min=0).sum()))
                    row |= review.stats()
                if hasattr(env, "deadline_stats"):
                    row["deadlines"] = env.deadline_stats()
                sums = {k: 0.0 for k in sums}
                log(run, row)
                reward.save()
                if save and last - snapped >= snap * 60:
                    snapped = last
                    keep()
    finally:
        if learner is not None:
            learner.close()
        if review is not None:
            review.close()
        reward.drain()
        if ready and replay is not None:
            credit(np.zeros(n))
        for i in range(n):
            rec.close(i, {"ticks": int(etick[i]), "censored": True})
        rec.saver.shutdown()
        pool.shutdown()
        if pending is not None:
            pending.result()
        keep()
        flushing.shutdown()
        if pending is not None:
            pending.result()
        if replay is not None:
            replay.writer.submit(lambda: None).result()
            if replay.error is not None:
                raise replay.error
    return {"lives": lives, "ticks": tick}


def outcome_log(run, store, rows, wm=None, world=None):
    if not rows:
        return
    if world is not None:
        world.events(rows)
    with open(run / "events.jsonl", "a") as fh:
        for env, kind, bit, tick, back in rows:
            for x in (store, wm):
                if x is not None and hasattr(x, "mark"):
                    x.mark(env, back, bit, "ms" if kind in ("milestone", "attempt_ok") else "ev")
            fh.write(json.dumps({"tick": tick - back, "row_tick": tick - back, "seen": tick, "env": env, "kind": kind}) + "\n")


def outcomes(pointer, tick, sense=None):
    rows = []
    for env, why, t in getattr(pointer, "ended", ()):
        if why == "enter":
            rows.append((int(env), "entry", ENTRY, tick, 0))
        elif why in ("fade", "exit"):
            why = "exit" if why == "exit" or t - pointer.exiting[env] <= 150 else "fade"
            bit = cut(why, None if sense is None else sense.died(env))
            if bit & DEATH:
                rows.append((int(env), "death", bit, tick, int(min(BACK, max(tick - pointer.faded[env], 0)))))
            else:
                rows.append((int(env), "exit" if bit & EXIT else "fade", bit, tick, 0))
    if hasattr(pointer, "ended"):
        pointer.ended.clear()
    for env, kind, back in getattr(pointer, "effects", ()):
        rows.append((int(env), kind, MILESTONE if kind == "milestone" else DEALT, tick, int(back)))
    if hasattr(pointer, "effects"):
        pointer.effects.clear()
    return rows


def drive(env, run, minutes, tokens, foot, flow, dyn, pointer=None, labels=None, learner=None, seed=0, film=4, hz=0.0, watch=None, samples=256, save=None, still=True, store=None, reader=None, study=None, ground=None, dodge=False, avoid=False, support=0.0, afloat=(), eps=0.0, jitter=0, harm=None, sense=None, keep=0.0, fast=0, student=None, starm=None, device="cuda", outcome=None,
          verifier=None, ask_floor=0.0, tick0=0, crl=None, luna=None, ents=None, loop=None, act=(), hands3d=None, world=None):
    from couch.agent.motor import Asks, Chunks, Planner, Program, Ring, onehot, subgoal
    run, dev, n = Path(run), torch.device(device), env.n
    run.mkdir(parents=True, exist_ok=True)
    eyes, rec, pool = Eyes(dev, env.frame_hw, batch_size=n), Recorder(run, n, film, 1, 40), ThreadPoolExecutor(8)
    if loop is not None and getattr(loop, "proto", None) is not None:
        from couch.perception.prototype import Look
        loop.look = Look(eyes.encoder.model, dev, loop.proto.k, loop.proto.lo, loop.proto.out)
    chunks, prog, asks, gk = Chunks(n, env.factors, seed), Program(n, jitter=jitter, neutral=env.factors[0] // 2, seed=seed), Asks(n, dev, env.frame_hw), Asks(n, dev, env.frame_hw)
    plan = Planner(n, chunks, samples, support=support, eps=eps, seed=seed, keep=keep)
    plan.score = crl
    if outcome is not None:
        outcome.bind(plan, dyn)
        outcome.start()
    start = np.array(start_pad(env.factors))
    pads, hist = np.tile(start, (n, 1)), np.tile(start, (2, n, 1))
    remap = getattr(env, "remap", None)
    ahist = hist.copy()
    tok3 = foot3 = ent = ent0 = carried = None
    goal, has, close, left = torch.zeros(n, 2, device=dev), np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int)
    psi, frame, lift, ring = torch.zeros(n, dyn.h0.out_features, device=dev), np.zeros(n, bool), np.zeros(n, bool), Ring(n, dev)
    gtok, gfoot = torch.zeros(n, 15, 20, 64, dtype=torch.int8, device=dev), torch.zeros(n, 5, device=dev)
    H, W = env.frame_hw
    rim = {"left": (0.0, H / 2), "right": (W - 1.0, H / 2), "top": (W / 2, 0.0), "bottom": (W / 2, H - 1.0)}
    stats = {"arrived": 0, "goals": 0, "dropped": 0, "offscreen": 0, "cuts": 0, "plans": 0, "programs": 0, "found": 0, "reached": 0, "holds": 0, "hazards": 0}
    intent, follow, haz, hlive, hage = [None] * n, np.zeros(n, bool), torch.zeros(n, 8, 2, device=dev), torch.zeros(n, 8, device=dev), np.zeros(n, int)
    qpt, queue, iage = torch.zeros(n, 2, device=dev), [[] for _ in range(n)], np.zeros(n, int)
    arm, armrng = np.ones(n, int), np.random.default_rng(seed + 41)
    pending, mids, vec = [], {}, {}

    calm, edge, wasprog, offside = np.zeros(n, int), np.full(n, -1), np.zeros(n, bool), np.zeros(n, bool)
    names = list(getattr(env, "buttons", ()))
    own = np.array([b in act for b in names]) if act else np.ones(len(env.factors) - 1, bool)
    allow = np.tile(own, (n, 1))
    gap, fhist, held, heldat = np.zeros(n), torch.zeros(n, 10, 2, device=dev), [None] * n, np.zeros(n, int)
    freet, cutat, cuts, lastjump = np.zeros(n, int), np.full(n, -1), np.zeros(n, bool), np.zeros(n)
    sides = ("left", "right", "top", "bottom")
    live = pointer is not None and not getattr(pointer, "instant", False)
    report = pointer.report if hasattr(pointer, "report") else (lambda i, what: None)
    told = (lambda i, phrase, kind, secs=0.0: pointer.attempt(phrase, kind, secs, env=i)) if hasattr(pointer, "attempt") else (lambda i, phrase, kind, secs=0.0: None)
    attempt = told if world is None else (lambda i, phrase, kind, secs=0.0: (world.attempt(i, phrase, kind), told(i, phrase, kind, secs)))
    same = pointer.same if hasattr(pointer, "same") else (lambda a, b: a == b)
    mtick, claims, dark, evt, flo = np.full(n, -10 ** 9), {}, np.zeros(n, int), np.full(n, -10 ** 9), np.full(n, -10 ** 9)
    watchfades = verifier is not None or bool(ask_floor)
    if verifier is not None:
        stats |= {"claims": 0, "verified": 0, "verified_stars": 0, "milestones": 0}
    if ask_floor:
        stats["floored"] = 0

    def tlog(kind, i, **kw):
        with open(run / "experiments.jsonl", "a") as fh:
            fh.write(json.dumps({"kind": kind, "env": int(i), "tick": tick} | kw) + "\n")

    def claim(i, t, kind, place, expect, fid, *rest):
        cid = verifier.claim(i, t, kind, place or "", expect, fid=fid)
        claims[cid] = (kind, fid, *rest)
        stats["claims"] += 1
        tlog("claim", i, cid=str(cid), claim=kind, place=place, expect=expect)
    frames = env.step(pads).copy()
    d = env.dones()
    tick, t0, last, started = outcome.tick + 1 if outcome is not None else tick0, time.time(), time.time(), False
    first_tick = tick
    try:
        while time.time() - t0 < minutes * 60 and not (run / "STOP").exists():
            tel = env.telem() if watch is not None else None
            pads[d] = start
            hist[1] = pads
            env.send(pads)
            if remap is not None:
                from couch.adapter.remap import apply as remapped
                ahist[1] = remapped(pads, remap.maps, remap.abz)
            else:
                ahist[1] = pads
            if outcome is not None:
                outcome.submitted(pads, env.late_actions() if hasattr(env, "late_actions") else np.zeros(n, bool), env.submitted_sequences() if hasattr(env, "submitted_sequences") else None)
                if hasattr(env, "executed_actions"):
                    hist[1] = env.executed_actions()
            jp = list(pool.map(jpeg, frames))
            patches, _ = eyes(frames)
            has &= ~d
            prog.reset(d)
            asks.void(d)
            gk.void(d)
            ring.void(d)
            hlive[torch.as_tensor(d, device=dev)] = 0
            follow &= ~d
            for i in np.flatnonzero(d):
                plan.best[i], held[i], intent[i], queue[i] = None, None, None, []
                if ground is not None:
                    ground.fut[i] = None
                if pointer is not None:
                    pointer.drop(i)
                evt[i] = tick
            if watchfades:
                lum = frames[:, ::4, ::4].reshape(n, -1).mean(1)
                dark = np.where((lum < 24) | (lum > 250), dark + 1, 0)
                for i in np.flatnonzero(dark == 5):
                    evt[i] = tick
                    if verifier is not None and hasattr(pointer, "in_course") and pointer.in_course(i):
                        claim(i, tick - 5, "star", intent[i], "a star was collected: the star dance played, then the screen faded", None, None, intent[i], None)
            if verifier is not None:
                verifier.feed(tick, jp)
            new = chunks.step().copy()
            if not bool(tokens.ready):
                tokens.offer(patches)
            if bool(tokens.ready):
                tok = tokens.encode(patches)
                dm = torch.as_tensor(d, device=dev)
                tok3 = tok[:, None].repeat(1, 3, 1, 1, 1) if tok3 is None else torch.where(dm[:, None, None, None, None], tok[:, None], torch.cat([tok3[:, 1:], tok[:, None]], 1))
                f = foot(tok3, torch.from_numpy(frames).to(dev))
                foot3 = f[:, None].repeat(1, 3, 1) if foot3 is None else torch.where(dm[:, None, None], f[:, None], torch.cat([foot3[:, 1:], f[:, None]], 1))
                if ents is not None:
                    ent0, ent = ent, ents.step(frames, patches, tok, d)
                    if crl is not None:
                        crl.see(ent)
                    stats["tracks"], stats["ent_lag"] = float((ent[:, :, 10] > 0).sum(1).mean()), ents.stats["det_lag"]
                prev = torch.as_tensor(hist.transpose(1, 0, 2), device=dev)
                phys = torch.as_tensor(ahist.transpose(1, 0, 2), device=dev) if remap is not None else prev
                ec = torch.as_tensor(np.asarray(ent0, np.float32)[..., EX:EY + 1] if ent0 is not None else np.zeros((n, 8, 2), np.float32), device=dev)
                moved, vis = flow.carry(torch.cat([goal[:, None], asks.pts, gk.pts, haz, qpt[:, None], ec] + ([foot3[:, -2, None, :2]] if world is not None else []), 1), tok3[:, 1], tok3[:, 2], phys)
                goal, haz, qpt, carried = moved[:, 0], moved[:, 601:609], moved[:, 609], moved[:, 610:618]
                still_cam = ((moved[:, 1:301] - asks.pts).norm(dim=-1).mean(1) < 1.0).cpu().numpy()
                calm = np.where(still_cam, calm + 1, 0)
                asks.update(moved[:, 1:301], vis[:, 1:301])
                gk.update(moved[:, 301:601], vis[:, 301:601])
                hage += 1
                hlive[torch.as_tensor(hage > 30, device=dev)] = 0
                jump = (1 - torch.nn.functional.cosine_similarity(tok3[:, 1].float().flatten(1), tok3[:, 2].float().flatten(1), dim=1)).cpu().numpy()
                cuts, lastjump = (lastjump > 0.35) & (jump < 0.15) & ~d, jump
                cutat[cuts] = tick
                evt[cuts] = tick
                hlive[torch.as_tensor(cuts, device=dev)] = 0
                for i in np.flatnonzero(cuts & np.array([h is not None for h in held])):
                    held[i] = None
                    report(i, "the camera cut to a new view, so a waiting instruction decided on the old view was dropped")
                for i in np.flatnonzero(cuts & has & (edge < 0)):
                    report(i, "the camera cut to a new view, so the target was dropped" + (f"; the controller looks for '{intent[i]}' on the new view" if intent[i] else "; decide again from the new frames"))
                    has[i], frame[i], lift[i], follow[i] = False, False, False, False
                    prog.arm(i, None)
                    stats["cuts"] += 1
                if world is not None:
                    world.done(d)
                    world.step(tick, foot3[:, -1, :3].float().cpu().numpy(), (moved[:, -1] - foot3[:, -2, :2]).float().cpu().numpy(), ent, cuts | d,
                               None if patches is None else patches.float().flatten(1, -2).mean(1).cpu().numpy(), frames, jp)
            if pointer is not None:
                pointer.offer(jp)
                pointer.tok3, pointer.foot3, pointer.frames = tok3, foot3, frames
                free = ~has & ~prog.active()
                freet = np.where(free, freet + 1, 0)
                lat = int(getattr(pointer, "lat", 60))
                btn = np.array([q is not None and bool(q[:, 1:].any()) for q in prog.queue]) & (prog.loop <= 1)
                qn, noint = np.array([len(q) for q in queue]), np.array([x is None for x in intent])
                ready = ((free & noint & ((calm >= 5) | (freet >= 20))) | (has & ((left <= lat) | (follow & (qn <= 1)) | (~follow & (qn == 0) & (edge < 0) & (gap / 2.5 <= lat))))
                         | ((prog.elapsed() >= np.maximum(30, prog.total() - lat)) & ~btn & (qn == 0))) if live else free
                landing = np.array([f is not None and f[2].done() for f in getattr(pointer, "fut", [None] * n)])
                for i in np.flatnonzero(has & landing & (edge < 0)):
                    report(i, f"still {int(gap[i])} px from the previous target when this instruction arrived")
                if ask_floor:
                    floor = (tick - pointer.asked < ask_floor * 10) & (qn > 0) & (evt < pointer.asked)
                    hit = ready & floor & (flo != pointer.asked)
                    stats["floored"] += int(hit.sum())
                    flo[hit] = pointer.asked[hit]
                    ready = ready & ~floor
                outs = pointer(tick, ready)
                outcome_log(run, store, outcomes(pointer, tick, sense), crl, world)
                pa = prog.active()
                walking = has & ~follow & (edge < 0) & ~frame
                for i in range(n):
                    if outs[i] is None and held[i] is not None and (not (pa[i] or walking[i]) or (walking[i] and not pa[i] and tick - heldat[i] > 30)):
                        outs[i], held[i] = held[i], None
                    elif outs[i] is not None and outs[i][0] != "program" and ((pa[i] and prog.loop[i] <= 1 and prog.ran[i] < tick - pointer.asked[i]) or (walking[i] and prog.then[i] is not None)):
                        a = outs[i]
                        if live and cutat[i] > pointer.asked[i]:
                            report(i, "the camera cut to a new view after the frames you saw, so that instruction was dropped; decide again")
                        elif a[0] == "goal" and not (len(a) > 5 and a[5]):
                            q = asks.map(i, a[1], a[2])
                            if q is not None:
                                qpt[i] = q
                            held[i], heldat[i] = ("goal", a[1], a[2], a[3], a[4], "held" if q is not None else "lost") + tuple(a[6:]), tick
                        else:
                            held[i], heldat[i] = a, tick
                        outs[i] = None
                if world is not None:
                    world.due(tick, outs, held)
                for i, a in enumerate(outs):
                    if a is None:
                        continue
                    if live and cutat[i] > pointer.asked[i] and a[0] not in ("atlas", "frame") and not (a[0] == "goal" and len(a) > 5 and a[5] in ("held", "lost")):
                        report(i, "the camera cut to a new view after the frames you saw, so that instruction was dropped; decide again")
                        stats["cuts"] += 1
                        continue
                    prog.arm(i, None)
                    edge[i], offside[i], follow[i] = -1, False, False
                    if harm is not None:
                        arm[i] = armrng.choice(3, p=harm.arms)
                        with open(run / "arms.jsonl", "a") as fh:
                            fh.write(json.dumps({"env": int(i), "tick": tick, "arm": int(arm[i])}) + "\n")
                    old = intent[i]
                    queue[i] = [x for x in (a[-1] if a[0] in ("goal", "edge", "program", "atlas") and len(a) in (3, 4, 7) and isinstance(a[-1], list) else []) if isinstance(x, str) and x]
                    intent[i] = queue[i][0] if queue[i] else None
                    if outcome is not None and old != intent[i]:
                        outcome.boundary(i, tick, "replaced")
                    if not same(old, intent[i]):
                        attempt(i, old, "replaced")
                        attempt(i, intent[i], "tries")
                        iage[i] = 0
                    if a[0] == "atlas":
                        fr = world.take(i, a[1], tick, a[3] if len(a) > 3 else "thinker", len(a) > 3) if world is not None else None
                        if fr is None:
                            continue
                        a = fr
                    if a[0] == "program":
                        prog.set(i, a[1], len(a) > 2 and a[2])
                        has[i], frame[i], lift[i], wasprog[i] = False, False, False, True
                        stats["programs"] += 1
                        continue
                    prog.clear(i)
                    wasprog[i] = False
                    use = a[3] if a[0] == "goal" else a[2] if a[0] == "edge" and len(a) == 4 else None
                    allow[i] = True if a[0] == "frame" else own if use is None else False
                    for b in use if isinstance(use, list) else []:
                        if b in names:
                            allow[i, names.index(b)] = True
                    if a[0] == "edge":
                        x, y = rim[a[1]]
                        goal[i] = torch.tensor([x, y], device=dev)
                        has[i], frame[i], close[i], left[i], edge[i] = True, False, 0, 100 if live else 15, sides.index(a[1])
                        plan.best[i] = None
                        continue
                    if a[0] == "frame":
                        gtok[i], gfoot[i] = a[1][-1], a[2][-1]
                        with torch.no_grad():
                            psi[i] = dyn.goal(a[1][None], a[2][None])[0]
                        has[i], frame[i], lift[i], close[i], left[i] = True, True, len(a) > 4 and a[4] == "lift", 0, a[3]
                        plan.best[i] = None
                        stats["goals"] += 1
                        continue
                    mode = a[5] if len(a) > 5 else False
                    q = qpt[i].clone() if mode == "held" else None if mode == "lost" else torch.tensor([a[1], a[2]], device=dev) if getattr(pointer, "instant", False) or mode else asks.map(i, a[1], a[2])
                    lost = " (its then-program was not run)" if isinstance(a[4], np.ndarray) and len(a[4]) else ""
                    if q is None:
                        stats["dropped"] += 1
                        has[i] = False
                        if intent[i] and isinstance(a[4], np.ndarray) and len(a[4]):
                            prog.arm(i, a[4])
                            lost = " (its then-program runs when the body reaches the intent)"
                        report(i, "the view changed while you were deciding, so that point was lost" + (f"; the controller looks for '{intent[i]}' on the new frame" if intent[i] else "; decide again from the new frames") + lost)
                        continue
                    if not (0 <= q[0] < W and 0 <= q[1] < H):
                        dx, dy = float(q[0]) / W - 0.5, float(q[1]) / H - 0.5
                        side = ("left" if dx < 0 else "right") if abs(dx) > abs(dy) else ("top" if dy < 0 else "bottom")
                        goal[i] = torch.tensor(rim[side], device=dev)
                        has[i], frame[i], close[i], left[i], edge[i], offside[i] = True, False, 0, 100 if live else 15, sides.index(side), True
                        plan.best[i] = None
                        stats["offscreen"] += 1
                        if lost:
                            report(i, "the point had moved off screen" + lost)
                        continue
                    goal[i] = q
                    has[i], frame[i], close[i], left[i] = True, False, 0, 200
                    prog.arm(i, a[4] if isinstance(a[4], np.ndarray) and len(a[4]) else None)
                    plan.best[i] = None
                    stats["goals"] += 1
                for i in np.flatnonzero(pointer.asked == tick):
                    asks.seed(i)
            if tok3 is not None:
                lock = learner.lock if learner is not None else study.lock if study is not None else contextlib.nullcontext()
                fhist = torch.cat([fhist[:, 1:], foot3[:, -1, None, :2]], 1)
                moved = (fhist[:, -1] - fhist[:, 0]).norm(dim=-1).cpu().numpy()
                last_gap, gap = gap, (goal - foot3[:, -1, :2]).norm(dim=-1).cpu().numpy()
                airborne = (foot3[:, -1, 4] > 0.5).cpu().numpy()
                near = has & (((gap < 12) & ~airborne & (np.abs(gap - last_gap) < 4)) | ((gap < 40) & (moved < 3) & (left <= 180)))
                fi = np.flatnonzero(has & frame)
                if len(fi):
                    with lock, torch.no_grad():
                        p2 = torch.cat([onehot(prev[fi, 0], dyn.factors), onehot(prev[fi, 1], dyn.factors)], -1)
                        t, never = dyn.ticks(dyn.reach(dyn.init(tok3[fi], p2, foot3[fi], gtok[fi], gfoot[fi]), psi[fi]))
                    near[fi] = ((t < 10) & (never < 0.5)).cpu().numpy()
                for i in np.flatnonzero(has & (edge >= 0)):
                    goal[i] = torch.tensor(rim[sides[edge[i]]], device=dev)
                close = np.where(near, close + 1, 0)
                left -= has
                done = has & ((close >= 3) | (left <= 0))
                stats["arrived"] += int((close >= 3).sum())
                fire = has & ~follow & ((close >= 3) | ((left <= 0) & (gap < 40) & (edge < 0)))
                for i in np.flatnonzero(done & ~follow):
                    if edge[i] >= 0:
                        report(i, "the target had moved off screen, so the body walked toward that edge for 10 s" if offside[i] else "walked toward that edge for 10 s")
                    elif close[i] >= 3:
                        report(i, ("arrived at the target" if gap[i] < 12 else f"stopped {int(gap[i])} px from the target after {(200 - left[i]) // 10} s, not moving") + (" and ran the then-program" if prog.then[i] is not None else ""))
                    elif fire[i]:
                        report(i, f"stopped {int(gap[i])} px from the target after 20 s" + (" and ran the then-program" if prog.then[i] is not None else ""))
                    else:
                        report(i, f"gave up after 20 s, {int(gap[i])} px from the target")
                prog.arrived(np.flatnonzero(fire))
                wasprog |= prog.active()
                has &= ~done
                edge[~has], offside[~has] = -1, False
                frame &= has
                lift &= has
                if ground is not None:
                    only = pointer.grounding() if hasattr(pointer, "grounding") else None
                    gate = np.ones(n, bool) if only is None else only
                    iage += np.array([x is not None for x in intent]) & ~prog.active() & gate
                    for i in np.flatnonzero(iage > 250):
                        if outcome is not None:
                            outcome.boundary(i, tick, "timeout")
                        report(i, f"gave up on '{intent[i]}' after 25 s")
                        attempt(i, intent[i], "gave_up")
                        queue[i] = queue[i][1:]
                        intent[i], iage[i] = (queue[i][0] if queue[i] else None), 0
                        attempt(i, intent[i], "tries")
                        if follow[i]:
                            has[i], follow[i] = False, False
                    want = np.array([x is not None for x in intent]) & ~prog.active() & ((~has | follow) if not fast else (edge < 0) | follow) & gate
                    for i in range(n):
                        a = ground.take(i)
                        if a is None or cutat[i] >= a["t"] or (fast and tick - a["t"] > 15):
                            continue
                        pts = [q for q in (gk.map(i, x, y, 16.0) for x, y in a["hazards"]) if q is not None][:8]
                        hlive[i] = 0
                        if pts:
                            haz[i, :len(pts)], hlive[i, :len(pts)], hage[i] = torch.stack(pts), 1.0, 0
                            stats["hazards"] += len(pts)
                        if "target" not in a or a["intent"] is None or a["intent"] != intent[i] or not want[i]:
                            continue
                        if a["done"]:
                            if verifier is not None and hasattr(pointer, "waypoint"):
                                w = pointer.waypoint(i)
                                claim(i, tick, "arrival", intent[i], w.get("expect", "") if w else "", None, None, intent[i], None)
                            if outcome is not None:
                                outcome.boundary(i, tick, "reached")
                            report(i, f"the body reached '{intent[i]}'" + (" and ran the then-program" if prog.then[i] is not None else ""))
                            attempt(i, intent[i], "reached", iage[i] / 10)
                            prog.arrived([i])
                            queue[i] = queue[i][1:]
                            intent[i], follow[i], has[i], iage[i] = (queue[i][0] if queue[i] else None), False, False, 0
                            attempt(i, intent[i], "tries")
                            stats["reached"] += 1
                        elif a["visible"] or fast:
                            q = gk.map(i, *a["target"])
                            if fast and q is not None and has[i] and float((q - foot3[i, -1, :2]).norm()) < 15:
                                q, stats["onfeet"] = None, stats.get("onfeet", 0) + 1
                            if fast and a.get("jump") and q is not None:
                                f0 = foot3[i, -1, :2]
                                dx, dy = float(q[0] - f0[0]), float(q[1] - f0[1])
                                g, r = int(round(np.sqrt(env.factors[0]))), max(abs(dx), abs(dy), 1e-6)
                                cell = (g // 2 + int(round(-dy / r * (g // 2)))) * g + (g // 2 + int(round(dx / r * (g // 2))))
                                hold, double = int(armrng.integers(3, 11)), bool(armrng.random() < 0.1)
                                hop = np.zeros((hold + 4 + (hold + 4 if double else 0), len(env.factors)), np.int64)
                                hop[:, 0], hop[:hold, 1 + names.index("A")] = cell, 1
                                if double:
                                    hop[hold + 4:2 * hold + 4, 1 + names.index("A")] = 1
                                prog.set(i, hop)
                                has[i], follow[i] = False, False
                                mids[i] = ("hop", intent[i], prog.lastdelay[i], hold, double)
                                stats["hops"] = stats.get("hops", 0) + 1
                                continue
                            if q is not None and has[i] and edge[i] < 0 and not fast:
                                f0 = foot3[i, -1, :2]
                                u, v = q - f0, goal[i] - f0
                                if (q - goal[i]).norm() > 40 and float((u * v).sum() / (u.norm() * v.norm()).clamp_min(1e-6)) < 0.5:
                                    q, stats["vetoed"] = None, stats.get("vetoed", 0) + 1
                            if q is not None:
                                goal[i], has[i], follow[i], close[i], left[i], edge[i], frame[i], lift[i] = q, True, True, 0, 30 if fast else 100, -1, False, False
                                stats["found"] += 1
                        elif a["side"] in ("left", "right", "ahead", "behind"):
                            edge[i] = sides.index({"ahead": "top", "behind": "bottom"}.get(a["side"], a["side"]))
                            goal[i] = torch.tensor(rim[sides[edge[i]]], device=dev)
                            has[i], follow[i], close[i], left[i], frame[i], lift[i] = True, True, 0, 10 if fast else 30, False, False
                    want = np.array([x is not None for x in intent]) & ~prog.active() & ((~has | follow) if not fast else (edge < 0) | follow) & gate
                    for i in range(n):
                        if (fast or only is not None) and not want[i]:
                            continue
                        if ground.fut[i] is None and ((fast and tick - ground.asked[i] >= fast) or (not fast and tick % 10 == i % 10 and tick - ground.asked[i] >= 10) or (want[i] and not has[i] and tick - ground.asked[i] >= 3)):
                            gk.seed(i)
                            ground.ask(i, tick, frames[i], intent[i] if want[i] else None, None, False)
                ring.step(tick, tok3[:, -1], foot3[:, -1])
                sev = smeter = None
                if sense is not None:
                    sev, smeter = sense.step(torch.from_numpy(frames).to(dev), tok3, foot3, torch.as_tensor(d, device=dev))
                    hit = (sev & HIT) > 0
                    with open(run / "sense.bin", "ab") as fh:
                        fh.write(np.stack([(sense.p * 255).byte().cpu().numpy(), (sense.risk[:, 2] * 255).clamp(0, 255).byte().cpu().numpy()], 1).tobytes())
                    dealt = (sev & DEALT) > 0
                    outcome_log(run, store, [(int(i), "hit", HIT, tick, 0) for i in np.flatnonzero(hit)] + [(int(i), "dealt", DEALT, tick, 0) for i in np.flatnonzero(dealt)], crl, world)
                    stats["dealt"] = sense.dealts
                    for i in np.flatnonzero(dealt):
                        if verifier is not None and getattr(pointer, "objective", "") and hasattr(pointer, "in_course") and pointer.in_course(i) and tick - mtick[i] >= 300:
                            mtick[i] = tick
                            claim(i, tick - 10, "milestone", pointer.objective, "", None, None, pointer.objective, None)
                    for i in np.flatnonzero(hit):
                        report(i, "Mario was hurt (the power meter dropped)")
                        attempt(i, intent[i], "hurt")
                    stats["hurt"] = sense.hits
                for i in np.flatnonzero(lift):
                    if tick % 10 == 0 or left[i] == 599:
                        with lock, torch.no_grad():
                            mt, mf = subgoal(dyn, tok3[i:i + 1], foot3[i:i + 1], prev[i:i + 1], ring, i, gtok[i], gfoot[i])
                            goal[i] = dyn.pixel(tok3[i:i + 1], foot3[i:i + 1], mt[None], mf[None])[0]
                if student is not None and fast:
                    net, enc = student
                    si = [i for i in range(n) if starm[i] and intent[i] and has[i] and follow[i] and edge[i] < 0 and not prog.active()[i]]
                    if si:
                        for ph in {intent[i] for i in si} - set(vec):
                            vec[ph] = enc.embed([ph])[0].float()
                        from couch.agent.student import step as sstep
                        xy, pj, pd, conf, _, _ = sstep(net, tok3[si], foot3[si], torch.stack([vec[intent[i]] for i in si]).to(dev))
                        far = (xy - foot3[si, -1, :2]).norm(dim=-1) >= 15
                        for j, i in enumerate(si):
                            if conf[j] >= 0.3 and far[j]:
                                goal[i] = xy[j]
                                stats["student"] = stats.get("student", 0) + 1
                if outcome is not None:
                    ex = [pointer.last[i][-1][3] if getattr(pointer, "last", None) and pointer.last[i] else "" for i in range(n)]
                    with torch.no_grad():
                        outcome.observe(tick, jp, intent, ex, d, cuts, tok3, prev, foot3, env.frame_times_ns() if hasattr(env, "frame_times_ns") else None)
                if verifier is not None:
                    for cid, i, kind, verdict, info in verifier.results():
                        c, yes, evt[i] = claims.pop(cid, None), verdict == "achieved", tick
                        stats["verified"] += int(yes)
                        if yes and kind in ("star", "milestone") and isinstance(info, dict) and isinstance(info.get("tick"), int):
                            stats["milestones"] += 1
                            outcome_log(run, store, [(int(i), "milestone", MILESTONE, tick, max(tick - info["tick"], 0))], crl, world)
                        tlog("verdict", i, cid=str(cid), claim=kind, verdict=verdict, info=str(info)[:300])
                        if c is None:
                            continue
                        _, fid, key, place, move = c
                        info = str(info.get("evidence", "") if isinstance(info, dict) else info)[:200]
                        if kind == "star":
                            stats["verified_stars"] += int(yes)
                            report(i,"the screen faded while this body was in a course; the verifier judged " + (f"that a star was collected: {info}" if yes else f"that no star was collected ({verdict}): {info}"))
                fams = [None] * n
                if loop is not None:
                    sc = None if ent0 is None or carried is None else np.where((jump > 0.35)[:, None, None], np.nan, carried.float().cpu().numpy())
                    acts, fams, runs = loop.step(tick, ent, foot3[:, -1].float().cpu().numpy(), frames, jp, tok3[:, -1].cpu().numpy() if ent is not None else None, (sev & HIT) > 0 if sev is not None else np.zeros(n, bool), d, pointer, gap, has, sc, patches=patches)
                    for fi, fe, fb, fs in getattr(loop, "found", []):
                        ents.offer(fi, fe, fb, fs)
                    if getattr(loop, "found", None):
                        loop.found.clear()
                    for i, a in enumerate(acts):
                        if a is None:
                            continue
                        if not has[i] or frame[i] or edge[i] >= 0:
                            plan.best[i] = None
                        goal[i] = torch.tensor(a[1:3], device=dev, dtype=goal.dtype)
                        has[i], frame[i], lift[i], follow[i], edge[i], left[i] = True, False, False, False, -1, a[3]
                        if a[0] == "back" and prog.active()[i]:
                            prog.clear(i)
                    for i, a in enumerate(runs):
                        if a is not None:
                            prog.arm(i, None)
                            prog.set(i, a[1], a[2])
                            has[i], frame[i], lift[i], follow[i], edge[i], wasprog[i] = False, False, False, False, -1, True
                            stats["programs"] += 1
                    outcome_log(run, store, [(int(i), "attempt_ok", ATTEMPT_OK, tick, int(back)) for i, back in loop.marks], crl, world)
                    loop.marks.clear()
                    if crl is not None:
                        crl.fams = fams
                idle = ~has & ~prog.active()
                hold = np.zeros(n, bool)
                if dodge and avoid and ground is not None:
                    hold = idle & ((((haz - foot3[:, -1, None, :2]).norm(dim=-1) < 80) & (hlive > 0)).any(1) & (foot3[:, -1, 2] > 0.5)).cpu().numpy()
                    stats["holds"] += int(hold.sum())
                    stats["follow"] = stats.get("follow", 0) + int((has & follow).sum())
                hm, stop = torch.as_tensor(hold, device=dev)[:, None], hold.copy()
                idx = list(np.flatnonzero(has | hold))
                if idx:
                    aim = torch.where(torch.as_tensor(stop, device=dev)[:, None], foot3[:, -1, :2], goal)
                    keep = hlive * (((haz - aim[:, None]).norm(dim=-1) > 40) | hm) if ground is not None and avoid else None
                    wet = ((foot3[:, -1, 3] < 0.3) & (foot3[:, -1, 4] < 0.3)).cpu().numpy()
                    use = allow.copy()
                    for b in afloat:
                        if b in names:
                            use[wet, names.index(b)] = True
                    for i, fm in enumerate(fams):
                        if fm is not None:
                            use[i] |= fm[..., 1:].any((0, 1))
                    stats["afloat"] = stats.get("afloat", 0) + int(wet[idx].sum())
                    risk = None
                    if harm is not None:
                        with torch.no_grad():
                            mp = harm.maps(tok3, foot3)
                        src = np.where(arm == 2, (np.arange(n) + 1) % n, np.arange(n))
                        w = torch.as_tensor(np.where(arm == 0, 0.0, harm.weight), dtype=torch.float32, device=dev)
                        risk = (mp[src][idx], harm.ks, w[idx])
                    with lock, torch.no_grad():
                        fr = frame[idx] & ~lift[idx]
                        new[idx] = plan(dyn, idx, tok3[idx], prev[idx], foot3[idx], aim[idx], psi[idx] if fr.any() else None, fr, gtok[idx], gfoot[idx], np.where(hold[idx, None], False, use[idx]),
                                        haz=(haz[idx], keep[idx]) if keep is not None else None, hold=hold[idx], risk=risk, **({} if hands3d is None else {"goal3": hands3d.term}))
                    stats["plans"] += len(idx)
                if pointer is not None and live:
                    new[idle & ~hold] = start
                elif pointer is not None and still:
                    new[~has & ~prog.active() & np.array([f is not None for f in pointer.fut])] = start
                running = prog.active()
                owned = (has | hold) & ~running
                prog(new)
                if crl is not None:
                    wps = [pointer.waypoint(i) for i in range(n)] if hasattr(pointer, "waypoint") else None
                    if wps is not None and loop is not None:
                        wps = [w if w is None or w["entity"] is None or loop.confirmed[i] else w | {"entity": None} for i, w in enumerate(wps)]
                    stats |= crl.step(tick, tok3, prev, foot3, new, d, cuts | (dark > 0), wps)
                if outcome is not None:
                    outcome.commit(new, owned)
                if plan.forced or prog.delays or prog.gaps:
                    with open(run / "experiments.jsonl", "a") as fh:
                        for i, r in plan.forced:
                            fh.write(json.dumps({"kind": "forced", "env": i, "tick": tick, "rank": r}) + "\n")
                        for i, dl in prog.delays:
                            fh.write(json.dumps({"kind": "delay", "env": int(i), "tick": tick, "delay": dl}) + "\n")
                        for i, dl in prog.gaps:
                            fh.write(json.dumps({"kind": "delay", "what": "gap", "env": int(i), "tick": tick, "delay": dl}) + "\n")
                    stats["forced"] = stats.get("forced", 0) + len(plan.forced)
                    stats["delayed"] = stats.get("delayed", 0) + len(prog.delays)
                    stats["gaps"] = stats.get("gaps", 0) + len(prog.gaps)
                    plan.forced, prog.delays, prog.gaps = [], [], []
                for i in np.flatnonzero(wasprog & ~prog.active()):
                    report(i, "program finished")
                    src, phrase, dl, *extra = mids.pop(i, ("program", intent[i], prog.lastdelay[i]))
                    if ground is not None and phrase and dl >= 0:
                        mid = f"{i}:{tick}"
                        pending += [(tick + 20, i, mid, phrase, 2), (tick + 100, i, mid, phrase, 10)]
                        with open(run / "experiments.jsonl", "a") as fh:
                            fh.write(json.dumps({"kind": "maneuver", "env": int(i), "tick": tick, "source": src, "intent": phrase, "delay": int(dl)} | ({"hold": extra[0], "double": extra[1]} if extra else {})) + "\n")
                if ground is not None:
                    for c in [c for c in pending if c[0] <= tick]:
                        ground.check(c[2], c[4], frames[c[1]], c[3])
                    pending = [c for c in pending if c[0] > tick]
                    vs = ground.verdicts()
                    if vs:
                        with open(run / "experiments.jsonl", "a") as fh:
                            for mid, stage, yes in vs:
                                fh.write(json.dumps({"kind": "check", "mid": mid, "stage": stage, "yes": yes}) + "\n")
                wasprog &= prog.active()
                if hands3d is not None:
                    hands3d.tick(tick, plan, has | hold, env)
                if world is not None:
                    world.after(plan)
                if labels is not None:
                    labels.step(flow, tok3, phys, f, torch.as_tensor(new, device=dev), torch.as_tensor(d, device=dev))
                    if store is not None:
                        count = None
                        if reader is not None:
                            r = reader(frames)
                            count = np.where(r["black"][:, None], -1, np.stack([r["coins"], r["stars"], r["lives"], r["health"]], 1))
                        store.step(labels, count, tick, ev=sev, meter=smeter, ent=ent)
                    if not started and labels.t > 50:
                        for th in (learner, study):
                            if th is not None:
                                th.start()
                        started = True
            if watch is not None:
                watch(tel, d, has, goal, foot3)
            for i in np.flatnonzero(d | ((tick % PIECE == 0) & (tick > 0))):
                rec.close(i, {"ticks": int(tick), "piece": True})
            for i in range(n):
                rec.add(i, tick, "", new[i], jp[i])
            hist, ahist = np.stack([hist[1], new]), np.stack([ahist[1], new])
            pads = new
            tick += 1
            if hz:
                slack = t0 + tick / hz - time.time()
                stats["late"] = stats.get("late", 0) + int(slack < -0.05)
                time.sleep(max(0.0, slack))
            if time.time() - last >= 60:
                last = time.time()
                row = {"minutes": round((last - t0) / 60, 1), "tick": tick, "start_tick": first_tick, "tps": round((tick - first_tick) * n / (last - t0), 1)} | stats
                if learner is not None:
                    row |= {"learner_steps": learner.steps, "learner_loss": round(learner.loss, 4)}
                    if save is not None:
                        with learner.lock:
                            state = {k: v.detach().cpu() for k, v in dyn.state_dict().items()}
                        torch.save({"dyn": state, "steps": learner.steps}, Path(save).with_suffix(".tmp"))
                        os.replace(Path(save).with_suffix(".tmp"), save)
                if study is not None:
                    row |= {"study_steps": study.steps, "study_rows": study.rows, "study_pix": round(study.loss[0], 4), "study_reach": round(study.loss[1], 4), "study_support": round(study.loss[2], 4)}
                    with study.lock:
                        state = {k: v.detach().cpu() for k, v in dyn.state_dict().items()}
                    torch.save({"dyn": state, "steps": study.steps}, run / "dyn.tmp")
                    os.replace(run / "dyn.tmp", run / "dyn.pt")
                if store is not None:
                    row["store_rows"], row["ev_clamps"] = store.rows, getattr(store, "clamps", 0)
                if outcome is not None:
                    row |= outcome.stats()
                    outcome.save()
                if hasattr(env, "deadline_stats"):
                    row |= env.deadline_stats()
                if verifier is not None:
                    row |= {"verify_" + k: v for k, v in verifier.cost().items()}
                if luna is not None:
                    row |= luna.stats()
                if pointer is not None and hasattr(pointer, "stats"):
                    row |= pointer.stats()
                if ents is not None:
                    row |= {"ent_" + k: v for k, v in ents.stats.items()}
                if loop is not None:
                    row |= loop.stats()
                if world is not None:
                    row |= world.stats()
                if ground is not None:
                    row |= ground.stats()
                elif pointer is not None and hasattr(pointer, "s2"):
                    row |= pointer.s2.stats()
                log(run, row)
            frames = env.recv().copy()
            if outcome is not None and hasattr(env, "submitted_sequences"):
                outcome.confirm(env.stats()["applied_action_seq"], env.executed_actions())
            d = env.dones()
    finally:
        for th in (learner, study):
            if th is not None:
                th.stop = True
        if store is not None:
            store.close()
        for i in range(n):
            rec.close(i, {"ticks": int(tick), "censored": True})
        rec.saver.shutdown()
        pool.shutdown()
        if outcome is not None:
            outcome.close()
        if loop is not None:
            loop.close()
        if world is not None:
            world.close()
    return {"ticks": tick, "start_tick": first_tick} | stats


def thumbs(fr):
    x = torch.nn.functional.interpolate(fr.permute(0, 3, 1, 2).float(), THUMB, mode="area")
    return x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def unjpeg(b):
    return np.ascontiguousarray(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1])


def frame_at(run, body, tick, slack=5):
    run, best = Path(run), (None, None, slack + 1)

    def look(ticks, get):
        nonlocal best
        if len(ticks):
            j = int(np.abs(np.asarray(ticks, np.int64) - tick).argmin())
            if abs(int(ticks[j]) - tick) < best[2]:
                best = (get(j), int(ticks[j]), abs(int(ticks[j]) - tick))
    keys = sorted(run.glob("keys/k*.npz"))
    for f in [k for k in keys if int(k.stem[1:]) <= tick][-1:] + [k for k in keys if int(k.stem[1:]) > tick][:1]:
        z = np.load(f)
        m = np.flatnonzero(z["body"] == body)
        look(z["tick"][m], lambda j: unjpeg(z["jpg"][z["off"][m[j]]:z["off"][m[j] + 1]]))
    for f in sorted(run.glob(f"episodes/e{body:02d}_*.npz")) + [run / "now" / f"e{body:02d}_open.npz", run / "now" / f"e{body:02d}.npz"]:
        if best[2] == 0 or not f.exists():
            continue
        try:
            z = np.load(f)
            if "film_tick" in z.files:
                look(z["film_tick"], lambda j: unjpeg(z["film_jpg"][z["film_off"][j]:z["film_off"][j + 1]]))
            look(z["tick"], lambda j: unjpeg(z["jpg"][z["off"][j]:z["off"][j + 1]]))
        except (OSError, ValueError, KeyError):
            continue
    return best[0], best[1]


class Keys:
    def __init__(self, run, n, every=EVERY, cap=6000):
        self.run, self.n, self.every, self.cap = Path(run), n, every, cap
        (self.run / "keys").mkdir(parents=True, exist_ok=True)
        self.rows, self.buf = collections.OrderedDict(), []

    def add(self, tick, jp, emb):
        for i, (j, e) in enumerate(zip(jp, emb)):
            self.rows[f"b{i}-{tick}"] = (i, tick, j, e)
            self.buf.append(f"b{i}-{tick}")
        while len(self.rows) > self.cap:
            self.rows.popitem(last=False)
        if len(self.buf) >= 12 * self.n:
            self.flush()

    def flush(self):
        rows, self.buf = [(k,) + self.rows[k] for k in self.buf if k in self.rows], []
        if rows:
            jp = [r[3] for r in rows]
            dump(self.run / "keys" / f"k{rows[0][2]:09d}.npz", id=np.array([r[0] for r in rows]), body=np.array([r[1] for r in rows], np.int32), tick=np.array([r[2] for r in rows], np.int64),
                 jpg=np.frombuffer(b"".join(jp), np.uint8), off=np.cumsum([0] + [len(x) for x in jp]), emb=np.stack([r[4] for r in rows]).astype(np.float16))

    def restore(self, files=8):
        for f in sorted((self.run / "keys").glob("k*.npz"))[-files:]:
            z = np.load(f)
            for j, k in enumerate(z["id"]):
                self.rows[str(k)] = (int(z["body"][j]), int(z["tick"][j]), z["jpg"][z["off"][j]:z["off"][j + 1]].tobytes(), z["emb"][j])
        return self

    def get(self, key):
        r = self.rows.get(key)
        if r is not None:
            return unjpeg(r[2])
        try:
            b, t = key[1:].split("-")
            return frame_at(self.run, int(b), int(t), 0)[0]
        except ValueError:
            return None

    def pick(self, i, k=SHOW):
        rows = list(self.rows.items())
        own = [key for key, r in rows if r[0] == i][-4:]
        rest = [(key, r[3]) for key, r in rows[-3000:] if key not in own]
        out = list(own)
        if rest:
            E = np.stack([e for _, e in rest]).astype(np.float32)
            E /= np.linalg.norm(E, axis=1, keepdims=True).clip(1e-6)
            got, dmin = [len(rest) - 1], 1 - E @ E[-1]
            while len(got) < min(k - len(own), len(rest)):
                j = int(dmin.argmax())
                got.append(j)
                dmin = np.minimum(dmin, 1 - E @ E[j])
            out += [rest[j][0] for j in sorted(got)]
        return out


def sheet(tiles, cols=6):
    out = []
    for key, im in tiles:
        im = cv2.resize(im, (160, 120)) if im is not None else np.zeros((120, 160, 3), np.uint8)
        band = np.zeros((18, 160, 3), np.uint8)
        cv2.putText(band, str(key)[:22], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        out.append(np.vstack([band, im]))
    out += [np.zeros((138, 160, 3), np.uint8)] * (-len(out) % cols)
    return np.vstack([np.hstack(out[j:j + cols]) for j in range(0, len(out), cols)]) if out else None


class Library:
    def __init__(self, keys, sets=(), root=".", seed=0):
        self.keys, self.sets, self.root, self.rng = keys, {s["name"]: s for s in sets}, Path(root), np.random.default_rng(seed)

    def where(self, run):
        return Path(run) if Path(run).is_absolute() else self.root / run

    def exemplars(self, name):
        s = self.sets[name]
        return list(s["exemplars"]) + [{"run": c["run"], "body": c["body"], "tick": c["tick1"]} for c in s.get("temporal", [])]

    def resolve(self, ref, offsets=(0,), mem=None):
        if str(ref) in self.sets:
            ex = self.exemplars(str(ref))
            ref = ex[int(self.rng.integers(len(ex)))]
        if not isinstance(ref, dict):
            try:
                b, t = (int(x) for x in str(ref)[1:].split("-"))
            except ValueError:
                return None, ref
            ref = {"run": str(self.keys.run), "body": b, "tick": t, "id": str(ref)}
        run, b, t = self.where(ref["run"]), int(ref["body"]), int(ref["tick"])
        own = mem is not None and run.resolve() == self.keys.run.resolve()

        def get(tt, slack):
            if own and (x := mem(b, tt)) is not None:
                return x
            if tt == t and "id" in ref and (x := self.keys.get(ref["id"])) is not None:
                return x
            return frame_at(run, b, tt, slack)[0]
        c = get(t, 5)
        if c is None:
            return None, ref
        return [c if o == 0 else (get(t + o, 0) if (x := get(t + o, 0)) is not None else c) for o in offsets], ref

    def show(self, i):
        if self.sets:
            ids = sorted(self.sets)
            return ids, sheet([(k, (self.resolve(self.exemplars(k)[0])[0] or [None])[0]) for k in ids])
        ids = self.keys.pick(i)
        return ids, sheet([(k, self.keys.get(k)) for k in ids])


def stick(seg, d, cells):
    s, half = seg.get("stick", "none"), seg.get("tilt") == "half"
    if s in (None, "none"):
        return cells // 2
    if s == "toward":
        return toward(d, half, cells)
    a = math.radians(float(s))
    return toward((math.sin(a), -math.cos(a)), half, cells)


class Tries:
    def __init__(self, run, n, buttons, factors, hw, seed=0, k=3, pre=30, post=30):
        self.root, self.n, self.buttons, self.factors, self.hw = Path(run) / "clips", n, list(buttons), list(factors), hw
        self.root.mkdir(parents=True, exist_ok=True)
        self.rng, self.k, self.pre, self.post = np.random.default_rng(seed + 11), k, pre, post
        self.fam, self.on, self.pt = [None] * n, [None] * n, np.full((n, 2), np.nan, np.float32)
        self.ring, self.open, self.count, self.made, self.hours = [collections.deque(maxlen=pre) for _ in range(n)], [], collections.Counter(), [], 0

    def set(self, i, fam):
        self.fam[i] = fam if isinstance(fam, dict) and fam.get("segments") else None
        if self.fam[i] is None:
            self.on[i] = None

    def busy(self):
        return np.array([r is not None for r in self.on])

    def rate(self, sim, hz):
        lo, hi = np.array([(f or {}).get("rate", RATE)[0] for f in self.fam], float), np.array([(f or {}).get("rate", RATE)[1] for f in self.fam], float)
        return (lo + (hi - lo) * sim) / hz

    def start(self, i, tick, goal):
        i, tick, f = int(i), int(tick), self.fam[i]
        segs = f["segments"][:16]
        rng = [(max(1, int(min(s["ticks"]))), max(1, int(max(s["ticks"])))) if isinstance(s.get("ticks"), list) else (max(1, int(s.get("ticks", 1))),) * 2 for s in segs]
        ticks = [int(round(math.exp(self.rng.uniform(math.log(lo), math.log(hi))))) for lo, hi in rng]
        p = f.get("point")
        self.pt[i] = (p[0] * self.hw[1] / 1000, p[1] * self.hw[0] / 1000) if isinstance(p, list) and len(p) == 2 else (np.nan, np.nan)
        self.count[goal] += 1
        a = self.count[goal]
        self.on[i] = {"segs": segs, "ticks": ticks, "pos": 0}
        params = {"ticks": ticks, "point": None if np.isnan(self.pt[i]).any() else [round(float(x), 1) for x in self.pt[i]]}
        self.open.append({"body": i, "goal": goal, "attempt": a, "tick": tick, "len": sum(ticks), "params": params, "frames": list(self.ring[i]), "until": tick + sum(ticks) + self.post})
        return a, params

    def pad(self, i, feet):
        r = self.on[i]
        k = int(np.searchsorted(np.cumsum(r["ticks"]), r["pos"], "right"))
        seg = r["segs"][min(k, len(r["segs"]) - 1)]
        d = None if np.isnan(self.pt[i]).any() or feet is None else (float(self.pt[i][0] - feet[0]), float(self.pt[i][1] - feet[1]))
        out = [stick(seg, d, self.factors[0])] + [0] * (len(self.factors) - 1)
        for b in seg.get("buttons") or []:
            if b in self.buttons:
                out[1 + self.buttons.index(b)] = 1
        r["pos"] += 1
        if r["pos"] >= sum(r["ticks"]):
            self.on[i] = None
        return out

    def frames(self, tick, jp, pads, err):
        for i in range(self.n):
            if jp[i] is not None and (self.fam[i] is not None or any(o["body"] == i for o in self.open)):
                self.ring[i].append((tick, jp[i], pads[i].copy(), float(err[i])))
        for o in [o for o in self.open if o["body"] < self.n]:
            i = o["body"]
            if jp[i] is not None:
                o["frames"].append((tick, jp[i], pads[i].copy(), float(err[i])))
            if tick >= o["until"]:
                self.save(o)

    def clip(self, goal, body, attempt):
        return self.root / f"{''.join(c if c.isalnum() else '_' for c in str(goal))[:60]}_b{body}_a{attempt:04d}.npz"

    def save(self, o):
        self.open.remove(o)
        fr = o.pop("frames")
        e = np.array([x[3] for x in fr if x[0] >= o["tick"]], np.float32)
        o["surprise"] = float(np.nanmax(e)) if np.isfinite(e).any() else None
        o["file"] = str(self.clip(o["goal"], o["body"], o["attempt"]))
        jp = [x[1] for x in fr]
        dump(Path(o["file"]), tick=np.array([x[0] for x in fr], np.int64), jpg=np.frombuffer(b"".join(jp), np.uint8), off=np.cumsum([0] + [len(x) for x in jp]),
             pad=np.array([x[2] for x in fr], np.int8).reshape(len(fr), -1), err=np.array([x[3] for x in fr], np.float32), meta=np.array(json.dumps({k: v for k, v in o.items() if k != "file"})))
        self.made.append(o)

    def manifest(self, tick):
        if not self.made:
            return None
        by, out = collections.defaultdict(list), []
        for o in self.made:
            by[(o["body"], o["goal"])].append(o)
        for (_, _), os_ in by.items():
            top = sorted([o for o in os_ if o["surprise"] is not None], key=lambda o: -o["surprise"])[:self.k]
            rest = [o for o in os_ if o not in top]
            pick = [rest[j] for j in self.rng.permutation(len(rest))[:2]]
            out += [o | {"why": "surprise"} for o in top] + [o | {"why": "random"} for o in pick]
        self.hours += 1
        path = self.root / f"manifest_{self.hours:04d}.json"
        path.write_text(json.dumps({"until_tick": tick, "attempts": len(self.made), "clips": out}, indent=1))
        self.made = []
        return path


def pads_at(store, body, ticks):
    store = Path(store)
    if not (store / "meta.json").exists() or not (store / "pad.bin").exists():
        return None
    meta = json.load(open(store / "meta.json"))
    n, F = meta["n"], len(meta["factors"])
    t, pads = np.memmap(store / "tick.bin", np.int64, "r"), np.memmap(store / "pad.bin", np.int8, "r")
    R = min(len(t) // n, len(pads) // (n * F))
    t, pads = t[:R * n].reshape(R, n)[:, body], pads[:R * n * F].reshape(R, n, F)[:, body]
    out = np.tile(np.r_[meta["factors"][0] // 2, np.zeros(F - 1, np.int64)], (len(ticks), 1))
    for j, tt in enumerate(ticks):
        r = np.flatnonzero(t == int(tt))
        if len(r):
            out[j] = pads[r[0]]
    return out


def rowof(store, body, tick):
    store = Path(store)
    if not (store / "meta.json").exists() or not (store / "tick.bin").exists():
        return None
    n = json.load(open(store / "meta.json"))["n"]
    t = np.memmap(store / "tick.bin", np.int64, "r")
    j = np.flatnonzero(t[:len(t) // n * n].reshape(-1, n)[:, body] == tick)
    return int(j[0]) if len(j) else None


def live(env, run, minutes, tokens, agent, hud, foot=None, store=None, thinker=None, library=None, seed=0, film=4, hz=0.0, watch=None, horizon=600, share=0.5, tick0=0, save=None, snap=10.0, learn=True, device="cuda", flow=None, hour=3600.0, judge=None):
    run, dev, n = Path(run), torch.device(device), env.n
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    if not bool(tokens.ready):
        raise ValueError("the learner loop needs fitted PCA tokens")
    eyes, rec, pool = Eyes(dev, env.frame_hw, batch_size=n), Recorder(run, n, film, 1, 40), ThreadPoolExecutor(8)
    lib = library or Library(Keys(run, n))
    keys, lock = lib.keys, getattr(agent, "lock", None) or contextlib.nullcontext()
    moment = getattr(agent, "moment", None)
    offsets = tuple(moment) if moment else (0,)
    wants_pad = "pad" in inspect.signature(agent.encode_goal).parameters
    rng, cap, names = np.random.default_rng(seed + 7), max(1, int(n * share)), list(getattr(env, "buttons", ()))
    start = np.array(start_pad(env.factors))
    st = torch.as_tensor(start, device=dev)
    pads, exe, aim = np.tile(start, (n, 1)), np.tile(start, (n, 1)), torch.zeros(n, 2)
    left, goal, gid = torch.zeros(n, dtype=torch.long, device=dev), None, [None] * n
    gat, gdl, gname, gsrc = np.zeros(n, np.int64), np.zeros(n, np.int64), [""] * n, [""] * n
    presses, applied, sticks = np.zeros(len(env.factors) - 1, np.int64), np.zeros(len(env.factors) - 1, np.int64), np.zeros(env.factors[0], np.int64)
    stats, ftp, rtl, row, tok3, lastjump, lat, game = collections.Counter(), [], [], None, None, np.zeros(n), collections.defaultdict(list), {}
    cfile, queue, recent = run / "commands.jsonl", [], [collections.deque(maxlen=17) for _ in range(n)]
    cpos = int((run / "commands.pos").read_text()) if (run / "commands.pos").exists() else 0
    tick, base, pend, late_by = tick0, store.rows if store is not None else 0, collections.deque(), getattr(hud, "back", 0)
    tries, feet, hist2, errn, tmade = Tries(run, n, names, env.factors, env.frame_hw, seed), None, np.tile(start, (2, n, 1)), np.full(n, np.nan, np.float32), time.time()
    att = Attempts(run, n, base, tick0, late_by, judge, hz or 10.0)
    tries.count.update(att_number(run))

    def jlog(name, r):
        with open(run / name, "a") as fh:
            fh.write(json.dumps(r) + "\n")

    def end(i, why, p=None):
        jlog("goals.jsonl", {"kind": "end", "body": int(i), "tick": tick, "goal": gid[i], "name": gname[i], "source": gsrc[i], "why": why, "ticks": int(tick - gat[i]), "deadline": int(gdl[i])} | ({"p": round(float(p), 4)} if p is not None else {}))
        stats["end_" + why] += 1
        if thinker is not None and hasattr(thinker, "ended"):
            thinker.ended(int(i), gid[i], gname[i], why, int(tick - gat[i]), tick, int(gdl[i]))
        att.cut(i, why)
        left[i], gid[i] = 0, None
        goal[i] = 0
        tries.set(i, None)

    def due():
        nonlocal cpos, queue
        if cfile.exists() and cfile.stat().st_size > cpos:
            with open(cfile, "rb") as fh:
                fh.seek(cpos)
                data = fh.read()
            data = data[:data.rfind(b"\n") + 1]
            cpos += len(data)
            for line in data.decode(errors="replace").splitlines():
                try:
                    queue.append(json.loads(line))
                except ValueError:
                    stats["bad_command"] += 1
        now = [c for c in queue if int(c.get("tick", -1)) <= tick]
        queue = [c for c in queue if int(c.get("tick", -1)) > tick]
        return now

    def mem(b, t):
        if not 0 <= b < n:
            return None
        got = [j for tt, j in recent[b] if tt == t] or [r[2] for r in rec.rows[b] if r[0] == t]
        return unjpeg(got[0]) if got else None

    def archived(ref):
        if isinstance(ref, str) and ref.startswith("b") and "-" in ref:
            ref = {"run": str(run), "body": int(ref[1:].split("-")[0]), "tick": int(ref.split("-")[1])}
        if not isinstance(ref, dict) or "tick" not in ref:
            return None
        r = lib.where(ref["run"])
        own = r.resolve() == run.resolve() and int(ref["tick"]) >= tick0
        return {"store": str(r / "store"), "row": base + int(ref["tick"]) - tick0 if own else rowof(r / "store", int(ref["body"]), int(ref["tick"])), "body": int(ref["body"])}

    def command(cs):
        has, todo = (left > 0).cpu().numpy(), []
        for c in cs:
            b = c.get("body", "all")
            room = cap - int(has.sum())
            for i in ([int(b)] if not isinstance(b, str) else [int(x) for x in rng.permutation(n) if not has[x]]):
                if not 0 <= i < n:
                    continue
                if gid[i] is not None and gsrc[i] == "schedule" and c.get("source") != "schedule":
                    stats["kept_schedule"] += 1
                    continue
                if not has[i] and room <= 0:
                    stats["capped"] += 1
                    jlog("goals.jsonl", {"kind": "capped", "body": i, "tick": tick, "goal": str(c.get("goal")), "source": c.get("source", "file")})
                    continue
                if gid[i] is not None and "try" in c and str(c.get("id", c["goal"])) == gid[i]:
                    tries.set(i, c["try"])
                    jlog("goals.jsonl", {"kind": "family", "body": i, "tick": tick, "goal": gid[i], "try": c["try"], "source": c.get("source", "file")})
                    continue
                g = c["goal"]
                g = {"run": str(run), "body": int(g.get("of", i)), "tick": tick - int(g["lag"]), "lag": int(g["lag"])} if isinstance(g, dict) and "lag" in g else g
                frame, ref = lib.resolve(g, offsets, mem)
                if frame is None:
                    stats["unresolved"] += 1
                    jlog("goals.jsonl", {"kind": "unresolved", "body": i, "tick": tick, "goal": str(c.get("goal")), "source": c.get("source", "file")})
                    continue
                room -= not has[i]
                has[i] = True
                todo.append((i, c, frame, ref))
        if not todo:
            return
        fr = torch.from_numpy(np.stack([f if f.shape[:2] == tuple(env.frame_hw) else cv2.resize(f, env.frame_hw[::-1]) for _, _, fs, _ in todo for f in fs])).to(dev)
        with lock, torch.no_grad():
            gt = tokens.encode(eyes(fr)[0])
            gh, k = torch.as_tensor(hud.once(fr.cpu().numpy(), fr, gt), device=dev), len(offsets)
            args = [x.view(len(todo), k, *x.shape[1:]) if moment else x for x in (gt, thumbs(fr), gh)]
            if wants_pad:
                gp = [pads_at(lib.where(r["run"]) / "store", int(r["body"]), [int(r["tick"]) + o for o in offsets]) if isinstance(r, dict) else None for _, _, _, r in todo]
                gp = np.stack([x if x is not None else np.tile(np.r_[env.factors[0] // 2, np.zeros(len(env.factors) - 1, np.int64)], (k, 1)) for x in gp])
                args.append(torch.as_tensor(gp if moment else gp[:, 0], device=dev))
            gv = agent.encode_goal(*args)
        for (i, c, fs, ref), v in zip(todo, gv):
            if gid[i] is not None:
                end(i, "replaced")
            goal[i], left[i], gid[i], gat[i] = v, max(1, min(int(c.get("deadline", horizon)), horizon)), str(c.get("id", c["goal"])), tick
            gdl[i], gname[i], gsrc[i] = int(left[i]), str(c.get("name", "")), str(c.get("source", "file"))
            tries.set(i, c.get("try"))
            att.goal(i, gid[i], gname[i], c.get("note") or (ref.get("note") if isinstance(ref, dict) else None) or (c.get("try") or {}).get("note"), fs[offsets.index(0)] if 0 in offsets else fs[len(fs) // 2])
            stats["commands"] += 1
            jlog("goals.jsonl", {"kind": "command", "body": int(i), "tick": tick, "goal": gid[i], "ref": ref, "name": gname[i], "deadline": int(gdl[i]), "source": gsrc[i]} | {k: c[k] for k in ("shown", "trial", "asked", "from", "target", "try") if k in c})
            if store is not None:
                with open(store.root / "commands.jsonl", "a") as fh:
                    fh.write(json.dumps({"body": int(i), "row": base + tick + 1 - tick0, "deadline": int(gdl[i]), "goal": archived(ref), "tick": tick, "source": gsrc[i], "name": gname[i]}) + "\n")

    zero = np.zeros((n, *env.frame_hw, 3), np.uint8)
    with torch.no_grad():
        zt, zf = tokens.encode(eyes(zero)[0]), torch.from_numpy(zero).to(dev)
        thumbs(zf)
        hud(zero, zf, zt, np.ones(n, bool))
        if foot is not None:
            foot(zt[:, None].repeat(1, 3, 1, 1, 1), zf)
    frames = env.step(pads).copy()
    d, t_obs, t0 = env.dones(), time.perf_counter_ns(), time.time()
    last = snapped = t0
    if learn and hasattr(agent, "start"):
        agent.live_store = store
        agent.start()
    if judge is not None:
        judge.start(run)
    try:
        while time.time() - t0 < minutes * 60 and not (run / "STOP").exists():
            if watch is not None: watch(env.telem(), d, (left > 0).cpu().numpy(), aim, None)
            exe = env.executed_actions() if hasattr(env, "executed_actions") else exe
            seen = env.frame_times_ns() if hasattr(env, "frame_times_ns") else np.full(n, t_obs, np.int64)
            info = env.stats() if hasattr(env, "stats") else {}
            if "missed_deadlines" in info and not game:
                game = {k: int(info[k].astype(np.int64).sum()) for k in ("missed_deadlines", "missed_actions")}
            lv = env.live()
            fr = torch.from_numpy(frames).to(dev, non_blocking=True)
            dm = torch.as_tensor(d, device=dev)
            patches, _ = eyes(frames)
            tok = tokens.encode(patches)
            th = thumbs(fr)
            hv, meter, count, died = hud(frames, fr, tok, d)
            att.sense(tick, d, died, meter)
            hvt = torch.as_tensor(hv, device=dev)
            prev = torch.where(dm[:, None], st, torch.as_tensor(exe, device=dev))
            if row is not None:
                row["pad"], row["ack"]["ok"] = exe, (exe == row.pop("sampled")).all(1)
                applied += (exe[:, 1:] > 0).sum(0)
                if "applied_action_seq" in info:
                    got = info["applied_action_seq"].astype(np.int64) >= row["ack"]["seq"]
                    lat["ack"] += ((seen - row["ack"]["obs_ns"])[got] / 1e6).tolist()
                    on = seen + np.ceil((row["ack"]["act_ns"] - seen) / (1e9 / 30)) * (1e9 / 30)
                    lat["applied"] += ((on - row["ack"]["obs_ns"])[got] / 1e6).tolist()
                    stats["unacked"] += int((~got).sum())
                    lat["age"] += info["frame_age_ms"].tolist()
                pend.append(row)
            while len(pend) > late_by:
                store.add(**pend.popleft())
            with lock, torch.no_grad():
                h, z = agent.observe(tok, th, hvt, prev, dm)
                e = getattr(agent, "err", None)
                errn = e.float().cpu().numpy().reshape(n) if torch.is_tensor(e) else np.asarray(e, np.float32).reshape(n) if e is not None else np.full(n, np.nan, np.float32)
                if goal is None:
                    goal = torch.zeros(n, agent.encode_goal(tok[:1], th[:1], hvt[:1]).shape[-1], device=dev)
                for i in np.flatnonzero((d | died) & (left > 0).cpu().numpy()):
                    end(i, "death")
                dist = agent.act(h, z, goal, left)
                act = dist.sample()
                logp = dist.log_prob(act)
                xp = own = tries.busy()
                for i in np.flatnonzero(xp):
                    act[i] = torch.as_tensor(tries.pad(i, feet[i] if feet is not None else None), device=dev)
                axp = getattr(agent, "xp", None)
                if axp is not None:
                    xp = xp | np.asarray(axp.cpu() if torch.is_tensor(axp) else axp, bool).reshape(n)
                logp = torch.where(torch.as_tensor(xp, device=dev), torch.full_like(logp, float("nan")), logp)
            act = torch.where(torch.as_tensor(lv, device=dev)[:, None], act, st)
            pads = act.cpu().numpy()
            env.send(pads)
            t_act = time.perf_counter_ns()
            ftp.append((t_act - t_obs) / 1e6)
            lat["cap"] += ((t_act - seen) / 1e6).tolist()
            late = env.late_actions() if hasattr(env, "late_actions") else np.zeros(n, bool)
            seq = env.submitted_sequences() if hasattr(env, "submitted_sequences") else np.full(n, tick, np.int64)
            ms = env.latency_ms() if hasattr(env, "latency_ms") else None
            if ms is not None and np.isfinite(ms).any():
                rtl.append(float(np.nanmax(ms)))
            presses += (pads[:, 1:] > 0).sum(0)
            sticks += np.bincount(pads[:, 0], minlength=len(sticks))
            cmd = left > 0
            with lock, torch.no_grad():
                p = agent.hit(h, z, goal)
            matched = cmd & (p >= agent.level)
            fam = torch.as_tensor([f is not None for f in tries.fam], device=dev)
            sim = p.float().clamp(0, 1).cpu().numpy()
            for i in np.flatnonzero((cmd & fam).cpu().numpy() & ~tries.busy() & (rng.random(n) < tries.rate(sim, hz or 10.0))):
                a, params = tries.start(i, tick, gid[i])
                att.begin(i, tick, gid[i], a, sim[i], tries.clip(gid[i], i, a), sum(params["ticks"]))
                jlog("goals.jsonl", {"kind": "try", "body": int(i), "tick": tick, "goal": gid[i], "attempt": a, "params": params, "p": round(float(p[i]), 4)})
                jlog("experiments.jsonl", {"kind": "xp", "tick": tick + 1, "env": int(i), "len": sum(params["ticks"]), "goal": gid[i], "attempt": a, "params": params})
                stats["tries"] += 1
            reached, held = matched & ~fam, cmd.cpu().numpy()
            left -= cmd.long()
            for i in np.flatnonzero(reached.cpu().numpy()):
                end(i, "reached", p[i])
            for i in np.flatnonzero((cmd & ~reached & (left <= 0)).cpu().numpy()):
                end(i, "deadline", p[i])
            stats["commanded"] += int((left > 0).sum())
            stats["ticks"] += n
            if thinker is not None:
                command(thinker(tick, (left > 0).cpu().numpy(), cap - int((left > 0).sum())))
            command(due())
            jump = np.zeros(n) if tok3 is None else (1 - torch.nn.functional.cosine_similarity(tok3[:, 2].float().flatten(1), tok.float().flatten(1), dim=1)).cpu().numpy()
            cuts, lastjump = (lastjump > 0.35) & (jump < 0.15) & ~d, jump
            tok3 = tok[:, None].repeat(1, 3, 1, 1, 1) if tok3 is None else torch.where(dm[:, None, None, None, None], tok[:, None], torch.cat([tok3[:, 1:], tok[:, None]], 1))
            hist2 = np.stack([hist2[1], exe])
            if flow is not None and np.isfinite(tries.pt).all(1).any():
                with torch.no_grad():
                    moved, _ = flow.carry(torch.as_tensor(np.nan_to_num(tries.pt), device=dev)[:, None], tok3[:, 1], tok3[:, 2], torch.as_tensor(hist2.transpose(1, 0, 2), device=dev))
                tries.pt = np.where(np.isfinite(tries.pt), moved[:, 0].float().cpu().numpy(), np.nan).astype(np.float32)
            undated = died.copy()
            for i in np.flatnonzero(died):
                hit = [r for r in pend if r["tick"][0] == tick - late_by] if late_by else []
                if hit:
                    hit[0]["flag"][i] |= 4
                    undated[i] = False
            for kind, m in (("reset", d), ("death", died), ("cut", cuts)):
                for i in np.flatnonzero(m):
                    jlog("events.jsonl", {"tick": tick, "env": int(i), "kind": kind})
                stats[kind] += int(m.sum())
            jp, want = [None] * n, np.flatnonzero((np.arange(n) < film) | (tick % 10 == 0) | (tick % EVERY == 0) | np.array([f is not None for f in tries.fam]) | np.isin(np.arange(n), [o["body"] for o in tries.open]))
            for i, j in zip(want, pool.map(jpeg, frames[want])):
                jp[i] = j
            if tick % EVERY == 0:
                keys.add(tick, jp, tok.float().mean((1, 2)).cpu().numpy())
            tries.frames(tick, jp, pads, errn)
            if xp.any() or any(f is not None for f in tries.fam):
                pl = np.zeros(n, ROW)
                pl["tick"], pl["i"], pl["flag"], pl["cell"], pl["gx"], pl["gy"] = tick, -1, np.where(xp, XP | ACTIVE, 0), pads[:, 0], np.nan_to_num(tries.pt[:, 0]), np.nan_to_num(tries.pt[:, 1])
                with open(run / "plan.bin", "ab") as fh:
                    fh.write(pl.tobytes())
            for i in range(n):
                if d[i]:
                    recent[i].clear()
                if tick % 10 == 0:
                    recent[i].append((tick, jp[i]))
            if thinker is not None and tick % 10 == 0:
                thinker.offer(jp)
            for i in np.flatnonzero(d | ((tick % PIECE == 0) & (tick > tick0))):
                rec.close(i, {"ticks": int(tick), "piece": True})
            for i in range(n):
                rec.add(i, tick, "", pads[i], jp[i])
            if store is not None or foot is not None:
                with torch.no_grad():
                    ft = foot(tok3, fr).float().cpu().numpy() if foot is not None else np.zeros((n, 5), np.float32)
                feet = ft[:, :2] if foot is not None else None
            if store is not None:
                row = {"tok": tok.cpu().numpy(), "foot": ft, "y": np.full((n, 4, 2), np.inf, np.float16), "flag": (d * 1 | cuts * 2 | undated * 4).astype(np.uint8), "count": count, "tick": np.full(n, tick), "ev": np.zeros(n, np.uint8),
                       "meter": meter, "ms": np.zeros(n, np.uint8), "thumb": th.cpu().numpy(), "hud": hv, "prob": logp.float().cpu().numpy(), "err": errn.astype(np.float16), "sampled": pads.copy(),
                       "ack": np.array([(0, x, c, t_act, s) for x, c, s in zip(late, seen, seq)], ACK)}
            att.step(tick, own, tries.busy(), pads, errn, ft if foot is not None else None, hv, sim, held, gid)
            exe = pads
            tick += 1
            if hz:
                slack = t0 + (tick - tick0) / hz - time.time()
                stats["late"] += int(slack < -0.05)
                time.sleep(max(0.0, slack))
            if time.time() - last >= 60:
                last, f = time.time(), np.asarray(ftp)
                r = {"minutes": round((last - t0) / 60, 1), "tick": tick, "start_tick": tick0, "tps": round((tick - tick0) * n / (last - t0), 1), "ftp_p50": round(float(np.percentile(f, 50)), 2), "ftp_p99": round(float(np.percentile(f, 99)), 2),
                     "ftp_max": round(float(f.max()), 2), "misses": int((f > MISS).sum()), "timed": len(f), "commanded": round(stats["commanded"] / max(1, stats["ticks"]), 4), "uncommanded": round(1 - stats["commanded"] / max(1, stats["ticks"]), 4),
                     "presses": dict(zip(names or map(str, range(len(presses))), presses.tolist())), "executed": dict(zip(names or map(str, range(len(applied))), applied.tolist())), "sticks_used": int((sticks > 0).sum()), "vram_gb": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2) if dev.type == "cuda" else 0.0, "vram_reserved_gb": round(torch.cuda.max_memory_reserved(dev) / 2 ** 30, 2) if dev.type == "cuda" else 0.0}
                r |= {k: v for k, v in stats.items() if k not in ("commanded", "ticks")} | ({"rt_latency_p99": round(float(np.percentile(rtl, 99)), 2)} if rtl else {})
                r |= {f"{k}_{q}": round(float(np.percentile(v, q) if q != "max" else np.max(v)), 2) for k, v in lat.items() if v for q in (50, 95, 99, "max")}
                r |= {"cap_misses": int((np.asarray(lat["cap"]) > MISS).sum())} if lat["cap"] else {}
                if "missed_deadlines" in info:
                    now = {k: int(info[k].astype(np.int64).sum()) for k in ("missed_deadlines", "missed_actions")}
                    r |= {"game_" + k: v - game.get(k, v) for k, v in now.items()}
                    game = now
                r |= (env.deadline_stats() if hasattr(env, "deadline_stats") else {}) | ({"store_rows": store.rows} if store is not None else {})
                r |= (agent.stats() if hasattr(agent, "stats") else {}) | (thinker.stats() if thinker is not None and hasattr(thinker, "stats") else {}) | att.stats() | (judge.stats() if judge is not None else {})
                ftp, rtl, stats, lat = [], [], collections.Counter(), collections.defaultdict(list)
                log(run, r)
                (run / "commands.pos").write_text(str(cpos))
                if last - tmade >= hour:
                    tmade = last
                    tries.manifest(tick)
                if save and last - snapped >= snap * 60:
                    snapped = last
                    with lock:
                        agent.save(save)
            frames = env.recv().copy()
            d, t_obs = env.dones(), time.perf_counter_ns()
    finally:
        if hasattr(agent, "stop"):
            agent.stop()
        if store is not None:
            if row is not None:
                row["pad"] = row.pop("sampled")
                pend.append(row)
            for r in pend:
                store.add(**r)
            store.close()
        keys.flush()
        for o in list(tries.open):
            tries.save(o)
        tries.manifest(tick)
        att.flush(tick)
        if judge is not None:
            judge.close()
        for i in range(n):
            if gid[i] is not None:
                end(i, "censored")
            rec.close(i, {"ticks": int(tick), "censored": True})
        rec.saver.shutdown()
        pool.shutdown()
        (run / "commands.pos").write_text(str(cpos))
        if save:
            agent.save(save)
    return {"ticks": tick, "start_tick": tick0, "presses": dict(zip(names or map(str, range(len(presses))), presses.tolist())), "executed": dict(zip(names or map(str, range(len(applied))), applied.tolist()))}
