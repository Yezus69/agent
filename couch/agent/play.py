import contextlib
import copy
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from couch.agent.motor import ATTEMPT_OK, BACK, DEALT, DEATH, ENTRY, EXIT, FADE, HIT, MILESTONE
from couch.agent.novelty import jpeg
from couch.agent.player import ONTOP, words
from couch.agent.sense import HIT, outcome as cut
from couch.agent.policy import counters, start_pad
from couch.agent.replay import store
from couch.perception.encoder import Eyes

PIECE = 9000


def dump(path, **cols):
    with open(path.with_suffix(".tmp"), "wb") as fh:
        np.savez(fh, **cols)
    os.replace(path.with_suffix(".tmp"), path)


class Recorder:
    def __init__(self, run, n, film, stride=1, keep=40):
        self.path, self.stars = Path(run) / "episodes", Path(run) / "stars"
        self.path.mkdir(parents=True, exist_ok=True)
        self.film, self.stride, self.keep, self.off = film, stride, keep, False
        self.saver = ThreadPoolExecutor(1)
        self.ep = np.array([1 + max([int(p.stem.split("_")[1]) for p in self.path.glob(f"e{i:02d}_?????.npz")], default=-1) for i in range(n)])
        self.rows, self.frames = [[] for _ in range(n)], [[] for _ in range(n)]

    def add(self, i, tick, label, pad, jpg):
        if self.off:
            return
        if tick % 10 == 0:
            self.rows[i].append((tick, label, jpg))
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


def outcome_log(run, store, rows, wm=None):
    if not rows:
        return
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


def drive(env, run, minutes, tokens, foot, flow, dyn, pointer=None, labels=None, learner=None, seed=0, film=4, hz=0.0, watch=None, samples=256, save=None, still=True, store=None, reader=None, study=None, ground=None, dodge=False, avoid=False, support=0.0, afloat=(), eps=0.0, jitter=0, harm=None, sense=None, keep=0.0, fast=0, student=None, starm=None, options=None, device="cuda", outcome=None,
          trigger=None, verifier=None, ask_floor=0.0, checker=None, tick0=0, crl=None, brake=0.0, brake_arm=None, pgap=0, luna=None, ents=None, practice=None):
    from couch.agent.motor import Asks, Chunks, Planner, Program, Ring, onehot, subgoal
    run, dev, n = Path(run), torch.device(device), env.n
    run.mkdir(parents=True, exist_ok=True)
    eyes, rec, pool = Eyes(dev, env.frame_hw, batch_size=n), Recorder(run, n, film, 1, 40), ThreadPoolExecutor(8)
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
    tok3 = foot3 = ent = None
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
    MODES = ("ready", "uniform", "current")
    omode, oat, oarm, oready, omove, ointent, owait = np.full(n, -1), np.full(n, -1), np.zeros(n, int), np.zeros(n, bool), [None] * n, [None] * n, []

    def olog(i, stage, **kw):
        with open(run / "experiments.jsonl", "a") as fh:
            fh.write(json.dumps({"kind": "option", "stage": stage, "env": int(i), "tick": tick, "mode": MODES[omode[i]], "armed": int(oarm[i]), "intent": ointent[i]} | kw) + "\n")

    def oclose(i, stage, **kw):
        olog(i, stage, wait=int(tick - oarm[i]), **kw)
        omode[i], oat[i], oready[i] = -1, -1, False

    def option(i):
        if options is None or prog.then[i] is None or not prog.then[i][:, 1:].any():
            return
        ex = pointer.last[i][-1][3] if getattr(pointer, "last", None) and pointer.last[i] else ""
        omode[i], oarm[i], oready[i], ointent[i] = int(armrng.choice(3, p=options)), tick, False, intent[i]
        omove[i] = f"{ex} (pressing {words(prog.then[i], names)})" if ex else words(prog.then[i], names)
        oat[i] = tick + (int(armrng.choice(owait)) if len(owait) >= 20 else int(armrng.integers(0, 81))) if omode[i] == 1 else -1
        olog(i, "armed", at=int(oat[i]), move=omove[i], p=[float(x) for x in options])

    def launch(idx, by):
        idx = list(idx)
        hit = [i for i in idx if omode[i] >= 0 and prog.then[i] is not None]
        prog.arrived(idx)
        for i in hit:
            if by == "ready":
                owait.append(int(tick - oarm[i]))
            mids[i] = ("option:" + MODES[omode[i]], ointent[i], max(0, int(prog.lastdelay[i])))
            oclose(i, "fired", by=by, delay=int(prog.lastdelay[i]))
    calm, edge, wasprog, offside = np.zeros(n, int), np.full(n, -1), np.zeros(n, bool), np.zeros(n, bool)
    names, allow = list(getattr(env, "buttons", ())), np.ones((n, len(env.factors) - 1), bool)
    gap, fhist, held, heldat = np.zeros(n), torch.zeros(n, 10, 2, device=dev), [None] * n, np.zeros(n, int)
    freet, cutat, cuts, lastjump = np.zeros(n, int), np.full(n, -1), np.zeros(n, bool), np.zeros(n)
    sides = ("left", "right", "top", "bottom")
    brake_arm, braked = np.ones(n, bool) if brake_arm is None else np.asarray(brake_arm, bool), np.zeros(n, bool)

    def wpad(p):
        return any(w["pads"] is not None and np.array_equal(w["pads"], p) for w in getattr(pointer, "wps", ()))
    live = pointer is not None and not getattr(pointer, "instant", False)
    report = pointer.report if hasattr(pointer, "report") else (lambda i, what: None)
    attempt = (lambda i, phrase, kind, secs=0.0: pointer.attempt(phrase, kind, secs, env=i)) if hasattr(pointer, "attempt") else (lambda i, phrase, kind, secs=0.0: None)
    same = pointer.same if hasattr(pointer, "same") else (lambda a, b: a == b)
    tk, tlive, tarmt, tpend, tsig, tdead = [None] * n, np.zeros(n, bool), np.full(n, -1), [None] * n, [None] * n, np.zeros(n, bool)
    tpt, tptv, trd, trdi = torch.zeros(n, 2, device=dev), np.zeros(n, bool), np.full(n, -10 ** 9), [None] * n
    okat, chk, mtick = np.full(n, -10 ** 9), np.full(n, -10 ** 9), np.full(n, -10 ** 9)
    claims, dark, evt, flo, tptat = {}, np.zeros(n, int), np.full(n, -10 ** 9), np.full(n, -10 ** 9), np.zeros(n, int)
    abz = [1 + names.index(b) for b in ("A", "B", "Z") if b in names]
    watchfades = trigger is not None or verifier is not None or bool(ask_floor)
    if trigger is not None:
        from couch.agent.trigger import features
        stats |= {"armed": 0, "fired": 0}
    if verifier is not None:
        stats |= {"claims": 0, "verified": 0, "verified_stars": 0, "milestones": 0}
    if ask_floor:
        stats["floored"] = 0

    def tlog(kind, i, **kw):
        with open(run / "experiments.jsonl", "a") as fh:
            fh.write(json.dumps({"kind": kind, "env": int(i), "tick": tick} | kw) + "\n")

    def vertical(p):
        hit = np.flatnonzero(p[:, abz].any(1)) if abz and p is not None and len(p) else []
        return len(hit) > 0 and bool((p[:hit[0] + 1, 0] == start[0]).all())

    def tarm(i, key, place, p, cycles, expect, src, on=None):
        tk[i], tlive[i], tarmt[i], tpend[i] = (key, place, p, cycles, expect, src, words(p, names), vertical(p) if on is None else on), True, tick, None
        trigger.arm(i, tick, key, p, tk[i][6], expect)
        stats["armed"] += 1
        tlog("armed", i, key=key, place=place, src=src, move=tk[i][6], vertical=tk[i][7], cycles=int(cycles))

    def tdisarm(i, why):
        if trigger is not None and tk[i] is not None:
            if tlive[i]:
                trigger.disarm(i, why)
            tlog("disarmed", i, key=tk[i][0], why=why)
        tk[i], tlive[i], tpend[i], trdi[i] = None, False, None, None

    def tmatch(i):
        return tk[i] is not None and (same(tk[i][1], intent[i]) if tk[i][1] else intent[i] is None)

    def tthen(i, p):
        if trigger is None or p is None or not p[:, 1:].any():
            prog.arm(i, p)
            option(i)
            return False
        tarm(i, intent[i] or "the go point", intent[i], p, 1, pointer.last[i][-1][3] if getattr(pointer, "last", None) and pointer.last[i] else "", "then")
        return True

    def gmove(i):
        if omode[i] >= 0 and prog.then[i] is not None:
            return omove[i], vertical(prog.then[i])
        if trigger is not None and tlive[i] and tmatch(i):
            return (f"{tk[i][4]} (pressing {tk[i][6]})" if tk[i][4] else tk[i][6]), tk[i][7]
        return None, False

    def standing(i):
        w = pointer.waypoint(i) if hasattr(pointer, "waypoint") else None
        p = w.get("pads") if w else None
        own = [(w["id"], w["phrase"], p, 1, w.get("expect", ""), None)] if p is not None and len(p) and p[:, 1:].any() else []
        return own + (pointer.standing(i) if hasattr(pointer, "standing") else [])

    def claim(i, t, kind, place, expect, fid, *rest):
        cid = verifier.claim(i, t, kind, place or "", expect, fid=fid)
        claims[cid] = (kind, fid, *rest)
        stats["claims"] += 1
        tlog("claim", i, cid=str(cid), claim=kind, place=place, expect=expect)
    def hands(i, x, y):
        from couch.agent.practice import options
        with lock, torch.no_grad():
            return options(crl, dyn, tok3, prev, foot3, i, x, y)
    if practice is not None and crl is not None:
        practice.hands = hands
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
                tdisarm(i, "restart")
                evt[i], tdead[i], tptv[i] = tick, True, False
            if watchfades:
                lum = frames[:, ::4, ::4].reshape(n, -1).mean(1)
                dark = np.where((lum < 24) | (lum > 250), dark + 1, 0)
                for i in np.flatnonzero(dark == 5):
                    evt[i] = tick
                    if verifier is not None and hasattr(pointer, "in_course") and pointer.in_course(i):
                        claim(i, tick - 5, "star", intent[i], "a star was collected: the star dance played, then the screen faded", None, None, intent[i], None)
                    tdead[i], tptv[i] = True, False
                    tdisarm(i, "fade")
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
                    ent = ents.step(frames, patches, tok, d)
                    if crl is not None:
                        crl.see(ent)
                    stats["tracks"], stats["ent_lag"] = float((ent[:, :, 10] > 0).sum(1).mean()), ents.stats["det_lag"]
                prev = torch.as_tensor(hist.transpose(1, 0, 2), device=dev)
                phys = torch.as_tensor(ahist.transpose(1, 0, 2), device=dev) if remap is not None else prev
                moved, vis = flow.carry(torch.cat([goal[:, None], asks.pts, gk.pts, haz, qpt[:, None]] + ([tpt[:, None]] if trigger is not None else []), 1), tok3[:, 1], tok3[:, 2], phys)
                goal, haz, qpt = moved[:, 0], moved[:, 601:609], moved[:, 609]
                if trigger is not None:
                    tpt = moved[:, 610]
                still_cam = ((moved[:, 1:301] - asks.pts).norm(dim=-1).mean(1) < 1.0).cpu().numpy()
                calm = np.where(still_cam, calm + 1, 0)
                asks.update(moved[:, 1:301], vis[:, 1:301])
                gk.update(moved[:, 301:601], vis[:, 301:601])
                hage += 1
                hlive[torch.as_tensor(hage > 30, device=dev)] = 0
                jump = (1 - torch.nn.functional.cosine_similarity(tok3[:, 1].float().flatten(1), tok3[:, 2].float().flatten(1), dim=1)).cpu().numpy()
                cuts, lastjump = (lastjump > 0.35) & (jump < 0.15) & ~d, jump
                cutat[cuts] = tick
                tptv[cuts], evt[cuts] = False, tick
                hlive[torch.as_tensor(cuts, device=dev)] = 0
                for i in np.flatnonzero(cuts & np.array([h is not None for h in held])):
                    held[i] = None
                    report(i, "the camera cut to a new view, so a waiting instruction decided on the old view was dropped")
                for i in np.flatnonzero(cuts & has & (edge < 0)):
                    report(i, "the camera cut to a new view, so the target was dropped" + (f"; the controller looks for '{intent[i]}' on the new view" if intent[i] else "; decide again from the new frames"))
                    has[i], frame[i], lift[i], follow[i] = False, False, False, False
                    prog.arm(i, None)
                    stats["cuts"] += 1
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
                if practice is not None:
                    pointer.paused[:] = practice.engaged()
                    for i in np.flatnonzero(pointer.paused):
                        held[i] = None
                outs = pointer.step(tick, ready, ent) if hasattr(pointer, "step") else pointer(tick, ready)
                if practice is not None:
                    outs = [None if pointer.paused[i] else o for i, o in enumerate(outs)]
                outcome_log(run, store, outcomes(pointer, tick, sense), crl)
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
                for i, a in enumerate(outs):
                    if a is None:
                        continue
                    if live and cutat[i] > pointer.asked[i] and not (a[0] == "goal" and len(a) > 5 and a[5] in ("held", "lost")):
                        report(i, "the camera cut to a new view after the frames you saw, so that instruction was dropped; decide again")
                        stats["cuts"] += 1
                        continue
                    prog.arm(i, None)
                    if omode[i] >= 0:
                        oclose(i, "replaced")
                    edge[i], offside[i], follow[i] = -1, False, False
                    if harm is not None:
                        arm[i] = armrng.choice(3, p=harm.arms)
                        with open(run / "arms.jsonl", "a") as fh:
                            fh.write(json.dumps({"env": int(i), "tick": tick, "arm": int(arm[i])}) + "\n")
                    old = intent[i]
                    queue[i] = [x for x in (a[-1] if a[0] in ("goal", "edge", "program") and len(a) in (3, 4, 7) and isinstance(a[-1], list) else []) if isinstance(x, str) and x]
                    intent[i] = queue[i][0] if queue[i] else None
                    if outcome is not None and old != intent[i]:
                        outcome.boundary(i, tick, "replaced")
                    if not same(old, intent[i]):
                        attempt(i, old, "replaced")
                        attempt(i, intent[i], "tries")
                        iage[i] = 0
                    if trigger is not None:
                        tptv[i], tdead[i] = False, False
                        if tk[i] is not None and (tpend[i] == "done" or (tk[i][5] == "then" and not (tk[i][1] and any(same(tk[i][1], x) for x in queue[i])))):
                            tdisarm(i, "answered")
                    if a[0] == "program":
                        prog.set(i, a[1], len(a) > 2 and a[2], pgap if wpad(a[1]) else 0)
                        has[i], frame[i], lift[i], wasprog[i] = False, False, False, True
                        stats["programs"] += 1
                        continue
                    prog.clear(i)
                    wasprog[i] = False
                    allow[i] = a[0] == "frame"
                    for b in (a[3] if a[0] == "goal" and isinstance(a[3], list) else []):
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
                            lost = f" (its then-program stays armed for '{intent[i]}')" if tthen(i, a[4]) else " (its then-program runs when the body reaches the intent)"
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
                    tthen(i, a[4] if isinstance(a[4], np.ndarray) and len(a[4]) else None)
                    if trigger is not None:
                        tpt[i], tptv[i], tptat[i] = q, True, tick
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
                launch(np.flatnonzero(fire), "arrival")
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
                        if omode[i] >= 0 and not oready[i] and a.get("ready") and a["t"] >= oarm[i]:
                            oready[i] = True
                            oat[i] = tick if omode[i] == 0 else oat[i]
                            olog(i, "ready", seen=int(a["t"]))
                        if trigger is not None and tlive[i] and tmatch(i) and a["t"] >= tarmt[i] and (a.get("ready") or (a["done"] and not tk[i][7])):
                            trd[i], trdi[i] = a["t"], intent[i]
                            if a["done"]:
                                continue
                        if a["done"]:
                            if verifier is not None and hasattr(pointer, "waypoint"):
                                w = pointer.waypoint(i)
                                claim(i, tick, "arrival", intent[i], w.get("expect", "") if w else "", None, None, intent[i], None)
                            if outcome is not None:
                                outcome.boundary(i, tick, "reached")
                            report(i, f"the body reached '{intent[i]}'" + (" and ran the then-program" if prog.then[i] is not None else ""))
                            attempt(i, intent[i], "reached", iage[i] / 10)
                            launch([i], "done")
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
                            ground.ask(i, tick, frames[i], intent[i] if want[i] else None, *(gmove(i) if want[i] else (None, False)))
                ring.step(tick, tok3[:, -1], foot3[:, -1])
                sev = smeter = None
                if sense is not None:
                    sev, smeter = sense.step(torch.from_numpy(frames).to(dev), tok3, foot3, torch.as_tensor(d, device=dev))
                    hit = (sev & HIT) > 0
                    with open(run / "sense.bin", "ab") as fh:
                        fh.write(np.stack([(sense.p * 255).byte().cpu().numpy(), (sense.risk[:, 2] * 255).clamp(0, 255).byte().cpu().numpy()], 1).tobytes())
                    dealt = (sev & DEALT) > 0
                    outcome_log(run, store, [(int(i), "hit", HIT, tick, 0) for i in np.flatnonzero(hit)] + [(int(i), "dealt", DEALT, tick, 0) for i in np.flatnonzero(dealt)], crl)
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
                            outcome_log(run, store, [(int(i), "milestone", MILESTONE, tick, max(tick - info["tick"], 0))], crl)
                        tlog("verdict", i, cid=str(cid), claim=kind, verdict=verdict, info=str(info)[:300])
                        if c is None:
                            continue
                        _, fid, key, place, move = c
                        info = str(info.get("evidence", "") if isinstance(info, dict) else info)[:200]
                        if kind in ("program", "pound"):
                            if verdict != "abstain":
                                trigger.outcome(fid, yes, "luna")
                                attempt(i, place, "verified" if yes else "not_verified")
                            report(i, f"your program ({move}) at '{place or 'the go point'}' was " + (f"verified: {info}" if yes else f"not verified ({verdict}): {info}"))
                            if tk[i] is not None and tk[i][0] == key and tpend[i] == "wait":
                                tpend[i] = "done" if yes else "again"
                        elif kind == "star":
                            stats["verified_stars"] += int(yes)
                            report(i,"the screen faded while this body was in a course; the verifier judged " + (f"that a star was collected: {info}" if yes else f"that no star was collected ({verdict}): {info}"))
                if practice is not None:
                    hurt = (sev & HIT) > 0 if sev is not None else np.zeros(n, bool)
                    for i, act in enumerate(practice.step(tick, ent, foot3[:, -1].float().cpu().numpy(), pointer.inside, frames, hurt, d, prog.active(), tok3[:, -1], jp)):
                        if act is None:
                            continue
                        if act[0] == "goal":
                            if not has[i] or frame[i] or edge[i] >= 0:
                                plan.best[i] = None
                            goal[i] = torch.tensor(act[1:], device=dev)
                            has[i], frame[i], lift[i], follow[i], edge[i], left[i], allow[i] = True, False, False, False, -1, 200, False
                        elif act[0] == "pads":
                            prog.set(i, act[1])
                            has[i] = False
                        elif act[0] == "clear":
                            prog.clear(i)
                        else:
                            hp = pointer.handoff(i, act[1])
                            if hp is not None:
                                prog.set(i, hp, 1, pgap if wpad(hp) else 0)
                                wasprog[i] = True
                            has[i] = False
                    outcome_log(run, store, [(int(i), "attempt_ok", ATTEMPT_OK, tick, int(back)) for i, back in practice.marks], crl)
                    practice.marks.clear()
                win, stay = np.zeros(n, bool), np.zeros(n, bool)
                if trigger is not None:
                    for i in range(n):
                        if tdead[i] or (tk[i] is not None and tk[i][5] == "then"):
                            continue
                        st = standing(i)
                        cand = [x for x in [intent[i]] + queue[i] if x]
                        sig = (tuple(cand), tuple(s[0] for s in st), None if tk[i] is None else tk[i][0])
                        if sig == tsig[i]:
                            continue
                        tsig[i] = sig
                        if tk[i] is not None and all(s[0] != tk[i][0] for s in st):
                            tdisarm(i, "cleared")
                        if tk[i] is not None and any(same(tk[i][1], x) for x in cand):
                            continue
                        best = next((s for x in cand for s in st if same(s[1], x)), None)
                        if best is not None:
                            tarm(i, *best[:5], "standing", best[5])
                    pa = prog.active()
                    for i in np.flatnonzero(~pa & np.array([p == "again" for p in tpend])):
                        tarm(i, *tk[i][:6], tk[i][7])
                    tm = np.array([bool(tlive[i]) and tmatch(i) for i in range(n)]) & (~practice.engaged() if practice is not None else True)
                    inpos = tm & np.array([trdi[i] is not None and trdi[i] == intent[i] and tick - trd[i] <= 30 for i in range(n)])
                    tdist = (tpt - foot3[:, -1, :2]).norm(dim=-1).cpu().numpy()
                    near = tm & tptv & (tdist < 60)
                    if ground is None or checker is not None:
                        spot = near & (tdist < 15) & (foot3[:, -1, 3] > 0.5).cpu().numpy()
                        if checker is not None:
                            for mid, _, yes in checker.verdicts():
                                b, t = (int(x) for x in mid.split(":"))
                                okat[b] = t if yes else okat[b]
                                stats["ontop_yes"] = stats.get("ontop_yes", 0) + int(bool(yes))
                            for mid, _, yes in luna.verdicts(("ontop",)) if luna is not None else ():
                                b = int(mid.split(":")[0])
                                if yes is None and tk[b] is not None:
                                    checker.ontop(f"{b}:{tick}", frames[b], tk[b][1] or intent[b] or "")
                                okat[b] = tick if yes else okat[b]
                                stats["ontop_yes"] = stats.get("ontop_yes", 0) + int(bool(yes))
                            for i in np.flatnonzero(spot & np.array([tk[i] is not None and tk[i][7] and (luna is None or not luna.busy("ontop", i)) for i in range(n)]) & (tick - chk >= 15)):
                                what = tk[i][1] or intent[i] or ""
                                if luna is None or not luna.ask("ontop", f"{i}:{tick}", i, tick, frames[i], ONTOP.format(intent=what)):
                                    checker.ontop(f"{i}:{tick}", frames[i], what)
                                chk[i] = tick
                                stats["ontop_asks"] = stats.get("ontop_asks", 0) + 1
                            spot = spot & ((tick - okat <= 15) | ~np.array([tk[i] is not None and tk[i][7] for i in range(n)]))
                        inpos = inpos | spot
                    vert = np.array([tk[i] is not None and tk[i][7] for i in range(n)])
                    win = tm & ~pa & (inpos | near)
                    stay = win & (foot3[:, -1, 3] > 0.5).cpu().numpy() & (inpos | (near & (tdist < 12) & ~vert))
                    with lock, torch.no_grad():
                        feats = features(foot3, fhist, torch.where(torch.as_tensor(tptv, device=dev)[:, None], tpt, goal), np.where(tptv, tick - tptat, 0), tok3)
                    trigger.step(tick, win & (inpos | ~vert), feats)
                    for i, fid, p in trigger.last_fired():
                        r = tk[i]
                        prog.set(i, p, r[3], pgap if r[5] == "standing" and wpad(p) else 0)
                        has[i], follow[i], wasprog[i], tlive[i], stay[i] = False, False, True, False, False
                        tpend[i], mids[i] = "wait" if verifier is not None else "again", ("trigger", r[1], -1)
                        stats["fired"] += 1
                        why = "the grounder judged the body in position" if inpos[i] else f"the body was {int(tdist[i])} px from your point"
                        report(i, f"the controller fired your {'standing program' if r[5] == 'standing' else 'then-program'} ({r[6]}) for '{r[1] or 'the go point'}' at a moment its own timing test chose ({why}), not at your answer")
                        tlog("firing", i, fid=str(fid), key=r[0], place=r[1], src=r[5], inpos=bool(inpos[i]), dist=round(float(tdist[i]), 1) if tptv[i] else None, vertical=bool(r[7]))
                        if hasattr(pointer, "fired"):
                            pointer.fired(i, r[4], "trigger", r[0])
                        if verifier is not None:
                            claim(i, tick, "pound" if r[7] else "program", r[1], r[4], fid, r[0], r[1], r[6])
                    stats["windows"] = stats.get("windows", 0) + int(win.sum())
                    stats["stays"] = stats.get("stays", 0) + int(stay.sum())
                idle = ~has & ~prog.active()
                hold = np.zeros(n, bool)
                if dodge and avoid and ground is not None:
                    hold = idle & ((((haz - foot3[:, -1, None, :2]).norm(dim=-1) < 80) & (hlive > 0)).any(1) & (foot3[:, -1, 2] > 0.5)).cpu().numpy()
                    stats["holds"] += int(hold.sum())
                    stats["follow"] = stats.get("follow", 0) + int((has & follow).sum())
                hm, stop = torch.as_tensor(hold, device=dev)[:, None], hold.copy()
                if brake:
                    wp = [pointer.waypoint(i) if hasattr(pointer, "waypoint") else None for i in range(n)]
                    pads = np.array([w is not None and w.get("pads") is not None for w in wp])
                    if getattr(pointer, "near", 0):
                        brk = pointer.nearby() & ~(has & frame) & brake_arm & pads
                        stop |= brk & ~has
                    else:
                        brk = ((has & ~frame & (edge < 0) & (gap < brake)) | (pointer.engaged() if hasattr(pointer, "engaged") else False)) & brake_arm & pads
                    for i in np.flatnonzero(brk & ~braked):
                        tlog("brake", i)
                    braked = brk
                    stats["brakes"] = stats.get("brakes", 0) + int(brk.sum())
                    hold = hold | brk
                idx = list(np.flatnonzero((has | hold) & ~stay))
                if idx:
                    aim = torch.where(torch.as_tensor(stop, device=dev)[:, None], foot3[:, -1, :2], goal)
                    keep = hlive * (((haz - aim[:, None]).norm(dim=-1) > 40) | hm) if ground is not None and avoid else None
                    wet = ((foot3[:, -1, 3] < 0.3) & (foot3[:, -1, 4] < 0.3)).cpu().numpy()
                    use = allow.copy()
                    for b in afloat:
                        if b in names:
                            use[wet, names.index(b)] = True
                    for i in np.flatnonzero(win):
                        use[i] |= tk[i][2][:, 1:].any(0)
                        if "A" in names:
                            use[i, names.index("A")] = True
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
                                        haz=(haz[idx], keep[idx]) if keep is not None else None, hold=hold[idx], risk=risk)
                    stats["plans"] += len(idx)
                if pointer is not None and live:
                    new[idle & ~hold] = start
                elif pointer is not None and still:
                    new[~has & ~prog.active() & np.array([f is not None for f in pointer.fut])] = start
                new[stay] = start
                if options is not None:
                    for i in np.flatnonzero((omode >= 0) & (omode < 2) & (oat >= 0) & (oat <= tick)):
                        if prog.active()[i]:
                            oat[i] = -1 if omode[i] == 0 else oat[i]
                            oready[i] = False if omode[i] == 0 else oready[i]
                            continue
                        if prog.then[i] is None:
                            continue
                        report(i, "the controller judged the body in position for your then-program and ran it" if omode[i] == 0 else
                               f"the controller ran your then-program {(tick - oarm[i]) / 10:.1f} s after your answer at a random moment (a timing test), not because the body was in position")
                        launch([i], MODES[omode[i]])
                        has[i], follow[i] = False, False
                    for i in np.flatnonzero((omode >= 0) & np.array([t is None for t in prog.then])):
                        oclose(i, "expired", why="death" if d[i] else "cleared")
                    stats["options"] = int((omode >= 0).sum())
                running = prog.active()
                owned = (has | hold) & ~running
                prog(new)
                if crl is not None:
                    stats |= crl.step(tick, tok3, prev, foot3, new, d, cuts | (dark > 0), [None if practice is not None and practice.mode[i] else pointer.waypoint(i) for i in range(n)] if hasattr(pointer, "waypoint") else None)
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
                if trigger is not None:
                    trigger.save()
                    row |= {"armed_now": int(tlive.sum())} | trigger.stats()
                if verifier is not None:
                    row |= {"verify_" + k: v for k, v in verifier.cost().items()}
                if luna is not None:
                    row |= luna.stats()
                if pointer is not None and hasattr(pointer, "stats"):
                    row |= pointer.stats()
                if ents is not None:
                    row |= {"ent_" + k: v for k, v in ents.stats.items()}
                if practice is not None:
                    row |= practice.stats()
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
        if trigger is not None:
            trigger.save()
    return {"ticks": tick, "start_tick": first_tick} | stats
