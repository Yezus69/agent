import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
EXE = Path(__file__).resolve().parents[1] / "binaries" / "v2" / "sm64.us.strict.exe"


def make_env(args, run):
    kw = {"buttons": args.buttons and tuple(args.buttons.split(",")), "adapters": args.adapters and tuple(int(a) for a in args.adapters.split(","))}
    kw |= {"exe": Path(args.exe).resolve() if args.exe else EXE, "episode_ticks": args.episode_ticks}
    if not args.realtime:
        kw["stagger"] = not args.no_stagger
    kw = {k: v for k, v in kw.items() if v is not None and v != ""}
    if args.realtime:
        from couch.adapter.sm64_rt import RtFleet

        return RtFleet(args.envs, run / "sims", args.seed, **kw)
    from couch.adapter.fleet import make

    return make(args.envs, run / "sims", args.seed, shards=args.shards, **kw)


class Milestones:
    def __init__(self, run, n, every=300):
        self.path, self.every, self.last, self.t0 = Path(run) / "eval_milestones.jsonl", every, time.time(), time.time()
        self.castle, self.course, self.star = (np.zeros(n, bool) for _ in range(3))
        self.height = np.full(n, -1e9)
        self.tick, self.first_castle, self.first_course = np.zeros(n, int), np.full(n, -1), np.full(n, -1)
        self.landed, self.spawned = np.zeros(n, bool), np.zeros(n, bool)
        self.deaths, self.dying = np.zeros(n, int), np.zeros(n, bool)
        self.base, self.smax, self.events = np.full(n, -1), np.full(n, -1), [[] for _ in range(n)]
        self.total = {"episodes": 0, "castle": 0, "course": 0, "star": 0}
        self.window = self.total | {"course_height_max": None}
        self.available = None
        self.height_available = None
        self.trace = [[] for _ in range(n)]
        self.traced = np.array([1 + max([int(p.stem.split("_")[1]) for p in (Path(run) / "episodes").glob(f"e{i:02d}_?????.npz")], default=-1) for i in range(n)])
        (Path(run) / "eval_trace").mkdir(exist_ok=True)

    def __call__(self, t, d):
        if self.available is None:
            self.available = "level" in t.dtype.names or bool("flags" in t.dtype.names and np.all(t["flags"] & 4))
            self.height_available = "level" in t.dtype.names and "y" in t.dtype.names
            if not self.available:
                self.total["castle"] = self.total["course"] = None
                self.window["castle"] = self.window["course"] = None
        for i in np.flatnonzero(d):
            self.save(i, False)
            for k, v in (("episodes", True), ("castle", self.castle[i]), ("course", self.course[i]), ("star", self.star[i])):
                if self.total[k] is not None:
                    self.total[k] += int(v)
                    self.window[k] += int(v)
            if self.height[i] > -1e9:
                self.window["course_height_max"] = max(self.window["course_height_max"] or -1e9, float(self.height[i]))
            with open(self.path.with_name("eval_episodes.jsonl"), "a") as f:
                f.write(json.dumps({"env": int(i), "episode": int(self.traced[i] - 1), "ticks": int(self.tick[i]), "castle": int(self.first_castle[i]), "course": int(self.first_course[i]), "course_y_max": float(self.height[i]) if self.height[i] > -1e9 else None, "star": bool(self.star[i]), "stars_start": int(self.base[i]), "stars_gained": int(max(self.smax[i] - self.base[i], 0)), "star_events": self.events[i], "deaths": int(self.deaths[i])}) + chr(10))
            self.castle[i] = self.course[i] = self.star[i] = False
            self.height[i], self.tick[i], self.first_castle[i], self.first_course[i], self.landed[i] = -1e9, 0, -1, -1, False
            self.deaths[i], self.dying[i], self.spawned[i] = 0, False, False
            self.base[i], self.smax[i], self.events[i] = -1, -1, []
        if self.available:
            castle = (t["level"] == 6) if "level" in t.dtype.names else (t["flags"] & 8) != 0
            course = (t["level"] == 9) if "level" in t.dtype.names else (t["flags"] & 16) != 0
            self.first_castle = np.where(castle & (self.first_castle < 0), self.tick, self.first_castle)
            self.first_course = np.where(course & (self.first_course < 0), self.tick, self.first_course)
            self.castle |= castle
            self.course |= course
            if self.height_available:
                self.spawned |= course & (t["y"] > 900)
                self.landed |= self.spawned & course & (t["y"] < 100)
                self.height = np.where(course & self.landed, np.maximum(self.height, t["y"]), self.height)
        if "x" in t.dtype.names:
            for i in range(len(t)):
                self.trace[i].append(t[i])
        self.tick += 1
        st = t["stars"].astype(int)
        self.base = np.where(self.base < 0, st, self.base)
        for i in np.flatnonzero(st > np.maximum(self.smax, self.base)):
            self.events[i].append({"tick": int(self.tick[i]), "stars": int(st[i])} | ({k: round(float(t[k][i])) for k in ("level", "x", "y", "z") if k in t.dtype.names}))
        self.smax = np.maximum(self.smax, st)
        self.star |= st > self.base
        dying = (t["flags"] & 2) != 0
        self.deaths += dying & ~self.dying
        self.dying = dying
        if time.time() - self.last >= self.every:
            self.flush()

    def save(self, i, censored):
        if self.trace[i]:
            r = np.array(self.trace[i])
            np.savez(self.path.parent / "eval_trace" / f"e{i:02d}_{self.traced[i]:05d}.npz", censored=censored, **{k: r[k] for k in r.dtype.names if k in ("level", "area", "flags", "stars", "x", "y", "z", "fvel", "action", "health", "face_yaw", "cam_yaw", "cam", "focus")})
        self.trace[i], self.traced[i] = [], self.traced[i] + 1

    def close(self):
        for i in range(len(self.trace)):
            self.save(i, True)
        self.flush()

    def flush(self):
        row = {"minutes": round((time.time() - self.t0) / 60, 1), "window": self.window, "total": self.total, "open_castle": int(self.castle.sum()) if self.available else None, "open_course": int(self.course.sum()) if self.available else None}
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + chr(10))
        self.last, self.window = time.time(), {k: 0 if v is not None else None for k, v in self.total.items()} | {"course_height_max": None}


class DiagnosticTask:
    def __init__(self, n, target, radius, limit, log):
        self.target, self.radius, self.limit, self.log = np.asarray(target, np.float32), radius, limit, log
        self.on, self.fin, self.dist, self.t, self.dying = np.zeros(n, bool), np.zeros(n, bool), np.full(n, np.nan, np.float32), np.zeros(n, int), np.zeros(n, bool)
        self.best, self.window = np.full(n, np.inf, np.float32), []

    def __call__(self, env, frames, patches, d):
        t = env.telem()
        course = t["level"] == 9
        pos = np.stack([t["x"], t["y"], t["z"]], 1)
        dist = np.linalg.norm(pos - self.target, axis=1)
        dying = (t["flags"] & 2) != 0
        r, end = np.zeros(len(t), np.float32), np.zeros(len(t), bool)
        was = self.on.copy()
        prog = np.where(was & np.isfinite(self.dist), np.clip((self.dist - dist) / 400, -1, 1), 0)
        r += prog
        self.best = np.where(was, np.minimum(self.best, dist), self.best)
        self.t += was
        hit, died, late, left = was & (dist < self.radius), was & dying & ~self.dying, was & (self.t >= self.limit), was & (~course | d)
        r += 10 * hit - 3 * died
        end |= hit | died | late | left
        for i in np.flatnonzero(end):
            self.window.append((bool(hit[i]), bool(died[i]), int(self.t[i]), float(self.best[i])))
            with open(self.log, "a") as f:
                f.write(json.dumps({"env": int(i), "hit": bool(hit[i]), "died": bool(died[i]), "late": bool(late[i]), "ticks": int(self.t[i]), "best": float(self.best[i])}) + chr(10))
        self.fin |= end
        self.fin &= course & ~d
        self.on = course & ~self.fin & ~d
        start = self.on & ~was
        self.t, self.best = np.where(start, 0, self.t), np.where(start, dist, self.best)
        self.dist, self.dying = np.where(self.on, dist, np.nan).astype(np.float32), dying
        return r, end, self.on

    def active(self):
        return self.on

    def stats(self):
        w, self.window = self.window, []
        return {"visits": len(w), "hits": sum(x[0] for x in w), "deaths": sum(x[1] for x in w), "best_med": float(np.median([x[3] for x in w])) if w else None}


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--minutes", type=float, required=True)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=0)
    p.add_argument("--film", type=int, default=4)
    p.add_argument("--shards", type=int, default=8)
    p.add_argument("--episode-ticks", type=int, default=3600)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--adapters", default="0")
    p.add_argument("--buttons", default="A,B,Z")
    p.add_argument("--exe")
    p.add_argument("--no-stagger", action="store_true")
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--babble", type=float, default=0.0)
    p.add_argument("--explore", choices=("locator", "oracle"))
    p.add_argument("--oracle-diagnostic", action="store_true")
    p.add_argument("--archive")
    p.add_argument("--locator")
    p.add_argument("--avatar", default=str(Path(__file__).resolve().parents[1] / "runs" / "h0" / "avatar" / "avatar.pt"))
    p.add_argument("--height", type=float, default=4.0)
    p.add_argument("--uphill", type=float, default=0.5)
    p.add_argument("--policy")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--learn", help="save path: PPO on the policy (needs --task or --task-diagnostic)")
    p.add_argument("--task", help="reader.pt: reward from the agent's own HUD reading (coins, stars, lives; course = coin counter shown); without --learn it logs the reward of frozen play")
    p.add_argument("--shuffle-coins", action="store_true", help="control: each env is paid the coin pickups of the previous env")
    p.add_argument("--coin", type=float, default=1.0, help="task: reward per coin increment")
    p.add_argument("--death", type=float, default=20.0, help="task: penalty when a course visit ends in black frames without a star")
    p.add_argument("--plan", help="plan.json written by System 2 (objects, verbs, steps): executed as exploration inside the course; certified successes pay and are imitated")
    p.add_argument("--task-diagnostic", help="x,y,z,radius,limit: reward from TELEMETRY, diagnostic of the learning machinery only")
    p.add_argument("--drill", help="feet head (Spot .pt): self-set goals (a screen point tracked by optical flow + a verb) inside the course (latched by --task's HUD reader); reward = own feet reaching the goal")
    p.add_argument("--verbs", default="0.5,0.3,0.2", help="drill: probabilities of go,jump,pound")
    p.add_argument("--shuffle-goals", action="store_true", help="drill control: the network sees another env's goal; success is measured on its own")
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--director", help="text file with System 2's task: Luna names the next visible target and verb on live frames (asynchronous) and it becomes a drill goal")
    p.add_argument("--director-every", type=int, default=40, help="ticks between System 2 calls per env")
    p.add_argument("--no-self-goals", action="store_true", help="drill: only System 2 sets goals")
    p.add_argument("--verify", action="store_true", help="director: a second independent call on the whole frame with the point ringed must say yes before the point becomes a goal (runs/s3/s2prec: precision 0.39 -> 0.92, recall 0.93 -> 0.85)")
    p.add_argument("--memory", type=int, default=0, help="director: ticks System 1 remembers System 2's target as a DINOv3 prototype of the asked frame and re-finds it on live frames (0 = off)")
    p.add_argument("--match", type=float, default=0.55, help="memory: centred cosine needed to re-find the target")
    p.add_argument("--sight", help="drill: JSON list of {head, verb, at, k, name}: System 1's own detectors of objects System 2 named (Spot heads trained on its labels of own frames); a detection held k ticks becomes a goal with that verb at base - at*height")
    p.add_argument("--mpc", help="forward model .pt: goals are executed by a 10 Hz planner over the learned forward model")
    p.add_argument("--land", type=float, default=12.0, help="mpc: act when the verb's program is predicted to land within this many px of the goal (depth-weighted)")
    p.add_argument("--pound-z", default="6", help="mpc: ticks after the jump press at which pound programs press Z (a vocabulary of timings; the planner and practice choose by predicted landing)")
    p.add_argument("--explore-near", type=float, default=40.0, help="mpc practice: only when the feet are within this many px (depth-weighted) of the goal's ground point")
    p.add_argument("--explore-act", type=float, default=0.0, help="mpc, data collection only: near a jump/pound goal's ground point, try one of the 4 best acts with this probability even when none is predicted to land (practice that teaches the forward model)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--beta-off", type=float, default=1.0)
    p.add_argument("--delay", type=int, default=0, help="lock-step only: apply each pad this many ticks late (real-time latency proxy)")
    p.add_argument("--hold", type=float, default=0.0, help="lock-step only: repeat the previous pad with this probability per env and tick (real-time late decisions proxy)")
    return p


def explorer(args, env, run):
    from couch.agent.explore import MOTION, Explorer, Located, Oracle
    from couch.agent.play import log

    src = Oracle(env.telem, diagnostic=args.oracle_diagnostic) if args.explore == "oracle" else Located(args.locator, args.avatar)
    run.mkdir(parents=True, exist_ok=True)
    still = run / "mind" / "body" / "motion.json"
    still = json.loads(still.read_text())["still"] if still.exists() else MOTION
    ex = Explorer(env.n, src, args.archive or run / "archive.pt", env.buttons, args.seed, args.height, args.uphill, still, env.frame_hw)
    log(run, {"explore": args.explore, "oracle": args.explore == "oracle", "archive": str(ex.file), "cells": len(ex.arc.cells), "height": args.height, "uphill": args.uphill, "still": still, "conv": ex.arc.conv})
    return ex


if __name__ == "__main__":
    p = arguments()
    args = p.parse_args()
    if (args.explore == "oracle") != args.oracle_diagnostic or (args.explore == "locator") != bool(args.locator):
        p.error("--explore oracle needs --oracle-diagnostic (evaluation only); --explore locator needs --locator")
    if args.learn and (not args.policy or bool(args.task_diagnostic) == bool(args.task)):
        p.error("--learn needs --policy and exactly one of --task or --task-diagnostic (telemetry, diagnostic only)")
    if args.task and (not args.policy or args.task_diagnostic):
        p.error("--task needs --policy and excludes --task-diagnostic")
    if args.babble and args.learn:
        p.error("--babble records data; it does not combine with --learn")
    if args.policy and (args.explore or args.shuffle):
        p.error("--policy drives every env alone: no --explore or --shuffle")
    from couch.agent.play import fly, play

    run = Path(args.run)
    env = make_env(args, run)
    miles = Milestones(run, env.n)
    course = None
    try:
        if args.policy:
            from couch.agent.policy import Policy

            net = Policy.load(args.policy, "cuda")
            if args.drill and not net.cfg["gmap"]:
                net = net.grow(1)
            net.path = str(Path(args.policy).resolve())
            ppo = task = None
            if args.learn:
                from couch.agent.ppo import PPO

                ppo = PPO(net, lr=args.lr, beta_off=args.beta_off, gamma=args.gamma)
            if args.task:
                from couch.agent.hud import Reader
                from couch.agent.reward import Task

                if args.drill:
                    from couch.agent.drill import Drill

                    hud = Task(env.n, Reader(args.task), run / "visits.jsonl", coin=0, star=0, death=0, entry=0)
                    director = None
                    if args.director:
                        from couch.agent.director import Director
                        from couch.agent.s2 import S2

                        (run / "director_task.txt").write_text(Path(args.director).read_text())
                        director = Director(env.n, S2(log=str(run / "s2.jsonl")), Path(args.director).read_text().strip(), run / "director.jsonl", every=args.director_every, verify=args.verify, shots=run / "director_shots")
                    task = Drill(env.n, args.drill, lambda e, f, p, d: hud(e, f, p, d)[2], run / "drill.jsonl", seed=args.seed, p=tuple(map(float, args.verbs.split(","))), buttons=tuple(env.buttons), shuffle=args.shuffle_goals, explore=0.2 if args.learn else 0.0,
                                 director=director, self_goals=not args.no_self_goals, memory=args.memory, match=args.match, sight=args.sight)
                else:
                    task = Task(env.n, Reader(args.task), run / "visits.jsonl", coin=args.coin, death=args.death, shuffle=args.shuffle_coins)
            elif args.task_diagnostic:
                x, y, z, radius, limit = map(float, args.task_diagnostic.split(","))
                task = DiagnosticTask(env.n, (x, y, z), radius, int(limit), run / "visits.jsonl")
                (run / "DIAGNOSTIC_TELEMETRY_REWARD").write_text(args.task_diagnostic)
            plan = None
            if args.plan:
                from couch.agent.plan import Plan

                spec = json.loads(Path(args.plan).read_text())
                (run / "plan.json").write_text(json.dumps(spec, indent=1))
                plan = Plan(env.n, spec, env.buttons, run / "plan.jsonl", seed=args.seed)
            mpc = None
            if args.mpc:
                from couch.agent.planner import Planner

                mpc = Planner(env.n, args.mpc, tuple(env.buttons), land=args.land, explore=args.explore_act, near=args.explore_near, seed=args.seed, zs=tuple(int(x) for x in args.pound_z.split(",")))
            out = fly(env, run, args.minutes, net, seed=args.seed, episodes=args.episodes, film=args.film, stride=args.stride, temperature=args.temperature, watch=miles, ppo=ppo, task=task, save=args.learn, delay=args.delay, hold=args.hold, plan=plan, babble=args.babble, mpc=mpc)
        else:
            course = explorer(args, env, run) if args.explore else None
            out = play(env, run, args.minutes, seed=args.seed, episodes=args.episodes, film=args.film, shuffle=args.shuffle, watch=miles, stride=args.stride, babble=args.babble, course=course)
        if args.realtime:
            latency = np.asarray(out["lat_ms"])
            latency = latency[np.isfinite(latency)]
            runtime = {"deadlines": env.deadline_stats(), "frame_to_pad_ms": dict(zip(("p50", "p99"), np.percentile(latency, [50, 99]).tolist())) if len(latency) else {}}
            (run / "runtime.json").write_text(json.dumps(runtime, indent=2))
    finally:
        try:
            miles.close()
            if course is not None:
                course.save()
        finally:
            env.close()
