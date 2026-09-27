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
                f.write(json.dumps({"env": int(i), "episode": int(self.traced[i] - 1), "ticks": int(self.tick[i]), "castle": int(self.first_castle[i]), "course": int(self.first_course[i]), "course_y_max": float(self.height[i]) if self.height[i] > -1e9 else None, "star": bool(self.star[i]), "deaths": int(self.deaths[i])}) + chr(10))
            self.castle[i] = self.course[i] = self.star[i] = False
            self.height[i], self.tick[i], self.first_castle[i], self.first_course[i], self.landed[i] = -1e9, 0, -1, -1, False
            self.deaths[i], self.dying[i], self.spawned[i] = 0, False, False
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
        self.star |= t["stars"] > 0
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
    p.add_argument("--learn", help="save path: PPO on the policy (needs --task-diagnostic)")
    p.add_argument("--task-diagnostic", help="x,y,z,radius,limit: reward from TELEMETRY, diagnostic of the learning machinery only")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--senses", help="locator.pt,map.pt: reward from the agent's own senses (own map height, course entry, new places)")
    p.add_argument("--beta-off", type=float, default=1.0)
    p.add_argument("--skill", help="post.pt,mario.pt[,context.pt[,star.pt]]: object skill (spot the post, approach it, mount it, pound it) overriding the policy while active")
    p.add_argument("--skill-mirror", action="store_true", help="shuffled control: each env steers at the object spotted in another env (rolled by one)")
    p.add_argument("--runup", type=int, default=0, help="skill: run-ups allowed per mount when close and slow (back off, then leap at speed)")
    p.add_argument("--gone", type=int, default=0, help="skill: after on-post pounding, seek the star once the Chomp is unseen for this many ticks (0: old 200-tick context window)")
    p.add_argument("--dj", action="store_true", help="skill: double jump (A 3 ticks, release, A again at tick 9) when close to the star")
    p.add_argument("--delay", type=int, default=0, help="lock-step only: apply each pad this many ticks late (real-time latency proxy)")
    p.add_argument("--hold", type=float, default=0.0, help="lock-step only: repeat the previous pad with this probability per env and tick (real-time late decisions proxy)")
    p.add_argument("--lead", type=float, default=3.0, help="skill: leap when the post is within lead x approach speed (+ margin); real-time latency adds about one tick")
    p.add_argument("--gate", type=float, default=0.0, help="skill: take a run-up instead of a leap when the pixel heading estimate is more than this many degrees off the post (0 = off)")
    p.add_argument("--search", action="store_true", help="skill: after two failed double jumps near the star, jump sideways/back-diagonally in turn")
    p.add_argument("--size", type=float, default=0.0, help="skill: star distance from the star detector's box height, size / h - 900 (33000 fits BoB); 0 = ground-plane back-projection")
    p.add_argument("--lead-arms", default="", help="skill: Thompson-sample the leap lead per approach from these values; reward = own pixel on-post evidence (>= 3 ticks) in the first pound cycle")
    p.add_argument("--point", action="store_true", help="skill: after pounding, System 2 (VLM) points at the Power Star and the skill tracks and jumps into it")
    p.add_argument("--quest", help="quest.json: reward from the task's target probes, HUD deaths and the HUD star digit, with the macro hint; without --learn it logs the reward of frozen play")
    return p


def quest(path, env, run, seed):
    from couch.agent.avatar import Avatar
    from couch.agent.hud import Counter
    from couch.agent.locate import Locator
    from couch.agent.reward import Quest, probes

    root = Path(__file__).resolve().parents[1]
    q = json.loads(Path(path).read_text())
    targets = probes([t | {"probe": str(root / t["probe"])} for t in q["targets"]], "cuda")
    (Path(run) / "quest.json").write_text(json.dumps(q | {"loaded": [{"text": t.text, "near": t.near, "weight": t.weight, "macro": t.macro} for t in targets]}, indent=1))
    check, c = None, q.get("check")
    if c:
        import tempfile

        from PIL import Image

        from couch.agent.label import ask
        from couch.agent.reward import Checker

        d = Path(tempfile.mkdtemp(prefix="check_"))
        counter = [0]

        def judge(frame):
            counter[0] += 1
            p = d / f"{counter[0] % 64}.png"
            Image.fromarray(frame).resize((frame.shape[1] * 2, frame.shape[0] * 2), Image.NEAREST).save(p)
            a = ask(p, c["prompt"], model=c.get("model", "gpt-6-luna"), tag="check", timeout=2)
            return a if isinstance(a, dict) else {}

        check = Checker(judge, workers=int(c.get("workers", 4)), cap=int(c.get("calls", 3000)))
    return Quest(env.n, targets, Locator.load(root / q["locator"]), Avatar(root / q["avatar"], "cuda"), Counter(root / q["hud"], env.n), Path(run) / "visits.jsonl", env.buttons,
                 macro=tuple(q.get("macro", ("A", "A", "", "Z", "Z", "Z"))), p_macro=float(q.get("p_macro", 0.1)), seed=seed, delay=int(q.get("delay", 20)),
                 skip=np.load(root / q["skip"]) if q.get("skip") else None, window=int(q.get("window", 1)),
                 check=check, check_rewards=c.get("rewards") if c else None, check_after=int(c.get("after", 3)) if c else 3, check_gap=int(c.get("gap", 30)) if c else 30, check_cap=int(c.get("cap", 3)) if c else 3)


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
    if args.learn and (not args.policy or sum(map(bool, (args.task_diagnostic, args.senses, args.quest))) != 1):
        p.error("--learn needs --policy and exactly one of --task-diagnostic (telemetry, diagnostic only), --senses or --quest")
    if args.quest and (not args.policy or args.task_diagnostic or args.senses):
        p.error("--quest needs --policy and excludes --task-diagnostic and --senses")
    if args.policy and (args.explore or args.babble or args.shuffle):
        p.error("--policy drives every env alone: no --explore, --babble or --shuffle")
    from couch.agent.play import fly, play

    run = Path(args.run)
    env = make_env(args, run)
    miles = Milestones(run, env.n)
    course = None
    try:
        if args.policy:
            from couch.agent.policy import Policy

            net = Policy.load(args.policy, "cuda")
            net.path = str(Path(args.policy).resolve())
            ppo = task = None
            if args.learn:
                from couch.agent.ppo import PPO

                ppo = PPO(net, lr=args.lr, beta_off=args.beta_off)
                if args.senses:
                    import torch

                    from couch.agent.avatar import Avatar
                    from couch.agent.locate import Locator
                    from couch.agent.reward import Senses

                    lp, mp = args.senses.split(",")
                    task = Senses(env.n, Locator.load(lp), Avatar(args.avatar, "cuda"), float(torch.load(mp, weights_only=False)["step"]), run / "visits.jsonl")
                elif args.task_diagnostic:
                    x, y, z, radius, limit = map(float, args.task_diagnostic.split(","))
                    task = DiagnosticTask(env.n, (x, y, z), radius, int(limit), run / "visits.jsonl")
                    (run / "DIAGNOSTIC_TELEMETRY_REWARD").write_text(args.task_diagnostic)
            if args.quest:
                task = quest(args.quest, env, run, args.seed)
            skill = None
            if args.skill:
                from couch.agent.avatar import Avatar
                from couch.agent.skill import Feet, Mount, Pointer
                from couch.agent.spot import Spot

                post, mario, *ctx = args.skill.split(",")
                skill = Mount(env.n, Spot(post), Feet(Avatar(mario, "cuda")) if mario.endswith("avatar.pt") else Spot(mario), env.buttons, run / "skill.jsonl", context=Avatar(ctx[0], "cuda") if ctx else None,
                              pointer=Pointer() if args.point else None, mirror=args.skill_mirror, star=Spot(ctx[1]) if len(ctx) > 1 else None, runup=args.runup, gone=args.gone, dj=args.dj, lead=args.lead, search=args.search, size=args.size, gate=args.gate, arms=tuple(float(x) for x in args.lead_arms.split(",") if x))
            out = fly(env, run, args.minutes, net, seed=args.seed, episodes=args.episodes, film=args.film, stride=args.stride, temperature=args.temperature, watch=miles, ppo=ppo, task=task, save=args.learn, skill=skill, delay=args.delay, hold=args.hold)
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
