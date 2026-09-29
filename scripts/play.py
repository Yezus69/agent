import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
EXE = Path(__file__).resolve().parents[1] / "binaries" / "v3" / "sm64.us.strict.exe"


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


class Errands:
    def __init__(self, run, n, world, bank, arm, lo, hi, ticks, radius, cool=30, warm=50, level=9, seed=0, watch=None):
        self.path, self.n, self.world, self.arm, self.watch = Path(run) / "errands.jsonl", n, world, arm, watch
        self.z, self.x, self.pos = bank
        self.lo, self.hi, self.ticks, self.radius, self.cool, self.warm, self.level = lo, hi, ticks, radius, cool, warm, level
        self.rng = np.random.default_rng([seed, 23])
        self.goal, self.t, self.d0, self.dmin, self.t0 = np.full(n, -1), np.zeros(n, int), np.zeros(n), np.zeros(n), np.zeros(n, int)
        self.inside, self.rest, self.window = np.zeros(n, int), np.zeros(n, int), []

    def close(self, i, end, dist):
        row = {"env": int(i), "arm": self.arm, "goal": int(self.goal[i]), "d0": round(float(self.d0[i])), "dmin": round(float(self.dmin[i])), "dend": round(float(dist)), "ticks": int(self.t[i]), "end": end, "hit": end == "hit",
               "trace": f"e{i:02d}_{self.watch.traced[i]:05d}", "t0": int(self.t0[i]), "gpos": [round(float(x)) for x in self.pos[self.goal[i]]]}
        self.window.append(row)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + chr(10))
        self.goal[i], self.rest[i] = -1, self.cool
        self.world.set(i, None)

    def __call__(self, t, d):
        if self.watch:
            self.watch(t, d)
        pos = np.stack([t["x"], t["y"], t["z"]], 1).astype(np.float64)
        here = (t["level"] == self.level) & ~d
        self.inside = np.where(here, self.inside + 1, 0)
        self.rest = np.maximum(self.rest - 1, 0)
        if self.arm == "oracle":
            self.world.oracle[:] = -1
            for i in np.flatnonzero(self.goal >= 0):
                g = self.pos[self.goal[i]]
                th = np.arctan2(g[0] - pos[i, 0], g[2] - pos[i, 2]) - float(t["cam_yaw"][i]) * 2 * np.pi / 65536
                sx, sy = np.sin(th), -np.cos(th)
                k = max(abs(sx), abs(sy))
                self.world.oracle[i] = int(round(sy / k * 2) + 2) * 5 + int(round(sx / k * 2) + 2)
        for i in range(self.n):
            if self.goal[i] >= 0:
                dist = float(np.linalg.norm(pos[i] - self.pos[self.goal[i]]))
                self.t[i] += 1
                self.dmin[i] = min(self.dmin[i], dist)
                if not here[i]:
                    self.close(i, "left", dist)
                elif dist < self.radius:
                    self.close(i, "hit", dist)
                elif self.t[i] >= self.ticks:
                    self.close(i, "timeout", dist)
            elif self.inside[i] >= self.warm and self.rest[i] == 0:
                gap = np.linalg.norm(self.pos - pos[i], axis=1)
                ok = np.flatnonzero((gap >= self.lo) & (gap <= self.hi))
                if not len(ok):
                    continue
                j = int(self.rng.choice(ok))
                self.goal[i], self.t[i], self.d0[i], self.dmin[i], self.t0[i] = j, 0, gap[j], gap[j], len(self.watch.trace[i]) - 1
                if self.arm == "world":
                    self.world.set(i, self.z[j], self.x[j])
                elif self.arm == "shuf":
                    k = int(self.rng.choice(ok))
                    self.world.set(i, self.z[k], self.x[k])

    def stats(self):
        w, self.window = self.window, []
        done = [r for r in w if r["end"] != "left"]
        return {"errands": len(w), "hits": sum(r["hit"] for r in w), "left": len(w) - len(done), "hit_rate": round(sum(r["hit"] for r in done) / max(len(done), 1), 3),
                "gain_med": round(float(np.median([r["d0"] - r["dmin"] for r in done])), 1) if done else None}


def bank(model, prep, held, every=5, level=9, device="cuda"):
    import torch

    from couch.agent.world import World

    m = World.load(model.split(",")[0], device)
    d = Path(prep)
    names = json.loads((d / "files.json").read_text())
    ok, file, tel = (np.load(d / f"{k}.npy", mmap_mode="r") for k in ("ok", "file", "tel"))
    hold = np.array([any(nm.startswith(h) for h in held) for nm in names])
    idx = np.flatnonzero(np.asarray(ok) & hold[np.asarray(file)] & (np.asarray(tel)[:, 0] == level))[::every]
    pooled, win, misc = (np.load(d / f"{k}.npy", mmap_mode="r") for k in ("pooled", "win", "misc"))
    with torch.no_grad():
        out = [m.encode(torch.as_tensor(np.asarray(pooled[idx[s:s + 4096]]), device=device), torch.as_tensor(np.asarray(win[idx[s:s + 4096]]), device=device),
                        torch.as_tensor(np.asarray(misc[idx[s:s + 4096]]), device=device), hidden=True) for s in range(0, len(idx), 4096)]
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out]), np.asarray(tel)[idx, 1:4].astype(np.float64)


class Gate:
    def __init__(self, frontier, watch, level=9):
        self.frontier, self.watch, self.level = frontier, watch, level

    def __call__(self, t, d):
        self.watch(t, d)
        self.frontier(d, (t["level"] == self.level) & ~d)

    def stats(self):
        return self.frontier.stats()


def seed_cells(model, prep, r, held=("r3_", "b9_"), every=50, device="cuda"):
    import torch

    from couch.agent.world import World, cover

    model = model.split(",")[0]
    cache = Path(model).with_suffix(f".cells_r{r:g}_train.pt")
    if cache.exists():
        c = torch.load(cache, map_location=device)
        return c["C"], c["n"]

    m = World.load(model, device)
    d = Path(prep)
    ok = np.asarray(np.load(d / "ok.npy", mmap_mode="r"))
    names = json.loads((d / "files.json").read_text())
    hold = np.array([any(nm.startswith(h) for h in held) for nm in names])
    idx = np.flatnonzero(ok & ~hold[np.asarray(np.load(d / "file.npy", mmap_mode="r"))])[::every]
    pooled, win, misc = (np.load(d / f"{k}.npy", mmap_mode="r") for k in ("pooled", "win", "misc"))
    with torch.no_grad():
        Z = torch.cat([m.encode(torch.as_tensor(np.asarray(pooled[idx[s:s + 4096]]), device=device), torch.as_tensor(np.asarray(win[idx[s:s + 4096]]), device=device),
                                torch.as_tensor(np.asarray(misc[idx[s:s + 4096]]), device=device)) for s in range(0, len(idx), 4096)])
        Z = Z[torch.randperm(len(Z), generator=torch.Generator().manual_seed(0)).to(device)]
        C, n = cover(m, Z, r, bs=128)
    torch.save({"C": C, "n": n * every}, cache)
    return C, n * every


def pool(prep, n=1024, seed=0, length=None):
    d = Path(prep)
    pad, ok, file = (np.load(d / f"{k}.npy", mmap_mode="r") for k in ("pad", "ok", "file"))
    pad, ok, file = np.asarray(pad), np.asarray(ok), np.asarray(file)
    from couch.agent.world import K

    L = length or K
    c = np.concatenate([[0], np.cumsum(ok.astype(np.int64))])
    i = np.arange(len(ok) - L)
    good = ((c[i + L] - c[i]) == L) & (file[i] == file[i + L - 1])
    rng = np.random.default_rng([seed, 29])
    out = []
    for j in rng.permutation(np.flatnonzero(good)):
        ch = pad[j:j + L]
        if (ch[:, 4:] == 0).all():
            out.append(ch)
        if len(out) == n:
            break
    return np.stack(out).astype(np.int64)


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
    p.add_argument("--adapters", default="0")
    p.add_argument("--buttons", default="A,B,Z")
    p.add_argument("--exe")
    p.add_argument("--no-stagger", action="store_true")
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--babble", type=float, default=0.0)
    p.add_argument("--policy", required=True)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--learn", help="save path: PPO on the policy (needs --task)")
    p.add_argument("--task", help="reader.pt: reward from the agent's own HUD reading (coins, stars, lives; course = coin counter shown); without --learn it logs the reward of frozen play")
    p.add_argument("--shuffle-coins", action="store_true", help="control: each env is paid the coin pickups of the previous env")
    p.add_argument("--coin", type=float, default=1.0, help="task: reward per coin increment")
    p.add_argument("--death", type=float, default=20.0, help="task: penalty when a course visit ends in black frames without a star")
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
    p.add_argument("--mpc", help="forward model .pt: goals are executed by a 10 Hz planner over the learned forward model (with --actor: its encoder feeds the actor)")
    p.add_argument("--actor", help="actor .pt (scripts/actor.py): goals are executed by the learned actor instead of the program menu; needs --mpc")
    p.add_argument("--practice", action="store_true", help="actor: sample the first pad from the actor's distribution instead of taking its argmax")
    p.add_argument("--practice-from", type=int, help="actor: sample only in envs with index >= this (argmax below): one arm measures both modes on the same worlds")
    p.add_argument("--land", type=float, default=12.0, help="mpc: act when the verb's program is predicted to land within this many px of the goal (depth-weighted)")
    p.add_argument("--pound-z", default="6", help="mpc: ticks after the jump press at which pound programs press Z (a vocabulary of timings; the planner and practice choose by predicted landing)")
    p.add_argument("--explore-near", type=float, default=40.0, help="mpc practice: only when the feet are within this many px (depth-weighted) of the goal's ground point")
    p.add_argument("--explore-act", type=float, default=0.0, help="mpc, data collection only: near a jump/pound goal's ground point, try one of the 4 best acts with this probability even when none is predicted to land (practice that teaches the forward model)")
    p.add_argument("--p-land", type=float, default=0.5, help="mpc with an event model: act when a program's predicted probability of the event at the goal is at least this")
    p.add_argument("--thompson", action="store_true", help="mpc with an event model: each decision scores candidates with one randomly drawn ensemble head (practice)")
    p.add_argument("--warm", action="store_true", help="keep the GPU clock up with a light background kernel stream (real time)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--beta-off", type=float, default=1.0)
    p.add_argument("--delay", type=int, default=0, help="lock-step only: apply each pad this many ticks late (real-time latency proxy)")
    p.add_argument("--world", help="world model .pt (scripts/world.py): errands to remembered views of held-out episodes, chosen and scored by evaluation-only telemetry")
    p.add_argument("--world-prep", default="runs/w1/prep")
    p.add_argument("--world-held", default="r3_,b9_")
    p.add_argument("--pool-prep", default="runs/w1/prep", help="the remembered chunks the controller chooses from (fixed across arms)")
    p.add_argument("--arm", default="world", choices=("world", "shuf", "habit", "oracle", "frontier", "uniform"))
    p.add_argument("--s2", action="store_true", help="frontier: System 2 picks which remembered place to return to from thumbnails and the brief")
    p.add_argument("--brief", default="couch/configs/sm64.yaml")
    p.add_argument("--cell", type=float, default=3.0, help="frontier: place-cell radius in the world model's quasimetric")
    p.add_argument("--errand", default="800,4000,300,300", help="lo,hi distance (units), ticks, success radius")
    p.add_argument("--commit", type=int, default=4)
    p.add_argument("--horizon", type=int, default=1, help="world: score real own sequences of this many 12-tick segments by chaining the dynamics")
    p.add_argument("--via", action="store_true", help="aim at remembered waypoint cells that minimise d(now, w) + d(w, goal) when the goal is beyond one hop")
    p.add_argument("--record", action="store_true", help="world: save the world model's per-tick input features of every env (runs/<run>/feats) for refits")
    p.add_argument("--hop", default="2,10", help="via: waypoint distance band in the quasimetric")
    p.add_argument("--critic", help="progress critic .pt (scripts/world.py critic): choose chunks by predicted progress toward the goal instead of the dynamics step")
    p.add_argument("--hold", type=float, default=0.0, help="lock-step only: repeat the previous pad with this probability per env and tick (real-time late decisions proxy)")
    return p


if __name__ == "__main__":
    p = arguments()
    args = p.parse_args()
    if args.learn and not args.task:
        p.error("--learn needs --task")
    if args.babble and args.learn:
        p.error("--babble records data; it does not combine with --learn")
    if args.actor and not args.mpc:
        p.error("--actor needs --mpc")
    from couch.agent.play import fly
    from couch.agent.policy import Policy

    from couch.adapter.sm64_process import kill_children_with_parent

    kill_children_with_parent()
    run = Path(args.run)
    if args.warm:
        from couch.agent.signals import warm

        warm("cuda")
    env = make_env(args, run)
    miles = watch = Milestones(run, env.n)
    world = None
    if args.world:
        from couch.agent.world import Return

        world = Return(env.n, args.world, "runs/s2/spot/mario_v2.pt", pool(args.pool_prep, seed=args.seed, length=12 * args.horizon), commit=args.commit, critic=args.critic, horizon=args.horizon,
                       cells=seed_cells(args.world, args.world_prep, args.cell)[0] if args.via else None, hop=tuple(float(x) for x in args.hop.split(",")), record=str(run / "feats") if args.record else None)
        lo, hi, ticks, radius = (float(x) for x in args.errand.split(","))
        if args.arm in ("frontier", "uniform"):
            from couch.agent.world import Frontier

            cells, visits = seed_cells(args.world, args.world_prep, args.cell)
            (run / "seed_cells.json").write_text(json.dumps({"cells": int(len(cells)), "r": args.cell}))
            s2 = brief = None
            if args.s2:
                import yaml

                from couch.agent.s2 import S2

                s2, brief = S2(log=str(run / "s2.jsonl")), yaml.safe_load(Path(args.brief).read_text())["brief"].strip()
            watch = Gate(Frontier(env.n, world, cells, visits, r=args.cell, alpha=0.0 if args.arm == "uniform" else 1.0, seed=args.seed, log=run / "frontier.jsonl", s2=s2, brief=brief), miles)
        else:
            watch = Errands(run, env.n, world, bank(args.world, args.world_prep, args.world_held.split(",")), args.arm, lo, hi, int(ticks), radius, seed=args.seed, watch=miles)
    try:
        net = Policy.load(args.policy, "cuda")
        if args.drill and not net.cfg["gmap"]:
            net = net.grow(1)
        net.path = str(Path(args.policy).resolve())
        ppo = task = mpc = None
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
        if args.actor:
            from couch.agent.planner import Act

            mpc = Act(env.n, args.mpc, args.actor, tuple(env.buttons), seed=args.seed, near=args.explore_near, sample=args.practice if args.practice_from is None else np.arange(env.n) >= args.practice_from)
        elif args.mpc:
            from couch.agent.planner import Planner

            mpc = Planner(env.n, args.mpc, tuple(env.buttons), land=args.land, explore=args.explore_act, near=args.explore_near, seed=args.seed, zs=tuple(int(x) for x in args.pound_z.split(",")), p=args.p_land, thompson=args.thompson)
        out = fly(env, run, args.minutes, net, seed=args.seed, episodes=args.episodes, film=args.film, stride=args.stride, temperature=args.temperature, watch=watch, ppo=ppo, task=task, save=args.learn, delay=args.delay, hold=args.hold, babble=args.babble, mpc=mpc, world=world)
        if args.realtime:
            latency = np.asarray(out["lat_ms"])
            latency = latency[np.isfinite(latency)]
            runtime = {"deadlines": env.deadline_stats(), "frame_to_pad_ms": dict(zip(("p50", "p99"), np.percentile(latency, [50, 99]).tolist())) if len(latency) else {}}
            (run / "runtime.json").write_text(json.dumps(runtime, indent=2))
    finally:
        try:
            miles.close()
        finally:
            env.close()
