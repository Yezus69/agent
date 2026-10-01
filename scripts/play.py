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
        self.post = {"near": 0, "stand": 0, "stand_ticks": 0, "hang": 0, "pounds_on_post": 0, "pounds_near": 0, "windows": 0, "releases": 0, "max_in_life": 0, "lives_2plus": 0}
        self.top, self.win, self.pl, self.hg, self.rel = (np.zeros(n, bool) for _ in range(5))
        self.life_pounds = np.zeros(n, int)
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
        if "action" in t.dtype.names and "level" in t.dtype.names:
            from score import EVAL_COURSE, EVAL_POST, EVAL_POUND_LAND

            c, a = (t["level"] == EVAL_COURSE) & ~d, t["action"]
            dd, y, air = np.hypot(t["x"] - EVAL_POST[0], t["z"] - EVAL_POST[2]), t["y"] - EVAL_POST[1], (a & 0x800) > 0
            ledge = np.isin(a & 0x1FF, (0x14B, 0x14C, 0x14D, 0x14E, 0x14F)) & c & (dd < 90)
            top, win, pl = c & (dd < 60) & (y > 130) & (y < 230) & ~air & ~ledge, c & (dd < 45) & (y > 205) & air, c & (a == EVAL_POUND_LAND)
            rel = c & (a == 0x20001306) & (dd < 250)
            self.post["hang"] += int((ledge & ~self.hg).sum())
            self.post["releases"] += int((rel & ~self.rel).sum())
            self.hg, self.rel = ledge, rel
            new = pl & ~self.pl
            self.post["near"] += int((c & (dd < 300) & (y > -60)).sum())
            self.post["stand"] += int((top & ~self.top).sum())
            self.post["stand_ticks"] += int(top.sum())
            self.post["windows"] += int((win & ~self.win).sum())
            onp = new & (dd < 90) & (y > 100)
            self.post["pounds_on_post"] += int(onp.sum())
            self.life_pounds = np.where(d | ((t["flags"] & 2) != 0) | ~c, 0, self.life_pounds + onp)
            self.post["lives_2plus"] += int(((self.life_pounds == 2) & onp).sum())
            self.post["max_in_life"] = max(self.post["max_in_life"], int(self.life_pounds.max()))
            self.post["pounds_near"] += int((new & (dd < 300)).sum())
            self.top, self.win, self.pl = top, win, pl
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
        row = {"minutes": round((time.time() - self.t0) / 60, 1), "window": self.window, "total": self.total, "post": dict(self.post), "open_castle": int(self.castle.sum()) if self.available else None, "open_course": int(self.course.sum()) if self.available else None}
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
    def __init__(self, frontier, watch, level=9, warm=0, own=None):
        self.frontier, self.watch, self.level, self.warm, self.own = frontier, watch, level, warm, own
        self.inside = np.zeros(frontier.n, int)

    def __call__(self, t, d):
        self.watch(t, d)
        here = (np.asarray(self.own(), bool) if self.own else (t["level"] == self.level)) & ~d
        self.inside = np.where(here, self.inside + 1, 0)
        self.frontier(d, here & (self.inside >= self.warm))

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
    p.add_argument("--pipe", action="store_true", help="lock-step only: overlap the game step with inference using one-tick action latency")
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
    p.add_argument("--base", help="frozen policy that acts wherever the learner is not trained (outside the objective: not in a course visit and before the chain's first condition), so learning cannot erode the navigation it does not control")
    p.add_argument("--stay", type=float, default=0.0, help="near the objective each control factor repeats the previous tick's value with this probability (inside the policy distribution; PPO's log-probs include it)")
    p.add_argument("--floor", type=float, default=0.0, help="every button keeps at least this press probability and the stick this share of uniform choice, inside the policy's own distribution (PPO's log-probs include it)")
    p.add_argument("--learn", help="save path: PPO on the policy (needs --task)")
    p.add_argument("--task", help="reader.pt: reward from the agent's own HUD reading (coins, stars, lives; course = coin counter shown); without --learn it logs the reward of frozen play")
    p.add_argument("--shuffle-coins", action="store_true", help="control: each env is paid the coin pickups of the previous env")
    p.add_argument("--objective", help="task: json path; System 2 sets the reward weights from the brief and the reader's counters and they are written there (reused if it exists, so arms share one answer)")
    p.add_argument("--approach", help="task: Spot head (scripts/object.py) of the object System 2 named as progress; the growth of the nearest one since the last pickup is paid")
    p.add_argument("--approach-w", type=float, default=0.05, help="task: reward per pixel of growth of the named object (16 px ~ one coin)")
    p.add_argument("--coin", type=float, default=1.0, help="task: reward per coin increment")
    p.add_argument("--star", type=float, default=50.0, help="task: reward per new star (the HUD star count rising)")
    p.add_argument("--death", type=float, default=20.0, help="task: penalty when a course visit ends in black frames without a star")
    p.add_argument("--gamma", type=float, default=0.998)
    p.add_argument("--pot", action="store_true")
    p.add_argument("--probe", type=int, default=0)
    p.add_argument("--dwell", type=float, default=0.0)
    p.add_argument("--warm", action="store_true", help="keep the GPU clock up with a light background kernel stream (real time)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rollout", type=int, default=128, help="PPO rollout length in ticks (with --verify, System 2's late confirmations can be credited up to one rollout back)")
    p.add_argument("--beta-off", type=float, default=1.0)
    p.add_argument("--delay", type=int, default=0, help="lock-step only: apply each pad this many ticks late (real-time latency proxy)")
    p.add_argument("--world", help="world model .pt (scripts/world.py): errands to remembered views of held-out episodes, chosen and scored by evaluation-only telemetry")
    p.add_argument("--world-prep", default="runs/w1/prep")
    p.add_argument("--world-held", default="r3_,b9_")
    p.add_argument("--pool-prep", default="runs/w1/prep", help="the remembered chunks the controller chooses from (fixed across arms)")
    p.add_argument("--arm", default="world", choices=("world", "shuf", "habit", "oracle", "frontier", "uniform"))
    p.add_argument("--s2", action="store_true", help="frontier: System 2 picks which remembered place to return to from thumbnails and the brief")
    p.add_argument("--brief", default="couch/configs/sm64.yaml")
    p.add_argument("--near", type=float, default=40.0, help="frontier: farthest remembered cell (quasimetric) it may pick")
    p.add_argument("--frontier-explore", type=int, default=100, help="frontier: ticks of random own chunks after each return")
    p.add_argument("--frontier-warm", type=int, default=0, help="frontier: course ticks the habits play before the frontier takes over")
    p.add_argument("--cell", type=float, default=3.0, help="frontier: place-cell radius in the world model's quasimetric")
    p.add_argument("--errand", default="800,4000,300,300", help="lo,hi distance (units), ticks, success radius")
    p.add_argument("--commit", type=int, default=4)
    p.add_argument("--horizon", type=int, default=1, help="world: score real own sequences of this many 12-tick segments by chaining the dynamics")
    p.add_argument("--via", action="store_true", help="aim at remembered waypoint cells that minimise d(now, w) + d(w, goal) when the goal is beyond one hop")
    p.add_argument("--record", action="store_true", help="world: save the world model's per-tick input features of every env (runs/<run>/feats) for refits")
    p.add_argument("--hop", default="2,10", help="via: waypoint distance band in the quasimetric")
    p.add_argument("--critic", help="progress critic .pt (scripts/world.py critic): choose chunks by predicted progress toward the goal instead of the dynamics step")
    p.add_argument("--hold", type=float, default=0.0, help="lock-step only: repeat the previous pad with this probability per env and tick (real-time late decisions proxy)")
    p.add_argument("--chain", help="task: System 2's condition chain json (or 'ask': System 2 writes it from the brief); its conditions pay staged rewards through System 1's judge heads and their text is the policy's goal")
    p.add_argument("--advice", help="chain: System 2's exploration advice per condition (json from an earlier run's advice.jsonl row, or 'ask'): while S1's head says a condition holds, the stick rests if advised and advised buttons are tried; those ticks train by self-imitation, not PPO ratios")
    p.add_argument("--try-p", type=float, default=0.3, help="advice: press probability floor of an advised button")
    p.add_argument("--stay-pay", type=float, default=0.0, help="advice: reward per System-2-confirmed tick in a reached condition System 2 advised holding still (probed every --probe ticks near its object)")
    p.add_argument("--option", type=float, default=0.0, help="advice: per near-objective tick, chance of trying the advice of the first object-grounded condition System 2 advised holding still with buttons to try, for 8-25 ticks")
    p.add_argument("--kick", action="store_true", help="advice: the agent's own press, near the objective, of a button System 2 advised trying at the first hold-still condition (and not at the condition before it) starts that advice as an option")
    p.add_argument("--opt-len", default="8,25", help="advice option length range in ticks")
    p.add_argument("--distill", type=float, default=0.0, help="program: a verified reward of at least this, credited to a program attempt, makes S1 self-imitate that attempt's ticks (0 = programs never teach S1)")
    p.add_argument("--ahead", type=int, default=0, help="chain: probes, verifications and the approach also cover the first condition of this many next objects (so a step that skips the current object's unverifiable ones can still be seen)")
    p.add_argument("--strong", help="chain: a stronger System 2 model (e.g. gpt-6-astra) must also confirm, on the same frame, every verified frame condition paying >= --strong-min before it pays or advances the chain")
    p.add_argument("--strong-min", type=float, default=32.0)
    p.add_argument("--restart", type=int, default=0, help="restart a game whose HUD the reader has not seen for this many ticks (game over, title, menus)")
    p.add_argument("--judge", help="chain: judge heads .pt to start from")
    p.add_argument("--verify", action="store_true", help="chain: System 2 confirms visual payments at their original tick; PPO trains one rollout late")
    p.add_argument("--stores", default="", help="chain: comma-separated labelled stores (npz) to start the labeller with")
    p.add_argument("--refit", type=float, default=15.0, help="chain: minutes between judge refits on the labeller's store")
    p.add_argument("--no-s2", action="store_true", help="chain: thinker off (no labels, audits or new chains; frozen evaluation)")
    p.add_argument("--rate", type=float, default=40, help="chain: System 2 label calls per minute")
    p.add_argument("--share", default="", help="chain: comma-separated label stores of sibling runs, merged at every refit")
    p.add_argument("--ph", type=float, default=96.0, help="chain: box height in px at which an object's approach is complete (the camera trails the avatar, so near objects stay ~70-90 px)")
    p.add_argument("--pw", type=float, default=2.0, help="chain: approach reward per named object per life (paid as its box grows past its best this life, full at 48 px)")
    p.add_argument("--objects", default="", help="chain: comma-separated Spot heads (named objects boxed by System 2 on own frames); System 2 attaches one to each condition and the growth of its box pays an approach potential")
    p.add_argument("--revise", type=float, default=45.0, help="chain: minutes between System 2 revisions of the chain from its funnel counts")
    p.add_argument("--program", action="store_true", help="System 2 writes competing closed-loop practice programs")
    p.add_argument("--program-src", help="initial saved practice program source")
    p.add_argument("--rho", type=float, default=0.5)
    p.add_argument("--revise-program", type=float, default=20.0, help="minutes between program revisions; 0 disables")
    p.add_argument("--teach-w", type=float, default=0.5)
    p.add_argument("--program-model", default="gpt-6.1-sol")
    return p


if __name__ == "__main__":
    p = arguments()
    args = p.parse_args()
    if args.pipe and (args.realtime or args.delay or args.hold):
        p.error("--pipe is lock-step only and does not combine with --delay or --hold")
    if args.learn and not args.task:
        p.error("--learn needs --task")
    if args.chain and not args.task:
        p.error("--chain needs --task")
    if args.verify and not args.chain:
        p.error("--verify needs --chain")
    if (args.advice or args.stay_pay) and not args.chain:
        p.error("--advice and --stay-pay need --chain")
    if args.babble and args.learn:
        p.error("--babble records data; it does not combine with --learn")
    if (args.program or args.program_src) and (not args.task or args.delay or args.hold):
        p.error("programs need --task and do not combine with --delay or --hold")
    if args.program and args.no_s2 and not args.program_src:
        p.error("--program --no-s2 needs --program-src")
    if not 0 <= args.rho <= 1:
        p.error("--rho must be between 0 and 1")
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
            watch = Gate(Frontier(env.n, world, cells, visits, r=args.cell, alpha=0.0 if args.arm == "uniform" else 1.0, seed=args.seed, log=run / "frontier.jsonl", s2=s2, brief=brief,
                                  near=args.near, explore=args.frontier_explore), miles, warm=args.frontier_warm)
        else:
            watch = Errands(run, env.n, world, bank(args.world, args.world_prep, args.world_held.split(",")), args.arm, lo, hi, int(ticks), radius, seed=args.seed, watch=miles)
    try:
        net = Policy.upgrade(args.policy, 64, "cuda") if args.chain and Policy.load(args.policy).cfg["goal"] != 64 else Policy.load(args.policy, "cuda")
        net.path = str(Path(args.policy).resolve())
        net.floor, net.stay = args.floor, args.stay
        ppo = task = None
        if args.learn:
            from couch.agent.ppo import PPO

            ppo = PPO(net, T=args.rollout, lr=args.lr, beta_off=args.beta_off, gamma=args.gamma, lag=int(args.verify), teach_w=args.teach_w)
        if args.task:
            from couch.agent.hud import Reader
            from couch.agent.reward import Task

            w = {"coin": args.coin, "death": args.death, "star": args.star}
            if args.objective and Path(args.objective).exists():
                w = json.loads(Path(args.objective).read_text())["weights"]
            elif args.objective:
                import yaml

                from couch.agent.reward import objective
                from couch.agent.s2 import S2

                w = objective(S2(log=str(run / "s2.jsonl")), yaml.safe_load(Path(args.brief).read_text())["brief"].strip(), args.objective)
            print(json.dumps({"weights": w}), flush=True)
            approach = None
            if args.approach:
                from couch.agent.spot import Spot

                approach = Spot(args.approach, "cuda")
            task = Task(env.n, Reader(args.task), run / "visits.jsonl", shuffle=args.shuffle_coins, approach=approach, approach_w=args.approach_w, **w)
            if isinstance(watch, Gate):
                watch.own = task.active
        chain = None
        if args.chain:
            import yaml

            from couch.agent.chain import Chain
            from couch.agent.s2 import S2

            s2 = None if args.no_s2 else S2(log=str(run / "s2.jsonl"), timeout=90.0, workers=24)
            chain = Chain(env.n, s2, yaml.safe_load(Path(args.brief).read_text())["brief"].strip(), run, None if args.chain == "ask" else args.chain, args.judge,
                          [x for x in args.stores.split(",") if x], share=[x for x in args.share.split(",") if x], objects=[x for x in args.objects.split(",") if x], rate=0 if args.no_s2 else args.rate, seed=args.seed, gamma=args.gamma, pw=args.pw, ph=args.ph, verify=args.verify, pot=args.pot, probe=args.probe, dwell=args.dwell, warm=True, advice=args.advice, buttons=env.buttons, stay=args.stay_pay, opt=args.option, kick=args.kick, opt_len=tuple(int(x) for x in args.opt_len.split(",")), ahead=args.ahead,
                          strong=S2(model=args.strong, log=str(run / "strong.jsonl"), timeout=180.0, workers=6) if args.strong and not args.no_s2 else None, strong_min=args.strong_min)
        program = None
        if args.program or args.program_src:
            import yaml

            from couch.agent.coach import Coach
            from couch.agent.program import Runner, See
            from couch.agent.s2 import S2
            from couch.agent.spot import Spot

            coach = Coach(S2(model=args.program_model, effort="high", log=str(run / "program_s2.jsonl"), timeout=900), yaml.safe_load(Path(args.brief).read_text())["brief"].strip(), chain, env.buttons) if not args.no_s2 else None
            program = Runner(env.n, env.buttons, run / "program", args.rho, args.seed, See(Spot("runs/s2/spot/mario_v2.pt", "cuda")), coach, args.revise_program)
            if args.program_src and not program.versions:
                program.add(Path(args.program_src).read_text())
            if coach and not program.versions:
                coach.request(program)
        out = fly(env, run, args.minutes, net, seed=args.seed, episodes=args.episodes, film=args.film, stride=args.stride, temperature=args.temperature, watch=watch, ppo=ppo, task=task, save=args.learn, delay=args.delay, hold=args.hold, babble=args.babble, world=world,
                  chain=chain, refit=0.0 if args.no_s2 else args.refit, revise=0.0 if args.no_s2 else args.revise, base=Policy.load(args.base, "cuda") if args.base else None, pipe=args.pipe, try_p=args.try_p, restart=args.restart if args.task else 0, distill=args.distill, program=program)
        if chain is not None:
            chain.close()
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
