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
    kw = {k: v for k, v in kw.items() if v}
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
        self.total = {"episodes": 0, "castle": 0, "course": 0, "star": 0}
        self.window = self.total | {"course_height_max": None}
        self.available = None
        self.height_available = None

    def __call__(self, t, d):
        if self.available is None:
            self.available = "level" in t.dtype.names or bool("flags" in t.dtype.names and np.all(t["flags"] & 4))
            self.height_available = "level" in t.dtype.names and "y" in t.dtype.names
            if not self.available:
                self.total["castle"] = self.total["course"] = None
                self.window["castle"] = self.window["course"] = None
        for i in np.flatnonzero(d):
            for k, v in (("episodes", True), ("castle", self.castle[i]), ("course", self.course[i]), ("star", self.star[i])):
                if self.total[k] is not None:
                    self.total[k] += int(v)
                    self.window[k] += int(v)
            if self.height[i] > -1e9:
                self.window["course_height_max"] = max(self.window["course_height_max"] or -1e9, float(self.height[i]))
            self.castle[i] = self.course[i] = self.star[i] = False
            self.height[i] = -1e9
        if self.available:
            self.castle |= (t["level"] == 6) if "level" in t.dtype.names else (t["flags"] & 8) != 0
            course = (t["level"] == 9) if "level" in t.dtype.names else (t["flags"] & 16) != 0
            self.course |= course
            if self.height_available:
                self.height = np.where(course, np.maximum(self.height, t["y"]), self.height)
        self.star |= t["stars"] > 0
        if time.time() - self.last >= self.every:
            self.flush()

    def flush(self):
        row = {"minutes": round((time.time() - self.t0) / 60, 1), "window": self.window, "total": self.total, "open_castle": int(self.castle.sum()) if self.available else None, "open_course": int(self.course.sum()) if self.available else None}
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + chr(10))
        self.last, self.window = time.time(), {k: 0 if v is not None else None for k, v in self.total.items()} | {"course_height_max": None}


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--minutes", type=float, required=True)
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--record", type=int, default=4)
    p.add_argument("--shards", type=int, default=8)
    p.add_argument("--episode-ticks", type=int, default=2400)
    p.add_argument("--ring", type=int, default=768)
    p.add_argument("--capture", action="store_true")
    p.add_argument("--probe-rate", type=float)
    p.add_argument("--adapters")
    p.add_argument("--buttons")
    p.add_argument("--exe")
    return p


if __name__ == "__main__":
    args = arguments().parse_args()
    from couch.agent.play import play

    run = Path(args.run)
    env = make_env(args, run)
    miles = Milestones(run, env.n)
    try:
        out = play(env, run, args.minutes, resume=args.resume, realtime=args.realtime, steps=args.steps, record=args.record, seed=args.seed, ring=args.ring, capture=args.capture, probe_rate=args.probe_rate, watch=miles)
        if args.realtime:
            latency = np.asarray(out["lat_ms"])
            latency = latency[np.isfinite(latency)]
            runtime = {"deadlines": env.deadline_stats(), "frame_to_pad_ms": dict(zip(("p50", "p99"), np.percentile(latency, [50, 99]).tolist())) if len(latency) else {}}
            (run / "runtime.json").write_text(json.dumps(runtime, indent=2))
    finally:
        try:
            miles.flush()
        finally:
            env.close()
