import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ALE = {"montezuma": "MontezumaRevenge", "pong": "Pong", "breakout": "Breakout"}


class AleWatch:
    def __init__(self, n):
        self.n, self.seen, self.roll, self.now = n, np.zeros((n, 256), bool), np.zeros(256, bool), []
        self.state = {"episodes": 0, "scored": 0, "best": 0, "rooms": set(), "most_rooms": 0}

    def step(self, t, d):
        self.seen[np.arange(self.n), t["room"]] = self.roll[t["room"]] = True
        for i in np.flatnonzero(d):
            self.now.append((int(t["score"][i]), int(self.seen[i].sum()), int(t["t"][i])))
            self.seen[i] = False

    def report(self):
        s, rooms = self.state, np.flatnonzero(self.roll).tolist()
        sc, rc, ln = (np.array(v) for v in zip(*self.now)) if self.now else (np.zeros(0),) * 3
        s["episodes"] += len(sc)
        s["scored"] += int((sc > 0).sum())
        s["best"] = max([s["best"], *sc.tolist()])
        s["rooms"] |= set(rooms)
        s["most_rooms"] = max([s["most_rooms"], int(self.seen.sum(1).max()), *rc.tolist()])
        out = {"episodes": s["episodes"], "episodes_rollout": len(sc), "score_mean": sc.mean().item() if len(sc) else None, "score_max": sc.max().item() if len(sc) else None}
        out |= {"score_best": s["best"], "frac_scored": (sc > 0).mean().item() if len(sc) else None, "frac_scored_cum": s["scored"] / max(s["episodes"], 1)}
        out |= {"len_mean": ln.mean().item() if len(sc) else None, "rooms_rollout": rooms, "rooms_cum": sorted(s["rooms"]), "most_rooms_in_episode": s["most_rooms"]}
        self.now, self.roll[:] = [], False
        return out


class Sm64Watch:
    def __init__(self, n):
        self.at16, self.left, self.dead = (np.zeros(n, bool) for _ in range(3))
        self.state = {"episodes": 0, "left": 0, "deaths": 0, "levels": set(), "cells": set()}

    def step(self, t, d):
        s, dead = self.state, (t["flags"] & 2) > 0
        self.at16 |= t["level"] == 16
        self.left |= self.at16 & (t["level"] != 16)
        s["deaths"] += int((dead & ~self.dead).sum())
        self.dead = dead
        s["levels"] |= set(t["level"].tolist())
        s["cells"] |= set(zip(t["level"].tolist(), t["area"].tolist(), (t["x"] // 500).astype(int).tolist(), (t["z"] // 500).astype(int).tolist()))
        s["episodes"] += int(d.sum())
        s["left"] += int(self.left[d].sum())
        self.at16[d] = self.left[d] = False

    def report(self):
        s, k = self.state, len(self.left)
        return {"episodes": s["episodes"], "p_left_16": (s["left"] + int(self.left.sum())) / (s["episodes"] + k), "left_16_open": int(self.left.sum()), "levels": sorted(s["levels"]), "cells": len(s["cells"]), "deaths": s["deaths"]}


def score_delta(n):
    prev = np.zeros(n, np.int32)

    def f(t):
        r = t["score"] - prev
        prev[:] = np.where(t["done"], 0, t["score"])
        return np.sign(r)

    return f


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--game", required=True, choices=[*ALE, "sm64"])
    p.add_argument("--envs", type=int, default=128)
    p.add_argument("--run", required=True)
    p.add_argument("--minutes", type=float, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--debug-extrinsic", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--norm-rollouts", type=int, default=50)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--int-coef", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ent-coef", type=float, default=0.001)
    p.add_argument("--frameskip", type=int, default=6)
    p.add_argument("--workers", type=int)
    p.add_argument("--shards", type=int)
    p.add_argument("--adapters")
    p.add_argument("--buttons")
    p.add_argument("--exe")
    p.add_argument("--prior", choices=["nitrogen"])
    p.add_argument("--prior-ticks", default="0,600")
    p.add_argument("--prior-every", type=int, default=12)
    p.add_argument("--prior-flow", type=int, default=8)
    p.add_argument("--potential", action="store_true")
    p.add_argument("--potential-scale", type=float, default=5.0)
    p.add_argument("--potential-every", type=int, default=3)
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()
    if (args.prior or args.potential) and (args.game != "sm64" or not args.buttons):
        p.error("--prior and --potential need --game sm64 and --buttons")
    if args.debug_extrinsic == (args.game in ("montezuma", "sm64")):
        raise SystemExit("--debug-extrinsic is required for pong/breakout and refused for montezuma/sm64: telemetry never pays reward there")

    from couch.agent.explore import train

    if args.game == "sm64":
        from couch.adapter.fleet import make

        kw = {"shards": args.shards, "adapters": args.adapters and tuple(int(a) for a in args.adapters.split(","))}
        kw["buttons"] = args.buttons and tuple(args.buttons.split(","))
        kw["exe"] = args.exe and Path(args.exe).resolve()
        env, watch, size, gray = make(args.envs, Path(args.run) / "sims", args.seed, **{k: v for k, v in kw.items() if v}), Sm64Watch(args.envs), (96, 128), False
    else:
        from couch.adapter.ale import make

        env, watch, size, gray = make(args.envs, args.run, args.seed, game=ALE[args.game], frameskip=args.frameskip, workers=args.workers), AleWatch(args.envs), (84, 84), True
    prior = None
    if args.prior:
        from couch.adapter.sm64 import BUTTONS
        from couch.prior.nitrogen import NitroGen, to_sm64

        ng = NitroGen("cuda")
        ng.net.num_inference_timesteps = args.prior_flow
        cols = [0] + [1 + BUTTONS.index(b) for b in args.buttons.split(",")]

        def prior(frames):
            out = np.array([[to_sm64(step)[cols] for step in c] for c in ng.act(frames)])
            out[:, :, 1:] = out[:, :, 1:] > 0
            return out

    potential = None
    if args.potential:
        from couch.agent.phi import Phi

        potential = Phi("cuda")

    try:
        train(
            env,
            args.run,
            size,
            gray,
            args.minutes,
            watch,
            args.resume,
            score_delta(args.envs) if args.debug_extrinsic else None,
            steps=args.steps,
            norm_rollouts=args.norm_rollouts,
            save_every=args.save_every,
            seed=args.seed,
            coefs=(2.0, args.int_coef),
            lr=args.lr,
            prior=prior,
            prior_every=args.prior_every,
            potential=potential,
            potential_scale=args.potential_scale,
            potential_every=args.potential_every,
            cfg={"prior": args.prior, "prior_ticks": args.prior_ticks, "potential": args.potential, "potential_scale": args.potential_scale, "buttons": args.buttons},
            prior_ticks=tuple(int(x) for x in args.prior_ticks.split(",")),
            ent_coef=args.ent_coef,
            bf16=args.bf16,
        )
    finally:
        env.close()
