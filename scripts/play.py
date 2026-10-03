import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
KEEP = ("level", "area", "flags", "stars", "x", "y", "z", "fvel", "action", "health")


class Milestones:
    def __init__(self, run, n, keep=200):
        self.dir, self.keep = Path(run) / "eval_trace", keep
        self.dir.mkdir(parents=True, exist_ok=True)
        self.trace = [[] for _ in range(n)]
        self.ep = np.array([1 + max([int(p.stem.split("_")[1]) for p in self.dir.glob(f"e{i:02d}_?????.npz")], default=-1) for i in range(n)])

    def __call__(self, t, d):
        for i in np.flatnonzero(d):
            self.save(i, False)
        for i in range(len(t)):
            self.trace[i].append(t[i])

    def save(self, i, censored):
        if self.trace[i]:
            r = np.array(self.trace[i])
            try:
                np.savez(self.dir / f"e{i:02d}_{self.ep[i]:05d}.npz", censored=censored, **{k: r[k] for k in r.dtype.names if k in KEEP})
                for old in sorted(self.dir.glob(f"e{i:02d}_?????.npz"))[:-self.keep]:
                    old.unlink(missing_ok=True)
            except OSError:
                pass
        self.trace[i], self.ep[i] = [], self.ep[i] + 1

    def close(self):
        for i in range(len(self.trace)):
            self.save(i, True)


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--minutes", type=float, required=True)
    p.add_argument("--envs", type=int, default=12)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episode-ticks", type=int, default=9000)
    p.add_argument("--buttons", default="A,B,Z,C_LEFT,C_RIGHT,C_UP,C_DOWN")
    p.add_argument("--adapters", default="0")
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--no-pipe", action="store_true")
    p.add_argument("--no-stagger", action="store_true")
    p.add_argument("--policy", help="checkpoint to play or continue; fresh weights when absent")
    p.add_argument("--learn", help="save path: PPO on the agent's own experience")
    p.add_argument("--reader", default="runs/k1/hud/reader_v6.pt")
    p.add_argument("--wipe", type=float, default=1.0, help="probability per boot that an env starts a new game (1 = no save carried)")
    p.add_argument("--tau", type=float, default=0.3, help="novelty cell radius in the temporal embedding (cosine distance)")
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--shuffle-novelty", action="store_true", help="control: each env is paid another env's novelty")
    p.add_argument("--novelty", help="novelty.pt to start from (cells and their visit counts)")
    p.add_argument("--rollout", type=int, default=160)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--film", type=int, default=4)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--restart", type=int, default=300)
    p.add_argument("--retain", type=int, default=40)
    p.add_argument("--disk-min", type=float, default=10.0)
    p.add_argument("--s2", action="store_true", help="System 2 reads own frames and refits the HUD reader during the run")
    p.add_argument("--hud-base", default="runs/k1/hud/frames_k1.npz:runs/k1/hud/labels_k1.json,runs/k1/hud/frames_flicker.npz:runs/k1/hud/labels_flicker.json")
    return p


def make_env(args, run):
    kw = {"buttons": tuple(args.buttons.split(",")), "adapters": tuple(int(a) for a in args.adapters.split(",")), "episode_ticks": args.episode_ticks}
    if args.realtime:
        from couch.adapter.sm64_rt import RtFleet

        return RtFleet(args.envs, run / "sims", args.seed, **kw)
    from couch.adapter.fleet import make

    return make(args.envs, run / "sims", args.seed, shards=args.shards, stagger=not args.no_stagger, wipe=args.wipe, **kw)


if __name__ == "__main__":
    args = arguments().parse_args()
    if args.learn and args.realtime:
        sys.exit("learning runs lock-step; real time is for frozen evaluation")
    import torch

    from couch.agent.hud import Reader
    from couch.agent.novelty import Novelty
    from couch.agent.play import fly
    from couch.agent.policy import Policy
    from couch.agent.ppo import PPO
    from couch.agent.reward import Reward
    from couch.configs import load

    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(args), indent=1))
    env = make_env(args, run)
    watch = Milestones(run, env.n)
    try:
        grid = tuple(v // 16 for v in env.frame_hw)
        torch.manual_seed(args.seed)
        net = Policy.load(args.policy, "cuda") if args.policy else Policy(env.factors, grid).cuda().eval()
        if net.factors != list(env.factors):
            sys.exit(f"policy factors {net.factors} != adapter factors {env.factors}")
        ppo = novelty = None
        if args.learn:
            ppo = PPO(net, T=args.rollout, lr=args.lr, gamma=args.gamma)
            novelty = Novelty(env.n, tau=args.tau, beta=args.beta, shuffle=args.shuffle_novelty)
            if args.novelty:
                novelty.load(torch.load(args.novelty, weights_only=False))
        game, relabel = load("sm64"), None
        if args.s2:
            from couch.agent.hud import Relabel
            from couch.agent.s2 import S2

            relabel = Relabel(S2(log=str(run / "s2.jsonl"), timeout=120.0), game["hud_prompt"], [x.split(":") for x in args.hud_base.split(",")], run / "hud")
        reward = Reward(env.n, Reader(args.reader), game["counters"], run / "ledger.json", relabel, gamma=args.gamma)
        fly(env, run, args.minutes, net, reward, novelty, ppo, args.learn, seed=args.seed, film=args.film, stride=args.stride, pipe=not args.no_pipe and not args.realtime,
            restart=args.restart, retain=args.retain, disk_min=args.disk_min, watch=watch)
    finally:
        watch.close()
        env.close()
