import argparse
import glob
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")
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
    p.add_argument("--minutes", type=float, default=0.0)
    p.add_argument("--envs", type=int, default=12)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--buttons", default="A,B,Z,C_LEFT,C_RIGHT,C_UP,C_DOWN,START")
    p.add_argument("--adapters", default="0")
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--no-pipe", action="store_true")
    p.add_argument("--policy", help="checkpoint whose network and labels to start from (a migration or an evaluation); fresh weights when absent")
    p.add_argument("--learn", help="checkpoint path: the off-policy learner trains on a replay of all own experience; an existing one is resumed with its learner, clock, novelty and replay unless --policy is given")
    p.add_argument("--reader", default="runs/k1/hud/reader_v6.pt")
    p.add_argument("--tau", type=float, default=0.3, help="novelty cell radius in the temporal embedding (cosine distance)")
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--shuffle-novelty", action="store_true", help="control: each env is paid another env's novelty")
    p.add_argument("--novelty", help="novelty.pt to start from (cells and their visit counts); frozen when not learning")
    p.add_argument("--goals", action="store_true", help="envs past --task-envs alternate goal mode (a picked archive cell) and explore mode")
    p.add_argument("--task-envs", type=int, help="envs that always play task mode (default envs // 2); the others play explore mode")
    p.add_argument("--shuffle-goals", action="store_true", help="control: the policy is shown another picked cell than the one arrival is measured on")
    p.add_argument("--near", type=int, default=256, help="goal cells are picked among this many nearest cells in the temporal embedding")
    p.add_argument("--pick", type=int, default=0, help="sample this many pads and play the one with the best combined advantage")
    p.add_argument("--commit", type=int, help="hold each chosen pad for this many ticks; every critic scores pads held this long, bootstrapped with the pick (default 8 with --goals, else 1)")
    p.add_argument("--cap", type=int, default=30000, help="replay ticks per env")
    p.add_argument("--warm", type=int, default=20000, help="env-ticks in the replay before the learner starts")
    p.add_argument("--ratio", type=float, default=128.0, help="max trained ticks per collected env-tick")
    p.add_argument("--min-ratio", type=float, default=0.0, help="lock-step only: the fleet waits until the learner has trained this many ticks per collected tick")
    p.add_argument("--sync", type=float, default=10.0, help="seconds between weight copies to the acting network")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--learn-device", default="cuda")
    p.add_argument("--films", help="glob of recorded episodes with per-tick films: fill the replay from them in time order, then train --offline minutes, no game")
    p.add_argument("--offline", type=float, default=0.0)
    p.add_argument("--film", type=int, default=4)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--retain", type=int, default=40)
    p.add_argument("--disk-min", type=float, default=10.0)
    p.add_argument("--s2", action="store_true", help="System 2 reads own frames and refits the HUD reader during the run")
    p.add_argument("--review", action="store_true", help="System 2 reviews each finished life as key frames; its progress labels train the progress network (needs --learn)")
    p.add_argument("--shuffle-review", action="store_true", help="control: progress labels permuted across the frames of each review")
    p.add_argument("--hud-base", default="runs/k1/hud/frames_k1.npz:runs/k1/hud/labels_k1.json,runs/k1/hud/frames_flicker.npz:runs/k1/hud/labels_flicker.json")
    return p


def make_env(args, run):
    kw = {"buttons": tuple(args.buttons.split(",")), "adapters": tuple(int(a) for a in args.adapters.split(","))}
    if args.realtime:
        from couch.adapter.sm64_rt import RtFleet

        return RtFleet(args.envs, run / "sims", args.seed, **kw)
    from couch.adapter.fleet import make

    return make(args.envs, run / "sims", args.seed, shards=args.shards, **kw)


def offline(args, run, net, novelty, replay, learner, reward):
    import cv2
    import torch

    from couch.agent.play import log
    from couch.agent.policy import counters, start_pad
    from couch.agent.replay import store
    from couch.perception.encoder import Eyes

    todo, n, dev, pool = deque(sorted(glob.glob(args.films), key=os.path.getmtime)), replay.n, torch.device("cuda"), ThreadPoolExecutor(8)
    if not todo:
        sys.exit(f"no films match {args.films}")

    def take():
        while todo:
            z = np.load(todo.popleft())
            if len(z["film_tick"]) > 1 and (np.diff(z["film_tick"]) == 1).all():
                return [z["film_pad"], z["film_jpg"], z["film_off"], 0]
        return None

    def jpg(at):
        lane, t = at
        return lane[1][lane[2][t]:lane[2][t + 1]]

    def chunk(size=16):
        rows = []
        while len(rows) < size and all(lane is not None for lane in lanes):
            rows.append([(lane, lane[3]) for lane in lanes])
            for i, lane in enumerate(lanes):
                lane[3] += 1
                if lane[3] == len(lane[0]):
                    lanes[i] = take()
        return rows, np.stack(list(pool.map(lambda at: cv2.imdecode(jpg(at), cv2.IMREAD_COLOR)[..., ::-1], [at for row in rows for at in row]))) if rows else None

    lanes, tick, start, bg = [take() for _ in range(n)], 0, torch.tensor(start_pad(net.factors), device=dev), ThreadPoolExecutor(1)
    h, prev, eyes, nxt, last = torch.zeros(1, n, net.cfg["hid"], device=dev), start.repeat(n, 1), None, bg.submit(chunk), (time.time(), 0)
    while (got := nxt.result())[0]:
        (rows, frames), nxt = got, bg.submit(chunk)
        eyes = eyes or Eyes(dev, frames.shape[1:3], batch_size=len(frames))
        patches, cls = eyes(frames)
        reads = reward.reader(frames)
        for k, row in enumerate(rows):
            s = slice(k * n, (k + 1) * n)
            boot = np.array([t == 0 for _, t in row])
            reward.L[boot] = -1
            r, counts, _ = reward(frames[s], boot, {f: v[s] for f, v in reads.items()})
            ri = novelty(cls[s], boot, boot)
            bm = torch.as_tensor(boot, device=dev)
            h, prev = h * ~bm[None, :, None], torch.where(bm[:, None], start, prev)
            act = torch.as_tensor(np.stack([lane[0][t] for lane, t in row]), device=dev).long()
            if bool(net.tokens.ready) or net.tokens.offer(patches[s]):
                tok, cnt = net.tokens.encode(patches[s]), counters(counts).to(dev)
                h2 = net.step(net.tokens.decode(tok), prev, cnt, h)
                replay.add(tick, tok, cls[s], act, cnt, bm, r, ri, h[0], [jpg(at).tobytes() for at in row])
                h, tick = h2, tick + 1
                if tick % 1000 == 0:
                    log(run, {"fill_tick": tick, "frames_per_s": round(n * (tick - last[1]) / (time.time() - last[0])), "films_left": len(todo), "cells": novelty.size, "phi_loss": novelty.loss})
                    last = (time.time(), tick)
            prev = act
    learner.net.load_state_dict(net.state_dict())
    learner.bank, _ = (novelty.frozen, novelty.protos[:novelty.size].clone(), novelty.tau), learner.stats()
    for m in range(int(args.offline)):
        learner.run(time.time() + 60)
        log(run, {"minutes": m + 1, "fill_ticks": tick} | learner.stats())
    learner.net.save(args.learn, learner=learner.state(), clock={"tick": 0, "seconds": 0.0})
    store(novelty.state(), run / "novelty.pt")


if __name__ == "__main__":
    args = arguments().parse_args()
    args.commit = args.commit or (8 if args.goals else 1)
    if (args.films or args.review) and not args.learn:
        sys.exit("--films and --review need --learn")
    import copy

    import torch

    from couch.agent.hud import Reader
    from couch.agent.learn import Learner
    from couch.agent.novelty import Novelty
    from couch.agent.play import fly
    from couch.agent.policy import Policy
    from couch.agent.replay import Replay
    from couch.agent.reward import Reward
    from couch.configs import load
    from couch.perception.encoder import Eyes

    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(args), indent=1))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = torch.backends.cudnn.benchmark = True
    torch.set_num_threads(4)
    factors = [25] + [2] * len(args.buttons.split(","))
    env = None if args.films else make_env(args, run)
    n = args.envs if env is None else env.n
    watch = None if env is None else Milestones(run, n)
    try:
        grid = (15, 20) if env is None else tuple(v // 16 for v in env.frame_hw)
        torch.manual_seed(args.seed)
        resume = bool(args.learn) and not args.policy and Path(args.learn).exists()
        src = args.policy or (args.learn if resume else None)
        net = Policy.load(src, "cuda") if src else Policy(factors, grid).cuda().eval()
        ck = torch.load(src, map_location="cpu", weights_only=False) if src else {}
        if net.factors != factors:
            sys.exit(f"policy factors {net.factors} != adapter factors {factors}")
        novelty = replay = learner = review = None
        game = load("sm64")
        if args.review:
            from couch.agent.review import Review
            from couch.agent.s2 import S2

            review = Review(S2(log=str(run / "reviews.jsonl"), workers=4, timeout=300.0), game["brief"], n, shuffle=args.shuffle_review, seed=args.seed)
            if ck.get("labels") is not None:
                review.load(ck["labels"])
        if args.learn or args.goals or args.novelty:
            novelty = Novelty(n, tau=args.tau, beta=args.beta, shuffle=args.shuffle_novelty)
            prior = args.novelty or (run / "novelty.pt" if resume and (run / "novelty.pt").exists() else None)
            if prior:
                novelty.load(torch.load(prior, weights_only=False))
            if not args.learn or args.films and args.novelty:
                novelty.next = float("inf")
        if args.learn:
            replay = Replay(n, args.cap, factors, grid, net.cfg["k"], net.d, net.cfg["hid"], args.learn_device, run / "frames.npy")
            print(json.dumps({"replay_bytes_per_tick": replay.bytes, "replay_gb": round(replay.bytes * args.cap * n / 2 ** 30, 2), "frames_gb": round(replay.jpg.nbytes / 2 ** 30, 2)}), flush=True)
            learner = Learner(copy.deepcopy(net).to(args.learn_device), replay, act=None if env is None else net, device=args.learn_device, K=args.pick or 16, commit=args.commit, lr=args.lr, warm=args.warm,
                              ratio=args.ratio, sync=args.sync, seed=args.seed, review=review, goals=args.goals)
            if resume:
                learner.load(ck["learner"])
            if resume and env is not None and (run / "replay.pt").exists():
                replay.load(run / "replay.pt")
                print(json.dumps({"refill_ticks_per_s": round(replay.refill(Eyes("cuda", env.frame_hw, batch_size=n), net), 1), "head": replay.head}), flush=True)
        relabel = None
        if args.s2:
            from couch.agent.hud import Relabel
            from couch.agent.s2 import S2

            relabel = Relabel(S2(log=str(run / "s2.jsonl"), timeout=120.0), game["hud_prompt"], [x.split(":") for x in args.hud_base.split(",")], run / "hud")
        reward = Reward(n, Reader(args.reader), game["counters"], run / "ledger.json", relabel)
        if env is None:
            offline(args, run, net, novelty, replay, learner, reward)
        else:
            fly(env, run, args.minutes, net, reward, novelty, learner, replay, review, goals=args.goals, task_envs=args.task_envs, pick=args.pick, commit=args.commit, near=args.near,
                shuffle_goals=args.shuffle_goals, min_ratio=0.0 if args.realtime else args.min_ratio, save=args.learn, seed=args.seed, film=args.film, stride=args.stride,
                pipe=not args.no_pipe and not args.realtime, retain=args.retain, disk_min=args.disk_min, watch=watch, spent=ck["clock"]["seconds"] if resume else 0.0)
    finally:
        if env is not None:
            watch.close()
            env.close()
