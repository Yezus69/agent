import argparse
import json
import os
import sys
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
    p.add_argument("--game", default="sm64", help="adapter and brief by name (couch/adapter GAMES, couch/configs/<game>.yaml)")
    p.add_argument("--minutes", type=float, default=0.0)
    p.add_argument("--envs", type=int, default=12)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--buttons", default="A,B,Z,C_LEFT,C_RIGHT,C_UP,C_DOWN,START")
    p.add_argument("--gpus", default="0", help="GPUs the games render on (CUDA device indices, round-robin over envs)")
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
    p.add_argument("--direct", type=float, default=0.5, help="share of decision blocks in which the actor plays its own sample every tick instead of one pad picked by the critics and held")
    p.add_argument("--commit", type=int, help="hold each chosen pad for this many ticks; every critic scores pads held this long, bootstrapped with the pick (default 8 with --goals, else 1)")
    p.add_argument("--cap", type=int, default=1500000, help="lifetime replay ticks per env (24 envs reserve about 1.7 TB at the default)")
    p.add_argument("--warm", type=int, default=20000, help="env-ticks in the replay before the learner starts")
    p.add_argument("--ratio", type=float, default=128.0, help="max trained ticks per collected env-tick")
    p.add_argument("--min-ratio", type=float, default=0.0, help="lock-step only: the fleet waits until the learner has trained this many ticks per collected tick")
    p.add_argument("--sync", type=float, default=10.0, help="seconds between weight copies to the acting network")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--learn-device", default="cuda:0")
    p.add_argument("--film", type=int, default=4)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--retain", type=int, default=40)
    p.add_argument("--disk-min", type=float, default=10.0)
    p.add_argument("--s2", action="store_true", help="System 2 is the sensor of record for the star count: a change the HUD reader claims is paid, at the claim's tick, only when System 2 reads one count on both of two frames of it; its labels of own frames refit the HUD reader during the run")
    p.add_argument("--review", action="store_true", help="System 2 reviews each life in windows of up to 120 s as key frames; its per-frame credit is the reward of the progress stream on exactly the reviewed ticks and its advised pads train the advice head (needs --learn)")
    p.add_argument("--shuffle-review", action="store_true", help="control: time-to-go labels and advised pads permuted together across the key frames of each review, and its credits across its intervals")
    p.add_argument("--advice", type=float, default=1.0, help="weight of the explore actor's cross-entropy to the advice head's pad on every tick (0 switches it off)")
    p.add_argument("--imitate", type=float, default=1.0, help="weight of the actor's imitation of its own logged pads conditioned on the phrase System 2 used for what they did (0 switches it off)")
    p.add_argument("--comply", type=float, default=1.0, help="weight of the goal stream's advantage, under the shown command, in the actor's advantage on explore rows whose command System 2 judged (0 switches it off)")
    p.add_argument("--rotate", type=int, default=0, help="control: the last k envs are shown the command of the env k places before them instead of their own")
    p.add_argument("--blank", type=int, default=0, help="control: the k envs before the rotated ones are shown no command")
    p.add_argument("--temp", default="1", help="temperature of the acting network's stick distribution: one value, or 'hi,lo' for a geometric spread over the envs (some explore, some play near their mode; the learner's network is untouched)")
    p.add_argument("--hz", type=float, default=0.0, help="lock-step ticks per second at most (0: as fast as it goes); paces a run without a learner")
    p.add_argument("--cycle", help="evaluation: '|'-separated phrases (empty = no command); env i shows phrase (i + ticks // --period) mod count, never terminated")
    p.add_argument("--period", type=int, default=6000, help="ticks each env keeps one --cycle phrase")
    p.add_argument("--reached", type=float, default=0.02, help="a command is done when the goal critic's value of reaching it rises above minus this (0.02 = about two ticks away; the critic learns -0.01 just after arrival); the env then plays explore mode until System 2's next goal")
    p.add_argument("--local", help="OpenAI-compatible chat URL of a local VLM that does the reviews instead of the hosted System 2")
    p.add_argument("--flight", type=int, default=4, help="reviews in flight")
    p.add_argument("--span", type=int, default=120, help="seconds of play per review window")
    p.add_argument("--hud-base", default="runs/k1/hud/frames_k1.npz:runs/k1/hud/labels_k1.json,runs/k1/hud/frames_flicker.npz:runs/k1/hud/labels_flicker.json")
    return p


def make_env(args, run):
    kw = {"buttons": tuple(args.buttons.split(",")), "gpus": tuple(int(a) for a in args.gpus.split(","))}
    if args.realtime:
        from couch.adapter.sm64_rt import RtFleet

        return RtFleet(args.envs, run / "sims", args.seed, **kw)
    from couch.adapter import make

    return make(args.game, args.envs, run / "sims", args.seed, shards=args.shards, **kw)


if __name__ == "__main__":
    args = arguments().parse_args()
    args.commit = args.commit or (8 if args.goals else 1)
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
    env = make_env(args, run)
    n, watch = env.n, Milestones(run, env.n)
    try:
        grid = tuple(v // 16 for v in env.frame_hw)
        torch.manual_seed(args.seed)
        resume = bool(args.learn) and not args.policy and Path(args.learn).exists()
        src = args.policy or (args.learn if resume else None)
        net = Policy.load(src, "cuda") if src else Policy(factors, grid).cuda().eval()
        ck = torch.load(src, map_location="cpu", weights_only=False) if src else {}
        if net.factors != factors:
            sys.exit(f"policy factors {net.factors} != adapter factors {factors}")
        novelty = replay = learner = review = words = None
        game = load(args.game)
        if args.review or args.cycle or args.learn and ((run / "words.pt").exists() or (ck.get("labels") or {}).get("words", {}).get("texts")):
            from couch.agent.words import Words

            words = Words("cuda", journal=run / "words.pt")
            if ck.get("labels") is not None and not args.review:
                words.load(ck["labels"].get("words", {"texts": []}))
        if args.review:
            from couch.agent.review import Review
            from couch.agent.s2 import S2, Local

            s2 = Local(args.local, log=str(run / "reviews.jsonl"), workers=args.flight + 2) if args.local else S2(log=str(run / "reviews.jsonl"), workers=4, timeout=300.0)
            (run / "archive").mkdir(exist_ok=True)
            review = Review(s2, game["brief"], n, args.buttons.split(","), span=args.span, shuffle=args.shuffle_review, flight=args.flight, seed=args.seed, words=words, archive=run / "archive")
            if ck.get("labels") is not None:
                review.load(ck["labels"])
        if args.learn or args.goals or args.novelty:
            novelty = Novelty(n, tau=args.tau, beta=args.beta, shuffle=args.shuffle_novelty)
            prior = args.novelty or (run / "novelty.pt" if resume and (run / "novelty.pt").exists() else None)
            if prior:
                novelty.load(torch.load(prior, weights_only=False))
            if not args.learn:
                novelty.next = float("inf")
        if args.learn:
            replay = Replay(n, args.cap, factors, grid, net.cfg["k"], net.d, net.cfg["hid"], frames=run / "frames.npy", to=args.learn_device, tokens=net.tokens)
            print(json.dumps({"replay_bytes_per_tick": replay.bytes, "replay_gb": round(replay.bytes * args.cap * n / 2 ** 30, 2), "frames_gb": round(replay.jpg.nbytes / 2 ** 30, 2)}), flush=True)
            learner = Learner(copy.deepcopy(net).to(args.learn_device), replay, act=net, device=args.learn_device, K=args.pick or 16, commit=args.commit, lr=args.lr, warm=args.warm,
                              ratio=args.ratio, sync=args.sync, seed=args.seed, review=review, goals=args.goals, advice=args.advice, words=words, imitate=args.imitate,
                              comply=args.comply)
            if resume:
                learner.load(ck["learner"])
            if (run / "replay.pt").exists():
                if replay.load(run / "replay.pt", vocab=len(words.texts) if words is not None else 0):
                    print(json.dumps({"refill_ticks_per_s": round(replay.refill(Eyes("cuda", env.frame_hw, batch_size=n), net), 1), "head": replay.head}), flush=True)
                    replay.save(run / "replay.pt")
                learner.trained = min(learner.trained, int(args.min_ratio * replay.added())) if resume else int(args.min_ratio * replay.added())
        relabel = None
        if args.s2:
            from couch.agent.hud import Relabel
            from couch.agent.s2 import S2

            relabel = Relabel(S2(log=str(run / "s2.jsonl"), timeout=120.0), game["hud_prompt"], [x.split(":") for x in args.hud_base.split(",")], run / "hud")
        reward = Reward(n, Reader(args.reader), game["counters"], run / "ledger.json", relabel)
        hi, lo = (float(v) for v in (args.temp.split(",") * 2)[:2])
        net.temp = (hi * (lo / hi) ** (torch.arange(n) / max(n - 1, 1)))[:, None].cuda()
        fly(env, run, args.minutes, net, reward, novelty, learner, replay, review, goals=args.goals, task_envs=args.task_envs, pick=args.pick, direct=args.direct, commit=args.commit, near=args.near,
            shuffle_goals=args.shuffle_goals, min_ratio=0.0 if args.realtime else args.min_ratio, save=args.learn, seed=args.seed, film=args.film, stride=args.stride,
            pipe=not args.no_pipe and not args.realtime, retain=args.retain, disk_min=args.disk_min, watch=watch, spent=ck["clock"]["seconds"] if resume else 0.0, labels=ck.get("labels"), words=words, rotate=args.rotate, blank=args.blank, hz=args.hz, reached=args.reached, cycle=tuple(args.cycle.split("|")) if args.cycle else (), period=args.period)
    finally:
        watch.close()
        env.close()
