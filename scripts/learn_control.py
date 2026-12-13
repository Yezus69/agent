"""Practice an observed effect by perturbing a shared policy in independent power-on games."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from couch import adapter
from couch.brain.control import ControlArm
from couch.brain.indicators import Indicators, decode
from scripts.learn_skills import write


def update(mean, scale, candidates, payoff):
    """Tilt toward better outcomes while retaining at least half the population in effective sample size."""
    payoff = np.asarray(payoff, dtype=float)
    if not np.isfinite(payoff).all():
        raise ValueError("unobserved utility")
    if not np.ptp(payoff):
        return mean, scale
    gain = payoff - payoff.max()
    lo, hi = 0., 64.
    for _ in range(32):
        beta = (lo + hi) / 2
        prob = np.exp(beta * gain)
        prob /= prob.sum()
        if prob @ prob > 2 / len(prob):
            hi = beta
        else:
            lo = beta
    center = prob @ candidates
    return center, np.sqrt(prob @ ((candidates - center) ** 2))


def play(game, policy, reader, weights, seed, out, args):
    n = len(weights)
    policy.reset(n)
    policy.params.copy_(torch.from_numpy(weights))
    out.mkdir()
    gate = np.full(n, -1, int)
    pads = np.zeros((args.observe, n, 1 + len(game.BUTTONS)), np.uint8)
    env = game.fleet(n, out / "games", seed, rt=False, gpus=(args.gpu,), shards=args.shards)
    try:
        frames = env.initial_frames()
        views = np.zeros((args.observe, *frames.shape), np.uint8)
        for tick in range(args.budget):
            if tick and env.dones().any():
                raise RuntimeError("launch interrupted")
            pad = policy.act(frames, np.full(n, tick == 0))
            gate[(gate < 0) & policy.arrived] = tick
            elapsed = tick - gate
            recording = (gate >= 0) & (elapsed < args.observe)
            if ((gate >= 0) & ~recording).all():
                break
            ids = elapsed[recording], np.flatnonzero(recording)
            views[ids], pads[ids] = frames[recording], pad[recording]
            frames = env.step(pad)
            policy.observe(pad)
    finally:
        env.close()
    if ((gate >= 0) & (tick - gate < args.observe - 1)).any():
        raise RuntimeError("truncated observation of the effect")
    curves, events = reader.read(views)
    channel = reader.roles.index(policy.request)
    marker = reader.markers[channel]
    levels, seen = decode(torch.as_tensor(curves[..., channel], device=reader.device), marker)
    if policy.entities[policy.request][2] > 0:
        payoff = (levels.masked_fill(~seen, 0).amax(0) - levels[0]).clamp_min(0).cpu().numpy()
    else:
        payoff = -events[..., channel].sum(0)
    payoff[gate < 0] = 0
    np.savez_compressed(out / "play.npz", entry=gate, events=events, curves=curves, pads=pads,
                        weights=weights, reward=payoff)
    np.save(out / "sample.npy", views[:, :, ::3, ::3])
    write(out / "config.json", dict(seed=seed, bodies=n, goal=policy.request, cost=tick*n))
    return payoff


def train(args):
    game = adapter.game(args.game)
    device = f"cuda:{args.gpu}"
    learner = ControlArm(args.start, game.BUTTONS, game.ACTION_MASK, device)
    if args.goal:
        learner.set_task(args.goal)
    reader = Indicators(torch.load(args.reader, weights_only=True, map_location="cpu"), device)
    if learner.request not in reader.roles:
        raise ValueError("need both a learned interaction and a screen indicator for this goal")
    n = args.bodies
    seeds = json.loads(args.seeds.read_text())
    if n < 2 or n % 2 or not seeds or len(set(seeds)) != len(seeds) or not 1 < args.observe < args.budget:
        raise ValueError("need pairs of players, distinct group seeds and complete observation windows")
    rng = np.random.default_rng(args.seed)
    null = np.random.default_rng(args.shuffle) if args.shuffle is not None else None
    args.out.mkdir(exist_ok=False, parents=True)
    hashes = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in (args.start, args.reader, args.seeds)}
    write(args.out / "settings.json", dict(arguments={k: str(v) for k, v in vars(args).items()}, hashes=hashes))
    bundle = torch.load(args.start, map_location="cpu", weights_only=True)
    mean = learner.response.numpy().astype(float)
    scale = np.ones_like(mean) / np.sqrt(3)
    for j, seed in enumerate(seeds):
        if (args.out / "pause").exists():
            break
        perturb = rng.standard_normal((n // 2, len(mean)))
        weights = mean + scale * np.concatenate([perturb, -perturb])
        folder = args.out / f"batch{j:03}"
        payoff = play(game, learner, reader, weights, seed, folder, args)
        print(j, "observed", payoff.tolist(), flush=True)
        mean, scale = update(mean, scale, weights, null.permutation(payoff) if null is not None else payoff)
        np.savez(folder / "distribution.npz", mean=mean, scale=scale)
        bundle.update(response=torch.tensor(mean, dtype=torch.float32), intent=learner.request)
        tmp = args.out / "current.partial"
        torch.save(bundle, tmp)
        tmp.replace(args.out / "current.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--game", required=True)
    for option in ("start", "reader", "seeds", "out"):
        cli.add_argument("--" + option, required=True, type=Path)
    for option in ("bodies", "observe", "budget", "seed", "gpu"):
        cli.add_argument("--" + option, required=True, type=int)
    cli.add_argument("--goal", help="defaults to the first positive hypothesis")
    cli.add_argument("--shards", type=int, default=3)
    cli.add_argument("--shuffle", type=int, help="permutation seed for a matched negative control")
    torch.set_num_threads(1)
    train(cli.parse_args())
