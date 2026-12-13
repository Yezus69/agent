"""Collect randomized, short interventions on a frozen player. Only images and pad histories are saved."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from couch import adapter
from couch.brain.cawl_schema import Schedule, design, draw, validate


def initial_player(spec, ckpt, buttons, allowed, device, seed):
    path, name = spec.split(":")
    cls = getattr(importlib.import_module(path), name)
    return cls(ckpt=str(ckpt), buttons=buttons, allowed=allowed, device=device, seed=seed)


def collect(args):
    directory = args.out
    game = adapter.game(args.game)
    n, ticks = args.bodies, args.ticks
    editable = game.ACTION_MASK & ~game.META_MASK
    durations = tuple(args.hold)
    if not 0 < args.probability < 1 or min(durations) <= 0 or min(ticks, n) < 1:
        raise ValueError("invalid experimental design")
    timing, choice, start = map(np.random.default_rng, np.random.SeedSequence(args.seed).spawn(3))
    player = initial_player(args.arm, args.checkpoint, game.BUTTONS, game.ACTION_MASK, args.device, args.seed)
    player.reset(n)
    if not hasattr(player, args.when) and args.when != "always":
        raise ValueError("initial player does not expose the requested visual event")
    directory.mkdir(parents=True, exist_ok=False)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(buttons=list(game.BUTTONS), editable=editable.tolist(),
                    sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    (directory / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    scheduler = Schedule(n, editable, timing, durations)
    pad = np.zeros((ticks, n, len(editable)+1), np.uint8)
    base = np.zeros_like(pad)
    first = np.zeros((ticks+1, n), bool)
    first[0] = True
    onset = np.full(n, -1, dtype=np.int32)
    ready = np.zeros((ticks, n), bool)
    lag = np.zeros(n, np.int32)
    log = []

    def choose(bodies, hold, options):
        mu = design(len(bodies), editable, args.probability)
        picks = draw(mu, choice)
        log.append((np.full(len(bodies), t, np.int32), bodies.astype(np.int32), hold.astype(np.int16),
                    options, mu, picks.astype(np.int16)))
        return picks

    env = game.fleet(n, directory / "sims", args.seed, rt=False, gpus=(args.gpu,), shards=args.shards)
    try:
        frame = env.initial_frames()
        rgb = np.lib.format.open_memmap(directory / "rgb.npy", mode="w+", dtype=np.uint8,
                                        shape=(ticks+1, *frame.shape))
        rgb[0] = frame
        for t in range(ticks):
            mask = first[t]
            onset[mask] = -1
            lag[mask] = start.integers(args.spread+1, size=mask.sum())
            request = player.act(frame, mask.copy())
            request[:, 1:] *= game.ACTION_MASK
            base[t] = request
            allow = getattr(player, args.when) if args.when != "always" else np.ones(n, bool)
            onset[(onset < 0) & allow] = t
            ready[t] = (onset >= 0) & (t - onset >= lag) & ~request[:, 1:][:, game.META_MASK].any(1)
            pad[t] = scheduler.step(base[t], mask, ready[t], choose)
            frame = env.step(pad[t])
            rgb[t+1] = frame
            first[t+1] = env.dones()
            if hasattr(player, "observe"):
                player.observe(pad[t].copy())
            if t % 250 == 0:
                print(t, "active", int(ready[t].sum()), "trials", sum(len(x[0]) for x in log), flush=True)
        rgb.flush()
    finally:
        env.close()
    if not log:
        raise RuntimeError("no eligible interventions")
    names = ("tick", "body", "hold", "candidates", "mu", "action")
    arrays = {name: np.concatenate(part) for name, part in zip(names, zip(*log, strict=True), strict=True)}
    arrays.update(pad=pad, offered=base, first=first, ready=ready)
    validate(arrays)
    np.savez_compressed(directory / "transitions.npz", **arrays)
    print("trials", len(arrays["tick"]), "interventions", int((arrays["action"] > 0).sum()),
          "starts", int(first.sum()), "body hours", round(ticks*n/36000, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--bodies", type=int, required=True)
    parser.add_argument("--ticks", type=int, required=True)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--hold", nargs="+", type=int, default=[2, 4, 6, 8])
    parser.add_argument("--when", choices=["always", "motion_ready", "arrived"], default="always")
    parser.add_argument("--probability", type=float, default=.5)
    parser.add_argument("--spread", type=int, default=0, help="randomize onset across up to this many decisions")
    parser.add_argument("--seed", type=int, required=True)
    cfg = parser.parse_args()
    torch.set_num_threads(1)
    collect(cfg)
