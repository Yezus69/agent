"""One randomized decision per fresh launch. Restore reactive control after the hold."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from couch import adapter
from couch.brain.cawl_schema import Schedule, alternatives, design, draw, validate
from scripts.collect_effects import initial_player


def isolate(args, directory, seed, experiment=None):
    n, budget = args.bodies, args.ticks
    game = adapter.game(args.game)
    editable = game.ACTION_MASK & ~game.META_MASK
    controller = initial_player(args.arm, args.checkpoint, game.BUTTONS, game.ACTION_MASK, args.device, seed)
    controller.reset(n)
    context = args.history - 1
    width = context + args.horizon
    if not 0 < context < width < budget or max(args.hold) > args.horizon:
        raise ValueError("invalid history or follow-up interval")
    timing, exposure, offset = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    scheduler = Schedule(n, editable, timing, tuple(args.hold))
    lag = offset.integers(args.spread + 1, size=n)
    entry = np.full(n, -1, np.int32)
    assigned = np.full(n, -1, np.int32)
    hold, arm = np.zeros(n, np.int16), np.zeros(n, np.int16)
    mu = design(n, editable, args.probability)
    if experiment is not None:
        experiment.reset(n, seed)
    directory.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(seed=seed, buttons=list(game.BUTTONS), editable=editable.tolist(),
                  sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    log = directory / "config.json"
    log.write_text(json.dumps(config, indent=2) + "\n")
    requested = np.zeros((budget, n, 1+len(editable)), np.uint8)
    played = np.zeros_like(requested)
    bodies = np.arange(n)

    def choose(ix, durations, options):
        if (assigned[ix] >= 0).any():
            raise RuntimeError("more than one treatment in a launch")
        assigned[ix] = tick
        hold[ix] = durations
        if experiment is None:
            arm[ix] = draw(mu[ix], exposure)
        else:
            # Construct every arm before drawing the treatment. Supply only pre-decision observations.
            frames_before = storage[:context+1, ix].swapaxes(0, 1).copy()
            previous = played[tick-context:tick, ix].swapaxes(0, 1).copy()
            selection, distribution = experiment.assign(ix, durations, options, frames_before, previous)
            arm[ix] = selection
            mu[ix] = distribution
        return arm[ix]

    env = game.fleet(n, directory / "sims", seed, rt=False, gpus=(args.gpu,), shards=args.shards)
    try:
        frames = env.initial_frames()
        storage = np.lib.format.open_memmap(directory / "rgb.npy", mode="w+", dtype=np.uint8,
                                            shape=(width+1, *frames.shape))
        ring = np.empty((context+1, *frames.shape), np.uint8)
        first = np.ones(n, bool)
        for tick in range(budget+1):
            if tick and env.dones().any():
                raise RuntimeError("launch ended during collection")
            if tick <= width:
                storage[tick] = frames
            ring[tick % len(ring)] = frames
            delta = tick - assigned
            record = (assigned >= 0) & (delta > 0) & (delta <= args.horizon)
            storage[context+delta[record], bodies[record]] = frames[record]
            finished = (assigned >= 0) & (delta >= args.horizon)
            if tick >= budget or finished.all():
                break
            raw = controller.act(frames, first)
            raw[:, 1:] *= game.ACTION_MASK
            requested[tick] = raw
            activated = getattr(controller, args.when) if args.when != "always" else np.ones(n, bool)
            entry[(entry < 0) & activated] = tick
            ready = ((entry >= 0) & (assigned < 0) & (tick >= context) & (tick - entry >= lag)
                     & (tick + args.horizon <= budget) & ~raw[:, 1:][:, game.META_MASK].any(1))
            if ready.any():
                # Copy the preceding context before changing the game.
                for j in range(context+1):
                    storage[j, ready] = ring[(tick-context+j) % len(ring), ready]
            played[tick] = scheduler.step(requested[tick], first, ready, choose)
            frames = env.step(played[tick])
            if hasattr(controller, "observe"):
                controller.observe(played[tick].copy())
            first.fill(False)
        storage.flush()
    finally:
        env.close()
    chosen = bodies[assigned >= 0].astype(np.int32)
    if not finished[chosen].all():
        raise RuntimeError("truncated follow-up")
    # If a launch never offered a valid decision, its first observations remain for
    # representation learning, with no fabricated treatment or outcome.
    origin = np.maximum(assigned-context, 0)
    idx = origin + np.arange(width)[:, None]
    pad, offered = played[idx, bodies], requested[idx, bodies]
    firsts = np.zeros((width+1, n), bool)
    firsts[0] = True
    table = dict(pad=pad, offered=offered, first=firsts, body=chosen, hold=hold[chosen], action=arm[chosen],
                 tick=np.full(len(chosen), context, np.int32), mu=mu[chosen],
                 candidates=alternatives(offered[context, chosen], editable))
    validate(table)
    np.savez_compressed(directory / "transitions.npz", **table)
    np.savez_compressed(directory / "history.npz", pad=played[:tick], offered=requested[:tick],
                        entry=entry, assigned=assigned, origin=origin, lag=lag)
    if experiment is not None:
        experiment.save(directory)
    config.update(cost=n*tick, assigned=len(chosen), interventions=int((arm > 0).sum()))
    log.write_text(json.dumps(config, indent=2) + "\n")
    print(directory.name, "starts", n, "decisions", len(chosen), "interventions", config["interventions"],
          "ticks", tick, flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--bodies", type=int, required=True)
    p.add_argument("--ticks", type=int, required=True)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--hold", nargs="+", type=int, default=[2, 4, 6, 8])
    p.add_argument("--history", type=int, default=4)
    p.add_argument("--horizon", type=int, default=100)
    p.add_argument("--when", choices=["always", "motion_ready", "arrived"], default="always")
    p.add_argument("--probability", type=float, default=.5)
    p.add_argument("--spread", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--seeds", type=Path, help="optional predeclared independent launch groups")
    p.add_argument("--batches", type=int, default=1)
    return p


if __name__ == "__main__":
    cfg = parser().parse_args()
    torch.set_num_threads(1)
    rng = np.random.default_rng(cfg.seed)
    seeds = json.loads(cfg.seeds.read_text()) if cfg.seeds else rng.integers(2**31, size=cfg.batches).tolist()
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("launch groups must be nonempty and unique")
    for index, seed in enumerate(seeds):
        if (cfg.out / "pause").exists():
            break
        isolate(cfg, cfg.out / f"batch{index:04}", seed)
