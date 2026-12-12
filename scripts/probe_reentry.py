"""Collect divergent outcomes of a learned movement from independent power-ons."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from couch import adapter
from scripts.learn_repair import prior_motions
from scripts.recollect import actions


def collect(args):
    game = adapter.game(args.game)
    ck = torch.load(args.parent, map_location="cpu", weights_only=True)
    names, pads = actions(args.episode/"actions.npz", 0)
    ref = np.load(args.episode/"frames.npy", mmap_mode="r")
    if len(ref) != len(pads) or set(names) != set(ck["buttons"]):
        raise ValueError("expected a complete own-play episode with the parent's controls")
    if args.starts < 2 or not 0 < args.size <= min(ref.shape[1:3]):
        raise ValueError("need multiple starts and a valid spatial resolution")
    names_out = ck["buttons"]
    pads = pads[:, [0, *(1+names.index(k) for k in names_out)]]
    bank = prior_motions(ck, len(ref))
    errors = (bank != pads).any(-1).sum(1)
    plan = bank[errors.argmin()]
    requests = np.zeros((len(plan), 1 + len(game.BUTTONS)), dtype=np.uint8)
    requests[:, [0, *(1+game.BUTTONS.index(k) for k in names_out)]] = plan
    sy, sx = (v // args.size for v in ref.shape[1:3])
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(vars(args), errors=errors.tolist(), steps=len(ref))
    if hasattr(game, "trial_seeds"):
        meta["seeds"] = game.trial_seeds(args.seed, args.starts).tolist()
    sims = args.out/"sims"
    if args.initial_save:
        meta.update(game.copy_initial_save(args.initial_save, sims, args.starts))
    (args.out/"config.json").write_text(json.dumps(meta, default=str, indent=2)+"\n")
    rgb = np.empty((len(ref), args.starts, *ref[0, ::sy, ::sx].shape), dtype=np.uint8)
    env = game.fleet(args.starts, sims, args.seed, gpus=tuple(args.gpus), shards=1)
    try:
        batch = env.initial_frames()
        for t, pad in enumerate(requests):
            if t and env.dones().any():
                raise RuntimeError("a restart broke the observation sequence")
            rgb[t] = batch[:, ::sy, ::sx]
            batch = env.step(np.broadcast_to(pad, (args.starts, len(pad))))
    finally:
        env.close()
    attempts = np.broadcast_to(plan[:, None], (len(plan), args.starts, plan.shape[1]))
    np.savez(args.out/"experience.npz", pads=attempts, buttons=names_out,
             rgb=rgb, stride=[sy, sx])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--episode", type=Path, required=True, help="prior own-play success")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--initial-save", type=Path)
    p.add_argument("--starts", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--size", type=int, default=20)
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    collect(p.parse_args())
