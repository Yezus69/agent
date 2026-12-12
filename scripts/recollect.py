"""Rehearse an agent's own actions from a fresh boot, optionally joining two experiences."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from couch import adapter
from couch.adapter.base import CELLS
from scripts.film import sheet


def actions(path, body):
    with np.load(path) as data:
        pads = data["pads"]
        buttons = data["buttons"].astype(str).tolist()
    if pads.ndim == 3:
        pads = pads[:, body]
    if pads.ndim != 2 or pads.shape[1] != 1 + len(buttons) or pads.dtype != np.uint8:
        raise ValueError("expected one uint8 stick and a bit per named button")
    if len(set(buttons)) != len(buttons) or (pads[:, 0] >= CELLS).any() or (pads[:, 1:] > 1).any():
        raise ValueError("invalid recorded actions")
    return buttons, pads


def run(args):
    game = adapter.game(args.game)
    if getattr(args, "initial_save", None) is not None and not hasattr(game, "copy_initial_save"):
        raise ValueError(f"{args.game} does not support starting from a save")
    names, pads = actions(args.source, args.body)
    if args.continuation:
        other, tail = actions(args.continuation, args.tail_body)
        if set(other) != set(names) or args.cut is None or not 0 <= args.resume < len(tail):
            raise ValueError("a splice needs matching controls, a cut, and a valid continuation")
        tail = tail[:, [0, *(1 + other.index(k) for k in names)]]
        pads = np.concatenate([pads[:args.cut], tail[args.resume:]])
    if not len(pads) or not set(names) <= set(game.BUTTONS):
        raise ValueError("need a nonempty episode with controls supported by the adapter")
    expanded = np.zeros((len(pads), len(game.BUTTONS) + 1), np.uint8)
    expanded[:, 0] = pads[:, 0]
    expanded[:, [1 + game.BUTTONS.index(k) for k in names]] = pads[:, 1:]
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), ticks=len(pads), pad_sha256=hashlib.sha256(pads.tobytes()).hexdigest())
    initial = config.pop("initial_save", None)
    if initial is not None:
        config.update(game.copy_initial_save(initial, args.out / "sims", args.bodies))
        config["starting_saves"] = [config["initial_save_sha256"]] * args.bodies
    (args.out / "config.json").write_text(json.dumps(config, default=str, indent=2) + "\n")
    env = game.fleet(args.bodies, args.out / "sims", args.seed, shards=min(4, args.bodies), gpus=tuple(args.gpus))
    try:
        frames = env.initial_frames()
        outputs = []
        for b in range(args.bodies):
            dest = args.out / str(b)
            dest.mkdir()
            outputs.append(np.lib.format.open_memmap(
                dest / "frames.npy", mode="w+", dtype=np.uint8, shape=(len(pads), *frames.shape[1:])
            ))
        for t, pad in enumerate(expanded):
            if t > 1 and env.dones().any():
                raise RuntimeError("unexpected restart during rehearsal")
            for buf, frame in zip(outputs, frames, strict=True):
                buf[t] = frame
            frames = env.step(np.repeat(pad[None, :], args.bodies, axis=0))
    finally:
        env.close()
    ticks = np.unique(np.linspace(0, len(pads) - 1, 32).astype(int))
    for b, buf in enumerate(outputs):
        dest = args.out / str(b)
        buf.flush()
        np.savez(dest / "actions.npz", pads=pads, buttons=names, goal=args.goal)
        shots = [(t, np.asarray(Image.fromarray(buf[t]).resize((160, 120)))) for t in ticks]
        sheet(shots, dest / "sheet.jpg")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", required=True)
    p.add_argument("--goal", required=True)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--initial-save", type=Path, help="earned game save file to copy before power-on")
    p.add_argument("--source", required=True, type=Path, help="agent-generated pads and buttons NPZ")
    p.add_argument("--body", type=int, default=0)
    p.add_argument("--bodies", type=int, default=1)
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    p.add_argument("--cut", type=int)
    p.add_argument("--continuation", type=Path)
    p.add_argument("--tail-body", type=int, default=0)
    p.add_argument("--resume", type=int, default=0)
    run(p.parse_args())
