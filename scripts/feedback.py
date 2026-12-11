"""Evaluation only. Give each new game the pad sequence from a different start."""

import argparse
import json
from pathlib import Path

import numpy as np


def shifted(pads):
    if pads.ndim != 3 or pads.shape[1] < 2:
        raise ValueError("expected time x bodies x pad with at least two bodies")
    return np.roll(pads, 1, axis=1)


class Shifted:
    """For gate.py run --arm scripts.feedback:Shifted --ckpt <original>/tape.npz."""

    def __init__(self, ckpt, buttons, **kwargs):
        with np.load(ckpt) as tape:
            self.pads = shifted(tape["pad"])
        if self.pads.shape[-1] != len(buttons) + 1:
            raise ValueError("incompatible controller")

    def reset(self, n):
        if self.pads.shape[1] != n:
            raise ValueError("must use the original number of bodies")
        self.t = 0

    def act(self, frames, first):
        pad = self.pads[self.t]
        self.t += 1
        return pad.copy()


def paddles(args):
    import torch
    from PIL import Image

    from couch.adapter.base import STICK
    from couch.brain.uni import UniArm
    from scripts.falsify_balltoss import STACKED_HUD, PixelBallTossFleet

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    n, ticks = args.bodies, 400
    scores = {}
    tapes = {}
    rows = []

    def play(label, stacked, arm=None, pads=None):
        env = PixelBallTossFleet(n, args.seed, ep_ticks=ticks + 1, stacked_hud=stacked)
        frames = env.initial_frames()
        if arm is not None:
            arm.reset(n)
            arm.warm(frames)
            pads = np.empty((ticks, n, 2), dtype=np.uint8)
        snaps = []
        for t in range(ticks):
            if arm is not None:
                pads[t] = arm.act(frames, first=env.dones(), temp=0.30)
            frames = env.step(pads[t])
            if (t + 1) % 40 == 0:
                snaps.append(frames[0].copy())
        scores[label] = env.score.tolist()
        tapes[label] = pads
        rows.append(np.concatenate(snaps, axis=1))

    for name in ("start", "latest"):
        ckpt = args.checkpoints / f"{name}.pt"
        arm = UniArm(str(ckpt), buttons=PixelBallTossFleet.BUTTONS, seed=args.seed + 1,
                     device=args.device, use_hud=False)
        try:
            stacked = arm.game == STACKED_HUD
            play(name, stacked, arm=arm)
            play(name + "_shift", stacked, pads=shifted(tapes[name]))
        finally:
            arm.close()
        del arm
        torch.cuda.empty_cache()
    constant = np.zeros((ticks, n, 2), dtype=np.uint8)
    constant[:, :, 0] = STICK["forward"]
    play("constant", stacked, pads=constant)
    np.savez_compressed(out / "pads.npz", **tapes)
    Image.fromarray(np.concatenate(rows, axis=0)).save(out / "sheet.jpg")
    result = dict(seed=args.seed, checkpoints=str(args.checkpoints), stacked=stacked, scores=scores,
                  means={k: float(np.mean(v)) for k, v in scores.items()})
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["means"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run matched local paddle diagnostics with python -m scripts.feedback")
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--bodies", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    paddles(parser.parse_args())
