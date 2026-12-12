"""Use the observed end of a sustained movement to learn when to release the control."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from couch.adapter.base import STICK
from couch.brain.options import fit_value
from scripts.fit_options import compile_motor
from scripts.recollect import actions


def sustained(pads):
    edges = np.flatnonzero((pads[:-1] != pads[1:]).any(1)) + 1
    idle = (pads[:, 0] == STICK["center"]) & ~pads[:, 1:].any(1)
    choices = [(b-a, b, c) for a, b, c in zip(edges, edges[1:], edges[2:], strict=False)
               if idle[b-1] and pads[b, 0] != STICK["center"] and c-b > 1]
    if not choices:
        raise ValueError("need a sustained movement starting at rest")
    _, b, c = max(choices, key=lambda x: x[0] * (x[2]-x[1]))
    return int(b), int(c)


def train(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    buttons = None
    clips, labels, episodes, events = [], [], {}, []
    for path in args.episodes:
        names, pads = actions(path/"actions.npz", 0)
        if buttons is None:
            buttons = names
        if set(names) != set(buttons):
            raise ValueError("incompatible controllers")
        pads = pads[:, [0, *(names.index(b)+1 for b in buttons)]]
        with np.load(path/"actions.npz") as z:
            goal = z["goal"].item()
        frames = np.load(path/"frames.npy", mmap_mode="r")
        if len(pads) != len(frames):
            raise ValueError("need one pre-action frame per decision")
        begin, end = sustained(pads)
        events.append(dict(goal=goal, begin=begin, end=end))
        other = np.linspace(1, len(pads)-1, end-begin, dtype=int)
        for t in sorted(set(range(begin+1, end+1)).union(other)):
            clips.append(frames[t-1:t+1, ::3, ::4].copy())
            labels.append(end-t if begin < t < end else 0)
        heads = np.stack([pads, pads.copy()])
        heads[1, end] = pads[end-1]
        if goal in episodes and not np.array_equal(episodes[goal], heads):
            raise ValueError("inconsistent motion targets within a goal")
        episodes[goal] = heads
    value = fit_value(np.stack(clips), np.eye(max(labels)+1)[labels])
    value["fixed"] = torch.tensor([1., 0.])
    meta = dict(vars(args), events=events, labeled_pairs=len(labels))
    (args.out / "config.json").write_text(json.dumps(meta, default=str, indent=2)+"\n")
    compile_motor(args, list(episodes.items()), value, buttons, clips[0].shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(p.parse_args())
