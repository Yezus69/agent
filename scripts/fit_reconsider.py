"""Compile tested campaign alternatives using only observations before their choices."""

import argparse
from pathlib import Path

import numpy as np
import torch

from couch.adapter.base import CELLS
from couch.brain.reconsider import discriminate
from scripts.fit_repertoire import compile_commands


def separate(frames, labels, ticks, deadline):
    ids = np.flatnonzero(ticks < deadline)
    if not len(ids):
        raise ValueError("no observations before the first conflicting command")
    x = frames[ids].astype(np.float32)
    distance = np.full(len(ids), np.inf)
    for i, label in enumerate(labels):
        for j in range(i):
            if label != labels[j]:
                delta = (x[:, i] - x[:, j]).reshape(len(ids), -1)
                distance = np.minimum(distance, np.square(delta).mean(1))
    if not np.isfinite(distance).all() or distance.max() <= 0:
        raise ValueError("indistinguishable contexts")
    best = ids[distance.argmax()]
    return int(ticks[best]), discriminate(frames[best], labels, len(set(labels)))


def conflict(p, q):
    n = min(len(p), len(q))
    changes = np.flatnonzero((p[:n] != q[:n]).any(1))
    if not len(changes):
        raise ValueError("missing action contrast")
    return int(changes[0])


def fit(data, device):
    pads = data["pads"]
    buttons = data["buttons"].tolist()
    if pads.ndim != 3 or pads.shape[0] != 4 or pads.shape[-1] != len(buttons) + 1:
        raise ValueError("expected two pairs of equally long alternatives")
    if pads.dtype != np.uint8 or (pads[..., 0] >= CELLS).any() or (pads[..., 1:] > 1).any():
        raise ValueError("invalid controller sequence")
    deadline = min(conflict(data["original"], p) for p in pads)
    tick, gate = separate(data["contexts"], data["labels"], data["ticks"], deadline)
    response = conflict(pads[2], pads[3])
    if response <= tick or int(data["before"]) != response:
        raise ValueError("response images must precede the first differing action")
    test = discriminate(data["observations"], [0, 1], 2)
    return dict(
        groups=len(pads), ticks=pads.shape[1], buttons=tuple(buttons),
        motor=compile_commands(pads, device, "alternatives"),
        decisions=[(tick, -1, [-1, 0, 2], gate), (response, 2, [2, 3], test)],
        baseline=[-1, 1, 2],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("training", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=12271)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    state = torch.load(args.parent, map_location="cpu", weights_only=True)
    with np.load(args.training) as data:
        state["alternatives"] = fit(data, args.device)
    with args.out.open("xb") as stream:
        torch.save(state, stream)


if __name__ == "__main__":
    main()
