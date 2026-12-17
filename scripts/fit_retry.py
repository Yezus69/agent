"""Attach a learned experiment selector to a campaign using own matched training visits."""

import argparse
from pathlib import Path

import numpy as np
import torch

from couch.brain.inquiry import distances


def context_gate(prior, current, tick):
    def mean(x):
        return torch.tensor(x[:, tick].copy()).flatten(1).float().mean(0)

    x = torch.stack([mean(v) for v in [*prior, current]])
    labels = torch.full((len(x),), -1.0)
    labels[-1] = 1
    center = x.mean(0)
    u = x - center
    w = u.T @ torch.linalg.pinv(u @ u.T, hermitian=True) @ labels
    b = labels.mean() - center @ w
    if not torch.equal((x @ w + b).sign(), labels):
        raise ValueError("current and earlier observations do not separate")
    return w, b


def variations(plans, buttons):
    if plans.ndim != 3 or plans.shape[0] != 16 or plans.shape[2] != len(buttons) + 1:
        raise ValueError("expected one parent and fifteen alternatives")
    delta = plans[1:, :, 1:] ^ plans[:1, :, 1:]
    cols = delta.any((0, 1)).nonzero().flatten()
    if len(cols) != 1 or (delta != delta[:, :1]).any() or (plans[1:, :, 0] != plans[1:, :1, 0]).any():
        raise ValueError("expected constant stick edits with an optional button inversion")
    col = int(cols.item())
    return dict(cells=plans[1:, 0, 0], button=buttons[col], switch=delta[:, 0, col].bool(),
                width=plans.size(1), dist=distances(plans[None])[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("selector", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--prior", type=Path, nargs="+", required=True)
    p.add_argument("--current", type=Path, required=True)
    p.add_argument("--difference", type=Path, required=True, help="observed ticks of the changed scene")
    p.add_argument("--branches", type=Path, nargs="+", required=True)
    p.add_argument("--interrupts", type=Path, required=True, help="one row of visual interruption labels per branch")
    p.add_argument("--buttons", nargs="+", required=True)
    args = p.parse_args()
    outcomes = np.load(args.interrupts)
    if outcomes.shape != (len(args.branches), 16) or not np.isin(outcomes, [0, 1]).all():
        p.error("need binary visual interruption outcomes for all trials")
    variation = outcomes.var(1)
    if not variation.any():
        p.error("no decision with varied outcomes")
    with np.load(args.branches[variation.argmax()]) as branch:
        phase = int(branch["t"])
        actions = variations(torch.from_numpy(branch["plans"]), args.buttons)
    region = np.load(args.difference)
    tick = int(region[len(region) // 2])
    if tick >= phase:
        p.error("the observation must precede the intervention")
    w, b = context_gate([np.load(f, mmap_mode="r") for f in args.prior], np.load(args.current, mmap_mode="r"), tick)
    state = torch.load(args.parent, map_location="cpu", weights_only=True)
    net = torch.load(args.selector, map_location="cpu", weights_only=True)
    state["inquiry"] = dict(net=net, read=tick, w=w, b=b, phase=phase, **actions)
    with args.out.open("xb") as stream:
        torch.save(state, stream)


if __name__ == "__main__":
    main()
