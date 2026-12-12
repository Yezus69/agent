"""Fit visual initiation from deletion trials, then link the new skill to a prior policy."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from couch.adapter.base import CELLS
from couch.brain.access import Access
from scripts.learn_repair import prior_motions


@torch.no_grad()
def learn(trials):
    info = json.loads((trials/"config.json").read_text())
    if not info["sparse"][-1] >= info["cut"] > max(info["sparse"][:-1]):
        raise ValueError("need successful sparse replay and failing deletions")
    span = info["cycle"]//2
    onsets = [(2*j+1)*span for j in info["necessary"]]
    frames = np.load(trials/"sparse"/"rgb.npy", mmap_mode="r")
    bank = np.load(trials/"sparse"/"requests.npz")
    buttons = bank["buttons"].tolist()
    labels = bank["pads"][-1, onsets]
    shape = (int(np.prod(frames.shape[2:])), len(onsets), len(buttons))
    policy = Access(*shape)
    for i, tick in enumerate(onsets):
        # A withheld action exposes more examples of its precondition.
        positive = torch.tensor(frames[tick:tick+span, i]).flatten(1).float()/255
        negative = torch.tensor(frames[:max(1, tick-span), -1]).flatten(1).float()/255
        center = positive.mean(0)
        inner = (positive-center).square().sum(1).max()
        distances = (negative-center).square().sum(1)
        # A context may have been available before it was acted on.
        outside = distances[distances > inner]
        if not len(outside):
            raise ValueError("unresolved action precondition")
        outer = outside.min()
        policy.recognize.weight[i].copy_(2*center)
        policy.recognize.bias[i] = (inner+outer)/2 - center.square().sum()
    targets = torch.tensor(labels).long()
    stick = torch.nn.functional.one_hot(targets[:, 0], CELLS)
    policy.readout.weight.copy_(torch.cat([stick, 2*targets[:, 1:]-1], 1).T)
    return dict(weights=policy.state_dict(), shape=shape, span=span), frames[:, -1], buttons


def link(parent, reference, frames, span, stride):
    # Use the previous policy's first choice as an interface. Future observations
    # can establish alignment in training, but arrival must be visible causally.
    bank = prior_motions(parent, len(reference))
    conflicts = np.flatnonzero((bank != bank[0]).any((0, 2)))
    if not len(conflicts):
        raise ValueError("no prior choice to join")
    phase = int(conflicts[0])
    if phase < span or phase+span >= len(reference):
        raise ValueError("incomplete choice history")
    prior = reference[phase-span:phase+span+1, ::stride, ::stride]
    if prior.shape[1:] != frames.shape[1:]:
        raise ValueError("different image sizes")
    distance = sum(np.mean((frames[i:i+len(frames)-2*span].astype(np.float32)-frame)**2,
                           axis=(1, 2, 3)) for i, frame in enumerate(prior))
    when = int(distance.argmin())+span
    key = torch.tensor(frames[when+1-span:when+1]).flatten(1).float()
    earlier = torch.tensor(frames[:when]).flatten(1).float()
    distractors = earlier.unfold(0, span, 1).transpose(1, 2)
    radius = float((distractors-key).square().mean((1, 2)).min())/4
    if not radius:
        raise ValueError("arrival is ambiguous")
    return dict(stride=stride, phase=phase, join=key, radius=radius), when


def run(args):
    if bool(args.parent) != bool(args.reference):
        raise ValueError("linking needs both a parent and its own recorded images")
    args.out.mkdir(parents=True, exist_ok=False)
    access, frames, buttons = learn(args.trials)
    torch.save(dict(access=access, buttons=buttons, size=frames.shape[1:3]), args.out/"skill.pt")
    if not args.parent:
        return
    parent = torch.load(args.parent, map_location="cpu", weights_only=True)
    if buttons != parent["buttons"]:
        raise ValueError("access and downstream controller layouts differ")
    ref = np.load(args.reference, mmap_mode="r")
    extra, aligned = link(parent, ref, frames, access["span"], ref.shape[1]//frames.shape[1])
    report = vars(args) | dict(aligned=aligned, phase=extra["phase"], radius=extra["radius"])
    (args.out/"config.json").write_text(json.dumps(report, default=str, indent=2)+"\n")
    torch.save(parent | {"access": access | extra}, args.out/"latest.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--trials", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
