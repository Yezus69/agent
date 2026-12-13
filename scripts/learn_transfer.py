"""Reuse an acquired interaction after the game changes which prerequisites are needed."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from couch.brain.tri_eye import TriEye
from scripts.learn_pursuit import change, fit_contacts


def readiness(probe, quiet, earlier):
    """Find the common onset of sustained visual influence in matched trials."""
    n = len(probe)
    if probe.shape != quiet.shape or n < 2:
        raise ValueError("need paired observations")
    gap = (probe.float()-quiet.float()).abs().mean((2, 3, 4))
    if not gap.any():
        raise ValueError("no evidence of control")
    step = torch.arange(1, n)[:, None]
    split = (gap.cumsum(0)[:-1] - gap.mean(0)*step).square() / (step*(n-step))
    onset = int(split.mean(1).argmax())+1
    if gap[onset:].mean() <= gap[:onset].mean():
        raise ValueError("no sustained increase in control")
    cue = quiet[onset].flatten(1).float()/255
    center = cue.mean(0)
    inner = (cue-center).square().sum(1).max()
    outside = torch.cat((earlier, quiet[:onset].flatten(0, 1)))
    outer = (outside.flatten(1).float()/255-center).square().sum(1).min()
    if inner >= outer:
        raise ValueError("cannot recognize readiness from the screen")
    return dict(center=center, cut=float((inner+outer)/2))


def retain(state, samples):
    """Project a changed recognition boundary onto old and newly successful decisions."""
    weight, bias = state["recognize.weight"], state["recognize.bias"]
    for index, (frames, labels) in samples.items():
        x = frames.numpy().reshape(len(frames), -1).astype("f")/255
        y = labels.numpy()
        if set(np.unique(y)) != {-1, 1}:
            raise ValueError("expected observed positive and negative decisions")
        w = weight[index].numpy().copy()
        b = float(bias[index])
        origin = w/2
        values = x@w + b - np.einsum("ij,ij->i", x, x)
        centered = x-origin
        scale = (centered**2).sum(1)+1
        reference = values[(values > 0) & (y > 0)]
        if not len(reference):
            raise ValueError("no previously recognized examples")
        margin = np.median(reference)
        for _ in range(150):
            gaps = values*y
            j = int(gaps.argmin())
            if gaps[j] >= margin/2:
                break
            amount = y[j]*(margin-gaps[j])/scale[j]
            delta = amount*centered[j]
            w += delta
            b += amount - np.dot(delta, origin)
            values += centered@delta + amount
        if ((x@w+b-np.einsum("ij,ij->i", x, x))*y <= 0).any():
            raise ValueError("incompatible activation examples")
        weight[index].copy_(torch.from_numpy(w))
        bias[index] = float(b)


def intervention(trials):
    """Prefer reliable, earlier effects and drop an unnecessary button on ties."""
    def quality(trial):
        reached = trial["onsets"]
        actual = reached[reached >= 0]
        latency = actual.double().mean().item() if len(actual) else np.inf
        return len(actual), -latency, trial["response"] is None

    choice = max(trials, key=quality)
    if not quality(choice)[0]:
        raise ValueError("none of the proposals produced a response")
    return choice["response"], choice["hold"]


def learn(eye, parent, navigation, continuation, trials):
    if not (navigation["buttons"] == continuation["buttons"] == parent["buttons"]):
        raise ValueError("incompatible controls")
    early = navigation["g5_spatial"]
    resume = continuation["after_spatial"]
    if (early["goals"] != parent["skills"]["goals"] or
            not set(resume["names"]).issubset(parent["after"]["names"])):
        raise ValueError("skills do not share known goals")
    retain(parent["access"]["weights"], trials["activation"])
    available = readiness(*trials["influence"])
    response, hold = intervention(trials["experiments"])
    contact = fit_contacts(eye, trials, exclude_previous=True)
    contact.update(response=response, hold=hold, radius=parent["navigation"]["pursue"]["radius"])
    handoff = change(eye, *trials["handoff"], require_support=True)
    handoff["cut"] = handoff.pop("threshold")
    return parent | dict(availability=available, g5_spatial=early, rejoin=resume | dict(goals=resume["names"]),
                         coursework=contact, handoff=handoff)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("start", "navigation", "continuation", "practice", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    cv2.setNumThreads(1)
    eye = TriEye(args.device, 32, use_vjepa=False)
    inputs = [torch.load(p, weights_only=True, map_location="cpu")
              for p in (args.start, args.navigation, args.continuation, args.practice)]
    bundle = learn(eye, *inputs)
    with args.out.open("xb") as f:
        torch.save(bundle, f)
