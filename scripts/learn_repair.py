"""Train a later visual correction from paired outcomes and transfer common motion fragments."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from couch.brain.options import Motor
from couch.brain.rehearsal import decode, goal_code
from scripts.fit_options import compile_motor, read_trials


@torch.no_grad()
def prior_motions(ck, steps):
    heads = len(ck["value"]["fixed"]) * (2 if ck.get("repair") else 1)
    motor = Motor(len(ck["buttons"]), heads)
    motor.load_state_dict(ck["motor"])
    logits = motor(torch.arange(steps), goal_code(ck["goal"], "cpu").expand(steps, -1))
    return decode(logits.flatten(0, 1)).reshape(steps, heads, -1).transpose(0, 1).numpy()


def reuse(motions, source, replacement, radius):
    """Transfer only unambiguous local edits. Require a shared first decision."""
    changed = np.flatnonzero((source != replacement).any(1))
    if not len(changed):
        raise ValueError("no correction")
    edited = motions.copy()
    for seq, out in zip(motions, edited, strict=True):
        if np.array_equal(seq[:len(source)], source):
            out[changed] = replacement[changed]
            continue
        last = -1
        for t in changed:
            lo, hi = max(0, t-radius), min(len(source), t+radius+1)
            matches = [j for j in np.flatnonzero((seq == source[t]).all(1))
                       if j > last and j >= t-lo and np.array_equal(seq[j+lo-t:j+hi-t], source[lo:hi])]
            if len(matches) != 1:
                break
            last = matches[0]
            out[last] = replacement[t]
    return edited


def discriminate(clips, rewards):
    # Ties provide no evidence for selecting either behavior.
    advantage = rewards[:, 1].astype(float) - rewards[:, 0]
    means = []
    for direction in (-1, 1):
        keep = direction * advantage > 0
        if not keep.any():
            raise ValueError("need examples where each alternative beats the other")
        means.append(np.average(clips[keep], axis=0, weights=abs(advantage[keep])))
    weight = means[1] - means[0]
    if not weight.any():
        raise ValueError("no observable difference before the action")
    bias = -(weight * (means[1] + means[0])).sum() / 2
    return dict(weight=torch.tensor(weight, dtype=torch.float32), bias=torch.tensor(bias, dtype=torch.float32),
                fixed=torch.tensor(advantage.mean(), dtype=torch.float32))


def train(args):
    ck = torch.load(args.parent, map_location="cpu", weights_only=True)
    if ck.get("repair"):
        raise ValueError("expected an unmodified campaign checkpoint")
    steps = json.loads(args.config.read_text())["steps"]
    _, names, bank, clips, scores = read_trials(args.trials)
    if len(bank) != 2 or set(names) != set(ck["buttons"]):
        raise ValueError("need two alternatives on the parent's controller")
    h, *hwc = ck["clip_shape"]
    if clips.shape[1] > h or list(clips.shape[2:]) != hwc:
        raise ValueError("pre-action evidence must fit the parent history")
    bank = bank[:, :, [0, *(1+names.index(b) for b in ck["buttons"])]]
    target = prior_motions(ck, steps)
    if not any(np.array_equal(seq[:bank.shape[1]], bank[0]) for seq in target):
        raise ValueError("the unedited sequence must be an actual parent output")
    fixed = reuse(target, *bank, clips.shape[1])
    changes = [np.flatnonzero((a != b).any(1)).tolist() for a, b in zip(target, fixed, strict=True)]
    selector = discriminate(clips, scores)
    args.out.mkdir(parents=True, exist_ok=False)
    meta = vars(args) | dict(changes=changes, outcomes=scores.sum(0).tolist(), starts=len(scores), steps=steps)
    (args.out/"config.json").write_text(json.dumps(meta, default=str, indent=2)+"\n")
    torch.manual_seed(args.seed)
    episode = (ck["goal"], np.concatenate([target, fixed]))
    compile_motor(args, [episode], ck["value"], ck["buttons"], ck["clip_shape"], repair=selector)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True, help="parent training configuration with episode length")
    p.add_argument("--trials", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(p.parse_args())
