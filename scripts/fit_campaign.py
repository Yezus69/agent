"""Compile a single objective from scored, anonymous own-play attempts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from couch.adapter.base import CELLS, STICK
from couch.brain.options import fit_value
from scripts.fit_options import compile_motor


def examples(paths):
    buttons = None
    histories, rewards, choices, bank = [], [], [], []
    keys = {}
    for path in paths:
        with np.load(path) as data:
            names = data["buttons"].tolist()
            frames, scores, motions = data["clips"], data["returns"], data["pads"]
        if buttons is None:
            buttons = names
        if len(set(names)) != len(names) or set(names) != set(buttons):
            raise ValueError(f"incompatible controls in {path}")
        if frames.ndim != 5 or frames.dtype != np.uint8 or frames.shape[-1] != 3:
            raise ValueError(f"expected one pre-decision RGB history per start in {path}")
        if motions.ndim == 2:
            motions = motions[None]
            scores = scores.reshape(-1, 1)
        if scores.shape != (len(frames), len(motions)) or not np.isfinite(scores).all():
            raise ValueError(f"expected one measured return per start and action alternative in {path}")
        if motions.ndim != 3 or motions.shape[-1] != len(names)+1 or motions.dtype != np.uint8:
            raise ValueError(f"invalid input records in {path}")
        if (motions[:, :, 0] >= CELLS).any() or (motions[:, :, 1:] > 1).any():
            raise ValueError(f"invalid pad values in {path}")
        histories.append(frames)
        rewards.append(scores)
        cols = []
        for motion in motions[:, :, [0, *(names.index(b)+1 for b in buttons)]]:
            key = motion.tobytes()
            if key not in keys:
                keys[key] = len(bank)
                bank.append(motion)
            cols.append(keys[key])
        choices.append(np.array(cols))
    length = min(map(len, bank))
    prefix = np.stack([p[:length] for p in bank])
    conflicts = np.flatnonzero((prefix != prefix[0]).any((0, 2)))
    if not len(conflicts):
        raise ValueError("no distinct motor alternatives")
    end = int(conflicts[0])+1
    if any(x.shape[1] < end for x in histories):
        raise ValueError("need RGB through the first conflicting decision")
    x = np.concatenate([h[:, :end] for h in histories])
    varying = np.flatnonzero((x != x[:1]).any(axis=(0, 2, 3, 4)))
    x = x[:, varying[0]:] if len(varying) else x[:, -1:]
    active = np.flatnonzero((x != x[:1]).any(0))
    # Group repeats only by what the policy could see before taking distinct actions.
    if len(active):
        _, idx, group = np.unique(x.reshape(len(x), -1)[:, active], axis=0, return_index=True, return_inverse=True)
    else:
        idx, group = np.zeros(1, dtype=int), np.zeros(len(x), dtype=int)
    counts = np.zeros((len(idx), len(bank)), dtype=int)
    total = np.zeros_like(counts, dtype=float)
    cursor = 0
    for cols, scores in zip(choices, rewards, strict=True):
        row = group[cursor:cursor+len(scores), None]
        np.add.at(counts, (row, cols), 1)
        np.add.at(total, (row, cols), scores)
        cursor += len(scores)
    rates = np.divide(total, counts, out=np.full_like(total, -np.inf), where=counts > 0)
    supported = rates.max(1) > 0
    if not supported.any():
        raise ValueError("no observed progress in the entire corpus")
    rates, idx = rates[supported], idx[supported]
    winners = rates.argmax(1)
    used = np.unique(winners)
    scores = np.zeros((len(idx), len(used)))
    scores[np.arange(len(idx)), np.searchsorted(used, winners)] = rates.max(1)
    labels = dict(counts=counts.tolist(), returns=total.tolist(), supported=supported.tolist(), chosen=winners.tolist(),
                  heads=used.tolist(), decision=end-1, features=len(active))
    target = np.zeros((len(used), max(len(bank[i]) for i in used), len(buttons)+1), dtype=np.uint8)
    target[:, :, 0] = STICK["center"]
    for row, i in enumerate(used):
        target[row, :len(bank[i])] = bank[i]
    # Filtering the losers can move the first disagreement later. Keep the visual
    # evidence at its original time without training on any observations after it.
    clips = x[idx]
    if len(used) > 1:
        decision = int(np.flatnonzero((target != target[:1]).any((0, 2)))[0])
        extra = decision - (end-1)
        if extra:
            clips = np.pad(clips, ((0, 0), (0, extra), (0, 0), (0, 0), (0, 0)))
        labels["decision"] = decision
    return clips, scores, target, buttons, labels


def train(args):
    clips, returns, target, buttons, labels = examples(args.trials)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    value = fit_value(clips, returns) if len(target) > 1 else dict(fixed=torch.as_tensor(returns.mean(0)))
    meta = vars(args) | labels | dict(contexts=len(labels["chosen"]), steps=target.shape[1])
    (args.out / "config.json").write_text(json.dumps(meta, default=str, indent=2)+"\n")
    compile_motor(args, [(args.objective, target)], value, buttons, tuple(clips.shape[1:]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", type=Path, nargs="+")
    p.add_argument("--objective", default="Earn new objectives")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(p.parse_args())
