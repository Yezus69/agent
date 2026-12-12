"""Fit shared action heads and a visual return estimate using matched own-play interventions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from couch.adapter.base import CELLS
from couch.brain.options import Motor, fit_value
from couch.brain.rehearsal import decode, goal_code
from scripts.recollect import actions


def train(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    with np.load(args.trials) as z:
        clips, rewards, variants = z["clips"], z["returns"], z["pads"]
        buttons, goal = z["buttons"].tolist(), z["goal"].item()
        ids = z["group"]
    k, steps, cols = variants.shape
    if rewards.shape != (len(clips), k) or clips.ndim != 5 or clips.dtype != np.uint8 or clips.shape[-1] != 3:
        raise ValueError("expected grouped RGB histories and one return per alternative")
    if len(set(ids)) != len(clips) or not np.isfinite(rewards).all():
        raise ValueError("need independent experiments and finite returns")
    if cols != len(buttons)+1 or (variants[:, :, 0] >= CELLS).any() or (variants[:, :, 1:] > 1).any():
        raise ValueError("invalid alternatives")
    value = fit_value(clips, rewards)
    episodes = [(goal, variants)]
    for file in args.retain:
        names, seq = actions(file, 0)
        seq = seq[:, [0, *(names.index(b)+1 for b in buttons)]]
        with np.load(file) as z:
            episodes.append((z["goal"].item(), np.repeat(seq[None], k, axis=0)))
    meta = dict(vars(args), count=len(clips), steps=steps, heads=k, mean_returns=rewards.mean(0).tolist())
    (args.out / "config.json").write_text(json.dumps(meta, default=str, indent=2)+"\n")
    compile_motor(args, episodes, value, buttons, tuple(clips.shape[1:]))


def compile_motor(args, episodes, value, buttons, clip_shape):
    device = torch.device(args.device)
    goal, first = episodes[0]
    k = len(first)
    clock = torch.cat([torch.arange(a.shape[1]) for _, a in episodes]).to(device)
    tasks = torch.cat([goal_code(g, device).expand(a.shape[1], -1) for g, a in episodes])
    target = torch.as_tensor(np.concatenate([a.swapaxes(0, 1) for _, a in episodes]), device=device)
    model = Motor(len(buttons), k).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for epoch in range(1, args.epochs+1):
        for ix in torch.randperm(len(clock), device=device).split(args.batch):
            pred = model(clock[ix], tasks[ix]).flatten(0, 1)
            y = target[ix].flatten(0, 1)
            loss = F.cross_entropy(pred[:, :CELLS], y[:, 0].long())
            loss += F.binary_cross_entropy_with_logits(pred[:, CELLS:], y[:, 1:].float(), reduction="sum") / len(y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            outputs = decode(model(clock, tasks).flatten(0, 1)).view_as(target)
            errors = int((outputs != target).any(2).sum())
        print(f"epoch={epoch} motor_errors={errors}", flush=True)
        if not errors:
            break
    if errors:
        raise RuntimeError("incorrect motor outputs would invalidate the intervention comparison")
    torch.save(dict(motor=model.cpu().state_dict(), value=value, buttons=buttons, goal=goal,
                    clip_shape=clip_shape), args.out/"latest.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trials", type=Path)
    p.add_argument("--retain", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(p.parse_args())
