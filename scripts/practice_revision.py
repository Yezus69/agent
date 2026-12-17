"""Practice alternative continuations from fresh launches, then distill steering revisions."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from couch.adapter.base import CELLS, STICK
from couch.adapter.fleet import Fleet
from couch.adapter.sm64 import BUTTONS as NATIVE
from couch.adapter.sm64_senses import BUTTONS, trial_seeds
from couch.brain.landmark import LandmarkArm
from couch.brain.revision import Revision
from scripts.motion_challenge import rotation_table


def collect(path, actor, seed, trials, duration, length, gpus):
    turns, edits, span = np.array(trials).T
    span = span.astype(int)
    n = len(trials)
    seeds = trial_seeds(seed, n)
    rows = np.arange(n)
    onset = np.full(n, -1)
    intent = np.full(n, STICK["center"])
    requested, applied = [], []
    full = np.zeros((n, 1 + len(NATIVE)), np.int64)
    cols = [1 + NATIVE.index(b) for b in BUTTONS]
    redirects = [rotation_table(np.nan_to_num(angle)) for angle in (turns, edits)]
    actor.reset(n)
    path.mkdir()
    env = Fleet(n, path / "sims", None, gpus=gpus, legacy_boot=False, seeds=seeds)
    try:
        rgb = env.recv()
        video = np.empty((n, length, *rgb[:, ::2, ::2].shape[1:]), np.uint8)
        for tick in range(1500):
            pad = actor.act(rgb, np.full(n, tick == 0))
            requested.append(pad.copy())
            begin = (onset < 0) & actor.motion_ready & (pad[:, 0] != STICK["center"])
            onset[begin] = tick
            intent[begin] = pad[begin, 0]
            age = tick - onset
            active = (onset >= 0) & (age < length)
            video[active, age[active]] = rgb[active, ::2, ::2]
            for table, mask in zip(
                redirects, (age < duration, (age >= duration) & (age < duration + span)), strict=True
            ):
                change = active & mask
                pad[change, 0] = table[rows[change], intent[change]]
            applied.append(pad.copy())
            full[:, 0] = pad[:, 0]
            full[:, cols] = 2 * pad[:, 1:]
            rgb = env.step(full)
            if (onset >= 0).all() and (age >= length - 1).all():
                break
        else:
            raise RuntimeError("Opening or continuation exceeded collection budget")
    finally:
        env.close()
    stride = actor.stride // 2
    np.save(path / "rgb.npy", video)
    np.savez(
        path / "record.npz",
        seed=seeds,
        onset=onset,
        turns=turns,
        edits=edits,
        span=span,
        duration=duration,
        req=requested,
        sent=applied,
        keys=video[:, :, ::stride, ::stride],
    )


def read(path, parent, goal=None):
    config = path / "config.json"
    if config.exists():
        meta = json.loads(config.read_text())
        if meta["parent_sha256"] != parent or (goal and meta["goal"] != goal):
            raise ValueError(f"{path} was collected under a different policy or goal")
    data = defaultdict(list)
    for record in sorted(path.glob("*/record.npz"), key=lambda f: int(f.parent.name)):
        with np.load(record) as b:
            rows = np.arange(len(b["seed"]))
            t = b["onset"][:, None] + np.arange(b["keys"].shape[1])
            for name in ("duration", "span", "turns", "edits", "seed"):
                data[name].append(np.broadcast_to(b[name], rows.shape))
            data["keys"].append(b["keys"])
            for name in ("req", "sent"):
                data[name].append(b[name][t, rows[:, None]])
    if not data:
        raise ValueError(f"No complete attempts in {path}")
    a = SimpleNamespace(**{k: np.concatenate(v) for k, v in data.items()})
    if a.turns[0] != 0 or np.isfinite(a.edits[0]) or len(set(a.seed % 65536)) != len(a.seed):
        raise ValueError("Expected unmodified first attempt and distinct effective seeds")
    return a


def refine(a):
    start = a.duration[0] + a.span.max()
    target = a.keys[0, start:].astype(float)
    for turn in dict.fromkeys(a.turns):
        yield turn, np.nan, 0
        if not turn:
            continue
        ids = np.flatnonzero(a.turns == turn)
        error = np.abs(a.keys[ids, start:] - target).mean((2, 3, 4))
        winners = {error[:, :h].mean(1).argmin() for h in (start, len(target))}
        for i in ids[sorted(winners)]:
            if np.isfinite(a.edits[i]):
                for span in range(a.span[i] - 1, a.span[i] + 2):
                    yield turn, a.edits[i], span


def examples(a, device, pooled, report):
    x = torch.as_tensor(a.keys, device=device).flatten(2).float() / 255
    t = torch.arange(x.size(1), device=device)
    start = int(a.duration[0])
    loss = (x[:, start:] - x[:1, start:]).abs().mean((1, 2)).cpu().numpy()
    groups = [np.flatnonzero(a.turns == turn) for turn in np.unique(a.turns)]
    selected = np.argsort(loss)[: len(groups)] if pooled else [g[loss[g].argmin()] for g in groups]
    report.update(seed=a.seed.tolist(), clip_error=loss.tolist(), selected=list(map(int, selected)))
    for i in selected:
        intent = torch.full_like(t, int(a.req[i, 0, 0]))
        label = torch.full_like(t, CELLS)
        end = start + a.span[i]
        label[start:end] = torch.as_tensor(a.sent[i, start:end, 0], device=device)
        yield x[i, (t - 1).clamp_min(0)], x[i], intent, label


def fit(args):
    torch.manual_seed(args.seed)
    data, seen, reports = [], set(), {}
    for path in args.fit:
        attempts = read(path, args.parent_sha256)
        seeds = set(attempts.seed % 65536)
        if seen & seeds:
            raise ValueError("Overlapping effective training seeds")
        seen.update(seeds)
        reports[str(path)] = {}
        data.extend(examples(attempts, args.device, args.pooled, reports[str(path)]))
    before, current, intent, label = [torch.cat(part) for part in zip(*data, strict=True)]
    edits = torch.where(label != CELLS)[0]
    if not len(edits):
        raise ValueError("No intervention selected")
    net = Revision(current.size(1)).to(args.device)
    opt = torch.optim.AdamW(net.parameters())
    for _ in range(args.steps):
        indices = torch.cat(
            [
                torch.randint(len(label), (128,), device=args.device),
                edits[torch.randint(len(edits), (64,), device=args.device)],
            ]
        )
        logits = net(before[indices], current[indices], intent[indices])
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(logits, label[indices]).backward()
        opt.step()
    state = torch.load(args.parent, weights_only=True, map_location="cpu")
    state["revision"] = net.cpu().state_dict()
    state["supported"] = torch.bincount(intent.cpu(), minlength=CELLS) > 0
    with args.out.open("xb") as f:
        torch.save(state, f)
    summary = dict(config=vars(args), attempts=reports, frames=len(label), revised=len(edits))
    with args.out.with_suffix(".json").open("x") as f:
        json.dump(summary, f, indent=2, default=str)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--angles", type=float, nargs="+")
    mode.add_argument("--refine", type=Path)
    mode.add_argument("--fit", type=Path, nargs="+")
    p.add_argument("--goal")
    p.add_argument("--length", type=int)
    p.add_argument("--duration", type=int, default=5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--pooled", action="store_true")
    args = p.parse_args()
    args.parent_sha256 = hashlib.sha256(args.parent.read_bytes()).hexdigest()
    if args.out.exists() or (args.fit and args.out.with_suffix(".json").exists()):
        p.error("choose a fresh output path")
    if args.fit:
        if args.out.suffix != ".pt" or args.steps <= 0:
            p.error("fit requires a .pt output and positive steps")
        fit(args)
        return
    if not args.goal or not args.length or args.duration < 2 or args.length <= 2 * args.duration + 1:
        p.error("collection requires --goal and --length longer than both actions")
    if args.batch < 1 or (args.angles and not np.isfinite(args.angles).all()):
        p.error("collection requires positive batch size and finite angles")
    actor = LandmarkArm(args.parent, BUTTONS, np.ones(len(BUTTONS), bool), "cpu")
    actor.set_task(args.goal)
    if args.refine:
        source = read(args.refine, args.parent_sha256, args.goal)
        if args.duration != source.duration[0]:
            p.error("initial intervention duration differs from prior trials")
        trials = list(refine(source))
    else:
        angles = sorted(set(args.angles) - {0})
        trials = [
            (a, b, args.duration if np.isfinite(b) else 0)
            for a, b in product([0, *angles], [np.nan, *sorted([0, *angles])])
        ]
    args.out.mkdir(parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    for j, i in enumerate(range(0, len(trials), args.batch)):
        collect(
            args.out / str(j), actor, args.seed + j, trials[i : i + args.batch], args.duration, args.length, args.gpus
        )


if __name__ == "__main__":
    main()
