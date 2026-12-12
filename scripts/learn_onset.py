"""Calibrate a movement reflex by playing random pulses from new games."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from couch import adapter
from couch.adapter.base import CELLS, STICK
from couch.brain.onset import Onset, change


def babble(n, count, width, buttons, seed):
    rng = np.random.default_rng(seed)
    push = np.zeros((n, count, 1 + len(buttons)), dtype=np.uint8)
    push[:, :, 0] = rng.choice(np.delete(np.arange(CELLS), STICK["center"]), (n, count))
    button = rng.integers(len(buttons), size=(n, count))
    kind = rng.choice(3, (n, count))
    push[kind == 0, 0] = STICK["center"]
    i, j = np.where(kind != 2)
    push[i, j, 1 + button[i, j]] = 1
    rest = np.zeros_like(push)
    rest[:, :, 0] = STICK["center"]
    return np.repeat(np.stack([rest, push], 2), 2*width, axis=2).reshape(n, -1, push.shape[-1])


def collect(args, path, seed, count):
    game = adapter.game(args.game)
    keys = args.buttons or game.BUTTONS
    pads = babble(args.bodies, count, args.width, keys, seed)
    cols = [0, *(1 + game.BUTTONS.index(k) for k in keys)]
    path.mkdir(parents=True, exist_ok=False)
    meta = dict(game=args.game, buttons=keys, seed=seed, bodies=args.bodies, steps=pads.shape[1])
    (path/"config.json").write_text(json.dumps(meta, indent=2)+"\n")
    np.savez(path/"records.npz", pads=pads)
    env = game.fleet(args.bodies, path/"sims", seed, gpus=tuple(args.gpus), shards=1)
    try:
        batch = env.initial_frames()
        sample = np.s_[:, ::args.stride, ::args.stride]
        frames = np.lib.format.open_memmap(path/"rgb.npy", mode="w+", dtype=np.uint8,
                                           shape=(pads.shape[1], *batch[sample].shape))
        full = np.zeros((args.bodies, len(game.BUTTONS)+1), dtype=np.uint8)
        for t, request in enumerate(pads.transpose(1, 0, 2)):
            if t and env.dones().any():
                raise RuntimeError("unexpected restart during practice")
            frames[t] = batch[sample]
            full[:, cols] = request
            batch = env.step(full)
        frames.flush()
    finally:
        env.close()


def response_windows(rgb, width, device):
    cycle = 4*width
    if len(rgb) % cycle:
        raise ValueError("incomplete practice recording")
    batches = []
    for start in range(0, len(rgb), 4*cycle):
        raw = torch.as_tensor(rgb[start:start+4*cycle].copy(), device=device).transpose(0, 1)
        clip = raw.reshape(rgb.shape[1], -1, cycle, *rgb.shape[2:])
        batches.append(change(clip[:, :, :-1], clip[:, :, 1:]))
    traces = torch.cat(batches, dim=1)
    # Each crop ends after at least one genuine movement request. The same
    # physical transition teaches all possible positions in the window.
    return torch.stack([traces[:, :, width-j:3*width-j] for j in range(width)], 2)


def examples(path, width, device):
    rgb = np.load(path/"rgb.npy", mmap_mode="r")
    pads = np.load(path/"records.npz")["pads"]
    if rgb.shape[:2] != pads.shape[1::-1]:
        raise ValueError("unaligned requests and observations")
    actions = pads.reshape(len(pads), -1, 2, 2*width, pads.shape[-1])
    if (actions != actions[:, :, :, :1]).any() or actions[:, :, 0, :, 1:].any():
        raise ValueError("expected alternating rests and sustained commands")
    if (actions[:, :, 0, :, 0] != STICK["center"]).any():
        raise ValueError("non-neutral stick in rest")
    keep = actions[:, :, 1, 0, 0] != STICK["center"]
    x = response_windows(rgb, width, device)[torch.as_tensor(keep, device=device)]
    return x.flatten(0, 1), torch.arange(width, device=device).repeat(len(x))


@torch.no_grad()
def calibrate(logits, labels):
    confidence, pred = logits.softmax(1).max(1)
    order = confidence.argsort(descending=True)
    clean = labels == 0
    # Score one needed correction and the other possible starts staying clean.
    keep = 1 - (clean & (pred != 0))[order].float().cumsum(0) / clean.sum()
    recover = (~clean & (pred == labels))[order].float().cumsum(0) / (~clean).sum()
    score = keep**(logits.size(1)-1) * recover
    unique = torch.ones_like(clean)
    unique[:-1] = confidence[order][:-1] != confidence[order][1:]
    best = score.masked_fill(~unique, -1).argmax()
    if score[best] <= 0:
        raise ValueError("no usable onset evidence in calibration games")
    return dict(cut=float(confidence[order[best]]), clean=float(keep[best]), recover=float(recover[best]))


def fit(args, train, valid):
    x, y = examples(train, args.width, args.device)
    v, labels = examples(valid, args.width, args.device)
    torch.manual_seed(args.seed)
    model = Onset(args.width).to(args.device)
    opt = torch.optim.AdamW(model.parameters())
    best = float("inf")
    for epoch in range(args.epochs):
        for ix in torch.randperm(len(x), device=args.device).split(args.batch):
            loss = cross_entropy(model(x[ix]), y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = float(cross_entropy(model(v), labels))
            if val < best:
                weights = copy.deepcopy(model.state_dict())
                best, selected = val, epoch+1
    model.load_state_dict(weights)
    report = calibrate(model(v), labels)
    state = dict(weights=model.cpu().state_dict(), width=args.width, cut=report["cut"], stride=args.stride)
    report.update(epoch=selected, train=len(x)//args.width, validation=len(v)//args.width)
    return state, report


def run(args):
    if args.width < 2 or min(args.epochs, args.batch, args.stride) < 1:
        raise ValueError("need a nonempty practice window and optimization budget")
    if args.seed == args.validation_seed and not args.practice:
        raise ValueError("use different practice and calibration seeds")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.practice:
        train, valid = args.practice
    else:
        train, valid = args.out/"train", args.out/"validation"
        collect(args, train, args.seed, args.pulses)
        collect(args, valid, args.validation_seed, args.validation_pulses)
    state, report = fit(args, train, valid)
    torch.save(state, args.out/"onset.pt")
    (args.out/"config.json").write_text(json.dumps(vars(args) | report, default=str, indent=2)+"\n")
    print(report, flush=True)
    if args.parent:
        base = torch.load(args.parent, map_location="cpu", weights_only=True)
        torch.save(base | {"onset": state}, args.out/"latest.pt")


def practice_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--game", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--practice", type=Path, nargs=2, metavar=("TRAIN", "VALIDATION"))
    p.add_argument("--buttons", nargs="+")
    p.add_argument("--bodies", type=int, default=32)
    p.add_argument("--pulses", type=int, default=450)
    p.add_argument("--validation-pulses", type=int, default=150)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--validation-seed", type=int, required=True)
    p.add_argument("--width", type=int, default=5)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


if __name__ == "__main__":
    parser = practice_parser(__doc__)
    parser.add_argument("--parent", type=Path, help="attach the learned reflex after fitting")
    run(parser.parse_args())
