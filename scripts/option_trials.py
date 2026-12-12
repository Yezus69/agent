"""Compare timing changes to an own-play success on matched fresh game starts."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from couch import adapter
from couch.adapter.base import CELLS, STICK
from scripts.recollect import actions


def change_point(error):
    # Fit two segments to the error scale. A late scene cut can have the largest raw jump.
    y = np.log1p(np.median(error, axis=1))
    t = np.arange(1, len(y))
    gain = (np.cumsum(y)[:-1] - y.mean() * t) ** 2 / (t * (len(y)-t))
    return int(gain.argmax()) + 1


def edits(pads, error, budget, seed):
    """Locate a rise in visual error and vary the nearest button holds."""
    split = change_point(error)
    idle = (pads[:split, 0] == STICK["center"]) & ~pads[:split, 1:].any(1)
    rest = np.flatnonzero(idle)
    begin = int(rest[-1])+1 if len(rest) else 0
    runs = []
    for key in range(1, pads.shape[1]):
        edges = np.flatnonzero(np.diff(pads[:, key].astype(int), prepend=0, append=0))
        for start, end in edges.reshape(-1, 2):
            runs.append((start, end, key))
    nearby = [run for run in runs if begin <= run[0] <= split]
    if nearby:
        runs = nearby
    rng = np.random.default_rng(seed)
    bank = [pads]
    # Give each hold a chance before spending the remaining budget on larger changes.
    for amount in range(max((b-a for a, b, _ in runs), default=0) + 1):
        for start, end, key in rng.permutation(runs):
            if amount > end - start:
                continue
            for offset in (rng.permutation([-amount, amount]) if amount else [0]):
                if start + offset < 1 or end + offset > len(pads):
                    continue
                v = pads.copy()
                v[start:end, key] = 0
                if offset:
                    v[start+offset:end+offset, key] = 1
                if not any(np.array_equal(u, v) for u in bank):
                    bank.append(v)
                if len(bank) == budget:
                    return np.stack(bank)
    raise ValueError("not enough distinct button edits for this budget")


def collect(args, game, names, ref, seq, index, ref_shift=0):
    d = args.out / f"trial{index}"
    d.mkdir()
    meta = {}
    if args.initial_save:
        meta = game.copy_initial_save(args.initial_save, d/"sims", args.starts)
    (d/"config.json").write_text(json.dumps(vars(args) | meta, default=str, indent=2)+"\n")
    expanded = np.zeros((len(seq), 1+len(game.BUTTONS)), np.uint8)
    expanded[:, [0, *(1+game.BUTTONS.index(b) for b in names)]] = seq
    error = np.empty((len(seq), args.starts), np.float32)
    clips = []
    env = game.fleet(args.starts, d/"sims", args.seed, shards=1, gpus=tuple(args.gpus))
    try:
        frames = env.initial_frames()
        for t, pad in enumerate(expanded):
            if t > 1 and env.dones().any():
                raise RuntimeError("unexpected restart invalidates pairing")
            clips.append(frames[:, ::3, ::4].copy())
            diff = frames[:, ::6, ::8].astype(np.float32) - ref[max(0, t+ref_shift), ::6, ::8]
            error[t] = np.abs(diff).mean((1, 2, 3))
            frames = env.step(np.repeat(pad[None], args.starts, axis=0))
    finally:
        env.close()
    np.savez(d/"outcomes.npz", pads=seq, error=error)
    last = clips[-args.terminal::max(1, args.terminal//8)]
    Image.fromarray(np.vstack([np.hstack(row) for row in zip(*last, strict=True)])).save(d/"end.png")
    return error, clips


def run(args):
    game = adapter.game(args.game)
    ref = np.load(args.episode/"frames.npy", mmap_mode="r")
    names, original = actions(args.episode/"actions.npz", 0)
    with np.load(args.episode/"actions.npz") as z:
        goal = z["goal"].item()
    if len(original) != len(ref) or not 0 < args.terminal <= len(ref):
        raise ValueError("invalid reference length")
    if args.budget < 2 or args.starts < 2 or args.history < 1:
        raise ValueError("need two options, two starts, and a nonempty history")
    args.out.mkdir(parents=True, exist_ok=False)
    error, frames = collect(args, game, names, ref, original, 0)
    if args.library:
        with np.load(args.library) as lib:
            bank = lib["pads"]
            if names != lib["buttons"].tolist() or not np.array_equal(original, bank[0]):
                raise ValueError("incompatible candidate library")
    else:
        bank = edits(original, error, args.budget, args.seed)
    if bank.ndim != 3 or bank.shape[1:] != original.shape or bank.dtype != original.dtype:
        raise ValueError("each alternative must have the reference length, dtype and pad width")
    if (bank[:, :, 0] >= CELLS).any() or (bank[:, :, 1:] > 1).any():
        raise ValueError("invalid controller values in the candidate library")
    differences = np.flatnonzero((bank != original).any(axis=(0, 2)))
    if not len(differences):
        raise ValueError("the alternatives are identical")
    choice = differences[0]
    if choice+1 < args.history:
        raise ValueError("candidate prefix is shorter than the requested visual history")
    window = slice(choice+1-args.history, choice+1)
    clips = np.stack(frames[window], axis=1)
    del frames
    traces = [error]
    for index, seq in enumerate(bank[1:], 1):
        error, frames = collect(args, game, names, ref, seq, index)
        if not np.array_equal(clips, np.stack(frames[window], axis=1)):
            raise ValueError("pre-choice observations differ across matched experiments")
        del frames
        traces.append(error)
    errors = np.stack(traces, axis=2)
    distances = errors[-args.terminal:].mean(0)
    returns = -distances
    if args.binary:
        ordered = np.sort(distances.ravel())
        gap = np.diff(ordered).argmax()
        returns = distances < ordered[gap:gap+2].mean()
        print("check both sides of the split in end.png before treating it as success", ordered[gap:gap+2])
    extra = {"seeds": game.trial_seeds(args.seed, args.starts)} if hasattr(game, "trial_seeds") else {}
    np.savez_compressed(args.out/"trials.npz", clips=clips, pads=bank, buttons=names, goal=goal,
                        group=np.arange(args.starts), returns=returns, distances=distances,
                        history=args.history, errors=errors, **extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", required=True)
    p.add_argument("--episode", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--library", type=Path, help="optional previously generated intervention bank")
    p.add_argument("--initial-save", type=Path)
    p.add_argument("--starts", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--budget", type=int, default=10)
    p.add_argument("--history", type=int, default=13)
    p.add_argument("--terminal", type=int, default=64)
    p.add_argument("--binary", action="store_true", help="split terminal distances at the largest observed gap")
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    run(p.parse_args())
