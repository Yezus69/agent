"""Propose changes to prior own play for trials from a new power-on."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from couch import adapter
from couch.adapter.base import STICK
from scripts.option_trials import change_point, collect
from scripts.recollect import actions


def alignment(current, old):
    """Vote for time shifts by improvement over matching at the original elapsed time."""
    def features(frames):
        return torch.from_numpy(frames[:, ::15, ::16].copy()).flatten(1).float()

    x, y = features(current), features(old)
    distances = torch.cdist(x, y, p=1).numpy() / x.shape[1]
    i = np.arange(len(x))
    j = distances.argmin(1)
    gain = np.log1p(distances[i, i.clip(max=len(y)-1)]) - np.log1p(distances[i, j])
    offsets, group = np.unique(j-i, return_inverse=True)
    votes = np.bincount(group, weights=gain)
    for k in votes.argsort()[::-1]:
        if votes[k] <= 0:
            break
        matched = np.flatnonzero(group == k)
        cut = matched[gain[matched].argmax()]
        yield int(cut), int(cut+offsets[k]), float(votes[k])


def transplant(sequence, bank):
    """Move alternatives only where their entire differing span is in an identical action context."""
    if bank.ndim != 3 or bank.shape[-1] != sequence.shape[-1]:
        raise ValueError("expected alternatives x time x controls")
    changed = np.flatnonzero((bank != bank[:1]).any(axis=(0, 2)))
    if not len(changed):
        raise ValueError("identical alternatives")
    left, right = changed[0], changed[-1]+1
    best = None
    for arm, example in enumerate(bank):
        for pos in np.flatnonzero((sequence == example[left]).all(1)):
            end = pos + right - left
            if not np.array_equal(sequence[pos:end], example[left:right]):
                continue
            a, b = left, right
            while a and pos+a-left > 0 and np.array_equal(sequence[pos+a-left-1], example[a-1]):
                a -= 1
            while b < len(example) and pos+b-left < len(sequence) and np.array_equal(sequence[pos+b-left], example[b]):
                b += 1
            match = (int(b-a), int(pos), arm)
            if best is None or match > best:
                best = match
    if best is None:
        raise ValueError("no shared segment covering the interventions")
    length, pos, arm = best
    result = np.repeat(sequence[None], len(bank), axis=0)
    result[:, pos:pos+right-left] = bank[:, left:right]
    result[[0, arm]] = result[[arm, 0]]
    return result, dict(shared=length, start=pos, original=arm)


def departures(p, q, x, y):
    """Find pauses preceding a visual disruption in an otherwise shared controller sequence."""
    n = min(len(p), len(q))
    changed = np.flatnonzero((p[-n:] != q[-n:]).any(1))
    if len(changed):
        n -= int(changed[-1]) + 1
    if n < 2:
        raise ValueError("no shared continuation")
    delta = x[-n:, ::12, ::16].astype(np.float32) - y[-n:, ::12, ::16]
    split = len(p) - n + change_point(abs(delta).mean((1, 2, 3))[:, None])
    idle = (p[:, 0] == STICK["center"]) & ~p[:, 1:].any(1)
    ends = np.flatnonzero(idle[:-1] & ~idle[1:]) + 1
    return split, ends[(ends >= len(p)-n) & (ends <= split)][::-1]


def retime(p, edge, delay):
    if delay < 0:
        if edge + delay < 0 or not (p[edge+delay:edge] == p[edge-1]).all():
            raise ValueError("cannot shorten a pause beyond its start")
        return np.concatenate([p[:edge+delay], p[edge:]])
    return np.concatenate([p[:edge], np.repeat(p[edge-1:edge], delay, axis=0), p[edge:]])


def search(args, names, p, q, x, y):
    split, edges = departures(p, q, x, y)
    if not len(edges) or not args.game or args.seed is None:
        raise ValueError("timing search needs a preceding pause, --game and --seed")
    game = adapter.game(args.game)
    scores = []
    trials = [(int(e), dt) for dt in range(args.wait+1) for e in edges[:args.pauses] if dt or e == edges[0]]
    for i, (edge, dt) in enumerate(trials):
        seq = retime(p, edge, dt)
        error, _ = collect(args, game, names, y, seq, i, ref_shift=len(q)-len(seq))
        scores.append(float(np.log1p(error[split+dt:]).mean()))
    edge, delay = trials[np.argmin(scores)]
    return retime(p, edge, delay), dict(split=split, edge=edge, delay=delay, trials=trials, scores=scores)


def main(args):
    if args.wait is not None and (args.bank or min(args.wait, args.starts, args.pauses, args.terminal) < 1):
        raise ValueError("use --memory with a positive timing budget")
    args.out.mkdir(parents=True, exist_ok=False)
    names, p = actions(args.episode/"actions.npz", 0)
    if args.bank:
        with np.load(args.bank) as z:
            buttons = z["buttons"].tolist()
            if set(names) != set(buttons):
                raise ValueError("incompatible controls")
            if z["pads"].ndim != 3 or z["pads"].shape[2] != 1+len(buttons):
                raise ValueError("expected alternatives x time x controls")
            alternatives = z["pads"][:, :, [0, *(buttons.index(b)+1 for b in names)]]
        result, meta = transplant(p, alternatives)
    else:
        buttons, q = actions(args.memory/"actions.npz", 0)
        if set(names) != set(buttons):
            raise ValueError("incompatible controls")
        q = q[:, [0, *(buttons.index(b)+1 for b in names)]]
        x, y = (np.load(d/"frames.npy", mmap_mode="r") for d in (args.episode, args.memory))
        if len(x) != len(p) or len(y) != len(q):
            raise ValueError("need one frame before each decision")
        if args.wait is not None:
            result, meta = search(args, names, p, q, x, y)
        else:
            for cut, resume, score in alignment(x, y):
                result = np.concatenate([p[:cut], q[resume:]])
                if not np.array_equal(result, p):
                    meta = dict(cut=cut, resume=resume, votes=score)
                    break
            else:
                raise ValueError("no improvement over aligned playback")
    (args.out/"config.json").write_text(json.dumps(vars(args) | meta, default=str, indent=2)+"\n")
    np.savez_compressed(args.out/"actions.npz", pads=result, buttons=names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--memory", type=Path, help="own earlier episode for a visual rejoin")
    source.add_argument("--bank", type=Path, help="own earlier trial bank for scripts.option_trials")
    parser.add_argument("--wait", type=int, help="search up to this many additional neutral decisions on fresh starts")
    parser.add_argument("--pauses", type=int, default=1)
    parser.add_argument("--starts", type=int, default=1)
    parser.add_argument("--game")
    parser.add_argument("--initial-save", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0])
    parser.add_argument("--terminal", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
