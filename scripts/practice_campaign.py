"""Learn the applicability of prior own-play motions on private, continuing game files."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from couch import adapter
from couch.adapter.base import STICK
from scripts.fit_options import read_trials
from scripts.recollect import actions


def repertoire(paths):
    names, motions = None, []
    for path in paths:
        with np.load(path) as z:
            ranked = "returns" in z.files and z["pads"].ndim == 3
        if ranked:
            _, buttons, bank, _, returns = read_trials(path)
            seq = bank[returns.mean(0).argmax()]
        else:
            buttons, seq = actions(path, 0)
        if names is None:
            names = buttons
        if set(names) != set(buttons):
            raise ValueError("incompatible controllers")
        motions.append(seq[:, [0, *(buttons.index(b)+1 for b in names)]])
    short = min(map(len, motions))
    prefix = np.stack([p[:short] for p in motions])
    options = np.flatnonzero((prefix != prefix[:1]).any(axis=(0, 2)))
    if not len(options):
        raise ValueError("no distinct actions")
    return names, motions, int(options[0])


def play(args, game, read, rng, posterior, paths, start, iteration):
    n = args.bodies
    names, motions, conflict = paths
    pad = np.zeros((len(motions), max(map(len, motions)), len(game.BUTTONS)+1), dtype=np.uint8)
    pad[:, :, 0] = STICK["center"]
    cols = [0, *(game.BUTTONS.index(b)+1 for b in names)]
    for dst, p in zip(pad, motions, strict=True):
        dst[:len(p), cols] = p
    folder = args.out/f"boot{iteration}"
    folder.mkdir()
    clips, digits, times, screens = [], [], [], []
    probes = []
    for p in motions:
        k = int(np.sqrt(len(p)))
        probes.append(np.unique(np.r_[np.linspace(0, len(p)-1, k, dtype=int), np.arange(len(p)-k, len(p))]))
    sample = set(np.concatenate(probes))
    env = game.fleet(n, args.out/"live", start, shards=min(n, len(args.gpus)), gpus=tuple(args.gpus))
    try:
        frames = env.initial_frames()
        ids = np.zeros(n, dtype=int)
        for t in range(pad.shape[1]):
            if t > 1 and env.dones().any():
                raise RuntimeError("unexpected restart during an attempt")
            if t <= conflict:
                clips.append(frames[:, ::3, ::4].copy())
            if t == conflict:
                clips = np.stack(clips, axis=1)
                keys = [hashlib.sha256(x).digest() for x in clips]
                for j, key in enumerate(keys):
                    success, miss = posterior.setdefault(key, np.ones((2, len(pad))))
                    ids[j] = rng.beta(success, miss).argmax()
            if t in sample:
                times.append(t)
                digits.append(read(frames))
                screens.append(frames[:, ::3, ::4].copy())
            frames = env.step(pad[ids, t])
    finally:
        env.close()
    digits = np.array(digits)
    scores = np.full(n, np.nan)
    for i, p in enumerate(motions):
        locations = np.searchsorted(times, probes[i])
        for j in np.flatnonzero(ids == i):
            obs = digits[locations, j]
            k = int(np.sqrt(len(p)))
            early, late = obs[:k//2], obs[-k:]
            if np.isfinite(early).any() and np.isfinite(late).any():
                y = int(np.nanmedian(late) > np.nanmedian(early))
                scores[j] = y
                posterior[keys[j]][1-y, i] += 1
        mask = (ids == i) & np.isfinite(scores)
        if mask.any():
            np.savez_compressed(folder/f"motion{i}.npz", pads=p, buttons=names, clips=clips[mask], returns=scores[mask])
    np.savez_compressed(folder/"observed.npz", ids=ids, values=digits, times=times, scores=scores, seed=start)
    shots = np.stack(screens)
    width = min(8, *(len(ts) for ts in probes))
    end = np.vstack([np.hstack(shots[np.searchsorted(times, probes[i][-width:]), j]) for j, i in enumerate(ids)])
    Image.fromarray(end).save(folder/"outcomes.png")
    print(iteration, "attempts", np.bincount(ids, minlength=len(pad)), "visible gains", np.nansum(scores), flush=True)


def run(args):
    if min(args.bodies, args.rounds) <= 0:
        raise ValueError("need positive numbers of bodies and rounds")
    game = adapter.game(args.game)
    read = game.objective_reader(args.device)
    paths = repertoire(args.experience)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"config.json").write_text(json.dumps(vars(args), default=str, indent=2)+"\n")
    rng = np.random.default_rng(args.seed)
    posterior = {}
    for i in range(args.rounds):
        play(args, game, read, rng, posterior, paths, int(rng.integers(2**31)), i)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experience", type=Path, nargs="+", help="own action files or previously scored trial banks")
    p.add_argument("--game", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bodies", type=int, required=True)
    p.add_argument("--rounds", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    p.add_argument("--device", default="cpu")
    run(p.parse_args())
