"""Discover a local action change by replaying a recurrent failure from fresh power-ons."""

import argparse
import json
from collections import Counter
from contextlib import closing
from math import isqrt
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from couch import adapter
from scripts.learn_repair import prior_motions
from scripts.option_trials import change_point


def landmarks(errors, returns, actions, start, length):
    """Find a shared view, then a later view that ranks successful continuations highly."""
    wins = returns > 0
    if not wins.any() or wins.all():
        raise ValueError("both wins and losses are required")
    different = np.flatnonzero((actions != actions[:1]).any((0, 2)))
    if not len(different):
        raise ValueError("no distinct actions")
    last = different[-1]
    candidates = []
    for t in range(0, len(errors)-length, length):
        if start+t <= last:
            continue
        distance = errors[t:t+length].mean(0)
        pick = distance.argmin(1)
        correct = wins[np.arange(len(wins)), pick].sum()
        candidates.append((correct, distance[wins].max(), t))
    if len(candidates) < 2:
        raise ValueError("insufficient observations after the last intervention")
    peak = max(range(len(candidates)), key=lambda j: candidates[j][0])
    if not peak:
        raise ValueError("no preceding alignment window")
    _, bound, early = min(candidates[:peak], key=lambda v: v[1])
    late = candidates[peak][2]
    return start+early, start+late, bound


def failure_group(errors, bound):
    """Return failures in the most frequent pixel-error bin, most representative first."""
    misses = np.flatnonzero(errors > bound)
    if not len(misses):
        raise ValueError("no failed matches")
    bins = errors[misses].round().astype(int)
    key = Counter(bins.tolist()).most_common(1)[0][0]
    ids = misses[bins == key]
    return ids[np.abs(errors[ids]-np.median(errors[ids])).argsort()]


def variations(pads, before):
    """Move an input transition one decision earlier or later without shifting future actions."""
    edges = np.flatnonzero((pads[1:before+1] != pads[:before]).any(1))+1
    if not len(edges):
        raise ValueError("no preceding action transitions")
    candidates = []
    for edge in edges[-isqrt(len(edges)):][::-1]:
        for t, neighbor in ((edge-1, edge), (edge, edge-1)):
            seq = pads.copy()
            seq[t] = pads[neighbor]
            candidates.append(seq)
    return np.stack(candidates)


def discover(actions, rewards, errors, seeds, index, history, roll):
    """roll takes full pad sequences, seeds and a horizon. It returns time x trial image errors."""
    horizon = actions.shape[1]
    start = horizon-len(errors)
    early, late, bound = landmarks(errors, rewards, actions, start, history)
    dist = errors[early-start:early-start+history, :, index].mean(0)
    group = failure_group(dist, bound)
    seed = seeds[group[0]]
    original = actions[index]
    choices = variations(original, early)
    stop = min(horizon, late+3*history)
    probes = roll(choices, np.repeat(seed, len(choices)), stop)
    score = probes[-history:].mean(0)
    prior = errors[stop-start-history:stop-start, group[0], index].mean()
    if score.min() >= prior:
        raise ValueError("no candidate improved the short continuation")
    first = choices[score.argmin()]
    cohort = np.repeat(first[None], len(group), axis=0)
    tested = roll(cohort, seeds[group], horizon)
    best = np.log1p(tested[late:]).mean(0).argmin()
    failure = late + change_point(tested[late:, best:best+1])
    proposals = variations(first, failure)
    outcomes = roll(proposals, np.repeat(seeds[group[best]], len(proposals)), horizon)
    loss = np.log1p(outcomes[failure:]).mean(0)
    plan = proposals[loss.argmin()] if loss.min() < np.log1p(tested[failure:, best]).mean() else first
    info = dict(early=int(early), late=int(late), group=group.tolist(), failure=int(failure),
                changed=np.flatnonzero((original != plan).any(1)).tolist())
    return plan, info


class Trials:
    def __init__(self, args, buttons, length):
        self.args = args
        self.buttons = buttons
        self.reference = np.load(args.reference, mmap_mode="r")
        self.game = adapter.game(args.game)
        self.iteration = 0
        if len(self.reference) != length:
            raise ValueError("the prior success and the candidate motions must share a horizon")

    def play(self, motions, seeds, stop, capture):
        folder = self.args.out/f"batch{self.iteration}"
        self.iteration += 1
        folder.mkdir()
        meta = {}
        if self.args.initial_save:
            meta = self.game.copy_initial_save(self.args.initial_save, folder/"sims", len(seeds))
        stream = self.game.matched_play(folder/"sims", seeds, self.args.gpus, self.buttons, motions[:, :stop])
        errors = np.empty((stop, len(seeds)), dtype=np.float32)
        clips, pictures = [], []
        review = np.linspace(max(0, stop-self.args.terminal), stop-1, 6, dtype=int)
        with closing(stream):
            for t, frames in enumerate(stream):
                delta = frames[:, ::6, ::8].astype(np.float32) - self.reference[t, ::6, ::8]
                errors[t] = np.abs(delta).mean((1, 2, 3))
                if t in capture:
                    clips.append(frames[:, ::3, ::4].copy())
                if t in review:
                    pictures.append(frames[:, ::3, ::4].copy())
        if t+1 != stop:
            raise RuntimeError("incomplete rollout")
        np.savez_compressed(folder/"trial.npz", seeds=seeds, pads=motions, errors=errors, **meta)
        Image.fromarray(np.vstack([np.hstack(row) for row in zip(*pictures, strict=True)])).save(folder/"end.png")
        return errors, np.stack(clips, 1) if clips else None

    def run(self, motions, seeds, stop, capture=()):
        results = []
        for i in range(0, len(motions), self.args.batch):
            sl = slice(i, i+self.args.batch)
            results.append(self.play(motions[sl], seeds[sl], stop, capture))
        errors = np.concatenate([row[0] for row in results], axis=1)
        if not capture:
            return errors
        return errors, np.concatenate([row[1] for row in results])


def main(args):
    ck = torch.load(args.parent, map_location="cpu", weights_only=True)
    with np.load(args.archive) as z:
        names, rewards, seeds = z["buttons"].tolist(), z["returns"], z["seeds"]
        history, errors = int(z["history"]), z["errors"]
        actions = z["pads"][:, :, [0, *(1+names.index(b) for b in ck["buttons"])]]
    k, length, _ = actions.shape
    if rewards.shape != (len(seeds), k) or errors.shape[1:] != rewards.shape or len(errors) > length:
        raise ValueError("expected time x starts x actions screen errors, aligned to the end of each episode")
    if min(args.terminal, args.batch, history) < 1 or args.terminal > len(errors):
        raise ValueError("invalid history, horizon or batch size")
    won = rewards > 0
    if not won.any() or won.all():
        raise ValueError("need positive and negative outcomes")
    terminal = errors[-args.terminal:].mean(0)
    gap = np.array([terminal[won].max(), terminal[~won].min()])
    if gap[0] >= gap[1]:
        raise ValueError("the terminal images do not separate the recorded outcomes")
    base = prior_motions(ck, length)
    matches = (base[:, None] == actions).all((2, 3)).any(0)
    if matches.sum() != 1:
        raise ValueError("expected exactly one parent behavior in the archive")
    index = int(matches.argmax())
    args.out.mkdir(parents=True, exist_ok=False)
    trials = Trials(args, ck["buttons"], length)
    candidate, info = discover(actions, rewards, errors, seeds, index, history, trials.run)
    bank = np.stack([actions[index], candidate])
    first = info["changed"][0]
    if first+1 < history:
        raise ValueError("not enough evidence before this choice")
    d, views = trials.run(np.tile(bank, (len(seeds), 1, 1)), np.repeat(seeds, 2), length,
                          range(first+1-history, first+1))
    if not np.array_equal(views[::2], views[1::2]):
        raise ValueError("unmatched observations before the two actions")
    distance = d[-args.terminal:].mean(0).reshape(-1, 2)
    info.update(vars(args), gap=gap.tolist(), index=index)
    (args.out/"config.json").write_text(json.dumps(info, default=str, indent=2)+"\n")
    np.savez_compressed(args.out/"trials.npz", buttons=ck["buttons"], pads=bank, goal=ck["goal"], group=seeds,
                        clips=views[::2], distances=distance, returns=distance < gap.mean())
    print("Inspect the recorded terminal images on both sides of the distance gap", gap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--game", required=True)
    parser.add_argument("--initial-save", type=Path)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0])
    parser.add_argument("--terminal", type=int, default=64)
    parser.add_argument("--batch", type=int, default=48)
    main(parser.parse_args())
