"""Find controls that unlock sustained influence over the screen during unguided practice."""

import argparse
import json
from math import isqrt
from pathlib import Path

import numpy as np
import torch

from couch import adapter
from couch.adapter.base import CELLS, STICK
from couch.brain.onset import Onset
from scripts.learn_onset import response_windows
from scripts.option_trials import change_point


@torch.no_grad()
def influence(model, rgb):
    width = model.width
    x = response_windows(rgb, width, next(model.parameters()).device)
    logits = model(x.flatten(0, 2)).reshape(*x.shape[:3], width)
    evidence = logits.softmax(-1).diagonal(dim1=-2, dim2=-1).mean(-1) - 1/width
    area = x[:, :, 0].expm1() / (rgb.shape[2] * rgb.shape[3])
    prior, active = area.chunk(2, dim=2)
    extent = (active-prior).mean((-1, -2))
    return (evidence.clamp_min(0) * extent.clamp_min(0)).cpu().numpy()


def discover(scores):
    if min(scores.shape) < 2:
        raise ValueError("need multiple games and multiple commands per game")
    horizon = isqrt(scores.shape[1])
    moving = np.lib.stride_tricks.sliding_window_view(scores, horizon, axis=1).mean(-1)
    peaks = np.sort(moving.max(1))
    split = change_point(peaks[:, None])
    cut = peaks[split-1:split+1].mean()
    times, bodies = np.nonzero(moving.T > cut)
    if not len(times) or times[0] == 0:
        raise ValueError("no preceding sequence for a distinct increase in control")
    return int(bodies[0]), int(times[0]), horizon, float(cut)


def trials(game, out, seed, gpus, names, plans, stride):
    out.mkdir()
    batch = len(plans)
    seeds = [seed]*batch
    np.savez(out/"requests.npz", pads=plans, seeds=seeds, buttons=names)
    rgb = None
    for start in range(0, batch, 64):
        sl = slice(start, start+64)
        stream = game.matched_play(out/f"sims{start}", seeds[sl], gpus, names, plans[sl])
        for t, x in zip(range(plans.shape[1]), stream, strict=True):
            small = x[:, ::stride, ::stride]
            if rgb is None:
                rgb = np.lib.format.open_memmap(out/"rgb.npy", mode="w+", dtype=np.uint8,
                                               shape=(plans.shape[1], batch, *small.shape[1:]))
            rgb[t, sl] = small
    rgb.flush()
    return rgb


def isolate(original, start, horizon, cycle, seed, evaluate, info):
    """Find prerequisites backwards, holding the final motor experiment constant."""
    rng = np.random.default_rng(seed)
    experiment = np.zeros((horizon, cycle, original.shape[1]), dtype=np.uint8)
    experiment[:, :, 0] = STICK["center"]
    experiment[:, cycle//2:, 0] = rng.choice(np.delete(np.arange(CELLS), STICK["center"]), horizon)[:, None]
    sequence = np.concatenate([original, experiment.reshape(-1, original.shape[1])])
    keep = []
    stop = start
    while True:
        enabled = np.arange(start)[None, :] < np.arange(stop+1)[:, None]
        enabled[:, keep] = True
        plans = np.repeat(sequence[None], len(enabled), 0)
        plans[:, :start*cycle].reshape(len(plans), start, cycle, -1)[~enabled] = original[0]
        scores = evaluate(f"prefix{len(keep)}", plans)
        if not keep:
            if scores[-1] <= scores[0]:
                raise ValueError("the later controls do not improve on rest")
            info["cut"] = float((scores[0]+scores[-1])/2)
        successful = np.flatnonzero(scores >= info["cut"])
        if not len(successful):
            raise ValueError("the retained sequence stopped working")
        if not successful[0]:
            break
        stop = int(successful[0])-1
        keep.append(stop)
    return sequence, np.array(sorted(keep), dtype=int)


def run(args):
    game = adapter.game(args.game)
    state = torch.load(args.onset, map_location="cpu", weights_only=True)
    width, stride = state["width"], state["stride"]
    cycle = 4*width
    model = Onset(width)
    model.load_state_dict(state["weights"])
    model.to(args.device).eval()
    meta = json.loads((args.practice/"config.json").read_text())
    pads = np.load(args.practice/"records.npz")["pads"]
    rgb = np.load(args.practice/"rgb.npy", mmap_mode="r")
    scores = influence(model, rgb)
    body, start, horizon, cut = discover(scores)
    seeds = meta.get("seeds")
    if seeds is None:
        seeds = game.trial_seeds(meta["seed"], len(pads)).tolist()
    seed = int(seeds[body])
    names = meta["buttons"]
    path = args.out
    path.mkdir(parents=True, exist_ok=False)
    np.save(path/"influence.npy", scores)
    original = pads[body, :(start+horizon)*cycle]
    neutral = original[0]
    info = dict(vars(args), body=body, start=start, horizon=horizon, cycle=cycle, cut=cut, seed=seed)

    def evaluate(key, plans):
        frames = trials(game, path/key, seed, args.gpus, names, plans, stride)
        results = influence(model, frames[start*cycle:]).mean(1)
        info[key] = results.tolist()
        (path/"config.json").write_text(json.dumps(info, indent=2, default=str)+"\n")
        print(key, results.round(4), flush=True)
        return results

    if args.motion_probe:
        start += horizon
        info.update(start=start, discovery_cut=cut)
        original, necessary = isolate(original, start, horizon, cycle, meta["seed"], evaluate, info)
        cut = info["cut"]
    else:
        interventions = np.repeat(original[None], start+1, 0)
        for j in range(start):
            interventions[j, j*cycle:(j+1)*cycle] = neutral
        effects = evaluate("omit", interventions)
        necessary = np.flatnonzero(effects[:-1] < cut)
        if effects[-1] < cut:
            raise ValueError("the original sequence did not reproduce")
    if not len(necessary):
        raise ValueError("no individually decisive pulse on replay")
    # Check that removing everything else still works and repeat each ablation.
    sparse = np.repeat(original[None], len(necessary)+1, 0)
    sparse[:, :start*cycle] = neutral
    for j, pulse in enumerate(necessary):
        sl = slice(pulse*cycle, (pulse+1)*cycle)
        sparse[:, sl] = original[sl]
        sparse[j, sl] = neutral
    info["necessary"] = necessary.tolist()
    effects = evaluate("sparse", sparse)
    if effects[-1] < cut or (effects[:-1] >= cut).any():
        raise ValueError("individual effects did not compose")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", required=True)
    p.add_argument("--onset", type=Path, required=True)
    p.add_argument("--practice", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--motion-probe", action=argparse.BooleanOptionalAction, default=True,
                   help="verify stick control with fresh button-free probes")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    run(p.parse_args())
