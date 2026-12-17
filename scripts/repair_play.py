"""Randomized, matched training interventions on an earned file."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from couch.adapter.base import CELLS
from couch.adapter.fleet import SAVE, Fleet
from couch.adapter.sm64 import BUTTONS as NATIVE
from couch.adapter.sm64_senses import ACTION_MASK, BUTTONS, copy_initial_save
from couch.brain.reconsider import ReconsiderArm

ORIGIN = Path("runs/lab/explain/20261217")
PARENT = ORIGIN / "early.pt"
GOAL = "Earn new objectives"


def interventions(path, ticks):
    width = 1 + len(BUTTONS)
    if path is None:
        return 0, None, np.empty((1, 0, width), np.uint8)
    with np.load(path) as data:
        start, source, pads = int(data["start"]), int(data["source"]), data["pads"]
    if pads.ndim != 3 or pads.shape[2] != width or pads.dtype != np.uint8 or len(pads) not in (1, 7):
        raise ValueError("expected one or seven uint8 pad windows")
    if not 0 <= start < start + pads.shape[1] <= ticks or source < 0:
        raise ValueError("invalid window or program")
    if np.any(pads[:, :, 0] >= CELLS) or np.any(pads[:, :, 1:] > ACTION_MASK):
        raise ValueError("invalid control")
    return start, source, pads


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs=4, required=True)
    p.add_argument("--shuffle", type=int, required=True)
    p.add_argument("--ticks", type=int, default=3600)
    p.add_argument("--edits", type=Path)
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    out, ticks = args.out, args.ticks
    if not 0 < ticks <= 3600 or min(args.seeds) < 0 or max(args.seeds) >= 2**32:
        p.error("expected 1–3600 ticks and unsigned 32-bit seeds")
    if len({s % 65536 for s in args.seeds}) != len(args.seeds):
        p.error("effective seeds must be distinct")
    begin = time.time()
    torch.set_num_threads(1)
    start, source, edits = interventions(args.edits, ticks)
    seeds = np.tile(args.seeds, len(edits))
    n = len(seeds)
    order = np.random.default_rng(args.shuffle).permutation(n)
    families = order // len(args.seeds)
    actor = ReconsiderArm(PARENT, BUTTONS, ACTION_MASK, "cpu")
    actor.set_task(GOAL)
    actor.reset(n)
    out.mkdir(parents=True)
    sims = out / "sims"
    initial = copy_initial_save(ORIGIN / "execute/sims/sim0" / SAVE, sims, n)
    inputs = [PARENT, Path("couch/configs/sm64.yaml"), Path(__file__)]
    if args.edits:
        inputs.append(args.edits)
    config = dict(
        **vars(args),
        **initial,
        buttons=BUTTONS,
        goal=GOAL,
        sim_to_row=order.tolist(),
        sim_seeds=seeds[order].tolist(),
        start=start,
        source=source,
        sha256={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs},
    )
    (out / "starts.json").write_text(json.dumps(config, default=str, indent=2) + "\n")
    video = np.lib.format.open_memmap(out / "rgb.npy", mode="w+", dtype=np.uint8, shape=(n, ticks, 240, 320, 3))
    parent = np.zeros((n, ticks, 1 + len(BUTTONS)), np.uint8)
    plans = np.zeros_like(parent)
    selected = np.full((n, ticks), -1, int)
    native = np.zeros((n, 1 + len(NATIVE)), int)
    cols = [1 + NATIVE.index(b) for b in BUTTONS]
    done = 0
    launch = time.time()
    fleet = Fleet(n, sims, None, gpus=args.gpus, legacy_boot=False, seeds=seeds[order])
    try:
        rgb = fleet.recv()
        for t in range(ticks):
            video[order, t] = rgb
            pad = actor.act(rgb, np.full(n, t == 0))
            selected[order, t] = actor.selected
            parent[order, t] = pad
            if start <= t < start + edits.shape[1]:
                use = actor.selected == source
                pad[use] = edits[families[use], t - start]
            plans[order, t] = pad
            native[:, 0] = pad[:, 0]
            native[:, cols] = pad[:, 1:] * 2
            rgb = fleet.step(native)
            done += 1
            if done % 500 == 0:
                print(out, done, flush=True)
    finally:
        fleet.close()
        elapsed = time.time() - launch
        video.flush()
        np.savez(out / "actions.npz", plans=plans, parent=parent, selected=selected, start=0, step=1, completed=done)
        cost = dict(
            launched=n,
            completed_ticks=done,
            simulated_body_hours=n * done / 36000,
            launch_unix=launch,
            fleet_seconds=elapsed,
            gpu_hours=elapsed * len(set(args.gpus[:n])) / 3600,
            local_calls=0,
            paid_calls=0,
            dollars=0,
        )
        (out / "costs.json").write_text(json.dumps(cost, indent=2) + "\n")
    actor.reset(n)
    for t in range(ticks):
        pad = actor.act(video[order, t], np.full(n, t == 0))
        if not np.array_equal(pad, parent[order, t]) or not np.array_equal(actor.selected, selected[order, t]):
            raise ValueError(f"parent replay mismatch at tick {t}")
    audit = dict(
        replayed_pads=n * ticks,
        changed_ticks=(plans != parent).any(-1).sum(1).tolist(),
        elapsed_seconds=time.time() - begin,
    )
    (out / "replay.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(cost, audit, flush=True)


if __name__ == "__main__":
    main()
