"""Frozen blank-file SM64 comparison using independently paced native games."""

import argparse
import fcntl
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from couch.adapter.base import CELLS
from couch.adapter.sm64 import body_seed
from couch.adapter.sm64_rt import RtFleet
from couch.adapter.sm64_senses import ACTION_MASK, BUTTONS
from couch.brain.consequences import Observer, Player
from scripts.effect_practice import EXPLORE, REQUESTS, WINDOW, Challenge, digest, make_conditions
from scripts.learn_consequences import BASIS, SPAN


def assignments(arrangement, standard):
    n = arrangement + standard
    rng = np.random.default_rng(491067)
    layout = np.tile(np.arange(len(BUTTONS) + 1), (n, 1))
    keys = 1 + np.flatnonzero(ACTION_MASK)
    seen = set(map(tuple, make_conditions(16)[0])) | {tuple(layout[0])}
    for row in layout[:arrangement]:
        while tuple(row) in seen:
            row[keys] = rng.permutation(keys)
        seen.add(tuple(row))
    first = rng.integers(2, size=(n, REQUESTS // 2))
    goals = np.stack([first, 1 - first], -1).reshape(n, REQUESTS)
    return layout, goals


def exam(folder, allocation):
    spec = json.loads(allocation.read_text())
    if spec["study"] != "blank-effect-rt-20261220":
        raise ValueError("disjoint evaluation seed reservation required")
    groups = [spec["groups"][k] for k in ("unknown", "standard")]
    ids = [i for g in groups for i in g["ids"]]
    raw = [v for g in groups for v in g["raw"]]
    if len(set(raw)) != len(ids) or raw != [body_seed(0, i, False) % 65536 for i in ids]:
        raise ValueError("overlapping starts or incorrect IDs")
    n = len(ids)
    root = folder / "paced"
    root.mkdir()
    previous = json.loads((folder / "comparison.lock.json").read_text())
    if any(digest(Path(k)) != h for k, h in previous.items()):
        raise ValueError("changed primary experiment")
    files = [
        Path(__file__),
        allocation,
        folder / "paced.md",
        Path("binaries/sm64.us.strict"),
        Path("couch/adapter/sm64_rt.py"),
    ]
    (root / "lock.json").write_text(json.dumps({**previous, **{str(k): digest(k) for k in files}}, indent=2))
    torch.set_num_threads(1)
    model = torch.load(folder / "brain.pt", weights_only=True, map_location="cpu")
    net = Observer(len(model["goals"]))
    net.load_state_dict(model["observer"])
    layout, goals = assignments(*(len(g["ids"]) for g in groups))
    actors = []
    for name in ("adaptive", "no_memory"):
        player = Player(
            net,
            model["effects"].numpy(),
            BASIS,
            np.arange(CELLS, len(BASIS[0])),
            43722,
            SPAN,
            remember=name == "adaptive",
        )
        task = Challenge(player, name, layout, goals)
        task.reset(n)
        blank = np.zeros((n, 240, 320, 3), np.uint8)
        for _ in range(32):
            task.act(blank)
        task.reset(n)
        actors.append(task)

    slots = 2 * n
    horizon = EXPLORE + WINDOW * REQUESTS
    video = np.empty((horizon, slots, 240, 320, 3), np.uint8)
    video.fill(0)
    pads = np.zeros((horizon, slots, len(BUTTONS) + 1), np.uint8)
    capture = np.zeros((horizon, slots), np.int64)
    sequences = np.zeros_like(capture)
    latency = np.zeros(capture.shape, float)
    late = np.zeros(capture.shape, bool)
    fleet = RtFleet(
        slots,
        root / "sims",
        0,
        gpus=(0, 1, 2),
        buttons=BUTTONS,
        seed_ids=ids * 2,
        prefix=None,
        align_frames=True,
        live_history=False,
    )
    gc.collect()
    gc.disable()
    done = 0
    try:
        frames = fleet.initial_frames()
        begin = time.perf_counter()
        for t in range(horizon):
            if not fleet.live().all() or (t > 0 and fleet.dones().any()):
                raise RuntimeError("interrupted body")
            capture[t] = fleet.frame_times_ns()
            for arm, actor in enumerate(actors):
                sl = slice(arm * n, (arm + 1) * n)
                pads[t, sl] = actor.act(frames[sl])
            fleet.send(pads[t])
            latency[t] = fleet.latency_ms()
            sequences[t] = fleet.submitted_sequences()
            late[t] = fleet.late_actions()
            video[t] = frames
            done += 1
            frames = fleet.recv()
            if done % 300 == 0:
                print(done, "decisions per body", int(late[:done].sum()), "late", flush=True)
        wall = time.perf_counter() - begin
        stats = fleet.deadline_stats()
        native = {
            k: v.tolist()
            for k, v in fleet.stats().items()
            if k in ("missed_actions", "missed_deadlines", "dropped_frames")
        }
        info = dict(
            starts=slots,
            wall_seconds=wall,
            completed=done,
            layout_groups=[len(g["ids"]) for g in groups],
            deadline=stats,
            native=native,
            frame_to_pad_ms=np.percentile(latency, [50, 95, 99, 100]).tolist(),
        )
        (root / "timing.json").write_text(json.dumps(info, indent=2))
    finally:
        gc.enable()
        fleet.close()
        np.savez(
            root / "tape.npz",
            pads=pads[:done],
            capture=capture[:done],
            sequences=sequences[:done],
            latency=latency[:done],
            late=late[:done],
            layout=layout,
            goals=goals,
            ids=ids,
            commands=np.concatenate([np.asarray(a.commands[:done], dtype=np.uint8) for a in actors], axis=1),
        )
        np.save(root / "rgb.npy", video[:done])
    print(stats, info["frame_to_pad_ms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("reservation", type=Path)
    opts = parser.parse_args()
    with Path("runs/lab/autonomy/lease").open() as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        exam(opts.root, opts.reservation)
