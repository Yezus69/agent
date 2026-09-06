"""Record a babble stream through the agent's own pixel pipeline, with sealed telemetry beside it.

The recording is the raw material of the OFFLINE steering benchmark (scripts/probe_steering.py): every
row holds what the agent would have in its replay (frozen eye feature, thumbnail, the action executed from
that frame, the atlas node, event flags) plus what only the owner's probe may read (level, x/y/z, death).
Nothing in the agent reads this file; it exists so a pilot variant can be trained and judged in minutes
instead of by a live run's arrival count.

Usage: python scripts/record_stream.py --out runs/agent/rec1 --envs 8 --minutes 12
Layout: row = step * N + inst (the replay ring's order), arrays in <out>/stream.npz.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from agent.atlas import Atlas  # noqa: E402
from agent.babble import Babble  # noqa: E402
from agent.events import EventDetector  # noqa: E402
from agent.life import LifeConfig, thumbs_of  # noqa: E402
from agent.replay import FLAG_CUT  # noqa: E402


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    import torch
    from agent.run import training_device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = training_device()
    if args.mock:
        from agent.mock_env import MockFleet
        fleet = MockFleet(args.envs, out, seed=args.seed, log=log)
        from tests.test_life_mock import PixelEyes  # type: ignore
        eyes = PixelEyes()
    else:
        from agent.place import PlaceEmbedder
        from agent.sm64_env import Sm64Fleet
        fleet = Sm64Fleet(args.envs, out / "fleet", seed=args.seed, log=log).start()
        eyes = PlaceEmbedder(device=device)
    N = fleet.n
    space = fleet.spec.actions
    D = int(eyes.dim)
    cfg = LifeConfig()
    atlas = Atlas(D, device, threshold=cfg.atlas_threshold)
    atlas.NEW_MARGIN, atlas.NEW, atlas.TEMP, atlas.VIEW_MIN_CENT = (cfg.atlas_new_margin, cfg.atlas_new_prior,
                                                                   cfg.atlas_temp, cfg.atlas_view_min_cent)
    trackers = [atlas.new_tracker() for _ in range(N)]
    events = EventDetector(N)
    rng = np.random.default_rng(args.seed)
    babble = Babble(N, rng, space)
    max_steps = int(args.minutes * 60 * 25)          # generous: the loop runs at ~10-20 fleet steps/s
    R = max_steps * N
    feat = np.zeros((R, D), dtype=np.float16)
    thumb = np.zeros((R, 45, 80, 3), dtype=np.uint8)
    H, W = fleet.policy_hw
    gray = np.zeros((R, H, W), dtype=np.uint8)           # full policy-resolution grey frames (odometry probes)
    action = np.zeros((R, space.n_heads), dtype=np.int8)
    node = np.full(R, -1, dtype=np.int32)
    flags = np.zeros(R, dtype=np.uint8)
    pos = np.zeros((R, 3), dtype=np.float32)
    level = np.full(R, -1, dtype=np.int16)
    dead = np.zeros(R, dtype=bool)
    restarted = np.zeros(R, dtype=bool)
    axis = next((k for k, h in enumerate(space.heads) if h.kind == "axis"), 0)
    still = np.zeros(N, dtype=np.int64)
    res = fleet.observe()
    frames = res.frames
    feats = eyes(frames)
    events.update(frames)
    nodes, _, _ = atlas.observe_all(trackers, feats, frames, np.zeros(N, dtype=bool))
    fl = np.zeros(N, dtype=np.uint8)
    step = 0
    t0 = time.time()
    deadline = t0 + args.minutes * 60
    last_log = t0
    while time.time() < deadline and step < max_steps:
        acts = babble.draw()
        rows = slice(step * N, (step + 1) * N)
        feat[rows] = feats.astype(np.float16)
        thumb[rows] = thumbs_of(frames)
        gray[rows] = np.stack([cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) for f in frames])
        action[rows] = acts
        node[rows] = nodes
        flags[rows] = fl                                   # the transition INTO this frame
        ms = res.measures
        for i in range(N):
            m = ms[i]
            pos[step * N + i] = (m.get("x", 0.0), m.get("y", 0.0), m.get("z", 0.0))
            level[step * N + i] = int(m.get("level", -1))
            dead[step * N + i] = bool(m.get("dead", False))
        restarted[rows] = np.array(res.restarted, dtype=bool) if res.restarted else False
        res = fleet.step(acts)
        prev_feats = feats
        frames = res.frames
        feats = eyes(frames)
        feat_cos = (feats * prev_feats).sum(axis=1)
        fl, _ = events.update(frames, feat_cos)
        for i in range(N):
            if res.restarted[i]:
                fl[i] |= FLAG_CUT
                events.reset(i)
        still = np.where(acts[:, axis] == 0, still + 1, 0)
        nodes, _, _ = atlas.observe_all(trackers, feats, frames, (fl & FLAG_CUT) > 0, stationary=still >= 3)
        step += 1
        if time.time() - last_log > 30:
            last_log = time.time()
            el = last_log - t0
            log(f"record: {step} steps, {step * N / el:.0f} dec/s, atlas {atlas.n} nodes, cuts {int((flags[:step * N] & FLAG_CUT).sum())}")
    fleet.close()
    R = step * N
    np.savez(out / "stream.npz", feat=feat[:R], thumb=thumb[:R], gray=gray[:R], action=action[:R], node=node[:R], flags=flags[:R],
             pos=pos[:R], level=level[:R], dead=dead[:R], restarted=restarted[:R], n_inst=N, steps=step,
             head_sizes=np.array(space.sizes), axis_head=axis)
    atlas.path = out / "atlas"
    atlas.save()
    log(f"record: saved {R} rows ({step} steps x {N}) to {out / 'stream.npz'}; atlas {atlas.n} nodes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
