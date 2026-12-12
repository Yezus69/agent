"""Frozen SM64 power-on evaluation on matched seeds with a single real-time clock."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from couch.adapter.sm64 import body_seed
from couch.adapter.sm64_rt import RtFleet
from couch.adapter.sm64_senses import BUTTONS, copy_initial_save
from scripts.gate import allowed_buttons, load_arm


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def run(args):
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    b, ticks = args.bodies, args.ticks
    goals = args.goal or [None]
    names = [label if i == 0 else f"{label}_{i}" for i in range(len(goals)) for label in ("trained", "start")]
    models = [args.trained, args.start] * len(goals)
    n = len(names) * b
    save = {}
    if getattr(args, "initial_save", None) is not None:
        save = copy_initial_save(args.initial_save, root / "sims", n)
    if args.buttons is None:
        keep = allowed_buttons("sm64", BUTTONS, "yaml", [])
    else:
        keep = np.isin(BUTTONS, args.buttons)
    arms = []
    warm = np.zeros((b, 240, 320, 3), np.uint8)
    for group, (name, ckpt) in enumerate(zip(names, models, strict=True)):
        d = root / name
        (d / "telem").mkdir(parents=True)
        (d / "sims").mkdir()
        for i in range(b):
            (d / "sims" / f"sim{i}").symlink_to(Path("../../sims") / f"sim{i + b * group}")
        arm, source = load_arm(args.arm, str(ckpt), BUTTONS, keep, args.device, args.seed)
        if goals[group // 2] is not None:
            arm.set_task(goals[group // 2])
        arm.reset(b)
        if hasattr(arm, "warm"):
            for _ in range(4):
                arm.warm(warm)
        arm.reset(b)
        arms.append(arm)
        write(d / "config.json", dict(
            arm=args.arm, seed=args.seed, envs=b, ticks=ticks, rt=True, frozen=True,
            starting_saves=[save.get("initial_save_sha256")] * b, **save,
            source=source, source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            ckpt=str(ckpt), ckpt_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
            seeds=[body_seed(args.seed, i, False) for i in range(b)], buttons=BUTTONS, mask=keep.tolist(),
            goal=getattr(arm, "goal_text", None), offset=getattr(arm, "offset", None),
            gpus=args.gpus, device=args.device, video_start=group * b, live_history=False,
        ))
    # Fault in the recording buffer before the real-time clock starts. Write it after play.
    video = np.empty((ticks, n, 240, 320, 3), dtype=np.uint8)
    video.fill(0)
    pads = np.zeros((ticks, n, 1 + len(BUTTONS)), np.uint8)
    submitted = np.empty_like(pads)
    latency = np.empty((ticks, n), np.float32)
    late = np.empty((ticks, n), bool)
    first = np.zeros((ticks, n), bool)
    wall = np.empty(ticks, np.float64)
    observed = np.empty_like(wall)
    inferred = np.empty_like(wall)
    cohort = [slice(i, i + b) for i in range(0, n, b)]
    env = RtFleet(n, root / "sims", args.seed, gpus=tuple(map(int, args.gpus.split(","))),
                  prefix=None, buttons=BUTTONS, align_frames=True, seed_ids=list(range(b)) * len(names),
                  live_history=False)
    telemetry = []
    gc.collect()
    collecting = gc.isenabled()
    gc.disable()
    try:
        frames = env.initial_frames()
        t0 = time.perf_counter()
        for t in range(ticks):
            observed[t] = time.perf_counter() - t0
            first[t] = env.dones()
            for sl, arm in zip(cohort, arms, strict=True):
                pads[t, sl] = arm.act(frames[sl], first[t, sl])
            inferred[t] = time.perf_counter() - t0
            pads[t, :, 1:] *= keep
            env.send(pads[t])
            wall[t] = time.perf_counter() - t0
            latency[t] = env.latency_ms()
            late[t] = env.late_actions()
            prior = submitted[t - 1] if t else np.array([12] + [0] * len(BUTTONS))
            submitted[t] = np.where(late[t, :, None], prior, pads[t])
            telemetry.append(env.telem().copy())
            video[t] = frames
            if t % 100 == 0 or t == ticks - 1:
                print(f"t={t} wall={wall[t]:.3f}s late={late[:t+1].sum()}", flush=True)
                playing = np.concatenate([frames[sl] for sl in cohort[::2]])
                rows = np.array_split(playing, len(goals) * (4 if b % 4 == 0 else 1))
                preview = np.vstack([np.hstack(row) for row in rows])
                Image.fromarray(preview[::2, ::2]).save(root / f"t{t:05d}.jpg", quality=86)
            frames = env.recv()
            for sl, arm in zip(cohort, arms, strict=True):
                if hasattr(arm, "observe"):
                    arm.observe(env.executed_actions()[sl])
        elapsed = time.perf_counter() - t0
        stats = env.deadline_stats()
    finally:
        if collecting:
            gc.enable()
        env.close()
        for arm in arms:
            if hasattr(arm, "close"):
                arm.close()
    write(root / "fleet.json", stats)
    np.savez(root / "timing.npz", observed=observed, inferred=inferred, sent=wall)
    for name, sl in zip(names, cohort, strict=True):
        d = root / name
        data = np.stack(telemetry)[:, sl]
        pos = np.stack([data[k] for k in "xyz"], axis=-1)
        np.savez_compressed(d / "telem/t00000000.npz", level=data["level"], action=data["action"],
                            pos=pos, stars=data["stars"])
        np.savez_compressed(d / "tape.npz", tel=data, intended=pads[:, sl], first=first[:, sl], lat=latency[:, sl],
                            submitted=submitted[:, sl], late=late[:, sl], wall=wall)
        ms = latency[:, sl]
        pct = {f"p{p}": round(float(np.nanpercentile(ms, p)), 3) for p in (50, 95, 99)}
        rt = dict(clock=stats["clock"], tick_hz=stats["tick_hz"], decisions=int(np.isfinite(ms).sum()),
                  controller_intervals=stats["controller_intervals"] // len(names),
                  late_decisions=int(late[:, sl].sum()))
        meta = dict(ticks=ticks, wall_seconds=elapsed, frame_to_pad_ms=pct, rt=rt, restarts=int(first[1:, sl].sum()))
        write(d / "meta.json", meta)
        print(name, meta)
    np.save(root / "frames.npy", video)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True)
    p.add_argument("--trained", type=Path, required=True)
    p.add_argument("--start", type=Path, required=True)
    p.add_argument("--goal", action="append", help="repeat to evaluate each checkpoint on multiple tasks")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--initial-save", type=Path, help="earned SM64 save file to copy before power-on")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--bodies", type=int, required=True)
    p.add_argument("--ticks", type=int, required=True)
    p.add_argument("--gpus", default="0,1,2")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--buttons", nargs="+", choices=BUTTONS, help="available controls, defaults to the adapter config")
    opts = p.parse_args()
    torch.manual_seed(opts.seed)
    run(opts)
