"""Frozen SM64 power-on evaluation on matched seeds with a single real-time clock."""

import argparse
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from couch.adapter.base import RING, STICK
from couch.adapter.fleet import SAVE
from couch.adapter.sm64 import body_seed
from couch.adapter.sm64_rt import RtFleet
from couch.adapter.sm64_senses import BUTTONS, copy_initial_save
from scripts.gate import allowed_buttons, load_arm
from scripts.motion_challenge import MotionChallenge


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def run(args, live=None):
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    b, ticks = args.bodies, args.ticks
    goals = args.goal or [None]
    specs = [("trained", args.arm, args.trained), ("start", getattr(args, "start_arm", None) or args.arm, args.start)]
    sticky = getattr(args, "sticky_at", None)
    withheld = getattr(args, "withhold", None)
    if withheld is not None:
        if len(withheld) != b or min(withheld) < 0 or args.shuffle:
            raise ValueError("provide one nonnegative withholding duration per body, without shuffle")
        if sticky or getattr(args, "probe_ticks", 0):
            raise ValueError("withholding requires a separate comparison")
        withheld = np.asarray(withheld)
    probe_ticks = getattr(args, "probe_ticks", 0)
    if not 0 <= probe_ticks < ticks:
        raise ValueError("the movement probe must leave time for play")
    play_ticks = ticks-probe_ticks
    if sticky:
        if len(sticky) != len(goals) or min(sticky) < 0 or max(sticky) + args.sticky_max >= play_ticks:
            raise ValueError("provide one in-range disturbance onset per goal")
        if args.sticky_max < 1:
            raise ValueError("a disturbance requires a positive maximum duration")
        lags = np.arange(b) % (args.sticky_max + 1)
        if args.sticky_max >= b:
            lags = np.rint(np.linspace(0, args.sticky_max, b)).astype(int)
        np.random.default_rng(args.seed).shuffle(lags)
    control = getattr(args, "control_checkpoint", None)
    if getattr(args, "control_arm", None):
        specs.append(("control", args.control_arm, control or args.trained))
    elif control:
        raise ValueError("specify --control-arm for the additional control checkpoint")
    if getattr(args, "ablation_arm", None):
        specs.append(("ablation", args.ablation_arm, args.trained))
    if getattr(args, "cross_goals", False):
        if len(goals) < 2 or len(set(goals)) != len(goals):
            raise ValueError("crossing requires at least two distinct goals")
        specs.append(("crossed", args.arm, args.trained))
    if getattr(args, "shuffle", False):
        if b < 2:
            raise ValueError("shuffling requires at least two starts")
        specs.append(("shuffled", None, args.trained))
    names = [label if i == 0 else f"{label}_{i}" for i in range(len(goals)) for label, _, _ in specs]
    n = len(names) * b
    turns = getattr(args, "turn_degrees", None)
    duration = getattr(args, "turn_ticks", 0)
    delay = getattr(args, "move_delay_max", 0)
    challenge = None
    if turns or duration or delay:
        if sticky or probe_ticks or withheld is not None:
            raise ValueError("run motion challenges separately from fixed-time probes")
        challenge = MotionChallenge(args.seed, b, len(names), turns, duration, delay)
    ready = np.zeros((ticks, n), dtype=bool) if challenge else None
    sims = root / "sims" if live is None else live
    initial = getattr(args, "goal_save", None)
    if initial is None:
        initial = [getattr(args, "initial_save", None)] * len(goals)
    if len(initial) != len(goals):
        raise ValueError("provide one --goal-save per goal, using '-' for a blank file")
    if args.buttons is None:
        keep = allowed_buttons("sm64", BUTTONS, "yaml", [])
    else:
        keep = np.isin(BUTTONS, args.buttons)
    arms = []
    warm = np.zeros((b, 240, 320, 3), np.uint8)
    neutral = np.zeros((b, 1 + len(BUTTONS)), dtype=np.uint8)
    neutral[:, 0] = STICK["center"]
    if probe_ticks:
        probe = neutral.copy()
        probe[:, 0] = np.resize([i for _, i in RING], b)
        np.random.default_rng([args.seed, 1]).shuffle(probe)
    for group, name in enumerate(names):
        goal_id, which = divmod(group, len(specs))
        src = initial[goal_id]
        save = {} if src in (None, "-") else copy_initial_save(Path(src), sims, b, first=group * b)
        starts = [save.get("initial_save_sha256")] * b
        if live is not None:
            starts = [digest(live / f"sim{i}" / SAVE) for i in range(group*b, (group+1)*b)]
        _, spec, ckpt = specs[which]
        goal = goals[(goal_id+1) % len(goals)] if specs[which][0] == "crossed" else goals[goal_id]
        d = root / name
        (d / "telem").mkdir(parents=True)
        (d / "sims").mkdir()
        for i in range(b):
            (d / "sims" / f"sim{i}").symlink_to(Path("../../sims") / f"sim{i + b * group}")
        if spec is None:
            arm, source = None, __file__
        else:
            arm, source = load_arm(spec, str(ckpt), BUTTONS, keep, args.device, args.seed)
            if goal is not None:
                arm.set_task(goal)
            arm.reset(b)
            if hasattr(arm, "warm"):
                for _ in range(4):
                    arm.warm(warm)
            arm.reset(b)
            if challenge is not None and not hasattr(arm, "motion_ready"):
                raise ValueError(f"{spec} must expose a motion_ready mask for the motion challenge")
            if withheld is not None and not hasattr(arm, "start_tick"):
                raise ValueError(f"{spec} does not report continuation start ticks")
        arms.append(arm)
        write(d / "config.json", dict(
            arm=spec or "shifted_trained_pads", seed=args.seed, envs=b, ticks=ticks, rt=True, frozen=True,
            starting_saves=starts, **save,
            source=source, source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            ckpt=str(ckpt), ckpt_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
            seeds=[body_seed(args.seed, i, False) for i in range(b)], buttons=BUTTONS, mask=keep.tolist(),
            goal=goals[goal_id] or getattr(arm, "goal_text", None), assigned_goal=getattr(arm, "goal_text", goal),
            offset=getattr(arm, "offset", None),
            turn_degrees=challenge.angles[:b].tolist() if challenge else None, turn_ticks=duration,
            move_delays=challenge.delays[:b].tolist() if challenge else None,
            play_ticks=play_ticks, probe_sticks=probe[:, 0].tolist() if probe_ticks else None,
            gpus=args.gpus, device=args.device, video_start=group * b, live_history=False,
            sticky_at=sticky[goal_id] if sticky else None, sticky_ticks=lags.tolist() if sticky else None,
            withheld=withheld.tolist() if withheld is not None else None,
        ))
    # Fault in the recording buffer before the real-time clock starts. Write it after play.
    video = np.empty((ticks, n, 240, 320, 3), dtype=np.uint8)
    video.fill(0)
    pads = np.zeros((ticks, n, 1 + len(BUTTONS)), np.uint8)
    requested = np.empty_like(pads) if sticky or probe_ticks or challenge or withheld is not None else None
    submitted = np.empty_like(pads)
    latency = np.empty((ticks, n), np.float32)
    late = np.empty((ticks, n), bool)
    first = np.zeros((ticks, n), bool)
    wall = np.empty(ticks, np.float64)
    observed = np.empty_like(wall)
    inferred = np.empty_like(wall)
    cohort = [slice(i, i + b) for i in range(0, n, b)]
    previous = set(sims.glob("sim*/*.rt6")) if live is not None else set()
    env = RtFleet(n, sims, args.seed, gpus=tuple(map(int, args.gpus.split(","))),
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
            for j, (sl, arm) in enumerate(zip(cohort, arms, strict=True)):
                if arm is None:
                    source = cohort[j - j % len(specs)]
                    pads[t, sl] = np.roll(pads[t, source], 1, axis=0)
                    if challenge:
                        ready[t, sl] = np.roll(ready[t, source], 1)
                else:
                    pads[t, sl] = arm.act(frames[sl], first[t, sl])
                    if challenge:
                        ready[t, sl] = arm.motion_ready
            inferred[t] = time.perf_counter() - t0
            pads[t, :, 1:] *= keep
            if requested is not None:
                requested[t] = pads[t]
            if challenge:
                challenge.apply(t, pads[t], ready[t])
            elif withheld is not None:
                for sl, arm in zip(cohort, arms, strict=True):
                    affected = (arm.start_tick >= 0) & (t - arm.start_tick < withheld)
                    pads[t, sl][affected] = neutral[0]
            elif t >= play_ticks:
                for sl in cohort:
                    pads[t, sl] = probe
            elif sticky:
                for j, sl in enumerate(cohort):
                    age = t - sticky[j // len(specs)]
                    if 0 <= age < args.sticky_max:
                        previous_pad = submitted[t - 1, sl] if t else neutral
                        pads[t, sl][age < lags] = previous_pad[age < lags]
            env.send(pads[t])
            wall[t] = time.perf_counter() - t0
            latency[t] = env.latency_ms()
            late[t] = env.late_actions()
            prior = submitted[t - 1] if t else neutral[0]
            submitted[t] = np.where(late[t, :, None], prior, pads[t])
            telemetry.append(env.telem().copy())
            video[t] = frames
            if t % 100 == 0 or t == ticks - 1:
                print(f"t={t} wall={wall[t]:.3f}s late={late[:t+1].sum()}", flush=True)
                playing = np.concatenate([frames[sl] for sl in cohort[::len(specs)]])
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
    if live is not None:
        # Only the game writes the persistent files. These per-boot copies are evidence.
        for i in range(n):
            src = live / f"sim{i}"
            dst = root / "sims" / src.name
            dst.mkdir(parents=True)
            for f in [src / SAVE, *src.glob("*.rt6")]:
                if f.is_file() and f not in previous:
                    shutil.copyfile(f, dst / f.name)
    np.savez(root / "timing.npz", observed=observed, inferred=inferred, sent=wall)
    for name, sl, arm in zip(names, cohort, arms, strict=True):
        d = root / name
        if hasattr(arm, "start_tick"):
            np.save(d / "onset.npy", arm.start_tick)
        data = np.stack(telemetry)[:, sl]
        pos = np.stack([data[k] for k in "xyz"], axis=-1)
        np.savez_compressed(d / "telem/t00000000.npz", level=data["level"], action=data["action"],
                            pos=pos, stars=data["stars"])
        extra = {"requested": requested[:, sl]} if requested is not None else {}
        if challenge:
            extra.update(motion_ready=ready[:, sl], motion_onset=challenge.onset[sl],
                         rotated_ticks=challenge.count[sl])
        np.savez_compressed(d / "tape.npz", tel=data, intended=pads[:, sl], first=first[:, sl], lat=latency[:, sl],
                            submitted=submitted[:, sl], late=late[:, sl], wall=wall, **extra)
        ms = latency[:, sl]
        pct = {f"p{p}": round(float(np.nanpercentile(ms, p)), 3) for p in (50, 95, 99)}
        rt = dict(clock=stats["clock"], tick_hz=stats["tick_hz"], decisions=int(np.isfinite(ms).sum()),
                  controller_intervals=stats["controller_intervals"] // len(names),
                  late_decisions=int(late[:, sl].sum()))
        meta = dict(ticks=ticks, wall_seconds=elapsed, frame_to_pad_ms=pct, rt=rt, restarts=int(first[1:, sl].sum()))
        write(d / "meta.json", meta)
        print(name, meta)
    if getattr(args, "compress_frames", False):
        import zstandard as zstd

        with (root / "frames.npy.zst").open("xb") as file:
            with zstd.ZstdCompressor(level=1, threads=3, write_checksum=True).stream_writer(file) as stream:
                np.save(stream, video)
    else:
        np.save(root / "frames.npy", video)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def campaign(args):
    if args.initial_save or args.goal_save or len(args.goal or []) > 1:
        raise ValueError("a campaign begins blank with one unchanged objective")
    seeds = [args.seed, *args.continue_seed]
    ids = [body_seed(seed, i, False) % 65536 for seed in seeds for i in range(args.bodies)]
    if len(set(ids)) != len(ids):
        raise ValueError("overlapping effective seeds")
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    write(root / "campaign.json", dict(seeds=seeds, bodies=args.bodies, ticks=args.ticks, goal=args.goal))
    for i, seed in enumerate(seeds):
        boot = argparse.Namespace(**vars(args))
        boot.out = root / f"boot{i}"
        boot.seed = seed
        print(f"power-on {i+1}/{len(seeds)}", flush=True)
        run(boot, root / "live")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True)
    p.add_argument("--start-arm", help="optional separate implementation for the frozen baseline")
    p.add_argument("--control-arm", help="additional control, defaults to the trained weights")
    p.add_argument("--control-checkpoint", type=Path, help="separate weights for the additional control")
    p.add_argument("--ablation-arm", help="extra comparison using the trained weights on the same starts")
    p.add_argument("--shuffle", action="store_true", help="also send each trained pad to a different matched game")
    p.add_argument("--compress-frames", action="store_true", help="save lossless frames.npy.zst after play")
    p.add_argument("--cross-goals", action="store_true", help="rotate the tasks of a second copy of the trained arm")
    p.add_argument("--turn-degrees", type=float, nargs="+", help="balanced rotations of each requested stick direction")
    p.add_argument("--turn-ticks", type=int, default=0, help="length of rotation after movement begins")
    p.add_argument("--move-delay-max", type=int, default=0, help="force neutral after motion onset for 0 to N ticks")
    p.add_argument("--sticky-at", action="append", type=int,
                   help="repeat the previous pad at this tick, neutral at tick zero, once per goal")
    p.add_argument("--sticky-max", type=int, default=0, help="maximum disturbance in controller ticks")
    p.add_argument("--withhold", type=int, nargs="+", help="neutral ticks at each body's continuation onset")
    p.add_argument("--probe-ticks", type=int, default=0,
                   help="reserve the final ticks for an external matched stick probe after play")
    p.add_argument("--trained", type=Path, required=True)
    p.add_argument("--start", type=Path, required=True)
    p.add_argument("--goal", action="append", help="repeat to evaluate each checkpoint on multiple tasks")
    p.add_argument("--out", type=Path, required=True)
    saves = p.add_mutually_exclusive_group()
    saves.add_argument("--initial-save", type=Path, help="earned SM64 save file to copy before power-on")
    saves.add_argument("--goal-save", action="append", help="initial file per goal in order, or '-' to start blank")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--continue-seed", type=int, action="append", help="power on again with the same private game file")
    p.add_argument("--bodies", type=int, required=True)
    p.add_argument("--ticks", type=int, required=True)
    p.add_argument("--gpus", default="0,1,2")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--buttons", nargs="+", choices=BUTTONS, help="available controls, defaults to the adapter config")
    opts = p.parse_args()
    torch.manual_seed(opts.seed)
    if opts.continue_seed:
        campaign(opts)
    else:
        run(opts)
