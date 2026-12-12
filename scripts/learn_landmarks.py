"""Ground visible tasks, experiment with approaches, and fit local visual policies."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import one_hot

from couch import adapter
from couch.adapter.base import CELLS, STICK, stick_dir
from couch.brain.landmark import features
from couch.brain.pulses import PulseArm
from couch.configs import load
from scripts.landmark_teacher import Teacher, response


def directions():
    return np.array([i for i in range(CELLS) if stick_dir(i)[2] == 2])


def collect(args, folder, seed, plans):
    game = adapter.game(args.game)
    n = plans.shape[1]
    arm = PulseArm(args.opener, game.BUTTONS, [True]*len(game.BUTTONS), "cpu")
    arm.reset(n)
    folder.mkdir()
    np.save(folder/"plans.npy", plans)
    env = game.fleet(n, folder/"sims", seed, gpus=tuple(args.gpus), shards=1)
    seen = np.zeros((n, arm.policy.recognize.out_features), bool)
    start = np.full(n, -1)
    requests = []
    try:
        frames = env.initial_frames()
        sy, sx = (pixels//bins for pixels, bins in zip(frames.shape[1:3], arm.size, strict=True))
        rgb = np.lib.format.open_memmap(folder/"rgb.npy", mode="w+", dtype=np.uint8,
                                        shape=(len(plans), *frames.shape))
        for tick in range(args.budget):
            if tick and env.dones().any():
                raise RuntimeError("unexpected restart during approach")
            pad = arm.act(frames, np.full(n, tick == 0))
            issue = (arm.left == arm.span).numpy()
            if issue.any():
                with torch.inference_mode():
                    scores = arm.policy(torch.as_tensor(frames[issue, ::sy, ::sx]))[0]
                seen[np.flatnonzero(issue), scores.argmax(1).numpy()] = True
            start[(start < 0) & seen.all(1) & (arm.left.numpy() == 0)] = tick
            active = (start >= 0) & (tick-start < len(plans))
            ix = tick-start[active], np.flatnonzero(active)
            rgb[ix] = frames[active]
            pad[active] = plans[ix]
            requests.append(pad.copy())
            frames = env.step(pad)
            if (start >= 0).all() and tick-start.max() >= len(plans)-1:
                break
        else:
            raise RuntimeError("opening did not reach all conditions within the budget")
        rgb.flush()
    finally:
        env.close()
        np.savez(folder/"inputs.npz", pads=requests, buttons=game.BUTTONS)
        meta = dict(seed=seed, starts=start.tolist(), steps=len(requests), bodies=n)
        (folder/"config.json").write_text(json.dumps(meta, indent=2)+"\n")
    return rgb


def relative(points, geometry):
    """Unproject image points, expressing displacement in apparent avatar heights."""
    depth, cameras = geometry["depth"], geometry["K"]
    pixels = points * [depth.shape[3], depth.shape[2]]
    ix = np.rint(np.nan_to_num(pixels)).astype(int).clip(0, [depth.shape[3]-1, depth.shape[2]-1])
    i, j = np.indices(depth.shape[:2])
    z = depth[i[..., None], j[..., None], ix[..., 1], ix[..., 0]]
    focal = np.diagonal(cameras, axis1=-2, axis2=-1)[..., :2]
    uv = (pixels-cameras[:, :, None, :2, 2]) / focal[:, :, None]
    xyz = np.concatenate([uv, np.ones_like(uv[..., :1])], axis=-1) * z[..., None]
    unit = np.linalg.norm(uv[:, :, 1]-uv[:, :, 0], axis=-1)*z[:, :, 0]
    unit[unit <= 0] = np.nan
    return (xyz[:, :, 2:]-xyz[:, :, :1]) / unit[:, :, None, None]


def approach(displacement, rays):
    # A later sighting alone can be an offscreen hallucination. Also ask whether
    # the original ray pointed at the object before any movement.
    bearing = np.nanmedian(displacement[:, 0], axis=0)[[0, -1]]
    length = np.linalg.norm(displacement, axis=-1)
    if not np.isfinite(bearing).all() or not np.linalg.norm(bearing):
        raise ValueError("missing initial bearing")
    penalty = 1 - rays @ (bearing / np.linalg.norm(bearing))
    # Compare progress within each trajectory. The scale of the reconstruction
    # need not agree between independent camera windows.
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = length / length[:, :1]
    if not np.isfinite(distance[:, 1:]).any():
        raise ValueError("no grounded approach for this task")
    # Choose a sustained approach first, then the closest observed point on it.
    curve = np.where(np.isfinite(distance), distance, 1)
    cumulative = curve.cumsum(1) / np.arange(1, curve.shape[1]+1)
    cost = cumulative + penalty[:, None]
    cost[~np.isfinite(distance)] = np.inf
    i, end = np.unravel_index(cost.argmin(), cost.shape)
    if not end:
        raise ValueError("no predicted progress on any approach")
    j = np.nanargmin(distance[i, :end+1])
    return int(i), int(j), penalty.argsort()


def idle(steps, count, buttons):
    plans = np.zeros((steps, count, 1+len(buttons)), dtype=np.uint8)
    plans[:, :, 0] = STICK["center"]
    return plans


def propose(displacement, span, buttons, button):
    sticks = directions()
    rays = np.array([stick_dir(s)[:2] for s in sticks])
    i, j, order = approach(displacement, rays)
    half = span//2
    duration = j*half

    def trial(prefix, heading, length, coast, horizon):
        x = idle(horizon, 1, buttons)[:, 0]
        onset = span + len(prefix)
        x[span:onset, 0] = prefix
        x[onset:onset+length, 0] = heading
        contact = onset+length
        if coast:
            contact += span
        else:
            x[contact:contact+span, 0] = heading
        if button:
            x[contact:contact+span, 1+buttons.index(button)] = 1
        return x

    # Try the interaction while moving and after releasing the stick.
    if button:
        trials = [trial([], sticks[i], t, coast, duration+5*span)
                  for t in range(max(1, duration-span), duration+span+1) for coast in [True, False]]
        yield "reach", np.stack(trials, axis=1)
    # Reobserve after a short movement. Explore neighboring directions from
    # several different initial viewpoints, including paths that require a turn.
    trials = []
    for k in order[:3]:
        offset = displacement[k, 1, [0, -1]]
        if not np.isfinite(offset).all():
            continue
        for choice in (-rays@offset).argsort()[:3]:
            for count in [duration-2*half, duration-half, duration]:
                if count > 0:
                    for coast in ([True, False] if button else [False]):
                        trials.append(trial([sticks[k]]*half, sticks[choice], count, coast, duration+6*span))
    if trials:
        yield "fan", np.stack(trials, axis=1)


def verified(folder, i):
    try:
        return all(response(folder/phase/str(i)).get("achieved") is True for phase in ("effects", "confirm"))
    except (FileNotFoundError, ValueError, AttributeError, KeyError, IndexError):
        return False


def corroborated(goal, reflections):
    """Require an overlapping object of the same proposed kind after reflection."""
    x1, y1, x2, y2 = goal["box"]
    for other in reflections:
        if goal["task"].strip().casefold() != other["task"].strip().casefold():
            continue
        left, top, right, bottom = other["box"]
        if max(x1, 1000-right) < min(x2, 1000-left) and max(y1, top) < min(y2, bottom):
            return True
    return False


def encode(frames, pad, start, stride):
    x = features(frames[start-1:], stride)
    y = torch.tensor(pad[start:]).long()
    actions = torch.cat([one_hot(y[:, 0], CELLS), 2*y[:, 1:]-1], 1).float()
    return torch.cat([x[1:], x[:-1]], 1), actions


def fit(examples, span, stride):
    # Give the most representative successful movement priority on a shared view.
    n = min(len(pads) for _, pads in examples)
    choices = np.stack([pads[:n] for _, pads in examples])
    medoid = int((choices[:, None] != choices[None]).any(-1).sum((1, 2)).argmin())
    order = [medoid] + [i for i in range(len(examples)) if i != medoid]
    used, states, controls = set(), [], []
    for i in order:
        frames, pad = examples[i]
        initial = pad[span].tobytes()
        if initial in used:
            continue
        used.add(initial)
        x, y = encode(frames, pad, span, stride)
        states.append(x)
        controls.append(y)
    x = torch.cat(states)
    return dict(projection=2*x.T, bias=-x.square().sum(1), readout=torch.cat(controls), blind=controls[0])


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    source = args.practice or args.out
    game = adapter.game(args.game)
    teacher = Teacher(args.url, args.model, args.workers)
    ck = torch.load(args.opener, map_location="cpu", weights_only=True)
    span = ck["access"]["span"]
    columns = [0, *(1+game.BUTTONS.index(b) for b in ck["buttons"])]
    radial = source/"radial"
    ticks = list(range(span, 6*span+1, span//2))
    seeds = iter(np.random.default_rng(args.seed).integers(2**31, size=32).tolist())
    if not args.practice:
        sticks = directions()
        bank = idle(7*span+1, len(sticks), game.BUTTONS)
        bank[span:-span-1, :, 0] = sticks
        frames = collect(args, radial, next(seeds), bank)
        teacher.propose(source, load(args.game)["brief"], frames[span, 0])
    proposals = response(source/"q0")["goals"]
    reflections = response(source/"q1")["goals"]
    tasks = [t["task"] for t in proposals]
    if len(set(tasks)) != len(tasks):
        raise ValueError("duplicate task names")
    mechanics = response(source/"mechanics")["targets"]
    if not args.practice:
        teacher.ground(radial, tasks, ticks)
        subprocess.run([args.geometry_python, "-m", "scripts.lift_views", "--source", args.vggt,
                        "--weights", args.weights, "--episode", radial, "--ticks", *map(str, ticks)], check=True)
    points = np.load(radial/"points.npy")
    geo = relative(points, np.load(radial/"geometry.npz"))
    flat = (points[:, :, 2:] - points[:, :, :1])*[1, -1]
    rays = np.array([stick_dir(s)[:2] for s in directions()])
    report = dict(vars(args), tasks={})
    heads = {}
    for k, (task, hypothesis) in enumerate(zip(tasks, mechanics, strict=True)):
        xyz = geo[:, :, k]
        info = dict(attempts={})
        report["tasks"][task] = info
        if not corroborated(proposals[k], reflections):
            info["rejected"] = "inconsistent mirrored observation"
            continue
        if hypothesis["button"] and hypothesis["button"] not in ck["buttons"]:
            info["rejected"] = "unsupported button"
            continue
        try:
            info["spatial"] = approach(xyz, rays)[:2]
        except ValueError as error:
            info["rejected"] = str(error)
            continue
        try:
            info["planar"] = approach(flat[:, :, k], rays)[:2]
        except ValueError:
            info["planar"] = None
        examples = []
        for family, plans in propose(xyz, span, game.BUTTONS, hypothesis["button"]):
            folder = source/(f"reach{k}" if family == "reach" else f"fan{k}_1")
            if args.practice:
                if not np.array_equal(plans, np.load(folder/"plans.npy")):
                    raise ValueError(f"unreproducible proposals in {folder}")
            else:
                collect(args, folder, next(seeds), plans)
                teacher.judge(folder, task, hypothesis["effect"])
            wins = [i for i in range(plans.shape[1]) if verified(folder, i)]
            info["attempts"][family] = dict(total=plans.shape[1], wins=wins)
            views = np.load(folder/"rgb.npy", mmap_mode="r")
            examples.extend((views[:, i], plans[:, i][:, columns]) for i in wins)
        if examples:
            heads[task] = fit(examples, span, args.stride)
        print(task, info, flush=True)
    (args.out/"config.json").write_text(json.dumps(report, default=str, indent=2)+"\n")
    if not heads:
        raise ValueError("no verified interactions")
    torch.save(ck | dict(goals=heads, stride=args.stride), args.out/"latest.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", required=True)
    p.add_argument("--opener", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--practice", type=Path, help="reuse an existing practice archive without model calls")
    p.add_argument("--url", default="http://127.0.0.1:18795")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--geometry-python", default=sys.executable)
    p.add_argument("--vggt", default=str(Path.home()/"ext2/VGGT-SLAM/third_party/vggt"))
    p.add_argument("--weights", default=str(Path.home()/"models/vggt_slam/torch/hub/checkpoints/model.pt"))
    p.add_argument("--gpus", type=int, nargs="+", default=[0])
    p.add_argument("--budget", type=int, default=1800)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--seed", type=int, required=True)
    run(p.parse_args())
