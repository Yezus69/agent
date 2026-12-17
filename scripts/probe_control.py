"""Measure whether an intervention restores the effect of subsequent independent controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from couch.adapter.base import CELLS, STICK, stick_dir
from couch.adapter.fleet import Fleet
from couch.adapter.sm64 import BUTTONS as NATIVE
from couch.adapter.sm64_senses import ACTION_MASK, BUTTONS
from couch.brain.agency import fit_change, fit_response, interaction, visual_state
from couch.brain.landmark import LandmarkArm, decode


def rollout(path, actor, seed, pads):
    n = pads.shape[1]
    actor.reset(n)
    span = actor.span
    log = []
    cols = [NATIVE.index(b) + 1 for b in BUTTONS]
    full = np.zeros((n, 1 + len(NATIVE)), int)
    path.mkdir()
    env = Fleet(n, path / "sims", None, gpus=(0, 1, 2), legacy_boot=False, seeds=[seed] * n)
    try:
        rgb = env.recv()
        for tick in range(1500):
            a = actor.act(rgb, np.full(n, tick == 0))
            if (actor.age > span + len(actor.head["blind"])).all():
                break
            log.append(a)
            full[:, 0], full[:, cols] = a[:, 0], 2 * a[:, 1:]
            rgb = env.step(full)
        else:
            raise RuntimeError("parent never finished")
        if not np.all(rgb == rgb[:1]):
            raise RuntimeError("non-identical starting images")
        frames = [rgb]
        for a in pads:
            full[:, 0], full[:, cols] = a[:, 0], 2 * a[:, 1:]
            frames.append(env.step(full))
    finally:
        env.close()
    frames = np.stack(frames)
    return log, frames


def single(path, parent, actor, seed, button, device):
    pads = np.zeros((2 * actor.span, 1, 1 + len(BUTTONS)), np.uint8)
    pads[:, :, 0] = STICK["center"]
    pads[: actor.span, 0, 1 + BUTTONS.index(button)] = 1
    prefix, frames = rollout(path, actor, seed, pads)
    images = frames[:, 0, ::2, ::2]
    np.savez(path / "play.npz", prefix=prefix, pads=pads, frames=images, seed=seed, button=button)
    z = visual_state(images[[0, -1]], device)
    distance = torch.linalg.vector_norm(z - z[:1], dim=1).cpu()
    if not distance[1]:
        raise ValueError("no visible response to the selected action")
    state = torch.load(parent, weights_only=True, map_location="cpu")
    state["effect"] = (distance, 1 + state["buttons"].index(button))
    torch.save(state, path / "policy.pt")
    print(button, distance)


def experiment(path, actor, seed, count, buttons, probes, ladder=False):
    n = len(buttons) * len(probes)
    span = actor.span
    cutoff = 2 * span * (len(buttons) - 1) if ladder else 4 * span
    steps = cutoff + 2 * span
    t = np.arange(cutoff)
    pulse = ((t // span) if ladder else (t * (2 * count) // cutoff)) % 2 == 0
    pads = np.zeros((steps, n, 1 + len(BUTTONS)), np.uint8)
    pads[:, :, 0] = STICK["center"]
    for j, button in enumerate(buttons):
        if button:
            press = pulse & (t < 2 * span * j) if ladder else pulse
            pads[:cutoff, j :: len(buttons), BUTTONS.index(button) + 1] = press[:, None]
    pads[cutoff:, :, 0] = np.repeat(probes, len(buttons))
    log, frames = rollout(path, actor, seed, pads)
    shots = frames[::span, : len(buttons), ::2, ::2]
    Image.fromarray(np.vstack([np.hstack(row) for row in shots.swapaxes(0, 1)])).save(path / "view.jpg", quality=92)
    x = frames.reshape(len(frames), len(probes), len(buttons), *frames.shape[2:])
    if not np.all(x[: cutoff + 1] == x[: cutoff + 1, :1]):
        raise RuntimeError("probe groups diverged before the first probe")
    np.savez(
        path / "play.npz",
        prefix=log,
        pads=pads,
        frames=frames[:, :, ::2, ::2],
        seed=seed,
        buttons=buttons,
        probes=probes,
        cutoff=cutoff,
        count=count,
    )
    future = x[cutoff + 1 :, :, :, :: actor.stride, :: actor.stride].astype(np.float32) / 255
    response = interaction(future)
    delta = x[: cutoff + 1, 0, :, :: actor.stride, :: actor.stride].astype(np.float32) / 255
    difference = np.abs(delta - delta[:, :1]).mean((0, 2, 3, 4))
    return dict(
        steps=len(log) + steps, buttons=buttons, count=count, response=response.tolist(), change=difference.tolist()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--goal")
    p.add_argument("--seed", type=int)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--extend", type=Path, help="test repetitions of a previously discovered action")
    mode.add_argument("--once", action="store_true", help="learn from one press, without counterfactual trials")
    mode.add_argument("--pair", action="store_true", help="test the parent's most used action against inaction")
    mode.add_argument("--fit", type=Path, nargs="+", help="fit a shared visual policy on these repetition trials")
    mode.add_argument("--transfer", type=Path, help="learn the relative change after an effective action")
    p.add_argument("--adapt", type=Path, help="additional measured target trial for --transfer")
    p.add_argument("--device", default="cuda:2")
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a fresh output path")
    if args.adapt and not args.transfer:
        p.error("--adapt requires --transfer")
    if args.fit:
        fit_response(args.parent, args.fit, args.out)
        return
    if args.transfer:
        fit_change(args.parent, args.transfer, args.out, args.adapt, args.device)
        return
    if not args.goal or args.seed is None:
        p.error("collection needs --goal and --seed")
    actor = LandmarkArm(args.parent, BUTTONS, ACTION_MASK, "cpu")
    actor.set_task(args.goal)
    counts = decode(actor.head["blind"])[:, 1:].sum(0).tolist()
    active = dict(zip([BUTTONS[i - 1] for i in actor.cols[1:]], counts, strict=True))
    if args.once:
        single(args.out, args.parent, actor, args.seed, max(active, key=active.get), args.device)
        return
    rng = np.random.default_rng(args.seed)
    angles = np.asarray([i for i in range(CELLS) if stick_dir(i)[2] == 2])
    probe = int(rng.choice(angles))
    probes = [probe, max(angles.tolist(), key=lambda c: -np.dot(stick_dir(c)[:2], stick_dir(probe)[:2]))]
    args.out.mkdir(parents=True)
    manifest = dict(goal=args.goal, parent=str(args.parent), seed=args.seed, uses=active, probes=probes, experiments=[])
    if args.pair:
        buttons = ["", max(active, key=active.get)]
        row = experiment(args.out / "attempts", actor, args.seed, 1, buttons, probes, ladder=True)
        manifest.update(experiments=[row])
        (args.out / "search.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return
    if args.extend:
        prior = json.loads((args.extend / "search.json").read_text())
        if prior["goal"] != args.goal:
            raise ValueError("different goal")
        choices = []
        for row in prior["experiments"]:
            with np.load(args.extend / str(row["count"]) / "play.npz") as data:
                future = data["frames"][int(data["cutoff"]) + 1 :, :, ::4, ::4].astype(np.float32) / 255
                future = future.reshape(len(future), 2, -1, *future.shape[2:])
                scores = interaction(future)
                choices.extend(zip(scores, row["buttons"], strict=True))
        score, button = max(choices, key=lambda z: (z[0], active.get(z[1], 0)))
        if not button or score <= 0:
            raise ValueError("no responsive intervention")
        actions = [""] + [button] * (len(prior["experiments"]) - 1)
        row = experiment(args.out / "attempts", actor, args.seed, 1, actions, probes, ladder=True)
        manifest.update(experiments=[row], choice=int(np.argmax(row["response"])), source=str(args.extend))
        (args.out / "search.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(row)
        return
    order = sorted(active, key=lambda b: -active[b])
    count = 1
    while count <= 2 * actor.span:
        trial = experiment(args.out / str(count), actor, args.seed, count, ["", *order], probes)
        manifest["experiments"].append(trial)
        (args.out / "search.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(trial, flush=True)
        order = sorted(order, key=lambda b: -trial["change"][trial["buttons"].index(b)])
        count *= 2


if __name__ == "__main__":
    main()
