"""Sample motor experiments from manual events and run them after a learned opening."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from couch.adapter.base import CELLS, STICK, stick_dir
from couch.adapter.fleet import Fleet
from couch.adapter.sm64 import BUTTONS as NATIVE
from couch.adapter.sm64_senses import ACTION_MASK, BUTTONS, trial_seeds
from couch.brain.agency import ResponseArm
from couch.brain.landmark import LandmarkArm

RING = np.array([i for i in range(CELLS) if stick_dir(i)[2] == 2])
XY = np.array([stick_dir(i)[:2] for i in range(CELLS)])
AXES = dict(UP=STICK["forward"], DOWN=STICK["back"], LEFT=STICK["left"], RIGHT=STICK["right"])


def proposal(goal, events, variant, rng, span, revision=None):
    phases = events
    if revision is None:
        direction = int(rng.choice(RING))
        lengths = [span] * len(phases)
        holds = [False] * len(phases)
        if variant:
            lengths = [round(np.exp(rng.uniform(0, np.log(2 * span)))) for _ in phases]
            holds = [bool(rng.integers(2)) for _ in phases]
    else:
        if variant % 2 == 0:
            allowed = set(BUTTONS) | AXES.keys() | {"MOVE", "REVERSE"}
            phases = [[t for t in re.findall("[A-Z_]+", str(e).upper()) if t in allowed] for e in revision["phases"]]
        scales = dict(instant=1, short=round(span**0.5), normal=span, sustain=2 * span)
        lengths = [scales.get(t, span) for t in revision["duration_class"]]
        if len(lengths) != len(phases):
            lengths = [span] * len(phases)
        if variant >= 2:
            lengths = [int(np.clip(np.rint(x * 2 ** rng.uniform(-1, 1)), 1, 3 * span)) for x in lengths]
        # The original retry sampler drew two directions but used only the first.
        direction = int(rng.choice(RING, size=2)[0])
        holds = [variant != 0] * len(phases)
        if variant == 3:
            lengths = [span if i == 0 else 1 for i in range(len(phases))]
    return dict(goal=goal, phases=phases, direction=direction, durations=lengths, holds=holds)


def actions(recipe, horizon):
    pads = np.zeros((horizon, 1 + len(BUTTONS)), np.uint8)
    pads[:, 0] = STICK["center"]
    phases = recipe["phases"]
    directions = recipe["directions"] if "directions" in recipe else [recipe["direction"]] * len(phases)
    t = 0
    steps = zip(phases, recipe["durations"], recipe["holds"], directions, strict=True)
    for i, (event, n, hold, move) in enumerate(steps):
        if t >= horizon:
            break
        if n < 0 or not 0 <= move < CELLS:
            raise ValueError("Invalid duration or direction")
        if hold and t:
            pads[t : t + n] = pads[t - 1]
        for name in event:
            if name in BUTTONS:
                col = 1 + BUTTONS.index(name)
                if t and phases[i - 1] == event:
                    pads[t - 1, col] = 0
                pads[t : t + n, col] = 1
            elif name == "REVERSE":
                pads[t : t + n, 0] = RING[np.argmin(XY[RING] @ XY[move])]
            else:
                pads[t : t + n, 0] = move if name == "MOVE" else AXES[name]
        t += n
    return pads


def collect(parent, prefix, plans, seeds, out, gpus, *, release=False):
    n, horizon, width = plans.shape
    if not n or not horizon or plans.dtype != np.uint8 or width != 1 + len(BUTTONS) or len(seeds) != n:
        raise ValueError("Expected one nonempty uint8 pad sequence per seed")
    if (plans[:, :, 0] >= CELLS).any() or (plans[:, :, 1:] > ACTION_MASK).any():
        raise ValueError("Invalid stick or button")
    if release and not prefix:
        raise ValueError("Release requires a prefix task")
    actor = (ResponseArm if release else LandmarkArm)(parent, BUTTONS, ACTION_MASK, "cpu")
    if prefix:
        actor.set_task(prefix)
    actor.reset(n)
    start = np.full(n, -1)
    pressed = np.zeros(n, bool)
    history = []
    cols = [1 + NATIVE.index(b) for b in BUTTONS]
    full = np.zeros((n, 1 + len(NATIVE)), int)
    out = Path(out)
    out.mkdir(parents=True)
    env = Fleet(n, out / "sims", None, gpus=gpus, legacy_boot=False, seeds=seeds)
    try:
        rgb = env.recv()
        frames = np.empty((n, horizon + 1, *rgb[:, ::2, ::2].shape[1:]), np.uint8)
        for tick in range(1700 + horizon):
            pads = actor.act(rgb, np.full(n, tick == 0))
            if release:
                pressed |= actor.action > 0
                ready = pressed & (actor.action == 0)
            elif prefix:
                ready = actor.age > actor.span + len(actor.head["blind"])
            else:
                ready = actor.motion_ready
            start[(start < 0) & ready] = tick
            age = tick - start
            active = (start >= 0) & (age <= horizon)
            frames[active, age[active]] = rgb[active, ::2, ::2]
            if ((start >= 0) & (age >= horizon)).all():
                break
            active &= age < horizon
            pads[active] = plans[active, age[active]]
            history.append(pads)
            full[:, 0], full[:, cols] = pads[:, 0], 2 * pads[:, 1:]
            rgb = env.step(full)
        else:
            raise RuntimeError(f"Unfinished trials at cutoff, start ticks {start}")
    finally:
        env.close()
    np.savez(out / "game.npz", seed=seeds, onset=start, applied=history, plans=plans, frames=frames)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True, help="JSON array of generated recipes")
    parser.add_argument("--prefix", help="Existing goal to complete before each trial")
    parser.add_argument("--release", action="store_true", help="Wait for the learned response to end")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--horizon", type=int, default=45)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    recipes = json.loads(args.plans.read_text())
    plans = np.stack([actions(r, args.horizon) for r in recipes])
    seeds = trial_seeds(args.seed, len(plans))
    collect(args.parent, args.prefix, plans, seeds, args.out, args.gpus, release=args.release)
    (args.out / "plans.json").write_text(json.dumps(recipes, indent=2))


if __name__ == "__main__":
    main()
