"""Record real SM64 practice from empty power-ons using only the actor's own commands."""

import json
from contextlib import closing, nullcontext
from pathlib import Path

import numpy as np

from couch.adapter.base import CELLS
from couch.adapter.sm64_senses import ACTION_MASK, BUTTONS, matched_play
from scripts.verify_practice import Trace, verify


def collect(path: Path, actor, seeds: np.ndarray, horizon: int, stride: int = 2, gpus=(0, 1, 2)):
    return _collect(path, actor, seeds, horizon, stride, gpus)


def _collect(path, actor, seeds, horizon, stride, gpus, *, power_on=None):
    seeds = np.asarray(seeds)
    if seeds.ndim != 1 or not seeds.size or seeds.dtype.kind not in "iu" or horizon <= 0 or stride <= 0:
        raise ValueError("expected one integer seed per start and positive horizon and stride")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    n = len(seeds)
    plans = np.zeros((n, horizon, 1 + len(BUTTONS)), dtype=np.uint8)
    movie = np.lib.format.open_memmap(
        path / "rgb.npy", mode="w+", dtype=np.uint8, shape=(n, len(range(0, horizon, stride)), 240, 320, 3)
    )
    inputs = np.lib.format.open_memmap(path / "inputs.npy", mode="w+", dtype=np.uint8, shape=(n, horizon, 60, 80, 3))
    trace = Trace(n, horizon, 0, stride, streaming=True, record_inputs=True)
    done = 0
    origin = {"blank": True}
    try:
        actor.reset(n)
        if (path / "sims").exists() or (path / "sims").is_symlink():
            raise FileExistsError("simulator directory must start empty")
        boot = nullcontext() if power_on is None else power_on(path, n, origin)
        with (
            boot,
            closing(
                matched_play(path / "sims", seeds, gpus, BUTTONS, plans, streaming_start=True, trace=trace)
            ) as game,
        ):
            for t, rgb in enumerate(game):
                if rgb.shape != (n, 240, 320, 3) or rgb.dtype != np.uint8:
                    raise ValueError("unexpected frame")
                if t % stride == 0:
                    movie[:, t // stride] = rgb
                inputs[:, t] = rgb[:, ::4, ::4]
                pad = actor.act(rgb)
                if (
                    not isinstance(pad, np.ndarray)
                    or pad.shape != (n, 1 + len(BUTTONS))
                    or pad.dtype != np.uint8
                    or (pad[:, 0] >= CELLS).any()
                    or (pad[:, 1:] > ACTION_MASK).any()
                ):
                    raise ValueError("invalid actor output")
                plans[:, t] = pad
                done += 1
    finally:
        trace.save(path)
        np.savez(path / "actions.npz", plans=plans[:, :done], seeds=seeds, start=0, step=stride)
        run = dict(
            starts=n,
            ticks=done,
            horizon=horizon,
            body_hours=n * done / 36000,
            streaming_start=True,
            record_inputs=True,
            **origin,
        )
        (path / "run.json").write_text(json.dumps(run, indent=2) + "\n")
        inputs.flush()
        movie.flush()
    report = verify(path)
    (path / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
