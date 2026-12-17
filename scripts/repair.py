"""Locate a break in shared behavior and test ordered visual consequences."""

import argparse
import json
import time
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from couch.adapter.base import STICK
from couch.brain.agency import visual_state
from scripts.repair_play import ORIGIN


def align(source, target):
    moves = [list(map(bytes, x)) for x in [source, target]]
    return tuple(map(int, SequenceMatcher(None, *moves, autojunk=False).find_longest_match()))


def film(path):
    return np.load(path / "rgb.npy", mmap_mode="r")


def encode(batch):
    h, w = batch.shape[-3:-1]
    images = batch[..., h // 4 : 3 * h // 4, w // 4 : 3 * w // 4, :]
    x = images.reshape(-1, *images.shape[-3:])
    features = [visual_state(x[i : i + 64].copy(), "cuda:0").cpu().numpy() for i in range(0, len(x), 64)]
    return np.concatenate(features).reshape(*images.shape[:-3], -1)


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, default=lambda x: x.tolist())
        stream.write("\n")


def inputs(root):
    old = ORIGIN / "execute"
    with np.load(old / "actions.npz") as f:
        p, start, step = f["plans"], int(f["start"]), int(f["step"])
    with np.load(root / "pilot/actions.npz") as f:
        q = f["plans"]
    assert np.all(p == p[0]) and np.all(q == q[0])
    a, b, n = align(p[0], q[0])
    assert np.any(p[0, a : a + n, 0] != STICK["center"])
    ticks = start + step * np.arange(film(old).shape[1])
    ticks = ticks[(ticks >= a) & (ticks < a + n)]
    return p[0], q[0], ticks, b - a, start, step


def extract(root):
    if (root / "fit.npz").exists():
        raise FileExistsError(root / "fit.npz")
    begin = time.time()
    p, q, ticks, lag, start, step = inputs(root)
    print(align(p, q), ticks[[0, -1]], lag, flush=True)
    x = film(ORIGIN / "execute")
    y = film(root / "pilot")
    fit = np.stack([encode(row[(ticks - start) // step]) for row in x[::2]])
    now = np.stack([encode(row[ticks + lag]) for row in y])
    with (root / "fit.npz").open("xb") as f:
        np.savez(f, fit=fit, now=now, ticks=ticks, lag=lag, gpu_seconds=time.time() - begin)


def split(x):
    c = x.astype(float).cumsum()
    i = np.arange(1, len(x))
    return int(np.argmax(c[:-1] ** 2 / i + (c[-1] - c[:-1]) ** 2 / (len(x) - i))) + 1


def locate(root):
    p, q, t, lag, _, step = inputs(root)
    d = np.load(root / "fit.npz")
    if lag != d["lag"] or not np.array_equal(t, d["ticks"]):
        raise ValueError("Recorded overlap changed")
    a, b = d["fit"], d["now"]
    on = 1 + np.flatnonzero(((p[:-1, 1:] == 0) & (p[1:, 1:] == 1)).any(1))
    on = on[(on >= t[0]) & (on < t[-1])]
    bursts = on[np.r_[True, np.diff(on) > step]]
    span = int(np.median(np.diff(bursts)) // step)
    old = a.mean(0)
    variance = a.var(0).sum(-1)
    stop = split(variance)
    dist = np.square(old - b.mean(0)).sum(-1) / 2
    mid = split(dist[:stop])
    cutoff = (dist[:mid].mean() + dist[mid:stop].mean()) / 2
    sustained = np.convolve((dist > cutoff).astype(int), np.ones(span, int), "valid")
    agreement = np.flatnonzero(sustained == 0)[0]
    i = np.flatnonzero((sustained == span) & (np.arange(len(sustained)) > agreement))[0]
    change = np.square(old[span:] - old[:-span]).sum(-1) / 2
    ordinary = np.median(change[: stop - span])
    events = []
    for j in bursts:
        z = np.searchsorted(t, j, side="right") - 1
        if (
            z < i
            or z + span >= stop
            or change[z] <= ordinary
            or variance[z : z + span + 1].max() > np.median(variance[:stop])
        ):
            continue
        if events and (
            z <= events[-1][1] + span + 2 or np.square(old[z + span] - old[events[-1][1] + span]).sum() / 2 <= ordinary
        ):
            continue
        events.append((j, z))
        if len(events) == 2:
            break
    assert len(events) == 2
    entry = int(bursts[bursts <= t[i] - span * step][-1])
    check = np.square(old[None] - b).sum(-1) / 2
    idx = np.arange(span) + i
    assert np.all(check[:, idx].mean(1) > cutoff) and np.all(check[:, idx - span].mean(1) < cutoff)
    src = np.unique(np.load(root / "pilot/actions.npz")["selected"][:, entry + lag])
    assert len(src) == 1 and src[0] >= 0
    spec = dict(
        alignment=align(p, q),
        lag=lag,
        span=span,
        step=step,
        stable_until=t[stop],
        distance_split=t[mid],
        cutoff=cutoff,
        agreement=t[agreement],
        divergence=t[i],
        pre=check[:, idx - span].mean(1),
        post=check[:, idx].mean(1),
        source=src[0],
        edit=[entry + lag, t[i] + lag],
        events={},
    )
    for name, (j, z) in zip("AB", events, strict=True):
        sample = a[:, z : z + span + 1]
        foils = np.stack([old[m : m + span + 1] for m in range(len(t) - span) if abs(m - z) > span])
        ref = sample.mean(0)
        rev = sample.copy()
        rev[:, 1:-1] = sample[:, -2:0:-1]
        static = np.repeat(sample[:, -1:], span + 1, axis=1)
        negatives = np.vstack([foils, rev, static])
        bounds = []
        for positive, negative in [(sample, negatives), (sample[:, -1:], foils[:, -1:])]:
            lo = error(positive, positive.mean(0)).max()
            hi = error(negative, positive.mean(0)).min()
            assert lo < hi
            bounds.append((lo + hi) / 2)
        spec["events"][name] = dict(onset=j + lag, frames=t[z : z + span + 1] + lag, limits=bounds)
        with (root / f"{name}.npy").open("xb") as stream:
            np.save(stream, ref)
    write(root / "lock.json", spec)
    print(spec)


def error(x, template):
    return np.square(x - template).sum(-1).mean(-1)


def score(x, ref, limits):
    full = error(x, ref)
    last = error(x[..., -1:, :], ref[-1:])
    best = full.argmin(-1)
    return dict(hit=full.min(-1) < limits[0], last=last.min(-1) < limits[1], shift=best - 1, errors=full, terminal=last)


def spec_for(root):
    return json.loads((root / "lock.json").read_text())


if __name__ == "__main__":
    stages = {"extract": extract, "locate": locate}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    stages[args.stage](args.root)
