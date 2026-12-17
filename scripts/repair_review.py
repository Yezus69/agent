"""Blind paired visual review and independent launch controls."""

import argparse
import hashlib
import json
import time
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from couch.adapter.fleet import SAVE
from scripts.repair import ORIGIN, align, encode, film, inputs, score, spec_for, write


def window(event, step):
    ticks = event["frames"]
    return np.arange(ticks[0] - step, ticks[-1] + 2 * step, step)


def windows(z):
    return np.stack([z[:, i : z.shape[1] - 2 + i] for i in range(3)], 1)


def sheets(dest, pairs, ids, seed):
    import av

    dest.mkdir()
    order = np.random.default_rng(seed).permutation(len(ids))
    write(dest / "key.json", [ids[i] for i in order])
    pages = []
    with av.open(str(dest / "review.mp4"), "w") as out:
        stream = out.add_stream("libx264", rate=Fraction(5, 2))
        stream.width, stream.height, stream.pix_fmt = 640, 240, "yuv420p"
        for n, i in enumerate(order):
            row = []
            for name in "AB":
                imgs = pairs[name][i].copy()
                cv2.putText(imgs[0], f"{n + 1} {name}", (5, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
                row.append(imgs)
            for frame in np.concatenate(row, axis=2):
                out.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
            strip = np.vstack([np.hstack(line) for line in row])
            pages.append(cv2.resize(strip[:, :, ::-1], None, fx=0.56, fy=0.56, interpolation=cv2.INTER_AREA))
            if len(pages) == 5 or n == len(order) - 1:
                assert cv2.imwrite(str(dest / f"{n // 5:02}.jpg"), np.vstack(pages))
                pages = []
        out.mux(stream.encode())


def indices(ticks, stride):
    # Round the first observation once (ties earlier) to preserve inter-frame spacing.
    first = (2 * ticks[0] + stride - 1) // (2 * stride)
    offsets, remainder = np.divmod(ticks - ticks[0], stride)
    assert not remainder.any() and np.all(np.diff(offsets) > 0)
    return first + offsets


def validate(root):
    begin = time.time()
    spec = spec_for(root)
    p, _, _, lag, _, step = inputs(root)
    dest = root / "check"
    dest.mkdir()
    ids = []
    pairs = {name: [] for name in "AB"}
    scores = {name: [] for name in "AB"}
    source = ORIGIN / "execute"
    for folder in [source, root / "pilot", ORIGIN / "task"]:
        data = np.load(folder / "actions.npz")
        takes = film(folder)
        start, stride = int(data["start"]), int(data["step"])
        index = list(range(1, len(takes), 2) if folder == source else range(len(takes)))
        offsets = [(0, 0, len(p)) if folder == source else align(p, data["plans"][i]) for i in index]
        for name, event in spec["events"].items():
            ts = window(event, step) - lag
            assert all(a <= ts[0] and a + width > ts[-1] for a, b, width in offsets)
            centers = np.array([indices(ts + b - a - start, stride) for a, b, _ in offsets])
            x = takes[np.array(index)[:, None], centers]
            ref = np.load(root / f"{name}.npy")
            batches = [x]
            if folder.name == "task":
                cache = dest / "task.npy"
                if not cache.exists():
                    np.save(cache, np.stack([encode(row) for row in takes]))
                z = np.load(cache)
                cost = np.square(z - ref[-1]).sum(-1)
                frames = np.arange(len(z[0]))
                cost[:, : len(ts) - 2] = np.inf
                cost[:, -1] = np.inf
                cost[np.abs(frames - centers[:, -2:-1]) < len(ts)] = np.inf
                hard = cost.argmin(1)
                write(dest / f"closest_{name}.json", hard * stride + start)
                near = hard[:, None] + np.arange(len(ts)) - len(ts) + 2
                batches.append(takes[np.array(index)[:, None], near])
            for batch in batches:
                pairs[name].extend(batch)
                scores[name].append(encode(batch))
        ids.extend([[folder.name, i] for i in index])
        if folder.name == "task":
            ids.extend([["nearest", i] for i in index])
    write(dest / "ids.json", ids)
    sheets(dest / "blind", pairs, ids, 7554)
    summary = {}
    for name, event in spec["events"].items():
        ref = np.load(root / f"{name}.npy")
        seq = windows(np.concatenate(scores[name]))
        tests = {"natural": seq, "reverse": seq[:, :, ::-1], "still": np.repeat(seq[:, :, -1:], seq.shape[2], 2)}
        same = seq.copy()
        same[:, :, 1:-1] = seq[:, :, -2:0:-1]
        tests["same_end"] = same
        original = np.array(pairs[name][: len(film(source)) // 2])
        pan = original.copy()
        for row in pan:
            for j in range(len(row) - 1):
                row[j] = np.roll(row[-1], (len(row) - j - 1) * row.shape[2] // len(row), axis=1)
        tests["pan"] = windows(encode(pan))
        hud = original.copy()
        h, w = original.shape[2:4]
        hud[:, :, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = original[:, -1:, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
        tests["border_only"] = windows(encode(hud))
        summary[name] = {k: score(v, ref, event["limits"]) for k, v in tests.items()}
    write(dest / "controls.json", summary)
    write(dest / "cost.json", dict(reserved_gpu_seconds=time.time() - begin))


def compare(root):
    dest = root / "check"
    controls = json.loads((dest / "controls.json").read_text())
    ids = json.loads((dest / "ids.json").read_text())
    key = json.loads((dest / "blind/key.json").read_text())
    review = json.loads((dest / "blind/reviewer.json").read_text())
    assert sorted(ids) == sorted(key)
    numbers = np.array([key.index(x) + 1 for x in ids])
    groups = np.array([label for label, i in ids])
    result = {}
    for name, tests in controls.items():
        visible = np.isin(numbers, review[name]["positive"])
        unknown = np.isin(numbers, review[name]["unknown"])
        assert not (visible & unknown).any()
        truth = visible.astype(int) - unknown
        natural = tests["natural"]
        rates = {}
        for label in ("execute", "task", "pilot", "nearest"):
            mask = groups == label
            y = truth[mask]
            row = dict(n=len(y), visible=(y == 1).sum(), unknown=(y < 0).sum(), negative=(y == 0).sum())
            for method in ["clock", "last", "hit"]:
                pred = (groups != "nearest") if method == "clock" else np.asarray(natural[method])
                p = pred[mask]
                row[method] = dict(
                    tp=(p & (y == 1)).sum(),
                    fp=(p & (y == 0)).sum(),
                    missed=(~p & (y == 1)).sum(),
                    unknown_hits=(p & (y < 0)).sum(),
                )
            rates[label] = row
        errors = np.min(natural["errors"], axis=1)
        mismatches = [
            dict(id=ids[i], blind=numbers[i], truth=truth[i], score=errors[i])
            for i in np.flatnonzero(truth != natural["hit"])
        ]
        foil = np.min(tests["same_end"]["errors"], axis=1)[groups == "execute"]
        totals = {
            k: dict(n=len(v["hit"]), hits=sum(v["hit"]), final_frame=sum(v["last"]))
            for k, v in tests.items()
            if k != "natural"
        }
        result[name] = dict(
            launches=rates, mismatches_and_unknowns=mismatches, held_reordered=[foil.min(), foil.max()], controls=totals
        )
    initial = json.loads((root / "pilot/starts.json").read_text())["initial_save_sha256"]
    saves = list((root / "pilot/sims").glob(f"*/{SAVE}"))
    assert len(saves) == 4
    result["pilot_saves_byte_equal"] = sum(hashlib.sha256(f.read_bytes()).hexdigest() == initial for f in saves)
    write(dest / "comparison.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--compare", action="store_true", help="unblind after independent review")
    args = parser.parse_args()
    if args.compare:
        compare(args.root)
    else:
        validate(args.root)
