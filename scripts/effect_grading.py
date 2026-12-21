"""Shuffle response endpoints for visual review, then count every assigned request."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scripts.effect_practice import ARMS, EXPLORE, REQUESTS, WINDOW


def order(shape):
    entries = list(np.ndindex(*shape))
    random.Random(20037).shuffle(entries)
    return entries


def panels(root, paced):
    folder = root / "blind"
    folder.mkdir()
    if paced:
        tape = np.load(root / "tape.npz")
        video = np.load(root / "rgb.npy", mmap_mode="r")
        n = len(tape["goals"])
        shape = (2, n, REQUESTS)
        columns = 9
    else:
        videos = [np.load(root / arm / "rgb.npy", mmap_mode="r") for arm in ARMS]
        shape = len(ARMS), len(videos[0]), REQUESTS
        columns = 10
    page = columns * 8
    indices = order(shape)
    for i, (arm, start, q) in enumerate(indices):
        if i % page == 0:
            sheet = Image.new("RGB", (columns * 144, 944), "#1b202b")
            draw = ImageDraw.Draw(sheet)
        x, y = i % columns * 144, (i % page // columns) * 118
        tick = EXPLORE + (q + 1) * WINDOW - 1
        frame = video[tick, arm * n + start] if paced else videos[arm][start, tick // 2]
        draw.text((x + 2, y - 1), str(i % page + 1), fill="white")
        sheet.paste(Image.fromarray(frame).resize((140, 105)), (x + 1, y + 12))
        if (i + 1) % page == 0 or i + 1 == len(indices):
            sheet.save(folder / f"panel{i // page:02}.jpg", quality=96)


def compare(grades, goals, arms):
    hits = grades == goals
    pairs = hits.reshape(*hits.shape[:2], -1, 2).all(axis=-1)
    totals = pairs.sum(2)
    stats = {}
    for i, name in enumerate(arms):
        d = totals[0] - totals[i]
        diff = d[d != 0]
        signs = ((np.arange(2 ** len(diff))[:, None] >> np.arange(len(diff))) & 1) * 2 - 1
        stats[name] = dict(
            starts=len(d),
            requests=hits[i].size,
            correct=int(hits[i].sum()),
            active=int((hits[i] & (goals == 0)).sum()),
            inspect=int((hits[i] & (goals == 1)).sum()),
            neither=int((grades[i] == 2).sum()),
            pair_count=pairs[i].size,
            both=int(totals[i].sum()),
            by_start=totals[i].tolist(),
            pairs_by_third=pairs[i].reshape(len(d), 3, -1).sum((0, 2)).tolist(),
            drop_largest_difference=int(d.sum() - d.max()),
            wins_ties_losses=[int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())],
            paired_signflip_two_sided=float((np.abs(signs @ diff) >= abs(diff.sum())).mean()),
        )
    return stats


def score(root, paced):
    folder = root / "blind"
    if paced:
        goals = np.load(root / "tape.npz")["goals"]
        arms = ARMS[:2]
        n, m = json.loads((root / "timing.json").read_text())["layout_groups"]
        groups = {"unfamiliar": slice(0, n), "original": slice(n, n + m)}
    else:
        goals = np.load(root / ARMS[0] / "trial.npz")["goals"]
        arms = ARMS
        groups = {"practice": slice(None)}
    grades = np.full((len(arms), *goals.shape), -1)
    indices = order(grades.shape)
    width = 9 if paced else 10
    page = width * 8
    for i in range(0, len(indices), page):
        lines = (folder / f"panel{i // page:02}.txt").read_text().strip().splitlines()
        values = "".join(lines)
        if len(values) != min(page, len(indices) - i) or any(len(x) != width or set(x) - set("ABX") for x in lines):
            raise ValueError(f"invalid panel starting at {i}")
        for k, v in enumerate(values):
            grades[indices[i + k]] = "ABX".index(v)
    result = {k: compare(grades[:, sl], goals[sl], arms) for k, sl in groups.items()}
    with (root / "visual_scores.npz").open("xb") as f:
        np.savez(f, grades=grades, goals=goals, arms=arms)
    (root / "visual_scores.json").open("x").write(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--paced", action="store_true")
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    (score if args.score else panels)(args.folder, args.paced)
