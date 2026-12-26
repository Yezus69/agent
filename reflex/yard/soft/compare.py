"""Our pictures beside the card's, for the same moments of the same games.

python compare.py OUT [--games a,b] [--seeds 1,2] [--moments 1,30,90] [--ours 12]
OUT/card keeps what the card drew (made once), OUT/sheet_*.png shows both side by side (the card's on the left), OUT/table.txt says how far apart they are, and what a picture costs us."""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "/home/yezus/agent/.claude/worktrees/practice-worlds")
from yard.stage import FRAME, Gone, Stage  # noqa: E402

HERE, GAMES = Path(__file__).resolve().parent, Path("/home/yezus/agent/games")
SIZES = [(640, 480), (320, 240), (160, 120)]


def pads(seed, many):
    """Somebody who runs about, looks round and tries the buttons; always the same for a seed"""
    r, out, pad = np.random.default_rng(seed), [], np.zeros(18, np.float32)
    for i in range(many):
        if i % 8 == 0:
            pad = np.zeros(18, np.float32)
            pad[0], pad[1], pad[2] = r.uniform(-0.6, 0.6), r.uniform(0.3, 1), r.choice([0, 0, -0.6, 0.6])
        pad[4], pad[5] = i % 11 == 7, i % 17 == 9
        out.append(pad.copy())
    return out


def play(game, seed, moments, ours, log):
    s = Stage([game], room=GAMES, card=2, pictures=not ours, twin=ours, engine=HERE / "compare.sh" if ours else "yardgodot", log=log)
    try:
        out, ms = {}, []
        s.new(seed)
        for i, pad in enumerate(pads(seed, max(moments)), 1):
            now = s.step(pad)
            if ours:
                at = FRAME + sum(3 * w * h for w, h in SIZES)
                ms.append(np.frombuffer(s.mem, np.float32, 3, at) * 1000)
            if i in moments:
                if ours:
                    at, all_ = FRAME, []
                    for w, h in SIZES:
                        all_.append(np.frombuffer(s.mem, np.uint8, 3 * w * h, at).reshape(h, w, 3).copy())
                        at += 3 * w * h
                    out[i] = all_, s._where[1].copy()
                else:
                    out[i] = now["rgb"].copy(), s._where[0].copy()
        return out, np.array(ms)
    finally:
        s.close()


def small(a, by):
    h, w = a.shape[0] // by, a.shape[1] // by
    return a.reshape(h, by, w, by, 3).astype(np.float32).mean((1, 3))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--games", default="")
    p.add_argument("--seeds", default="1")
    p.add_argument("--moments", default="1,30,90")
    p.add_argument("--ours", type=int, default=12, help="how many of our games at once")
    p.add_argument("--card", type=int, default=4, help="how many of the card's games at once")
    a = p.parse_args()
    games = a.games.split(",") if a.games else sorted(d.name for d in (GAMES / "play").iterdir() if (d / "game.gd").exists())
    seeds, moments = [int(x) for x in a.seeds.split(",")], [int(x) for x in a.moments.split(",")]
    (a.out / "card").mkdir(parents=True, exist_ok=True)
    (a.out / "logs").mkdir(exist_ok=True)
    jobs = [(g, s) for g in games for s in seeds]
    name = lambda g, s, m: a.out / "card" / f"{g}_{s}_{m}"

    def card(job):
        g, s = job
        if all(name(g, s, m).with_suffix(".png").exists() for m in moments):
            return
        try:
            for m, (rgb, where) in play(g, s, moments, False, a.out / "logs" / f"{g}_{s}_card.log")[0].items():
                np.save(name(g, s, m).with_suffix(".npy"), where)
                Image.fromarray(rgb).save(name(g, s, m).with_suffix(".png"))
        except Gone as e:
            print(e, flush=True)

    def ours(job):
        g, s = job
        try:
            return play(g, s, moments, True, a.out / "logs" / f"{g}_{s}.log")
        except Gone as e:
            print(e, flush=True)
            return {}, np.zeros((1, 3))

    with ThreadPoolExecutor(a.card) as ex:
        list(ex.map(card, jobs))
    with ThreadPoolExecutor(a.ours) as ex:
        drawn = list(ex.map(ours, jobs))
    lines, rows, all_ms, all_far = [], [], [], []
    for (g, s), (pictures, ms) in zip(jobs, drawn):
        far = []
        for m in moments:
            if m not in pictures or not name(g, s, m).with_suffix(".png").exists():
                continue
            theirs, where = np.asarray(Image.open(name(g, s, m).with_suffix(".png"))), np.load(name(g, s, m).with_suffix(".npy"))
            (_, mine, _), here = pictures[m]
            d = np.abs(small(theirs, 4) - small(mine, 2)).mean()
            same = np.abs(where[4:7] - here[4:7]).max() < 0.05
            far.append(d)
            rows.append((f"{g} {s}/{m}  {d:.0f}{'' if same else '  NOT THE SAME MOMENT'}", small(theirs, 2).astype(np.uint8), mine))
        if far:
            med = np.median(ms, 0)
            all_ms.append(med)
            all_far.append(np.mean(far))
            lines.append(f"{g:18s} {s:3d}  far {np.mean(far):5.1f}   ms at 160x120 {med[2]:5.2f} (worst {ms[:, 2].max():5.2f})   320x240 {med[1]:5.2f}   640x480 {med[0]:6.2f}")
    if all_ms:
        m = np.array(all_ms)
        lines.append(f"{'all':18s}      far {np.mean(all_far):5.1f}   ms at 160x120 {np.median(m[:, 2]):5.2f} (worst game {m[:, 2].max():5.2f})   320x240 {np.median(m[:, 1]):5.2f}   640x480 {np.median(m[:, 0]):6.2f}")
    (a.out / "table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    wide, high = 3, 4
    for k in range(0, len(rows), wide * high):
        sheet = Image.new("RGB", (wide * 650, high * 256))
        for i, (text, left, right) in enumerate(rows[k : k + wide * high]):
            x, y = i % wide * 650, i // wide * 256
            sheet.paste(Image.fromarray(left), (x, y + 14))
            sheet.paste(Image.fromarray(right), (x + 322, y + 14))
            ImageDraw.Draw(sheet).text((x + 2, y + 1), text, fill=(255, 255, 0))
        sheet.save(a.out / f"sheet_{k // (wide * high):02d}.png")


if __name__ == "__main__":
    os.environ.setdefault("YARD_RUNS", "/home/yezus/agent/runs/lab/worlds/20261223")
    main()
