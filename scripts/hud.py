import argparse
import glob
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def decisions(path):
    z = np.load(path)
    jpg, off = z["jpg"], z["off"]
    return [jpg[off[i]:off[i + 1]].tobytes() for i in range(len(off) - 1)], z["tick"]


def decode(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def sample(runs, n, out, seed=0, after_star=300):
    rng = np.random.default_rng(seed)
    files = [f for r in runs for f in sorted(glob.glob(f"{r}/episodes/e*_*.npz"))]
    per = max(1, n // max(len(files), 1))
    picks, src = [], []
    for f in files:
        jp, tick = decisions(f)
        if not len(jp):
            continue
        idx = set(rng.choice(len(jp), min(per, len(jp)), replace=False).tolist())
        tr = Path(f).parent.parent / "eval_trace" / Path(f).name
        if tr.exists():
            t = np.load(tr)
            st = np.flatnonzero(t["stars"] > 0)
            if len(st):
                near = np.flatnonzero(tick >= st[0] - after_star)
                idx |= set(rng.choice(near, min(40, len(near)), replace=False).tolist())
        for i in sorted(idx):
            picks.append(jp[i])
            src.append(f"{f}:{int(tick[i])}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, jpg=np.frombuffer(b"".join(picks), np.uint8), off=np.cumsum([0] + [len(p) for p in picks]), src=np.array(src))
    print(json.dumps({"files": len(files), "frames": len(picks), "out": out}), flush=True)


READ = ("The image shows {n} numbered frames of Super Mario 64 (Nintendo 64), each upscaled 2x, the number written above each frame. For EVERY frame read the "
        "heads-up display and the scene. In this game the HUD shows the lives count next to Mario's head at the top left, the star count at the top right, a coin "
        "counter (coin icon, x, number) at the top only while Mario is inside a course, and a round POWER meter at the top centre only while Mario is hurt or under water. "
        "Answer with JSON only: a list of {n} objects with keys frame (1-{n}), black (bool: the frame is black or a fade with no game view), text_box (bool: a dialogue "
        "or message box is on screen), scene (\"grounds\" outside the castle, \"castle\" inside the castle, \"course\" inside a course level, \"menu\" for star select, pause, "
        "title or score screens, \"other\"), coins (int, the coin count shown; null when no coin counter is shown), stars (int or null), lives (int or null), "
        "health (int 0-8 slices left in the POWER meter when it is shown; 8 when Mario is in play and it is not shown; null otherwise), "
        "hud (list of the HUD elements actually visible in the frame, among \"lives\", \"coins\", \"stars\", \"power\"). "
        "Read the digits exactly as displayed; never guess a number you cannot read.")
KEYS = ("black", "text_box", "scene", "coins", "stars", "lives", "health", "hud")


def label(frames_npz, out, workers=8, limit=0, per=4, model="gpt-6-luna"):
    from couch.agent.label import ask

    z = np.load(frames_npz)
    jpg, off, src = z["jpg"], z["off"], z["src"]
    got = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    todo = [i for i in range(len(off) - 1) if str(src[i]) not in got][: limit or None]
    chunks = [todo[s:s + per] for s in range(0, len(todo), per)]
    d = Path(out).parent / "png"
    d.mkdir(parents=True, exist_ok=True)

    def one(k):
        ims = [decode(jpg[off[i]:off[i + 1]].tobytes()) for i in chunks[k]]
        h, w = ims[0].shape[0] * 2, ims[0].shape[1] * 2
        img = Image.new("RGB", (2 * w, ((len(ims) + 1) // 2) * (h + 24)))
        for j, im in enumerate(ims):
            x, y = (j % 2) * w, (j // 2) * (h + 24)
            img.paste(Image.fromarray(im).resize((w, h), Image.NEAREST), (x, y + 24))
            ImageDraw.Draw(img).text((x + 6, y + 4), f"#{j + 1}", fill=(255, 255, 0))
        p = d / f"{k}.png"
        img.save(p)
        a = ask(p, READ.format(n=len(ims)), model=model, tag="hud", timeout=3)
        p.unlink(missing_ok=True)
        out = {}
        for o in a if isinstance(a, list) else []:
            try:
                j = int(o.get("frame", 0)) - 1
            except (TypeError, ValueError, AttributeError):
                continue
            if 0 <= j < len(ims):
                out[chunks[k][j]] = {q: o.get(q) for q in KEYS}
        return out

    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(one, range(len(chunks))):
            for i, a in res.items():
                got[str(src[i])] = a
            done += 1
            if done % 25 == 0 or done == len(chunks):
                Path(out).write_text(json.dumps(got))
                print(json.dumps({"labelled": len(got), "sheets": done, "of": len(chunks)}), flush=True)
    Path(out).write_text(json.dumps(got))
    return got


def check(frames_npz, k, out):
    z = np.load(frames_npz)
    jpg, off, src = z["jpg"], z["off"], z["src"]
    idx = np.linspace(0, len(off) - 2, k).astype(int)
    sub = Path(out).parent / "check.npz"
    picks = [jpg[off[i]:off[i + 1]].tobytes() for i in idx]
    np.savez(sub, jpg=np.frombuffer(b"".join(picks), np.uint8), off=np.cumsum([0] + [len(p) for p in picks]), src=src[idx])
    got = label(sub, out)
    ims = [decode(p) for p in picks]
    h, w = ims[0].shape[:2]
    sheet = Image.new("RGB", (4 * w, ((k + 3) // 4) * h))
    for j, im in enumerate(ims):
        sheet.paste(Image.fromarray(im), ((j % 4) * w, (j // 4) * h))
    sheet.save(Path(out).parent / "check.png")
    for j, i in enumerate(idx):
        print(j + 1, got.get(str(src[i])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--n", type=int, default=2400)
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=0)
    for name in ("label", "check"):
        s = sub.add_parser(name)
        s.add_argument("--frames", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--workers", type=int, default=8)
        s.add_argument("--limit", type=int, default=0)
        s.add_argument("--k", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(a.runs, a.n, a.out, a.seed)
    elif a.cmd == "label":
        label(a.frames, a.out, a.workers, a.limit)
    elif a.cmd == "check":
        check(a.frames, a.k, a.out)
