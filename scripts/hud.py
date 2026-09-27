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


def encode(jpgs, device="cuda", batch=64):
    import torch

    from couch.agent.signals import Eyes

    eyes, out = Eyes(device, (240, 320), batch_size=batch), []
    for s in range(0, len(jpgs), batch):
        f = np.stack([decode(b) for b in jpgs[s:s + batch]])
        p, _ = eyes(f)
        out.append(p.cpu())
    return torch.cat(out)


def fit(frames_npz, labels_json, out, steps=2000, seed=0):
    import torch

    from couch.agent import hud

    z = np.load(frames_npz)
    jpg, off, src = z["jpg"], z["off"], z["src"]
    got = json.loads(Path(labels_json).read_text())
    keep = [i for i in range(len(off) - 1) if str(src[i]) in got]
    X = encode([jpg[off[i]:off[i + 1]].tobytes() for i in keep])
    T = hud.targets([got[str(src[i])] for i in keep])
    ep = np.array([str(src[i]).split(":")[0] for i in keep])
    rng = np.random.default_rng(seed)
    held_eps = set(rng.choice(np.unique(ep), max(1, len(np.unique(ep)) // 5), replace=False).tolist())
    held = np.array([e in held_eps for e in ep])
    tr = ~held
    v = hud.fit(X[tr], {k: t[tr] for k, t in T.items()}, steps=steps, seed=seed)
    v["text"] = "HUD reader distilled from VLM readings of own frames"
    torch.save(v, out)
    r = hud.Reader(out)
    with torch.no_grad():
        o = torch.cat([r.head((X[held][s:s + 256].cuda().float() - r.mu) / r.sd) for s in range(0, int(held.sum()), 256)])
    Th = {k: torch.as_tensor(t[held]).cuda() for k, t in T.items()}
    acc = hud.accuracy(o, Th)
    p = hud.split(o)
    ones = Th["coins"][:, 2]
    m = ones >= 0
    acc["coins_ones"] = (float(((p["coins"][:, 2].argmax(-1) == ones) & m).sum() / m.sum().clamp(min=1)), int(m.sum()))
    sh = Th["shown"][:, 1]
    m = sh >= 0
    acc["course"] = (float(((p["shown"][:, 1].argmax(-1) == sh) & m).sum() / m.sum().clamp(min=1)), int(m.sum()))
    rep = {"frames": len(keep), "train": int(tr.sum()), "held": int(held.sum()), "held_episodes": len(held_eps), "held_accuracy": acc}
    Path(out).with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), flush=True)


def visits(level, ticks):
    c, out, s = level == 9, [], None
    for t in range(len(c) + 1):
        if t < len(c) and c[t] and s is None:
            s = t
        elif (t == len(c) or not c[t]) and s is not None:
            out.append((s, t))
            s = None
    return [(a, b) for a, b in out if b - a >= ticks]


def score(runs, reader_path, out=None, min_ticks=50):
    import torch

    from couch.agent.hud import Reader

    rd, res = Reader(reader_path), {}
    for run in runs:
        rows = []
        for f in sorted(glob.glob(f"{run}/episodes/e*_*.npz")):
            tr = Path(run) / "eval_trace" / Path(f).name
            if not tr.exists():
                continue
            jp, tick = decisions(f)
            if not len(jp):
                continue
            t = np.load(tr)
            X = encode(jp)
            with torch.no_grad():
                v = {k: np.concatenate([rd(X[s:s + 256].cuda())[k] for s in range(0, len(X), 256)]) for k in ("coins", "stars", "lives", "course")}
            inside = np.array([t["level"][min(k, len(t["level"]) - 1)] == 9 for k in tick])
            for a, b in visits(t["level"], min_ticks):
                m = (tick >= a) & (tick < b)
                c = v["coins"][m]
                rows.append({"episode": Path(f).stem, "start": int(a), "ticks": int(b - a), "coins": int(c.max()) if len(c) else -1, "reads": int((c >= 0).sum()), "n": int(m.sum()), "star": bool(t["stars"][a:b].max() > 0)})
            res.setdefault(run, {"agree": [0, 0, 0, 0]})
            ag = res[run]["agree"]
            ag[0] += int((v["course"] & inside).sum())
            ag[1] += int((v["course"] & ~inside).sum())
            ag[2] += int((~v["course"] & inside).sum())
            ag[3] += int((~v["course"] & ~inside).sum())
        eps = {}
        for r in rows:
            eps[r["episode"]] = max(eps.get(r["episode"], 0), r["coins"])
        res[run] |= {"visits": len(rows), "course_episodes": len(eps), "coins_per_visit": float(np.mean([r["coins"] for r in rows])) if rows else None,
                     "coins_per_episode": float(np.mean(list(eps.values()))) if eps else None, "coins_med": float(np.median(list(eps.values()))) if eps else None,
                     "coins_max": max(eps.values(), default=None), "stars": sum(r["star"] for r in rows), "rows": rows}
        Path(run, "coins.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(json.dumps({k: val for k, val in res[run].items() if k != "rows"} | {"run": run}), flush=True)
    if len(runs) > 1:
        rng = np.random.default_rng(0)
        base = res[runs[0]]
        for run in runs[1:]:
            for key in ("coins_per_episode", "coins_per_visit"):
                a = np.array([max(r["coins"] for r in res[run]["rows"] if r["episode"] == e) for e in {r["episode"] for r in res[run]["rows"]}]) if key == "coins_per_episode" else np.array([r["coins"] for r in res[run]["rows"]])
                b = np.array([max(r["coins"] for r in base["rows"] if r["episode"] == e) for e in {r["episode"] for r in base["rows"]}]) if key == "coins_per_episode" else np.array([r["coins"] for r in base["rows"]])
                if len(a) and len(b):
                    d = [a[rng.integers(len(a), size=len(a))].mean() - b[rng.integers(len(b), size=len(b))].mean() for _ in range(4000)]
                    print(json.dumps({"diff": key, "a": run, "b": runs[0], "mean_diff_ci95": [float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}), flush=True)
    if out:
        Path(out).write_text(json.dumps({k: {q: w for q, w in v.items() if q != "rows"} for k, v in res.items()}, indent=1))


def sheet(run, reader_path, out, k=40, seed=0):
    import torch

    from couch.agent.hud import Reader

    rng = np.random.default_rng(seed)
    files = sorted(glob.glob(f"{run}/episodes/e*_*.npz"))
    picks = []
    for f in rng.choice(files, min(len(files), k), replace=False):
        jp, tick = decisions(f)
        if len(jp):
            i = int(rng.integers(len(jp)))
            picks.append((jp[i], f"{Path(f).stem}:{int(tick[i])}"))
    rd = Reader(reader_path)
    with torch.no_grad():
        v = rd(encode([p for p, _ in picks]).cuda())
    ims = [decode(p) for p, _ in picks]
    h, w = ims[0].shape[:2]
    img = Image.new("RGB", (5 * w, ((len(ims) + 4) // 5) * (h + 14)), (0, 0, 0))
    d = ImageDraw.Draw(img)
    for j, im in enumerate(ims):
        x, y = (j % 5) * w, (j // 5) * (h + 14)
        img.paste(Image.fromarray(im), (x, y + 14))
        d.text((x + 2, y + 1), f"{j + 1} c{v['coins'][j]} s{v['stars'][j]} l{v['lives'][j]} h{v['health'][j]} {'C' if v['course'][j] else '-'}{'T' if v['text'][j] else ''}{'B' if v['black'][j] else ''}", fill=(255, 255, 0))
    img.save(out)
    print(out, [s for _, s in picks])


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
    s = sub.add_parser("fit")
    s.add_argument("--frames", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--steps", type=int, default=2000)
    s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--reader", required=True)
    s.add_argument("--out")
    s = sub.add_parser("sheet")
    s.add_argument("--run", required=True)
    s.add_argument("--reader", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--k", type=int, default=40)
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(a.runs, a.n, a.out, a.seed)
    elif a.cmd == "label":
        label(a.frames, a.out, a.workers, a.limit)
    elif a.cmd == "check":
        check(a.frames, a.k, a.out)
    elif a.cmd == "fit":
        fit(a.frames, a.labels, a.out, a.steps, a.seed)
    elif a.cmd == "score":
        score(a.runs, a.reader, a.out)
    elif a.cmd == "sheet":
        sheet(a.run, a.reader, a.out, a.k)
