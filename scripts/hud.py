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


def late(scene):
    c, out, s = scene == "course", [], None
    for t in range(len(c) + 1):
        if t < len(c) and c[t] and s is None:
            s = t
        elif (t == len(c) or not c[t]) and s is not None:
            out.extend(range((s + t) // 2, t))
            s = None
    return np.array(out, int)


def sample(runs, n, out, seed=0, course=False):
    rng = np.random.default_rng(seed)
    files = [f for r in runs for f in sorted(glob.glob(f"{r}/episodes/e*_*.npz"))]
    per = max(1, n // max(len(files), 1))
    picks, src = [], []
    for f in files:
        jp, tick = decisions(f)
        if not len(jp):
            continue
        pool = late(np.load(f)["scene"]) if course else np.arange(len(jp))
        if not len(pool):
            continue
        idx = set(rng.choice(pool, min(per, len(pool)), replace=False).tolist())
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
PLAIN = ("This is one frame of Super Mario 64 (Nintendo 64), upscaled 2x. List the HUD elements actually drawn in this frame and read their numbers. Answer with JSON only: "
         "{\"hud\": list among \"lives\" (Mario's head, x and a number at the top left), \"coins\" (a coin icon, x and a number at the top), \"stars\" (a star icon, x and a number at the top right), "
         "\"power\" (the round POWER meter), \"coins\": int or null, \"stars\": int or null, \"lives\": int or null, \"health\": int 0-8 slices left in the POWER meter or null, "
         "\"text_box\": bool, \"black\": bool}. Report only what is drawn on the screen; do not infer anything from the scene.")
SHEET = ("The image shows {n} numbered frames of Super Mario 64 (Nintendo 64), each upscaled 2x, the number written above each frame. For EVERY frame list the HUD elements "
         "actually drawn and read their numbers. Answer with JSON only: a list of {n} objects with keys frame (1-{n}), hud (list among \"lives\": Mario's head, x and a number at the "
         "top left; \"coins\": a coin icon, x and a number at the top; \"stars\": a star icon, x and a number at the top right; \"power\": the round POWER meter), coins (int or null), "
         "stars (int or null), lives (int or null), health (int 0-8 slices left in the POWER meter, or null), text_box (bool), black (bool: black or a fade with no game view). "
         "Report only what is drawn on the screen; do not infer anything from the scene.")
KEYS = ("black", "text_box", "scene", "coins", "stars", "lives", "health", "hud")


def label(frames_npz, out, workers=8, limit=0, per=4, model="gpt-6-luna", only=None, plain=False):
    from couch.agent.label import ask

    z = np.load(frames_npz)
    jpg, off, src = z["jpg"], z["off"], z["src"]
    got = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    todo = [i for i in range(len(off) - 1) if str(src[i]) not in got and (only is None or str(src[i]) in only)][: limit or None]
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
        a = ask(p, (PLAIN if per == 1 else (SHEET if plain else READ).format(n=len(ims))), model=model, tag="hud", timeout=3)
        p.unlink(missing_ok=True)
        out = {}
        if per == 1 and isinstance(a, dict):
            a = [a | {"frame": 1}]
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


def frames_of(jpgs):
    return np.stack([decode(b) for b in jpgs])


def fit(frames_npz, labels_json, out, steps=3000, seed=0, exclude=None):
    import torch

    from couch.agent import hud

    got = {}
    for lj in labels_json.split(","):
        got |= json.loads(Path(lj).read_text())
    drop = set(json.loads(Path(exclude).read_text())) if exclude else set()
    jpgs, srcs = [], []
    for fz in frames_npz.split(","):
        z = np.load(fz)
        jpg, off, src = z["jpg"], z["off"], z["src"]
        for i in range(len(off) - 1):
            if str(src[i]) in got and str(src[i]) not in drop:
                jpgs.append(jpg[off[i]:off[i + 1]].tobytes())
                srcs.append(str(src[i]))
    X = frames_of(jpgs)
    T = hud.targets([got[k] for k in srcs])
    ep = np.array([k.split(":")[0] for k in srcs])
    rng = np.random.default_rng(seed)
    held_eps = set(rng.choice(np.unique(ep), max(1, len(np.unique(ep)) // 5), replace=False).tolist())
    held = np.array([e in held_eps for e in ep])
    tr = ~held
    v = hud.fit(X[tr], {k: t[tr] for k, t in T.items()}, steps=steps, seed=seed)
    v["text"] = "HUD reader distilled from VLM readings of own frames"
    torch.save(v, out)
    r = hud.Reader(out)
    o = torch.cat([r.logits(X[held][s:s + 128]) for s in range(0, int(held.sum()), 128)])
    Th = {k: torch.as_tensor(t[held]).cuda() for k, t in T.items()}
    acc = hud.accuracy(o, Th)
    p = hud.split(o)
    lead = Th["coins"][:, 0]
    m = (lead >= 0) & (lead < 10)
    acc["coins_lead_digit"] = (float(((p["coins"][:, 0].argmax(-1) == lead) & m).sum() / m.sum().clamp(min=1)), int(m.sum()))
    cv = Th["coins"]
    m = (cv >= 0).all(1) & (cv[:, 0] < 10)
    acc["coins_value"] = (float(((p["coins"].argmax(-1) == cv).all(1) & m).sum() / m.sum().clamp(min=1)), int(m.sum()))
    sh, ps = Th["shown"][:, 1], p["shown"][:, 1].argmax(-1)
    for name, m in (("course_shown", sh == 1), ("course_absent", sh == 0)):
        acc[name] = (float(((ps == sh) & m).sum() / m.sum().clamp(min=1)), int(m.sum()))
    rep = {"frames": len(srcs), "train": int(tr.sum()), "held": int(held.sum()), "held_episodes": len(held_eps), "held_accuracy": acc}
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


COUNT = ("The image shows {n} numbered frames of Super Mario 64, each upscaled 2x, the number written above each frame. Each frame shows the HUD: a coin counter "
         "(coin icon, x, number) at the top when Mario is inside a course, and the star count at the top right. Answer with JSON only: a list of {n} objects with keys "
         "frame (1-{n}), coins (int, the coin count displayed; null if no coin counter is shown), stars (int or null). Read the digits exactly as displayed.")


def ask_counts(frames, k, d, model="gpt-6-luna"):
    from couch.agent.label import ask

    h, w = frames[0].shape[0] * 2, frames[0].shape[1] * 2
    img = Image.new("RGB", (2 * w, ((len(frames) + 1) // 2) * (h + 24)))
    for j, im in enumerate(frames):
        x, y = (j % 2) * w, (j // 2) * (h + 24)
        img.paste(Image.fromarray(im).resize((w, h), Image.NEAREST), (x, y + 24))
        ImageDraw.Draw(img).text((x + 6, y + 4), f"#{j + 1}", fill=(255, 255, 0))
    p = d / f"c{k}.png"
    img.save(p)
    a = ask(p, COUNT.format(n=len(frames)), model=model, tag="count", timeout=3)
    p.unlink(missing_ok=True)
    out = [None] * len(frames)
    for o in a if isinstance(a, list) else []:
        try:
            j = int(o.get("frame", 0)) - 1
        except (TypeError, ValueError, AttributeError):
            continue
        if 0 <= j < len(frames) and isinstance(o.get("coins"), (int, float)):
            out[j] = int(o["coins"])
    return out


def score(runs, out=None, min_ticks=50, per=4, workers=12, at=1500):
    res = {}
    d = Path(out or runs[0]).parent / "png"
    d.mkdir(parents=True, exist_ok=True)
    for run in runs:
        jobs, rows, episodes, entered = [], [], 0, 0
        for f in sorted(glob.glob(f"{run}/episodes/e*_*.npz")):
            tr = Path(run) / "eval_trace" / Path(f).name
            if not tr.exists():
                continue
            t = np.load(tr)
            if bool(t["censored"]):
                continue
            episodes += 1
            jp, tick = decisions(f)
            vs = visits(t["level"], min_ticks)
            entered += bool(vs)
            for a, b in vs:
                m = np.flatnonzero((tick >= a) & (tick < b))
                if not len(m):
                    continue
                late = m[np.unique(np.linspace(max(0, len(m) - 1 - 3 * (per - 2)), len(m) - 1, per - 1).astype(int))]
                mid = m[np.argmin(np.abs(tick[m] - (a + at)))] if b - a >= at else None
                pick = ([mid] if mid is not None else []) + [i for i in late if i != mid]
                jobs.append((len(rows), [decode(jp[i]) for i in pick], mid is not None))
                rows.append({"episode": Path(f).stem, "entry": int(a), "ticks": int(b - a), "coins": -1, "at": -1, "reads": [], "star": bool(t["stars"][b - 1] > t["stars"][max(a - 1, 0)])})
        with ThreadPoolExecutor(workers) as ex:
            for (k, _, has_mid), vals in zip(jobs, ex.map(lambda kj: ask_counts(kj[1], f"{Path(run).name}_{kj[0]}", d), jobs)):
                rows[k]["reads"] = vals
                got = [v for v in vals if v is not None]
                rows[k]["coins"] = max(got) if got else -1
                rows[k]["at"] = vals[0] if has_mid and vals and vals[0] is not None else -1
        read = [r for r in rows if r["coins"] >= 0]
        rate = [600 * r["coins"] / r["ticks"] for r in read]
        res[run] = {"episodes": episodes, "entered": entered, "visits": len(rows), "unread": len(rows) - len(read), "entry_tick_med": float(np.median([r["entry"] for r in rows])) if rows else None,
                    "coins_per_minute": float(np.mean(rate)) if rate else None, "coins_per_visit": float(np.mean([r["coins"] for r in read])) if read else None,
                    "coins_at_2p5min": float(np.mean([r["at"] for r in rows if r["at"] >= 0])) if any(r["at"] >= 0 for r in rows) else None, "n_at": sum(r["at"] >= 0 for r in rows),
                    "best_visit_max": max((r["coins"] for r in read), default=None), "stars": sum(r["star"] for r in rows), "rows": rows}
        Path(run, "coins.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(json.dumps({k: v for k, v in res[run].items() if k != "rows"} | {"run": run}), flush=True)
    rng = np.random.default_rng(0)

    def per_episode(rr, key):
        eps = {}
        for r in rr["rows"]:
            v = 600 * r["coins"] / r["ticks"] if key == "coins_per_minute" else r[key]
            if (key == "at" and r["at"] < 0) or r["coins"] < 0:
                continue
            eps.setdefault(r["episode"], []).append(v)
        return [np.array(v, float) for v in eps.values()]

    def boot(x, y):
        mean = lambda e: float(np.concatenate(e).mean()) if e else float("nan")
        dd = [mean([x[i] for i in rng.integers(len(x), size=len(x))]) - mean([y[i] for i in rng.integers(len(y), size=len(y))]) for _ in range(4000)]
        return [mean(x) - mean(y), float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]

    pairs = []
    for i, ra in enumerate(runs):
        for rb in runs[:i]:
            for key in ("coins_per_minute", "coins", "at"):
                x, y = per_episode(res[ra], key), per_episode(res[rb], key)
                if x and y:
                    pairs.append({"diff": key, "a": ra, "b": rb, "mean_diff_ci95": boot(x, y), "episodes": [len(x), len(y)]})
                    print(json.dumps(pairs[-1]), flush=True)
    if out:
        Path(out).write_text(json.dumps({"arms": {k: {q: w for q, w in v.items() if q != "rows"} for k, v in res.items()}, "pairs": pairs}, indent=1))


def audit(run, reader_path, out, k=200, seed=0, workers=12):
    from couch.agent.hud import Reader

    rng = np.random.default_rng(seed)
    files = sorted(glob.glob(f"{run}/episodes/e*_*.npz"))
    picks, keys = [], []
    for f in rng.choice(files, min(len(files), k), replace=False):
        jp, tick = decisions(f)
        if len(jp):
            i = int(rng.integers(len(jp)))
            picks.append(jp[i])
            keys.append(f"{f}:{int(tick[i])}")
    sub = Path(out).with_suffix(".npz")
    np.savez(sub, jpg=np.frombuffer(b"".join(picks), np.uint8), off=np.cumsum([0] + [len(p) for p in picks]), src=np.array(keys))
    import torch

    got = label(sub, out, workers=workers, per=1)
    v = Reader(reader_path, "cuda" if torch.cuda.is_available() else "cpu")(frames_of(picks))
    agree = {"n": 0, "coins": 0, "course": 0, "lives": 0, "coins_shown_n": 0, "coins_value_n": 0, "max_luna": -1, "ceiling": 0}
    for j, key in enumerate(keys):
        g = got.get(key)
        if not g or not isinstance(g.get("hud"), list):
            continue
        agree["n"] += 1
        shown = "coins" in g["hud"]
        agree["course"] += int(shown == bool(v["course"][j]))
        agree["lives"] += int(g.get("lives") == int(v["lives"][j]))
        if shown and isinstance(g.get("coins"), int):
            agree["coins_shown_n"] += 1
            agree["coins"] += int(g["coins"] == int(v["coins"][j]))
            agree["max_luna"] = max(agree["max_luna"], g["coins"])
            agree["ceiling"] += int(g["coins"] >= 10)
    rep = {k2: (round(x / max(agree["coins_shown_n"] if k2 == "coins" else agree["n"], 1), 3) if k2 in ("coins", "course", "lives") else x) for k2, x in agree.items()}
    print(json.dumps(rep), flush=True)
    return rep


def sheet(run, reader_path, out, k=40, seed=0):
    from couch.agent.hud import Reader

    rng = np.random.default_rng(seed)
    files = sorted(glob.glob(f"{run}/episodes/e*_*.npz"))
    picks = []
    for f in rng.choice(files, min(len(files), k), replace=False):
        jp, tick = decisions(f)
        if len(jp):
            i = int(rng.integers(len(jp)))
            picks.append((jp[i], f"{Path(f).stem}:{int(tick[i])}"))
    ims = [decode(p) for p, _ in picks]
    v = Reader(reader_path)(np.stack(ims))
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
    s.add_argument("--course", action="store_true", help="only the second half of each stretch the agent itself read as a course visit (higher counts)")
    for name in ("label", "check"):
        s = sub.add_parser(name)
        s.add_argument("--frames", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--workers", type=int, default=8)
        s.add_argument("--limit", type=int, default=0)
        s.add_argument("--k", type=int, default=12)
        s.add_argument("--per", type=int, default=4)
        s.add_argument("--only", help="labels.json: relabel only frames whose entry there has the power meter shown")
        s.add_argument("--plain", action="store_true", help="sheets without any scene rule: HUD elements drawn and their digits only")
    s = sub.add_parser("fit")
    s.add_argument("--frames", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--steps", type=int, default=3000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--exclude", help="json list of frame keys to leave out")
    s = sub.add_parser("score")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--out")
    for name in ("sheet", "audit"):
        s = sub.add_parser(name)
        s.add_argument("--run", required=True)
        s.add_argument("--reader", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--k", type=int, default=40)
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(a.runs, a.n, a.out, a.seed, a.course)
    elif a.cmd == "label":
        only = {k for k, v in json.loads(Path(a.only).read_text()).items() if isinstance(v.get("hud"), list) and "power" in v["hud"] and "coins" in v["hud"]} if a.only else None
        label(a.frames, a.out, a.workers, a.limit, a.per, only=only, plain=a.plain)
    elif a.cmd == "check":
        check(a.frames, a.k, a.out)
    elif a.cmd == "fit":
        fit(a.frames, a.labels, a.out, a.steps, a.seed, a.exclude)
    elif a.cmd == "score":
        score(a.runs, a.out)
    elif a.cmd == "sheet":
        sheet(a.run, a.reader, a.out, a.k)
    elif a.cmd == "audit":
        audit(a.run, a.reader, a.out, a.k)
