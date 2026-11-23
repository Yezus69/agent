import argparse
import glob
import io
import json
import os
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import SPAN, STRETCH, Net, Tape, read_window, stack_windows, unroll
from couch.agent.s2 import S2
from couch.configs import load

REPO = Path(__file__).resolve().parents[1]
BASE = ("You are an expert video-game analyst. You look carefully at every image you are given, frame by frame, and reason about what each "
        "one shows and how the frames connect in time before you answer. You answer with the requested JSON only.")
DEV = "Review the recording you are given and answer with the requested JSON. Do not run commands and do not read or write files."
SCHEMA = {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {"row": {"type": "integer"}, "does": {"type": "string"},
          "gain": {"type": "integer", "enum": [-2, -1, 0, 1, 2]}}, "required": ["row", "does", "gain"], "additionalProperties": False}}}, "required": ["rows"], "additionalProperties": False}
STEP, K, ROWS, BURN = 20, 4, 8, 448


def prompt(context, goal, rows):
    return (context + f" The player's goal now is the star \"{goal}\". The image shows {rows} short stretches of the player's own play, one per row, numbered at the left. "
            f"Each row is {K} frames in time order, one every {STEP / 10:g} seconds, oldest on the left; the rows are unrelated moments, often of different lives. For every row say "
            "what the player does over the stretch in a few words (does), and whether at the end of the stretch the player is nearer to getting that star than at its "
            "beginning (gain): 2 clearly nearer, 1 probably nearer, 0 no real change or it cannot be told, -1 probably further away, -2 clearly further away. Judge by where "
            "Mario gets to and what he gets done over the stretch, not by the camera angle, his health or his lives. Answer with JSON "
            "{\"rows\": [{\"row\": ..., \"does\": ..., \"gain\": ...}, ...], one entry per row.")


def sheet(stretches):
    rows = []
    for n, fs in enumerate(stretches):
        tiles = [cv2.resize(np.ascontiguousarray(f), (320, 240), interpolation=cv2.INTER_NEAREST) for f in fs]
        row = np.concatenate(sum([[t, np.full((240, 6, 3), 255, np.uint8)] for t in tiles], [])[:-1], 1)
        tag = np.full((240, 56, 3), 0, np.uint8)
        cv2.putText(tag, str(n + 1), (8, 136), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
        rows.append(np.concatenate([tag, row], 1))
    gap = np.full((10, rows[0].shape[1], 3), 255, np.uint8)
    return np.concatenate(sum([[r, gap] for r in rows], [])[:-1], 0)


class Film:
    def __init__(self, run):
        self.dir = Path(run) / "archive"

    def last(self):
        files = sorted(self.dir.glob("a*.npz"))
        if not files:
            return -1
        with np.load(files[-1]) as z:
            return int(files[-1].stem[1:]) + (len(z["act"]) - 1) * int(z["stride"])

    def frames(self, body, ticks):
        out = {}
        for f in sorted(self.dir.glob("a*.npz")):
            t0 = int(f.stem[1:])
            if t0 > max(ticks) or t0 + 600 < min(ticks):
                continue
            with np.load(f) as z:
                n, stride, rows = int(z["n"]), int(z["stride"]), len(z["act"])
                for t in ticks:
                    r = (t - t0) // stride
                    if t0 <= t < t0 + rows * stride and (t - t0) % stride == 0:
                        out[t] = np.asarray(Image.open(io.BytesIO(z["jpg"][z["off"][r * n + body]:z["off"][r * n + body + 1]].tobytes())).convert("RGB"))
        return [out[t] for t in ticks] if len(out) == len(ticks) else None


def candidates(tp, last, since, rng, n):
    ready, out, seen = tp.ready(), [], set()
    lo = max(tp.oldest + BURN + 66, since)
    for _ in range(40 * n):
        if len(out) >= n:
            break
        b = int(rng.integers(tp.n))
        hi = min(int(ready[b]) - 2, last) - (STRETCH - 1)
        if hi <= lo:
            continue
        t = int(rng.integers(lo // STEP + 1, hi // STEP + 1)) * STEP
        rows = np.arange(t - SPAN + 1, t + STRETCH) % tp.c
        if (b, t) in seen or not (np.asarray(tp.lit[rows, b]).all() and np.asarray(tp.ok[rows, b]).all()) or np.asarray(tp.first[rows[1:], b]).any() or np.asarray(tp.cut[rows, b]).any():
            continue
        seen.add((b, t))
        out.append((b, t))
    return out


def window(tp, b, t):
    return read_window(tp, b, t, STRETCH, BURN)


@torch.no_grad()
def states(net, wins, dev):
    out = []
    for i in range(0, len(wins), 8):
        bt = {k: torch.as_tensor(v).to(dev) for k, v in stack_windows([w() if callable(w) else w for w in wins[i:i + 8]]).items()}
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            h = unroll(net, bt).float()
        out.append(h[:, BURN:BURN + STRETCH:STEP].cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, K, net.d), np.float32)


def stored(store):
    for f in sorted(store.glob("*.npz"), key=lambda f: f.stat().st_mtime):
        with np.load(f, allow_pickle=False) as z:
            yield f, {k: z[k] for k in z.files if k not in ("gain", "does")}, float(z["gain"])


def line(hm, gain, alpha):
    pairs = [(a, b) for a in range(K) for b in range(a + 1, K)]
    X = np.concatenate([hm[:, b] - hm[:, a] for a, b in pairs])
    y = np.concatenate([gain / 2 * (b - a) / (K - 1) for a, b in pairs])
    sd = X.std(0) + 1e-6
    Xs = (X - X.mean(0)) / sd
    return (np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ (y - y.mean())) / sd).astype(np.float32)


def refit(net, store, dev, alpha, cap):
    files, hm, gain = [], [], []
    part = []
    for f, win, g in list(stored(store))[-cap:]:
        files.append(f)
        gain.append(g)
        part.append(win)
        if len(part) == 32:
            hm.append(states(net, part, dev))
            part = []
    if part:
        hm.append(states(net, part, dev))
    if len(files) < 64:
        return None, {"stretches": len(files)}, None
    hm, gain = np.concatenate(hm), np.array(gain, np.float32)
    fold = np.array([zlib.crc32("-".join(f.stem.split("-")[:-1]).encode()) % 4 for f in files])
    said = np.zeros(len(gain), np.float32)
    for k in range(4):
        if (fold == k).any() and (fold != k).sum() >= 48:
            said[fold == k] = (hm[fold == k, -1] - hm[fold == k, 0]) @ line(hm[fold != k], gain[fold != k], alpha)
    sure = gain != 0
    return line(hm, gain, alpha), {"stretches": len(files), "bodies_held_out_agree": round(float((np.sign(said[sure]) == np.sign(gain[sure])).mean()), 3) if sure.any() else None,
                                   "bodies_held_out_abs_on_zero": round(float(np.abs(said[~sure]).mean()), 3) if (~sure).any() else None}, hm.reshape(-1, hm.shape[-1])


def unlike(ends, known, n):
    sd = known.std(0) + 1e-6
    a, b = torch.as_tensor(ends / sd), torch.as_tensor(known / sd)
    far = torch.cdist(a, b).min(1).values
    picks = []
    for _ in range(min(n, len(a))):
        i = int(far.argmax())
        picks.append(i)
        far = torch.minimum(far, (a - a[i]).norm(dim=1))
        far[i] = -1.0
    return picks


def read_net(path, dev):
    s = torch.load(path, map_location="cpu", weights_only=False)
    net = Net(s["cfg"]["size"], s["cfg"]["ctx"], s["cfg"].get("button_floor", 0.01))
    net.load_state_dict(s["net"], strict=False)
    return net.to(dev).eval(), int(s["updates"])


def publish(way, path, **meta):
    torch.save({"way": torch.as_tensor(way)} | meta, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def main(a):
    cfg = load(a.game)["teach"]
    goal = json.load(open(REPO / cfg["goal"]))["answer"]["star"]
    run, pool = Path(a.run), Path(a.run) / "pool"
    store, dev, rng = pool / "taught", torch.device(a.device), np.random.default_rng(a.seed)
    store.mkdir(parents=True, exist_ok=True)
    out = run / "teach"
    out.mkdir(exist_ok=True)
    (out / "STOP").unlink(missing_ok=True)
    s2 = S2(model=a.model, effort="high", base=BASE, instructions=DEV, log=str(out / "s2.jsonl"), timeout=900, workers=4, max_weekly=a.max_weekly)
    t0, n, since, rounds, way = time.time(), a.n, {}, 0, None
    log = lambda row: (open(out / "teach.jsonl", "a").write(json.dumps(row) + "\n"), print(json.dumps(row), flush=True))
    try:
        while not (pool / "policy.pt").exists() and not (out / "STOP").exists():
            time.sleep(1)
        net, updates = read_net(pool / "policy.pt", dev)
        way, fit, known = refit(net, store, dev, a.alpha, a.cap)
        if way is not None:
            publish(way, pool / "way.pt", updates=updates, **fit)
        log({"round": -1, "minutes": round((time.time() - t0) / 60, 1), "updates": updates, "fit": fit})
        while not (out / "STOP").exists() and time.time() - t0 < a.minutes * 60:
            until = time.time() + (a.first if rounds == 0 else a.every) * 60
            while time.time() < until and not (out / "STOP").exists():
                time.sleep(2)
            if (out / "STOP").exists():
                break
            net, updates = read_net(pool / "policy.pt", dev)
            cands = []
            for actor in sorted(run.glob("A[0-9]*")):
                tapes = sorted(glob.glob(str(pool / f"{actor.name}-*")))
                if not actor.is_dir() or not tapes:
                    continue
                tp, film = Tape(tapes[0]), Film(actor)
                last = film.last()
                cands += [(tp, film, b, t) for b, t in candidates(tp, last, since.get(tp.key, 0), rng, a.cands // 2)]
                since[tp.key] = max(since.get(tp.key, 0), last - a.window)
            if len(cands) < n:
                continue
            hm = states(net, [lambda c=c: window(c[0], c[2], c[3]) for c in cands], dev)
            said = (hm[:, -1] - hm[:, 0]) @ way if way is not None else np.zeros(len(cands), np.float32)
            new = unlike(hm[:, -1], known, n // 2) if known is not None else []
            top = [int(i) for i in np.argsort(-said) if int(i) not in set(new)][:n // 4] if way is not None else []
            rest = [int(i) for i in rng.permutation(len(cands)) if i not in set(top) | set(new)][:n - len(top) - len(new)]
            picked = [(i, "new") for i in new] + [(i, "top") for i in top] + [(i, "even") for i in rest]
            picked = [picked[i] for i in rng.permutation(len(picked))]
            wins = {i: window(cands[i][0], cands[i][2], cands[i][3]) for i, _ in picked}
            jobs = []
            for c in range(0, len(picked), ROWS):
                part = picked[c:c + ROWS]
                shown = [cands[i][1].frames(cands[i][2], [cands[i][3] + STEP * j for j in range(K)]) for i, _ in part]
                keep = [(p, f) for p, f in zip(part, shown) if f is not None]
                if not keep:
                    continue
                img = sheet([f for _, f in keep])
                if c == 0:
                    cv2.imwrite(str(out / f"sheet_r{rounds:03d}.jpg"), img[..., ::-1])
                jobs.append(([p for p, _ in keep], s2.ask(prompt(cfg["context"], goal, len(keep)), [img], schema=SCHEMA, key=f"r{rounds}c{c // ROWS}", scale=1, timeout=900)))
            before, rows = s2.tokens, []
            for part, f in jobs:
                ans = f.result()
                for e in (ans or {}).get("rows", []):
                    if not 1 <= int(e["row"]) <= len(part):
                        continue
                    i, how = part[int(e["row"]) - 1]
                    tp, _, b, t = cands[i]
                    name = store / f"{tp.key}-{b}-{t}.npz"
                    with open(name.with_suffix(".tmp"), "wb") as fh:
                        np.savez(fh, gain=np.float32(e["gain"]), does=e["does"], **wins[i])
                    name.with_suffix(".tmp").replace(name)
                    rows.append({"how": how, "gain": int(e["gain"]), "said": round(float(said[i]), 3), "does": e["does"], "tape": Path(tp.path).name, "body": b, "t": t})
            even = [r for r in rows if r["how"] == "even" and r["gain"] != 0]
            agree = float(np.mean([np.sign(r["said"]) == np.sign(r["gain"]) for r in even])) if even and way is not None else None
            tops = [r for r in rows if r["how"] == "top"]
            del wins
            way, fit, known = refit(net, store, dev, a.alpha, a.cap)
            if way is not None:
                publish(way, pool / "way.pt", updates=updates, **fit)
            news = [r["gain"] for r in rows if r["how"] == "new"]
            fit = fit | {"new_mean_gain": round(float(np.mean(news)), 3) if news else None, "new_committed": int(np.sum(np.array(news) != 0)) if news else 0}
            log({"round": rounds, "minutes": round((time.time() - t0) / 60, 1), "updates": updates, "asked": len(picked), "judged": len(rows), "calls": len(jobs), "tokens": int(s2.tokens - before),
                 "weekly_meter_percent": s2.meter(), "even_committed": len(even), "read_agrees_on_even": None if agree is None else round(agree, 3),
                 "top_mean_gain": round(float(np.mean([r["gain"] for r in tops])), 3) if tops else None, "top_mean_said": round(float(np.mean([r["said"] for r in tops])), 3) if tops else None,
                 "gains": {str(v): sum(r["gain"] == v for r in rows) for v in (-2, -1, 0, 1, 2)}, "fit": fit})
            with open(out / "judged.jsonl", "a") as fh:
                for r in rows:
                    fh.write(json.dumps({"round": rounds} | r) + "\n")
            if agree is not None and len(even) >= 8:
                n = max(a.n // 4, n // 2) if agree >= a.enough else min(a.n, 2 * n) if agree < a.enough - 0.1 else n
            rounds += 1
    finally:
        print(json.dumps(s2.stats()), flush=True)
        s2.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="A teacher judges short stretches of a run's own play: did the player end nearer the goal? A line through the network's own state is refitted so that its rise over each judged stretch matches the judgement, and published to the run's pool, where the learner pays its change")
    ap.add_argument("--run", required=True, help="a training run: its actors' folders A* hold the archived frames, its pool the tapes, the published network and the judged stretches (pool/taught)")
    ap.add_argument("--game", default="sm64")
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--first", type=float, default=4.0, help="minutes before the first round")
    ap.add_argument("--every", type=float, default=8.0, help="minutes between rounds")
    ap.add_argument("--n", type=int, default=64, help="stretches a round: half those whose state is least like any judged stretch's, a quarter those the line says gained most, a quarter drawn evenly from the play since the last round; halved while the line agrees with the teacher on the even ones")
    ap.add_argument("--cands", type=int, default=2000, help="sampled stretches of recent play the round chooses from")
    ap.add_argument("--window", type=int, default=6000, help="ticks of recent play a round draws from")
    ap.add_argument("--enough", type=float, default=0.85, help="agreement of the line with the teacher on evenly drawn stretches at which a round shrinks")
    ap.add_argument("--alpha", type=float, default=1000.0, help="ridge of the fit, on standardised changes of state")
    ap.add_argument("--cap", type=int, default=1500, help="most recent judged stretches a refit reads")
    ap.add_argument("--model", default="gpt-6.1-terra")
    ap.add_argument("--max-weekly", type=int, default=92, help="the teacher's weekly meter, in percent, at which calls stop")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
