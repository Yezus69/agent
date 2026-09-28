import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOTS = ("runs/b1", "runs/b2", "runs/d1", "runs/s1/ev")


def source(cache):
    run, ep = Path(cache).stem.split("_", 1)
    for r in ROOTS:
        p = Path(r) / run / "episodes" / f"{ep}.npz"
        if p.exists():
            return p


def film(path):
    z = np.load(path)
    return z["film_jpg"], z["film_off"]


def decoder(jp, off):
    return lambda k: np.ascontiguousarray(cv2.imdecode(jp[off[k]:off[k + 1]], cv2.IMREAD_COLOR)[..., ::-1])


def read(reader, jp, off, ex, batch=256):
    import torch

    from couch.agent.hud import split, value

    dec, n, out = decoder(jp, off), len(off) - 1, []
    for s in range(0, n, batch):
        p = split(reader.logits(np.stack(list(ex.map(dec, range(s, min(n, s + batch)))))))
        a = {k: v.argmax(-1).cpu().numpy() for k, v in p.items()}
        out.append({"health": np.where(a["health"] == 9, -1, a["health"]), "lives": np.array([value(d) for d in a["lives"]]), "reader_black": a["black"].astype(bool),
                    "power": torch.softmax(p["shown"][:, 3], -1)[:, 1].cpu().numpy(), "health_p": torch.softmax(p["health"], -1).cpu().numpy()})
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def steps(x, ok, w, need, lo=None):
    n, out = len(x), []
    lo = np.zeros(n, int) if lo is None else lo
    for t in range(1, n):
        a, b = x[max(t - w, lo[t]):t][ok[max(t - w, lo[t]):t]], x[t:t + w][ok[t:t + w]]
        if ok[t] and len(a) >= need and len(b) >= need and np.median(b) <= np.median(a) - 1 and b.mean() <= a.mean() - 1 and x[t] <= np.median(b):
            out.append(t)
    return out


def onsets(ts, gap):
    out = []
    for t in ts:
        if not out or t - out[-1] > gap:
            out.append(t)
    return out


def label(health, lives, power, dark, black_below=10.0, w=30, gap=30, lw=40, back=80):
    n = len(health)
    black = dark < black_below
    start = np.maximum.accumulate(np.where(black, np.arange(n) + 1, 0))
    hv = np.where(power < 0.5, 8, health)
    hurt, dead = np.zeros(n, bool), np.zeros(n, bool)
    for t in onsets(steps(lives, (lives >= 0) & ~black, lw, 10), 100):
        b = np.flatnonzero(black[max(0, t - back):t] & ~np.r_[False, black[:-1]][max(0, t - back):t])
        dead[max(0, t - back) + b[0] if len(b) else t] = True
    for t in onsets(steps(hv, ~black & (hv >= 0), w, w // 2, start), gap):
        hurt[t] = True
    hurt |= dead
    return black, hurt, dead


def cmd_read(a):
    from couch.agent.hud import Reader

    reader = Reader(a.reader)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for c in a.caches for f in Path(c).glob("*.npz"))[: a.limit or None]
    with ThreadPoolExecutor(a.workers) as ex:
        for f in files:
            dst = out / f.name
            if dst.exists():
                continue
            t0 = time.time()
            src = source(f)
            c = np.load(f)
            n, dark = len(c["pad"]), c["dark"]
            jp, off = film(src)
            if len(off) - 1 != n:
                print(json.dumps({"file": f.name, "skip": f"film {len(off) - 1} != cache {n}"}), flush=True)
                continue
            r = read(reader, jp, off, ex)
            black, hurt, dead = label(r["health"], r["lives"], r["power"], dark)
            np.savez(dst, health=r["health"].astype(np.int8), lives=np.clip(r["lives"], -1, 127).astype(np.int8), power=r["power"].astype(np.float16), health_p=r["health_p"].astype(np.float16),
                     reader_black=r["reader_black"], black=black, hurt=hurt, dead=dead)
            print(json.dumps({"file": f.name, "src": str(src), "ticks": n, "hurt": int(hurt.sum()), "dead": int(dead.sum()), "meter": round(float((r["power"] >= 0.5).mean()), 3), "s": round(time.time() - t0, 1)}), flush=True)


def cmd_relabel(a):
    for f in sorted(Path(a.out).glob("*.npz")):
        h = dict(np.load(f))
        c = next(Path(r) / f.name for r in a.caches if (Path(r) / f.name).exists())
        h["black"], h["hurt"], h["dead"] = label(h["health"], h["lives"], h["power"], np.load(c)["dark"])
        np.savez(f, **h)


def cmd_summary(a):
    files = sorted(Path(a.out).glob("*.npz"))
    tot = {"files": len(files), "ticks": 0, "hurt": 0, "dead": 0, "meter": 0}
    for f in files:
        h = np.load(f)
        tot["ticks"] += len(h["hurt"])
        tot["hurt"] += int(h["hurt"].sum())
        tot["dead"] += int(h["dead"].sum())
        tot["meter"] += int((h["power"] >= 0.5).sum())
    tot["hurt_per_1000"] = round(1000 * tot["hurt"] / max(tot["ticks"], 1), 3)
    tot["drops"] = tot["hurt"] - tot["dead"]
    tot["meter"] = round(tot["meter"] / max(tot["ticks"], 1), 3)
    print(json.dumps(tot))
    Path(a.out, "summary.json").write_text(json.dumps(tot, indent=1))


def cmd_sheet(a):
    from scripts.film import sheet

    rng = np.random.default_rng(a.seed)
    files = sorted(Path(a.out).glob("*.npz"))
    ev, non = [], []
    for f in files:
        h = np.load(f)
        ok = (np.arange(len(h["hurt"])) >= 2) & (np.arange(len(h["hurt"])) < len(h["hurt"]) - 1)
        ev += [(f, t) for t in np.flatnonzero(h["hurt"] & ok)]
        far = np.convolve(h["hurt"].astype(float), np.ones(41), "same") == 0
        non += [(f, t) for t in np.flatnonzero(far & ok & ~h["black"])]
    pick = lambda xs: [xs[i] for i in sorted(rng.choice(len(xs), min(a.n, len(xs)), replace=False))]
    for name, xs in (("events", pick(ev)), ("non", pick(non))):
        for part in range(0, len(xs), a.per):
            fr, lab = [], []
            for f, t in xs[part:part + a.per]:
                h = np.load(f)
                jp, off = film(source(f))
                dec = decoder(jp, off)
                for k in range(t - 2, t + 2):
                    fr.append(dec(k))
                    lab.append(f"{f.stem[:12]} {k - t:+d} h{h['health'][k]} l{h['lives'][k]}{' DEAD' if h['dead'][k] else ' HURT' if h['hurt'][k] else ''}")
            sheet(fr, lab, Path(a.out) / "check" / f"{name}_{part // a.per}.png", cols=4)
    print(json.dumps({"events": len(ev), "non": len(non)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("read", "relabel", "summary", "sheet"):
        s = sub.add_parser(name)
        s.add_argument("--caches", nargs="+", default=["runs/b1/cache", "runs/b2/cache"])
        s.add_argument("--out", default="runs/hl")
        s.add_argument("--reader", default="runs/t1/hud/reader.pt")
        s.add_argument("--workers", type=int, default=16)
        s.add_argument("--limit", type=int, default=0)
        s.add_argument("--n", type=int, default=16)
        s.add_argument("--per", type=int, default=8)
        s.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    {"read": cmd_read, "relabel": cmd_relabel, "summary": cmd_summary, "sheet": cmd_sheet}[a.cmd](a)
