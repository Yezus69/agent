import argparse
import functools
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.metrics import average_precision_score

from couch.agent.film import jpegs
from couch.agent.signals import Eyes
from couch.agent.spot import Spot, fit

POST = np.array([260, 768, 1920.0])
STAR = np.array([1550, 1200, 300.0])
ASK = ("This is one {w}x{h} frame from Super Mario 64 (Bob-omb Battlefield). Answer JSON only: {{\"post\": [x1, y1, x2, y2] or null, \"mario\": [x1, y1, x2, y2] or null, "
       "\"on_post\": bool}}. post = bounding box of the short wooden post in the ground that the Chain Chomp's chain is tied to (the wooden post only, not a coin above it; "
       "null if not visible); mario = bounding box of Mario (null if not visible); on_post = Mario is standing on top of that post. Pixel coordinates of this image. Be strict.")


def project(cam, foc, P, W=320, H=240, fov=45):
    f = foc - cam
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    d = P - cam
    zc = d @ f
    fl = (H / 2) / np.tan(np.radians(fov / 2))
    return W / 2 + fl * (d @ r) / zc, H / 2 - fl * (d @ u) / zc, zc


def rows(labels, key, obj="post"):
    by = {}
    d = json.load(open(labels))
    for k, v in (d[key] if key else d).items():
        ep, i = k.rsplit(":", 1)
        if key and v.get("flags") and (not v["flags"].get("visible") or v.get("box")):
            by.setdefault(ep, []).append((int(i), tuple(v["box"]) if v["flags"].get("visible") else None))
        elif not key and v.get("ok"):
            by.setdefault(ep, []).append((int(i), tuple(v[obj]) if v.get(obj) else None))
    return by


def events(runs, done, around=(-6, 0, 6)):
    out = []
    for r in runs:
        ev = [json.loads(l) for l in open(Path(r) / "skill.jsonl")] if (Path(r) / "skill.jsonl").exists() else []
        films = {}
        for e in ev:
            if e["env"] >= 8 or e["event"] not in ("approach", "mount", "knocked", "again"):
                continue
            ep = (Path(r) / "episodes" / f"e{e['env']:02d}_{e['ep']:05d}.npz").as_posix()
            if not Path(ep).exists():
                continue
            if ep not in films:
                films[ep] = np.load(ep)["film_tick"]
            ft = films[ep]
            for o in around:
                i = int(np.argmin(np.abs(ft - (e["tick"] + o))))
                if f"{ep}:{i}" not in done:
                    out.append((ep, i, 0.0))
    return list(dict.fromkeys(out))


def label(runs, spot_path, out, n, dev, every=3, lo=0.2, least=10.0, neg=0.15, workers=8, seed=0, from_events=()):
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    from couch.agent.label import ask

    rng = np.random.default_rng(seed)
    done = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    eyes, spot = Eyes(dev, (240, 320), batch_size=64), Spot(spot_path, dev)
    cand, rest = [], []
    for r in runs:
        for ep in sorted(Path(r).glob("episodes/e0[0-7]_*.npz")):
            ep = ep.as_posix()
            z = np.load(ep)
            ft = z["film_tick"] if "film_tick" in z.files else np.zeros(0, int)
            if not len(ft):
                continue
            course = z["scene"][np.abs(ft[:, None] - z["tick"][None]).argmin(1)] == "course"
            idx = [i for i in range(0, len(ft), every) if course[i] and f"{ep}:{i}" not in done]
            if not idx:
                continue
            F = jpegs(z, idx)
            for s in range(0, len(F), 64):
                p, b, h = spot(eyes(np.ascontiguousarray(F[s:s + 64]))[0])
                for j, i in enumerate(idx[s:s + 64]):
                    (cand if p[j] >= lo and h[j] >= least else rest).append((ep, i, float(h[j])))
        print(json.dumps({"run": r, "candidates": len(cand), "rest": len(rest)}), flush=True)
    k = min(len(cand), int(n * (1 - neg)))
    w = np.array([c[2] for c in cand]) ** 0.5
    pick = ([cand[i] for i in rng.choice(len(cand), k, replace=False, p=w / w.sum())] + [rest[i] for i in rng.choice(len(rest), n - k, replace=False)]) if cand else []
    ev = events(from_events, done)
    pick += [ev[i] for i in rng.permutation(len(ev))[:n]]
    tmp = Path(out).parent / "ask"
    tmp.mkdir(exist_ok=True)

    def one(j):
        ep, i, _ = pick[j]
        f = jpegs(np.load(ep), [i])[0]
        img = tmp / f"{j % 64}.png"
        Image.fromarray(f).resize((640, 480), Image.NEAREST).save(img)
        a = ask(img, ASK.format(w=640, h=480), tag=f"spot{j % 64}")
        if not isinstance(a, dict):
            return f"{ep}:{i}", {"ok": False}
        box = lambda b: [max(0.0, min(float(v) / 2, lim)) for v, lim in zip(b, (320, 240, 320, 240))] if isinstance(b, list) and len(b) == 4 else None
        return f"{ep}:{i}", {"ok": True, "post": box(a.get("post")), "mario": box(a.get("mario")), "on_post": bool(a.get("on_post"))}

    with ThreadPoolExecutor(workers) as ex:
        for c, (key, v) in enumerate(ex.map(one, range(len(pick)))):
            done[key] = v
            if c % 50 == 0:
                Path(out).write_text(json.dumps(done))
                print(json.dumps({"labelled": c, "ok": sum(x.get("ok", False) for x in done.values())}), flush=True)
    Path(out).write_text(json.dumps(done))


STORE = Path(__file__).resolve().parents[1] / "runs" / "s2" / "spot" / "frames.npz"


@functools.lru_cache(1)
def stored():
    z = np.load(STORE)
    return {k: j for j, k in enumerate(z["keys"])}, z


def film(ep, idx):
    if Path(ep).exists():
        return jpegs(np.load(ep), idx)
    index, z = stored()
    js = [index[f"{ep}:{i}"] for i in idx]
    return np.stack([cv2.imdecode(z["jpg"][z["off"][j]:z["off"][j + 1]], cv2.IMREAD_COLOR)[..., ::-1] for j in js])


def load(by):
    F, B, E, I = [], [], [], []
    for ep, rs in sorted(by.items()):
        rs = rs if Path(ep).exists() else [r for r in rs if f"{ep}:{r[0]}" in stored()[0]]
        if not rs:
            continue
        F.append(film(ep, [i for i, _ in rs]))
        B += [b for _, b in rs]
        E += [ep] * len(rs)
        I += [i for i, _ in rs]
    return np.concatenate(F), B, E, I


def mine(runs, spot, eyes, every=5, lo=0.15, cap=1500, seed=0):
    out = []
    for r in runs:
        for ep in sorted(Path(r).glob("episodes/e0[0-7]_*.npz")):
            ep = ep.as_posix()
            z = np.load(ep)
            ft = z["film_tick"] if "film_tick" in z.files else np.zeros(0, int)
            if not len(ft):
                continue
            net = z["scene"][np.abs(ft[:, None] - z["tick"][None]).argmin(1)] != "course"
            idx = [i for i in range(0, len(ft), every) if net[i]]
            if not idx:
                continue
            F = jpegs(z, idx)
            for s in range(0, len(F), 64):
                p = spot(eyes(np.ascontiguousarray(F[s:s + 64]))[0])[0].cpu().numpy()
                out += [(ep, i, float(q)) for i, q in zip(idx[s:s + 64], p) if q >= lo]
        print(json.dumps({"mined": r, "hard": len(out)}), flush=True)
    rng = np.random.default_rng(seed)
    return [out[i] for i in rng.permutation(len(out))[:cap]]


def encode(eyes, F, flip=False):
    out = []
    for s in range(0, len(F), 64):
        x = F[s:s + 64][:, :, ::-1] if flip else F[s:s + 64]
        out.append(eyes(np.ascontiguousarray(x))[0].cpu())
    return torch.cat(out).numpy()


def truth(E, I, obj="post"):
    out, cache = [], {}
    for ep, i in zip(E, I):
        if ep not in cache:
            cache[ep] = (np.load(ep)["film_tick"] if Path(ep).exists() else None, np.load(ep.replace("/episodes/", "/eval_trace/")))
        ft, t = cache[ep]
        if ft is None:
            index, z = stored()
            tick = int(z["ticks"][index[f"{ep}:{i}"]])
        else:
            tick = int(ft[i])
        k = min(tick, len(t["x"]) - 1)
        P = POST if obj == "post" else STAR if obj == "star" else np.array([t["x"][k], t["y"][k], t["z"][k]], float)
        u, v, z = project(t["cam"][k].astype(float), t["focus"][k].astype(float), P)
        out.append((u, v, z, float(np.hypot(t["x"][k] - POST[0], t["z"][k] - POST[2]))))
    return np.array(out)


def evaluate(spot, X, B, E, I, eyes_dev, obj="post"):
    p, base, h = spot(torch.as_tensor(X, device=eyes_dev))
    p, base, h = p.cpu().numpy(), base.cpu().numpy(), h.cpu().numpy()
    y = np.array([b is not None for b in B])
    lb = np.array([((b[0] + b[2]) / 2, b[3]) if b else (np.nan, np.nan) for b in B])
    T = truth(E, I, obj)
    inview = (T[:, 2] > 0) & (T[:, 0] > -5) & (T[:, 0] < 325) & (T[:, 1] > -5) & (T[:, 1] < 245)
    out = {"frames": len(B), "positives": int(y.sum()), "ap": float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else None}
    best = max(((2 * ((p >= t) & y).sum() / max((p >= t).sum() + y.sum(), 1), t) for t in np.linspace(0.05, 0.95, 19)))
    out["f1"], out["thr"] = float(best[0]), float(best[1])
    hit = (p >= best[1]) & y
    out["err_vs_luna_px"] = np.percentile(np.linalg.norm(base[hit] - lb[hit], axis=1), [50, 90]).round(1).tolist() if hit.any() else None
    for lo, hi in ((0, 400), (400, 800), (800, 1400), (1400, 1e9)):
        m = inview & (T[:, 3] >= lo) & (T[:, 3] < hi)
        det = m & (p >= best[1])
        e = np.linalg.norm(base[det] - T[det, :2], axis=1)
        out[f"d{lo}"] = {"inview": int(m.sum()), "detected": int(det.sum()), "luna_visible": int((m & y).sum()), "err_med": float(np.median(e)) if det.any() else None, "err_p90": float(np.percentile(e, 90)) if det.any() else None}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", default=["runs/s1/probes/labels.json"])
    ap.add_argument("--key", default="codex:the short wooden post in the ground that the Chain Chomp's chain is tied to|mario_at_post,mario_on_post")
    ap.add_argument("--obj", default="post")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--text", default="the wooden post the Chain Chomp is chained to")
    ap.add_argument("--label", nargs="*", help="runs to scan with --spot and label with the VLM into --out")
    ap.add_argument("--spot")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--events", nargs="*", default=[], help="runs whose skill.jsonl trigger frames (film envs) are labelled too")
    ap.add_argument("--hard", nargs="*", default=[], help="runs whose non-course film frames the --spot detector fires on become negatives")
    a = ap.parse_args()
    dev = torch.device("cuda")
    if a.label:
        label(a.label, a.spot, a.out, a.n, dev, from_events=a.events)
        sys.exit(0)
    by = {}
    for lab in a.labels:
        for ep, rs in rows(lab, a.key if a.key in json.load(open(lab)) else None, a.obj).items():
            by.setdefault(ep, []).extend(rs)
    eyes = Eyes(dev, (240, 320), batch_size=64)
    if a.hard:
        for ep, i, _ in mine(a.hard, Spot(a.spot, dev), eyes):
            by.setdefault(ep, []).append((i, None))
    F, B, E, I = load(by)
    held = np.array([zlib.crc32(e.encode()) % 5 == 0 for e in E])
    print(json.dumps({"frames": len(F), "held": int(held.sum()), "boxes": sum(b is not None for b in B)}), flush=True)
    X, Xf = encode(eyes, F), encode(eyes, F, flip=True)
    Bf = [None if b is None else (320 - b[2], b[1], 320 - b[0], b[3]) for b in B]
    tr = np.flatnonzero(~held)
    Xt = np.concatenate([X[tr], Xf[tr]])
    Bt = [B[i] for i in tr] + [Bf[i] for i in tr]
    v = fit(Xt, Bt, steps=a.steps, device=dev)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(v | {"text": a.text}, a.out)
    spot = Spot(a.out, dev)
    hi = np.flatnonzero(held)
    rep = {"held": evaluate(spot, X[hi], [B[i] for i in hi], [E[i] for i in hi], [I[i] for i in hi], dev, a.obj),
           "train": evaluate(spot, X[tr], [B[i] for i in tr], [E[i] for i in tr], [I[i] for i in tr], dev, a.obj)}
    torch.save(v | {"text": a.text, "thr": rep["held"]["thr"], "report": rep}, a.out)
    print(json.dumps(rep, indent=1))
