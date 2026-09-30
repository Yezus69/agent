import argparse
import io
import json
import os
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

ASK = ("This is one 640x480 frame of {game}. Answer JSON only: {{\"box\": [x1, y1, x2, y2] or null, \"n\": <int>}}. box = the bounding box, in pixels of this "
       "image, of the {name} that is nearest to the avatar ({avatar}); pick the largest one on screen if unsure; never the icon in the HUD at the top; null if none "
       "is visible. n = how many are visible. Be strict: only the object itself.")


def frames_of(npz):
    z = np.load(npz)
    jpg, off, src = z["jpg"], z["off"], z["src"]
    return [jpg[off[i]:off[i + 1]].tobytes() for i in range(len(off) - 1)], [str(s) for s in src]


def decode(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def label(frames_npz, name, out, game, avatar, workers=8):
    from couch.agent.label import ask

    jpgs, src = frames_of(frames_npz)
    got = json.loads(Path(out).read_text()) if Path(out).exists() else {}
    todo = [i for i in range(len(jpgs)) if src[i] not in got]
    d = Path(out).parent / "png"
    d.mkdir(parents=True, exist_ok=True)

    def one(i):
        p = d / f"o{i % 256}.png"
        Image.fromarray(decode(jpgs[i])).resize((640, 480), Image.NEAREST).save(p)
        a = ask(p, ASK.format(game=game, name=name, avatar=avatar), tag="object", timeout=3)
        p.unlink(missing_ok=True)
        if not isinstance(a, dict):
            return src[i], {"ok": False}
        b = a.get("box")
        box = [max(0.0, min(float(v) / 2, lim)) for v, lim in zip(b, (320, 240, 320, 240))] if isinstance(b, list) and len(b) == 4 else None
        return src[i], {"ok": True, "box": box, "n": a.get("n")}

    with ThreadPoolExecutor(workers) as ex:
        for c, (k, v) in enumerate(ex.map(one, todo)):
            got[k] = v
            if c % 50 == 0 or c == len(todo) - 1:
                Path(out).write_text(json.dumps(got))
                print(json.dumps({"labelled": c + 1, "of": len(todo), "boxes": sum(bool(x.get("box")) for x in got.values())}), flush=True)
    Path(out).write_text(json.dumps(got))


def fit(frames_npz, labels_json, out, name, steps=3000, device="cuda"):
    import torch

    from couch.agent.signals import Eyes
    from couch.agent.spot import Spot, fit as fit_head

    got = {}
    for lj in labels_json.split(","):
        got |= json.loads(Path(lj).read_text())
    jpgs, src = [], []
    for fz in frames_npz.split(","):
        j, s = frames_of(fz)
        for b, k in zip(j, s):
            if got.get(k, {}).get("ok"):
                jpgs.append(b), src.append(k)
    F = np.stack([decode(b) for b in jpgs])
    B = [got[k]["box"] for k in src]
    held = np.array([zlib.crc32(k.split(":")[0].encode()) % 5 == 0 for k in src])
    eyes = Eyes(torch.device(device), (240, 320), batch_size=64)
    enc = lambda X: torch.cat([eyes(np.ascontiguousarray(X[s:s + 64]))[0].cpu() for s in range(0, len(X), 64)]).numpy()
    X, Xf = enc(F), enc(F[:, :, ::-1])
    Bf = [None if b is None else (320 - b[2], b[1], 320 - b[0], b[3]) for b in B]
    tr = np.flatnonzero(~held)
    v = fit_head(np.concatenate([X[tr], Xf[tr]]), [B[i] for i in tr] + [Bf[i] for i in tr], steps=steps, device=device)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(v | {"text": name}, out)
    spot = Spot(out, device)
    rep = {}
    for part, idx in (("held", np.flatnonzero(held)), ("train", tr)):
        p, base, h = spot(torch.as_tensor(X[idx], device=device))
        p, base = p.cpu().numpy(), base.cpu().numpy()
        y = np.array([B[i] is not None for i in idx])
        best = max(((2 * ((p >= t) & y).sum() / max((p >= t).sum() + y.sum(), 1), t) for t in np.linspace(0.05, 0.95, 19)))
        hit = (p >= best[1]) & y
        lb = np.array([((B[i][0] + B[i][2]) / 2, B[i][3]) if B[i] else (np.nan, np.nan) for i in idx])
        rep[part] = {"frames": int(len(idx)), "positives": int(y.sum()), "f1": round(float(best[0]), 3), "thr": round(float(best[1]), 2),
                     "err_px_p50_p90": np.percentile(np.linalg.norm(base[hit] - lb[hit], axis=1), [50, 90]).round(1).tolist() if hit.any() else None}
    torch.save(v | {"text": name, "thr": rep["held"]["thr"], "report": rep}, out)
    print(json.dumps(rep))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("label")
    s.add_argument("--frames", required=True)
    s.add_argument("--name", required=True, help="the object System 2 named as progress, e.g. 'yellow spinning coin (red coins count too)'")
    s.add_argument("--out", required=True)
    s.add_argument("--game", default="Super Mario 64 (Nintendo 64)")
    s.add_argument("--avatar", default="Mario")
    s.add_argument("--workers", type=int, default=8)
    f = sub.add_parser("fit")
    f.add_argument("--frames", required=True)
    f.add_argument("--labels", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--name", required=True)
    f.add_argument("--steps", type=int, default=3000)
    a = ap.parse_args()
    if a.cmd == "label":
        label(a.frames, a.name, a.out, a.game, a.avatar, a.workers)
    else:
        fit(a.frames, a.labels, a.out, a.name, a.steps)
