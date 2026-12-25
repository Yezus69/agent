"""The eyes go on learning in the games that are played: how far everything is, how the camera moves, where the body stands and how fast it goes. The games tell afterwards what was true.
The learner does this between its steps (yard/learn.py). From stored stretches alone: python -m yard.seeing out.pt shelf.pkl .. --minutes 10"""
import argparse
import pickle
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from yard.sight import ASINH, SINH, again, ray_of, swing, uv_of

FAR = 300  # body heights: beyond it is sky


def truth_of(s):
    """What was true in a stretch, as the eyes are asked for it: right, forward and up of the picture's heading, body heights, radians, a turn to the left being more"""
    cam, tall = s["cam"].astype(np.float64), s["tall"][:, None]
    right, front, at, wide = cam[:, :3], -cam[:, 6:9], cam[:, 9:12], np.radians(cam[:, 12])
    f = front[:, [0, 2]] / np.linalg.norm(front[:, [0, 2]], axis=1, keepdims=True).clip(1e-6)
    seen = lambda v: np.stack([f[:, 0] * v[:, 2] - f[:, 1] * v[:, 0], f[:, 0] * v[:, 0] + f[:, 1] * v[:, 2], v[:, 1]], -1)
    pitch = np.arcsin(front[:, 1].clip(-1, 1))
    roll = np.arctan2(right[:, 1] / np.cos(pitch).clip(1e-3), seen(right)[:, 0])
    old, y, x = np.concatenate([f[:1], f[:-1]]), (0.5 - (np.arange(15) + 0.5) / 15) * 2, ((np.arange(20) + 0.5) / 20 - 0.5) * 8 / 3
    slant = np.sqrt(1 + (np.tan(wide / 2)[:, None, None] * np.sqrt(y[:, None] ** 2 + x[None] ** 2)) ** 2)
    out = dict(tilt=np.stack([pitch, roll, wide], -1), feet=seen(s["me"] - at) / tall, speed=seen(s["speed"]) / tall, ground=s["ground"], step=seen(np.diff(at, axis=0, prepend=at[:1])) / tall,
               turn=np.arctan2(old[:, 1] * f[:, 0] - old[:, 0] * f[:, 1], (old * f).sum(1)), far=(s["deep"] * slant / tall[:, :, None]).reshape(len(cam), -1), still=s["still"], pad=np.concatenate([np.zeros((1, 5)), s["press"][:-1, [0, 1, 4, 5, 10]]]))
    return {k: np.nan_to_num(v.astype(np.float32)) for k, v in out.items()}


def batch(pick, dev, hands):
    """Stretches of one length -> pictures and truths on the card"""
    pics = list(hands.map(lambda j: cv2.imdecode(j, 1)[..., ::-1], [j for s in pick for j in s["jpg"]]))
    b = [truth_of(s) for s in pick]
    return torch.from_numpy(np.stack(pics)).unflatten(0, (len(pick), -1)).to(dev), {k: torch.from_numpy(np.stack([q[k] for q in b])).to(dev) for k in b[0]}


def flow_of(core, b):
    """Where on the picture before each patch truly was: (n, T, patches, 3), the last 0 where that is not known: sky, a cut, hidden before, moving by itself"""
    now = ray_of(core.spots, b["tilt"][..., None, :]) * b["far"][..., None]
    was = swing(now + b["step"][..., None, :], -b["turn"][..., None])[:, 1:]
    uv, dist = uv_of(was, b["tilt"][:, :-1, None]), was.norm(dim=-1)
    ahead = (F.normalize(was, dim=-1) * ray_of(torch.full_like(uv, 0.5), b["tilt"][:, :-1, None])).sum(-1)
    there = F.grid_sample(b["far"][:, :-1].flatten(0, 1).unflatten(-1, core.grid)[:, None], uv.flatten(0, 1)[:, :, None] * 2 - 1, mode="nearest", align_corners=False)[:, 0, :, 0].unflatten(0, dist.shape[:2])
    ok = (b["still"][:, 1:] > 0) & (b["far"][:, 1:] > 0.05) & (b["far"][:, 1:] < FAR) & (ahead > 0.2) & ((uv > 0) & (uv < 1)).all(-1) & ((there / dist - 1).abs() < 0.15) & (b["step"][:, 1:].norm(dim=-1) < 3)[..., None]
    out = torch.cat([torch.nan_to_num(uv).clamp(0, 1), ok[..., None].float()], -1)
    return torch.cat([torch.zeros_like(out[:, :1]), out], 1)


def lesson(core, z, b):
    """-> how far off the eyes are in each thing (to be made small), and what they said of the way"""
    n, T = z.shape[:2]
    with torch.autocast("cuda", torch.bfloat16):
        v, _, *now = core.view(z)
        was = [torch.cat([x[:, :1], x[:, :-1]], 1) for x in now]
        with torch.autocast("cuda", enabled=False):
            flow = flow_of(core, b)
        ctx, way, lost, _ = again(lambda *x: core.moved(*x[:-1], None, x[-1]), *(x.flatten(0, 1) for x in (v, *now, *was, flow)), piece=128)
        t, way = torch.arange(T, device=z.device), way.unflatten(0, (n, T))
        _, o = core.feel(b["pad"], ctx, now[3], way, t, t, (t[:, None] >= t[None])[None, None, None])
        still = core.still(v.float())[..., 0]
    far, lens = now[2:]
    part = lambda x, m: (x * m).sum() / m.sum().clamp_min(1)
    off = lambda k, s=0.5: (o[k] - ASINH(b[k], s)).abs()
    tilt = lambda x: ((x[..., :3] - b["tilt"]) * x.new_tensor([1, 1, 0.7])).abs().mean()
    on, true = ((b["far"] > 0.05) & (b["far"] < FAR)).float(), b["far"].clamp(0.05, FAR).log()
    go = (b["step"].norm(dim=-1) < 3).float()  # a new camera somewhere else is no motion
    go[:, 0] = 0  # the picture before the first is not here
    L = dict(far=part((far - true).abs(), on), size=0.5 * part((far.detach() + o["scale"][..., None] - true).abs(), on), tilt=2 * tilt(o["tilt"]), lens=tilt(lens), feet=0.5 * off("feet").mean(), speed=0.3 * off("speed", 1.0).mean(),
             ground=0.1 * F.binary_cross_entropy_with_logits(o["ground"], b["ground"]), step=0.4 * part(off("step", 0.1).mean(-1), go), turn=0.2 * part(off("turn", 0.02), go), way=0.4 * part((way[..., :3] - ASINH(b["step"], 0.1)).abs().mean(-1), go),
             veer=0.2 * part((way[..., 3] - ASINH(b["turn"], 0.02)).abs(), go), still=0.1 * part(F.binary_cross_entropy_with_logits(still, b["still"], reduction="none"), on), flow=0.15 * lost.mean())
    return L, o


@torch.no_grad()
def lost_way(o, b):
    """By its own feeling, how far from the truth it thinks it is after one, three and six seconds: degrees turned, and body heights beside those truly gone"""
    first = torch.zeros_like(b["turn"], dtype=torch.bool)
    first[:, 0] = True
    path = lambda turn, step: (A := (turn * ~first).cumsum(1), swing(step * ~first[..., None], -A).cumsum(1))
    (a, p), (A, P) = path(SINH(o["turn"].float(), 0.02), SINH(o["step"].float(), 0.1)), path(b["turn"], b["step"])
    # the feet: where the body is, not the camera
    p, P = p + swing(SINH(o["feet"].float()), -a), P + swing(b["feet"], -A)
    out = {}
    for k in (10, 30, 60):
        gone, felt = swing(P[:, k:] - P[:, :-k], A[:, :-k]), swing(p[:, k:] - p[:, :-k], a[:, :-k])
        e = a[:, k:] - a[:, :-k] - (A[:, k:] - A[:, :-k])
        out[f"{k // 10} s: degrees off"] = torch.rad2deg(torch.atan2(e.sin(), e.cos()).abs()).flatten()
        out[f"{k // 10} s: heights off"], out[f"{k // 10} s: heights gone"] = (felt - gone)[..., :2].norm(dim=-1).flatten(), gone[..., :2].norm(dim=-1).flatten()
    out["how far, off by"] = (((SINH(o["feet"].float()) - b["feet"]).norm(dim=-1)) / b["feet"].norm(dim=-1).clamp_min(0.5)).flatten()
    return out


def main():
    from yard.learn import EYES, KEEP, Eyes

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("shelves", nargs="+", type=Path)
    p.add_argument("--eyes", default=EYES)
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--rate", type=float, default=2e-4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--card", type=int, default=2)
    p.add_argument("--apart", default="drowned_keys,errand_town,red_ridge", help="games never learned from")
    a = p.parse_args()
    dev, S, r, hands = f"cuda:{a.card}", [], random.Random(0), ThreadPoolExecutor(8)
    for f in a.shelves:
        x = pickle.load(open(f, "rb"))
        S += [s for s in (x["stretches"] if isinstance(x, dict) else x) if "deep" in s and len(s["jpg"]) == 96]
    away = a.apart.split(",")
    new = [s for s in S if s["game"] in away or s["seed"] % KEEP == 0]
    old = defaultdict(list)
    [old[s["game"]].append(s) for s in S if not (s["game"] in away or s["seed"] % KEEP == 0)]
    print(len(S), "stretches,", len(new), "of them only to see whether it holds;", {g: len(d) for g, d in old.items()}, flush=True)
    eyes = Eyes(a.eyes, dev)
    core, retina = eyes.core, eyes.retina
    look = lambda rgb: torch.cat([retina(x) for x in rgb.flatten(0, 1).split(192)]).clone().unflatten(0, rgb.shape[:2])
    P = [q for q in core.parameters()]
    opt = torch.optim.AdamW([dict(params=[q for q in P if q.ndim > 1], weight_decay=0.02), dict(params=[q for q in P if q.ndim <= 1], weight_decay=0.0)], lr=a.rate, betas=(0.9, 0.98), fused=True)

    def exam(D, name):
        got, L_ = defaultdict(list), defaultdict(list)
        with torch.no_grad():
            for i in range(0, len(D) // a.batch * a.batch, a.batch):
                rgb, b = batch(D[i : i + a.batch], dev, hands)
                L, o = lesson(core, look(rgb), b)
                [L_[k].append(float(v)) for k, v in L.items()]
                [got[k].append(v.cpu()) for k, v in lost_way(o, b).items()]
        print(name, {k: round(float(torch.cat(v).median()), 3) for k, v in got.items()}, {k: round(float(np.mean(v)), 3) for k, v in L_.items()}, flush=True)

    r.shuffle(new)
    new = {"of games never learned from": [s for s in new if s["game"] in away][:48], "of other lives": [s for s in new if s["game"] not in away][:48]}
    [exam(D, "before, " + k) for k, D in new.items() if len(D) >= a.batch]
    t0, step, seen, games = time.time(), 0, defaultdict(list), list(old)
    while (gone := (time.time() - t0) / (60 * a.minutes)) < 1:
        rgb, b = batch([r.choice(old[r.choice(games)]) for _ in range(a.batch)], dev, hands)
        L, _ = lesson(core, look(rgb), b)
        opt.zero_grad(set_to_none=True)
        sum(L.values()).backward()
        for g in opt.param_groups:
            g["lr"] = a.rate * min(1, (step + 1) / 50) * (0.05 + 0.95 * (1 - gone))
        if torch.isfinite(size := torch.nn.utils.clip_grad_norm_([q for q in P if q.grad is not None], 1.0)):
            opt.step()
        step += 1
        [seen[k].append(float(v)) for k, v in L.items()]
        if step % 100 == 0:
            print(step, round(time.time() - t0), "s", {k: round(float(np.mean(v)), 3) for k, v in seen.items()}, "size", round(float(size), 2), flush=True)
            seen.clear()
    [exam(D, "after, " + k) for k, D in new.items() if len(D) >= a.batch]
    ck = torch.load(a.eyes, map_location="cpu", weights_only=False)
    torch.save(dict(ck, core={k: v.cpu() for k, v in core.state_dict().items()}), a.out)


if __name__ == "__main__":
    main()
