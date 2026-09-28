from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from couch.agent.ppo import kl, logp
from couch.agent.spot import GRID

W, H, BLK = 320, 240, 8


def frames(z, key="film"):
    off, jp = z[f"{key}_off"], z[f"{key}_jpg"]
    return [cv2.imdecode(np.frombuffer(bytes(jp[off[k]:off[k + 1]]), np.uint8), cv2.IMREAD_COLOR)[..., ::-1] for k in range(len(off) - 1)]


def blocks(a, b, dis):
    fl = dis.calc(a, b, None)
    return np.median(fl.reshape(H // BLK, BLK, W // BLK, BLK, 2).transpose(0, 2, 1, 3, 4).reshape(H // BLK, W // BLK, -1, 2), 2).astype(np.float16)


def extract(path, out, eyes, feet, net, batch=64, workers=12):
    z = np.load(path)
    if "film_jpg" not in z.files or len(z["film_tick"]) < 200 or np.any(np.diff(z["film_tick"]) != 1):
        return False
    fr = frames(z)
    toks, fb = [], []
    for s in range(0, len(fr), batch):
        x = np.stack(fr[s:s + batch])
        with torch.inference_mode():
            p, _ = eyes(x)
            toks.append(net.tokens(p).half().cpu().numpy())
            pf, base, _ = feet(p)
            fb.append(np.concatenate([base.float().cpu().numpy(), pf.float().cpu().numpy()[:, None]], 1))
    gray = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) for f in fr]
    with ThreadPoolExecutor(workers) as ex:
        back = list(ex.map(lambda t: blocks(gray[t + 1], gray[t], cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)), range(len(gray) - 1)))
    back.append(np.zeros_like(back[0]))
    dark = np.array([f[::8, ::8].mean() for f in fr], np.float32)
    np.savez(out, tok=np.concatenate(toks), feet=np.concatenate(fb).astype(np.float32), back=np.stack(back), pad=z["film_pad"].astype(np.int8),
             babble=z["film_babble"], dark=dark, goal=z["film_goal"] if "film_goal" in z.files else np.zeros((len(fr), 0), np.float32))
    return True


def collate(items, dev):
    T = max(len(x["tok"]) for x in items)
    out = {}
    for k in ("tok", "prev", "act", "vec", "heat", "on"):
        arr = [x[k] for x in items]
        pad = [np.concatenate([a, np.zeros((T - len(a),) + a.shape[1:], a.dtype)]) if len(a) < T else a for a in arr]
        out[k] = torch.as_tensor(np.stack(pad, 1), device=dev)
    out["valid"] = torch.as_tensor(np.stack([np.arange(T) < len(x["tok"]) for x in items], 1), device=dev)
    return out


def losses(net, prior, b, beta=1.0):
    T, B = b["tok"].shape[:2]
    net = net.branch if net.cfg["gate"] else net
    s, bt, _, _ = net(b["tok"].float(), b["prev"], b["vec"], torch.zeros(1, B, net.hdim, device=b["tok"].device), b["heat"])
    on = b["on"] & b["valid"]
    off = ~b["on"] & b["valid"]
    nll = -(logp(s, bt, b["act"][..., : 1 + len(net.buttons)]) * on).sum() / on.sum().clamp(min=1)
    with torch.no_grad():
        s0, b0, _, _ = prior(b["tok"].float(), b["prev"], None, torch.zeros(1, B, prior.hdim, device=b["tok"].device), None)
    k = (kl(s, bt, s0, b0) * off).sum() / off.sum().clamp(min=1)
    stick = (s.argmax(-1) == b["act"][..., 0]).float()
    return nll + beta * k, {"nll": float(nll), "kl": float(k), "acc": float((stick * on).sum() / on.sum().clamp(min=1))}


class Planned:
    def __init__(self, files, win=40, thr=0.5, dark=20.0):
        self.e = [dict(np.load(f)) for f in files]
        self.win, self.thr = win, thr
        self.ends = []
        for j, e in enumerate(self.e):
            g = e["goal"]
            if g.shape[1] < 5:
                continue
            on = (g[:, 0] >= 0) & (g[:, 3] >= 0) & (e["dark"] >= dark)
            on[: win + 1] = False
            self.ends += [(j, t) for t in np.flatnonzero(on)]

    def sample(self, rng, free=0.0):
        if rng.random() < free:
            j = int(rng.integers(len(self.e)))
            e = self.e[j]
            t1 = int(rng.integers(self.win + 1, len(e["pad"])))
            s = t1 - self.win + 1
            pad = e["pad"][s - 1:t1 + 1].astype(np.int64)
            return {"tok": e["tok"][s:t1 + 1], "prev": pad[:-1], "act": pad[1:], "vec": np.zeros((self.win, 16), np.float32), "heat": np.zeros((self.win,) + GRID, np.float32),
                    "on": np.zeros(self.win, bool), "feet": np.zeros((self.win, 2), np.float32)}
        j, t1 = self.ends[rng.integers(len(self.ends))]
        e = self.e[j]
        s = t1 - self.win + 1
        g = e["goal"][s:t1 + 1]
        pad = e["pad"][s - 1:t1 + 1].astype(np.int64)
        T = self.win
        vec, heat = np.zeros((T, 16), np.float32), np.zeros((T,) + GRID, np.float32)
        rr, cc = np.mgrid[: GRID[0], : GRID[1]]
        on = (g[:, 0] >= 0) & (g[:, 3] >= 0)
        age = 0
        for i in range(T):
            if not on[i]:
                age = 0
                continue
            age = age + 1 if i and on[i - 1] and abs(g[i, 0] - g[i - 1, 0]) < 40 and g[i, 2] == g[i - 1, 2] else 0
            vec[i, 0], vec[i, 1 + int(g[i, 2])] = 1.0, 1.0
            vec[i, 5], vec[i, 6] = np.clip((g[i, 0] - g[i, 3]) / 80, -3, 3), np.clip((g[i, 1] - g[i, 4]) / 80, -3, 3)
            vec[i, 7], vec[i, 8], vec[i, 9], vec[i, 10] = 1.0, age / 50, g[i, 0] / W, g[i, 1] / H
            heat[i] = np.exp(-((rr + 0.5 - g[i, 1] / 16) ** 2 + (cc + 0.5 - g[i, 0] / 16) ** 2) / (2 * 0.7 ** 2))
        return {"tok": e["tok"][s:t1 + 1], "prev": pad[:-1], "act": pad[1:], "vec": vec, "heat": heat, "on": on, "feet": g[:, 3:5]}
