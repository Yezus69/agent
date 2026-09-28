from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.ppo import kl, logp
from couch.agent.spot import GRID

W, H, BLK, TOP = 320, 240, 8, 40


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


def edges(col):
    c = col > 0
    return c & ~np.concatenate([[False], c[:-1]])


class Episodes:
    def __init__(self, files, thr=0.5, dark=20.0, air=10, land=8, kmin=5, kmax=40, warm=16, mix=0.5):
        self.mix = mix
        self.e = [dict(np.load(f)) for f in files]
        self.thr, self.dark, self.air, self.land, self.kmin, self.kmax, self.warm = thr, dark, air, land, kmin, kmax, warm
        self.ends, self.bends = [], []
        for j, e in enumerate(self.e):
            n = len(e["pad"])
            A, Z = edges(e["pad"][:, 1]), edges(e["pad"][:, 3])
            e["A"], e["Z"] = A, Z
            seen = e["feet"][:, 2] >= thr
            lastA = np.maximum.accumulate(np.where(A, np.arange(n), -999))
            lastZ = np.maximum.accumulate(np.where(Z, np.arange(n), -999))
            ok = seen & (np.arange(n) - lastA >= air) & (np.arange(n) - lastZ >= land) & (e["dark"] >= dark)
            ok[: warm + kmin + 1] = False
            self.ends += [(j, t) for t in np.flatnonzero(ok)]
            bab = np.convolve(e["babble"].astype(float), np.ones(kmax), "full")[:n] > 0
            self.bends += [(j, t) for t in np.flatnonzero(ok & bab)]

    def carry(self, e, t1, t0):
        pt, out = e["feet"][t1, :2].astype(np.float64), {t1: e["feet"][t1, :2].astype(np.float64)}
        rr, cc = np.mgrid[: H // BLK, : W // BLK]
        cy, cx = (rr + 0.5) * BLK, (cc + 0.5) * BLK
        for t in range(t1 - 1, t0 - 1, -1):
            if e["dark"][t] < self.dark:
                return None
            m = (np.abs(cx - pt[0]) <= 20) & (np.abs(cy - pt[1]) <= 20)
            for f in (e["feet"][t + 1], e["feet"][t]):
                if f[2] >= self.thr:
                    m &= ~((np.abs(cx - f[0]) <= 18) & (cy >= f[1] - 44) & (cy <= f[1] + 8))
            if m.sum() < 3:
                m = (np.abs(cx - pt[0]) <= 44) & (np.abs(cy - pt[1]) <= 44)
            pt = pt + np.median(e["back"][t][m].astype(np.float64), 0)
            if not (0 <= pt[0] < W and TOP <= pt[1] < H):
                return None
            out[t] = pt.copy()
        return out

    def verb(self, e, t0, t1):
        A = np.flatnonzero(e["A"][t0:t1])
        Z = np.flatnonzero(e["Z"][t0:t1])
        if any(((z - A) >= 2).any() and ((z - A) <= 12).any() for z in Z) and len(A):
            return 2
        return 1 if len(A) else 0

    def sample(self, rng, decoy=None):
        for _ in range(50):
            pool = self.bends if self.bends and rng.random() < self.mix else self.ends
            j, t1 = pool[rng.integers(len(pool))]
            e = self.e[j]
            k = int(rng.integers(self.kmin, self.kmax + 1))
            t0 = t1 - k
            if t0 - self.warm < 1:
                continue
            tr = self.carry(e, t1, t0)
            if tr is None:
                continue
            fd = np.hypot(*(tr[t0] - e["feet"][t0, :2])) if e["feet"][t0, 2] >= self.thr else 0.0
            if fd < 15:
                continue
            return self.pack(e, t0, t1, tr, self.verb(e, t0, t1), decoy)
        return None

    def pack(self, e, t0, t1, tr, verb, decoy=None):
        s = t0 - self.warm
        T = t1 - s
        tok = e["tok"][s:t1]
        pad = e["pad"][s - 1:t1].astype(np.int64)
        prev, act = pad[:-1], pad[1:]
        vec, heat, feet = np.zeros((T, 16), np.float32), np.zeros((T,) + GRID, np.float32), np.full((T, 2), np.nan, np.float32)
        rr, cc = np.mgrid[: GRID[0], : GRID[1]]
        fu, fv = np.nan, np.nan
        for t in range(s, t1):
            if e["feet"][t, 2] >= self.thr:
                fu, fv = e["feet"][t, 0], e["feet"][t, 1]
            feet[t - s] = fu, fv
            if t < t0:
                continue
            g = tr[t] if decoy is None else decoy[t - t0]
            i = t - s
            vec[i, 0], vec[i, 1 + verb] = 1.0, 1.0
            if np.isfinite(fu):
                vec[i, 5], vec[i, 6] = np.clip((g[0] - fu) / 80, -3, 3), np.clip((g[1] - fv) / 80, -3, 3)
            vec[i, 7], vec[i, 8], vec[i, 9], vec[i, 10] = float(e["feet"][t, 2] >= self.thr), (t - t0) / 50, g[0] / W, g[1] / H
            heat[i] = np.exp(-((rr + 0.5 - g[1] / 16) ** 2 + (cc + 0.5 - g[0] / 16) ** 2) / (2 * 0.7 ** 2))
        on = np.zeros(T, bool)
        on[t0 - s:] = True
        return {"tok": tok, "prev": prev, "act": act, "vec": vec, "heat": heat, "on": on, "verb": verb, "feet": feet, "track": np.array([tr[t] for t in range(t0, t1)])}

    def relabel(self, x, track):
        y = dict(x)
        y["vec"], y["heat"] = x["vec"].copy(), x["heat"].copy()
        rr, cc = np.mgrid[: GRID[0], : GRID[1]]
        on = np.flatnonzero(x["on"])
        for i, t in enumerate(on):
            g = track[min(i, len(track) - 1)]
            fu, fv = x["feet"][t]
            if np.isfinite(fu):
                y["vec"][t, 5], y["vec"][t, 6] = np.clip((g[0] - fu) / 80, -3, 3), np.clip((g[1] - fv) / 80, -3, 3)
            y["vec"][t, 9], y["vec"][t, 10] = g[0] / W, g[1] / H
            y["heat"][t] = np.exp(-((rr + 0.5 - g[1] / 16) ** 2 + (cc + 0.5 - g[0] / 16) ** 2) / (2 * 0.7 ** 2))
        return y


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
