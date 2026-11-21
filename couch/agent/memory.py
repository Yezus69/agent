import numpy as np
import torch
import torch.nn.functional as F

CELLS = np.array([12, 22, 24, 14, 4, 2, 0, 10, 20])
ACTIONS = len(CELLS) * 2
PD = 256
WILD = 0.1


def cell_class(stick):
    i, j = stick % 5 - 2, stick // 5 - 2
    i, j = np.clip(i * 2, -2, 2), np.clip(j * 2, -2, 2)
    full = (j + 2) * 5 + (i + 2)
    lut = np.full(25, -1, np.int64)
    lut[CELLS] = np.arange(len(CELLS))
    return lut[full]


class Place:
    def __init__(self, path, device):
        v = torch.load(path, map_location=device, weights_only=False)
        self.c, self.mean, self.proj, self.k = v["centroids"].float(), v["mean"].float(), v["proj"].float(), v["k"]

    @torch.no_grad()
    def __call__(self, tok):
        t = F.normalize(tok.reshape(len(tok), -1, tok.shape[-1]).float(), dim=-1)
        m = F.one_hot((t @ self.c.T).argmax(-1), self.k).float()
        v = F.normalize(torch.einsum("bnk,bnd->bkd", m, t) - m.sum(1)[..., None] * self.c[None], dim=-1).flatten(1)
        v = F.normalize(torch.sign(v) * v.abs().sqrt(), dim=-1)
        return F.normalize((v - self.mean) @ self.proj, dim=-1)


class Memory:
    def __init__(self, device, k=32, near=0.5, explore=WILD, seed=0, best=True):
        self.dev, self.k, self.near, self.explore, self.best = torch.device(device), k, near, explore, best
        self.keys = None
        self.rng = np.random.default_rng(seed)
        self.used = self.asked = 0

    def load(self, s):
        self.keys = None
        self.keys = s["keys"].to(self.dev).half()
        self.act = s["act"].to(self.dev).long()
        self.ret = s["ret"].to(self.dev).float()

    @torch.no_grad()
    def choose(self, place, ask):
        out = np.full(len(place), -1, np.int64)
        rows = np.flatnonzero(ask)
        if self.keys is None or not len(rows) or len(self.keys) < 4 * self.k:
            return out
        self.asked += len(rows)
        q = place[torch.as_tensor(rows, device=self.dev)].float()
        sim, idx = torch.cat([q @ self.keys[i:i + (1 << 18)].float().T for i in range(0, len(self.keys), 1 << 18)], 1).topk(self.k, dim=-1)
        act, ret = self.act[idx], self.ret[idx]
        one = F.one_hot(act, ACTIONS).float() * (sim > self.near)[..., None].float()
        count = one.sum(1)
        if self.best:
            q = torch.where(one > 0, ret[..., None], torch.full_like(one, -1e9)).max(1).values
            need = 1
        else:
            q = (one * ret[..., None]).sum(1) / count.clamp(min=1)
            need = 2
        q = torch.where(count >= need, q, torch.full_like(q, -1e9))
        best = q.argmax(-1).cpu().numpy()
        ok = (count >= need).any(-1).cpu().numpy()
        out[rows[ok]] = best[ok]
        self.used += int(ok.sum())
        return out

    @torch.no_grad()
    def nearest(self, place, rows):
        out = np.zeros(len(place), np.float32)
        if self.keys is None or not len(rows) or len(self.keys) < 4 * self.k:
            return None
        r = torch.as_tensor(rows, device=self.dev)
        out[rows] = torch.cat([(place[r].half() @ self.keys[i:i + (1 << 20)].T).max(-1).values[:, None] for i in range(0, len(self.keys), 1 << 20)], 1).max(-1).values.float().cpu().numpy()
        return out

    def wild(self, best):
        return np.where((best >= 0) & (self.rng.random(len(best)) < self.explore), self.rng.integers(ACTIONS, size=len(best)), best)


def pads_of(choice, nb):
    pad = np.zeros((len(choice), 1 + nb), np.uint8)
    pad[:, 0] = CELLS[choice % len(CELLS)]
    pad[:, 1] = choice // len(CELLS)
    return pad


@torch.no_grad()
def build(net, tapes, cur, device, horizon=1200, gamma=0.999, per_tape=600000, hurt_window=30, hurt_price=2.0):
    keys, acts, rets = [], [], []
    mean = max(cur.get("mean") or 1e-8, 1e-8)
    for tp in tapes:
        if not isinstance(tp.place, np.memmap):
            continue
        lo, hi = max(0, tp.t - tp.c + 1), int(tp.ready(0).min())
        lo = max(lo, hi - per_tape // max(tp.n, 1) * 4)
        if hi - lo <= horizon:
            continue
        r = np.arange(lo, hi) % tp.c
        lit, ok, lid, fresh, cut = (np.asarray(getattr(tp, k)[r]) for k in ("lit", "ok", "lid", "fresh", "cut"))
        rew = np.asarray(tp.rew[r]).astype(np.float64)
        if cur.get("discovery") == "retrieval":
            nov = np.nan_to_num(np.asarray(tp.nov[r]).astype(np.float32)) * np.asarray(tp.quiet[r]) if isinstance(tp.nov, np.memmap) else np.zeros(lit.shape, np.float32)
        else:
            e = torch.as_tensor(np.asarray(tp.e[r]), device=device)
            nov = torch.cat([net.nov(e[i:i + 2048].reshape(-1, e.shape[-1])).reshape(-1, tp.n) for i in range(0, len(e), 2048)]).cpu().numpy()
            if cur.get("quiet_gate"):
                nov = nov * np.asarray(tp.quiet[r])
        n = (np.clip(nov / mean - 1.0, 0.0, 10.0) if cur.get("mean") else 0.0) * lit * np.where(np.asarray(tp.course[r]) == 1, cur.get("outside", 1.0), 1.0) + rew
        cont = (lid[1:] == lid[:-1]) & ~cut[:-1]
        R = np.zeros_like(n)
        acc = np.zeros(tp.n)
        for t in range(len(n) - 2, -1, -1):
            acc = np.where(cont[t], np.maximum(n[t + 1], gamma * acc), 0.0)
            R[t] = acc
        hurt = (np.asarray(tp.screen[r, :, 5]).astype(np.float64) if tp.screen is not None else np.zeros_like(n)) + 3.0 * cut
        pen = np.zeros_like(n)
        acc = np.zeros(tp.n)
        for t in range(len(n) - 2, -1, -1):
            acc = np.where(cont[t] | cut[t], hurt[t + 1] + np.where(cont[t], acc * (1 - 1 / hurt_window), 0.0), 0.0)
            pen[t] = acc
        R = R - hurt_price * pen
        ended = np.zeros(lid.shape, bool)
        ended[:-1] = (lid[1:] != lid[:-1]) | cut[:-1]
        idx = np.arange(len(lid))[:, None]
        last_end = np.where(ended, idx, -1).max(0)
        R[(idx >= len(lid) - horizon) & (idx > last_end[None, :])] = np.nan
        pad = np.asarray(tp.pad[r])
        cls = cell_class(pad[..., 0].astype(np.int64))
        a = cls + len(CELLS) * (pad[..., 1] == 1)
        m = fresh & lit & ok & (cls >= 0) & np.isfinite(R)
        tt, bb = np.nonzero(m)
        keys.append(torch.as_tensor(np.asarray(tp.place[r[tt], bb]), dtype=torch.float16))
        acts.append(torch.as_tensor(a[tt, bb], dtype=torch.int16))
        rets.append(torch.as_tensor(R[tt, bb], dtype=torch.float16))
    if not keys:
        return None
    return {"keys": torch.cat(keys), "act": torch.cat(acts), "ret": torch.cat(rets)}
