import numpy as np
import torch
import torch.nn.functional as F

CELLS = np.array([12, 22, 24, 14, 4, 2, 0, 10, 20])
ACTIONS = len(CELLS) * 2
PD = 256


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
    def __init__(self, device, k=32, near=0.5, explore=0.1, seed=0, best=True):
        self.dev, self.k, self.near, self.explore, self.best = torch.device(device), k, near, explore, best
        self.keys = None
        self.rng = np.random.default_rng(seed)
        self.used = self.asked = 0

    def load(self, s):
        self.keys = s["keys"].to(self.dev).float()
        self.act = s["act"].to(self.dev).long()
        self.ret = s["ret"].to(self.dev).float()

    @torch.no_grad()
    def choose(self, place, ask):
        out = np.full(len(place), -1, np.int64)
        rows = np.flatnonzero(ask)
        if self.keys is None or not len(rows) or len(self.keys) < 4 * self.k:
            return out
        self.asked += len(rows)
        sim, idx = (place[torch.as_tensor(rows, device=self.dev)] @ self.keys.T).topk(self.k, dim=-1)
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
        wild = self.rng.random(len(rows)) < self.explore
        best = np.where(wild, self.rng.integers(ACTIONS, size=len(rows)), best)
        out[rows[ok]] = best[ok]
        self.used += int(ok.sum())
        return out


def pads_of(choice, nb):
    pad = np.zeros((len(choice), 1 + nb), np.uint8)
    pad[:, 0] = CELLS[choice % len(CELLS)]
    pad[:, 1] = choice // len(CELLS)
    return pad


class Bank:
    def __init__(self, parts, device, every=8, chunk=1024):
        self.dev, self.chunk = device, chunk
        bt, bl, bk = [], [], []
        for ticks, life, place in parts:
            sel = np.arange(0, len(ticks), every)
            bt.append(np.repeat(ticks[sel], place.shape[1]))
            bl.append(life[sel].reshape(-1))
            bk.append(place[sel].reshape(-1, place.shape[-1]))
        o = np.argsort(np.concatenate(bt), kind="stable")
        self.t = torch.as_tensor(np.concatenate(bt)[o], device=device)
        self.l = torch.as_tensor(np.concatenate(bl)[o], device=device)
        self.k = F.normalize(torch.as_tensor(np.concatenate(bk)[o], device=device).float(), dim=-1).half()

    @torch.no_grad()
    def novelty(self, ticks, life, place):
        q = F.normalize(torch.as_tensor(place.reshape(-1, place.shape[-1]), device=self.dev).float(), dim=-1).half()
        qt, ql = np.repeat(ticks, place.shape[1]), torch.as_tensor(life.reshape(-1), device=self.dev)
        out = np.ones(len(q), np.float32)
        for i in range(0, len(q), self.chunk):
            nb = int(torch.searchsorted(self.t, int(qt[i:i + self.chunk].min())))
            if nb:
                sim = (q[i:i + self.chunk] @ self.k[:nb].T).masked_fill(ql[i:i + self.chunk, None] == self.l[None, :nb], -1)
                out[i:i + self.chunk] = (1 - sim.max(1).values.float()).clamp(min=0).cpu().numpy()
        return out.reshape(place.shape[:2])


def spans(tapes, horizon, per_tape):
    out = []
    for tp in tapes:
        lo, hi = max(0, tp.t - tp.c + 1), int(tp.ready(0).min())
        lo = max(lo, hi - per_tape // max(tp.n, 1) * 4)
        out.append((lo, hi) if isinstance(tp.place, np.memmap) and hi - lo > horizon else None)
    return out


def lives(ti, tp, lid):
    return ti * 10 ** 9 + np.arange(tp.n)[None] * 10 ** 6 + lid.astype(np.int64)


@torch.no_grad()
def build(net, tapes, cur, device, horizon=1200, gamma=0.999, per_tape=600000, hurt_window=30, hurt_price=2.0, novelty="familiarity"):
    keys, acts, rets = [], [], []
    mean = max(cur.get("mean") or 1e-8, 1e-8)
    sp = spans(tapes, horizon, per_tape)
    bank = None
    if novelty == "retrieval":
        parts = [(np.arange(lo, hi), lives(ti, tp, np.asarray(tp.lid[np.arange(lo, hi) % tp.c])), np.asarray(tp.place[np.arange(lo, hi) % tp.c]))
                 for ti, (tp, s) in enumerate(zip(tapes, sp)) if s is not None for lo, hi in [s]]
        bank = Bank(parts, device) if parts else None
    for ti, (tp, s) in enumerate(zip(tapes, sp)):
        if s is None:
            continue
        lo, hi = s
        r = np.arange(lo, hi) % tp.c
        lit, ok, lid, fresh, cut = (np.asarray(getattr(tp, k)[r]) for k in ("lit", "ok", "lid", "fresh", "cut"))
        rew = np.asarray(tp.rew[r]).astype(np.float64)
        if bank is None:
            e = torch.as_tensor(np.asarray(tp.e[r]), device=device)
            nov = torch.cat([net.nov(e[i:i + 2048].reshape(-1, e.shape[-1])).reshape(-1, tp.n) for i in range(0, len(e), 2048)]).cpu().numpy()
            scale = mean
        else:
            nov = bank.novelty(np.arange(lo, hi), lives(ti, tp, lid), np.asarray(tp.place[r]))
            scale = max(float(nov[lit].mean()) if lit.any() else 1.0, 1e-6)
        n = np.clip(nov / scale - 1.0, 0.0, 10.0) * lit * np.where(np.asarray(tp.course[r]) == 1, cur.get("outside", 1.0), 1.0) + rew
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
        R[-horizon:] = np.nan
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
