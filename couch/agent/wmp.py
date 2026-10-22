import queue
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.crl import entarr, mlp
from couch.agent.motor import H, onehot
from couch.agent.wm import CTX, FACT, KS, L, WARM, WM, labels, stack
from couch.perception.entities import pack

GAMMA, NQ, QK, G = 0.99, 100, (20, 30, 50, 100), 5
ORDER = [1, 0, 2, 3]
STATS = ("p_dh", "p_md", "t_ms", "events")


def gfeat(foot, goal, has):
    f = torch.nan_to_num(foot[..., :2].float())
    has = has.float()
    return torch.cat([(goal.float() - f) / 100 * has[..., None], f / torch.tensor([160.0, 120.0], device=f.device) - 1, has[..., None]], -1)


def summary(mem):
    return torch.cat([mem[..., -1, :], mem.mean(-2)], -1).float()


class Actor(nn.Module):
    def __init__(self, factors=FACT, d=256, w=256):
        super().__init__()
        self.factors, P = list(factors), sum(factors)
        self.inp, self.cell, self.out, self.keep = mlp(2 * d + G, w, w), nn.GRUCell(P, w), nn.Linear(w, P), nn.Parameter(torch.zeros(len(factors)))
        self.register_buffer("fi", torch.repeat_interleave(torch.arange(len(factors)), torch.tensor(factors)))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def h0(self, s, g):
        return torch.tanh(self.inp(torch.cat([s, g], -1)))

    def logp(self, s, g, prev, chunk):
        N, C, T = chunk.shape[:3]
        h = self.h0(s, g).repeat_interleave(C, 0)
        ch = chunk.flatten(0, 1)
        x = onehot(torch.cat([prev.repeat_interleave(C, 0)[:, None], ch[:, :-1]], 1), self.factors)
        lg = []
        for t in range(T):
            h = self.cell(x[:, t], h)
            lg.append(self.out(h) + self.keep[self.fi] * x[:, t])
        lg = torch.stack(lg, 1).float()
        lp, ent, o = 0.0, 0.0, 0
        for j, k in enumerate(self.factors):
            ls = lg[..., o:o + k].log_softmax(-1)
            o += k
            lp = lp + ls.gather(-1, ch[..., j:j + 1].long())[..., 0]
            ent = ent - (ls.exp() * ls).sum(-1)
        return lp.sum(-1).view(N, C), ent.mean(-1).view(N, C)

    @torch.no_grad()
    def sample(self, s, g, prev, M, gen=None, T=H, temp=1.0):
        N, dev = len(s), s.device
        h = self.h0(s, g).repeat_interleave(M, 0)
        x = onehot(prev.repeat_interleave(M, 0), self.factors)
        out = torch.zeros(N * M, T, len(self.factors), dtype=torch.long, device=dev)
        for t in range(T):
            h = self.cell(x.to(h.dtype), h)
            lg = (self.out(h) + self.keep[self.fi] * x).float() / temp - torch.log(-torch.log(torch.rand(N * M, sum(self.factors), generator=gen, device=dev).clamp(1e-9, 1 - 1e-9)))
            o = 0
            for j, k in enumerate(self.factors):
                out[:, t, j] = lg[:, o:o + k].argmax(-1)
                o += k
            x = onehot(out[:, t], self.factors)
        return out.view(N, M, T, -1)


class Policy(nn.Module):
    def __init__(self, factors=FACT, d=256, w=256):
        super().__init__()
        self.cfg = {"factors": list(factors), "d": d, "w": w}
        self.actor, self.critic = Actor(factors, d, w), mlp(2 * d, w, 4)
        self.p_dh = self.p_md = self.t_ms = self.events = None
        self.wm_path, self.step = None, 0

    def save(self, path, **extra):
        torch.save({"cfg": self.cfg, "model": self.state_dict(), "stats": {k: getattr(self, k) for k in STATS}, "wm_path": self.wm_path, "step": self.step} | extra, str(path) + ".tmp")
        Path(str(path) + ".tmp").replace(path)

    @classmethod
    def load(cls, path, dev="cpu"):
        st = torch.load(path, map_location="cpu", weights_only=False)
        p = cls(**st["cfg"])
        p.load_state_dict(st["model"])
        for k, v in st.get("stats", {}).items():
            setattr(p, k, v)
        p.wm_path, p.step = st.get("wm_path"), st.get("step", 0)
        return p.to(dev).eval()


def roll(wm, mem, pads, ks):
    N, M, T = pads.shape[:3]
    h = wm.rd(mem.flatten(1))
    h0 = torch.tanh(wm.h0(h))[:, None].expand(-1, M, -1).reshape(1, N * M, -1).contiguous()
    o = wm.act(onehot(pads.flatten(0, 1), wm.factors).to(h0.dtype), h0)[0]
    z = o[:, [k - 1 for k in ks]] + wm.kemb[[KS.index(k) for k in ks]].to(o.dtype)
    hz = torch.cat([h.repeat_interleave(M, 0)[:, None].expand(-1, len(ks), -1).to(z.dtype), z], -1)
    foot = torch.stack([f(hz) for f in wm.footh]).view(-1, N, M, len(ks), 5)
    out = torch.stack([f(hz) for f in wm.outh]).view(-1, N, M, len(ks), 4)
    return hz.view(N, M, len(ks), -1), foot.float(), out.float()


def neutral(factors, dev):
    return torch.tensor([factors[0] // 2] + [0] * (len(factors) - 1), device=dev)


def place(cand, dl, T, factors):
    t = torch.arange(T, device=cand.device)
    src = t - dl[..., None]
    inside = (src >= 0) & (src < cand.shape[-2])
    got = cand.gather(-2, src.clamp(0, cand.shape[-2] - 1)[..., None].expand(*src.shape, cand.shape[-1]))
    return torch.where(inside[..., None], got, neutral(factors, cand.device))


def price_terms(wm, pol, mem, pads, foot0, goal, has, P, kend, tcost, ks=(5, 10, 20), ref=None):
    N, M, T = pads.shape[:3]
    kmax = int(kend.max()) if torch.is_tensor(kend) else int(kend)
    kk = [k for k in KS if k <= kmax]
    kend = torch.as_tensor(kend, device=pads.device).expand(N, M)
    hz, fo, out = roll(wm, mem, pads, kk)
    kt = torch.tensor(kk, device=pads.device, dtype=torch.float32)
    je = (kt[None, None] < kend[..., None]).sum(-1)
    sel = torch.tensor([k in ks for k in kk], device=pads.device)[None, None] | (kt[None, None] > ks[-1])
    sel = sel & (kt[None, None] <= kend[..., None])
    dist = (foot0[None, :, None, None] + 60 * fo[..., :2] - goal[None, :, None, None]).norm(dim=-1)
    near = torch.where(sel[None], dist + tcost * kt, float("inf")).min(-1).values
    E = dist.shape[0]
    gc = (near + dist.gather(-1, je[None, ..., None].expand(E, N, M, 1))[..., 0]) * has.float()[None, :, None]
    p = torch.sigmoid(out.gather(-2, je[None, ..., None, None].expand(E, N, M, 1, 4))[..., 0, :])[..., ORDER]
    q = torch.sigmoid(pol.critic(hz.gather(2, je[..., None, None].expand(N, M, 1, hz.shape[-1]))[:, :, 0]).float())[..., ORDER][None]
    if ref is not None:
        q = torch.where(P[None, :, None] < 0, torch.minimum(q, q[:, :, [ref]]), q)
    w = p + (1 - p) * q
    c = gc + (P[None, :, None] * w).sum(-1)
    return c, {"gc": gc.mean(0), "p": p.mean(0), "q": q[0], "dis": (c[0] - c[-1]).abs()}


def cost(wm, pol, mem, pads, foot0, goal, has, P, kend=H, tcost=3.0, beta=1.0, ref=None):
    c, info = price_terms(wm, pol, mem, pads, foot0, goal, has, P, kend, tcost, ref=ref)
    return c.mean(0) + beta * info["dis"], info


def qlabels(e, stop, seg, pos, ks=QK, n=NQ, gamma=GAMMA):
    A, K = len(pos), len(ks)
    y, m = np.zeros((A, K, e.shape[1]), np.float32), np.zeros((A, K), np.float32)
    for a, p in enumerate(pos):
        p = int(p)
        for j, k in enumerate(ks):
            lo, hi = p + k, p + k + n
            if hi > len(e) - 1 or (stop[p + 1:lo + 1] | (seg[p + 1:lo + 1] != seg[p])).any():
                continue
            sl = slice(lo + 1, hi + 1)
            st = stop[sl] | (seg[sl] != seg[p])
            s0 = int(np.argmax(st)) + 1 if st.any() else 10 ** 6
            ev = e[sl].astype(bool)
            a0 = np.where(ev.any(0), ev.argmax(0) + 1, 10 ** 6)
            y[a, j] = np.where((a0 <= s0) & (a0 <= n), gamma ** np.minimum(a0, n), 0.0)
            m[a, j] = 1
    return y, m


def window(s, b, w0, pos):
    sl = slice(w0, w0 + L)
    e = s.evs[sl, b]
    y, gm = labels(e, s.ustop[sl, b], s.seg[sl, b], pos)
    qy, qm = qlabels(e, s.ustop[sl, b], s.seg[sl, b], pos)
    ent = np.zeros((L, 8, 11), np.float32)
    if s.ent is not None and w0 < len(s.ent):
        x = entarr(np.asarray(s.ent[w0:w0 + L, b]))
        ent[:len(x)] = x
    return {"tok": s.frames(b, w0, CTX, np.empty((CTX, 15, 20, 64), np.int8)), "pad": s.pad[w0 - 1:w0 + L, b].astype(np.int64), "foot": s.foot[sl, b].astype(np.float32), "ev": e.astype(np.float32),
            "ent": ent, "pos": np.asarray(pos, np.int64), "y": y, "gm": gm, "qy": qy, "qm": qm, "sensed": s.wsens.astype(np.float32)}


class Moments:
    def __init__(self, data, mix=(0.4, 0.2, 0.4), A=4, seed=0, threads=16):
        self.d, self.A, self.lock = data, A, threading.Lock()
        self.ev = []
        for s in data.src:
            r, b = np.nonzero(s.evs.any(-1))
            k = np.isin(b, s.bodies) & (r > WARM)
            self.ev.append(np.c_[r[k], b[k]])
        self.En = np.array([len(x) for x in self.ev], np.float64)
        mix = np.asarray(mix, np.float64) * [self.En.sum() > 0, data.Fn.sum() > 0, 1]
        self.mix, self.rng = mix / mix.sum(), np.random.default_rng(seed)
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(threads)

    def info(self):
        return {"events": int(self.En.sum()), "forced": int(self.d.Fn.sum()), "mix": self.mix.round(3).tolist()}

    def draw(self, rng):
        d = self.d
        for _ in range(200):
            kind = int(rng.choice(3, p=self.mix))
            if kind == 0:
                si = int(rng.choice(len(d.src), p=self.En / self.En.sum()))
                r, b = self.ev[si][rng.integers(len(self.ev[si]))]
                t = int(r) - int(rng.integers(1, CTX + 1))
            elif kind == 1:
                si = int(rng.choice(len(d.src), p=d.Fn / d.Fn.sum()))
                r, b = d.src[si].fx[rng.integers(len(d.src[si].fx))]
                t = int(r)
            else:
                si = int(rng.choice(len(d.src), p=d.U / d.U.sum()))
                s = d.src[si]
                b, t = int(rng.choice(s.bodies)), int(rng.integers(CTX, s.R - CTX))
            s, b = d.src[si], int(b)
            p = int(rng.integers(WARM, CTX))
            if d.valid(s, b, t - p):
                pos = np.sort(np.r_[p, rng.integers(WARM, CTX, self.A - 1)])
                return kind, s, b, t - p, pos
        raise RuntimeError("no valid window")

    def one(self, seed):
        rng = np.random.default_rng(seed)
        kind, s, b, w0, pos = self.draw(rng)
        return window(s, b, w0, pos) | {"kind": np.int64(kind)}

    def batch(self, B):
        with self.lock:
            seeds = self.rng.integers(2 ** 63, size=B)
        return stack(list(self.pool.map(self.one, seeds)))

    def stream(self, B, depth=4, workers=2):
        q = queue.Queue(depth)

        self.alive = True

        def fill():
            while self.alive:
                bt = self.batch(B)
                while self.alive:
                    try:
                        q.put(bt, timeout=1)
                        break
                    except queue.Full:
                        pass

        for _ in range(workers):
            threading.Thread(target=fill, daemon=True).start()
        return q


def tally(src):
    n, f = (sum(s.dh[i] for s in src) for i in (0, 1))
    nm, fm = (sum(s.dm[i] for s in src) for i in (0, 1))
    tm = [t for s in src for t in s.tm]
    return {"p_dh": f / n if n else 0.0, "p_md": fm / nm if nm else 0.0, "t_ms": float(np.median(tm)) if tm else None, "events": [sum(s.count[i] for s in src) for i in range(4)]}


EVCOL = {("ev", 1): 0, ("ev", 2): 1, ("ev", 128): 2, ("ms", 1): 3}


class Belief:
    def __init__(self, n, factors, dev, ctx=CTX):
        self.n, self.ctx, self.factors, self.dev = n, ctx, list(factors), dev
        self.tok = torch.zeros(n, ctx, 15, 20, 64, dtype=torch.int8, device=dev)
        self.pad = torch.zeros(n, ctx, len(factors), dtype=torch.long, device=dev)
        self.foot, self.ev, self.ent = torch.zeros(n, ctx, 5, device=dev), torch.zeros(n, ctx, 4, device=dev), torch.zeros(n, ctx, 8, 11, device=dev)
        self.now, self.last = torch.zeros(n, 4, device=dev), neutral(factors, dev).expand(n, -1).clone()
        self.len, self.head = 0, 0

    def mark(self, i, back, bit, col="ev"):
        for (c, b), j in EVCOL.items():
            if c == col and bit & b:
                if back <= 0:
                    self.now[i, j] = 1
                elif back <= self.len:
                    self.ev[i, (self.head - back) % self.ctx, j] = 1

    def push(self, tok, foot, pads, ent=None):
        h = self.head
        self.tok[:, h], self.foot[:, h], self.pad[:, h], self.ev[:, h] = tok.to(self.dev), foot.float().to(self.dev), self.last, self.now
        self.ent[:, h] = 0 if ent is None else torch.from_numpy(entarr(pack(np.asarray(ent, np.float32)))).to(self.dev)
        self.now, self.last = torch.zeros_like(self.now), torch.tensor(np.asarray(pads), dtype=torch.long, device=self.dev)
        self.head, self.len = (h + 1) % self.ctx, min(self.len + 1, self.ctx)

    def order(self):
        t = torch.arange(self.ctx, device=self.dev)
        return (self.head - self.len + (t - (self.ctx - self.len)).clamp_min(0)) % self.ctx

    def mem(self, wm, rows, tok, foot, ent=None):
        r = torch.as_tensor(np.asarray(rows), device=self.dev).long()
        e = torch.zeros(len(r), 8, 11, device=self.dev) if ent is None else torch.from_numpy(entarr(pack(np.asarray(ent, np.float32)))).to(self.dev)
        cur = (tok.to(self.dev), self.last[r], foot.float().to(self.dev), self.now[r], e)
        ring = (self.tok, self.pad, self.foot, self.ev, self.ent)
        o = self.order()[None, 1:]
        x = [c[:, None].expand(-1, self.ctx, *c.shape[1:]) if not self.len else torch.cat([m[r[:, None], o], c[:, None]], 1) for m, c in zip(ring, cur)]
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=self.tok.is_cuda):
            return wm.encode(*x)[:, -1]


def load(wm_path, pol_path, dev):
    pol = Policy.load(pol_path, dev)
    wm = WM.load(wm_path or pol.wm_path, dev)
    for p in list(wm.parameters()) + list(pol.parameters()):
        p.requires_grad_(False)
    return wm, pol
