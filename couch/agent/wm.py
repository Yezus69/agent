import json
import math
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FACT = (25,) + (2,) * 8
TICK = 25 + 8
CAM = (3, 4, 5, 6)
NEUTRAL = (12,) + (0,) * 8
CLEAN = "/home/yezus/agent/runs/s5/learner/CLEAN_STORES.json"
HELD = ("run45", "run46")


def decode(t):
    return t.float() * (4 / 127)


def padvec(pad):
    return torch.cat([F.one_hot(pad[..., 0].long(), 25).float(), pad[..., 1:].float()], -1)


def blocks(pad, k):
    B, T = pad.shape[:2]
    return padvec(pad[:, :T // k * k]).reshape(B, T // k, k * TICK)


def mlp(i, w, o, norm=nn.BatchNorm1d):
    return nn.Sequential(nn.Linear(i, w), norm(w), nn.GELU(), nn.Linear(w, o))


def rows(net, x):
    return net(x.reshape(-1, x.shape[-1])).view(*x.shape[:-1], -1)


class SIGReg(nn.Module):
    def __init__(self, knots=17, proj=1024):
        super().__init__()
        t = torch.linspace(0, 3, knots)
        w = torch.full((knots,), 2 * 3 / (knots - 1))
        w[[0, -1]] = 3 / (knots - 1)
        self.proj = proj
        self.register_buffer("t", t)
        self.register_buffer("phi", torch.exp(-t.square() / 2))
        self.register_buffer("w", w * torch.exp(-t.square() / 2))

    def forward(self, z):
        with torch.autocast(z.device.type, enabled=False):
            A = torch.randn(z.shape[-1], self.proj, device=z.device)
            x = (z.float() @ (A / A.norm(dim=0))).unsqueeze(-1) * self.t
            err = (x.cos().mean(-3) - self.phi).square() + x.sin().mean(-3).square()
            return ((err @ self.w) * z.shape[-2]).mean()


class Layer(nn.Module):
    def __init__(self, d, heads, dh, hid, drop):
        super().__init__()
        self.h, self.dh, self.drop = heads, dh, drop
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6), nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.qkv, self.out = nn.Linear(d, 3 * heads * dh, bias=False), nn.Linear(heads * dh, d)
        self.ff = nn.Sequential(nn.Linear(d, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, d), nn.Dropout(drop))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def split(self, x):
        return x.unflatten(-1, (self.h, self.dh)).transpose(-2, -3)

    def forward(self, x, c, past=None):
        s1, g1, b1, s2, g2, b2 = self.ada(c).chunk(6, -1)
        q, k, v = (self.split(y) for y in self.qkv(self.n1(x) * (1 + g1) + s1).chunk(3, -1))
        if past is None:
            a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0, is_causal=True)
            kv = (k, v)
        else:
            kp, vp, ks, vs = past
            ks, vs = (k, v) if ks is None else (torch.cat([ks, k], -2), torch.cat([vs, v], -2))
            sc = torch.cat([q @ kp.unsqueeze(1).transpose(-1, -2), q @ ks.transpose(-1, -2)], -1) / math.sqrt(self.dh)
            w = sc.float().softmax(-1).to(q.dtype)
            P = kp.shape[-2]
            a = w[..., :P] @ vp.unsqueeze(1) + w[..., P:] @ vs
            kv = (ks, vs)
        x = x + b1 * self.out(a.transpose(-2, -3).flatten(-2))
        return x + b2 * self.ff(self.n2(x) * (1 + g2) + s2), kv


class Model(nn.Module):
    def __init__(self, block=1, d=256, depth=6, heads=8, dh=64, hid=1024, drop=0.1, span=200, ctx=150, idm=5, lam=0.1, widm=1.0):
        super().__init__()
        self.cfg = {"block": block, "d": d, "depth": depth, "heads": heads, "dh": dh, "hid": hid, "drop": drop, "span": span, "ctx": ctx, "idm": idm, "lam": lam, "widm": widm}
        self.k, self.d, self.span, self.ctx, self.lam, self.widm = block, d, span, ctx, lam, widm
        self.m = max(1, idm // block)
        self.enc = nn.Sequential(nn.Conv2d(64, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 256, 3, 2, 1), nn.GELU(), nn.Conv2d(256, 256, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(256 * 20, d))
        self.proj, self.pproj = mlp(d, 2048, d), mlp(d, 2048, d)
        nn.init.zeros_(self.pproj[-1].weight)
        nn.init.zeros_(self.pproj[-1].bias)
        self.act = nn.Sequential(nn.Linear(block * TICK, 4 * d), nn.SiLU(), nn.Linear(4 * d, d))
        self.pos = nn.Parameter(torch.randn(span // block, d) * 0.02)
        self.layers = nn.ModuleList(Layer(d, heads, dh, hid, drop) for _ in range(depth))
        self.norm = nn.LayerNorm(d)
        self.idm = mlp(2 * d, 512, self.m * block * TICK, nn.LayerNorm)
        self.sig = SIGReg()

    def encode(self, tok):
        lead = tok.shape[:-3]
        x = self.enc(decode(tok.reshape(-1, 15, 20, 64)).permute(0, 3, 1, 2))
        return self.proj(x).view(*lead, self.d)

    def predict(self, z, a, start=0):
        x = z + self.pos[start:start + z.shape[1]]
        c = self.act(a)
        for l in self.layers:
            x = l(x, c)[0]
        return z + rows(self.pproj, self.norm(x))

    def prefix(self, z, a):
        x, c, kv = z + self.pos[:z.shape[1]], self.act(a), []
        for l in self.layers:
            x, p = l(x, c)
            kv.append(p)
        return kv

    def extend(self, kv, sfx, z, a, at):
        x, c, out = z + self.pos[at], self.act(a), []
        for l, (kp, vp), s in zip(self.layers, kv, sfx or [(None, None)] * len(self.layers)):
            x, p = l(x, c, (kp, vp, *s))
            out.append(p)
        return z + rows(self.pproj, self.norm(x)), out

    def imagine(self, z, a, plan, kv=None):
        N, P = z.shape[:2]
        if kv is None:
            kv = self.prefix(z[:, :-1], a[:, :P - 1]) if P > 1 else [(z.new_zeros(N, l.h, 0, l.dh), z.new_zeros(N, l.h, 0, l.dh)) for l in self.layers]
        S, K = plan.shape[1:3]
        x, sfx, out = z[:, -1:, None].expand(N, S, 1, -1), None, []
        for j in range(K):
            x, sfx = self.extend(kv, sfx, x, plan[:, :, j:j + 1], P - 1 + j)
            out.append(x)
        return torch.cat(out, 2)

    def rollout(self, z, a, fut):
        return self.imagine(z, a, fut[:, None])[:, 0]

    def inverse(self, z0, z1):
        return rows(self.idm, torch.cat([z0, z1], -1)).unflatten(-1, (self.m * self.k, TICK))

    def targets(self, pad, L):
        return pad.unfold(1, self.m * self.k, self.k)[:, :L].transpose(-1, -2)

    def loss(self, tok, pad):
        z = self.encode(tok)
        a = blocks(pad, self.k)
        z = z[:, ::self.k][:, :a.shape[1]]
        p = self.predict(z[:, :-1], a[:, :-1])
        pred = (p - z[:, 1:]).pow(2).mean()
        f = z.reshape(-1, self.d)
        n = min(128, len(f))
        sig = self.sig(f[torch.randperm(len(f), device=f.device)[:len(f) // n * n]].view(-1, n, self.d))
        lg = self.inverse(z[:, :-self.m], z[:, self.m:]).float()
        tgt = self.targets(pad, lg.shape[1])
        st = F.cross_entropy(lg[..., :25].flatten(0, -2), tgt[..., 0].flatten().long())
        bt = F.binary_cross_entropy_with_logits(lg[..., 25:], tgt[..., 1:].float())
        with torch.no_grad():
            acc = (lg[..., :25].argmax(-1) == tgt[..., 0]).float().mean()
            per = (z[:, :-1] - z[:, 1:]).pow(2).mean()
        return {"loss": pred + self.lam * sig + self.widm * (st + bt), "pred": pred, "sigreg": sig, "idm_stick": st, "idm_btn": bt, "idm_acc": acc, "persist": per, "std": z.float().std((0, 1)).mean()}


def view(root, col, dt, shape, n):
    p = Path(root) / col
    R = p.stat().st_size // (n * np.dtype(dt).itemsize * int(np.prod(shape)))
    return np.memmap(p, dt, "r", shape=(R, n, *shape))


class Store:
    def __init__(self, root, bodies=None):
        self.root = Path(root)
        self.n = json.load(open(self.root / "meta.json"))["n"]
        self.tok, self.pad = view(root, "tok.bin", np.int8, (15, 20, 64), self.n), view(root, "pad.bin", np.int8, (9,), self.n)
        tick, flag = view(root, "tick.bin", np.int64, (), self.n), view(root, "flag.bin", np.uint8, (), self.n)
        self.R = min(len(self.tok), len(self.pad), len(tick), len(flag))
        tick, flag, one = np.asarray(tick[:self.R]), np.asarray(flag[:self.R]) > 0, np.ones((1, self.n), bool)
        cut = np.r_[one, np.diff(tick, axis=0) != 1] | np.r_[one, flag[:-1]]
        if (self.root / "continuity_id.bin").exists():
            c = np.asarray(view(root, "continuity_id.bin", np.int64, (), self.n)[:self.R])
            cut |= np.r_[one, np.diff(c, axis=0) != 0]
        self.seg = np.cumsum(cut, 0, dtype=np.int32)
        self.bodies = np.arange(self.n) if bodies is None else np.asarray(bodies)
        self.fd = os.open(self.root / "tok.bin", os.O_RDONLY)

    def ok(self, t, b, T):
        return t >= 0 and t + T <= self.R and self.seg[t, b] == self.seg[t + T - 1, b]

    def window(self, t, b, T):
        out = np.empty((T, 15, 20, 64), np.int8)
        for i in range(T):
            out[i] = np.frombuffer(os.pread(self.fd, 19200, ((t + i) * self.n + b) * 19200), np.int8).reshape(15, 20, 64)
        return out, np.asarray(self.pad[t:t + T, b], np.int64)


def split(held=HELD, path=CLEAN, root="/home/yezus/agent"):
    tr, ho = [], []
    for s in json.load(open(path))["clean"]:
        (ho if any(f"/{h}/" in "/" + s["store"] + "/" for h in held) else tr).append(Path(root) / s["store"])
    return tr, ho


class Seqs:
    def __init__(self, roots, T=200, seed=0):
        self.src = [r if isinstance(r, Store) else Store(r) for r in roots]
        self.T, self.rng, self.lock = T, np.random.default_rng(seed), threading.Lock()
        self.w = np.array([s.R * len(s.bodies) for s in self.src], np.float64)
        self.w /= self.w.sum()
        self.cursor, self.pool = 0, ThreadPoolExecutor(32)

    def draw(self, rng, T):
        while True:
            s = self.src[rng.choice(len(self.src), p=self.w)]
            b, t = int(rng.choice(s.bodies)), int(rng.integers(0, s.R - T + 1))
            if s.ok(t, b, T):
                return s, t, b

    def sample(self, B, T=None, mix=None):
        T = T or self.T
        with self.lock:
            rng = np.random.default_rng(self.rng.integers(2 ** 63))
            self.cursor += B
        w = [self.draw(rng, T) for _ in range(B)]
        tok, pad = zip(*self.pool.map(lambda x: x[0].window(x[1], x[2], T), w))
        return {"tokens": torch.from_numpy(np.stack(tok)), "pad": torch.from_numpy(np.stack(pad))}

    def stream(self, B, T=None, depth=6, workers=3):
        q = queue.Queue(depth)

        def fill():
            while True:
                x = self.sample(B, T)
                q.put({k: v.pin_memory() for k, v in x.items()} if torch.cuda.is_available() else x)

        for _ in range(workers):
            threading.Thread(target=fill, daemon=True).start()
        return q
