import json
import math
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.crl import EF, NE, Source, entarr, entfeat, mlp
from couch.agent.motor import H, Store, decode, onehot

CTX, FUT = 150, 150
L = CTX + FUT
KS = (5, 10, 20, 30, 50, 100, 150)
WARM = 20
BLIND = 120
CD = 128
SKIP = ("scratch", "build", "fixture", "smoke", "pytest", "test_", "cells")
FACT = (25,) + (2,) * 8
MOVE = tuple(k + 1 for k in Store.SLOTS)
MSCALE = torch.linspace(8, 60, H)[list(Store.SLOTS)]


def stores(root="/home/yezus/agent/runs", factors=FACT):
    out = []
    for p in sorted(Path(root).rglob("store/meta.json")):
        if any(s in part for part in p.relative_to(root).parts for s in SKIP):
            continue
        try:
            m = json.load(open(p))
        except ValueError:
            continue
        tb = p.parent / "tok.bin"
        if m.get("factors") == list(factors) and m.get("stride", 1) == 1 and tb.exists() and tb.stat().st_size >= (L + 2) * m["n"] * 19200:
            out.append(p.parent)
    return out


def remapped(s):
    if s.map is None or s.R < L + 2:
        return np.zeros((0, 2), np.int64)
    out, w = [], np.arange(1, s.R - L + 1)
    for b in s.bodies:
        ok = (s.map[w + L - 1, b] > 0) & (s.cont[w - 1, b] == s.cont[w + L - 1, b])
        if s.bad is not None:
            c = np.r_[0, np.cumsum(s.bad[:, b])]
            ok &= c[w + L] == c[w - 1]
        out.append(np.c_[w[ok], np.full(ok.sum(), b)])
    return np.concatenate(out).astype(np.int64)


def factor(root, weight):
    r = "/" + str(root).strip("/") + "/"
    return float(np.prod([f for k, f in weight.items() if "/" + k.strip("/") + "/" in r]))


def prep(s):
    s.wsens = s.sensed[[1, 0, 2, 3]]
    ok = getattr(s, "ok", None)
    if ok is not None and ok.any():
        s.ms, s.wsens[3] = s.ms | ok, True
    s.evs = np.stack([s.hit, s.death, s.dealt, s.ms], -1) * s.wsens.astype(np.uint8)
    return s


def labels(e, stop, seg, pos, ks=KS):
    A, K = len(pos), len(ks)
    y = np.zeros((A, K, e.shape[1]), np.float32)
    g = np.zeros((A, K), np.float32)
    kk = np.asarray(ks)
    for a, p in enumerate(pos):
        p = int(p)
        sl = slice(p + 1, p + max(ks) + 1)
        st = stop[sl] | (seg[sl] != seg[p])
        s0 = int(np.argmax(st)) + 1 if st.any() else 10 ** 6
        ev = e[sl].astype(bool)
        a0 = np.where(ev.any(0), ev.argmax(0) + 1, 10 ** 6)
        y[a] = ((a0[None] <= kk[:, None]) & (a0[None] <= s0)).astype(np.float32)
        g[a] = seg[p + kk] == seg[p]
    return y, g


def fetch(s, b, w0, pos, ks=KS, swap=None):
    rows = slice(w0 - 1, w0 + L)
    pad = s.pad[rows, b].astype(np.int64)
    if swap is not None:
        pad = swap(pad)
    tok = s.frames(b, w0, CTX, np.empty((CTX, 15, 20, 64), np.int8))
    tg = np.empty((len(pos), len(ks), 15, 20, 64), np.int8)
    for a, p in enumerate(pos):
        for j, k in enumerate(ks):
            s.frames(b, w0 + int(p) + k, 1, tg[a, j:j + 1])
    sl = slice(w0, w0 + L)
    e = s.evs[sl, b]
    y, g = labels(e, s.ustop[sl, b], s.seg[sl, b], pos, ks)
    ent = np.zeros((L, 8, 11), np.float32)
    if s.ent is not None and w0 < len(s.ent):
        x = entarr(np.asarray(s.ent[w0:w0 + L, b]))
        ent[:len(x)] = x
    t = w0 + np.asarray(pos, np.int64)
    mv = np.asarray(s.y[t, b], np.float32) if s.labels else np.full((len(t), len(MOVE), 2), np.inf, np.float32)
    ok = np.isfinite(mv).all(-1) & (s.seg[t[:, None] + np.asarray(MOVE), b] == s.seg[t, b][:, None]) & (np.nan_to_num(s.foot[t, b, 2].astype(np.float32)) > 0.5)[:, None]
    mv[~ok] = np.nan
    return {"tok": tok, "tg": tg, "pad": pad, "foot": s.foot[sl, b].astype(np.float32), "ev": e.astype(np.float32), "ent": ent, "pos": np.asarray(pos, np.int64),
            "y": y, "gm": g, "sensed": s.wsens.astype(np.float32), "hasent": np.float32(s.ent is not None), "move": mv}


def anchors(rng, A, *req):
    req = list(dict.fromkeys(int(r) for r in req))
    return np.sort(np.r_[req, rng.integers(WARM, CTX, A - len(req))].astype(np.int64))


def stack(rows):
    return {k: torch.from_numpy(np.stack([r[k] for r in rows])) for k in rows[0]}


class Data:
    def __init__(self, roots, A=6, xp=4.0, seed=0, threads=24, log=print, remap=0.0, weight=None, blind=0.5):
        self.src, self.skipped, self.A, self.lock, self.remap, self.weight, self.blind = [], {}, A, threading.Lock(), remap, dict(weight or {}), blind
        for r in roots:
            try:
                s = prep(Source(r))
            except Exception as e:
                self.skipped[str(r)] = repr(e)
                log(f"skip {r}: {e!r}")
                continue
            if s.R < L + 2:
                continue
            fr, fb, _ = s.forced
            k = np.isin(fb, s.bodies) & (fr >= WARM + 1) & (fr + L < s.R)
            s.fx = np.c_[fr[k], fb[k]]
            s.rx = remapped(s)
            self.src.append(s)
        self.f = np.array([factor(s.root, self.weight) for s in self.src], np.float64)
        self.U = np.array([s.R * len(s.bodies) for s in self.src], np.float64) * self.f
        self.Fn = np.array([len(s.fx) for s in self.src], np.float64) * self.f
        self.Rn = np.array([len(s.rx) for s in self.src], np.float64) * self.f
        nu, nf = self.U.sum(), self.Fn.sum()
        self.pf = xp * nf / (nu + (xp - 1) * nf) if nf else 0.0
        self.pr = remap if self.Rn.sum() else 0.0
        self.rng = np.random.default_rng(seed)
        self.pool = ThreadPoolExecutor(threads)

    def mapped(self, s, b, w0):
        return s.map is not None and s.map[w0 + L - 1, b] > 0

    def shares(self, n=2000, seed=12345):
        rng, c, m = np.random.default_rng(seed), np.zeros(len(self.src)), 0
        for _ in range(n):
            si, s, b, w0, _ = self.draw(rng)
            c[si] += 1
            m += self.mapped(s, b, w0)
        return {str(self.src[i].root): round(c[i] / n, 4) for i in np.flatnonzero(c)}, round(m / n, 4)

    def info(self):
        sh, rm = self.shares() if self.src else ({}, 0.0)
        return {"stores": len(self.src), "frames": int(sum(s.R * s.n for s in self.src)), "train_frames": int(self.U.sum()), "forced": int(self.Fn.sum()), "p_forced": round(self.pf, 4), "blind": self.blind,
                "remap_share": self.remap, "p_remap": self.pr, "store_weight": self.weight, "remap_windows": int(sum(len(s.rx) for s in self.src)), "drawn_remapped": rm, "drawn_share": sh,
                "per_store": {str(s.root): {"rows": s.R, "n": s.n, "frames": s.R * s.n, "forced": len(s.fx), "sensed": s.sensed.tolist(), "ent": s.ent is not None, "maps": s.map is not None, "remap": len(s.rx), "weight": float(f)} for s, f in zip(self.src, self.f)},
                "skipped": self.skipped}

    def valid(self, s, b, w0):
        if w0 < 1 or w0 + L > s.R or s.cont[w0 - 1, b] != s.cont[w0 + L - 1, b]:
            return False
        return s.bad is None or not s.bad[w0 - 1:w0 + L, b].any()

    def draw(self, rng):
        if self.pr and rng.random() < self.pr:
            si = int(rng.choice(len(self.src), p=self.Rn / self.Rn.sum()))
            s = self.src[si]
            w0, b = (int(x) for x in s.rx[rng.integers(len(s.rx))])
            return si, s, b, w0, anchors(rng, self.A, CTX - 1)
        for _ in range(200):
            if rng.random() < self.pf:
                si = int(rng.choice(len(self.src), p=self.Fn / self.Fn.sum()))
                s = self.src[si]
                r, b = s.fx[rng.integers(len(s.fx))]
                p = int(rng.integers(WARM, CTX))
                w0, b = int(r) - p, int(b)
            else:
                si = int(rng.choice(len(self.src), p=self.U / self.U.sum()))
                s = self.src[si]
                b, w0, p = int(rng.choice(s.bodies)), int(rng.integers(1, s.R - L + 1)), CTX - 1
            if self.valid(s, b, w0) and not (self.pr and self.mapped(s, b, w0)):
                return si, s, b, w0, anchors(rng, self.A, p, CTX - 1)
        raise RuntimeError("no valid window")

    def one(self, seed):
        rng = np.random.default_rng(seed)
        si, s, b, w0, pos = self.draw(rng)
        m = int(math.exp(rng.uniform(0, math.log(BLIND + 1)))) if self.blind and rng.random() < self.blind else 0
        return fetch(s, b, w0, pos) | {"src": np.int64(si), "body": np.int64(b), "w0": np.int64(w0), "m": np.int64(m)}

    def batch(self, B):
        with self.lock:
            seeds = self.rng.integers(2 ** 63, size=B)
        return stack(list(self.pool.map(self.one, seeds)))

    def stream(self, B, depth=6, workers=3):
        q = queue.Queue(depth)

        def fill():
            while True:
                bt = self.batch(B)
                q.put({k: v.pin_memory() for k, v in bt.items()} if torch.cuda.is_available() else bt)

        for _ in range(workers):
            threading.Thread(target=fill, daemon=True).start()
        return q


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.n1, self.n2, self.qkv, self.o, self.ff = h, nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d), mlp(d, 4 * d, d)

    def forward(self, x):
        N, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(N, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(N, T, D))
        return x + self.ff(self.n2(x))


class Dec(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.qx, self.pos, self.nq, self.nm = h, nn.Linear(64, d), nn.Parameter(torch.randn(300, d) * 0.02), nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.o, self.n2, self.ff, self.out = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d), nn.LayerNorm(d), mlp(d, 2 * d, d), nn.Linear(d, 64)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x0, mem, z, bq=None):
        N, K, D = z.shape
        q = (self.qx(x0) + self.pos + (0 if bq is None else bq[:, None]))[:, None] + z[:, :, None]
        q = q.reshape(N * K, 300, D)
        m = torch.cat([mem[:, None].expand(-1, K, -1, -1), z[:, :, None]], 2).reshape(N * K, -1, D)
        hd = D // self.h
        qq = self.q(self.nq(q)).view(N * K, 300, self.h, hd).transpose(1, 2)
        k, v = self.kv(self.nm(m)).view(N * K, -1, 2, self.h, hd).permute(2, 0, 3, 1, 4)
        q = q + self.o(F.scaled_dot_product_attention(qq, k, v).transpose(1, 2).reshape(N * K, 300, D))
        q = q + self.ff(self.n2(q))
        return self.out(q).view(N, K, 300, 64)


def entraw(e):
    cls = F.one_hot((e[..., 1].long() - 1).clamp(0, 3), 4).to(e.dtype)
    return torch.cat([(e[..., :1] > 0).to(e.dtype), e[..., 2:3] / 160 - 1, e[..., 3:4] / 120 - 1, e[..., 4:5] / 160, e[..., 5:6] / 120, e[..., 6:8] / 8, e[..., 10:11], cls], -1)


ERAW = 12


class WM(nn.Module):
    def __init__(self, factors=FACT, ctx=CTX, d=256, slots=16, layers=6, heads=8, ens=2, mem=CTX, recur=0, move=0):
        super().__init__()
        self.cfg = {"factors": list(factors), "ctx": ctx, "d": d, "slots": slots, "layers": layers, "heads": heads, "ens": ens, "mem": mem} | ({"recur": recur} if recur else {}) | ({"move": move} if move else {})
        self.factors, self.mem, self.S, self.q, self.recur, self.move = list(factors), mem, slots, 0.5, bool(recur), bool(move)
        self.nt = slots + 2 + self.recur
        P = sum(factors)
        self.cell, self.cpos, self.sq = nn.Linear(64, d), nn.Parameter(torch.randn(300, d) * 0.02), nn.Parameter(torch.randn(slots, d) * 0.02)
        self.pool, self.pn = nn.MultiheadAttention(d, heads, batch_first=True), nn.LayerNorm(d)
        self.side, self.entin = mlp(P + 14, d, d), mlp((NE + 1) * EF, d, d)
        self.tpos, self.kind = nn.Parameter(torch.randn(ctx, d) * 0.02), nn.Parameter(torch.randn(slots + 2, d) * 0.02)
        self.blocks, self.norm = nn.ModuleList(Block(d, heads) for _ in range(layers)), nn.LayerNorm(d)
        self.h0, self.act, self.kemb = nn.Linear(d, d), nn.GRU(P, d, batch_first=True), nn.Parameter(torch.randn(len(KS), d) * 0.02)
        self.dec = nn.ModuleList(Dec(d, heads) for _ in range(ens))
        self.footh = nn.ModuleList(mlp(2 * d, d, 5) for _ in range(ens))
        self.outh = nn.ModuleList(mlp(2 * d, d, 4) for _ in range(ens))
        self.enth = nn.ModuleList(mlp(2 * d + ERAW, d, 3) for _ in range(ens))
        self.mtok, self.bemb, self.rd, self.dq = nn.Parameter(torch.randn(d) * 0.02), nn.Parameter(torch.randn(d) * 0.02), nn.Linear(self.nt * d, d), nn.Linear(1, d)
        nn.init.zeros_(self.rd.weight)
        nn.init.zeros_(self.rd.bias)
        with torch.no_grad():
            self.rd.weight[:, (slots + 1) * d:(slots + 2) * d] = torch.eye(d)
        if recur:
            self.rin, self.rec, self.rq = nn.Linear(3 * d, d), nn.GRU(d, d, batch_first=True), nn.ModuleList(nn.Linear(d, d) for _ in range(ens))
            for r in self.rq:
                nn.init.zeros_(r.weight)
                nn.init.zeros_(r.bias)
        self.cq, self.ck, self.ct = mlp(2 * d, d, CD), mlp(slots * d, d, CD), nn.Parameter(torch.tensor(math.log(10.0)))
        if move:
            self.memb, self.moveh = nn.Parameter(torch.randn(len(MOVE), d) * 0.02), nn.ModuleList(mlp(2 * d, d, 2) for _ in range(ens))
            for f in self.moveh:
                nn.init.zeros_(f[-1].weight)
                nn.init.zeros_(f[-1].bias)

    def slots(self, tok, blind=None):
        N, T = tok.shape[:2]
        x = self.cell(decode(tok).reshape(N * T, 300, 64)) + self.cpos
        if blind is not None:
            x = torch.where(blind.reshape(N * T, 1, 1), (self.mtok + self.cpos).to(x.dtype), x)
        q = self.sq.expand(N * T, -1, -1)
        return self.pn(self.pool(q, x, x, need_weights=False)[0] + q).view(N, T, self.S, -1)

    def encode(self, tok, prev, foot, ev, ent, blind=None):
        N, T = tok.shape[:2]
        sl, fin = self.slots(tok, blind), torch.isfinite(foot)
        if blind is not None:
            fin, ev, ent = fin & ~blind[..., None], ev * ~blind[..., None], ent * ~blind[..., None, None]
        side = self.side(torch.cat([onehot(prev, self.factors).to(sl.dtype), (torch.nan_to_num(foot) * fin).to(sl.dtype) / torch.tensor([320, 240, 1, 1, 1], device=foot.device, dtype=sl.dtype), fin.to(sl.dtype), ev.to(sl.dtype)], -1))
        if blind is not None:
            side = side + blind[..., None].to(side.dtype) * self.bemb.to(side.dtype)
        en = self.entin(entfeat(ent)[0].flatten(-2).to(sl.dtype))
        z = torch.cat([side[:, :, None], en[:, :, None], sl], 2) + self.kind + self.tpos[:T, None]
        z = z.reshape(N, T * (self.S + 2), -1)
        for b in self.blocks:
            z = b(z)
        z = self.norm(z).view(N, T, self.S + 2, -1)
        if self.recur:
            with torch.autocast(z.device.type, enabled=False):
                s = self.rec(self.rin(torch.cat([z[:, :, 2:].mean(2), z[:, :, 0], z[:, :, 1]], -1).float()))[0]
            z = torch.cat([z, s[:, :, None].to(z.dtype)], 2)
        return z

    def state(self, bt, shuffle=None):
        tok, pad, foot, ev, ent, pos = bt["tok"], bt["pad"], bt["foot"], bt["ev"], bt["ent"], bt["pos"]
        if shuffle is not None:
            pad = pad[shuffle]
        B, A = pos.shape
        ar = torch.arange(B, device=pos.device)[:, None]
        blind = None if bt.get("m") is None else torch.arange(CTX, device=pos.device)[None] >= (CTX - bt["m"])[:, None]
        if self.mem >= tok.shape[1]:
            h = self.encode(tok, pad[:, :CTX], foot[:, :CTX], ev[:, :CTX], ent[:, :CTX], blind)
            mem = h[ar, pos]
        else:
            idx = pos[..., None] + torch.arange(-self.mem + 1, 1, device=pos.device)
            idx = idx.clamp_min(0)
            g = lambda x: x[ar[..., None], idx].flatten(0, 1)
            mem = self.encode(g(tok), g(pad[:, :CTX]), g(foot[:, :CTX]), g(ev[:, :CTX]), g(ent[:, :CTX]), None if blind is None else g(blind))[:, -1].view(B, A, self.nt, -1)
        fut = pad[ar[..., None], pos[..., None] + 1 + torch.arange(FUT, device=pos.device)]
        return mem, fut

    def heads(self, mem, fut, x0, e0, stale=None):
        B, A = mem.shape[:2]
        h = self.rd(mem.flatten(0, 1).flatten(1))
        o = self.act(onehot(fut.flatten(0, 1), self.factors).to(h.dtype), torch.tanh(self.h0(h))[None].contiguous())[0]
        z = o[:, [k - 1 for k in KS]] + self.kemb.to(o.dtype)
        hz = torch.cat([h[:, None].expand(-1, len(KS), -1), z], -1)
        x0, e0, bq = decode(x0).reshape(B * A, 300, 64), e0.flatten(0, 1), None
        if stale is not None:
            st = stale.flatten().to(z.dtype)[:, None]
            bq = self.dq(st / BLIND) * (st > 0)
        mm, bqs = mem.flatten(0, 1), [bq] * len(self.dec)
        if self.recur:
            mm, bqs = mm[:, :-1], [(0 if bq is None else bq) + r(mm[:, -1]).to(z.dtype) for r in self.rq]
        out = {"grid": torch.stack([x0[:, None] + d(x0.to(z.dtype), mm, z, b) for d, b in zip(self.dec, bqs)], 1),
               "foot": torch.stack([f(hz) for f in self.footh], 1), "out": torch.stack([f(hz) for f in self.outh], 1), "hz": hz}
        if self.move:
            hm = torch.cat([h[:, None].expand(-1, len(MOVE), -1), o[:, [k - 1 for k in MOVE]] + self.memb.to(o.dtype)], -1)
            out["move"] = torch.stack([f(hm) for f in self.moveh], 1) * MSCALE.to(hm.device, hm.dtype)[:, None]
        er = entraw(e0).to(z.dtype)
        ehz = torch.cat([hz[:, :, None].expand(-1, -1, 8, -1), er[:, None].expand(-1, len(KS), -1, -1)], -1)
        out["ent"] = torch.stack([f(ehz) for f in self.enth], 1)
        return {k: v.view(B, A, *v.shape[1:]) for k, v in out.items()}

    def forward(self, bt, shuffle=None, fut=None):
        mem, f = self.state(bt, shuffle)
        B, A = bt["pos"].shape
        ar = torch.arange(B, device=mem.device)[:, None]
        pos = bt["pos"]
        x0, e0, src = bt["tok"][ar, pos], bt["ent"][ar, pos], None
        if bt.get("m") is not None:
            d = None
            if self.training:
                u = torch.rand(pos.shape, device=pos.device)
                d = torch.where(u < self.q, torch.exp(torch.rand(pos.shape, device=pos.device) * math.log(BLIND + 1)).long().clamp(1, BLIND), torch.zeros_like(pos))
            src = refidx(bt, d)
            x0, e0 = bt["tok"][ar, src], bt["ent"][ar, src]
        o = self.heads(mem, f if fut is None else fut, x0, e0, None if src is None else pos - src)
        if src is not None:
            o["src"] = src
        return o

    def keys(self, tg):
        with torch.no_grad():
            sl = self.slots(tg.flatten(0, 1))
        return F.normalize(self.ck(sl.flatten(-2)).float(), dim=-1).view(*tg.shape[:3], -1)

    def contrast(self, o, bt):
        B, A, K = bt["gm"].shape
        n = B * A * K
        q = F.normalize(self.cq(o["hz"]).float(), dim=-1).reshape(n, -1)
        k = self.keys(bt["tg"]).reshape(n, -1)
        dv = q.device
        with torch.autocast(dv.type, enabled=False):
            lg = q @ k.T * self.ct.float().clamp(max=math.log(100)).exp()
        win = torch.arange(B, device=dv).repeat_interleave(A * K)
        tid = (bt["pos"][..., None] + torch.tensor(KS, device=dv)).flatten()
        same, eye = win[:, None] == win[None], torch.eye(n, dtype=torch.bool, device=dv)
        dup = same & (tid[:, None] == tid[None]) & ~eye
        lg = lg.masked_fill(dup, float("-inf"))
        i = torch.arange(n, device=dv)
        ce = F.cross_entropy(lg, i, reduction="none")
        ok = (bt["gm"] > 0).flatten().float()
        loss = (ce * ok).sum() / ok.sum().clamp_min(1)
        with torch.no_grad():
            per = lambda x: ((x * ok).view(-1, K).sum(0) / ok.view(-1, K).sum(0).clamp_min(1))
            lw = lg.masked_fill(~same, float("-inf"))
            acc, tacc = (lg.argmax(-1) == i).float(), (lw.argmax(-1) == i).float()
            mi = (~dup).sum(-1).float().log() - ce.detach()
            tmi = (same & ~dup).sum(-1).float().log() - F.cross_entropy(lw, i, reduction="none")
        return {"ctr": loss, "acc": per(acc), "tacc": per(tacc), "mi": per(mi), "tmi": per(tmi), "tau": self.ct.detach().clamp(max=math.log(100)).exp().reciprocal()}

    def save(self, path, **extra):
        torch.save({"cfg": self.cfg, "model": self.state_dict()} | extra, path)

    @classmethod
    def load(cls, path, dev="cpu", **kw):
        st = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(**(st["cfg"] | kw))
        resume(m, None, st)
        m.step = st.get("step", -1)
        return m.to(dev).eval()


def grow(v, p):
    return F.pad(v, (0, p.shape[-1] - v.shape[-1])) if v.dim() == p.dim() > 0 and v.shape[:-1] == p.shape[:-1] and v.shape[-1] < p.shape[-1] else v


def resume(m, opt, st):
    ps = dict(m.named_parameters())
    m.load_state_dict({k: grow(v, ps[k]) if k in ps else v for k, v in st["model"].items()}, strict=False)
    if opt is not None and "opt" in st:
        names = list(ps)
        old = [n for n in names if n in st["model"]]
        o = dict(st["opt"])
        o["state"] = {names.index(old[i]): {k: grow(x, ps[old[i]]) for k, x in v.items()} for i, v in st["opt"]["state"].items()}
        o["param_groups"] = [dict(st["opt"]["param_groups"][0], params=list(range(len(names))))]
        opt.load_state_dict(o)
    return st.get("step", 0)


def gather(x, pos, ks=KS):
    B, A = pos.shape
    ar = torch.arange(B, device=pos.device)[:, None, None]
    return x[ar, pos[..., None] + torch.tensor(ks, device=pos.device)]


def refidx(bt, d=None):
    pos, m = bt["pos"], bt["m"]
    blind = pos >= (CTX - m)[:, None]
    src = torch.where(blind, (CTX - 1 - m).clamp_min(0)[:, None].expand_as(pos), pos)
    return src if d is None else torch.where(blind, src, (pos - d).clamp_min(0))


def entq(bt, src=None):
    src = refidx(bt) if src is None else src
    ar = torch.arange(len(src), device=src.device)[:, None]
    return bt["ent"][ar, src], src


def enttargets(bt, src=None):
    pos, gm = bt["pos"], bt["gm"]
    ar = torch.arange(len(pos), device=pos.device)[:, None]
    e0, src = entq(bt, src) if bt.get("m") is not None else (bt["ent"][ar, pos], pos)
    ek, e0k = gather(bt["ent"], pos), e0[:, :, None]
    ok0 = (e0[..., 0] > 0) & (e0[..., 1] != 1) & (e0[..., 10] > 0)
    gap = (pos[..., None] + torch.tensor(KS, device=pos.device) - src[..., None])[..., None]
    hit = (ek[..., 0] == e0k[..., 0]) & (ek[..., 10] > 0) & ((ek[..., 8] - e0k[..., 8] - gap).abs() <= 1) & ok0[:, :, None] & (gm[..., None] > 0)
    dxy = torch.stack([(ek[..., 2] - e0k[..., 2]) / 40, (ek[..., 3] - e0k[..., 3]) / 40], -1)
    return ok0, hit, dxy


def losses(o, bt):
    pos, gm, y = bt["pos"], bt["gm"], bt["y"]
    B, A = pos.shape
    E = o["grid"].shape[2]
    tg = decode(bt["tg"]).flatten(3, 4).float()
    w = gm[:, :, None, :]
    lg = (F.smooth_l1_loss(o["grid"].float(), tg[:, :, None].expand(-1, -1, E, -1, -1, -1), reduction="none").mean((-1, -2)) * w).sum() / (w.sum() * E).clamp_min(1)
    ar = torch.arange(B, device=pos.device)[:, None]
    f0, fk = bt["foot"][ar, pos], gather(bt["foot"], pos)
    v0 = torch.isfinite(f0).all(-1) & (f0[..., 2] > 0.5)
    vk = torch.isfinite(fk).all(-1) & (fk[..., 2] > 0.5)
    mxy = (v0[..., None] & vk & (gm > 0))[:, :, None].expand(-1, -1, E, -1)
    fo = o["foot"].float()
    dxy = torch.nan_to_num((fk[..., :2] - f0[..., None, :2]) / 60)
    lxy = (F.smooth_l1_loss(fo[..., :2], dxy[:, :, None].expand_as(fo[..., :2]), reduction="none").sum(-1) * mxy).sum() / mxy.sum().clamp_min(1)
    mv = (torch.isfinite(fk[..., 2]) & (gm > 0))[:, :, None].expand(-1, -1, E, -1)
    lv = (F.binary_cross_entropy_with_logits(fo[..., 2], torch.nan_to_num(fk[..., 2]).clamp(0, 1)[:, :, None].expand_as(fo[..., 2]), reduction="none") * mv).sum() / mv.sum().clamp_min(1)
    fk3 = torch.nan_to_num(fk)
    t3 = torch.stack([fk3[..., 3], fk3[..., 4], (1 - fk3[..., 3] - fk3[..., 4]).clamp_min(0)], -1).clamp_min(0)
    t3 = t3 / t3.sum(-1, keepdim=True).clamp_min(1e-6)
    l3 = torch.cat([fo[..., 3:5], torch.zeros_like(fo[..., :1])], -1).log_softmax(-1)
    ms = (vk & (gm > 0) & torch.isfinite(fk[..., 3:5]).all(-1))[:, :, None].expand(-1, -1, E, -1)
    ls = (-(t3[:, :, None] * l3).sum(-1) * ms).sum() / ms.sum().clamp_min(1)
    mo = bt["sensed"][:, None, None, None, :].expand(-1, A, E, len(KS), -1)
    lo = (F.binary_cross_entropy_with_logits(o["out"].float(), y[:, :, None].expand_as(o["out"]), reduction="none") * mo).sum() / mo.sum().clamp_min(1)
    ok0, hit, dxy = enttargets(bt, o.get("src"))
    eo = o["ent"].float()
    me = (ok0[:, :, None] & (gm[..., None] > 0))[:, :, None].expand(-1, -1, E, -1, -1)
    lev = (F.binary_cross_entropy_with_logits(eo[..., 2], hit[:, :, None].float().expand_as(eo[..., 2]), reduction="none") * me).sum() / me.sum().clamp_min(1)
    mh = hit[:, :, None].expand(-1, -1, E, -1, -1)
    lexy = (F.smooth_l1_loss(eo[..., :2], dxy[:, :, None].expand_as(eo[..., :2]), reduction="none").sum(-1) * mh).sum() / mh.sum().clamp_min(1)
    r = {"grid": lg, "foot": lxy, "vis": lv, "sup": ls, "out": lo, "ent": lexy, "ent_vis": lev}
    if "move" in o:
        t, mo, sc = bt["move"].float(), o["move"].float(), MSCALE.to(pos.device)[:, None]
        mm = torch.isfinite(t[..., 0])[:, :, None].expand(-1, -1, E, -1)
        lm = F.smooth_l1_loss(mo / sc, (torch.nan_to_num(t) / sc)[:, :, None].expand_as(mo), reduction="none").sum(-1)
        r["move"] = (lm * mm).sum() / mm.sum().clamp_min(1)
    return r


WEIGHT = {"grid": 4.0, "foot": 1.0, "vis": 0.25, "sup": 0.25, "out": 1.0, "ent": 1.0, "ent_vis": 0.5, "move": 1.0}


def twin(kind, factors=FACT, recur=0, move=0):
    return WM(factors, mem=2 if kind == "t0" else CTX, recur=recur, move=move)


def device(bt, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in bt.items()}
