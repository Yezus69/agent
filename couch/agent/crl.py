import json
import math
import os
import queue
import threading
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.motor import ARRIVE, ATTEMPT_OK, CELL, DEATH, EXIT, GRID, HIT, H, Dyn, Store, decode, onehot, twohot
from couch.agent.scorer import FORCED, ROW, XP
from couch.agent.sense import chain_rows
from couch.perception.entities import KIND, REC as ENT

KS, EK, TOK, LAG, RISE = (4, 9, 19), (9, 19), 15 * 20 * 64, H, 25
SCALE = torch.linspace(8, 60, H)[list(Store.SLOTS)]
SKIP = ("scratch", "build", "fixture", "probe", "smoke", "cells")
HELD = (7, 13, 19, 26, 31, 38, 42, 47)
IMG = np.dtype([("root", "<u4"), ("row", "<i4"), ("body", "<i2"), ("chunk", "i1", (H, 9)), ("weight", "<f2")])
NE, EF, ER, SEEN = 4, 16, 50, 1e4
MAPROW = np.dtype([("tick", "<i4"), ("body", "<i2"), ("map", "<i2")])
GAMMA = 0.995
HIT, DEATH, EXIT, BACK, DH = 1, 2, 16, 150, 600
DEALT, MS = 128, 1
HZ = ((1, 20), (1, 50), (2, 50))
OUTCOMES = ("death", "hit", "dealt", "milestone")
OK, OTHR, MEM = (5, 10, 20, 30, 50), (8.0, 9.1, 9.4, 9.5, 9.7), tuple(range(45, 0, -5))
CHAIN = "/home/yezus/agent/runs/s3/chain/chain.json"
PLACES = len(json.load(open(CHAIN))["waypoints"]) if os.path.exists(CHAIN) else 6


def pool(tok):
    x = decode(tok).reshape(-1, 15, 20, 64).permute(0, 3, 1, 2)
    return F.avg_pool2d(x, 5).permute(0, 2, 3, 1).reshape(*tok.shape[:-3], 768)


def take(x, i):
    return x[torch.arange(x.shape[0], device=x.device).view(-1, *([1] * (i.dim() - 1))), i]


def mlp(i, w, o):
    return nn.Sequential(nn.Linear(i, w), nn.GELU(), nn.Linear(w, o))


class Ens(nn.Module):
    def __init__(self, A, w=256, hid=128, m=4):
        super().__init__()
        self.m, self.hid = m, hid
        self.h0, self.gru = nn.Linear(w, m * hid), nn.GRU(A, m * hid, batch_first=True)
        self.w2, self.b2 = nn.Parameter(torch.empty(m, hid, 2)), nn.Parameter(torch.empty(m, 2))
        self.register_buffer("blk", torch.block_diag(*[torch.ones(hid, hid)] * m).repeat(3, 1))
        with torch.no_grad():
            for p in (*self.gru.parameters(), self.w2, self.b2):
                nn.init.uniform_(p, -hid ** -0.5, hid ** -0.5)
            self.gru.weight_hh_l0.mul_(self.blk)
        self.gru.weight_hh_l0.register_hook(lambda g: g * self.blk)

    def forward(self, s0, fut, ks):
        h = self.gru(fut[:, :max(ks) + 1], torch.tanh(self.h0(s0))[None].contiguous())[0][:, list(ks)]
        h = h.reshape(*h.shape[:2], self.m, self.hid)
        return torch.einsum("nkmh,mho->mnko", h, self.w2.to(h.dtype)) + self.b2[:, None, None].to(h.dtype)


def spread(out):
    if "ens" not in out:
        return None
    e = out["ens"].float()
    M = e.shape[2]
    return (e[:, :, :, None] - e[:, :, None]).norm(dim=-1).sum((2, 3)).mean(-1) / (M * (M - 1))


@torch.no_grad()
def spread_rows(m, tok3, prev, foot3, futs, b=None):
    if m.ens is None:
        return None
    B, S = futs.shape[:2]
    e = m.embed(tok3, prev, foot3)
    b = torch.zeros(B, m.hb, device=e.device, dtype=e.dtype) if b is None else b.to(e.dtype)
    s0 = m.start(e, b)[:, None].expand(-1, S, -1).reshape(B * S, -1)
    y = m.ens(s0, onehot(futs.flatten(0, 1), m.factors).to(s0.dtype), EK)
    return spread({"ens": foot3[:, -1, None, None, None, :2] + y.view(-1, B, S, len(EK), 2).permute(1, 2, 0, 3, 4)})


def boot(sid, b, rows, m=4, block=100):
    x = (np.uint64(sid) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(b) * np.uint64(0xBF58476D1CE4E5B9)) + (np.asarray(rows) // block).astype(np.uint64)[:, None] * np.uint64(0x94D049BB133111EB) + np.arange(1, m + 1, dtype=np.uint64) * np.uint64(0xD6E8FEB86659FD93)
    x ^= x >> np.uint64(31)
    x *= np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(29)
    return ((x >> np.uint64(40)) & np.uint64(1)).astype(np.float32)


def body(foot):
    c, r = ((foot[..., 0] - 8) / CELL).round(), ((foot[..., 1] - 8) / CELL).round()
    gx, gy = ((GRID[:, 0] - 8) / CELL).to(foot.device), ((GRID[:, 1] - 8) / CELL).to(foot.device)
    dy = gy - r[..., None]
    return ((gx - c[..., None]).abs() <= 2) & (dy >= -3) & (dy <= 1) & (foot[..., 2] > 0.5)[..., None]


def scene(t0, tk, f0, fk):
    d = (decode(tk) - decode(t0)).flatten(-3, -2)
    keep = ~(body(torch.nan_to_num(f0)) | body(torch.nan_to_num(fk)))
    med = torch.where(keep[..., None], d, torch.nan).nanmedian(-2, keepdim=True).values
    return d - torch.nan_to_num(med), keep


def entarr(rec):
    return np.stack([rec[k].astype(np.float32) for k in ENT.names], -1)


def entsel(ent):
    on = ent[..., 0] > 0
    av = on & (ent[..., 1] == 1)
    ai, has = av.float().argmax(-1), av.any(-1)
    a = ent.gather(-2, ai[..., None, None].expand(*ai.shape, 1, ent.shape[-1]))[..., 0, :]
    ax, ay = torch.where(has, a[..., 2], 160.0), torch.where(has, a[..., 3], 120.0)
    d = torch.where(on & ~av, torch.hypot(ent[..., 2] - ax[..., None], ent[..., 3] - ay[..., None]), torch.inf)
    dn, ni = d.sort(-1)
    return ai, has, ni[..., :NE], torch.isfinite(dn[..., :NE]), ax, ay


def slotf(s, ax, ay):
    ax, ay = ax[..., None, None], ay[..., None, None]
    cls = F.one_hot((s[..., 1].long() - 1).clamp(0, 3), 4).to(s.dtype)
    return torch.cat([torch.ones_like(s[..., :1]), s[..., 10:11], (s[..., 2:3] - ax) / 160, (s[..., 3:4] - ay) / 120, s[..., 2:3] / 160 - 1, s[..., 3:4] / 120 - 1, s[..., 4:5] / 160, s[..., 5:6] / 120, s[..., 6:8] / 8, s[..., 8:9].clamp(max=300) / 300, s[..., 9:10], cls], -1)


def entfeat(ent):
    ent = ent.float()
    ai, has, ni, nok, ax, ay = entsel(ent)
    idx, ok = torch.cat([ai[..., None], ni], -1), torch.cat([has[..., None], nok], -1)
    f = slotf(ent.gather(-2, idx[..., None].expand(*idx.shape, ent.shape[-1])), ax, ay) * ok[..., None]
    return f, idx, ok


class Ent(nn.Module):
    def __init__(self, w=256, hb=512, hid=256):
        super().__init__()
        self.inp = mlp((NE + 1) * EF, 256, w)
        self.net = mlp(w + hb + 2 * EF + len(OK), hid, 5)
        nn.init.zeros_(self.inp[-1].weight)
        nn.init.zeros_(self.inp[-1].bias)
        self.register_buffer("seen", torch.zeros(()))

    def embed(self, ent):
        return self.inp(entfeat(ent)[0].flatten(-2))

    def forward(self, hk, b, sf, af, ki):
        dt = hk.dtype
        return self.net(torch.cat([hk, b.to(dt), sf.to(dt), af.to(dt), F.one_hot(ki, len(OK)).to(dt)], -1))


def ent_rows(m, h, b, ent):
    f, idx, ok = entfeat(ent)
    N, T = len(h), h.shape[1]
    kk = torch.tensor([min(k, T) - 1 for k in OK], device=h.device)
    hk = h[:, kk][:, None].expand(-1, NE, -1, -1)
    sf = f[:, 1:, None].expand(-1, -1, len(OK), -1)
    af = f[:, :1, None].expand(-1, NE, len(OK), -1)
    ki = torch.arange(len(OK), device=h.device).expand(N, NE, -1)
    o = m.enth(hk, b[:, None, None].expand(-1, NE, len(OK), -1), sf, af, ki).float()
    return o, idx[:, 1:], ok[:, 1:]


class Opp(nn.Module):
    def __init__(self, w=256, hb=512, g=128, hid=256, D=64, mem=0):
        super().__init__()
        self.g, self.pos, self.cell = mlp(w + hb, 512, g), nn.Parameter(torch.randn(300, 32) * 0.1), mlp(2 * D + 32 + g + len(OK) + (D if mem else 0), hid, D + 1)
        self.mem = nn.GRU(D, D, batch_first=True) if mem else None

    def memory(self, cur, past):
        N, T = past.shape[:2]
        x = (past - cur[:, None]).permute(0, 2, 1, 3).reshape(N * 300, T, -1)
        return self.mem(x)[1][0].view(N, 300, -1)

    def forward(self, h, b, cur, vel, ki, z=None):
        g = self.g(torch.cat([h, b.to(h.dtype)], -1))
        N, dt = len(h), g.dtype
        x = [cur.to(dt), vel.to(dt), self.pos.to(dt).expand(N, -1, -1), g[:, None].expand(-1, 300, -1), F.one_hot(ki, len(OK)).to(dt)[:, None].expand(-1, 300, -1)] + ([] if z is None else [z.to(dt)])
        o = self.cell(torch.cat(x, -1))
        return o[..., 0], o[..., 1:]


def memory(m, t0, past):
    return m.opp.memory(decode(t0).flatten(1, 2), decode(past).flatten(2, 3)) if m.opp.mem is not None else None


def opp_rows(m, h, b, t0, tp, ki, z=None):
    hk = h[torch.arange(len(h), device=h.device), torch.tensor([min(k, H) - 1 for k in OK], device=h.device)[ki]]
    return m.opp(hk, b, decode(t0).flatten(1, 2), (decode(t0) - decode(tp)).flatten(1, 2), ki, z)


class CRL(nn.Module):
    def __init__(self, factors, belief=True, w=256, hb=512, mem=0):
        super().__init__()
        self.factors, self.A, self.hb, self.belief, self.memo = list(factors), sum(factors), hb, belief, mem
        self.dyn = Dyn(factors, w=w)
        if belief:
            self.bel, self.mix = nn.GRU(w + self.A, hb, batch_first=True), nn.Linear(hb, w)
            nn.init.zeros_(self.mix.weight)
            nn.init.zeros_(self.mix.bias)
        self.ev, self.lat = nn.Linear(w, 5), mlp(w, 512, 768)
        self.q, self.v, self.ens = mlp(w + hb, 256, 2), mlp(hb, 256, 2), Ens(self.A, w)
        with torch.random.fork_rng(devices=[]):
            self.pv = mlp(w + 256, 256, 1)
        with torch.random.fork_rng(devices=[]):
            self.u = mlp(w + hb, 256, len(OUTCOMES))
        with torch.random.fork_rng(devices=[]):
            self.hz = mlp(w + hb, 256, len(HZ))
        with torch.random.fork_rng(devices=[]):
            self.prop = Prop(factors, w)
        with torch.random.fork_rng(devices=[]):
            self.opp = Opp(w, hb, mem=mem)
        with torch.random.fork_rng(devices=[]):
            self.enth = Ent(w, hb)
        self.register_buffer("mu", torch.zeros(len(KS), 768))
        self.register_buffer("sd", torch.ones(len(KS), 768))
        self.register_buffer("start_pad", torch.tensor([factors[0] // 2] + [0] * (len(factors) - 1)))

    def embed(self, tok3, prev, foot3, ent=None):
        e = self.dyn.init(tok3, torch.cat([onehot(prev[:, 0], self.factors), onehot(prev[:, 1], self.factors)], -1), foot3)
        return e if ent is None else e + self.enth.embed(ent).to(e.dtype)

    def track(self, e, pad, b=None):
        if not self.belief:
            return torch.zeros(*e.shape[:2], self.hb, device=e.device, dtype=e.dtype)
        return self.bel(torch.cat([e, onehot(pad, self.factors).to(e.dtype)], -1), None if b is None else b[None].contiguous())[0]

    def start(self, e, b):
        return e + self.mix(b) if self.belief else e

    def roll(self, s0, fut):
        return self.dyn.gru(onehot(fut, self.factors).to(s0.dtype), s0[None].contiguous())[0]

    def progress(self, s, g, head=None):
        return (self.pv if head is None else head)(torch.cat([s, g.to(s.dtype)], -1))[..., 0]

    def risk(self, s, b, head=None):
        return (self.u if head is None else head)(torch.cat([s, b.to(s.dtype)], -1))

    def near(self, s, b):
        return self.hz(torch.cat([s, b.to(s.dtype)], -1))

    def value(self, s, b):
        return torch.sigmoid(self.risk(s, b))

    def horizon(self, s, b):
        return torch.sigmoid(self.near(s, b))

    def heads(self, h, b):
        return self.dyn.out(h), self.ev(h), self.lat(h[:, list(KS)]), self.q(torch.cat([h[:, -1], b], -1)), self.v(b)

    def inputs(self, tok, foot, pad, flag, p):
        f1, f2 = take(flag, p + 1).bool(), take(flag, p + 2).bool()
        ix = torch.stack([torch.where(f2, p + 2, torch.where(f1, p + 1, p)), torch.where(f2, p + 2, p + 1), p + 2], -1)
        sp = self.start_pad.expand(*p.shape, -1)
        prev = torch.stack([torch.where(f1[..., None], sp, take(pad, p)), torch.where(f2[..., None], sp, take(pad, p + 1))], -2)
        return take(tok, ix), take(torch.nan_to_num(foot), ix), prev

    def context(self, tok, foot, pad, flag, p=None, ent=None):
        W, P = tok.shape[0], tok.shape[1] - 2
        p = torch.arange(P, device=tok.device)[None].expand(W, -1) if p is None else p
        tok3, foot3, prev = self.inputs(tok, foot, pad, flag, p)
        e = self.embed(tok3.flatten(0, 1), prev.flatten(0, 1).long(), foot3.flatten(0, 1), None if ent is None else take(ent, p + 2).flatten(0, 1)).view(*p.shape, -1)
        return e, self.track(e, take(pad, p + 2).long())

    @torch.no_grad()
    def ent_ahead(self, s0, b, ent):
        ent = ent.float()
        k = torch.tensor(OK, device=ent.device, dtype=torch.float32)
        cv = ent[:, None, :, 2:4] + k[None, :, None, None] * ent[:, None, :, 6:8]
        if float(self.enth.seen) < SEEN:
            return cv
        o, idx, ok = ent_rows(self, self.roll(s0, self.start_pad.expand(len(s0), H, -1)), b, ent)
        at = idx[:, None, :, None].expand(-1, len(OK), -1, 2)
        xy = ent.gather(1, idx[..., None].expand(-1, -1, ent.shape[-1]))[:, :, None, 2:4] + 50 * o[..., :2]
        return cv.scatter(2, at, torch.where(ok[:, None, :, None], xy.transpose(1, 2), cv.gather(2, at)))

    @torch.no_grad()
    def predict(self, tok3, prev, foot3, futs, b=None, goal=None, ent=None):
        B, S, T = futs.shape[:3]
        e = self.embed(tok3, prev, foot3, ent)
        b = torch.zeros(B, self.hb, device=e.device) if b is None else b
        s0 = self.start(e, b)[:, None].expand(-1, S, -1).reshape(B * S, -1)
        h = self.roll(s0, futs.flatten(0, 1))
        bs = b[:, None].expand(-1, S, -1).reshape(B * S, -1)
        o, ev, lat, q, v = self.heads(h, bs)
        o, ev = o.view(B, S, T, 3), ev.view(B, S, T, 5)
        out = {"u": self.value(h[:, -1], bs).view(B, S, -1), "hz": self.horizon(h[:, -1], bs).view(B, S, -1), "pix": foot3[:, -1, None, None, :2] + o[..., :2], "sup": torch.sigmoid(o[..., 2]), "saw": ev[..., :3].softmax(-1), "fade": torch.sigmoid(ev[..., 3]),
               "hit": torch.sigmoid(ev[..., 4]), "lat": lat.view(B, S, len(KS), -1), "q": torch.sigmoid(q).view(B, S, 2), "v": torch.sigmoid(v), "e": e}
        if ent is not None:
            o, idx, ok = ent_rows(self, h, bs, ent[:, None].expand(-1, S, -1, -1).reshape(B * S, *ent.shape[1:]))
            cur = ent.float().gather(1, idx.view(B, S, NE)[:, 0, :, None].expand(-1, -1, ent.shape[-1]))
            out |= {"ent_slot": idx.view(B, S, NE)[:, 0], "ent_ok": ok.view(B, S, NE)[:, 0], "ent_xy": cur[:, None, :, None, 2:4] + 50 * o[..., :2].view(B, S, NE, len(OK), 2), "ent_c": torch.sigmoid(o[..., 4]).view(B, S, NE, len(OK))}
        if goal is not None:
            out["pv"] = torch.sigmoid(self.progress(h[:, -1], goal[:, None].expand(-1, S, -1).reshape(B * S, -1))).view(B, S)
        return out

    def save(self, path, **extra):
        tmp = Path(path).with_suffix(".tmp")
        torch.save({"crl": self.state_dict(), "factors": self.factors, "belief": self.belief, "mem": self.memo} | {k: getattr(self, k, None) for k in STATS} | extra, tmp)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, dev="cpu", ens=False):
        s = torch.load(path, map_location=dev)
        m = cls(s["factors"], s["belief"], mem=s.get("mem", 0)).to(dev)
        own = m.state_dict()
        sd, grown = fit({k: v for k, v in s["crl"].items() if not k.startswith("ens.") or (k in own and own[k].shape == v.shape)}, own)
        if not ens and not all(k in sd for k in own if k.startswith("ens.")):
            m.ens, sd = None, {k: v for k, v in sd.items() if not k.startswith("ens.")}
        miss = m.load_state_dict(sd, strict=False).missing_keys
        if any(not k.startswith(("ens.", "pv.", "u.", "hz.", "prop.", "opp.", "enth.")) for k in miss):
            raise KeyError(f"{path} lacks {miss}")
        stamp(m, s, miss)
        return m.eval()

    @classmethod
    def warm(cls, dyn_path, factors, belief=True, dev="cpu", mem=0):
        m = cls(factors, belief, mem=mem)
        s = torch.load(dyn_path, map_location="cpu")
        m.dyn.load_state_dict(s.get("dyn", s))
        return m.to(dev)


STATS = ("p_dh", "p_md", "t_ms", "events", "hzevents", "props")


def fit(sd, own):
    out, grown = dict(sd), []
    for k, v in sd.items():
        o = own.get(k)
        if o is not None and o.shape != v.shape and o.dim() == v.dim() and o.shape[1:] == v.shape[1:] and v.shape[0] < o.shape[0]:
            out[k] = torch.cat([v.to(o.dtype), o[v.shape[0]:].to(v.device)])
            grown.append(k)
    return out, grown


def stamp(m, s, miss):
    for k in STATS:
        setattr(m, k, s.get(k))
    if m.events is None:
        m.events = [int(not any(k.startswith("u.") for k in miss))] * 2 + [0, 0]
    if any(k.startswith("u.") for k in miss):
        m.events = [0] * len(OUTCOMES)
    if m.hzevents is None or any(k.startswith("hz.") for k in miss):
        m.hzevents = [0] * len(HZ)
    if m.props is None or any(k.startswith("prop.") for k in miss):
        m.props = 0


def goalvec(foot, goals):
    return torch.cat([(goals - foot[:, :2]) / 100, foot[:, :2] / torch.tensor([160.0, 120.0], device=foot.device) - 1], -1)


class Prop(nn.Module):
    def __init__(self, factors, w=256, g=4, hid=256):
        super().__init__()
        self.factors, self.A, self.K = list(factors), sum(factors), factors[0]
        self.h0, self.gru, self.out = mlp(w + g, 512, hid), nn.GRU(self.A, hid, batch_first=True), nn.Linear(hid, factors[0] + len(factors) - 1)
        self.register_buffer("start_pad", torch.tensor([factors[0] // 2] + [0] * (len(factors) - 1)))

    def init(self, s, g):
        return torch.tanh(self.h0(torch.cat([s.float(), g.float()], -1)))

    def logp(self, s, g, fut):
        x = torch.cat([self.start_pad.expand(len(fut), 1, -1), fut[:, :-1]], 1)
        o = self.out(self.gru(onehot(x, self.factors), self.init(s, g)[None].contiguous())[0])
        st = o[..., :self.K].log_softmax(-1).gather(-1, fut[..., :1].long())[..., 0]
        return st, -F.binary_cross_entropy_with_logits(o[..., self.K:], fut[..., 1:].float(), reduction="none")

    @torch.no_grad()
    def sample(self, s, g, k, gen=None, greedy=False, T=H):
        n = len(s) * k
        h, x, out = self.init(s, g).repeat_interleave(k, 0)[None].contiguous(), self.start_pad.expand(n, -1), []
        for _ in range(T):
            y, h = self.gru(onehot(x, self.factors)[:, None], h)
            o = self.out(y[:, 0])
            if greedy:
                st, bt = o[:, :self.K].argmax(-1), (o[:, self.K:] > 0).long()
            else:
                st = torch.multinomial(o[:, :self.K].softmax(-1), 1, generator=gen)[:, 0]
                bt = (torch.rand(o[:, self.K:].shape, generator=gen, device=o.device) < torch.sigmoid(o[:, self.K:])).long()
            x = torch.cat([st[:, None], bt], -1)
            out.append(x)
        return torch.stack(out, 1).view(len(s), k, T, -1)

    @classmethod
    def load(cls, path, dev="cpu"):
        s = torch.load(path, map_location=dev)
        m = cls(s["factors"]).to(dev)
        m.load_state_dict(s["prop"])
        m.crl = s.get("crl")
        return m.eval()


def losses(m, bt, diag=None, pvt=None, ut=None):
    tok, foot, pad, flag, pos, ent = bt["tok"], bt["foot"], bt["pad"], bt["flag"], bt["pos"], bt.get("ent")
    W, A = pos.shape
    P, pv = tok.shape[1] - 2 - H, "pk" in bt
    if m.belief:
        k = P + 2 + H
        e, b = m.context(tok[:, :k], foot[:, :k], pad[:, :k], flag[:, :k], ent=None if ent is None else ent[:, :k])
        ea, ba = take(e, pos), take(b, pos - 1)
    else:
        ea, _ = m.context(tok, foot, pad, flag, pos, ent=ent)
        ba = torch.zeros(W, A, m.hb, device=tok.device, dtype=ea.dtype)
    ea, ba = ea.flatten(0, 1), ba.flatten(0, 1)
    j = (pos[..., None] + 2 + torch.arange(H + 1, device=tok.device)).flatten(0, 1)
    wi = torch.arange(W, device=tok.device).repeat_interleave(A)[:, None]
    fut = pad[wi, j[:, :H]].long()
    s0 = m.start(ea, ba)
    h = m.roll(s0, fut)
    o, ev, lat, q, v = m.heads(h, ba)
    o, ev, lat, q, v = o.float(), ev.float(), lat.float(), q.float(), v.float()
    lab = bt["labels"].repeat_interleave(A)
    f0, fu = foot[wi[:, 0], j[:, 0]], foot[wi, j[:, 1:]]
    vis0 = f0[:, 2] > 0.5
    y = bt["y"].flatten(0, 1)
    sc = SCALE.to(tok.device)
    my = torch.isfinite(y[..., 0]) & (vis0 & lab)[:, None]
    l = {}
    lf = F.smooth_l1_loss(o[:, list(Store.SLOTS), :2] / sc[None, :, None], torch.nan_to_num(y) / sc[None, :, None], reduction="none").sum(-1) * my
    l["foot"] = lf.sum() / my.sum().clamp_min(1)
    if diag is not None:
        diag["foot"], diag["n"] = lf.detach().sum(1), my.sum(1)
    if m.ens is not None:
        ye = m.ens(s0.detach(), onehot(fut, m.factors).to(s0.dtype), Store.SLOTS).float()
        bm = bt["boot"].flatten(0, 1).T[:, :, None] * my[None]
        le = F.smooth_l1_loss(ye / sc[:, None], torch.nan_to_num(y)[None] / sc[:, None], reduction="none").sum(-1)
        l["ens"] = (le * bm).sum() / bm.sum().clamp_min(1)
    ms = torch.isfinite(fu[..., 3]) & (fu[..., 2] > 0.5) & (vis0 & lab)[:, None]
    fu = torch.nan_to_num(fu)
    l["sup"] = (F.binary_cross_entropy_with_logits(o[..., 2], (fu[..., 3] + fu[..., 4]).clamp(0, 1), reduction="none") * ms).sum() / ms.sum().clamp_min(1)
    t3 = torch.stack([fu[..., 3], fu[..., 4], (1 - fu[..., 3] - fu[..., 4]).clamp_min(0)], -1).clamp_min(0)
    t3 = t3 / t3.sum(-1, keepdim=True).clamp_min(1e-6)
    l["saw"] = (-(t3 * ev[..., :3].log_softmax(-1)).sum(-1) * ms).sum() / ms.sum().clamp_min(1)
    fade = bt["dt"][wi, j[:, 1:]].float().cummax(1).values
    l["fade"] = F.binary_cross_entropy_with_logits(ev[..., 3], fade)
    hs = bt["sense"].repeat_interleave(A)
    hit = bt["hit"][wi, j[:, 1:]].float().cummax(1).values
    l["hit"] = (F.binary_cross_entropy_with_logits(ev[..., 4], hit, reduction="none") * hs[:, None]).sum() / (hs.sum() * H).clamp_min(1)
    cur = pool(tok[wi[:, 0], j[:, 0]])
    nxt = pool(tok[wi.expand(-1, len(KS)), j[:, [k + 1 for k in KS]]])
    z = (nxt - cur[:, None] - m.mu) / m.sd
    l["lat"] = F.mse_loss(lat, z)
    out, om = bt["out"].flatten(0, 1), bt["outm"].flatten(0, 1)
    l["q"] = (F.binary_cross_entropy_with_logits(q, out, reduction="none") * om).sum() / om.sum().clamp_min(1)
    l["v"] = (F.binary_cross_entropy_with_logits(v, out, reduction="none") * om).sum() / om.sum().clamp_min(1)
    gk = bt["gk"].flatten(0, 1)
    ok = torch.isfinite(gk) & lab
    l["reach"] = torch.zeros((), device=tok.device)
    if ok.any():
        tok3, foot3, prev = m.inputs(tok, foot, pad, flag, pos)
        tok3, foot3, prev = tok3.flatten(0, 1)[ok], foot3.flatten(0, 1)[ok], prev.flatten(0, 1)[ok].long()
        xg, fg = bt["tokg"].flatten(0, 1)[ok], bt["footg"].flatten(0, 1)[ok]
        p2 = torch.cat([onehot(prev[:, 0], m.factors), onehot(prev[:, 1], m.factors)], -1)
        _, hsg = m.dyn(tok3, p2, foot3, onehot(fut[ok], m.factors), xg[:, -1], fg[:, -1])
        kk = gk[ok]
        tgt = (kk[:, None] - torch.arange(H + 1, device=tok.device)[None]).clamp_min(1)
        psi = m.dyn.goal(xg, fg)
        r = m.dyn.reach(hsg, psi[:, None].expand(-1, H + 1, -1)).float()
        l["reach"] = -(twohot(tgt.flatten(), m.dyn.bins).view(len(kk), H + 1, -1) * r.log_softmax(-1)).sum(-1).mean()
    with torch.no_grad():
        eh, bh = (take(e, pos + H).flatten(0, 1), take(b, pos + H - 1).flatten(0, 1)) if m.belief else (m.context(tok, foot, pad, flag, pos + H, ent=ent)[0].flatten(0, 1), ba)
        sh = m.start(eh, bh)
        uk = bt["uk"].flatten(0, 1)
        uy = torch.where(uk == 2, torch.sigmoid(m.risk(sh, bh, ut).float()) * GAMMA ** H, bt["uy"].flatten(0, 1).float())
    um = (uk > 0).float()
    ubce = lambda s: (F.binary_cross_entropy_with_logits(m.risk(s, ba).float(), uy, reduction="none") * um).sum() / um.sum().clamp_min(1)
    l["u"], l["u0"] = ubce(h[:, -1]), ubce(s0)
    hm = (bt["hk"].flatten(0, 1) > 0).float()
    l["hz"] = (F.binary_cross_entropy_with_logits(m.near(h[:, -1], ba).float(), bt["hy"].flatten(0, 1).float(), reduction="none") * hm).sum() / hm.sum().clamp_min(1)
    if pv:
        g, pk = bt["g"].flatten(0, 1), bt["pk"].flatten(0, 1)
        with torch.no_grad():
            y = torch.where(pk == 2, torch.sigmoid(m.progress(sh, g, pvt).float()) * GAMMA ** H, bt["py"].flatten(0, 1).float())
        mk = (pk > 0).float()
        bce = lambda s: (F.binary_cross_entropy_with_logits(m.progress(s, g).float(), y, reduction="none") * mk).sum() / mk.sum().clamp_min(1)
        l["pv"], l["pv0"] = bce(h[:, -1]), bce(s0)
    l["opp"], l["opp_m"] = opp_loss(m, h, ba, tok, foot, flag, pos)
    if ent is not None:
        l["ent"], l["ent_c"] = ent_loss(m, h, ba, take(ent, pos + 2).flatten(0, 1), bt["ey"].flatten(0, 1), bt["em"].flatten(0, 1), bt["ec"].flatten(0, 1), bt["ecm"].flatten(0, 1))
    if "pw" in bt:
        pw = bt["pw"].flatten(0, 1).float()
        k = pw > 0
        l["prop"] = torch.zeros((), device=tok.device)
        if k.any():
            g = goalvec(torch.nan_to_num(f0[k]).float(), bt["pg"].flatten(0, 1)[k].float())
            st, bb = m.prop.logp(s0.detach()[k].float(), g, bt["pf"].flatten(0, 1)[k])
            l["prop"] = (-(st.float() + bb.float().sum(-1)).mean(-1) * pw[k]).sum() / pw[k].sum()
    return l


def ent_loss(m, h, ba, e0, ey, em, ec, ecm):
    o, idx, ok = ent_rows(m, h, ba, e0)
    g = lambda x: x.gather(1, idx.view(*idx.shape, *([1] * (x.dim() - 2))).expand(-1, -1, *x.shape[2:]))
    ey, em, ec, ecm = g(ey).float(), g(em).float() * ok[..., None], g(ec).float(), g(ecm).float() * ok[..., None]
    y = torch.cat([ey[..., :2] / 50, ey[..., 2:] / 8], -1)
    lr = (F.smooth_l1_loss(o[..., :4], y, reduction="none").sum(-1) * em).sum() / em.sum().clamp_min(1)
    if m.training:
        m.enth.seen += em.sum().detach().float()
    lc = (F.binary_cross_entropy_with_logits(o[..., 4], ec, reduction="none") * ecm).sum() / ecm.sum().clamp_min(1)
    return lr, lc


def opp_loss(m, h, ba, tok, foot, flag, pos):
    W, A = pos.shape
    L, nk = tok.shape[1], len(OK)
    j0 = (pos + 2).flatten()
    wi = torch.arange(W, device=tok.device).repeat_interleave(A)
    za = memory(m, tok[wi, j0], tok[wi[:, None], j0[:, None] - torch.tensor(MEM, device=tok.device)]) if m.opp.mem is not None else None
    ki = torch.arange(nk, device=tok.device).repeat(len(j0))
    r, j0, wi = torch.arange(len(j0), device=tok.device).repeat_interleave(nk), j0.repeat_interleave(nk), wi.repeat_interleave(nk)
    k = torch.tensor(OK, device=tok.device)[ki]
    jk = (j0 + k).clamp(max=L - 1)
    fl = (flag > 0).long().cumsum(1)
    ok = (j0 + k < L) & (fl[wi, jk] == fl[wi, j0])
    zero = torch.zeros((), device=tok.device)
    if not ok.any():
        return zero, zero
    r, j0, wi, ki, jk = r[ok], j0[ok], wi[ok], ki[ok], jk[ok]
    d, keep = scene(tok[wi, j0], tok[wi, jk], foot[wi, j0], foot[wi, jk])
    mv = (d.norm(dim=-1) > torch.tensor(OTHR, device=tok.device)[ki][:, None]) & keep
    lo, yo = opp_rows(m, h[r], ba[r], tok[wi, j0], tok[wi, j0 - 2], ki, None if za is None else za[r])
    lm = (F.binary_cross_entropy_with_logits(lo.float(), mv.float(), reduction="none") * keep).sum() / keep.sum().clamp_min(1)
    lr = (((yo.float() - d) ** 2).mean(-1) * mv).sum() / mv.sum().clamp_min(1)
    return lr, lm


def goals(chain=CHAIN, dev="cpu"):
    from couch.agent.words import Words
    wp = json.load(open(chain))["waypoints"]
    v = Words(device=dev).embed([x["phrase"] for x in wp]).cpu()
    return {x["id"]: v[i].tolist() for i, x in enumerate(wp)}


def deathtime(death, hit, tick):
    dt = np.zeros(death.shape, np.uint8)
    for r, b in zip(*np.nonzero(death)):
        lo = max(0, r - BACK)
        k = lo + np.flatnonzero(hit[lo:r + 1, b] & (tick[r] - tick[lo:r + 1] == r - np.arange(lo, r + 1)))
        k = int(k[-1]) if len(k) else int(r)
        dt[min(k, r - 1) if r and tick[r] - tick[r - 1] == 1 else k, b] = 1
    return dt


def roll(x, rng):
    R = len(x)
    if R < 3:
        return x
    return np.stack([np.roll(x[:, b], int(rng.integers(R // 3, 2 * R // 3 + 1))) for b in range(x.shape[1])], 1)


def stores(root="/home/yezus/agent/runs", factors=(25,) + (2,) * 8):
    out = []
    for p in sorted(Path(root).rglob("store/meta.json")):
        if any(s in part for part in p.relative_to(root).parts for s in SKIP):
            continue
        m = json.load(open(p))
        if m["factors"] == list(factors) and m.get("stride", 1) == 1 and (p.parent / "tok.bin").exists():
            out.append(p.parent)
    return out


class Source:
    def __init__(self, root, hold=6, held=(0,), arm=None, place=None, shuffle=None, parms=(), imag=None, arrive=True):
        self.root, self.run, self.arm, self.shuffle, self.parms, self.arrive = Path(root), Path(root).parent, arm, shuffle, tuple(parms), arrive
        self.irec = np.zeros(0, IMG) if imag is None else imag
        self.lp = Path(place) / f"{self.run.name}.npz" if place is not None else None
        self.sid = zlib.crc32(str(self.root).encode())
        meta = json.load(open(self.root / "meta.json"))
        self.n, self.factors, self.labels, self.held = meta["n"], meta["factors"], meta.get("layout", 1) == 1, held
        self.bodies = np.array([b for b in range(self.n) if b % hold != hold - 1])
        self.fd = os.open(self.root / "tok.bin", os.O_RDONLY)
        self.index()

    def view(self, c, dt, shape=()):
        p = self.root / f"{c}.bin"
        per = self.n * np.dtype(dt).itemsize * int(np.prod(shape))
        return np.memmap(p, dt, "r", shape=(os.path.getsize(p) // per, self.n, *shape))

    def size(self):
        return os.path.getsize(self.root / "tok.bin")

    def stamp(self):
        return os.stat(self.lp).st_mtime_ns if self.lp is not None and self.lp.exists() else None

    def course(self, tick):
        p, inside = self.run / "chain.jsonl", np.ones((self.R, self.n), bool)
        if not p.exists() or not self.R:
            return inside
        ev = []
        for line in open(p):
            try:
                j = json.loads(line)
            except ValueError:
                continue
            if j.get("kind") in ("enter", "leave") and isinstance(j.get("tick"), int) and isinstance(j.get("env"), int) and 0 <= j["env"] < self.n:
                ev.append((j["tick"], j["env"], j["kind"] == "enter"))
        inside[:] = False
        ev = np.array(ev, np.int64).reshape(-1, 3)
        g, ck = np.r_[0, np.cumsum(np.diff(ev[:, 0]) < -100)], np.r_[0, np.cumsum(np.diff(tick) < 0)]
        for e in range(int(g[-1]) + 1 if len(ev) else 0):
            c = e - int(g[-1]) + int(ck[-1])
            if c < 0:
                continue
            rows = np.flatnonzero(ck == c)
            lo, hi = int(rows[0]), int(rows[-1]) + 1
            for env in np.unique(ev[g == e, 1]):
                start = None
                for t, _, enter in ev[(g == e) & (ev[:, 1] == env)]:
                    r = lo + int(np.searchsorted(tick[lo:hi], t))
                    if enter and start is None:
                        start = r
                    elif not enter and start is not None:
                        inside[start:r, env], start = True, None
                if start is not None:
                    inside[start:hi, env] = True
        return inside

    def places(self, tick):
        self.lab, self.lstamp = np.full((self.R, self.n), -1, np.int8), self.stamp()
        self.inside = self.course(tick)
        self.stop = self.term | ~self.inside
        if self.lstamp is not None and self.R:
            try:
                with np.load(self.lp) as z:
                    lt, lb, lv = z["tick"].astype(np.int64), z["body"].astype(np.int64), z[next(k for k in ("place3", "place2", "place") if k in z.files)].astype(np.int64)
                    r = z["srow"].astype(np.int64) if "srow" in z.files else None
            except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
                lt = lb = lv = r = np.zeros(0, np.int64)
            if r is None:
                u, first, cnt = np.unique(tick, return_index=True, return_counts=True)
                i = np.clip(np.searchsorted(u, lt), 0, len(u) - 1)
                r = np.where((u[i] == lt) & (cnt[i] == 1), first[i], -1)
            ok = (r >= 0) & (r < self.R) & (lb >= 0) & (lb < self.n) & (lv >= 0) & (lv <= PLACES)
            ok &= tick[np.clip(r, 0, self.R - 1)] == lt
            self.lab[r[ok], lb[ok]] = lv[ok]
            self.lab[~self.inside] = -1
        self.lrow = [np.flatnonzero(self.lab[:, b] >= 0) for b in range(self.n)]
        self.lval = [self.lab[r, b].astype(np.int64) for b, r in enumerate(self.lrow)]
        self.lnext = []
        for v in self.lval:
            N, k = len(v), np.arange(1, PLACES + 1)[:, None]
            nx = np.minimum.accumulate(np.where(v[None] == k, np.arange(N)[None], N)[:, ::-1], 1)[:, ::-1]
            nx = np.c_[nx[:, 1:], np.full((PLACES, 1), N)]
            self.lnext.append(np.where(v[None] == k, N, nx).min(0) if N else np.zeros(0, np.int64))

    def target(self, t, b, g):
        sl = slice(t + 1, t + H + 1)
        lab = self.lab[sl, b]
        if t + H >= self.R or not self.inside[t, b] or not (lab >= 0).any():
            return 0, 0.0
        ka, stop = np.flatnonzero(lab == g), np.flatnonzero(self.stop[sl, b] | (self.seg[sl, b] != self.seg[t, b]))
        if len(ka) and (not len(stop) or ka[0] < stop[0]):
            return 1, 1.0
        return (1, 0.0) if len(stop) else (2, 0.0)

    def utarget(self, t, b):
        k, y = np.zeros(len(OUTCOMES), np.int64), np.zeros(len(OUTCOMES), np.float32)
        if t + H >= self.R:
            return k, y
        sl = slice(t + 1, t + H + 1)
        st = np.flatnonzero(self.ustop[sl, b] | (self.seg[sl, b] != self.seg[t, b]))
        s0 = st[0] if len(st) else H
        for i, e in enumerate(self.outcomes()):
            if self.sensed[i]:
                a = np.flatnonzero(e[sl, b])
                k[i], y[i] = (1, 1.0) if len(a) and a[0] <= s0 else (1 if len(st) else 2, 0.0)
        return k, y

    def outcomes(self):
        return self.dt, self.hit, self.dealt, self.ms

    def within(self, t, b, e, lo, hi):
        if t + hi >= self.R or not self.sensed[e]:
            return None
        sl = slice(t + 1, t + hi + 1)
        st = np.flatnonzero(self.ustop[sl, b] | (self.seg[sl, b] != self.seg[t, b]))
        a = np.flatnonzero(self.outcomes()[e][sl, b])
        a = a[a >= lo]
        return bool(len(a) and a[0] <= (st[0] if len(st) else hi))

    def htarget(self, t, b):
        k, y = np.zeros(len(HZ), np.int64), np.zeros(len(HZ), np.float32)
        for i, (e, w) in enumerate(HZ):
            v = self.within(t, b, e, H, H + w)
            if v is not None:
                k[i], y[i] = 1, float(v)
        return k, y

    def followed(self, tick, src=None, dst=None):
        tb, n, f = self.bodies, 0, 0
        src, dst = self.hit if src is None else src, self.death if dst is None else dst
        for r, b in zip(*np.nonzero(src[:, tb])):
            b, e = tb[b], min(r + DH + 1, self.R)
            ok = tick[r + 1:e] - tick[r] == np.arange(1, e - r)
            n, f = n + 1, f + int((dst[r + 1:e, b].astype(bool) & ok).any())
        return n, f

    def lifetimes(self):
        tb = self.bodies
        return [int(r - np.searchsorted(self.seg[:, tb[c]], self.seg[r, tb[c]])) for r, c in zip(*np.nonzero(self.ms[:, tb]))]

    def hindsight(self, t, b):
        r, v, nx = self.lrow[b], self.lval[b], self.lnext[b]
        i = int(np.searchsorted(r, t, "right")) - 1
        j = nx[i] if i >= 0 else (np.flatnonzero(v >= 1)[:1].tolist() or [len(v)])[0]
        if j >= len(v) or self.seg[r[j], b] != self.seg[t, b] or self.stop[t + 1:r[j] + 1, b].any():
            return None
        return int(v[j])

    def index(self):
        cols = {"tok": (np.int8, (15, 20, 64)), "foot": (np.float16, (5,)), "pad": (np.int8, (len(self.factors),)), "flag": (np.uint8, ()), "tick": (np.int64, ()), "y": (np.float16, (4, 2))}
        self.bytes = self.size()
        v = {c: self.view(c, *s) for c, s in cols.items()}
        R = self.R = min(len(x) for x in v.values())
        self.y, tick = v["y"], np.asarray(v["tick"][:R, 0])
        brk = np.r_[False, np.diff(tick) != 1]
        cut = np.broadcast_to(brk[:, None], (R, self.n))
        if (self.root / "continuity_id.bin").exists():
            c = np.asarray(self.view("continuity_id", np.int64)[:R])
            cut = cut | np.r_[np.zeros((1, self.n), bool), np.diff(c, axis=0) != 0]
        self.flag, self.pad, self.foot = np.asarray(v["flag"][:R]), np.asarray(v["pad"][:R]), np.asarray(v["foot"][:R])
        self.starts = np.r_[0, np.flatnonzero(brk)] if R else np.zeros(0, int)
        self.lens, self.tick0 = np.diff(np.r_[self.starts, R]), tick[self.starts] if R else np.zeros(0, int)
        z = np.zeros((1, self.n), bool)
        self.term, tcut, ev = self.flag.astype(bool), np.zeros((R, self.n), bool), None
        em = json.load(open(self.root / "ev.json")) if (self.root / "ev.json").exists() else {}
        if (self.root / "ev.bin").exists() and R:
            e = np.asarray(self.view("ev", np.uint8)[:R])
            ev = np.r_[e, np.zeros((R - len(e), self.n), np.uint8)]
            self.term = ((ev & (DEATH | EXIT)) > 0) | (self.term if em.get("death") is False else False)
            tcut = self.flag.astype(bool) | np.r_[z, self.term[:-1]]
        self.seg = self.mseg = self.cont = np.cumsum(cut, 0, dtype=np.int32)
        if ev is not None:
            self.seg = np.cumsum(cut | tcut, 0, dtype=np.int32)
        self.map, self.bad = self.maps(), None
        if self.map is not None:
            self.bad = (self.map < 0) | np.isin(self.map, HELD)
            self.mseg = np.cumsum(cut | np.r_[z, self.map[1:] != self.map[:-1]], 0, dtype=np.int32)
            self.seg = np.cumsum(cut | tcut | np.r_[z, self.bad[1:] != self.bad[:-1]], 0, dtype=np.int32)
        self.hit, self.sense, self.why = np.zeros((R, self.n), np.uint8), False, None
        sp = self.run / "sense.bin"
        if ev is not None and em:
            self.hit, self.sense = ((ev & HIT) > 0).astype(np.uint8), bool(em.get("hit"))
        elif sp.exists() and R:
            raw = np.fromfile(sp, np.uint8)
            raw = raw[:len(raw) // (2 * self.n) * 2 * self.n].reshape(-1, self.n, 2)[..., 0]
            self.extra = len(raw) - (R + LAG * len(self.starts))
            if 0 <= self.extra <= 2 * LAG:
                srow = np.arange(R) + np.repeat(LAG * np.arange(len(self.starts)), self.lens)
                on = raw[srow] >= 128
                edge = on & ~(raw[np.maximum(srow - 1, 0)] >= 128)
                edge[self.starts] = False
                self.hit, self.sense = edge.astype(np.uint8), True
            else:
                self.why = f"sense LAG extra={self.extra}"
                print(f"skip {self.root}: {self.why}", flush=True)
        self.death, self.xit, self.dealt, self.ms, self.ok = (np.zeros((R, self.n), np.uint8) for _ in range(5))
        if ev is not None:
            self.death, self.xit, self.dealt = ((ev & DEATH) > 0).astype(np.uint8), ((ev & EXIT) > 0).astype(np.uint8), ((ev & DEALT) > 0).astype(np.uint8)
        hasms = bool((self.root / "ms.bin").exists() and R)
        if hasms:
            x = np.asarray(self.view("ms", np.uint8)[:R])
            x = np.r_[x, np.zeros((R - len(x), self.n), np.uint8)]
            self.ms, self.ok = ((x & MS) > 0).astype(np.uint8), ((x & ATTEMPT_OK) > 0).astype(np.uint8)
        self.arr = np.zeros((R, self.n), np.uint8) if ev is None else ((ev & ARRIVE) > 0).astype(np.uint8)
        for r, env, _, why, hi, t in chain_rows(self.run / "chain.jsonl", tick, ("advance",)):
            if why == "verified" and env < self.n and r < hi and tick[r] == t:
                self.arr[r, env] = 1
        mson = hasms and (em.get("milestone") is True or bool(self.ms.any()) or bool(self.ok.any()))
        if self.arrive:
            self.ms, mson = self.ms | self.arr, mson or bool(self.arr.any())
        self.ok &= 1 - self.ms
        self.sensed = np.array([ev is not None, self.sense, ev is not None and (em.get("dealt") is True or bool(self.dealt.any())), mson])
        self.dt = deathtime(self.death, self.hit, tick)
        if self.shuffle is not None:
            rng = np.random.default_rng([self.shuffle, self.sid])
            self.hit, self.death, self.xit, self.dt = (roll(x, rng) for x in (self.hit, self.death, self.xit, self.dt))
            self.dealt, self.ms = roll(self.dealt, rng), roll(self.ms, rng)
            self.ok = roll(self.ok, rng) & (1 - self.ms)
        self.forced = self.experiments()
        self.entities()
        self.plans(tick)
        self.places(tick)
        self.ustop = self.stop | self.death.astype(bool) | self.xit.astype(bool)
        self.dh = self.followed(tick)
        self.dm, self.tm = self.followed(tick, self.dealt, self.ms), self.lifetimes()
        share = json.load(open(self.run / "loop.json")).get("share", 1.0) if (self.run / "loop.json").exists() else 1.0
        self.msw, self.ms = np.where(self.ok > 0, np.float32(share), np.float32(1.0)), self.ms | self.ok
        self.count = [int(e[:, self.bodies].sum()) if self.sensed[i] else 0 for i, e in enumerate(self.outcomes())]
        tb = self.bodies
        ev = {}
        A = self.pad[:, tb][..., [1 + k for k in self.held]] > 0
        A = A.any(-1)
        run = A & ~np.r_[np.zeros((1, len(tb)), bool), A[:-1]] & np.r_[A[1:], np.zeros((1, len(tb)), bool)]
        ev["held"] = np.nonzero(run)
        ev["hit"] = np.nonzero(self.hit[:, tb])
        ev["death"] = np.nonzero(self.dt[:, tb])
        ev["place"] = np.nonzero(self.lab[:, tb] >= 0)
        f = self.foot[:, tb].astype(np.float32)
        ev["rise"] = np.nonzero(np.r_[np.zeros((1, len(tb)), bool), (f[:-1, :, 3] > 0.5) & (f[1:, :, 4] > 0.5)])
        fr, fb, fx = self.forced
        keep = np.isin(fb, tb)
        ev["forced"] = (fr[keep], np.searchsorted(tb, fb[keep]))
        if self.arm is not None:
            p = self.run / "xp_arms.json"
            fx = fx & np.isin(fb, json.load(open(p)).get(self.arm, []) if p.exists() else [])
        ev["xp"] = (fr[keep & fx], np.searchsorted(tb, fb[keep & fx]))
        up = np.zeros((R, len(tb)), bool)
        if self.labels and R > H:
            dy = np.asarray(self.y[:R][:, tb], np.float32)[..., 1]
            c = np.r_[np.zeros((1, len(tb)), np.int64), np.cumsum(A, 0)]
            up[:R - H] = (np.isfinite(dy) & (dy <= -RISE)).any(-1)[:R - H] & (f[:R - H, :, 2] > 0.5) & (c[H:R] - c[:R - H] > 0)
        ev["raised"] = np.nonzero(up)
        ev["prop"] = np.nonzero(self.pt[:, tb])
        eo = np.zeros((R, len(tb)), bool)
        if self.ent is not None:
            x = np.asarray(self.ent[:R][:, tb])
            eo[:len(x)] = ((x["id"] > 0) & (x["cls"] > 1) & (x["vis"] > 0)).any(-1)
        ev["ent"] = np.nonzero(eo)
        dom = np.zeros((R, len(tb)), np.int8) if self.map is None else np.where(self.bad[:, tb], -1, self.map[:, tb] > 0).astype(np.int8)
        self.cells = [int((dom == d).sum()) for d in (0, 1)]
        ev = {k: (r[dom[r, c] >= 0], c[dom[r, c] >= 0]) for k, (r, c) in ev.items()}
        self.ev = {k: (r, tb[c]) for k, (r, c) in ev.items()}
        self.evi = {(k, d): np.flatnonzero(dom[r, c] == d) for k, (r, c) in ev.items() for d in (0, 1)}
        self.key = {k: np.sort(b.astype(np.int64) * (R + 1) + r) for k, (r, b) in self.ev.items()}
        self.dom = dom
        self.imagine(self.irec)

    def entities(self):
        self.ent = None
        for p in (self.root / "ent.bin", self.root / "entities.bin", self.run / "entities.bin"):
            if p.exists() and p.stat().st_size >= self.n * 8 * ENT.itemsize:
                self.ent = np.memmap(p, ENT, "r", shape=(p.stat().st_size // (self.n * 8 * ENT.itemsize), self.n, 8))
                break

    def entwin(self, b, r0, L):
        out = np.zeros((L, 8, 11), np.float32)
        if self.ent is not None and r0 < len(self.ent):
            x = entarr(np.asarray(self.ent[r0:r0 + L, b]))
            out[:len(x)] = x
        return out

    def etarget(self, t, b):
        K = len(OK)
        ey, em, ec, ecm = np.zeros((8, K, 4), np.float32), np.zeros((8, K), np.float32), np.zeros((8, K), np.float32), np.zeros((8, K), np.float32)
        if self.ent is None or t >= len(self.ent):
            return ey, em, ec, ecm
        hi = min(t + ER + 1, self.R, len(self.ent))
        x = entarr(np.asarray(self.ent[t:hi, b]))
        T, same = len(x), np.cumprod(self.seg[t:hi, b] == self.seg[t, b]).astype(bool)
        av = (x[..., 0] > 0) & (x[..., 1] == 1)
        a = x[np.arange(T), av.argmax(1)]
        ah = av.any(1)
        for sl in range(8):
            i, c = x[0, sl, 0], x[0, sl, 1]
            if i == 0 or c == 1:
                continue
            mt = x[..., 0] == i
            r = x[np.arange(T), mt.argmax(1)]
            vis = mt.any(1) & (r[:, 10] > 0) & same
            ov = vis & ah & (np.abs(r[:, 2] - a[:, 2]) < (r[:, 4] + a[:, 4]) / 2) & (np.abs(r[:, 3] - a[:, 3]) < (r[:, 5] + a[:, 5]) / 2)
            cc = np.maximum.accumulate(ov[1:]) if T > 1 else ov[:0]
            for q, k in enumerate(OK):
                if k < T and same[k]:
                    ec[sl, q], ecm[sl, q] = cc[k - 1], 1
                    if vis[k]:
                        ey[sl, q], em[sl, q] = (r[k, 2] - x[0, sl, 2], r[k, 3] - x[0, sl, 3], r[k, 6], r[k, 7]), 1
        return ey, em, ec, ecm

    def plans(self, tick):
        self.pt, self.pg = np.zeros((self.R, self.n), bool), np.zeros((self.R, self.n, 2), np.float32)
        p, a = self.run / "plan.bin", self.run / "crl_arms.json"
        if not self.parms or not p.exists() or not a.exists() or not self.R:
            return
        own = np.zeros(self.n, bool)
        for k, v in json.load(open(a)).get("envs", {}).items():
            if k in self.parms:
                own[[b for b in v if 0 <= b < self.n]] = True
        pl = np.fromfile(p, ROW)
        pl = pl[:len(pl) // self.n * self.n].reshape(-1, self.n)
        if not len(pl) or not own.any():
            return
        pt = pl["tick"][:, 0].astype(np.int64)
        o = np.argsort(pt, kind="stable")
        i = o[np.clip(np.searchsorted(pt[o], tick), 0, len(pt) - 1)]
        q = pl[i]
        ok = (pt[i] == tick)[:, None] & (q["i"] >= 0) & ((q["flag"] & (FORCED | XP)) == 0) & own[None]
        c = np.cumsum(np.r_[np.zeros((1, self.n), np.int64), ~ok], 0)
        self.pt = np.zeros_like(ok)
        if self.R >= H:
            self.pt[:self.R - H + 1] = (c[H:] - c[:-H] == 0) & (self.seg[H - 1:] == self.seg[:self.R - H + 1])
        self.pt[max(self.R - H, 0):] = False
        self.pg = np.stack([q["gx"], q["gy"]], -1).astype(np.float32)

    def imagine(self, rec):
        tb = self.bodies
        rec = rec[(rec["root"] == self.sid) & (rec["row"] >= 0) & (rec["row"] < self.R - H) & np.isin(rec["body"], tb)]
        r, c = rec["row"].astype(np.int64), np.searchsorted(tb, rec["body"])
        ok = self.dom[r, c] >= 0
        rec, r, c = rec[ok], r[ok], c[ok]
        self.irec, self.im = rec, {(int(x["row"]), int(x["body"])): (x["chunk"].astype(np.int64), float(x["weight"])) for x in rec}
        self.ev["imag"] = (r, tb[c])
        for d in (0, 1):
            self.evi["imag", d] = np.flatnonzero(self.dom[r, c] == d)
        self.key["imag"] = np.sort(tb[c].astype(np.int64) * (self.R + 1) + r)
        self.props = int(self.pt[:, tb].sum()) + len(rec)

    def maps(self):
        p = self.run / "maps.bin"
        if not p.exists() or not len(self.starts):
            return None
        raw = p.read_bytes()
        rec = np.frombuffer(raw[:len(raw) // MAPROW.itemsize * MAPROW.itemsize], MAPROW)
        t, b, n = rec["tick"].astype(np.int64), rec["body"], self.n
        lo = np.array([j for j in np.flatnonzero(b == 0) if j + n <= len(rec) and (b[j:j + n] == np.arange(n)).all() and (t[j:j + n] == t[j]).all()], np.int64)
        hi, st = np.r_[lo[1:], len(rec)].astype(np.int64), t[lo]
        mp, ptr, last = np.full((self.R, n), -1, np.int16), 0, None
        near = lambda L, t0: L < len(lo) and abs(st[L] - t0) <= H
        for i, (r0, t0, k) in enumerate(zip(self.starts, self.tick0, self.lens)):
            L = next((L for L in range(ptr, len(lo)) if near(L, t0)), None)
            if L is None:
                L = last if last is not None and i and t0 > self.tick0[i - 1] + self.lens[i - 1] - 1 else None
            else:
                while near(L + 1, t0) and not (i + 1 < len(self.starts) and near(L + 1, self.tick0[i + 1])):
                    L += 1
                ptr = L + 1
            last = L
            if L is None:
                continue
            r, tt = rec[lo[L]:hi[L]], t0 + np.arange(k)
            for j in range(n):
                x = r[r["body"] == j]
                if len(x):
                    q = np.searchsorted(x["tick"], tt, "right") - 1
                    mp[r0:r0 + k, j] = np.where(q >= 0, x["map"][np.maximum(q, 0)], -1)
        return mp

    def mapped(self, r, b):
        return self.map is not None and self.map[r, b] > 0

    def experiments(self):
        p = self.run / "experiments.jsonl"
        rows, envs, xp = [], [], []
        if not p.exists() or not len(self.starts):
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool)
        i, prev = 0, -1
        for line in open(p):
            try:
                j = json.loads(line)
            except ValueError:
                continue
            t = j.get("tick")
            if j.get("kind") not in ("forced", "xp") or not isinstance(t, int):
                continue
            if t < prev:
                i += 1
            while i + 1 < len(self.starts) and self.tick0[i + 1] > self.tick0[i] and t >= self.tick0[i + 1]:
                i += 1
            prev = t
            if i >= len(self.starts):
                break
            if 0 <= t - self.tick0[i] < self.lens[i]:
                rows.append(self.starts[i] + t - self.tick0[i])
                envs.append(j["env"])
                xp.append(j["kind"] == "xp")
        return np.array(rows, np.int64), np.array(envs, np.int64), np.array(xp, bool)

    def frames(self, b, r0, L, out):
        for k in range(L):
            os.preadv(self.fd, [out[k]], ((r0 + k) * self.n + b) * TOK)
        return out


class Windows:
    MIX = {"uniform": 0.2, "raised": 0.2, "xp": 0.2, "forced": 0.1, "held": 0.1, "hit": 0.1, "rise": 0.1, "death": 0.05, "ent": 0.2}
    OFF = {"ent": (0, 0), "prop": (0, 0), "imag": (0, 0), "raised": (0, 0), "xp": (0, 0), "forced": (0, 0), "held": (0, 4), "hit": (1, 20), "rise": (1, 20), "place": (0, 0), "death": (1, 20)}

    def __init__(self, roots, ctx=150, warm=50, anchors=8, horizon=100, kmax=2560, seed=0, threads=16, hold=6, arm=None, remap=0.5, rwarm=5, place=None, goals=None, shuffle=None, parms=(), imagined=None, arrive=True):
        self.shuffle, self.skipped, self.parms, self.ipath, self.arrive = shuffle, {}, tuple(parms), Path(imagined) if imagined else None, arrive
        self.irec, self.imt = self.imread()
        self.src, self.arm, self.remap, self.rwarm = [Source(r, hold, arm=arm, place=place, shuffle=shuffle, parms=parms, imag=self.irec, arrive=arrive) for r in roots], arm, remap, rwarm
        self.place, self.goals = place, None if goals is None else np.asarray(goals, np.float32)
        self.MIX = dict(Windows.MIX) | ({"place": 1.25} if place is not None else {}) | ({"prop": 0.1} if self.parms else {}) | ({"imag": 0.1} if self.ipath else {})
        self.ctx, self.warm, self.A, self.horizon, self.kmax, self.hold = ctx, warm, anchors, horizon, kmax, hold
        self.L = ctx + 2 + H
        self.rng, self.lock = np.random.default_rng(seed), threading.Lock()
        self.pool = ThreadPoolExecutor(threads)
        self.weigh()

    def weigh(self):
        self.w = {}
        for c in self.MIX:
            for d in (0, 1):
                w = np.array([math.sqrt(s.cells[d]) if s.R > self.L + 2 and (c == "uniform" or len(s.evi[c, d])) else 0.0 for s in self.src])
                self.w[c, d] = w / w.sum() if w.sum() else None

    def imread(self):
        if self.ipath is None or not self.ipath.exists():
            return np.zeros(0, IMG), None
        mt = self.ipath.stat().st_mtime_ns
        return np.fromfile(self.ipath, IMG), mt

    def refresh(self, roots=()):
        grown = [i for i, s in enumerate(self.src) if s.size() != s.bytes or s.stamp() != s.lstamp]
        if self.ipath is not None and self.ipath.exists() and self.ipath.stat().st_mtime_ns != self.imt:
            self.irec, self.imt = self.imread()
            for i, s in enumerate(self.src):
                if i not in grown:
                    s.imagine(self.irec)
            grown = grown or [-1]
        for i in [i for i in grown if i >= 0]:
            self.src[i] = Source(self.src[i].root, self.hold, arm=self.arm, place=self.place, shuffle=self.shuffle, parms=self.parms, imag=self.irec, arrive=self.arrive)
        have, added = {s.root for s in self.src}, []
        for r in roots:
            if Path(r) in have or str(r) in self.skipped:
                continue
            try:
                self.src.append(Source(r, self.hold, arm=self.arm, place=self.place, shuffle=self.shuffle, parms=self.parms, imag=self.irec, arrive=self.arrive))
                added.append(len(self.src) - 1)
            except (OSError, ValueError, KeyError) as e:
                self.skipped[str(r)] = repr(e)
        if grown or added:
            self.weigh()
        return {str(self.src[i].root): self.src[i].R for i in grown + added if i >= 0}

    def valid(self, s, b, w0):
        return w0 >= 2 and w0 - 2 + self.L <= s.R and s.mseg[w0 - 2, b] == s.mseg[w0 - 3 + self.L, b] and (s.bad is None or not s.bad[w0 - 2, b])

    def draw(self, rng):
        d = int(self.w["uniform", 1] is not None and (self.w["uniform", 0] is None or rng.random() < self.remap))
        warm = self.rwarm if d else self.warm
        cats = [c for c in self.MIX if self.w[c, d] is not None]
        p = np.array([self.MIX[c] for c in cats])
        for _ in range(100):
            c = cats[rng.choice(len(cats), p=p / p.sum())]
            si = int(rng.choice(len(self.src), p=self.w[c, d]))
            s = self.src[si]
            if c == "uniform":
                b, w0 = int(rng.choice(s.bodies)), int(rng.integers(2, s.R - self.L + 3))
                if self.valid(s, b, w0) and s.mapped(w0 - 2, b) == d:
                    return si, s, b, w0, np.sort(rng.integers(warm, self.ctx, self.A)), np.zeros(self.A, np.int64)
                continue
            r, bb = s.ev[c]
            ix = s.evi[c, d]
            k = ix[rng.integers(len(ix))]
            lo, hi = self.OFF[c]
            b, t = int(bb[k]), int(r[k]) - int(rng.integers(lo, hi + 1))
            w0 = t - int(rng.integers(warm, self.ctx))
            if not self.valid(s, b, w0) or s.mapped(w0 - 2, b) != d:
                continue
            key = s.key[c]
            base = b * (s.R + 1)
            i0, i1 = np.searchsorted(key, [base + w0 + warm + lo, base + w0 + self.ctx + hi])
            cand = (key[i0:i1] - base - w0 - rng.integers(lo, hi + 1, i1 - i0)).astype(np.int64)
            cand = np.unique(cand[(cand >= warm) & (cand < self.ctx) & (cand != t - w0)])
            got = np.r_[t - w0, rng.permutation(cand)[:self.A - 1]]
            pos = np.r_[got, rng.integers(warm, self.ctx, self.A - len(got))]
            cat = np.r_[np.full(len(got), list(self.MIX).index(c)), np.zeros(self.A - len(got), np.int64)]
            o = np.argsort(pos, kind="stable")
            return si, s, b, w0, pos[o], cat[o]
        raise RuntimeError("no valid window")

    def one(self, seed):
        rng = np.random.default_rng(seed)
        si, s, b, w0, pos, cat = self.draw(rng)
        L, r0 = self.L, w0 - 2
        tok = s.frames(b, r0, L, np.empty((L, 15, 20, 64), np.int8))
        sl = slice(r0, r0 + L)
        tau = w0 + pos
        y = np.asarray(s.y[tau, b], np.float32) if s.labels else np.full((self.A, 4, 2), np.inf, np.float32)
        y[~np.isfinite(y)] = np.nan
        ab = (s.pad[tau[:, None] + np.arange(H), b][..., [1 + k for k in s.held]] > 0).any((-1, -2))
        raised = (y[..., 1] <= -RISE).any(-1) & (np.nan_to_num(s.foot[tau, b, 2].astype(np.float32)) > 0.5) & ab
        out, outm = np.zeros((self.A, 2), np.float32), np.zeros((self.A, 2), np.float32)
        gk = np.full(self.A, np.nan, np.float32)
        tokg, footg = np.zeros((self.A, 3, 15, 20, 64), np.int8), np.zeros((self.A, 3, 5), np.float32)
        uk, uy = np.zeros((self.A, len(OUTCOMES)), np.int64), np.zeros((self.A, len(OUTCOMES)), np.float32)
        hk, hy = np.zeros((self.A, len(HZ)), np.int64), np.zeros((self.A, len(HZ)), np.float32)
        pf, pw, pg = np.zeros((self.A, H, len(s.factors)), np.int64), np.zeros(self.A, np.float32), s.pg[tau, b]
        ey, em, ec, ecm = (np.stack(x) for x in zip(*[s.etarget(int(t), b) for t in tau]))
        for a, t in enumerate(tau):
            x = s.im.get((int(t), b))
            if x is not None:
                pf[a], pw[a] = x
            elif s.pt[t, b]:
                pf[a], pw[a] = s.pad[t:t + H, b], 1.0
            uk[a], uy[a] = s.utarget(t, b)
            hk[a], hy[a] = s.htarget(t, b)
            e = min(t + self.horizon + 1, s.R)
            same = s.seg[t + 1:e, b] == s.seg[t, b]
            ok = e == t + self.horizon + 1 and same.all()
            fd, hd = bool((s.term[t + 1:e, b] & same).any()), bool((s.hit[t + 1:e, b] * same).any())
            out[a] = fd, hd
            outm[a] = fd or ok, (hd or ok) and s.sense
            if s.labels:
                tg = t + int(round(math.exp(rng.uniform(0, math.log(self.kmax)))))
                if tg < s.R and s.seg[tg, b] == s.seg[t, b] and not s.flag[t + 1:tg + 1, b].any():
                    gk[a] = tg - t
                    s.frames(b, tg - 2, 3, tokg[a])
                    footg[a] = np.nan_to_num(s.foot[tg - 2:tg + 1, b].astype(np.float32))
        pv = {}
        if self.place is not None:
            pg, pk, py = np.zeros(self.A, np.int64), np.zeros(self.A, np.int64), np.zeros(self.A, np.float32)
            for a, t in enumerate(tau):
                g = s.hindsight(t, b) if rng.random() < 0.5 else None
                pg[a] = int(rng.integers(1, len(self.goals) + 1)) if g is None else g
                pk[a], py[a] = s.target(t, b, pg[a])
            pv = {"g": self.goals[pg - 1], "pk": pk, "py": py}
        pp = {"pf": pf, "pw": pw, "pg": pg} if self.parms or self.ipath else {}
        return pv | pp | {"ent": s.entwin(b, r0, L), "ey": ey, "em": em, "ec": ec, "ecm": ecm, "tok": tok, "foot": s.foot[sl, b].astype(np.float32), "pad": s.pad[sl, b].astype(np.int64), "flag": s.flag[sl, b].astype(np.int64), "hit": s.hit[sl, b].astype(np.int64),
                "dt": s.dt[sl, b].astype(np.int64), "uk": uk, "uy": uy, "hk": hk, "hy": hy, "pos": pos.astype(np.int64), "cat": cat, "raised": raised, "boot": boot(s.sid, b, tau), "y": y, "out": out, "outm": outm, "gk": gk, "tokg": tokg, "footg": footg,
                "labels": np.array(s.labels), "sense": np.array(s.sense, np.float32), "src": np.array(si), "body": np.array(b), "w0": np.array(w0), "mapped": np.array(s.mapped(w0 - 2, b))}

    def batch(self, W):
        with self.lock:
            seeds = self.rng.integers(2 ** 63, size=W)
        rows = list(self.pool.map(self.one, seeds))
        return {k: torch.from_numpy(np.stack([r[k] for r in rows])) for k in rows[0]}

    def stream(self, W, depth=4, workers=2):
        q = queue.Queue(depth)

        def fill():
            if dev is not None:
                torch.cuda.set_device(dev)
            while True:
                bt = self.batch(W)
                q.put({k: v.pin_memory() if dev is not None else v for k, v in bt.items()})

        dev = torch.cuda.current_device() if torch.cuda.is_available() else None
        for _ in range(workers):
            threading.Thread(target=fill, daemon=True).start()
        return q


def device(bt, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in bt.items()}


def stats(win, n=4096, seed=1):
    rng = np.random.default_rng(seed)
    d = [[] for _ in KS]
    for _ in range(n // 64):
        for _ in range(64):
            s = win.src[rng.choice(len(win.src), p=win.w["uniform", 0])]
            b, t = int(rng.choice(s.bodies)), int(rng.integers(0, s.R - H - 2))
            if s.mseg[t, b] != s.mseg[t + H + 1, b] or (s.bad is not None and s.bad[t, b]):
                continue
            f = s.frames(b, t, H + 2, np.empty((H + 2, 15, 20, 64), np.int8))
            p = pool(torch.from_numpy(f))
            for i, k in enumerate(KS):
                d[i].append(p[k + 1] - p[0])
    d = torch.stack([torch.stack(x) for x in d])
    return d.mean(1), d.std(1).clamp_min(1e-3)
