import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import contextlib

from couch.adapter.base import BETWEEN, CELLS, RING

GRID, K = (15, 20), 64
STICK, NB = CELLS, 9
NA = STICK + NB
NSC = 8
EFF = 8
BINS = 255
NMEM = 256
STILL = 12
HK = 32
SW0 = -1.126
ROLL = 512
HORIZONS = (1, 2, 4, 8, 16)
DREAM = 16
EVENTS = ("objective", "progress", "hurt")
OUTCOMES = EVENTS + ("death",)
LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
SPAN = 27
UNIT = 100.0
FAR, HOP, AWAY, LEAD, SETTLE, EARLY, DARK, EASE, STAY = 0.95, 60.0, 100.0, 2000.0, 1000, 0.05, 3, 8, 3.0
MARGIN = 64
PLACES, HOLD, LONG, STUCK, RECENT, NAMED = 32, 2, 50, 60, 50, 3
GUESS, VIEW = 6, 48
SIZES = {"S": dict(d=384, layers=6, heads=6), "M": dict(d=768, layers=12, heads=12), "L": dict(d=1024, layers=16, heads=16)}
EYES = ("enc.",)
BRAIN = ("inp_a", "inp_s", "inp_f", "blocks.", "norm.", "mem.", "mem_out.")
WORLD = ("roll", "dec.", "hind.", "out.", "gain", "guess")
POLICY = ("pi.", "eff.", "fast_", "sw.", "hold_b")
CRITIC = ("v.",)
CREDIT = ("u.",)
DEPTH = ("depth.", "where.")
IMAG = ("im.",)
IM_GROUPS = (("im.bridge.",), ("im.pay.",), ("im.vx.",), ("im.ux.",))
PARTS = {"eyes": EYES, "brain": BRAIN, "world": WORLD, "policy": POLICY, "critic": CRITIC, "credit": CREDIT, "depth": DEPTH, "imagine": IMAG}
HOLDOUT, CAP, NBR, NSTICK = 16, 3.0, 27, 16
FIELDS = {"tok": ((*GRID, K), np.int8), "pad": ((1 + NB,), np.uint8), "mu": ((NA + 1,), np.float16), "m": ((NMEM,), np.float16), "sc": ((NSC,), np.float16),
          "ev": ((len(EVENTS),), np.float16), "since": ((), np.uint8), "lid": ((), np.int32), "first": ((), np.bool_), "lit": ((), np.bool_), "fresh": ((), np.bool_),
          "cut": ((), np.bool_), "ok": ((), np.bool_), "went": ((), np.float16), "rung": ((), np.int8)}


def tok(x):
    return (x.float() / 32.0).clamp(-4.0, 4.0)


def pad32(p):
    p = torch.as_tensor(p)
    return torch.cat([F.one_hot(p[..., 0].long(), STICK).float(), (p[..., 1:1 + NB] > 0).float()], -1)


def policy(logits, floor=0.01):
    p = 0.99 * logits[..., :STICK].float().softmax(-1) + 0.01 / STICK
    b = (1 - 2 * floor) * torch.sigmoid(logits[..., STICK:NA].float()) + floor
    return p, b, 0.98 * torch.sigmoid(logits[..., NA].float()) + 0.01


def probs(logits, floor=0.01):
    p, b, s = policy(logits, floor)
    return torch.cat([p, b, s[..., None]], -1)


def pad_logp(p, b, a):
    s, bits = a[..., 0].long(), a[..., 1:1 + NB] > 0
    bit_lp = torch.where(bits, b.clamp(min=1e-6).log(), (1 - b).clamp(min=1e-6).log())
    return p.clamp(min=1e-6).log().gather(-1, s.unsqueeze(-1)).squeeze(-1) + bit_lp.sum(-1)


def choice_logp(p, b, s, a, sw):
    return torch.where(sw, s.log() + pad_logp(p, b, a), (1 - s).log())


def logp(logits, a, sw, floor=0.01):
    return choice_logp(*policy(logits, floor), a, sw)


def logp_probs(pp, a, sw):
    return choice_logp(pp[..., :STICK].float(), pp[..., STICK:NA].float(), pp[..., NA].float().clamp(1e-6, 1 - 1e-6), a, sw)


def forced(s):
    return ((s - 0.995).abs() < 1e-3) | ((s - 0.005).abs() < 1e-3)


def sample(logits, gen=None, floor=0.01):
    p, b, s = policy(logits, floor)
    stick = torch.multinomial(p.reshape(-1, STICK), 1, generator=gen).reshape(p.shape[:-1])
    bits = torch.bernoulli(b, generator=gen)
    return torch.cat([stick.unsqueeze(-1), bits.long()], -1).to(torch.uint8), torch.bernoulli(s, generator=gen).bool()


def entropy(logits, floor=0.01):
    p, _, s = policy(logits, floor)
    return s.detach() * -(p * p.log()).sum(-1)


def kl_probs(pp, logits, floor=0.01):
    p0, b0 = pp[..., :STICK].float().clamp(min=1e-6), pp[..., STICK:NA].float().clamp(1e-6, 1 - 1e-6)
    p1, b1, s1 = policy(logits, floor)
    s0 = torch.where(forced(pp[..., NA].float()), s1.detach(), pp[..., NA].float().clamp(1e-6, 1 - 1e-6))
    kp = (p0 * (p0.log() - p1.log())).sum(-1) + (b0 * (b0.log() - b1.log()) + (1 - b0) * ((1 - b0).log() - (1 - b1).log())).sum(-1)
    return s0 * (s0.log() - s1.log()) + (1 - s0) * ((1 - s0).log() - (1 - s1).log()) + s0 * kp


def tilted(pp, w):
    stick = pp[..., :STICK].float().clamp(min=1e-6) * w[..., :STICK].exp()
    rest = torch.sigmoid(torch.logit(pp[..., STICK:].float().clamp(1e-4, 1 - 1e-4)) + w[..., STICK:])
    return torch.cat([stick / stick.sum(-1, keepdim=True), rest[..., :NB], torch.where(forced(pp[..., NA].float()), pp[..., NA].float(), rest[..., NB])[..., None]], -1)


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


class TwoHot(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("bins", torch.linspace(-20.0, 20.0, BINS))

    def mean(self, logits):
        return symexp((logits.float().softmax(-1) * self.bins).sum(-1))

    def loss(self, logits, x):
        x = symlog(x.float()).clamp(-20.0, 20.0)
        i = torch.bucketize(x, self.bins).clamp(1, BINS - 1)
        lo, hi = self.bins[i - 1], self.bins[i]
        w = ((x - lo) / (hi - lo)).clamp(0.0, 1.0)
        logp = logits.float().log_softmax(-1)
        lower = logp.gather(-1, (i - 1).unsqueeze(-1)).squeeze(-1)
        upper = logp.gather(-1, i.unsqueeze(-1)).squeeze(-1)
        return -((1 - w) * lower + w * upper)


def discounted_sum(values, discount):
    width = 1
    while width < values.shape[1]:
        values = torch.cat((values[:, :-width] + discount[:, :-width] * values[:, width:], values[:, -width:]), dim=1)
        discount = torch.cat((discount[:, :-width] * discount[:, width:], discount[:, -width:]), dim=1)
        width *= 2
    return values


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dh = h, d // h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, bias, cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if cache is not None:
            kc, vc, slot = cache
            kc[:, :, slot] = k[:, :, 0]
            vc[:, :, slot] = v[:, :, 0]
            k, v = kc, vc
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.o(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class Decoder(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.seed = nn.Linear(r, 256 * 4 * 5)
        self.c1, self.c2, self.c3 = nn.Conv2d(256, 128, 3, 1, 1), nn.Conv2d(128, 64, 3, 1, 1), nn.Conv2d(64, K, 3, 1, 1)

    def forward(self, s):
        x = F.gelu(self.seed(s)).view(-1, 256, 4, 5)
        x = F.gelu(self.c1(F.interpolate(x, (8, 10), mode="nearest")))
        x = F.gelu(self.c2(F.interpolate(x, GRID, mode="nearest")))
        return self.c3(x).permute(0, 2, 3, 1)


class Depth(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.eye = nn.Sequential(nn.Conv2d(K, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 256, 3, 2, 1), nn.GELU(), nn.Conv2d(256, 256, 3, 2, 1), nn.GELU(), nn.Flatten(),
                                 nn.Linear(256 * 4 * 5, d))
        self.time = nn.ModuleList(nn.Conv1d(d, d, 3, dilation=k) for k in (1, 3, 9))
        self.out = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, 3))
        self.register_buffer("far", torch.zeros(()))
        self.register_buffer("seen", torch.zeros((), dtype=torch.long))
        with torch.no_grad():
            self.out[-1].bias.copy_(torch.tensor([1.0, 4.0, -3.0]))

    def forward(self, x, lit):
        B, L = x.shape[:2]
        z = self.eye(tok(x.reshape(B * L, *GRID, K)).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)).view(B, L, -1)
        z = (z * lit[..., None]).transpose(1, 2)
        for conv in self.time:
            z = z + F.gelu(conv(F.pad(z, (2 * conv.dilation[0], 0))))
        with torch.autocast(z.device.type, enabled=False):
            return self.out(z.transpose(1, 2).float())

    def read(self, y):
        return HOP * y[..., 0].round().clamp(0, 15), (F.softplus(-y[..., 2]) * (LEAD / UNIT)).clamp(max=AWAY), torch.expm1(y[..., 1].clamp(0, 9)) * (10 / UNIT) >= STAY


class Where(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.eye = nn.Sequential(nn.Conv2d(K, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 256, 3, 2, 1), nn.GELU(), nn.Conv2d(256, 256, 3, 2, 1), nn.GELU(), nn.Flatten(),
                                 nn.Linear(256 * 4 * 5, d), nn.GELU(), nn.Linear(d, PLACES))
        nn.init.zeros_(self.eye[-1].weight)
        nn.init.zeros_(self.eye[-1].bias)

    def forward(self, x):
        lead = x.shape[:-3]
        y = self.eye(tok(x.reshape(-1, *GRID, K)).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last))
        with torch.autocast(y.device.type, enabled=False):
            return y.float().view(*lead, PLACES)


def where_at(logits):
    return logits.float().softmax(-1) @ torch.arange(PLACES, device=logits.device, dtype=torch.float32)


class Ladder:
    def __init__(self, n):
        self.at, self.top, self.read, self.held = (np.zeros(n, np.int64) for _ in range(4))
        self.fresh, self.other, self.anywhere = np.ones(n, bool), np.zeros(n, np.int64), np.zeros(n, bool)

    def reset(self):
        """A new goal or a renumbered ladder: every body starts over, once anywhere it is read steadily (LONG reads), and nothing is furthest yet."""
        self.at[:], self.top[:], self.held[:], self.other[:] = 0, 0, 0, 0
        self.fresh[:], self.anywhere[:] = True, True

    def step(self, read, lit, first, died):
        first, died, lit = np.asarray(first, bool), np.asarray(died, bool), np.asarray(lit, bool)
        self.at[first], self.top[first] = 0, 0
        self.fresh |= first | died
        self.other = np.where(lit, np.where(read == self.at, 0, self.other + 1), self.other)
        seen = lit & (read > 0)
        self.held = np.where(seen, np.where(read == self.read, self.held + 1, 1), np.where(lit, 0, self.held))
        self.read = np.where(seen, read, self.read)
        r, firm = self.read, seen & (self.held >= HOLD)
        start = firm & self.fresh & ((r <= np.maximum(self.top, 1)) | (self.anywhere & (self.held >= LONG)))
        near = firm & ~self.fresh & ((r == self.at - 1) | ((r == self.at + 1) & (self.other <= RECENT)))
        down = firm & ~self.fresh & (r < self.at - 1) & (self.held >= LONG)
        jump = firm & ~start & (r > self.at + 1) & (self.held >= STUCK)
        went = np.where(near | down, r - self.at, 0)
        self.at = np.where(start | near | down | jump, r, self.at)
        self.other = np.where(start | near | down | jump, 0, self.other)
        self.fresh &= ~(start | jump)
        self.anywhere &= ~(start | jump | first)
        self.top = np.maximum(self.top, self.at)
        return went.astype(np.float32)


def renumber(w, b, was=None):
    """A place reading's last layer carried over to a new ladder: was[j] is the old number of new place j (0: a new place, read nowhere until the store teaches it);
    without was (a new goal) every place is unread and every frame reads 0, off the way."""
    if was is None:
        return torch.zeros_like(w), torch.zeros_like(b)
    W, B = w.clone(), b.clone()
    for j, old in enumerate(was):
        W[j], B[j] = (w[old], b[old]) if old > 0 or j == 0 else (torch.zeros_like(w[0]), b.min() - 1)
    return W, B


def follow(net, stepped, before, after, aim):
    """The goal or its ladder changed under a running learner (before, after: the store's (goal, place names)): its place reading and its counts of steps on to each
    place are carried over to the new numbers on the same goal (aim["was"]), and cleared for a new goal. True when renumbered."""
    was = aim.get("was") if after[0] == before[0] and len(aim.get("was") or []) == len(after[1]) + 1 else None
    if was is not None and [after[1][j - 1] for j, o in sorted(enumerate(was), key=lambda x: x[1]) if o > 0] != list(before[1]):
        was = None
    last = net.where.eye[-1]
    with torch.no_grad():
        w, b = renumber(last.weight, last.bias, was)
        last.weight.copy_(w)
        last.bias.copy_(b)
    stepped[:] = [stepped[o] if o > 0 or j == 0 else 0 for j, o in enumerate(was)] + [0] * (len(stepped) - len(was)) if was else 0
    return was is not None


def eased(high, whole):
    total, n = (F.pad((x * whole).cumsum(1), (EASE, 0)) for x in (high, torch.ones_like(high)))
    return (total[:, EASE:] - total[:, :-EASE]) / (n[:, EASE:] - n[:, :-EASE]).clamp(min=1)


def scenes(lit, first, age, cut):
    L = lit.shape[1]
    i = torch.arange(L, device=lit.device)
    dark = (~lit).long().cumsum(1)
    since = torch.where(lit, dark, -1).cummax(1).values
    run = torch.where(since >= 0, dark - since, dark + age[:, 2:3].clamp(min=0))
    change = lit & (torch.cat([age[:, 2:3].clamp(min=0), run[:, :-1]], 1) >= DARK) & ~first
    last = torch.where(change | first, i, -1).cummax(1).values
    born = torch.where(first, i, -1).cummax(1).values
    at, count, dead = born.clamp(min=0), change.long().cumsum(1), F.pad(cut[:, :-1].long().cumsum(1), (1, 0))
    hops = torch.where(born >= 0, count - count.gather(1, at), age[:, :1] + count)
    return hops, torch.where(last >= 0, i - last, age[:, 1:2] + 1 + i), torch.where(born >= 0, dead == dead.gather(1, at), (age[:, :1] >= 0) & (dead == 0))


def near_cells():
    """Each stick cell's two neighbours by angle (the running ring interleaves the 16 outer cells and the 16 finer directions; the walking ring has 8 cells; the
    centre has none): the pad's own geometry."""
    run = [c for k in range(16) for c in (RING[k][1], 25 + k)]
    walk = [c for _, c in sorted((math.atan2(j, i), 5 * (j + 2) + i + 2) for i in (-1, 0, 1) for j in (-1, 0, 1) if max(abs(i), abs(j)) == 1)]
    near = torch.full((STICK, 2), -1, dtype=torch.long)
    for ring in (run, walk):
        for i, c in enumerate(ring):
            near[c] = torch.tensor([ring[i - 1], ring[(i + 1) % len(ring)]])
    return near


class Imagine(nn.Module):
    """Practice in imagination. bridge reads a rolled latent as the brain's state of the imagined tick (residual on the root's real state, so it starts as a copy);
    pay prices the imagined ticks (ladder steps on and back as counts, the depth stride summed), at each horizon; vx is a critic of every pay but wonder (real rows
    only), read at the end of an imagined branch; ux is the credit the imagined branches give each part of the pad, in the credit head's algebra. Buffers: copy_err
    (how far the brain's state moves in k ticks), pay_sd, the trust statistics and beta (how far the imagined credit may lean the policy)."""

    def __init__(self, d):
        super().__init__()
        self.bridge = nn.Sequential(nn.Linear(ROLL, 512), nn.GELU(), nn.Linear(512, d))
        self.pay = nn.Sequential(nn.Linear(ROLL, 256), nn.GELU(), nn.Linear(256, 3 * len(HORIZONS)))
        self.vx = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, BINS))
        self.ux = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, NA + 1))
        for m in (self.bridge[-1], self.pay[-1], self.vx[-1], self.ux[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        with torch.no_grad():
            self.pay[-1].bias.view(len(HORIZONS), 3)[:, :2] = -3.0
        self.register_buffer("copy_err", torch.zeros(DREAM + 1))
        self.register_buffer("pay_sd", torch.ones(()))
        self.register_buffer("stats", torch.zeros(2, 9))
        self.register_buffer("beta", torch.zeros(()))
        self.register_buffer("near", near_cells())

    def lift(self, h0, s):
        return h0 + self.bridge(s)


class Net(nn.Module):
    def __init__(self, size="S", ctx=256, floor=0.01):
        super().__init__()
        c = SIZES[size]
        d = c["d"]
        self.cfg, self.ctx, self.heads, self.d, self.floor = {"one": 2, "size": size, "ctx": ctx, "button_floor": floor}, ctx, c["heads"], d, floor
        self.enc = nn.Sequential(nn.Conv2d(K, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 256, 3, 2, 1), nn.GELU(), nn.Conv2d(256, 512, 3, 2, 1), nn.GELU(), nn.Flatten(),
                                 nn.Linear(512 * 4 * 5, d))
        self.inp_a, self.inp_s, self.inp_f = nn.Linear(NA, d), nn.Linear(NSC, d), nn.Parameter(torch.zeros(d))
        self.blocks = nn.ModuleList(Block(d, self.heads) for _ in range(c["layers"]))
        self.norm = nn.LayerNorm(d)
        self.register_buffer("slopes", torch.tensor([2.0 ** (-8.0 * (i + 1) / self.heads) for i in range(self.heads)]))
        self.mem, self.mem_out = nn.GRU(d, NMEM, batch_first=True), nn.Linear(NMEM, d)
        self.pi = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, NA))
        self.eff = nn.Linear(EFF * NB, 512)
        self.fast_w, self.fast_b = nn.Parameter(torch.zeros(NA, d)), nn.Parameter(torch.zeros(NA))
        self.sw = nn.Linear(512, 1)
        self.hold_b = nn.Parameter(torch.zeros(HK))
        self.v = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, BINS))
        self.u = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, NA + 1))
        self.roll_in, self.roll, self.dec = nn.Linear(d, ROLL), nn.GRUCell(NA, ROLL), Decoder(ROLL)
        self.hind = nn.Sequential(nn.Linear(2 * d, 512), nn.GELU(), nn.Linear(512, NA))
        self.out, self.depth, self.where = nn.Linear(ROLL, len(OUTCOMES) + 3), Depth(), Where()
        self.gain = nn.Linear(ROLL, len(HORIZONS))
        self.register_buffer("gain_sd", torch.ones(()))
        self.guess = nn.ModuleList(nn.Sequential(nn.Linear(ROLL, 128), nn.GELU(), nn.Linear(128, VIEW)) for _ in range(GUESS))
        self.register_buffer("guess_view", torch.randn(d, VIEW, generator=torch.Generator().manual_seed(7)) / d ** 0.5)
        self.register_buffer("guess_scale", torch.zeros(()))
        self.register_buffer("guess_mean", torch.zeros(()))
        nn.init.zeros_(self.sw.weight)
        nn.init.constant_(self.sw.bias, SW0)
        for m in (self.mem_out, self.eff, self.v[-1], self.u[-1], self.hind[-1], self.out, self.gain):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.im = Imagine(d)  # last, so every older weight keeps its place (and a carried optimizer its order)

    def encode(self, x):
        B, T = x.shape[:2]
        return self.enc(tok(x.reshape(B * T, *GRID, K)).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)).view(B, T, -1)

    def embed(self, a, sc, f, e):
        return e + self.inp_a(pad32(a)) + self.inp_s(sc.float()) + f.float().unsqueeze(-1) * self.inp_f

    def bias(self, T, dev, dtype, born=None):
        i = torch.arange(T, device=dev)
        dist = (i[:, None] - i[None, :]).float()
        b = (-self.slopes[:, None, None] * dist).masked_fill((dist < 0) | (dist >= self.ctx), float("-inf"))
        if born is not None:
            b = b[None].masked_fill(i[None, None, None, :] < born[:, None, :, None], float("-inf"))
        return b.to(dtype)

    def forward(self, a, sc, f, e):
        z = self.embed(a, sc, f, e)
        born = torch.where(f, torch.arange(f.shape[1], device=f.device), 0).cummax(1).values if f.any() else None
        bias = self.bias(z.shape[1], z.device, z.dtype, born)
        for blk in self.blocks:
            z = blk(z, bias)
        return self.norm(z)

    def act(self, h, e, since=None):
        y = self.pi[1](self.pi[0](h) + self.eff(e.to(h.dtype)))
        pad = self.pi[2](y).float() + 4.0 * torch.tanh((h.float() @ self.fast_w.T + self.fast_b) / 4.0)
        sw = self.sw(y).float()
        if since is not None:
            k = since.long()
            sw = sw + torch.where(k > 0, self.hold_b[k.clamp(1, HK) - 1], 0.0)[..., None]
        return torch.cat([pad, sw], -1)


def weights_hash(state, parts=("",)):
    m = hashlib.sha1()
    for k, v in sorted(state.items()):
        if k.startswith(parts):
            m.update(k.encode())
            m.update(v.detach().float().cpu().numpy().tobytes())
    return m.hexdigest()


def adopt(old, cfg):
    if not cfg.get("onpolicy"):
        raise SystemExit("a checkpoint without the learned hold cannot be adopted")
    s = {k: v for k, v in old.items() if k.startswith(EYES + BRAIN + POLICY + ("slopes", "v.0."))}
    if "rs_pi.bias" in old:
        s["pi.0.bias"] = old["pi.0.bias"] + old["rs_pi.bias"]
    if "rs_v.bias" in old:
        s["v.0.bias"] = old["v.0.bias"] + old["v.0.weight"] @ old["rs_v.bias"]
    if "objective_prices" not in cfg and old["v.2.weight"].shape[0] == 2 * BINS:
        s["v.2.weight"], s["v.2.bias"] = old["v.2.weight"][:BINS], old["v.2.bias"][:BINS]
    return s


def widen(state, axes=(("inp_a.weight", 1), ("pi.2.weight", 0), ("pi.2.bias", 0), ("fast_w", 0), ("fast_b", 0), ("u.2.weight", 0), ("u.2.bias", 0), ("hind.2.weight", 0),
                        ("hind.2.bias", 0), ("roll.weight_ih", 1))):
    if "inp_a.weight" not in state or state["inp_a.weight"].shape[1] != 25 + NB:
        return state, False
    out = dict(state)
    for name, ax in axes:
        if name not in state:
            continue
        x = state[name].movedim(ax, 0)
        fine = torch.stack([(x[a] + x[b]) / 2 for a, b in BETWEEN]) - (math.log(2) if name == "pi.2.bias" else 0.0)
        out[name] = torch.cat([x[:25], fine, x[25:]]).movedim(0, ax).contiguous()
    return out, True


def wide_mu(mu):
    if mu.shape[-1] == NA + 1:
        return mu
    return np.concatenate([mu[..., :25], np.zeros(mu.shape[:-1] + (STICK - 25,), mu.dtype), mu[..., 25:]], -1)


def load_net(path, dev):
    s = torch.load(path, map_location="cpu", weights_only=False)
    cfg = s["cfg"]
    state = s["net"] if cfg.get("one") == 2 else adopt(s["net"], cfg)
    state, widened = widen(state)
    wide = "out.weight" in state and len(state["out.weight"]) == len(OUTCOMES) + 4
    if wide:
        keep = [i for i in range(len(OUTCOMES) + 4) if i != len(OUTCOMES)]
        state = state | {"out.weight": state["out.weight"][keep], "out.bias": state["out.bias"][keep]}
    net = Net(cfg["size"], cfg["ctx"], cfg.get("button_floor", 0.01))
    fresh = sorted(k for k in net.state_dict() if k not in state) + ["out (one output dropped)"] * wide + ["the stick's 16 finer directions (from their neighbours)"] * widened
    if any(k.startswith(EYES + BRAIN + POLICY) for k in fresh):
        raise SystemExit(f"{path} does not hold the eyes, brain and policy of One: missing {fresh}")
    net.load_state_dict(state, strict=False)
    net.to(dev).eval().mem.flatten_parameters()
    return net, s, fresh


def publish(obj, path):
    path = str(path)
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


class Cache:
    def __init__(self, net, n, dev, dtype=torch.bfloat16):
        L, dh = len(net.blocks), net.d // net.heads
        self.k = torch.zeros(L, n, net.heads, net.ctx, dh, device=dev, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.tick = torch.full((net.ctx,), -10 ** 9, device=dev, dtype=torch.long)
        self.born = torch.zeros(n, device=dev, dtype=torch.long)
        self.t = 0

    def bias(self, net, dtype):
        age = (self.t - self.tick).float()
        b = (-net.slopes[:, None] * age[None]).masked_fill(age[None] >= net.ctx, float("-inf"))[None, :, None, :]
        return b.masked_fill((self.tick[None] < self.born[:, None])[:, None, None, :], float("-inf")).to(dtype)


def mem_cell(net, h, m):
    g = net.mem
    with torch.autocast(h.device.type, enabled=False):
        gi, gh = F.linear(h.float(), g.weight_ih_l0, g.bias_ih_l0), F.linear(m.float(), g.weight_hh_l0, g.bias_hh_l0)
        r, z = torch.sigmoid(gi[..., :NMEM] + gh[..., :NMEM]), torch.sigmoid(gi[..., NMEM:2 * NMEM] + gh[..., NMEM:2 * NMEM])
        return (1 - z) * torch.tanh(gi[..., 2 * NMEM:] + r * gh[..., 2 * NMEM:]) + z * m.float()


def mem_tick(net, y, m, f):
    m = m * ~f[:, None]
    return y + net.mem_out(m.to(y.dtype)).to(y.dtype), mem_cell(net, y, m), m


@torch.no_grad()
def step(net, cache, x, a, sc, f):
    z = net.embed(a[:, None], sc[:, None], f[:, None], net.encode(x[:, None]))
    slot = cache.t % net.ctx
    cache.tick[slot] = cache.t
    cache.born[f] = cache.t
    bias = cache.bias(net, z.dtype)
    for l, blk in enumerate(net.blocks):
        z = blk(z, bias, (cache.k[l], cache.v[l], slot))
    cache.t += 1
    return net.norm(z)[:, 0]


def unroll(net, bt, warm=0, views=False):
    x = bt["tok"][:, 1:]
    if warm > 1:
        with torch.no_grad():
            before = net.encode(x[:, :warm - 1])
        e = torch.cat([before, net.encode(x[:, warm - 1:])], 1)
    else:
        e = net.encode(x)
    first = bt["first"][:, 1:]
    y = net(bt["pad"][:, :-1], bt["sc"][:, 1:], first, e)
    m0 = bt["m0"].float() * ~first[:, :1]
    with torch.autocast(y.device.type, enabled=False):
        out, _ = net.mem(y.float(), m0[None].contiguous())
        again = torch.nonzero(first[:, 1:]).tolist()
        if again:
            out = out.clone()
            for b, p in again:
                out[b, p + 1:] = net.mem(y[b:b + 1, p + 1:].float())[0][0]
    m = torch.cat([m0[:, None], out[:, :-1]], 1) * ~first[..., None]
    h = F.pad(y + net.mem_out(m.to(y.dtype)).to(y.dtype), (0, 0, 1, 0))
    return (h, F.pad(e, (0, 0, 1, 0))) if views else h


def forecast(net, h, pads):
    start = s = torch.tanh(net.roll_in(h))
    out = []
    for i in range(pads.shape[1]):
        s = net.roll(pad32(pads[:, i]).to(s.dtype), s)
        if i + 1 in HORIZONS:
            out.append(s)
    return start, torch.stack(out, 1)


def seams(bt):
    lid, cut, ok, first = (bt[k] for k in ("lid", "cut", "ok", "first"))
    return F.pad((~((lid[:, 1:] == lid[:, :-1]) & ~cut[:, :-1] & ok[:, :-1] & ~first[:, 1:])).long().cumsum(1), (1, 0))


def forecast_pairs(bt, P, rows, horizons=HORIZONS):
    lit, before = bt["lit"], seams(bt)
    L = lit.shape[1]
    end = rows[..., None] + torch.tensor(horizons, device=rows.device)
    at = end.clamp(max=L - 1)
    flat = at.flatten(1)
    clean = before.gather(1, flat).view_as(at) == before.gather(1, rows)[..., None]
    return at, (end <= L - 1) & clean & lit.gather(1, rows)[..., None] & lit.gather(1, flat).view_as(at)


def outcomes(bt, rows):
    cut, lit, before = bt["cut"], bt["lit"], seams(bt)
    B, L = lit.shape
    i = torch.arange(L, device=rows.device)
    ahead = F.pad(torch.where(cut, i, L).flip(1).cummin(1).values.flip(1)[:, 1:], (0, 1), value=L).gather(1, rows)[..., None]
    far = rows[..., None] + torch.tensor(HORIZONS, device=rows.device)
    end = torch.minimum(far, ahead)
    at = end.clamp(max=L - 1)
    valid = (end <= L - 1) & (before.gather(1, at.flatten(1)).view_as(at) == before.gather(1, rows)[..., None]) & lit.gather(1, rows)[..., None]
    total = bt["ev"].float().cumsum(1)
    b = torch.arange(B, device=rows.device)[:, None, None]
    happened = (total[b, at] - total[b, rows[..., None]]) > 0
    return valid, torch.cat([happened, (ahead <= far)[..., None]], -1).float()


def guessed(net, s):
    return torch.stack([g(s) for g in net.guess], -2)


@torch.no_grad()
def wonders(net, h, pad, P, T):
    L, H = pad.shape[1], max(HORIZONS)
    rows = torch.arange(P, P + T, device=h.device)
    with torch.autocast(h.device.type, enabled=False):
        s = torch.tanh(net.roll_in(h[:, P:P + T].float())).flatten(0, 1)
        for i in range(H):
            s = net.roll(pad32(pad[:, (rows + i).clamp(max=L - 1)]).flatten(0, 1), s)
        return guessed(net, s).var(-2).mean(-1).view(-1, T), (rows + H <= L - 1)[None]


def forecast_loss(net, h, bt, P, anchors=48, gen=None, shuffle=False, views=None, depth=None):
    B, L = bt["lit"].shape
    T, dev, H = L - P - 1, h.device, max(HORIZONS)
    rows = P + torch.stack([torch.randperm(T, device=dev, generator=gen)[:anchors] for _ in range(B)])
    at, valid = forecast_pairs(bt, P, rows)
    b = torch.arange(B, device=dev)
    pads = bt["pad"][b[:, None, None], (rows[..., None] + torch.arange(H, device=dev)).clamp(max=L - 1)].flatten(0, 1)
    if shuffle:
        pads = pads[torch.randperm(len(pads), device=dev, generator=gen)]
    start, rolled = forecast(net, h[b[:, None], rows].flatten(0, 1), pads)
    states = rolled[valid.flatten(0, 1)]
    pred = net.dec(states).float()
    who = b[:, None, None].expand_as(at)[valid]
    with torch.no_grad():
        target, now = tok(bt["tok"][who, at[valid]]), tok(bt["tok"][who, rows[..., None].expand_as(at)[valid]])
    err = (pred - target).square().mean((1, 2, 3))
    loss = err.mean() if len(err) else h.sum() * 0
    live, known = outcomes(bt, rows)
    miss = F.binary_cross_entropy_with_logits(net.out(rolled).float().view(B, -1, len(HORIZONS), len(OUTCOMES) + 3)[..., :len(OUTCOMES)], known, reduction="none")[live]
    if len(miss):
        loss = loss + miss.sum(-1).mean()
    with torch.no_grad(), torch.autocast(dev.type, enabled=False):
        turned, near = (h[b[:, None], at[..., -1]] - h[b[:, None], rows]).float() @ net.guess_view, valid[..., -1]
        if int(near.sum()) > 8:
            net.guess_scale.copy_(turned[near].std() if net.guess_scale == 0 else net.guess_scale.lerp(turned[near].std(), 0.01))
        turned, near = turned / net.guess_scale.clamp(min=1e-6), near & (net.guess_scale > 0)
    with torch.autocast(dev.type, enabled=False):
        apart = (guessed(net, rolled[:, -1].detach().float()).view(B, -1, GUESS, VIEW) - turned[:, :, None]).square().mean(-1)[near]
    if len(apart):
        loss = loss + apart.mean()
    if depth is not None:
        read, whole = depth[:2]
        placed = F.smooth_l1_loss(net.out(start).float()[:, len(OUTCOMES):].view(B, -1, 3), read[b[:, None], rows], reduction="none")[whole.gather(1, rows)]
        loss = loss + (placed.sum(-1).mean() if len(placed) else 0)
    drawn = bt["fresh"].gather(1, rows)[..., None].expand_as(at)[valid]
    looked = views is not None and bool(drawn.any())
    if looked:
        row = rows[..., None].expand_as(at)[valid][drawn]
        who, later = who[drawn], at[valid][drawn]
        if shuffle:
            mix = torch.randperm(len(who), device=dev, generator=gen)
            later, other = later[mix], who[mix]
        else:
            other = who
        pad = bt["pad"][who, row]
        with torch.no_grad(), torch.autocast(dev.type, enabled=False):
            ef = (bt["pad"][..., 1:] > 0).float().unfold(1, EFF, 1)[who, row - EFF].transpose(-1, -2).flatten(-2)
            expected = net.act(h[who, row].float(), ef, bt["since"][who, row])
            prior = pad_logp(*policy(expected, net.floor)[:2], pad)
        hint = F.pad(net.hind(torch.cat([h[who, row], views[other, later]], -1)).float(), (0, 1))
        back = pad_logp(*policy(expected + hint, net.floor)[:2], pad)
        loss = loss - back.mean()
    with torch.no_grad():
        k = torch.arange(len(HORIZONS), device=dev).expand_as(at)[valid]
        copy = (now - target).square().mean((1, 2, 3))
        st = {"f_loss": float(err.mean()) if len(err) else 0.0, "f_pairs": len(err), "f_var": float((target - target.mean(0)).square().mean()) if len(err) > 1 else 0.0}
        if looked:
            st |= {"hind": float(-back.mean()), "hind_prior": float(-prior.mean()), "hind_pairs": len(back)}
        for j, horizon in enumerate(HORIZONS):
            if (k == j).any():
                st[f"f{horizon}"], st[f"c{horizon}"] = float(err[k == j].mean()), float(copy[k == j].mean())
        if len(miss):
            rate = known[live].mean(0).clamp(1e-6, 1 - 1e-6)
            st |= {"o_pairs": len(miss)} | {f"o_{name}": float(miss[:, j].mean()) for j, name in enumerate(OUTCOMES)}
            st |= {f"o_{name}_rate": float(-(rate[j] * rate[j].log() + (1 - rate[j]) * (1 - rate[j]).log())) for j, name in enumerate(OUTCOMES)}
        if depth is not None and len(placed):
            st["h_here"] = float(placed.mean())
        if len(apart):
            st["g_loss"] = float(apart.mean())
    return loss, st


def plan_loss(net, th, h, bt, P, prices, gamma, depth=None, anchors=48, gen=None, shuffle=False, q=None, roll=False):
    B, L = bt["lit"].shape
    T, dev, H = L - P - 1, h.device, max(HORIZONS)
    if T <= H:
        return h.sum() * 0, {}
    with torch.no_grad():
        q = q if q is not None else parts(net, th, bt, h, P, prices, gamma, depth)
        r = q["r"].float()
        rows = P + torch.stack([torch.randperm(T - H, device=dev, generator=gen)[:anchors] for _ in range(B)])
        valid = forecast_pairs(bt, P, rows)[1]
        b = torch.arange(B, device=dev)
        pads = bt["pad"][b[:, None, None], rows[..., None] + torch.arange(H, device=dev)].flatten(0, 1)
        if shuffle:
            pads = pads[torch.randperm(len(pads), device=dev, generator=gen)]
        total = F.pad(r.cumsum(1), (1, 0))
        paid = total[b[:, None, None], rows[..., None] - P + torch.tensor(HORIZONS, device=dev)] - total[b[:, None], rows - P][..., None]
        if int(valid[..., -1].sum()) > 8:
            net.gain_sd.lerp_(paid[..., -1][valid[..., -1]].std().clamp(min=1e-4), 0.01)
        sd = net.gain_sd.clamp(min=1e-4)
    states = forecast(net, h[b[:, None], rows].detach().flatten(0, 1), pads)[1]
    said = net.gain(states).float().view(B, -1, len(HORIZONS), len(HORIZONS)).diagonal(dim1=-2, dim2=-1)
    if not valid.any():
        return h.sum() * 0, {}
    loss = F.smooth_l1_loss(said[valid], (paid / sd)[valid])
    # the pay imagination prices: ladder steps on and back as counts, the depth stride summed, up to the death; on the roll's states, which it does not move
    with torch.no_grad():
        n_on, n_back, dsum = pay_targets(bt, P, q, rows)
        live = outcomes(bt, rows)[0]
        if bool(live[..., -1].any()) and float(dsum[..., -1][live[..., -1]].std()) > 0:
            net.im.pay_sd.lerp_(dsum[..., -1][live[..., -1]].std().clamp(min=1e-4), 0.01)
    with torch.autocast(dev.type, enabled=False):
        lr = net.im.pay((states if roll else states.detach()).float()).view(B, -1, len(HORIZONS), len(HORIZONS), 3).diagonal(dim1=2, dim2=3).transpose(-1, -2)
        l_on, l_back = lr[..., 0].clamp(-10, 3), lr[..., 1].clamp(-10, 3)
        dev_pay = (l_on.exp() - n_on * l_on) + (l_back.exp() - n_back * l_back) + (lr[..., 2] - dsum / net.im.pay_sd.clamp(min=1e-4)).square()
        l_pay = dev_pay[live].mean() if live.any() else h.sum() * 0
    loss = loss + l_pay
    with torch.no_grad():
        far, want = said[..., -1][valid[..., -1]] * sd, paid[..., -1][valid[..., -1]]
        st = {"plan_loss": float(loss), "plan_sd": float(sd), "plan_r2": float(1 - (far - want).square().mean() / want.var().clamp(min=1e-9)) if len(want) > 8 else 0.0,
              "pay_loss": float(l_pay), "pay_sd": float(net.im.pay_sd)}
        if bool(live[..., -1].any()):
            got = net.im.pay_sd * lr[..., -1, 2][live[..., -1]]
            want_d = dsum[..., -1][live[..., -1]]
            st["pay_depth_r2"] = float(1 - (got - want_d).square().mean() / want_d.var().clamp(min=1e-9)) if len(want_d) > 8 else 0.0
            st["pay_on_rate"] = float(lr[..., -1, 0][live[..., -1]].clamp(-10, 3).exp().mean())
            st["pay_on_seen"] = float(n_on[..., -1][live[..., -1]].mean())
    return loss, st


def rolled(net, h, pads):
    """The latent rolled one tick per pad from the brain's state h: [N, H, ROLL], the state after each pad (tick t+1 .. t+H)."""
    s, out = torch.tanh(net.roll_in(h)), []
    for i in range(pads.shape[1]):
        s = net.roll(pad32(pads[:, i]).to(s.dtype), s)
        out.append(s)
    return torch.stack(out, 1)


def dream_rows(bt, P, anchors, gen=None):
    """Start ticks inside the trained part of the windows from which DREAM ticks of the real pads stay inside it; with each later tick and whether it is in the same
    stretch of one life (no death, new life or gap between)."""
    B, L = bt["lit"].shape
    T, dev = L - P - 1, bt["lit"].device
    rows = P + torch.stack([torch.randperm(T - DREAM, device=dev, generator=gen)[:anchors] for _ in range(B)])
    at = rows[..., None] + torch.arange(1, DREAM + 1, device=dev)
    before = seams(bt)
    same = before.gather(1, at.flatten(1)).view_as(at) == before.gather(1, rows)[..., None]
    return rows, at, same


def kl_full(pp, logits, floor=0.01):
    """KL of every part of the pad's odds (switch, stick, each button), not weighted by the switch: the bridge must carry what the policy reads even at hold ticks."""
    p0, b0, s0 = pp[..., :STICK].float().clamp(min=1e-6), pp[..., STICK:NA].float().clamp(1e-6, 1 - 1e-6), pp[..., NA].float().clamp(1e-6, 1 - 1e-6)
    p1, b1, s1 = policy(logits, floor)

    def bern(a, b):
        return a * (a.log() - b.clamp(1e-6, 1 - 1e-6).log()) + (1 - a) * ((1 - a).log() - (1 - b).clamp(1e-6, 1 - 1e-6).log())

    return (p0 * (p0.log() - p1.clamp(min=1e-6).log())).sum(-1) + bern(b0, b1).sum(-1) + bern(s0, s1)


@contextlib.contextmanager
def frozen(net, prefixes):
    """The named weights take no gradient inside the block (a loss reaches only what reads through them)."""
    held = [p for n, p in net.named_parameters() if n.startswith(prefixes) and p.requires_grad]
    for p in held:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p in held:
            p.requires_grad_(True)


def ef_at(bt, b, ticks):
    """The last EFF ticks of button bits before each tick (oldest first), as the actor feeds the policy."""
    bits = (bt["pad"][..., 1:] > 0).float().unfold(1, EFF, 1)
    return bits[b, (ticks - EFF).clamp(min=0)].transpose(-1, -2).flatten(-2)


def bridge_loss(net, th, h, bt, P, anchors=24, gen=None, roll=False):
    """Teach the bridge to read the latent rolled along the real pads as the brain's real state there: the state (over what a copy of the start would miss), what
    the policy would do in it and what the wonder-free critic would say of it (both through frozen heads, so only the bridge moves)."""
    B, L = bt["lit"].shape
    T, dev = L - P - 1, h.device
    if T <= DREAM:
        return h.sum() * 0, {}
    rows, at, same = dream_rows(bt, P, anchors, gen)
    b = torch.arange(B, device=dev)
    lit = bt["lit"]
    valid = same & lit.gather(1, rows)[..., None] & lit[b[:, None, None], at]
    pads = bt["pad"][b[:, None, None], rows[..., None] + torch.arange(DREAM, device=dev)]
    with torch.set_grad_enabled(roll and torch.is_grad_enabled()):
        s = rolled(net, h[b[:, None], rows].detach().flatten(0, 1), pads.flatten(0, 1)).view(B, -1, DREAM, ROLL).float()
    with torch.no_grad():
        h0, target = h[b[:, None], rows].detach().float(), h[b[:, None, None], at].detach().float()
        moved = (target - h0[:, :, None]).square().mean(-1)
        for k in range(DREAM):
            m = valid[..., k]
            if m.any():
                net.im.copy_err[k + 1] = moved[..., k][m].mean() if net.im.copy_err[k + 1] == 0 else net.im.copy_err[k + 1].lerp(moved[..., k][m].mean(), 0.01)
        ef, since = ef_at(bt, b[:, None, None], at), bt["since"][b[:, None, None], at]
        truth = probs(net.act(target, ef, since), net.floor)
        worth = net.im.vx(target).float().softmax(-1)
    with torch.autocast(dev.type, enabled=False):
        guess = net.im.lift(h0[:, :, None], s)
        err = (guess - target).square().mean(-1) / net.im.copy_err[1:].clamp(min=1e-6)
        with frozen(net, POLICY + ("im.vx.",)):
            kl = kl_full(truth, net.act(guess, ef, since), net.floor)
            ce = -(worth * net.im.vx(guess).float().log_softmax(-1)).sum(-1)
    loss = (err + kl + ce)[valid].mean() if valid.any() else h.sum() * 0
    with torch.no_grad():
        st = {"b_loss": float(loss), "b_pairs": int(valid.sum())}
        copy_kl = kl_full(truth, net.act(h0[:, :, None].expand_as(target), ef, since), net.floor)
        for k in (1, 4, 8, 16):
            m = valid[..., k - 1]
            if m.any():
                st[f"b_err{k}"] = float(err[..., k - 1][m].mean())
                st[f"b_kl{k}"], st[f"b_klcopy{k}"] = float(kl[..., k - 1][m].mean()), float(copy_kl[..., k - 1][m].mean())
    return loss, st


def act_loss(net, h, bt, P, anchors=24, others=7, gen=None, temp=1.0, ticks=(4, 8, 16)):
    """Make the rolled latent depend on the pads (a world model taught only along the policy's own pads can ignore them: the brain's state already predicts them).
    From each start, the real pads of the next ticks and `others` pad sequences of other starts in the batch are rolled from the same state; read through the bridge,
    the real pads must explain the brain's real later state best (a cross-entropy over the candidates, by distance over a copy's). Trains roll, roll_in and the bridge."""
    B, L = bt["lit"].shape
    T, dev = L - P - 1, h.device
    if T <= DREAM:
        return h.sum() * 0, {}
    rows, at, same = dream_rows(bt, P, anchors, gen)
    b = torch.arange(B, device=dev)
    pads = bt["pad"][b[:, None, None], rows[..., None] + torch.arange(DREAM, device=dev)].flatten(0, 1)
    N = len(pads)
    pick = (torch.arange(N, device=dev)[:, None] + torch.randint(1, max(N, 2), (N, others), device=dev, generator=gen)) % N
    cand = torch.cat([pads[:, None], pads[pick]], 1)
    h0 = h[b[:, None], rows].detach().flatten(0, 1).float()
    with torch.autocast(dev.type, enabled=False):
        s = torch.tanh(net.roll_in(h0))[:, None].expand(N, others + 1, -1).reshape(N * (others + 1), -1)
        loss, right, n = torch.zeros((), device=dev), 0.0, 0
        for i in range(DREAM):
            s = net.roll(pad32(cand[:, :, i].reshape(N * (others + 1), -1)).float(), s)
            if i + 1 in ticks:
                k = i + 1
                guess = net.im.lift(h0[:, None], s.view(N, others + 1, -1))
                target = h[b[:, None], at[..., i]].detach().flatten(0, 1).float()
                d2 = (guess - target[:, None]).square().mean(-1) / net.im.copy_err[k].clamp(min=1e-6)
                ok = same[..., i].flatten()
                if ok.any():
                    loss = loss + F.cross_entropy(-d2[ok] / temp, torch.zeros(int(ok.sum()), dtype=torch.long, device=dev))
                    right, n = right + float((d2[ok][:, 0] < d2[ok][:, 1:].min(-1).values).float().sum()), n + int(ok.sum())
    return loss / len(ticks), {"a_loss": float(loss) / len(ticks), "a_right": right / max(n, 1), "a_chance": 1.0 / (others + 1)}


def pay_targets(bt, P, q, rows):
    """What the pay head is taught at each horizon from a start tick, counted up to the death as outcomes() counts: ladder steps on, steps back, and the depth stride."""
    B, L = bt["lit"].shape
    dev = rows.device
    i = torch.arange(L, device=dev)
    ahead = F.pad(torch.where(bt["cut"], i, L).flip(1).cummin(1).values.flip(1)[:, 1:], (0, 1), value=L).gather(1, rows)[..., None]
    end = torch.minimum(rows[..., None] + torch.tensor(HORIZONS, device=dev), ahead)
    total = [F.pad(x.float().cumsum(1), (1, 0)) for x in (q["went"].clamp(min=0), (-q["went"]).clamp(min=0), q["gain"] if torch.is_tensor(q["gain"]) else torch.zeros_like(q["went"]))]
    lo, hi = (rows - P)[..., None].expand_as(end), (end - P).clamp(max=total[0].shape[1] - 1)
    b = torch.arange(B, device=dev)[:, None, None]
    return [t[b, hi] - t[b, lo] for t in total]


@torch.no_grad()
def branches(net, h0, a, prev, mu, sw, ef0, since0, gen, cells=NSTICK):
    """The first decisions imagined at each root: stick redraws (the applied cell, its neighbours, then cells drawn by the played odds without replacement), each
    button flipped, the hold, and one draw of the policy's own. Returns the first pads [N, NBR, 1+NB], whether each redraws, the branch kinds and the taped branch."""
    N, dev = len(h0), h0.device
    stick = a[:, 0].long()
    g = -torch.log(-torch.log(torch.rand(N, STICK, device=dev, generator=gen).clamp(1e-9, 1 - 1e-9)))
    score = mu[:, :STICK].float().clamp(min=1e-9).log() + g
    score.scatter_(1, stick[:, None], float("inf"))
    near = net.im.near[stick]
    score.scatter_(1, near.clamp(min=0), torch.where(near >= 0, torch.full_like(near, 1e9, dtype=score.dtype), score.gather(1, near.clamp(min=0))))
    score.scatter_(1, stick[:, None], float("inf"))
    picked = score.topk(cells, -1).indices
    nbr = cells + NB + 2
    first = a[:, None].expand(N, nbr, 1 + NB).clone()
    first[:, :cells, 0] = picked.to(first.dtype)
    for j in range(NB):
        first[:, cells + j, 1 + j] = 1 - (a[:, 1 + j] > 0).to(first.dtype)
    hold = cells + NB
    first[:, hold] = prev
    lg0 = net.act(h0, ef0, since0)
    ps, pb, pw = policy(lg0, net.floor)
    u_sw, u_b = torch.rand(N, device=dev, generator=gen), torch.rand(N, NB, device=dev, generator=gen)
    g0 = -torch.log(-torch.log(torch.rand(N, STICK, device=dev, generator=gen).clamp(1e-9, 1 - 1e-9)))
    own = torch.cat([(ps.clamp(min=1e-9).log() + g0).argmax(-1, keepdim=True), (u_b < pb).long()], -1).to(first.dtype)
    own_sw = u_sw < pw
    first[:, hold + 1] = torch.where(own_sw[:, None], own, prev)
    redraw = torch.ones(N, nbr, dtype=torch.bool, device=dev)
    redraw[:, hold], redraw[:, hold + 1] = False, own_sw
    kind = torch.tensor([0] * cells + [1] * NB + [2, 3], device=dev)
    taped = torch.where(sw.bool(), 0, hold)
    return first, redraw, kind, taped


@torch.no_grad()
def imagine(net, th, h0, ef0, since0, first, redraw, gen, prices, gamma=0.995, commit=0):
    """Roll every branch DREAM ticks: the first pad as chosen, then the policy reading each imagined state through the bridge and drawing as the actor does (switch
    or hold, ef and since kept), all branches of a root sharing their random numbers. Price the end: ladder steps and depth from the pay head, objective, progress,
    hurt and death from out, and the wonder-free critic on the lifted end state. With commit > 0 the first pad is held that many ticks before the policy takes over
    (a decision's effect is then large enough to compare). Returns the branch values [N, NBR] and the guess heads' disagreement there."""
    N, nb, dev = len(h0), first.shape[1], h0.device
    u_sw, u_b = torch.rand(N, DREAM, device=dev, generator=gen), torch.rand(N, DREAM, NB, device=dev, generator=gen)
    g = -torch.log(-torch.log(torch.rand(N, DREAM, STICK, device=dev, generator=gen).clamp(1e-9, 1 - 1e-9)))
    root = h0[:, None].expand(N, nb, -1)
    s = torch.tanh(net.roll_in(h0.to(net.roll_in.weight.dtype)))[:, None].expand(N, nb, -1).reshape(N * nb, -1)
    pad, since = first.reshape(N * nb, -1), torch.where(redraw, 1, (since0.long()[:, None] + 1).clamp(max=255)).reshape(-1)
    ef = torch.cat([ef0[:, None].expand(N, nb, -1).reshape(N * nb, -1)[:, NB:], (pad[:, 1:] > 0).float()], -1)
    s = net.roll(pad32(pad).to(s.dtype), s)
    for k in range(1, DREAM):
        hk = net.im.lift(root.reshape(N * nb, -1), s.float())
        p, bb, sw = policy(net.act(hk, ef, since.clamp(max=255)), net.floor)
        switch = (u_sw[:, k, None].expand(N, nb).reshape(-1) < sw) & (k >= commit)
        drawn = torch.cat([(p.clamp(min=1e-9).log() + g[:, k, None].expand(N, nb, STICK).reshape(N * nb, STICK)).argmax(-1, keepdim=True),
                           (u_b[:, k, None].expand(N, nb, NB).reshape(N * nb, NB) < bb).long()], -1).to(pad.dtype)
        pad = torch.where(switch[:, None], drawn, pad)
        since = torch.where(switch, 1, (since + 1).clamp(max=255))
        ef = torch.cat([ef[:, NB:], (pad[:, 1:] > 0).float()], -1)
        s = net.roll(pad32(pad).to(s.dtype), s)
    s = s.float()
    lr = net.im.pay(s).view(-1, len(HORIZONS), 3)[:, -1]
    on, back, depth = lr[:, 0].clamp(-10, 3).exp(), lr[:, 1].clamp(-10, 3).exp(), lr[:, 2] * net.im.pay_sd
    o = torch.sigmoid(net.out(s).float()[:, :len(OUTCOMES)])
    p = priced(prices)
    q = (p["place"] * (on - back) + p["depth"] * depth + p["objective"] * o[:, 0] + p["progress"] * o[:, 1] - p["hurt"] * o[:, 2] - p["death"] * o[:, 3]
         + gamma ** DREAM * (1 - o[:, 3]) * th.mean(net.im.vx(net.im.lift(root.reshape(N * nb, -1), s))))
    return q.view(N, nb), guessed(net, s).var(-2).mean(-1).view(N, nb)


@torch.no_grad()
def lean_targets(q, dis, first, kind, mu, a, taped, sw_forced, sigma, tilt, cells=NSTICK):
    """The lean the imagined branches give each part of the pad at a root, in the credit head's units, capped: stick cells by their completed value over the played
    average, buttons by the flip against the applied pad, the switch by redrawing against holding. A branch the guess heads are less sure of than the taped one is
    pulled toward the average (confidence completion); a flat dream gives no lean."""
    N, dev = len(q), q.device
    ref = dis.gather(1, taped[:, None])
    conf = (ref / dis.clamp(min=1e-9)).clamp(max=1.0).square()
    sc = first[:, :cells, 0].long()
    m = mu[:, :STICK].float().gather(1, sc)
    vbar = (m * q[:, :cells]).sum(-1) / m.sum(-1).clamp(min=1e-9)
    qc = conf * q + (1 - conf) * vbar[:, None]
    app = q[:, 0]
    qf = conf[:, cells:cells + NB] * q[:, cells:cells + NB] + (1 - conf[:, cells:cells + NB]) * app[:, None]
    w = torch.zeros(N, NA + 1, device=dev)
    w.scatter_(1, sc, (tilt * (qc[:, :cells] - vbar[:, None]) / sigma).clamp(-CAP, CAP))
    sign = 2 * (first[:, cells:cells + NB, 1:].diagonal(dim1=1, dim2=2) > 0).float() - 1
    w[:, STICK:NA] = (tilt * (qf - app[:, None]) * sign / sigma).clamp(-CAP, CAP)
    hold = cells + NB
    w[:, NA] = torch.where(sw_forced, 0.0, (tilt * (vbar - qc[:, hold]) / sigma).clamp(-CAP, CAP))
    st = {"im_q_spread": float(((q[:, :cells].max(-1).values - q[:, :cells].min(-1).values) / sigma).mean()), "im_alt_win": float((q[:, :cells].argmax(-1) != 0).float().mean()),
          "im_capped": float((w.abs() >= CAP - 1e-6).float().mean()), "im_conf": float(conf.mean())}
    return w, st


@torch.no_grad()
def reanalyse(net, th, h, bt, P, played, eligible, sigma, prices, tilt, gen, roots=64, cells=NSTICK, gamma=0.995, commit=0, shuffle=False):
    """Imagine at up to `roots` real decisions per window (eligible rows of the trained ticks): the branches, their values, and the lean each root's decision gets."""
    B, L = bt["lit"].shape
    T, dev = L - P - 1, h.device
    pick = torch.rand(B, T, device=dev, generator=gen).masked_fill(~eligible, -1.0)
    top = pick.topk(min(roots, T), -1)
    b_i, j_i = torch.nonzero(top.values >= 0, as_tuple=True)
    if not len(b_i):
        return None
    j = top.indices[b_i, j_i]
    t = P + j
    h0 = h[b_i, t].detach().float()
    a, prev, sw = bt["pad"][b_i, t], bt["pad"][b_i, t - 1], bt["fresh"][b_i, t]
    mu = played[b_i, j].float()
    ef0, since0 = ef_at(bt, b_i, t), bt["since"][b_i, t].long()
    with torch.autocast(dev.type, enabled=False):
        first, redraw, kind, taped = branches(net, h0, a, prev, mu, sw, ef0, since0, gen, cells)
        if shuffle:  # the control: every root imagines another root's first decisions (its slope must vanish)
            mix = torch.randperm(len(first), device=dev, generator=gen)
            first, redraw = first[mix], redraw[mix]
        q, dis = imagine(net, th, h0, ef0, since0, first, redraw, gen, prices, gamma, commit)
        w, st = lean_targets(q, dis, first, kind, mu, a, taped, forced(mu[:, NA]), sigma, tilt, cells)
        st["im_gap"] = float(((q[:, -1] - th.mean(net.im.vx(h0))) / sigma).mean())
        st["im_roots"] = len(b_i)
    sc = first[:, :cells, 0].long()
    top_mu = mu[:, :STICK].gather(1, sc.gather(1, q[:, :cells].argmax(-1, keepdim=True)))[:, 0]
    taped_mu = mu[:, :STICK].gather(1, a[:, :1].long())[:, 0]
    eval_low = (mu[:, :STICK].gather(1, sc) < 0.01).float().mean(-1)
    return {"b": b_i, "j": j, "w": w, "q": q, "stats": st, "top_mu": top_mu, "taped_mu": taped_mu, "eval_low": eval_low}


def trust_update(net, k, x, y, cluster, decay=0.97):
    """Fold one read of a held-out batch into the trust statistics of slope k (y, the realised wonder-free advantage, on x, what imagination says the taped decision
    was worth): EMA sums for the slope and a window-clustered standard error."""
    with torch.no_grad():
        st = net.im.stats[k]
        n, sx, sy, sxx, sxy = len(x), x.sum(), y.sum(), (x * x).sum(), (x * y).sum()
        new = torch.stack([torch.tensor(float(n), device=x.device), sx, sy, sxx, sxy])
        st[:5] = st[:5] * decay + new
        mx, my = st[1] / st[0].clamp(min=1), st[2] / st[0].clamp(min=1)
        varx = st[3] - st[0] * mx * mx
        slope = (st[4] - st[0] * mx * my) / varx.clamp(min=1e-9)
        e = (y - my) - slope * (x - mx)
        meat = torch.zeros((), device=x.device)
        for c in torch.unique(cluster):
            meat = meat + ((x[cluster == c] - mx) * e[cluster == c]).sum().square()
        st[5] = st[5] * decay ** 2 + meat
        st[6] = slope
        st[7] = st[5].sqrt() / varx.clamp(min=1e-9)
        st[8] = varx


def trust_beta(net):
    """How far imagination may lean the policy: the smaller of the two slopes' lower bounds (slope - 2 SE), between 0 and 1."""
    with torch.no_grad():
        lo = net.im.stats[:, 6] - 2 * net.im.stats[:, 7]
        net.im.beta.copy_(lo.min().clamp(0.0, 1.0) if bool((net.im.stats[:, 0] > 50).all()) else torch.zeros((), device=lo.device))
    return float(net.im.beta)


@torch.no_grad()
def plan(net, h):
    n = h.shape[0]
    s = torch.tanh(net.roll_in(h))[:, None].expand(-1, STICK, -1).reshape(n * STICK, -1)
    pad = F.one_hot(torch.arange(STICK, device=h.device), NA).to(s.dtype).repeat(n, 1)
    for _ in range(max(HORIZONS)):
        s = net.roll(pad, s)
    paid = net.gain(s).float()[:, -1].view(n, STICK)
    return paid - paid.mean(1, keepdim=True)


def where_loss(net, lb):
    y = net.where(lb["tok"])
    loss = F.cross_entropy(y, lb["at"])
    with torch.no_grad():
        return loss, {"w_loss": float(loss), "w_right": float((y.argmax(-1) == lb["at"]).float().mean()), "w_n": len(lb["at"])}


def depth_loss(net, bt):
    lit, cut, before = bt["lit"], bt["cut"], seams(bt)
    B, L = lit.shape
    y = net.depth(bt["tok"], lit)
    with torch.no_grad():
        come, go, stayed = net.depth.read(y)
        i = torch.arange(L, device=y.device)
        whole = lit & (before == F.pad(before, (SPAN - 1, 0), value=-1)[:, :L])
        hops, into, known = scenes(lit, bt["first"], bt["age"], cut)
        timed = whole & known
        arrived = whole & (bt["ev"][..., 0] > 0)
        if (whole & stayed).any():
            edge = torch.quantile(come[whole & stayed], FAR)
            net.depth.far.copy_(edge if net.depth.seen == 0 else net.depth.far.lerp(edge, 0.0005))
            net.depth.seen += 1
            if net.depth.seen > SETTLE:
                arrived = arrived | (whole & stayed & (come >= HOP * (torch.maximum(edge, net.depth.far) / HOP).round()))
        soon = F.pad(torch.where(arrived, i, 2 * L).flip(1).cummin(1).values.flip(1)[:, 1:], (0, 1), value=2 * L) - i
        back = F.pad(torch.where(whole, i, L).flip(1).cummin(1).values.flip(1)[:, 2:], (0, 2), value=L)
        lost = whole & F.pad(cut[:, 1:], (0, 1)) & ~arrived & (back < L)
        reach, fade = torch.sigmoid(y[..., 2]), lambda ticks: torch.exp(-ticks / LEAD)
        redo = fade(back - i) * reach.gather(1, back.clamp(max=L - 1))
    u = (torch.stack([hops.float(), torch.log1p(into / 10)], -1) - y[..., :2])[timed]
    l_come = torch.maximum(EARLY * u, (EARLY - 1) * u).sum(-1).mean() if len(u) else y.sum() * 0
    l_go = sum(F.binary_cross_entropy_with_logits(y[..., 2][m], v[m]) for m, v in ((arrived, torch.ones_like(go)), (lost, redo)) if m.any())
    way, n = 0.0, 0
    for k in LAGS:
        if k >= L:
            break
        hit = soon[:, :-k] <= k
        target = torch.where(hit, fade(soon[:, :-k]), fade(torch.tensor(float(k))) * reach[:, k:])
        m = whole[:, :-k] & (before[:, :-k] == before[:, k:]) & (hit | whole[:, k:]) & ~arrived[:, :-k]
        way, n = way + F.binary_cross_entropy_with_logits(y[:, :-k, 2][m], target[m], reduction="sum"), n + int(m.sum())
    loss = l_come + l_go + way / max(n, 1)
    with torch.no_grad():
        st = {"d_loss": float(loss), "d_early": float(l_come), "d_way": float(way) / max(n, 1), "d_pairs": n, "d_come": float(come[whole].mean()) if whole.any() else 0.0,
              "d_go": float(go[whole].mean()) if whole.any() else 0.0, "d_far": float(net.depth.far), "d_arrived": float(arrived.float().mean()), "d_timed": float(timed.float().mean())}
    return loss, (y.detach(), whole, before, eased(-go, whole)), st


@torch.no_grad()
def depths(net, bt):
    before = seams(bt)
    y = net.depth(bt["tok"], bt["lit"])
    whole = bt["lit"] & (before == F.pad(before, (SPAN - 1, 0), value=-1)[:, :before.shape[1]])
    return y, whole, before, eased(-net.depth.read(y)[1], whole)


def strides(depth):
    _, whole, before, high = depth
    last = torch.where(whole, torch.arange(high.shape[1], device=high.device), -1).cummax(1).values
    held = high.gather(1, last.clamp(min=0))
    known = (last >= 0) & (before.gather(1, last.clamp(min=0)) == before)
    return (held[:, 1:] - held[:, :-1]) * (known[:, 1:] & known[:, :-1])


class Tape:
    def __init__(self, path, n=0, cap=0, create=False, meta=None):
        self.path = str(path)
        if create:
            self.n, self.c, self.meta = n, cap, dict(meta or {}) | {"id": os.urandom(16).hex(), "one": 2}
            os.makedirs(self.path, exist_ok=True)
        else:
            m = json.load(open(os.path.join(self.path, "meta.json")))
            self.n, self.c, self.meta = m["n"], m["cap"], m.get("meta", {})
        self.native = self.meta.get("one") == 2
        if not create and not self.native and not self.meta.get("record_high_objectives"):
            raise ValueError(f"{self.path}: objective marks of this old tape need a review this code no longer does")
        for k, (shape, dt) in FIELDS.items():
            f = os.path.join(self.path, k + ".npy")
            if create or os.path.exists(f):
                setattr(self, k, np.lib.format.open_memmap(f, mode="w+" if create else "r", dtype=dt, shape=(self.c, self.n) + shape if create else None))
            elif k == "tok":
                raise ValueError(f"{self.path}: a tape without frame tokens cannot be replayed")
            elif k == "ev" and not self.native:
                self.ev = None
                self.old = [np.load(os.path.join(self.path, name), mmap_mode="r") if os.path.exists(os.path.join(self.path, name)) else None for name in ("won.npy", "screen.npy")]
            else:
                setattr(self, k, np.broadcast_to(np.array(np.nan if k == "mu" else 0, dtype=dt), (self.c, self.n) + shape))
        self.head = np.lib.format.open_memmap(os.path.join(self.path, "head.npy"), mode="w+" if create else "r", dtype=np.int64, shape=(1 + n,) if create else None)
        self.fd = None
        if create:
            self.ok[:] = False
            self.write_meta()

    def write_meta(self):
        tmp = os.path.join(self.path, "meta.tmp")
        with open(tmp, "w") as f:
            json.dump({"n": self.n, "cap": self.c, "meta": self.meta}, f)
        os.replace(tmp, os.path.join(self.path, "meta.json"))

    @property
    def t(self):
        return int(self.head[0])

    @property
    def oldest(self):
        return max(0, self.t - self.c + 1)

    @property
    def key(self):
        return self.meta.get("id", os.path.realpath(self.path))

    def ready(self):
        return np.minimum(self.t, self.head[1:]) if len(self.head) > 1 else np.full(self.n, self.t, np.int64)

    def live(self, t):
        return self.oldest <= t <= self.t

    def age(self, t, body):
        rows = np.arange(self.oldest, t)
        born = np.flatnonzero(np.asarray(self.first[rows % self.c, body]))
        if not len(born) or np.asarray(self.cut[rows[born[-1]:] % self.c, body]).any():
            return np.full(3, -1, np.int64)
        lit = np.asarray(self.lit[rows[born[-1]:] % self.c, body])
        dark = np.cumsum(~lit)
        run = dark - np.maximum.accumulate(np.where(lit, dark, 0))
        change = np.flatnonzero(lit & (np.r_[0, run[:-1]] >= DARK))
        return np.array([len(change), len(lit) - 1 - (change[-1] if len(change) else 0), run[-1]], np.int64)

    def read(self, key, rows, body):
        if key == "ev" and self.ev is None:
            won, screen = self.old
            out = np.zeros((len(rows), len(EVENTS)), np.float16)
            if won is not None:
                out[:, 0] = won[rows, body] != 0
            if screen is not None:
                out[:, 1:] = screen[rows, body, 4:6]
            return out
        return getattr(self, key)[rows, body]

    def frames(self, rows, body):
        if self.fd is None:
            self.fd = os.open(os.path.join(self.path, "tok.npy"), os.O_RDONLY)
        shape = FIELDS["tok"][0]
        size = int(np.prod(shape))
        out = np.empty((len(rows), size), np.int8)
        for i, r in enumerate(rows):
            if os.preadv(self.fd, [out[i]], self.tok.offset + (int(r) * self.n + body) * size) != size:
                raise OSError(f"{self.path}: short read of row {r}")
        return out.reshape(len(rows), *shape)

    def open(self, t):
        k = t % self.c
        self.ev[k], self.cut[k], self.ok[k] = 0, False, True

    def pay(self, t, i, channel, amount=1.0):
        if self.live(t):
            self.ev[t % self.c, i, channel] += amount
            return True
        return False

    def end(self, a, t, i):
        if not self.live(a):
            return False
        self.cut[a % self.c, i] = True
        if t > a:
            rows = np.arange(a + 1, t) % self.c
            self.ok[rows[self.lid[rows, i] == self.lid[a % self.c, i]], i] = False
        return True

    def fill(self, t, tok, pad, mu, m, sc, first, lit, fresh, lid, since, received, settled=None, went=0.0, rung=0):
        k = t % self.c
        self.went[k], self.rung[k] = went, rung
        self.ok[k] &= received
        self.tok[k], self.pad[k], self.mu[k], self.m[k], self.sc[k], self.first[k], self.lit[k], self.fresh[k], self.lid[k], self.since[k] = tok, pad, mu, m, sc, first, lit, fresh, lid, since
        self.head[1:] = t + 1 if settled is None else settled
        self.head[0] = t + 1


def left_pad(win, L):
    n = L - len(win["lit"])
    if n <= 0:
        return win
    out = {"pg": win["pg"], "m0": np.zeros_like(win["m0"]), "age": np.full(3, -1, np.int64)}
    for k, v in win.items():
        if k in out:
            continue
        fill = np.repeat(v[:1], n, 0)
        if k in ("lit", "ok", "fresh", "first", "went", "rung"):
            fill[:] = 0
        elif k == "cut":
            fill[:] = True
        elif k == "lid":
            fill[:] = -1
        elif k == "pad":
            fill[:] = 0
            fill[:, 0] = STILL
        out[k] = np.concatenate([fill, v])
    return out


def pick_windows(tapes, rng, B, T, P, held=None, holdout=HOLDOUT):
    """Windows drawn by playable length; held=False leaves out the held-out bodies (body % holdout == holdout - 1), held=True draws only them."""
    spans = []
    for tp in tapes:
        lo, hi = tp.oldest + P + MARGIN, tp.ready() - T - 1
        width = np.maximum(hi - lo, 0)
        if held is not None and holdout:
            width = np.where(((np.arange(tp.n) % holdout) == holdout - 1) == held, width, 0)
        spans.append((lo, hi, width))
    w = np.array([s[2].sum() for s in spans], np.float64)
    if w.sum() <= 0:
        return None
    picks = []
    for j in rng.choice(len(tapes), size=B, p=w / w.sum()):
        tp, (lo, hi, width) = tapes[j], spans[j]
        b = int(rng.choice(tp.n, p=width / width.sum()))
        picks.append((tp, b, int(rng.integers(lo, hi[b]))))
    return picks


def read_window(tp, b, s, T, P):
    rows = np.arange(s - P, s + T + 1) % tp.c
    return {k: np.asarray(tp.read(k, rows, b)) for k in FIELDS if k not in ("m", "tok")} | {"tok": tp.frames(rows, b), "m0": np.asarray(tp.m[rows[1], b]), "pg": tp.native,
                                                                                            "age": tp.age(s - P, b)}


def stack_windows(wins):
    return {k: np.stack([w[k] for w in wins]) for k in wins[0]}


class Kept:
    def __init__(self, path, sure=False):
        self.dir, self.sure = Path(path), sure
        self.dir.mkdir(parents=True, exist_ok=True)
        self.files = sorted(self.dir.glob("*.npz"))

    def ready(self):
        return [f for f in self.files if not self.sure or f.with_suffix(".ok").exists()]

    def __len__(self):
        return len(self.ready())

    def offer(self, tp, body, at, span):
        name = self.dir / f"{tp.key}-{body}-{at}.npz"
        lo = max(tp.oldest + MARGIN, at - span)
        if name.exists() or at >= tp.ready()[body] or at - lo < 2:
            return False
        rows = np.arange(lo, at + 1) % tp.c
        clip = {k: np.asarray(tp.read(k, rows, body)) for k in FIELDS}
        if not tp.live(lo):
            return False
        tmp = name.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, pg=tp.native, **clip)
        tmp.replace(name)
        self.files.append(name)
        return True

    def window(self, rng, T, P, files=None):
        files = self.ready() if files is None else files
        with np.load(files[rng.integers(len(files))]) as z:
            clip = {k: z[k] if k in z.files else np.zeros((len(z["lit"]),) + FIELDS[k][0], FIELDS[k][1]) for k in FIELDS}
            pg = bool(z["pg"])
        clip["mu"] = wide_mu(clip["mu"])
        n, L = len(clip["lit"]), P + T + 1
        end = n if n <= L or rng.random() < 0.5 else int(rng.integers(L, n + 1))
        lo = max(0, end - L)
        return left_pad({k: v[lo:end] for k, v in clip.items() if k != "m"} | {"m0": clip["m"][min(lo + 1, n - 1)], "pg": pg, "age": np.full(3, -1, np.int64)}, L)


class Places:
    """The frames the teacher placed on the goal's ladder. A batch draws evenly over the places, and within a choice stage and the place before it evenly over
    frames of a screen just shown (the choice screen: a look of its own that ordinary play would swamp, once it has NAMED frames) and the rest. The store is read again whenever the goal
    or its ladder changes; a frame numbered on another ladder (its "ladder" stamp) is not read."""

    def __init__(self, path):
        self.dir, self.known, self.goal, self.tok, self.at, self.shown, self.files = Path(path), set(), None, [], [], [], np.zeros(PLACES, np.int64)
        self.choices = set()

    def __len__(self):
        return sum(map(len, self.at))

    def scan(self):
        aim = self.dir / "goal.json"
        g = json.load(open(aim)) if aim.exists() else None
        goal = (g["star"], tuple(p["name"] for p in g.get("know", {}).get("places", []))) if g else None
        self.choices = {k for k, p in enumerate(g.get("know", {}).get("places", []) if g else [], 1) if p.get("others")}
        if goal != self.goal:
            self.goal, self.known, self.tok, self.at, self.shown, self.files = goal, set(), [], [], [], np.zeros(PLACES, np.int64)
        for f in sorted(self.dir.glob("*.npz")):
            if f.name not in self.known and not f.name.endswith(".tmp.npz"):
                self.known.add(f.name)
                with np.load(f) as z:
                    on = "ladder" not in z.files or goal is None or str(z["ladder"]) == json.dumps(list(goal[1]))
                    if (goal is None or str(z["goal"]) == goal[0]) and on and 0 <= int(z["at"]) < PLACES:
                        self.tok.append(np.asarray(z["tok"]))
                        self.at.append(np.full(len(z["tok"]), int(z["at"]), np.int64))
                        self.shown.append(np.full(len(z["tok"]), "kind" in z.files and str(z["kind"]) == "screen"))
                        self.files[int(z["at"])] += 1

    def batch(self, rng, n):
        if not self.at:
            return None
        at, shown = np.concatenate(self.at), np.concatenate(self.shown)
        tok = np.concatenate(self.tok) if len(self.tok) > 1 else self.tok[0]
        self.tok, self.at, self.shown = [tok], [at], [shown]
        kinds = [k for k in np.unique(at) if self.files[k] >= NAMED]
        if not kinds:
            return None
        pick = []
        for k in kinds:
            rest, scr = np.flatnonzero((at == k) & ~shown), np.flatnonzero((at == k) & shown)
            looks = [rest, scr] if (k in self.choices or k + 1 in self.choices) and len(scr) >= NAMED and len(rest) else [np.flatnonzero(at == k)]
            pick += [rng.choice(g, size=(n // len(kinds) + 1) // len(looks) + 1) for g in looks]
        pick = rng.permutation(np.concatenate(pick))[:n]
        return {"tok": tok[pick], "at": at[pick]}


@torch.no_grad()
def vtrace(v, r, disc, rho, lam=0.95, rho_bar=1.0, c_bar=1.0):
    rc, cc = rho.clamp(max=rho_bar), lam * rho.clamp(max=c_bar)
    delta = rc * (r + disc * v[:, 1:] - v[:, :-1])
    vs = v[:, :-1] + discounted_sum(delta, disc * cc)
    return vs, r + disc * torch.cat([vs[:, 1:], v[:, -1:]], 1) - v[:, :-1]


def rewards(ev, cut, prices):
    w = torch.tensor([prices["objective"], prices["progress"], -prices["hurt"]], device=ev.device)
    return ev.float() @ w - prices["death"] * cut.float()


def priced(prices):
    return {"depth": 0.0, "place": 0.0, "wonder": 0.0} | prices


def returns(rew, cut, lid, gamma, ok=None):
    R, acc = np.zeros(len(rew), np.float32), 0.0
    for t in range(len(rew) - 1, -1, -1):
        if t == len(rew) - 1 or cut[t] or lid[t + 1] != lid[t] or (ok is not None and not ok[t]):
            acc = 0.0
        else:
            acc = rew[t + 1] + gamma * acc
        R[t] = acc
    return R


def parts(net, th, bt, h, P, prices, gamma, depth=None, track=True):
    pad, lid, cut = bt["pad"], bt["lid"], bt["cut"]
    T = pad.shape[1] - P - 1
    now, nxt = slice(P, P + T), slice(P + 1, P + T + 1)
    ef = (pad[..., 1:] > 0).float().unfold(1, EFF, 1)[:, P - EFF:P - EFF + T].transpose(-1, -2).flatten(-2)
    sw = bt["fresh"][:, now]
    given = forced(bt["mu"][:, now, NA].float())
    with torch.autocast(h.device.type, enabled=False):
        h = h.float()
        still = h.detach()
        vlg, worth = net.v(still[:, P:]), net.u(still[:, now])
        lg, held = (torch.cat((x[..., :NA], torch.where(given, torch.where(sw, 10.0, -10.0), x[..., NA])[..., None]), -1)
                    for x in (net.act(still[:, now], ef, bt["since"][:, now]), net.act(h[:, now], ef, bt["since"][:, now])))
    same = lid[:, nxt] == lid[:, now]
    continuing = same & ~cut[:, nxt]
    gain = strides(depth)[:, now] if depth is not None else 0.0
    went, awe = bt["went"][:, nxt].float() * same, torch.zeros_like(same, dtype=torch.float32)
    if priced(prices)["wonder"] > 0 and depth is not None:
        with torch.no_grad():
            unsure, whole = wonders(net, still, pad, P, T)
            deep = depth[1][:, now] & (net.depth.read(depth[0])[0][:, now] >= HOP * (net.depth.far / HOP).round()) & bt["lit"][:, now] & whole & same
            if deep.any() and track:
                net.guess_mean.copy_(unsure[deep].mean() if net.guess_mean == 0 else net.guess_mean.lerp(unsure[deep].mean(), 0.01))
            awe = (unsure / net.guess_mean.clamp(min=1e-9)).clamp(max=5.0) * deep
    r = (rewards(bt["ev"][:, nxt], cut[:, nxt], prices) + priced(prices)["place"] * went) * same + priced(prices)["depth"] * gain + priced(prices)["wonder"] * awe
    return dict(lg=lg, held=held, vlg=vlg, v=th.mean(vlg), u=worth, a=pad[:, now], sw=sw, lp=logp(lg, pad[:, now], sw, net.floor), f=bt["lit"][:, now],
                valid=bt["ok"][:, now] & ~cut[:, now] & same, r=r, rx=r - priced(prices)["wonder"] * awe, disc=gamma * continuing.float(), gain=gain, went=went, awe=awe)


@torch.no_grad()
def own_policy(net, bt, P):
    T = bt["pad"].shape[1] - P - 1
    ef = (bt["pad"][..., 1:] > 0).float().unfold(1, EFF, 1)[:, P - EFF:P - EFF + T].transpose(-1, -2).flatten(-2)
    h = unroll(net, bt)[:, P:P + T].float()
    with torch.autocast(h.device.type, enabled=False):
        return probs(net.act(h, ef, bt["since"][:, P:P + T]), net.floor)


def rl_loss(net, th, bt, h, P, prices, gamma=0.995, lam=0.95, ent_w=3e-3, kl_w=1.0, adv_sd=1.0, depth=None, tilt=10.0, q=None, w_im=0.0, budget=2.0, roots=0, gen=None,
            keep=False, cells=NSTICK, commit=0, shuffle=False):
    """The policy, critic and credit losses on a replayed window. With roots > 0 the learner also imagines at that many real decisions per window (reanalyse), fits
    the imagined-credit head ux to their leans, and adds w_im * beta * budget * tanh(tilt * ux / budget) to the anchor's lean at every trained row; the wonder-free
    critic vx is always fitted on the real rows. keep=True also returns what the trust read needs."""
    q = q if q is not None else parts(net, th, bt, h, P, prices, gamma, depth)
    T = q["lp"].shape[1]
    mu = bt["mu"][:, P:P + T].float()
    lmu = logp_probs(mu, q["a"], q["sw"])
    logged = torch.isfinite(mu).all(-1) & (mu[..., :STICK].sum(-1) > 0) & lmu.isfinite() & q["lp"].isfinite()
    valid = q["valid"] & logged
    rho = torch.where(logged, (q["lp"].detach() - lmu).clamp(max=20).exp(), 0.0)
    vm, dm = valid.float(), (valid & q["f"]).float()
    nv, nd = vm.sum().clamp(min=1.0), dm.sum().clamp(min=1.0)
    vs, adv = vtrace(q["v"].detach(), q["r"], q["disc"], rho * valid, lam)
    l_v = (th.loss(q["vlg"][:, :-1], vs) * vm).sum() / nv
    paid = [p for p in prices.values() if p > 0]
    credit = adv / max(adv_sd, 0.05 * min(paid)) if paid else torch.zeros_like(adv)
    played = torch.where(logged[..., None], mu, probs(q["held"], net.floor).detach())
    drew = q["sw"].float()
    drawn = torch.cat([F.one_hot(q["a"][..., 0].long(), STICK).float(), (q["a"][..., 1:1 + NB] > 0).float()], -1)
    score = torch.cat([(drawn - played[..., :NA]) * drew[..., None], torch.where(forced(played[..., NA]), 0.0, drew - played[..., NA])[..., None]], -1)
    own = dm * bt["pg"][:, None]
    l_u = (((q["u"] * score).sum(-1) - credit).square() * own).sum() / own.sum().clamp(min=1.0)
    lean = tilt * q["u"].detach() * bt["pg"][:, None, None] if paid else torch.zeros_like(q["u"])
    with torch.autocast(h.device.type, enabled=False):
        xlg = net.im.vx(h.float().detach()[:, P:])
    vs_x, adv_x = vtrace(th.mean(xlg).detach(), q["rx"], q["disc"], rho * valid, lam)
    l_vx = (th.loss(xlg[:, :-1], vs_x) * vm).sum() / nv
    l_ux, im_st, aux = h.sum() * 0, {}, None
    if roots > 0 and paid:
        sigma = max(adv_sd, 0.05 * min(paid))
        eligible = (own > 0) & logged & ~forced(played[..., NA].float())
        im = reanalyse(net, th, h, bt, P, played, eligible, sigma, prices, tilt, gen, roots, cells, gamma, commit, shuffle)
        if im is not None:
            with torch.autocast(h.device.type, enabled=False):
                ux = net.im.ux(h.float().detach()[:, P:P + T])
            ux_r = ux[im["b"], im["j"]]
            m = torch.ones_like(im["w"])
            m[:, NA] = (~forced(played[im["b"], im["j"], NA].float())).float()
            l_ux = (m * (ux_r - im["w"] / tilt).square()).sum() / m.sum().clamp(min=1.0)
            beta = float(net.im.beta)
            push = w_im * beta * budget * torch.tanh(tilt * ux.detach() / budget) * bt["pg"][:, None, None]
            lean = lean + push
            im_st = im["stats"] | {"ux_loss": float(l_ux), "im_beta": beta, "im_lean_abs": float((push.abs().mean(-1) * dm).sum() / nd),
                                   "im_ux_abs": float(ux.detach().abs().mean())}
            if keep:
                score_r = score[im["b"], im["j"]]
                aux = {"x1": ((im["w"] / tilt) * score_r).sum(-1), "x2": (ux_r.detach() * score_r).sum(-1), "y": (adv_x[im["b"], im["j"]] / sigma).clamp(-3, 3),
                       "cluster": im["b"], "top_mu": im["top_mu"], "taped_mu": im["taped_mu"], "eval_low": im["eval_low"],
                       "x_u": (q["u"][im["b"], im["j"]].detach() * score_r).sum(-1)}
    kl = kl_probs(tilted(played, lean), q["held"], net.floor)
    ent = entropy(q["lg"], net.floor)
    l_ent, l_kl = -(ent * dm).sum() / nd, (kl * dm).sum() / nd
    loss = l_v + l_u + ent_w * l_ent + kl_w * l_kl + l_vx + l_ux
    with torch.no_grad():
        ps = policy(q["lg"], net.floor)[0]
        st = {"v_loss": float(l_v), "u_loss": float(l_u), "u_abs": float((q["u"].abs().mean(-1) * dm).sum() / nd), "ent": float(-l_ent), "kl": float(l_kl),
              "kl_played": float((kl_probs(played, q["held"], net.floor) * dm).sum() / nd), "rho_mean": float((rho * dm).sum() / nd), "v_mean": float((q["v"][:, :-1] * vm).sum() / nv),
              "vs_max": float(vs.max()), "r_sum": float((q["r"] * vm).sum()), "p_still": float((ps[..., STILL] * dm).sum() / nd), "decisions": float(dm.sum()),
              "adv_sd_batch": float(adv[dm > 0].std()) if int(dm.sum()) > 1 else 0.0, "vx_loss": float(l_vx)} | im_st
        if depth is not None:
            st["gain"] = float((q["gain"] * vm).sum() / nv) * UNIT
            st["went"] = float((q["went"] * vm).sum() / nv) * 600
            st["went_abs"] = float((q["went"].abs() * vm).sum() / nv) * 600
            st["awe"] = float((q["awe"] * vm).sum() / nv)
    return (loss, st, aux) if keep else (loss, st)
