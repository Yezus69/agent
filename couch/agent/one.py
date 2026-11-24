import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID, K = (15, 20), 64
STICK, NB = 25, 9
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
LOOK = (16, 32, 64)
STRETCH = 61
EVENTS = ("objective", "progress", "hurt")
OUTCOMES = EVENTS + ("death",)
LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
SPAN = 27
UNIT = 100.0
FAR, HOP, AWAY, LEAD, SETTLE, EARLY, DARK, EASE, STAY = 0.95, 60.0, 100.0, 2000.0, 1000, 0.05, 3, 8, 3.0
MARGIN = 64
PLACES, HELD = 32, 20
GIST, RECALL = (3, 4), 640
GUESS, VIEW = 6, 48
SIZES = {"S": dict(d=384, layers=6, heads=6), "M": dict(d=768, layers=12, heads=12), "L": dict(d=1024, layers=16, heads=16)}
EYES = ("enc.",)
BRAIN = ("inp_a", "inp_s", "inp_f", "blocks.", "norm.", "mem.", "mem_out.")
WORLD = ("roll", "dec.", "hind.", "out.", "gain", "new.", "apart", "guess")
POLICY = ("pi.", "eff.", "fast_", "sw.", "hold_b")
CRITIC = ("v.",)
CREDIT = ("u.",)
DEPTH = ("depth.", "way", "place")
PARTS = {"eyes": EYES, "brain": BRAIN, "world": WORLD, "policy": POLICY, "critic": CRITIC, "credit": CREDIT, "depth": DEPTH}
FIELDS = {"tok": ((*GRID, K), np.int8), "pad": ((1 + NB,), np.uint8), "mu": ((NA + 1,), np.float16), "m": ((NMEM,), np.float16), "sc": ((NSC,), np.float16),
          "ev": ((len(EVENTS),), np.float16), "since": ((), np.uint8), "lid": ((), np.int32), "first": ((), np.bool_), "lit": ((), np.bool_), "fresh": ((), np.bool_),
          "cut": ((), np.bool_), "ok": ((), np.bool_), "far": ((), np.float16)}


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


def eased(high, whole):
    total, n = (F.pad((x * whole).cumsum(1), (EASE, 0)) for x in (high, torch.ones_like(high)))
    return (total[:, EASE:] - total[:, :-EASE]) / (n[:, EASE:] - n[:, :-EASE]).clamp(min=1)


def paces(read, lit, whole):
    run = F.pad(lit.long().cumsum(1), (SPAN, 0))
    clear = whole & (run[:, SPAN:] - run[:, :-SPAN] == SPAN)
    level = eased(read, clear)
    return (level[:, 1:] - level[:, :-1]) * (clear[:, 1:] & clear[:, :-1])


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
        self.out, self.depth = nn.Linear(ROLL, len(OUTCOMES) + 3), Depth()
        self.gain, self.new = nn.Linear(ROLL, len(HORIZONS)), nn.Linear(ROLL, len(LOOK))
        self.register_buffer("gain_sd", torch.ones(()))
        self.register_buffer("apart", torch.zeros(()))
        self.guess = nn.ModuleList(nn.Sequential(nn.Linear(ROLL, 128), nn.GELU(), nn.Linear(128, VIEW)) for _ in range(GUESS))
        self.register_buffer("guess_view", torch.randn(d, VIEW, generator=torch.Generator().manual_seed(7)) / d ** 0.5)
        self.register_buffer("guess_scale", torch.zeros(()))
        self.register_buffer("guess_mean", torch.zeros(()))
        self.register_buffer("way", torch.zeros(d))
        self.register_buffer("place", torch.cat([torch.zeros(PLACES, d), torch.full((PLACES, 1), -1e4)], 1))
        self.place[0, -1] = 0.0
        nn.init.zeros_(self.sw.weight)
        nn.init.constant_(self.sw.bias, SW0)
        for m in (self.mem_out, self.eff, self.v[-1], self.u[-1], self.hind[-1], self.out, self.gain, self.new):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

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


@torch.no_grad()
def placed(net, h):
    return (h @ net.place[:, :-1].T + net.place[:, -1]).argmax(-1)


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


def load_net(path, dev):
    s = torch.load(path, map_location="cpu", weights_only=False)
    cfg = s["cfg"]
    state = s["net"] if cfg.get("one") == 2 else adopt(s["net"], cfg)
    wide = "out.weight" in state and len(state["out.weight"]) == len(OUTCOMES) + 4
    if wide:
        keep = [i for i in range(len(OUTCOMES) + 4) if i != len(OUTCOMES)]
        state = state | {"out.weight": state["out.weight"][keep], "out.bias": state["out.bias"][keep]}
    net = Net(cfg["size"], cfg["ctx"], cfg.get("button_floor", 0.01))
    fresh = sorted(k for k in net.state_dict() if k not in state) + ["out (one output dropped)"] * wide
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
    out, far = [], []
    for i in range(pads.shape[1]):
        s = net.roll(pad32(pads[:, i]).to(s.dtype), s)
        if i + 1 in HORIZONS:
            out.append(s)
        if i + 1 in LOOK:
            far.append(s)
    return start, torch.stack(out, 1), torch.stack(far, 1)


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


def gist(x):
    return F.adaptive_avg_pool2d(tok(x).permute(0, 3, 1, 2), GIST).flatten(1)


def novelty(nearest, apart):
    return ((nearest - apart / 4) / (5 * apart / 12).clamp(min=1e-6)).clamp(0.0, 1.0)


class Seen:
    def __init__(self, n, dev):
        self.g = torch.zeros(n, RECALL, GIST[0] * GIST[1] * K, device=dev)
        self.at = torch.full((n, RECALL), -10 ** 9, device=dev, dtype=torch.long)
        self.t = 0

    @torch.no_grad()
    def new(self, x, lit, fresh, apart):
        g = gist(x)
        self.at[fresh] = -10 ** 9
        old = (self.at > self.t - RECALL) & (self.at <= self.t - max(HORIZONS))
        nearest = torch.cdist(g[:, None], self.g).squeeze(1).masked_fill(~old, float("inf")).min(1).values
        slot = self.t % RECALL
        self.g[:, slot], self.at[:, slot] = g, torch.where(lit, self.t, -10 ** 9)
        self.t += 1
        return torch.where(lit & old.any(1), novelty(nearest, apart), 1.0) if apart > 0 else torch.zeros(len(g), device=g.device)


@torch.no_grad()
def unseen(net, bt, rows):
    lit, before = bt["lit"], seams(bt)
    B, L = lit.shape
    with torch.autocast(lit.device.type, enabled=False):
        g = torch.stack([gist(x) for x in bt["tok"]])
        far = torch.cdist(g, g)
        if B > 1:
            a, near = g[:, ::16], lit[:, ::16]
            d = torch.cdist(a, a.roll(1, 0))[near[:, :, None] & near.roll(1, 0)[:, None, :]]
            if len(d) > 8:
                net.apart.copy_(d.median() if net.apart == 0 else net.apart.lerp(d.median(), 0.01))
    i = torch.arange(L, device=rows.device)
    seen = (i <= rows[..., None]) & lit[:, None, :] & (before[:, None, :] == before.gather(1, rows)[..., None])
    at = (rows[..., None] + torch.tensor(LOOK, device=rows.device)).clamp(max=L - 1)
    nearest = far[torch.arange(B, device=rows.device)[:, None, None], at].masked_fill(~seen[:, :, None, :], float("inf")).min(-1).values
    return novelty(nearest, net.apart)


def forecast_loss(net, h, bt, P, anchors=48, gen=None, shuffle=False, views=None, depth=None):
    B, L = bt["lit"].shape
    T, dev, H = L - P - 1, h.device, max(LOOK)
    rows = P + torch.stack([torch.randperm(T, device=dev, generator=gen)[:anchors] for _ in range(B)])
    at, valid = forecast_pairs(bt, P, rows)
    b = torch.arange(B, device=dev)
    pads = bt["pad"][b[:, None, None], (rows[..., None] + torch.arange(H, device=dev)).clamp(max=L - 1)].flatten(0, 1)
    if shuffle:
        pads = pads[torch.randperm(len(pads), device=dev, generator=gen)]
    start, rolled, looked = forecast(net, h[b[:, None], rows].flatten(0, 1), pads)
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
    novel, sure = unseen(net, bt, rows), forecast_pairs(bt, P, rows, LOOK)[1]
    strange = net.new(looked).float().view(B, -1, len(LOOK), len(LOOK)).diagonal(dim1=-2, dim2=-1)
    odd = F.binary_cross_entropy_with_logits(strange[sure], novel[sure], reduction="none")
    if len(odd):
        loss = loss + odd.mean()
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
        if int(sure[..., -1].sum()) > 8:
            r2 = [float(1 - (torch.sigmoid(strange[..., j][sure[..., j]]) - novel[..., j][sure[..., j]]).square().mean() / novel[..., j][sure[..., j]].var().clamp(min=1e-9)) for j in (0, -1)]
            st |= {"n_loss": float(odd.mean()), "n_rate": float(novel[..., -1][sure[..., -1]].mean()), "n_r2_near": r2[0], "n_r2": r2[1], "apart": float(net.apart)}
    return loss, st


def plan_loss(net, th, h, bt, P, prices, gamma, depth=None, anchors=48, gen=None, shuffle=False):
    B, L = bt["lit"].shape
    T, dev, H = L - P - 1, h.device, max(HORIZONS)
    if T <= H:
        return h.sum() * 0, {}
    with torch.no_grad():
        r = parts(net, th, bt, h, P, prices, gamma, depth)["r"].float()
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
    said = net.gain(forecast(net, h[b[:, None], rows].detach().flatten(0, 1), pads)[1]).float().view(B, -1, len(HORIZONS), len(HORIZONS)).diagonal(dim1=-2, dim2=-1)
    if not valid.any():
        return h.sum() * 0, {}
    loss = F.smooth_l1_loss(said[valid], (paid / sd)[valid])
    with torch.no_grad():
        far, want = said[..., -1][valid[..., -1]] * sd, paid[..., -1][valid[..., -1]]
        st = {"plan_loss": float(loss), "plan_sd": float(sd), "plan_r2": float(1 - (far - want).square().mean() / want.var().clamp(min=1e-9)) if len(want) > 8 else 0.0}
    return loss, st


@torch.no_grad()
def look(net, h):
    n = h.shape[0]
    s = torch.tanh(net.roll_in(h))[:, None].expand(-1, STICK, -1).reshape(n * STICK, -1)
    pad = F.one_hot(torch.arange(STICK, device=h.device), NA).to(s.dtype).repeat(n, 1)
    new = torch.zeros(n, STICK, device=h.device)
    for i in range(1, max(LOOK) + 1):
        s = net.roll(pad, s)
        if i == max(HORIZONS):
            paid = net.gain(s).float()[:, -1].view(n, STICK)
        if i in LOOK:
            new = new + torch.sigmoid(net.new(s).float()[:, LOOK.index(i)]).view(n, STICK) / len(LOOK)
    return paid - paid.mean(1, keepdim=True), new - new.mean(1, keepdim=True)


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

    def fill(self, t, tok, pad, mu, m, sc, first, lit, fresh, lid, since, received, settled=None, far=0.0):
        k = t % self.c
        self.far[k] = far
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
        if k in ("lit", "ok", "fresh", "first", "far"):
            fill[:] = 0
        elif k == "told":
            fill[:] = np.nan
        elif k == "cut":
            fill[:] = True
        elif k == "lid":
            fill[:] = -1
        elif k == "pad":
            fill[:] = 0
            fill[:, 0] = STILL
        out[k] = np.concatenate([fill, v])
    return out


def pick_windows(tapes, rng, B, T, P):
    spans = []
    for tp in tapes:
        lo, hi = tp.oldest + P + MARGIN, tp.ready() - T - 1
        spans.append((lo, hi, np.maximum(hi - lo, 0)))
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
                                                                                            "age": tp.age(s - P, b), "told": np.full(len(rows), np.nan, np.float32)}


def stack_windows(wins):
    return {k: np.stack([w[k] for w in wins]) for k in wins[0]}


class Kept:
    def __init__(self, path):
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.files = sorted(self.dir.glob("*.npz"))

    def __len__(self):
        return len(self.files)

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

    def window(self, rng, T, P):
        with np.load(self.files[rng.integers(len(self.files))]) as z:
            clip = {k: z[k] if k in z.files else np.zeros((len(z["lit"]),) + FIELDS[k][0], FIELDS[k][1]) for k in FIELDS}
            pg = bool(z["pg"])
        n, L = len(clip["lit"]), P + T + 1
        end = n if n <= L or rng.random() < 0.5 else int(rng.integers(L, n + 1))
        lo = max(0, end - L)
        return left_pad({k: v[lo:end] for k, v in clip.items() if k != "m"} | {"m0": clip["m"][min(lo + 1, n - 1)], "pg": pg, "age": np.full(3, -1, np.int64),
                                                                                "told": np.full(end - lo, np.nan, np.float32)}, L)


class Judged:
    def __init__(self, path):
        self.dir, self.files, self.known = Path(path), [], set()

    def __len__(self):
        return len(self.files)

    def scan(self):
        aim = self.dir / "goal.json"
        goal = json.load(open(aim))["star"] if aim.exists() else None
        if goal != getattr(self, "goal", None):
            self.goal, self.files, self.known = goal, [], set()
        for f in sorted(self.dir.glob("*.npz")):
            if f.name not in self.known:
                self.known.add(f.name)
                with np.load(f) as z:
                    if float(z["gain"]) != 0 and ("goal" not in z.files or goal is None or str(z["goal"]) == goal):
                        self.files.append((f, float(z["gain"]), int(z["at"]) if "at" in z.files else 0))

    def window(self, rng, T, P):
        ats = [at for _, _, at in self.files]
        far = max([0] + [k for k in set(ats) if ats.count(k) >= 3])
        front = [x for x in self.files if far - 2 <= x[2] <= far] if far > 0 and rng.random() < 0.5 else self.files
        f, gain, _ = front[rng.integers(len(front))]
        with np.load(f) as z:
            clip = {k: z[k] if k in z.files else np.zeros((len(z["lit"]),) + FIELDS[k][0], FIELDS[k][1]) for k in FIELDS if k != "m"} | {"m0": z["m0"], "pg": bool(z["pg"]), "age": z["age"]}
        n, L = len(clip["lit"]), P + T + 1
        clip["told"] = np.full(n, np.nan, np.float32)
        clip["told"][n - STRETCH:n - 1] = gain / 2 / (STRETCH - 1)
        if n > L:
            clip = {k: v if k in ("m0", "pg", "age") else v[n - L:] for k, v in clip.items()} | {"m0": np.zeros_like(clip["m0"]), "age": np.full(3, -1, np.int64)}
        return left_pad(clip, L)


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
    return {"depth": 0.0, "taught": 0.0, "far": 0.0, "wonder": 0.0} | prices


def returns(rew, cut, lid, gamma, ok=None):
    R, acc = np.zeros(len(rew), np.float32), 0.0
    for t in range(len(rew) - 1, -1, -1):
        if t == len(rew) - 1 or cut[t] or lid[t + 1] != lid[t] or (ok is not None and not ok[t]):
            acc = 0.0
        else:
            acc = rew[t + 1] + gamma * acc
        R[t] = acc
    return R


def parts(net, th, bt, h, P, prices, gamma, depth=None):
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
    said = (paces(still @ net.way, bt["lit"], depth[1])[:, now] * same).clamp(-0.1, 0.1) if depth is not None else torch.zeros_like(same, dtype=torch.float32)
    told = bt["told"][:, nxt] if "told" in bt else torch.full_like(said, float("nan"))
    said = torch.where(told.isnan(), said, told * same)
    awe = torch.zeros_like(said)
    if priced(prices)["wonder"] > 0 and depth is not None:
        with torch.no_grad():
            unsure, whole = wonders(net, still, pad, P, T)
            deep = depth[1][:, now] & (net.depth.read(depth[0])[0][:, now] >= HOP * (net.depth.far / HOP).round()) & bt["lit"][:, now] & whole & same
            if deep.any():
                net.guess_mean.copy_(unsure[deep].mean() if net.guess_mean == 0 else net.guess_mean.lerp(unsure[deep].mean(), 0.01))
            awe = (unsure / net.guess_mean.clamp(min=1e-9)).clamp(max=5.0) * deep
    return dict(lg=lg, held=held, vlg=vlg, v=th.mean(vlg), u=worth, a=pad[:, now], sw=sw, lp=logp(lg, pad[:, now], sw, net.floor), f=bt["lit"][:, now],
                valid=bt["ok"][:, now] & ~cut[:, now] & same,
                r=(rewards(bt["ev"][:, nxt], cut[:, nxt], prices) + priced(prices)["far"] * bt["far"][:, nxt].float()) * same + priced(prices)["depth"] * gain + priced(prices)["taught"] * said
                + priced(prices)["wonder"] * awe, disc=gamma * continuing.float(), gain=gain, said=said, told=~told.isnan(), awe=awe)


@torch.no_grad()
def own_policy(net, bt, P):
    T = bt["pad"].shape[1] - P - 1
    ef = (bt["pad"][..., 1:] > 0).float().unfold(1, EFF, 1)[:, P - EFF:P - EFF + T].transpose(-1, -2).flatten(-2)
    h = unroll(net, bt)[:, P:P + T].float()
    with torch.autocast(h.device.type, enabled=False):
        return probs(net.act(h, ef, bt["since"][:, P:P + T]), net.floor)


def rl_loss(net, th, bt, h, P, prices, gamma=0.995, lam=0.95, ent_w=3e-3, kl_w=1.0, adv_sd=1.0, depth=None, tilt=10.0):
    q = parts(net, th, bt, h, P, prices, gamma, depth)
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
    kl = kl_probs(tilted(played, lean), q["held"], net.floor)
    ent = entropy(q["lg"], net.floor)
    l_ent, l_kl = -(ent * dm).sum() / nd, (kl * dm).sum() / nd
    loss = l_v + l_u + ent_w * l_ent + kl_w * l_kl
    with torch.no_grad():
        ps = policy(q["lg"], net.floor)[0]
        st = {"v_loss": float(l_v), "u_loss": float(l_u), "u_abs": float((q["u"].abs().mean(-1) * dm).sum() / nd), "ent": float(-l_ent), "kl": float(l_kl),
              "kl_played": float((kl_probs(played, q["held"], net.floor) * dm).sum() / nd), "rho_mean": float((rho * dm).sum() / nd), "v_mean": float((q["v"][:, :-1] * vm).sum() / nv),
              "vs_max": float(vs.max()), "r_sum": float((q["r"] * vm).sum()), "p_still": float((ps[..., STILL] * dm).sum() / nd), "decisions": float(dm.sum()),
              "adv_sd_batch": float(adv[dm > 0].std()) if int(dm.sum()) > 1 else 0.0}
        if depth is not None:
            st["gain"] = float((q["gain"] * vm).sum() / nv) * UNIT
            st["said"] = float((q["said"] * vm).sum() / nv) * (STRETCH - 1)
            st["said_abs"] = float((q["said"].abs() * vm).sum() / nv) * (STRETCH - 1)
            st["told"] = float((q["told"] * vm).sum() / nv)
            st["told_adv"] = float((adv * q["told"] * vm).sum() / (q["told"] * vm).sum().clamp(min=1.0))
            st["awe"] = float((q["awe"] * vm).sum() / nv)
    return loss, st
