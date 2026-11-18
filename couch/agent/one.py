import collections
import io
import os
import json
import threading
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID, K = (15, 20), 64
GRID_FLOW, GRID_APPEAR = 2 * 5 * 9, K * 9
STICK, NB = 25, 7
NA = STICK + NB
NSC = 8
CHUNK = 3
GAMMA = float(os.environ.get("ONE_GAMMA", "0.997"))
BINS = 255
CUT = 30.0
GEDGE = torch.tensor([0, 1, 2, 3, 4, 6, 8, 11, 16, 22, 32, 45, 64, 90, 128, 181, 256, 362, 512, 724, 1024], dtype=torch.float32)
NG = len(GEDGE)
GGAMMA = 0.98
GFAR = 2700
MOVE = 3
STILL = 12
STILLBIT = 1 << 9
BASIC = tuple(range(8))
NMOVE = 2 * STILLBIT
TEMPO = NMOVE
OWN = 4 * NMOVE
NQ = 2 * NMOVE + 1
WANDER = 8 * NMOVE
EDGE = tuple(c for c in range(25) if c // 5 in (0, 4) or c % 5 in (0, 4))
NPLACE = 128
NMEM = 256
HAZ = 60
SIL = 30
EFF = 8
LAM = 0.98
NEW = ("goal.", "gn.", "adv.", "ev.", "dyn.", "dyn2.", "inv.", "place.", "mem.", "mem_out.", "eff.", "q.", "cf.", "out.", "win.", "say.", "words", "fast_", "way.", "best_", "screen_delta", "steer_", "intent_stick", "intent_folded")
NLAY = 8
CGAMMA = 0.97
NEAR = 100
FSTEPS = 3
WORDS, NSAY = 768, 64
CF_K = (1, 2, 4, 8, 16)
FASTCAP = 4.0
SIZES = {"S": dict(d=384, layers=6, heads=6, dyn=1024), "M": dict(d=768, layers=12, heads=12, dyn=2048), "L": dict(d=1024, layers=16, heads=16, dyn=3072)}


def tok(x):
    return (x.float() / 32.0).clamp(-4.0, 4.0)


def pad32(p):
    p = torch.as_tensor(p)
    return torch.cat([F.one_hot(p[..., 0].long(), STICK).float(), (p[..., 1:1 + NB] > 0).float()], -1)


def eff_of(a):
    b = F.pad((a[..., 1:1 + NB] > 0).float(), (0, 0, EFF - 1, 0))
    return b.unfold(-2, EFF, 1).transpose(-1, -2).flatten(-2)


def policy(logits):
    p = 0.99 * logits[..., :STICK].float().softmax(-1) + 0.01 / STICK
    b = 0.98 * torch.sigmoid(logits[..., STICK:].float()) + 0.01
    return p, b


def probs(logits):
    return torch.cat(policy(logits), -1)


def logp(logits, a):
    p, b = policy(logits)
    s, bits = a[..., 0].long(), (a[..., 1:1 + NB] > 0).float()
    return p.log().gather(-1, s.unsqueeze(-1)).squeeze(-1) + (bits * b.log() + (1 - bits) * (1 - b).log()).sum(-1)


def sample(logits, gen=None):
    p, b = policy(logits)
    s = torch.multinomial(p.reshape(-1, STICK), 1, generator=gen).reshape(p.shape[:-1])
    return torch.cat([s.unsqueeze(-1), torch.bernoulli(b, generator=gen).long()], -1).to(torch.uint8)


def kl_probs(pp, logits):
    p0 = pp[..., :STICK].float().clamp(min=1e-6)
    b0 = pp[..., STICK:].float().clamp(1e-6, 1 - 1e-6)
    p1, b1 = policy(logits)
    return (p0 * (p0.log() - p1.log())).sum(-1) + (b0 * (b0.log() - b1.log()) + (1 - b0) * ((1 - b0).log() - (1 - b1).log())).sum(-1)


def gbin(dchunks):
    return torch.bucketize(dchunks.float().clamp(min=0), GEDGE[1:].to(dchunks.device), right=True).clamp(max=NG - 1)


def reach(glogits):
    p = glogits.float().softmax(-1)
    mid = (GEDGE[:-1] + GEDGE[1:]).to(p.device) / 2
    return (p[..., :-1] * GGAMMA ** mid).sum(-1)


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
        t = torch.zeros(*x.shape, BINS, device=x.device)
        t.scatter_(-1, (i - 1).unsqueeze(-1), (1 - w).unsqueeze(-1))
        t.scatter_add_(-1, i.unsqueeze(-1), w.unsqueeze(-1))
        return -(t * logits.float().log_softmax(-1)).sum(-1)


@torch.no_grad()
def centred(A, m, sig=0.5, beta=1.0, wmax=20.0):
    on = m > 0
    sd = torch.as_tensor(sig, device=A.device)
    if int(on.sum()) > 1:
        med = A[on].median()
        A, sd = A - med, (1.4826 * (A[on] - med).abs().median()).clamp(min=sig)
    w = torch.exp((A / sd).clamp(-3.0, 3.0) / beta).clamp(max=wmax)
    return w, (w - 1.0) * m


def discounted_sum(values, discount):
    width = 1
    while width < values.shape[1]:
        values = torch.cat((values[:, :-width] + discount[:, :-width] * values[:, width:], values[:, -width:]), dim=1)
        discount = torch.cat((discount[:, :-width] * discount[:, width:], discount[:, -width:]), dim=1)
        width *= 2
    return values


def lam_returns(r, v, gamma=GAMMA, lam=LAM, valid=None, terminal=None):
    valid = torch.ones_like(r, dtype=torch.bool) if valid is None else valid
    terminal = torch.zeros_like(valid) if terminal is None else terminal
    carry = valid & ~terminal
    step = torch.where(valid, r.float(), v.float())
    step[:, :-1] += gamma * (1 - lam) * carry[:, :-1] * v[:, 1:].float()
    step[:, -1] = torch.where(valid[:, -1] & terminal[:, -1], r[:, -1], v[:, -1])
    return discounted_sum(step, (gamma * lam) * carry)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dh = h, d // h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, bias, cache=None, keep=None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if keep is not None:
            keep.append((k, v))
        if cache is not None:
            kc, vc, slot = cache
            kc[:, :, slot] = k[:, :, 0]
            vc[:, :, slot] = v[:, :, 0]
            k, v = kc, vc
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.o(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class Dyn(nn.Module):
    def __init__(self, d, w, n=4):
        super().__init__()
        self.act = nn.Sequential(nn.Linear(CHUNK * NA, w), nn.GELU(), nn.Linear(w, d))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(n))
        self.ins = nn.ModuleList(nn.Linear(d, w) for _ in range(n))
        self.acts = nn.ModuleList(nn.Linear(d, w, bias=False) for _ in range(n))
        self.outs = nn.ModuleList(nn.Linear(w, d) for _ in range(n))
        for o in self.outs:
            nn.init.zeros_(o.weight)
            nn.init.zeros_(o.bias)

    def forward(self, h, ach):
        e = self.act(ach.flatten(1).to(h.dtype))
        x = h
        for nm, i, u, o in zip(self.norms, self.ins, self.acts, self.outs):
            x = x + o(F.gelu(i(nm(x)) + u(e)))
        return x


class Dec(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, 512 * 4 * 5)
        self.net = nn.Sequential(nn.GELU(), nn.ConvTranspose2d(512, 256, 4, 2, 1), nn.GELU(), nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.GELU(), nn.Conv2d(128, K, 3, 1, 1))

    def forward(self, h):
        return self.net(self.fc(h).view(-1, 512, 4, 5))[:, :, :GRID[0]].permute(0, 2, 3, 1)


class Net(nn.Module):
    def __init__(self, size="M", ctx=256):
        super().__init__()
        c = SIZES[size]
        d = c["d"]
        self.cfg, self.ctx, self.heads, self.d = {"size": size, "ctx": ctx}, ctx, c["heads"], d
        self.enc = nn.Sequential(nn.Conv2d(K, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 256, 3, 2, 1), nn.GELU(), nn.Conv2d(256, 512, 3, 2, 1), nn.GELU(), nn.Flatten(),
                                 nn.Linear(512 * 4 * 5, d))
        self.inp_a, self.inp_s, self.inp_f = nn.Linear(NA, d), nn.Linear(NSC, d), nn.Parameter(torch.zeros(d))
        self.blocks = nn.ModuleList(Block(d, self.heads) for _ in range(c["layers"]))
        self.norm = nn.LayerNorm(d)
        self.register_buffer("slopes", torch.tensor([2.0 ** (-8.0 * (i + 1) / self.heads) for i in range(self.heads)]))
        self.dyn, self.dyn2, self.dec = Dyn(d, c["dyn"]), Dyn(d, c["dyn"]), Dec(d)
        mlp = lambda o, w=512: nn.Sequential(nn.Linear(d, w), nn.GELU(), nn.Linear(w, o))
        self.pi, self.v, self.rew, self.dead, self.pain, self.prog, self.sense = mlp(NA), mlp(2 * BINS), mlp(BINS), mlp(1), mlp(1), mlp(1), mlp(NSC)
        self.eff = nn.Linear(EFF * NB, 512)
        nn.init.zeros_(self.eff.weight)
        nn.init.zeros_(self.eff.bias)
        self.adv, self.ev, self.place, self.q, self.cf, self.out = mlp(NMOVE), mlp(1), mlp(NPLACE), mlp(NQ + 1), mlp(d), mlp(1)
        self.mem, self.mem_out = nn.GRU(d, NMEM, batch_first=True), nn.Linear(NMEM, d)
        nn.init.zeros_(self.mem_out.weight)
        nn.init.zeros_(self.mem_out.bias)
        self.inv = nn.Sequential(nn.Linear(2 * d, 512), nn.GELU(), nn.Linear(512, CHUNK * NA))
        self.gn = nn.LayerNorm(d)
        self.goal = nn.Sequential(nn.Linear(3 * d, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, NA + NG))
        for m in (self.v, self.rew, self.q, self.out):
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)
        self.win = nn.Linear(d, 1)
        nn.init.zeros_(self.win.weight)
        nn.init.constant_(self.win.bias, -7.0)
        self.say = nn.Linear(WORDS, d, bias=False)
        nn.init.zeros_(self.say.weight)
        self.register_buffer("words", torch.zeros(NSAY, WORDS))
        nn.init.constant_(self.dead[-1].bias, -4.0)
        self.fast_w, self.fast_b = nn.Parameter(torch.zeros(NA, d)), nn.Parameter(torch.zeros(NA))
        self.best_w, self.best_b = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))
        self.register_buffer("screen_delta", torch.zeros(d, d))
        self.register_buffer("steer_metric", torch.eye(d))
        self.register_buffer("steer_chunks", torch.tensor(0))
        self.register_buffer("steer_target", torch.zeros(d + 1, d))
        self.register_buffer("intent_stick", torch.zeros(3, STICK, self.pi[2].in_features + 1))
        self.register_buffer("intent_folded", torch.tensor(False))
        self.register_buffer("steer_center", torch.zeros(d))
        self.register_buffer("steer_scale", torch.zeros(2))
        self.register_buffer("steer_grid_count", torch.tensor(0))
        self.register_buffer("steer_grid_context", torch.zeros(d + 1, 4))
        self.register_buffer("steer_grid_norm", torch.zeros(2, GRID_FLOW + GRID_APPEAR))
        self.register_buffer("steer_grid_read", torch.zeros(5, GRID_FLOW + GRID_APPEAR, 3))
        self.register_buffer("steer_grid_actions", torch.zeros(STICK, 3))
        self.register_buffer("steer_task_read", torch.empty(0, d + 1))
        self.register_buffer("steer_task_edges", torch.empty(0, 2, dtype=torch.long))
        self.register_buffer("steer_task_stick", torch.empty(0, STICK, STICK))
        self.register_buffer("steer_task_buttons", torch.empty(0, NB, 2, 2))

    def grow_words(self, count):
        if count > len(self.words):
            self.words = F.pad(self.words, (0, 0, 0, count - len(self.words)))

    def set_words(self, words):
        if words.ndim != 2 or not len(words) or words.shape[1] != self.words.shape[1]:
            raise ValueError("incompatible goal embeddings")
        self.words = words.detach().to(self.words, copy=True)

    def set_transitions(self, read, edges, stick, buttons):
        n = len(edges)
        if (read.ndim != 2 or read.shape[1] != self.d + 1 or
                edges.shape != (n, 2) or edges.dtype != torch.long or stick.shape != (n, STICK, STICK) or
                buttons.shape != (n, NB, 2, 2) or (edges < 0).any() or (edges >= len(read) - 1).any() or
                not all(t.isfinite().all() for t in (read, stick, buttons))):
            raise ValueError("incompatible goal transition weights")
        self.grow_words(len(read) - 1)
        for suffix, value in zip(("read", "edges", "stick", "buttons"), (read, edges, stick, buttons)):
            key = "steer_task_" + suffix
            setattr(self, key, value.detach().to(getattr(self, key), copy=True))

    def transition_policy(self, logits, h, previous, gid):
        from couch.agent.goal_transition import apply
        return apply(logits, h, previous, gid, self.steer_task_read, self.steer_task_edges,
                     self.steer_task_stick, self.steer_task_buttons)

    def critic(self, h, best, th):
        lg = self.v(h + best.unsqueeze(-1).to(h.dtype) * self.best_w + self.best_b).view(*h.shape[:-1], 2, BINS)
        return lg, th.mean(lg).mean(-1)

    def told(self, gid):
        return self.say(self.words[gid.long().clamp(min=0)]) * (gid >= 0).unsqueeze(-1)

    def gemb(self, x):
        return self.enc(tok(x.reshape(-1, *GRID, K)).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last))

    def gout(self, h, g, *, current_tokens=None, goal_tokens=None, current_e=None):
        g = self.gn(g.to(h.dtype))
        logits = self.goal(torch.cat([h, g, h * g], -1))
        if (current_tokens is None) != (goal_tokens is None):
            raise ValueError("token conditioning needs both current and goal screens")
        if current_tokens is not None and self.steer_grid_count.item():
            from couch.agent.steer_goal import token_goal_scores
            stick = token_goal_scores(self, current_tokens, goal_tokens, current_e)
            logits = torch.cat([stick, logits[..., STICK:]], -1)
        return logits

    def embed(self, x, a, sc, f):
        B, T = x.shape[:2]
        e = self.enc(tok(x.reshape(B * T, *GRID, K)).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)).view(B, T, -1)
        return e + self.inp_a(pad32(a)) + self.inp_s(sc.float()) + f.float().unsqueeze(-1) * self.inp_f

    def bias(self, T, dev, dtype):
        i = torch.arange(T, device=dev)
        dist = (i[:, None] - i[None, :]).float()
        b = -self.slopes[:, None, None] * dist
        return b.masked_fill((dist < 0) | (dist >= self.ctx), float("-inf")).to(dtype)

    def forward(self, x, a, sc, f, keep=None):
        z = self.embed(x, a, sc, f)
        bias = self.bias(z.shape[1], z.device, z.dtype)
        for blk in self.blocks:
            z = blk(z, bias, keep=keep)
        return self.norm(z)

    def values(self, h, th):
        return th.mean(self.v(h).view(*h.shape[:-1], 2, BINS))

    def act(self, h, e, lin=False, held=False):
        x = self.pi[0](h)
        if e is not None:
            x = x + self.eff(e.to(x.dtype))
        f = h.float() @ self.fast_w.T + self.fast_b
        deep = self.pi[2](self.pi[1](x)).float()
        fast = FASTCAP * torch.tanh(f / FASTCAP)
        return (deep.detach() if lin else deep) + (fast.detach() if held else fast)


def fit_state(net, sd):
    if sd.get("retry.armed", False) or len(sd.get("verbs.ids", ())):
        raise ValueError("This experimental checkpoint needs the matching One source saved with its run.")
    tables = ("steer_task_read", "steer_task_edges", "steer_task_stick", "steer_task_buttons")
    if any(k in sd for k in tables) and not all(k in sd for k in tables):
        raise ValueError("incomplete goal transition weights")
    if "words" in sd:
        if tables[0] in sd and len(sd[tables[0]]) > len(sd["words"]) + 1:
            raise ValueError("goal transition weights exceed the saved vocabulary")
        net.set_words(sd["words"])
    net.set_transitions(*(sd[k] if k in sd else getattr(net, k)[:0] for k in tables))
    own = net.state_dict()
    sd = {k: v[:1] if k.startswith("out.") and k in own and v.shape[0] == 2 and own[k].shape[0] == 1 else v for k, v in sd.items()}
    keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    if "steer_chunks" not in keep:
        net.steer_chunks.zero_()
    if "steer_grid_count" not in keep:
        net.steer_grid_count.zero_()
    if "intent_folded" not in keep:
        net.intent_folded.zero_()
    if "intent_stick" not in keep:
        net.intent_stick.zero_()
    net.load_state_dict(keep, strict=False)
    missing = [k for k in own if k not in keep]
    bad = [k for k in missing if not k.startswith(NEW)]
    if net.intent_folded and "intent_stick" in missing:
        bad.append("intent_stick")
    if net.steer_chunks.item() > 0:
        bad.extend(k for k in ("steer_metric", "screen_delta") if k in missing)
    if net.steer_grid_count.item() > 0:
        bad.extend(k for k in missing if k.startswith("steer_grid_"))
    return missing, bad


class Cache:
    def __init__(self, net, n, dev, dtype=torch.bfloat16):
        L, dh = len(net.blocks), net.d // net.heads
        self.k = torch.zeros(L, n, net.heads, net.ctx, dh, device=dev, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.tick = torch.full((net.ctx,), -10 ** 9, device=dev, dtype=torch.long)
        self.t = 0

    def bias(self, net, dtype):
        age = (self.t - self.tick).float()
        b = -net.slopes[:, None] * age[None]
        return b.masked_fill(age[None] >= net.ctx, float("-inf"))[None, :, None, :].to(dtype)


@torch.no_grad()
def step(net, cache, x, a, sc, f):
    z = net.embed(x[:, None], a[:, None], sc[:, None], f[:, None])
    slot = cache.t % net.ctx
    cache.tick[slot] = cache.t
    bias = cache.bias(net, z.dtype)
    for l, blk in enumerate(net.blocks):
        z = blk(z, bias, (cache.k[l], cache.v[l], slot))
    cache.t += 1
    return net.norm(z)[:, 0]


@torch.no_grad()
def prefill(net, cache, x, a, sc, f):
    T = x.shape[1]
    keep = []
    h = net(x, a, sc, f, keep=keep)
    t0 = cache.t
    slots = torch.arange(t0, t0 + T, device=cache.tick.device) % net.ctx
    for l, (k, v) in enumerate(keep):
        cache.k[l][:, :, slots] = k.to(cache.k.dtype)
        cache.v[l][:, :, slots] = v.to(cache.v.dtype)
    cache.tick[slots] = torch.arange(t0, t0 + T, device=cache.tick.device)
    cache.t = t0 + T
    return h[:, -1]


def improved(lg, first, r, e):
    p, b = policy(lg)
    oh = pad32(first)
    gm = (r * e).sum(1, keepdim=True) / r.sum(1, keepdim=True)
    mean = lambda on: torch.where((r[..., None] * on).sum(1) > 0, ((r * e)[..., None] * on).sum(1) / (r[..., None] * on).sum(1).clamp(min=1e-30), gm)
    ts = p * mean(oh[..., :STICK])
    g1, g0 = mean(oh[..., STICK:]), mean(1 - oh[..., STICK:])
    return torch.cat([ts / ts.sum(-1, keepdim=True), b * g1 / (b * g1 + (1 - b) * g0)], -1)


@torch.no_grad()
def plan(net, th, h, n=64, k=10, kappa=2.0, m=None, goal=None, gen=None, force=None, pw=0.0, score_goal=None, still=0.25, cdmg=0.05, path=False, death=0.0, free=None, eff=None, opt=-1.0, say=None, fw=0.0, read=None):
    B, dev = h.shape[0], h.device
    by_goal = goal is not None if score_goal is None else bool(score_goal)
    hh = h.repeat_interleave(n, 0)
    h2 = hh
    gg = None if goal is None else goal.repeat_interleave(n, 0)
    idx = torch.arange(B * n, device=dev) % n
    half = (idx < n // 2)[:, None]
    calm = idx >= n - int(round(still * n))
    s1, s2, d1, d2, gain, last, f1 = (torch.zeros(B * n, device=dev) for _ in range(7))
    ss = 0.0 if say is None else say.repeat_interleave(n, 0).to(hh.dtype)
    prog = (lambda x: net.prog(x + ss).float()[:, 0]) if read is None else read
    p0 = prog(hh) if pw and not by_goal else None
    lg0 = net.act(h if say is None else h + say.to(h.dtype), eff).float()
    ee = None if eff is None else eff.float().repeat_interleave(n, 0).view(B * n, EFF, NB)
    disc, first, keep = 1.0, None, []
    death = torch.as_tensor(death, device=dev, dtype=torch.float32)
    death = death.repeat_interleave(n) if death.dim() == 1 else death
    for j in range(k):
        lp = net.act(hh + ss, None if ee is None else ee.flatten(1)).float()
        lg = lp if gg is None else torch.where(half, net.gout(hh, gg)[..., :NA].float(), lp)
        pad = sample(lg, gen)
        pad[calm, 0] = STILL
        if force is not None:
            fj = torch.as_tensor(force[:, j], device=dev)
            fk = torch.ones(len(pad), dtype=torch.bool, device=dev) if free is None else ~torch.as_tensor(free, device=dev)
            pad[fk, 1:1 + MOVE] = fj[fk, :MOVE].to(pad.dtype)
            if fj.shape[-1] > MOVE:
                pad[(fj[:, MOVE] > 0) & fk, 0] = STILL
            if fj.shape[-1] > MOVE + 1:
                sk = fj[:, MOVE + 1].long()
                pad[sk > 0, 0] = (sk[sk > 0] - 1).to(pad.dtype)
        if j == 0:
            first = pad
        if ee is not None:
            ee = torch.cat([ee[:, CHUNK:], (pad[:, 1:1 + NB] > 0).float()[:, None].expand(-1, CHUNK, -1)], 1)
        ach = pad32(pad).unsqueeze(1).expand(-1, CHUNK, -1).to(hh.dtype)
        hh, h2 = net.dyn(hh, ach), net.dyn2(h2, ach)
        d1 = torch.maximum(d1, torch.sigmoid(net.dead(hh).float()[:, 0]))
        d2 = torch.maximum(d2, torch.sigmoid(net.dead(h2).float()[:, 0]))
        if by_goal:
            s1 = torch.maximum(s1, (1 - d1) * GGAMMA ** (j + 1) * reach(net.gout(hh, gg)[..., NA:]))
            s2 = torch.maximum(s2, (1 - d2) * GGAMMA ** (j + 1) * reach(net.gout(h2, gg)[..., NA:]))
        else:
            s1 = s1 + disc * (1 - d1) * (th.mean(net.rew(hh)) - cdmg * symexp(net.pain(hh).float()[:, 0]).clamp(min=0))
            s2 = s2 + disc * (1 - d2) * (th.mean(net.rew(h2)) - cdmg * symexp(net.pain(h2).float()[:, 0]).clamp(min=0))
            if p0 is not None:
                last = (1 - d1) * (prog(hh) - p0)
                gain = torch.maximum(gain, last)
            if fw and j < FSTEPS:
                f1 = f1 + (1 - d1) * symexp(net.out(hh + ss).float()[:, 0].clamp(0.0, 3.0)) / FSTEPS
        if path:
            keep.append(hh.float())
        disc *= GAMMA ** CHUNK
    if not by_goal:
        rise = 0.5 * gain + 0.5 * last
        s1 = s1 + disc * ((1 - d1) * net.values(hh, th).mean(-1) - d1 * death) + pw * rise
        s2 = s2 + disc * ((1 - d2) * net.values(h2, th).mean(-1) - d2 * death) + pw * rise
        s1, s2 = s1 + fw * f1, s2 + fw * f1
    score = (0.5 * (s1 + s2) + 0.5 * opt * (s1 - s2).abs()).view(B, n)
    raw = score.std(-1)
    m = raw.median() if m is None else torch.as_tensor(float(m), device=dev)
    f = (score - score.max(-1, keepdim=True).values) / (kappa * m.clamp(min=1e-8))
    w = f.softmax(-1)
    pick = torch.multinomial(w, 1, generator=gen)[:, 0]
    first = first.view(B, n, -1)
    rows = torch.arange(B, device=dev)
    pad = first[rows, pick]
    own = (~calm).float().view(B, n)
    target = improved(lg0, first, torch.where(own.sum(1, keepdim=True) > 0, own, torch.ones_like(own)), f.exp())
    st = {"spread": float(raw.mean()), "m": float(raw.median()), "best_gap": float((score.max(-1).values - score.mean(-1)).mean()), "w_max": float(w.max(-1).values.mean()),
          "pick": pick, "gain": float(gain.view(B, n)[rows, pick].mean()), "unc": float((s1 - s2).abs().mean()), "still": float((first[rows, pick][:, 0] == STILL).float().mean())}
    if path:
        st["path"] = torch.stack(keep, 1).view(B, n, k, -1)[rows, pick]
    return pad, target, st


SPEC = {"x": ((GRID[0], GRID[1], K), torch.int8), "a": ((1 + NB,), torch.uint8), "r": ((), torch.float32), "G": ((), torch.float32), "cnt": ((), torch.float32),
        "pain": ((), torch.float32), "f": ((), torch.bool), "dead": ((), torch.bool), "h": ((), torch.bool), "lit": ((), torch.bool), "mode": ((), torch.uint8),
        "lid": ((), torch.int32), "tg": ((), torch.int16), "seg": ((), torch.int64), "sc": ((NSC,), torch.float16), "pp": ((NA,), torch.float16), "rt": ((), torch.float16), "jd": ((), torch.bool),
        "adv": ((4,), torch.int16), "ev": ((), torch.int8), "pl": ((), torch.int16), "kw": ((), torch.float16), "vp": ((), torch.float16), "mem": ((NMEM,), torch.float16), "att": ((), torch.int16),
        "won": ((), torch.bool), "wp": ((), torch.float16), "gid": ((), torch.int16), "achieved": ((), torch.int16), "source_row": ((), torch.int64),
        "unreceived": ((), torch.bool), "objective": ((), torch.bool)}
FIELDS = ("x", "a", "r", "G", "cnt", "pain", "f", "dead", "h", "lit", "lid", "tg", "sc", "pp", "rt", "jd", "adv", "ev", "pl", "kw", "vp", "mem", "att", "won", "wp", "gid", "achieved", "unreceived", "objective")


def npz_memmap(path, key):
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(key + ".npy")
        assert info.compress_type == 0, f"{key} is compressed in {path}"
        with open(path, "rb") as f:
            f.seek(info.header_offset)
            h = f.read(30)
            off = info.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little")
            f.seek(off)
            version = np.lib.format.read_magic(f)
            shape, fortran, dtype = getattr(np.lib.format, f"read_array_header_{version[0]}_{version[1]}")(f)
            data = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=data, shape=shape, order="F" if fortran else "C")


def mem_gb():
    m = {x.split(":")[0]: int(x.split()[1]) for x in open("/proc/meminfo")}
    s = os.statvfs("/dev/shm")
    return m["MemAvailable"] / 2 ** 20, s.f_bavail * s.f_frsize / 2 ** 30


def ring_gb(rows):
    return rows * sum(float(np.prod(s)) * torch.zeros(0, dtype=d).element_size() for s, d in SPEC.values()) / 2 ** 30


class Ring:
    def __init__(self, cap, n, arrays=None):
        self.n, self.c = n, cap // n
        if arrays is None:
            arrays = {k: torch.zeros((self.c, n, *s), dtype=d) for k, (s, d) in SPEC.items()}
            arrays["meta"] = torch.zeros(4, dtype=torch.int64)
            arrays["rt"].fill_(float("nan"))
            arrays["vp"].fill_(float("nan"))
            arrays["wp"].fill_(float("nan"))
            for k in ("adv", "ev", "pl", "att", "gid", "achieved", "source_row"):
                arrays[k].fill_(-1)
            arrays["kw"].fill_(1.0)
        self.bind(arrays)

    def bind(self, arrays):
        self.arrays = arrays
        for k, v in arrays.items():
            setattr(self, k, v.numpy())

    def share(self):
        self.bind({k: v.share_memory_() for k, v in self.arrays.items()})
        return self.arrays

    @property
    def t(self):
        return int(self.meta[0])

    @t.setter
    def t(self, v):
        self.meta[0] = v

    def lo(self):
        return max(0, self.t - self.c, int(self.meta[3]))

    def add(self, x, a, f, lit, h, mode, lid, sc):
        k, t = self.t % self.c, self.t
        prev = (t - 1) % self.c
        if t > 0:
            jump = np.abs(x.astype(np.int16) - self.x[prev].astype(np.int16)).mean((1, 2, 3)) > CUT
            seg = self.seg[prev] + (np.asarray(f, bool) | ~np.asarray(lit, bool) | ~self.lit[prev] | jump)
        else:
            seg = np.zeros(self.n, np.int64)
        self.x[k], self.a[k], self.f[k], self.lit[k], self.h[k], self.mode[k], self.lid[k], self.seg[k], self.sc[k] = x, a, f, lit, h, mode, lid, seg, sc
        self.tg[k] = np.arange(self.n)
        self.r[k], self.G[k], self.cnt[k], self.pain[k], self.dead[k], self.pp[k], self.rt[k], self.jd[k] = 0.0, 0.0, 0.0, 0.0, False, 0.0, np.nan, False
        self.adv[k], self.ev[k], self.pl[k], self.kw[k], self.vp[k], self.mem[k], self.att[k], self.won[k], self.wp[k] = -1, -1, -1, 1.0, np.nan, 0.0, -1, False, np.nan
        self.gid[k], self.achieved[k], self.source_row[k] = -1, -1, t
        self.unreceived[k], self.objective[k] = False, False
        self.t = t + 1
        return t

    def judge(self, lo, hi, i):
        lo, hi = max(int(lo), self.lo()), min(int(hi), self.t - 1)
        if hi >= lo:
            k = np.arange(lo, hi + 1) % self.c
            self.meta[1] += int((~self.jd[k, i]).sum())
            self.jd[k, i] = True

    def win(self, row, i, copies=()):
        lo = self.lo()
        if not (lo <= row < self.t):
            return 0
        js = np.r_[row, self.preceding(row, i, 4 * 36000)]
        if not self.objective[row % self.c, i]:
            self.G[js[1:] % self.c, i] -= self.G[row % self.c, i] * GAMMA ** np.arange(1, len(js))
            self.G[row % self.c, i] = 0.0
        self.objective[row % self.c, i] = True
        self.won[js % self.c, i] = True
        for store in copies:
            if store is not None:
                k = store.copied(i, self.lid[row % self.c, i], js[-1], row)
                source = store.source_row[k, 0]
                store.G[k, 0] = self.G[source % self.c, i]
                paid = k[source == row]
                store.r[paid, 0], store.cnt[paid, 0] = self.r[row % self.c, i], self.cnt[row % self.c, i]
                store.objective[paid, 0] = True
                store.won[k, 0] = True
        return len(js)

    def copied(self, body, life, lo, hi):
        rows = np.arange(self.lo(), self.t) % self.c
        return rows[(self.tg[rows, 0] == body) & (self.lid[rows, 0] == life) & (self.source_row[rows, 0] >= lo) & (self.source_row[rows, 0] <= hi)]

    def hurt(self, row, i, lost):
        if not (self.lo() <= row < self.t):
            return False
        self.pain[row % self.c, i] += float(lost)
        return True

    def reward(self, row, i, v, death=False, counter=False):
        t, lo = self.t, self.lo()
        if not (lo <= row < t):
            return False
        s = row % self.c
        if counter:
            self.cnt[s, i] += v
        c0 = v - (GAMMA * self.G[s, i] if death and not self.dead[s, i] else 0.0)
        self.r[s, i] += v
        if death:
            self.dead[s, i] = True
            self.G[s, i] = 0.0
        n = min(row - lo, 4096)
        if n <= 0 or abs(c0) <= 1e-6:
            return True
        w = c0 * GAMMA ** np.arange(n)
        js = self.preceding(row, i, int(np.count_nonzero(np.abs(w) > 1e-6)))
        self.G[js % self.c, i] += w[:len(js)]
        return True

    def preceding(self, row, i, limit):
        js = np.arange(row - 1, max(self.lo(), row - limit) - 1, -1)
        stop = broken_edges(self, js % self.c, i)
        return js[:np.argmax(stop)] if stop.any() else js

    def paid(self, rows, i):
        k = np.asarray(rows) % self.c
        return self.r[k, i] - self.cnt[k, i]

    def save(self, path):
        t0 = self.t
        np.savez(path, **{k: getattr(self, k) for k in SPEC}, t=t0, lo=self.lo(), kept=int(self.meta[2]))
        b = io.BytesIO()
        np.save(b, np.int64(self.t))
        with zipfile.ZipFile(path, "a") as zf:
            zf.writestr("t_end.npy", b.getvalue())

    def load(self, path):
        with np.load(path) as z:
            arrays = {k: npz_memmap(path, k) for k in SPEC if k in z.files}
            cap, bodies = next(iter(arrays.values())).shape[:2]
            if bodies != self.n or any(src.shape[:2] != (cap, bodies) for src in arrays.values()):
                raise ValueError(f"replay was saved for {bodies} bodies; requested {self.n}")
            t = int(z["t"])
            lo = min(t, max(0, int(z.get("lo", 0)), int(z.get("t_end", t)) - cap, t - self.c))
            for k, src in arrays.items():
                dst = getattr(self, k)
                if src.shape[2:] != dst.shape[2:]:
                    raise ValueError(f"incompatible replay field {k}: {src.shape} vs {dst.shape}")
                q = lo
                while q < t:
                    i, j = q % cap, q % self.c
                    n = min(t - q, cap - i, self.c - j, max(1, 4096 // bodies))
                    dst[j:j + n] = src[i:i + n]
                    q += n
            self.t, self.meta[3] = t, lo
            if "achieved" not in z.files:
                self.achieved[:] = np.where(self.won, self.gid, -1)
            if "source_row" not in z.files:
                self.source_row.fill(-1)
            for k in ("unreceived", "objective"):
                if k not in z.files:
                    getattr(self, k).fill(False)
            self.meta[2] = int(z["kept"]) if t and "kept" in z.files else int(self.seg[np.arange(lo, t) % self.c].max(initial=0))


def windows(ring, rng, B, T, bodies=None, margin=64, tries=8):
    bodies = np.arange(ring.n) if bodies is None else np.asarray(bodies)
    hi = ring.t - T - 2
    lo = ring.lo() + margin
    if hi <= lo:
        return None
    s = rng.integers(lo, hi, B)
    b = bodies[rng.integers(len(bodies), size=B)]
    return s, b


def own_pay(ring, lo, hi, b):
    k = np.arange(lo, hi + 1) % ring.c
    return float((ring.r[k, b] * (ring.ev[k, b] != 1)).sum()) if len(k) else 0.0


def front_rows(ring, q=0.9, least=100):
    rows = np.arange(ring.lo(), ring.t)
    rt = ring.rt[rows % ring.c].astype(np.float32)
    ok = np.isfinite(rt)
    if int(ok.sum()) < least:
        return None
    r, b = np.nonzero(ok)
    k = max(1, int(round((1.0 - q) * len(r))))
    top = np.argpartition(-rt[r, b], k - 1)[:k]
    return np.stack([rows[r[top]], b[top]], 1)


def front_windows(ring, rng, B, T, P, rows, margin=64, tau=0.0):
    if rows is None or not len(rows) or B <= 0:
        return None
    w = None
    if tau > 0:
        v = np.nan_to_num(ring.rt[rows[:, 0] % ring.c, rows[:, 1]].astype(np.float32), nan=-np.inf)
        if np.isfinite(v).any():
            w = np.exp((v - v.max()) / tau)
            w = w / w.sum()
    pick = rows[rng.choice(len(rows), size=4 * B, p=w)]
    s = pick[:, 0] - rng.integers(P, T, size=len(pick))
    ok = (s >= ring.lo() + margin) & (s <= ring.t - T - 2)
    return (s[ok][:B], pick[ok][:B, 1]) if int(ok.sum()) >= B else None


def step_rows(res, label=2):
    rows = np.arange(res.lo(), res.t)
    k = rows % res.c
    e, seg = res.ev[k, 0], res.seg[k, 0]
    marked = (e == label) & ((np.r_[0, e[:-1]] != label) | (np.r_[-1, seg[:-1]] != seg))
    return rows[res.objective[k, 0] | marked]


def step_batch(res, rng, B, T, P, rows, minimum, tries=16):
    if rows is None or not len(rows) or B <= 0:
        return None, T
    events = rows[rng.integers(len(rows), size=tries * B)]
    offsets = np.arange(-T, T + 1)
    absolute = events[:, None] + offsets
    inside = (absolute >= res.lo()) & (absolute < res.t)
    inside &= res.seg[absolute % res.c, 0] == res.seg[events % res.c, 0][:, None]
    before, after = inside[:, :T].sum(1), inside[:, T + 1:].sum(1)
    ok = np.flatnonzero(inside[:, T] & (before > P) & (before + after >= minimum))[:B]
    if len(ok) < B:
        return None, T
    width = min(T, int((before + after)[ok].min()))
    low = np.maximum(P + 1, width - after[ok])
    offset = rng.integers(low, np.minimum(width - (after[ok] > 0), before[ok]) + 1)
    return (events[ok] - offset, np.zeros(B, int)), width


def step_windows(res, rng, B, T, P, rows, tries=16):
    return step_batch(res, rng, B, T, P, rows, T, tries)[0]


def broken_edges(ring, k, b):
    nxt = (k + 1) % ring.c
    return ring.f[nxt, b] | (ring.lid[k, b] != ring.lid[nxt, b]) | (ring.tg[k, b] != ring.tg[nxt, b]) | ring.unreceived[k, b] | ring.dead[k, b] | ring.objective[k, b]


def goals(ring, s, b, T, rng):
    B = len(s)
    u = rng.integers(T // 3 + 1, T + 1, B)
    far = T + np.exp(rng.uniform(0.0, np.log(GFAR), B)).astype(np.int64)
    off = np.where(rng.random(B) < 0.5, u, far)
    off = np.where(s + off <= ring.t - 1, off, u)
    g = (s + off) % ring.c
    offsets = np.arange(off.max())
    broken = broken_edges(ring, (s[:, None] + offsets) % ring.c, b[:, None])
    start = np.where(broken & (offsets < off[:, None]), offsets + 1, 0).max(1)
    ns, nb = rng.integers(ring.lo(), ring.t, B) % ring.c, rng.integers(0, ring.n, B)
    return {"gx": ring.x[g, b], "goff": off, "gstart": start, "glid": ring.lid[g, b], "gtg": ring.tg[g, b], "nx": ring.x[ns, nb]}


def fetch(ring, s, b, T, dev, vm=1.0, rng=None):
    rows = (s[:, None] + np.arange(T + 1)) % ring.c
    bb = b[:, None]
    g = lambda k: torch.as_tensor(getattr(ring, k)[rows, bb])
    out = {k: g(k).to(dev, non_blocking=True) for k in FIELDS}
    out["par"] = torch.as_tensor(ring.tg[s % ring.c, b].astype(np.int64) % 2, device=dev)
    out["vm"] = torch.full((len(b),), float(vm), device=dev)
    out |= {k: torch.as_tensor(np.ascontiguousarray(v)).to(dev, non_blocking=True) for k, v in goals(ring, s, b, T, rng or np.random.default_rng()).items()}
    return out


def chunk_sum(x, k=CHUNK, group=None):
    values = F.pad(x.float(), (k - 1, 0)).unfold(-1, k, 1)
    if group is not None:
        values = values * (F.pad(group, (k - 1, 0), value=-1).unfold(-1, k, 1) == group.unsqueeze(-1))
    return values.sum(-1)


def ahead(x, k):
    c = torch.cumsum(F.pad(x.float(), (1, k)), -1)
    return c[..., k + 1:] - c[..., 1:-k]


def replay_edges(bt):
    terminal = bt["dead"] | bt["objective"]
    valid = ~(bt["f"][:, 1:] | bt["unreceived"][:, :-1] | terminal[:, :-1])
    valid &= (bt["lid"][:, 1:] == bt["lid"][:, :-1]) & (bt["tg"][:, 1:] == bt["tg"][:, :-1])
    group = F.pad((~valid).int().cumsum(1), (1, 0))
    return valid, terminal, group


def trace_end(valid):
    idx = torch.arange(valid.shape[1] + 1, device=valid.device)
    return torch.where(F.pad(~valid, (0, 1), value=True), idx, idx[-1]).flip([1]).cummin(1).values.flip([1])


def future_death(dead, valid, k=HAZ, end=None):
    idx = torch.arange(dead.shape[1], device=dead.device)
    end = trace_end(valid) if end is None else end
    total = dead.int().cumsum(1)
    found = total.gather(1, torch.minimum(end, idx + k)) > total
    return found, found | (end >= idx + k)


def live(m):
    return bool(m.weight.any() | m.bias.any())


def mem_cell(net, h, m):
    g = net.mem
    with torch.autocast(h.device.type, enabled=False):
        gi, gh = F.linear(h.float(), g.weight_ih_l0, g.bias_ih_l0), F.linear(m.float(), g.weight_hh_l0, g.bias_hh_l0)
        r, z = torch.sigmoid(gi[..., :NMEM] + gh[..., :NMEM]), torch.sigmoid(gi[..., NMEM:2 * NMEM] + gh[..., NMEM:2 * NMEM])
        return (1 - z) * torch.tanh(gi[..., 2 * NMEM:] + r * gh[..., 2 * NMEM:]) + z * m.float()


def mem_tick(net, h, m):
    return h + net.mem_out(m.to(h.dtype)).to(h.dtype), mem_cell(net, h, m)


def with_mem(net, h, m0):
    with torch.autocast(h.device.type, enabled=False):
        seq = net.mem(h.float(), m0.float()[None].contiguous())[0]
    prev = torch.cat([m0.float()[:, None], seq[:, :-1]], 1)
    return h + net.mem_out(prev.to(h.dtype)).to(h.dtype)


def state(net, bt, T, train_memory=False):
    h = net(bt["x"][:, :T], bt["a"][:, :T], bt["sc"][:, :T], bt["f"][:, :T])
    if "mem" in bt:
        if train_memory:
            return with_mem(net, h, bt["mem"][:, 0])
        if live(net.mem_out):
            with torch.no_grad():
                memory = net.mem_out(bt["mem"][:, :T].to(h.dtype)).to(h.dtype)
            h = h + memory
    return h


def step_count(evl):
    hit = evl > 1.5
    onset = hit & ~torch.cat([torch.zeros_like(hit[:, :1]), hit[:, :-1]], 1)
    return hit, onset, torch.cumsum(onset.long(), -1)


def step_rank(phi, evl, lid, ok, m=1.0, lift=0.25, near=60, lead=100, gap=20):
    hit, onset, cnt = step_count(evl)
    B, T = phi.shape
    idx = torch.arange(T, device=phi.device).expand(B, T)
    big = torch.full_like(idx, 10 ** 6)
    nxt = torch.flip(torch.cummin(torch.flip(torch.where(onset, idx, big), [1]), 1).values, [1]) - idx
    since = idx - torch.cummax(torch.where(onset, idx, -big), 1).values
    good = ok & ~hit
    pair = torch.triu(torch.ones(T, T, dtype=torch.bool, device=phi.device), 1)[None] & (lid[:, :, None] == lid[:, None, :]) & good[:, :, None] & good[:, None, :]
    dc = cnt[:, None, :] - cnt[:, :, None]
    d = phi[:, None, :] - phi[:, :, None]
    cross = pair & (dc > 0) & (nxt[:, :, None] <= near) & (since[:, None, :] <= near)
    gaps = idx[:, None, :] - idx[:, :, None]
    lead_ = pair & (dc == 0) & (nxt[:, :, None] <= lead) & (nxt[:, None, :] <= lead) & (gaps >= gap)
    loss = torch.zeros((), device=phi.device)
    if int(cross.sum()):
        loss = loss + F.relu(m * dc[cross].float() - d[cross]).mean()
    if int(lead_.sum()):
        loss = loss + 0.5 * F.relu(lift - d[lead_]).mean()
    return loss, cnt, float(cross.sum()), float(lead_.sum())


def event_starts(evl, P, hi, S, k, gen=None):
    t0 = torch.randint(P, hi, (evl.shape[0], S), device=evl.device, generator=gen)
    near = ahead((evl >= 0.5).float(), k)[:, P:hi] > 0
    has = near.any(-1)
    if bool(has.any()):
        t0[has, :S // 2] = torch.multinomial(near[has].float(), S // 2, replacement=True, generator=gen) + P
    return t0


@torch.no_grad()
def confirm(bt, P, T, unit=0.1, cmax=5.0, star=0.5, valid=None, end=None, hazard=None):
    cnt = bt["cnt"][:, :T + 1].float()
    valid = replay_edges(bt)[0] if valid is None else valid
    end = trace_end(valid) if end is None else end
    hazard = future_death(bt["dead"], valid, end=end)[0] if hazard is None else hazard
    edges = valid[:, P:T]
    fol = discounted_sum(cnt[:, P + 1:T + 1] * edges, CGAMMA * edges) / unit
    last = end[:, P:T]
    near = ((last > torch.arange(P, T, device=cnt.device) + NEAR) | (bt["dead"] | bt["objective"]).gather(1, last)).float()
    won = bt["won"][:, P:T].float()
    vp, wp = bt["vp"][:, P:T].float(), bt["wp"][:, P:T].float()
    mismatch = (won > 0) & (bt["gid"][:, P:T] != bt["achieved"][:, P:T])
    vp, wp = vp.masked_fill(mismatch, torch.nan), wp.masked_fill(mismatch, torch.nan)
    conf = torch.relu(fol - torch.nan_to_num(vp, nan=1e9)).clamp(max=cmax) + star * won * torch.relu(1.0 - torch.nan_to_num(wp, nan=0.0))
    observed = bt["jd"][:, P:T] | (fol > 0) | (won > 0)
    ok = (~bt["h"][:, P + 1:T + 1] & bt["lit"][:, P:T] & observed & valid[:, P:T] & ~hazard[:, P:T]) * near
    return fol, won, near, conf.clamp(max=cmax) * ok


def policy_logits(net, h, conditioned, history, previous, gid, **mode):
    logits = net.act(conditioned, history, **mode).float()
    if gid is not None and len(net.steer_task_edges):
        logits, _ = net.transition_policy(logits, h, previous, gid)
    return logits


def train_loss(net, th, bt, P, w, S=16, KD=10, rec_frac=0.125, pi_on=True, gen=None, rho=0.95, NI=32, parent=None):
    x, a, sc = bt["x"], bt["a"], bt["sc"]
    T = x.shape[1] - 1
    train_memory = w.get("mem", 0.0) > 0
    h = state(net, bt, T, train_memory)
    B, dev = h.shape[0], h.device
    zero = torch.zeros((), device=dev)
    act, held, pp = a[:, 1:T + 1], bt["h"][:, 1:T + 1], bt["pp"][:, :T]
    jd, par, e = bt["jd"][:, :T].float(), bt["par"].long(), eff_of(a[:, :T])
    vm = bt["vm"][:, None] if "vm" in bt else torch.ones(B, 1, device=dev)
    valid, terminal, group = replay_edges(bt)
    end = trace_end(valid)
    hazard, full = future_death(bt["dead"], valid, end=end)
    haz, full = hazard[:, :T].float(), full[:, :T].float()
    rew_t = chunk_sum(bt["r"][:, :T], group=group[:, :T]) * jd
    pain_t = chunk_sum(bt["pain"][:, :T], group=group[:, :T])
    pos = torch.zeros(B, T, device=dev)
    pos[:, P:] = 1.0
    st = {}
    hm, msk = h[:, P:], pos[:, P:]
    eg = None
    if "gx" in bt:
        eg, en = net.gemb(bt["gx"]), net.gemb(bt["nx"])
        dt = bt["goff"][:, None].float() - torch.arange(T, device=dev)[None].float()
        gok = (dt > 0) & (torch.arange(T, device=dev) >= bt["gstart"][:, None]) & (bt["lid"][:, :T] == bt["glid"][:, None]) & (bt["tg"][:, :T] == bt["gtg"][:, None]) & (pos > 0)
    n_rec = max(1, int(rec_frac * hm.shape[1]))
    ri = torch.randint(P, T, (B, n_rec), device=dev, generator=gen)
    hr = h[torch.arange(B, device=dev)[:, None], ri]
    xr = tok(x[torch.arange(B, device=dev)[:, None], ri])
    l_rec = (net.dec(hr.reshape(-1, net.d)).float() - xr.reshape(-1, *GRID, K)).pow(2).mean()
    vl = net.v(hm).view(B, -1, 2, BINS)
    jm = jd[:, P:] * msk * vm
    own = vl[torch.arange(B, device=dev), :, par]
    with torch.no_grad():
        rP = bt["r"][:, P + 1:T + 1].float()
        v_oth = th.mean(vl.detach()[torch.arange(B, device=dev), :, 1 - par]).float()
        G = torch.zeros(B, T, device=dev)
        G[:, P:] = lam_returns(rP, v_oth, valid=valid[:, P:T], terminal=terminal[:, P + 1:T + 1])
        fol, won, near, conf = confirm(bt, P, T, w.get("unit", 0.1), w.get("cmax", 5.0), w.get("star", 0.5), valid, end, hazard)
    words = net.told(torch.arange(-1, len(net.words), device=dev)).to(h.dtype)
    requested = bt["gid"][:, :T].long()
    gs = words[requested + 1]
    achieved = torch.where(bt["won"][:, :T], bt["achieved"][:, :T], requested)
    outcome = words[achieved + 1]
    fo = net.out(hm + outcome[:, P:]).float()
    l_out = ((F.huber_loss(fo[..., 0], symlog(fol), reduction="none") * near + F.binary_cross_entropy_with_logits(net.win(hm + outcome[:, P:]).float()[..., 0], won, reduction="none")) * jm).sum() / jm.sum().clamp(min=1.0)
    vmask = jm * valid[:, P:T]
    l_v = (th.loss(own, G[:, P:]) * vmask).sum() / vmask.sum().clamp(min=1.0)
    l_rew = (th.loss(net.rew(hm), rew_t[:, P:]) * jm).sum() / jm.sum().clamp(min=1.0)
    hk = msk * full[:, P:]
    l_dead = (F.binary_cross_entropy_with_logits(net.dead(hm).float()[..., 0], haz[:, P:], reduction="none") * hk).sum() / hk.sum().clamp(min=1.0)
    l_pain = ((net.pain(hm).float()[..., 0] - symlog(pain_t[:, P:])).pow(2) * msk).sum() / msk.sum().clamp(min=1.0)
    rt, lid = bt["rt"][:, :T].float(), bt["lid"][:, :T]
    phi = net.prog(h + gs).float()[..., 0]
    if parent is not None:
        with torch.no_grad():
            hp = state(parent, bt, T, train_memory)
            gp = parent.told(bt["gid"][:, :T]).to(hp.dtype)
            taught = torch.isin(bt["gid"][:, :T].long(), torch.as_tensor(list(w.get("taught", ())), dtype=torch.long, device=dev))
            old = torch.where(taught, w.get("hold_taught", 0.0), 1.0) * bt["lit"][:, :T].float()
            t_pi = probs(policy_logits(parent, hp[:, P:], hp[:, P:] + gp[:, P:], e[:, P:], a[:, P:T], requested[:, P:]))
            t_prog, t_ev, t_adv, t_pl = parent.prog(hp + gp).float()[..., 0], torch.sigmoid(parent.ev(hp).float()[..., 0]), parent.adv(hp).float().softmax(-1), parent.place(hp).float().softmax(-1)
    evl = bt["ev"][:, :T].float() if "ev" in bt else None
    l_prog = l_step = zero
    rated = torch.isfinite(rt) & (pos > 0)
    if int(rated.sum()) >= 1:
        l_prog = 0.5 * F.huber_loss(phi[rated], torch.nan_to_num(rt)[rated] / 5.0, delta=2.0)
    if int(rated.sum()) >= 2:
        same = (lid[:, :, None] == lid[:, None, :]) & rated[:, :, None] & rated[:, None, :]
        same = same & torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), 1)[None]
        if evl is not None and w.get("step", 0.0) > 0:
            cnt = step_count(evl)[2]
            same = same & (cnt[:, None, :] == cnt[:, :, None])
        if int(same.sum()) > 0:
            d_phi = phi[:, None, :] - phi[:, :, None]
            d_rt = (torch.nan_to_num(rt)[:, None, :] - torch.nan_to_num(rt)[:, :, None]) / 5.0
            l_prog = l_prog + F.huber_loss(d_phi[same], d_rt[same], delta=2.0)
            st["prog_pairs"] = float(same.sum())
    if evl is not None and w.get("step", 0.0) > 0:
        l_step, _, st["step_pairs"], st["lead_pairs"] = step_rank(phi, evl, lid, bt["lit"][:, :T] & (pos > 0))
    pl = bt["pl"][:, :T].long() if "pl" in bt else None
    l_place = zero
    if pl is not None:
        on = (pl >= 0) & (pos > 0)
        if int(on.sum()):
            l_place = F.cross_entropy(net.place(h[on]).float(), pl[on].clamp(0, NPLACE - 1))
        st["place_rows"] = float(on.sum())
    if evl is not None and w.get("estart", 0.0) > 0:
        t0 = event_starts(evl, P, T - CHUNK * KD - 1, S, CHUNK * KD, gen)
    else:
        t0 = torch.randint(P, T - CHUNK * KD - 1, (B, S), device=dev, generator=gen)
    bi = torch.arange(B, device=dev)[:, None].expand(B, S)
    hh = h[bi, t0].reshape(B * S, -1)
    h2 = hh
    bpar = par[:, None].expand(B, S).reshape(-1)
    bb = bi.reshape(-1)
    l_cons = l_dec = l_ih = l_cf = zero
    wsum, n_cf, cf_acc = 0.0, 0, []
    ncf, N = int(w.get("cf_neg", 4)) if w.get("cf", 0.0) > 0 else 0, B * S
    if ncf:
        cperm = torch.stack([torch.randperm(N, device=dev, generator=gen) for _ in range(ncf)]).reshape(-1)
        hn = hn2 = hh.repeat(ncf, 1)
    for k in range(1, KD + 1):
        idx = t0 + CHUNK * (k - 1)
        ach = torch.stack([pad32(act[bi, idx + j]) for j in range(CHUNK)], 2).reshape(B * S, CHUNK, NA).to(hh.dtype)
        hh, h2 = net.dyn(hh, ach), net.dyn2(h2, ach)
        tgt = (t0 + CHUNK * k).reshape(-1)
        m = (group[bb, tgt] == group[bb, t0.reshape(-1)]).float()
        ms = m.sum().clamp(min=1.0)
        if ncf:
            an = ach[cperm]
            nh = int(round(w.get("cf_hard", 0.0) * ncf)) * N
            if nh:
                hb = (torch.rand(nh, 1, 3, device=dev, generator=gen) < 0.25).to(an.dtype).expand(-1, CHUNK, -1)
                an = torch.cat([torch.cat([ach.repeat(nh // N, 1, 1)[..., :STICK], hb, ach.repeat(nh // N, 1, 1)[..., STICK + 3:]], -1), an[nh:]])
            hn, hn2 = net.dyn(hn, an), net.dyn2(hn2, an)
            if k in CF_K:
                ze = F.normalize(net.gemb(x[bb, tgt]).float(), dim=-1).detach()
                other = (an.view(ncf, N, -1) != ach.view(1, N, -1)).any(-1).T
                for pa, pn in ((hh, hn), (h2, hn2)):
                    sp = (F.normalize(net.cf(pa).float(), dim=-1) * ze).sum(-1)
                    sn = (F.normalize(net.cf(pn).float(), dim=-1).view(ncf, N, -1) * ze[None]).sum(-1).T.masked_fill(~other, -1e4)
                    ce = F.cross_entropy(torch.cat([sp[:, None], sn], 1) / w.get("cf_tau", 0.05), torch.zeros(N, dtype=torch.long, device=dev), reduction="none")
                    l_cf = l_cf + ((ce + 1.0 - sp) * m).sum() / ms
                    n_cf += 1
                    cf_acc.append(((sp[:, None] > sn).all(-1).float() * other.any(-1).float()).sum() / other.any(-1).float().sum().clamp(min=1.0))
        ht = h[bb, tgt].detach()
        wk = rho ** (k - 1)
        wsum += wk
        l_cons = l_cons + wk * ((((hh.float() - ht.float()) ** 2).mean(-1) + ((h2.float() - ht.float()) ** 2).mean(-1)) * m).sum() / ms
        jm2 = jd[bb, tgt] * m * vm[bb, 0]
        vi = net.v(hh).view(-1, 2, BINS)[torch.arange(len(bb), device=dev), bpar]
        mv = jm2 * valid[bb, tgt]
        l_ih = l_ih + (th.loss(vi, G[bb, tgt]) * mv).sum() / mv.sum().clamp(min=1.0)
        l_ih = l_ih + (th.loss(net.rew(hh), rew_t[bb, tgt]) * jm2).sum() / jm2.sum().clamp(min=1.0)
        mk = m * full[bb, tgt]
        l_ih = l_ih + (F.binary_cross_entropy_with_logits(net.dead(hh).float()[:, 0], haz[bb, tgt], reduction="none") * mk).sum() / mk.sum().clamp(min=1.0)
        hx = hh.detach()
        l_ih = l_ih + ((net.pain(hx).float()[:, 0] - symlog(pain_t[bb, tgt])).pow(2) * m).sum() / ms
        l_ih = l_ih + ((net.sense(hh).float() - sc[bb, tgt].float()).pow(2).mean(-1) * m).sum() / ms
        if parent is not None:
            ho = m * old[bb, tgt]
            l_ih = l_ih + w.get("hold", 1.0) * ((net.prog(hx + gs[bb, tgt]).float()[:, 0] - t_prog[bb, tgt]).pow(2) * ho).sum() / ms
        jf = jm2 * near[bb, tgt - P]
        l_ih = l_ih + (F.huber_loss(net.out(hh + outcome[bb, tgt]).float()[:, 0], symlog(fol[bb, tgt - P]), reduction="none") * jf).sum() / jf.sum().clamp(min=1.0)
        rk = rated[bb, tgt].float() * m
        if int(rk.sum()):
            pg = net.prog(hx + gs[bb, tgt]).float()[:, 0]
            l_ih = l_ih + (F.huber_loss(pg, torch.nan_to_num(rt)[bb, tgt] / 5.0, delta=2.0, reduction="none") * rk).sum() / rk.sum()
        if evl is not None:
            e_on = ((evl[bb, tgt] >= 0) & (evl[bb, tgt] != 1)).float() * m
            if int(e_on.sum()):
                l_ih = l_ih + (F.binary_cross_entropy_with_logits(net.ev(hx).float()[:, 0], (evl[bb, tgt] > 1.5).float(), pos_weight=torch.tensor(2.0, device=dev), reduction="none") * e_on).sum() / e_on.sum()
        if pl is not None:
            p_on = (pl[bb, tgt] >= 0) & (m > 0)
            if int(p_on.sum()):
                l_ih = l_ih + F.cross_entropy(net.place(hx[p_on]).float(), pl[bb, tgt][p_on].clamp(0, NPLACE - 1))
        if eg is not None:
            oki = gok[bb, tgt].float() * m
            ce = F.cross_entropy(net.gout(hh, eg[bb]).float()[:, NA:], gbin(dt[bb, tgt] / CHUNK), reduction="none")
            l_ih = l_ih + (ce * oki).sum() / oki.sum().clamp(min=1.0)
        if k in (1, KD // 2, KD):
            sub = torch.randperm(len(bb), device=dev, generator=gen)[: max(1, len(bb) // 4)]
            err = (net.dec(hh[sub]).float() - tok(x[bb[sub], tgt[sub]])).pow(2).flatten(1).mean(1)
            l_dec = l_dec + (err * m[sub]).sum() / m[sub].sum().clamp(min=1.0)
    l_cons, l_ih, l_cf = l_cons / wsum, l_ih / KD, l_cf / max(n_cf, 1)
    ti = torch.randint(P, T - CHUNK, (B, NI), device=dev, generator=gen)
    bix = torch.arange(B, device=dev)[:, None].expand(B, NI)
    ok = (bt["lit"][bix, ti] & bt["lit"][bix, ti + CHUNK] & (group[bix, ti] == group[bix, ti + CHUNK])).float().reshape(-1)
    e0, e1 = net.gemb(x[bix, ti]), net.gemb(x[bix, ti + CHUNK])
    lo_ = net.inv(torch.cat([e0, e1], -1)).float().view(B * NI, CHUNK, NA)
    pads = torch.stack([act[bix, ti + j] for j in range(CHUNK)], 2).reshape(B * NI, CHUNK, -1)
    ce = F.cross_entropy(lo_[..., :STICK].reshape(-1, STICK), pads[..., 0].long().reshape(-1), reduction="none").view(B * NI, CHUNK).mean(-1)
    be = F.binary_cross_entropy_with_logits(lo_[..., STICK:], (pads[..., 1:1 + NB] > 0).float(), reduction="none").sum(-1).mean(-1)
    l_inv = ((ce + be) * ok).sum() / ok.sum().clamp(min=1.0)
    hd = hm.detach()
    lg = policy_logits(net, hd, hd + gs[:, P:], e[:, P:], a[:, P:T], requested[:, P:], held=True)
    fresh = (~held[:, P:] & bt["lit"][:, P:T] & valid[:, P:T]).float()
    credited = policy_logits(net, hd, hd + outcome[:, P:], e[:, P:], a[:, P:T], achieved[:, P:], lin=True)
    l_pi = -(conf * logp(credited, act[:, P:])).sum() / fresh.sum().clamp(min=1.0)
    l_ent = zero
    if w.get("ent_floor", 0.0) > 0:
        ps = policy(lg)[0]
        hs = -(ps * ps.clamp(min=1e-9).log()).sum(-1)
        l_ent = (F.relu(w["ent_floor"] - hs) * fresh).sum() / fresh.sum().clamp(min=1.0)
        st["pi_entropy"] = float((hs * fresh).sum() / fresh.sum().clamp(min=1.0))
    l_hold = zero
    if parent is not None:
        lit = bt["lit"][:, :T].float()
        l_hold = (kl_probs(t_pi, lg) * fresh * (conf == 0)).sum() / fresh.sum().clamp(min=1.0) + ((phi - t_prog).pow(2) * old).sum() / lit.sum().clamp(min=1.0)
        same = lambda t, lg_: (t * (t.clamp(min=1e-8).log() - lg_.log_softmax(-1))).sum(-1)
        ev_ = F.binary_cross_entropy_with_logits(net.ev(h).float()[..., 0], t_ev, reduction="none") + t_ev * t_ev.clamp(min=1e-8).log() + (1 - t_ev) * (1 - t_ev).clamp(min=1e-8).log()
        l_hold = l_hold + ((ev_ + same(t_adv, net.adv(h).float()) + same(t_pl, net.place(h).float())) * lit).sum() / lit.sum().clamp(min=1.0)
    l_adv = l_ev = zero
    if "adv" in bt:
        adv = bt["adv"][:, :T].long()
        on = (adv[..., 0] >= 0) & (pos > 0)
        if int(on.sum()):
            lpa = net.adv(h[on]).float().log_softmax(-1)
            codes = adv[on]
            ok_ = (codes >= 0).float()
            l_adv = -((lpa.gather(-1, codes.clamp(0, NMOVE - 1)) * ok_).sum(-1) / ok_.sum(-1)).mean()
        st["adv_rows"] = float(on.sum())
    l_q = zero
    if "att" in bt:
        att = bt["att"][:, P:T].long()
        onq = (att >= 0) & valid[:, P:T]
        if int(onq.sum()):
            ai = att[onq]
            qi = torch.where(ai >= OWN, torch.full_like(ai, NQ - 1), ai & (2 * NMOVE - 1))
            qo = net.q(hd[onq]).float()
            qv = qo.gather(-1, qi[:, None])[:, 0] + qo[:, NQ]
            l_q = F.huber_loss(qv, symlog(G[:, P:][onq]), delta=1.0)
        st["q_rows"] = float(onq.sum())
    if evl is not None:
        on = (evl >= 0) & (evl != 1) & (pos > 0)
        if int(on.sum()):
            l_ev = F.binary_cross_entropy_with_logits(net.ev(h[on]).float()[:, 0], (evl[on] > 1.5).float(), pos_weight=torch.tensor(2.0, device=dev))
        st |= {"ev_rows": float(on.sum()), "ev_pos": float(((evl > 1.5) & (pos > 0)).sum())}
    l_goal = l_gpi = zero
    if eg is not None:
        ok2 = gok[:, P:].float()
        go = net.gout(hm, eg[:, None].expand(-1, hm.shape[1], -1))
        ce = F.cross_entropy(go[..., NA:].float().reshape(-1, NG), gbin(dt[:, P:] / CHUNK).reshape(-1), reduction="none").view(B, -1)
        ni = torch.randint(P, T, (B, 8), device=dev, generator=gen)
        ng_ = net.gout(h[torch.arange(B, device=dev)[:, None], ni], en[:, None].expand(-1, 8, -1))[..., NA:].float()
        l_goal = (ce * ok2).sum() / ok2.sum().clamp(min=1.0) + F.cross_entropy(ng_.reshape(-1, NG), torch.full((B * 8,), NG - 1, device=dev))
        gm = ok2 * fresh
        with torch.no_grad():
            mid = (GEDGE[:-1] + GEDGE[1:]).to(dev) / 2
            ag = (GGAMMA ** mid[gbin(dt[:, P:] / CHUNK).clamp(max=NG - 2)] - reach(go[..., NA:].detach())) * gm
            wg, _ = centred(ag.reshape(-1), gm.reshape(-1), 0.05, 1.0)
            wg = wg.view(B, -1) * gm
            wg = wg * gm.sum() / wg.sum().clamp(min=1e-6)
        gl = net.gout(hd, eg.detach()[:, None].expand(-1, hm.shape[1], -1))[..., :NA]
        l_gpi = -(logp(gl, act[:, P:]) * wg).sum() / gm.sum().clamp(min=1.0)
        with torch.no_grad():
            st |= {"goal_rows": float(ok2.mean()), "reach_pos": float(reach(go[..., NA:])[ok2 > 0].mean()) if int(ok2.sum()) else 0.0, "reach_neg": float(reach(ng_).mean())}
    loss = (w.get("rec", 1.0) * l_rec + w.get("cons", 20.0) * l_cons + w.get("dec", 0.25) * l_dec + w.get("v", 1.0) * l_v + w.get("rew", 1.0) * l_rew
            + w.get("dead", 1.0) * l_dead + w.get("pain", 1.0) * l_pain + w.get("prog", 1.0) * l_prog + w.get("imag", 0.25) * l_ih + w.get("place", 0.5) * l_place
            + w.get("inv", 0.5) * l_inv + (w.get("pi", 10.0) * l_pi if pi_on else 0.0) + w.get("hold", 1.0) * l_hold + w.get("out", 1.0) * l_out + w.get("goal", 1.0) * l_goal
            + w.get("gpi", 1.0) * l_gpi + w.get("adv", 0.5) * l_adv + w.get("ev", 0.1) * l_ev + w.get("step", 0.0) * l_step + w.get("q", 1.0) * l_q
            + w.get("cf", 0.0) * l_cf + (l_ent if pi_on else 0.0))
    with torch.no_grad():
        st |= {"rec": float(l_rec), "cons": float(l_cons), "dec": float(l_dec), "v": float(l_v), "rew": float(l_rew), "dead": float(l_dead), "pain": float(l_pain),
               "prog": float(l_prog), "step": float(l_step), "imag": float(l_ih), "place": float(l_place), "inv": float(l_inv), "pi": float(l_pi), "hold": float(l_hold), "out": float(l_out),
               "goal": float(l_goal), "gpi": float(l_gpi), "adv": float(l_adv), "ev": float(l_ev), "q": float(l_q), "cf": float(l_cf), "ent": float(l_ent),
               "cf_acc": float(torch.stack(cf_acc).mean()) if cf_acc else 0.0, "conf_rows": float((conf > 0).sum()), "conf": float(conf.sum() / fresh.sum().clamp(min=1.0)),
               "won_rows": float((won * jm).sum()), "judged": float(jm.mean()), "fresh": float(fresh.mean()), "haz": float(haz[:, P:].mean())}
    return loss, st


def publish(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


class Health(nn.Module):
    def __init__(self, units=8):
        super().__init__()
        self.units = units
        self.register_buffer("gate", torch.zeros(()))
        self.net = nn.Sequential(nn.Conv2d(K, 32, 1), nn.SiLU(), nn.Conv2d(32, 32, 3, 1, 1), nn.SiLU(), nn.Flatten(), nn.Linear(GRID[0] * GRID[1] * 32, 128), nn.LayerNorm(128), nn.SiLU(),
                                 nn.Linear(128, units + 2))

    @torch.no_grad()
    def read(self, x):
        p = self.net((x.float() / 127.0).reshape(-1, *GRID, K).permute(0, 3, 1, 2)).float().softmax(-1)
        conf, lv = p[..., :-1].max(-1)
        return torch.where((p[..., -1] < 0.5) & (conf >= self.gate), lv, torch.full_like(lv, -1))


class Pain:
    def __init__(self, n, hold=3, need=3):
        self.hold, self.need = hold, need
        self.ring, self.ref = np.full((hold, n), -1, np.int16), np.full(n, -1, np.int16)

    def step(self, lv, first, dark):
        first = np.asarray(first, bool)
        self.ring[:, first], self.ref[first] = -1, -1
        self.ring = np.roll(self.ring, 1, 0)
        self.ring[0] = np.where(np.asarray(dark, bool), -1, lv)
        known = self.ring >= 0
        lvl = self.ring[known.argmax(0), np.arange(self.ring.shape[1])]
        same = self.ring == lvl
        stable = known.any(0) & (known.sum(0) >= self.need) & (same | ~known).all(0)
        self.ref = np.where(stable & (self.ref < 0), lvl, self.ref).astype(np.int16)
        drop, up = stable & (lvl < self.ref), stable & (lvl > self.ref)
        lost = np.where(drop, self.ref - lvl, 0).astype(np.int16)
        back = np.where(drop, self.hold - 1 - same[::-1].argmax(0), 0)
        self.ref = np.where(drop | up, lvl, self.ref).astype(np.int16)
        return lost, back


def spread(pos, vals, lit, key, gap=120, near=25, jump=12.0):
    p, v = np.asarray(pos, np.int64), np.asarray(vals, np.float32)
    o = np.argsort(p, kind="stable")
    p, v = p[o], v[o]
    lit, key = np.asarray(lit, bool), np.asarray(key)
    L = len(lit)
    cut = np.r_[0, np.cumsum(key[1:] != key[:-1])]
    out_p, out_v = [], []

    def hold(a, lo, hi):
        m = np.arange(max(lo, 0), min(hi, L - 1) + 1)
        m = m[lit[m] & (cut[m] == cut[a]) & (m != a)]
        out_p.append(m)
        out_v.append(np.full(len(m), v[k_of[a]], np.float32))

    k_of = {int(a): k for k, a in enumerate(p)}
    for k, a in enumerate(p):
        if not (0 <= a < L) or not lit[a]:
            continue
        prev = p[k - 1] if k > 0 else None
        nxt = p[k + 1] if k + 1 < len(p) else None
        if nxt is not None and 0 <= nxt < L and lit[nxt] and cut[nxt] == cut[a] and nxt - a <= gap and abs(float(v[k + 1] - v[k])) <= jump:
            m = np.arange(a + 1, nxt)
            m = m[lit[m]]
            out_p.append(m)
            out_v.append((v[k] + (v[k + 1] - v[k]) * (m - a) / (nxt - a)).astype(np.float32))
        else:
            hold(a, a + 1, min(a + near, (a + nxt) // 2 if nxt is not None else a + near))
        linked = prev is not None and 0 <= prev < L and lit[prev] and cut[prev] == cut[a] and a - prev <= gap and abs(float(v[k] - v[k - 1])) <= jump
        if not linked:
            hold(a, max(a - near, (prev + a) // 2 + 1 if prev is not None else a - near), a - 1)
    if not out_p:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    return np.concatenate(out_p).astype(np.int64), np.concatenate(out_v).astype(np.float32)


def densify(ring, by_seg=False):
    n_fill = 0
    lo = ring.lo()
    rows = np.arange(lo, ring.t)
    if not len(rows):
        return 0
    k = rows % ring.c
    for b in range(ring.n):
        rt = ring.rt[k, b].astype(np.float32)
        on = np.flatnonzero(np.isfinite(rt))
        if not len(on):
            continue
        key = ring.lid[k, b].astype(np.int64) * (1 << 20) + (ring.seg[k, b].astype(np.int64) if by_seg else 0)
        pos, val = spread(on, rt[on], ring.lit[k, b], key)
        ring.rt[k[pos], b] = val.astype(np.float16)
        n_fill += len(pos)
    return n_fill


def keep(res, ring, lo, hi, i):
    lo, hi = max(int(lo), ring.lo()), min(int(hi), ring.t - 1)
    k = np.arange(lo, hi + 1) % ring.c
    m = len(k)
    if m < 50 or m >= res.c // 4:
        return 0
    dst = (res.t + np.arange(m)) % res.c
    res.jd[dst, 0] = False
    for name in ("x", "a", "r", "G", "cnt", "pain", "f", "dead", "h", "lit", "mode", "lid", "tg", "sc", "pp", "rt", "adv", "ev", "pl", "kw", "vp", "mem", "att", "won", "wp", "gid", "achieved", "unreceived", "objective"):
        getattr(res, name)[dst, 0] = getattr(ring, name)[k, i]
    res.source_row[dst, 0] = np.arange(lo, hi + 1)
    res.seg[dst, 0] = int(res.meta[2]) + 1
    res.f[dst[0], 0] = True
    res.jd[dst[:-1], 0] = True
    res.meta[2] += 1
    res.t = res.t + m
    return m


def res_windows(res, rng, B, T, tries=16):
    out = []
    for _ in range(tries):
        if res.t - res.lo() < T + 1:
            return None
        s = rng.integers(res.lo(), res.t - T, B * 2)
        ok = res.seg[s % res.c, 0] == res.seg[(s + T) % res.c, 0]
        out += list(s[ok])
        if len(out) >= B:
            break
    return (np.array(out[:B]), np.zeros(min(B, len(out)), int)) if len(out) >= B else None


class Frontier:
    def __init__(self, cap=4096, q=0.1, floor=0.05):
        self.cap, self.q, self.floor = cap, q, floor
        self.x = np.zeros((cap, *GRID, K), np.int8)
        self.prog = np.zeros(cap, np.float32)
        self.rt = np.full(cap, -np.inf, np.float32)
        self.star, self.lay, self.pl = np.zeros(cap, np.int16), np.zeros(cap, np.int16), np.full(cap, -1, np.int16)
        self.mile = np.full(cap, -1, np.int32)
        self.yld, self.tgw = np.zeros(cap, np.float32), np.zeros(cap, np.float32)
        self.won, self.tight = np.zeros(cap, bool), np.zeros(cap, bool)
        self.visits, self.tries, self.hits, self.born, self.ntry = (np.zeros(cap, np.int64) for _ in range(5))
        self.n, self.delta, self.wide, self.fine, self.e, self.ready = 0, 0.9, 0.8, 0.95, None, False
        self.q_fine, self.hi = 0.0, np.inf
        self.att, self.kinds, self.moves, self.pmoves, self.mplaces = {}, {}, {}, {}, []

    def score(self, rank=True):
        n = self.n
        r = (np.argsort(np.argsort(self.prog[:n], kind="stable"), kind="stable") + 1) / n
        return ((np.exp((r - 1.0) / self.q) if rank else 1.0) * (1.0 + self.hits[:n]) / (2.0 + self.tries[:n]) / np.sqrt(1.0 + self.visits[:n])
                * (1.0 + 4.0 * np.maximum(self.yld[:n], 0.0)) / np.sqrt(1.0 + self.ntry[:n] / 50.0))

    def gains(self, now, reach, floor=0.05):
        return np.asarray(reach, np.float64)[:self.n] * (np.maximum(self.prog[:self.n] - float(now), 0.0) + floor)

    def pick(self, rng, w=None, mile=None, share=0.0, layer=None, places=(), rank=True, allow=None, reach_frac=0.0):
        if not self.n:
            return -1
        s = self.score(rank) * (1.0 if w is None else np.asarray(w, np.float64)[:self.n])
        on = np.ones(self.n, bool) if layer is None else self.lay[:self.n] == int(layer)
        if not on.any():
            return -1
        if mile is not None and (mile == "any" or int(mile) >= 0) and share > 0 and rng.random() < share:
            named = (self.mile[:self.n] >= 0) if mile == "any" else (self.mile[:self.n] == int(mile))
            tg = on & (self.tgw[:self.n] > 0) & (np.isin(self.mile[:self.n], list(allow)) if allow else True)
            if tg.any() and (s * self.tgw[:self.n])[tg].sum() > 0 and s[tg].max() >= reach_frac * s[on].max():
                p = np.where(tg, s * self.tgw[:self.n], 0.0)
                return int(rng.choice(self.n, p=p / p.sum()))
            if places:
                named = named | np.isin(self.pl[:self.n], list(places))
            mm = on & named
            if mm.any() and s[mm].sum() > 0:
                p = np.where(mm, s, 0.0)
                return int(rng.choice(self.n, p=p / p.sum()))
        s = np.where(on, s, 0.0)
        tot = s.sum()
        p = ((1.0 - self.floor) * s / tot if tot > 0 else np.zeros(self.n)) + self.floor * on / on.sum()
        return int(rng.choice(self.n, p=p / p.sum()))

    def choose_in(self, rng, w, mask):
        if not self.n:
            return -1
        s = self.score(False) * (1.0 if w is None else np.asarray(w, np.float64)[:self.n])
        m = np.asarray(mask, bool)[:self.n] & (s > 0)
        if not m.any():
            return -1
        p = np.where(m, s * np.where(self.tgw[:self.n] > 0, self.tgw[:self.n], 1.0), 0.0)
        return int(rng.choice(self.n, p=p / p.sum()))

    def forget(self, j):
        for c in self.kinds.pop(j, set()):
            self.att.pop((j, c), None)
        self.moves.pop(j, None)
        self.mile[j], self.pl[j], self.yld[j], self.ntry[j], self.rt[j], self.tgw[j], self.won[j], self.tight[j] = -1, -1, 0.0, 0, -np.inf, 0.0, False, False

    def record(self, j, c, body, r0, r1, o, born, cap=256):
        if j < 0 or j >= self.n or int(self.born[j]) != int(born):
            return False
        a = self.att.setdefault((j, int(c)), [0, []])
        a[0] += 1
        a[1] = (a[1] + [(int(body), int(r0), int(r1), float(o))])[-16:]
        ks = self.kinds.setdefault(j, set())
        ks.add(int(c))
        if sum(self.att[(j, k)][0] for k in ks) >= cap:
            for k in ks:
                self.att[(j, k)][0] //= 2
        self.ntry[j] += 1
        self.yld[j] = max(float(np.mean([r[3] for r in self.att[(j, k)][1]])) for k in ks)
        return True

    def outcomes(self, ring, j, c, after=5):
        out = []
        for b, r0, r1, o in self.att.get((j, int(c)), [0, []])[1]:
            if ring is not None and ring.lo() <= r0 < ring.t:
                out.append(own_pay(ring, r0, min(r1 + after, ring.t - 1), b))
            else:
                out.append(float(o))
        return out

    def baseline(self, ring, j):
        v = [o for k in self.kinds.get(j, ()) for o in self.outcomes(ring, j, k)]
        return float(np.mean(v)) if v else 0.0

    @torch.no_grad()
    def advice(self, j, e, place=-1):
        if self.moves.get(j):
            return self.moves[j]
        ks = [k for k in self.moves if k < self.n and self.moves[k] and (not 0 <= j < self.n or self.lay[k] == self.lay[j])]
        if ks:
            s = self.e[torch.as_tensor(ks, device=self.e.device)] @ e.float()
            k = int(s.argmax())
            if float(s[k]) >= self.wide:
                return self.moves[ks[k]]
        if place is not None and int(place) >= 0 and self.pmoves.get(int(place)):
            return self.pmoves[int(place)]
        return []

    def advise(self, j, codes, most=8, place=-1, mile=-1):
        codes = [int(c) for c in codes]
        if 0 <= j < self.n and codes:
            self.moves[j] = list(dict.fromkeys(codes + self.moves.get(j, [])))[:most]
            if mile >= 0:
                self.mile[j] = mile
        if place is not None and int(place) >= 0 and codes:
            self.pmoves[int(place)] = list(dict.fromkeys(codes + self.pmoves.get(int(place), [])))[:most]

    def note(self, j, ring, most=8):
        if j is None or not 0 <= j < self.n:
            return ""
        rows = sorted(((self.att[(j, c)][0], c, max(self.outcomes(ring, j, c) or [0.0])) for c in self.kinds.get(j, ())), reverse=True)[:most]
        return "; ".join(f"{move_name(c)}: {n} tries, best pay {b:+.2f}" for n, c, b in rows)

    def evict(self):
        s = self.score()
        key = self.prog[:self.n]
        s[key >= np.quantile(key, 1.0 - self.q)] = np.inf
        s[(self.mile[:self.n] >= 0) | (self.tgw[:self.n] > 0)] = np.inf
        return int(np.argmin(s))

    @torch.no_grad()
    def pin(self, e, x, prog, star, t, layer=0, place=-1, w=1.0, mile=-1, won=False):
        if self.e is None or self.e.shape[1] != e.shape[-1]:
            self.e = torch.zeros(self.cap, e.shape[-1], device=e.device)
        e = e.reshape(-1).float()
        j = -1
        if self.n:
            s = self.e[:self.n] @ e
            other = (self.tgw[:self.n] > 0) & (self.mile[:self.n] >= 0) & (self.mile[:self.n] != int(mile))
            s = torch.where(torch.as_tensor((self.lay[:self.n] == int(layer)) & ~other, device=s.device), s, torch.full_like(s, -2.0))
            k = int(s.argmax())
            if float(s[k]) >= self.fine:
                j = k
        if j < 0:
            j = self.n if self.n < self.cap else self.evict()
            self.forget(j)
            self.visits[j], self.tries[j], self.hits[j], self.born[j], self.ntry[j] = 0, 0, 0, t, 0
            self.n = max(self.n, j + 1)
        self.x[j], self.e[j], self.prog[j], self.rt[j], self.star[j], self.lay[j] = x, e, float(prog), float(prog), int(star), int(layer)
        if place is not None and int(place) >= 0:
            self.pl[j] = int(place)
        self.tgw[j], self.mile[j] = max(float(self.tgw[j]), float(w)), int(mile)
        self.won[j] = self.won[j] or bool(won)
        return int(j)

    def tried(self, g):
        if self.tries[g] >= 16:
            self.tries[g] //= 2
            self.hits[g] //= 2
        self.tries[g] += 1

    @torch.no_grad()
    def see(self, e, x, prog, star, t, count=True, layer=None, place=None):
        if self.e is None or self.e.shape[1] != e.shape[1]:
            self.e = torch.zeros(self.cap, e.shape[1], device=e.device)
        out = np.full(len(x), -1)
        lay = np.zeros(len(x), np.int16) if layer is None else np.broadcast_to(np.asarray(layer), (len(x),)).astype(np.int16)
        for i in range(len(x)):
            p = float(prog[i])
            plc = int(place[i]) if place is not None else -1
            fine_now = self.q_fine > 0 and p >= self.hi
            if self.n:
                s = self.e[:self.n] @ e[i].float()
                s = torch.where(torch.as_tensor(self.lay[:self.n] == lay[i], device=s.device), s, torch.full_like(s, -2.0))
                need = torch.as_tensor(np.where(self.tight[:self.n] | fine_now, self.fine, self.delta), device=s.device, dtype=s.dtype)
                j = int((s - need).argmax())
                if float(s[j] - need[j]) >= 0:
                    if self.tgw[j] > 0:
                        self.visits[j] += int(count)
                    elif count:
                        self.visits[j] += 1
                        self.prog[j] = 0.9 * self.prog[j] + 0.1 * p
                        if plc >= 0:
                            self.pl[j] = plc
                    else:
                        self.prog[j] = 0.5 * self.prog[j] + 0.5 * p
                        if p > self.rt[j]:
                            self.x[j], self.e[j], self.rt[j] = x[i], e[i].float(), p
                        if plc >= 0:
                            self.pl[j] = plc
                    self.star[j] = max(int(self.star[j]), int(star[i]))
                    out[i] = j
                    continue
            j = self.n if self.n < self.cap else self.evict()
            self.forget(j)
            self.x[j], self.prog[j], self.star[j], self.e[j], self.lay[j], self.pl[j], self.tight[j] = x[i], p, star[i], e[i].float(), lay[i], plc, fine_now
            self.rt[j] = -np.inf if count else p
            self.visits[j], self.tries[j], self.hits[j], self.born[j], self.ntry[j] = int(count), 0, 0, t, 0
            self.n = max(self.n, j + 1)
            out[i] = j
        return out

    @torch.no_grad()
    def refresh(self, net, dev, ring=None, rng=None, span=50, fine=10):
        if self.n:
            e = torch.cat([net.gemb(torch.as_tensor(self.x[i:min(i + 512, self.n)], device=dev)).float() for i in range(0, self.n, 512)])
            self.e = torch.zeros(self.cap, e.shape[1], device=dev)
            self.e[:self.n] = F.normalize(e, dim=-1)
        if ring is not None and rng is not None and ring.t - ring.lo() > 8 * span:
            r = rng.integers(ring.lo(), ring.t - 2 * span, 512)
            b = rng.integers(0, ring.n, 512)
            ok = (ring.lid[r % ring.c, b] == ring.lid[(r + 2 * span) % ring.c, b]) & ring.lit[r % ring.c, b] & ring.lit[(r + fine) % ring.c, b] & ring.lit[(r + span) % ring.c, b] \
                & ring.lit[(r + 2 * span) % ring.c, b]
            if ok.sum() >= 64:
                e0, ef, e1, e2 = (F.normalize(net.gemb(torch.as_tensor(ring.x[(r[ok] + d) % ring.c, b[ok]], device=dev)).float(), dim=-1) for d in (0, fine, span, 2 * span))
                self.delta, self.wide, self.fine, self.ready = float((e0 * e1).sum(-1).median()), float((e0 * e2).sum(-1).median()), float((e0 * ef).sum(-1).median()), True
        self.hi = float(np.quantile(self.prog[:self.n], 1.0 - self.q_fine)) if self.q_fine > 0 and self.n >= 20 else np.inf

    @torch.no_grad()
    def nearest(self, e, layer=None):
        if not self.n:
            return np.full(len(e), -1)
        s = self.e[:self.n] @ e.float().T
        if layer is not None:
            mask = torch.as_tensor(self.lay[:self.n][:, None] == np.broadcast_to(np.asarray(layer), (len(e),))[None], device=s.device)
            s = torch.where(mask, s, torch.full_like(s, -2.0))
        return s.argmax(0).cpu().numpy()

    def save(self, path, ring=None):
        n = self.n
        far = -10 ** 12
        att = [[j, c, a[0], [(r[0], far, far, v) for r, v in zip(a[1], self.outcomes(ring, j, c))] if ring is not None else [(r[0], far, far, r[3]) for r in a[1]]]
               for (j, c), a in self.att.items()]
        np.savez(path, x=self.x[:n], prog=self.prog[:n], rt=self.rt[:n], star=self.star[:n], lay=self.lay[:n], pl=self.pl[:n], mile=self.mile[:n], yld=self.yld[:n], tgw=self.tgw[:n], won=self.won[:n], tight=self.tight[:n], visits=self.visits[:n],
                 tries=self.tries[:n], hits=self.hits[:n], born=self.born[:n], ntry=self.ntry[:n], delta=self.delta, wide=self.wide, fine=self.fine, att=json.dumps(att),
                 moves=json.dumps({str(j): m for j, m in self.moves.items()}), pmoves=json.dumps({str(p): m for p, m in self.pmoves.items()}), mplaces=json.dumps([int(p) for p in self.mplaces]))

    def load(self, path):
        with np.load(path) as z:
            n = min(len(z["prog"]), self.cap)
            for k in ("x", "prog", "rt", "star", "lay", "pl", "mile", "yld", "tgw", "won", "tight", "visits", "tries", "hits", "born", "ntry"):
                if k in z.files:
                    getattr(self, k)[:n] = z[k][:n]
            if "tgw" not in z.files:
                self.mile[:n] = -1
            self.n, self.delta, self.ready = n, float(z["delta"]), True
            self.wide = float(z["wide"]) if "wide" in z.files else self.delta - 0.1
            self.fine = float(z["fine"]) if "fine" in z.files else min(0.99, self.delta + 0.05)
            self.att, self.kinds, self.moves, self.pmoves = {}, {}, {}, {}
            for j, c, cnt, rows in json.loads(str(z["att"])) if "att" in z.files else []:
                if j < n:
                    self.att[(j, c)] = [cnt, [tuple(r) for r in rows]]
                    self.kinds.setdefault(j, set()).add(c)
            self.moves = {int(j): m for j, m in json.loads(str(z["moves"])).items() if int(j) < n} if "moves" in z.files else {}
            self.pmoves = {int(p): m for p, m in json.loads(str(z["pmoves"])).items()} if "pmoves" in z.files else {}
            self.mplaces = [int(p) for p in json.loads(str(z["mplaces"]))] if "mplaces" in z.files else []


def move_code(steps, still=False):
    steps = [int(s) & 7 for s in steps if int(s) & 7][:3]
    return sum(s << (3 * i) for i, s in enumerate(steps)) | (STILLBIT if still else 0)


def move_steps(c):
    c, out = int(c) & (STILLBIT - 1), []
    while c:
        out.append(c & 7)
        c >>= 3
    return out


def move_still(c):
    return bool(int(c) & STILLBIT)


def move_quick(c):
    return bool(int(c) & TEMPO) and len(move_steps(c)) > 1


def move_name(c):
    if int(c) == OWN:
        return "own"
    if int(c) >= WANDER:
        return "wander" if int(c) == WANDER else f"wander, stick {int(c) - WANDER - 1}"
    s = " then ".join("+".join(b for j, b in enumerate("ABZ") if s >> j & 1) for s in move_steps(c)) or "no press"
    return s + (", stick still" if move_still(c) else "") + (", quick" if move_quick(c) else "")


def schedules(c, n, k, rng, tail=3):
    st, still, quick = move_steps(c), move_still(c), move_quick(c)
    out = np.zeros((n, k, MOVE + 1), np.uint8)
    for r in range(n):
        for tries in range(2):
            t, at = (int(rng.integers(0, 3)) if not quick else 0, []) if tries == 0 else (0, [])
            for i, s in enumerate(st):
                hold = int(rng.integers(1, 3)) if tries == 0 and not quick else 1
                at.append((t, hold, s))
                same = i + 1 < len(st) and st[i + 1] == s
                t += hold + (int(rng.integers(0, 3)) if tries == 0 and not quick else 0) + same
            if not at or at[-1][0] + at[-1][1] <= k:
                break
        end = 0
        for t, hold, s in at:
            out[r, t:min(k, t + hold), :MOVE] = [(s >> j) & 1 for j in range(MOVE)]
            end = max(end, min(k, t + hold))
        out[r, :end if still else 0, MOVE] = 1
        out[r, end:min(k, end + tail), MOVE] = 1
    return out


def q_index(c):
    return NQ - 1 if int(c) >= OWN else int(c) & (2 * NMOVE - 1)


def micro_codes(p0, p1, has1):
    bits = lambda p: p[:, 1].astype(np.int64) | p[:, 2].astype(np.int64) << 1 | p[:, 3].astype(np.int64) << 2
    b0, b1 = bits(p0), np.where(has1, bits(p1), 0)
    two = (b0 > 0) & (b1 > 0) & (b1 != b0)
    still = (p0[:, 0] == STILL) & (~two | (p1[:, 0] == STILL))
    return np.where(two, b0 | b1 << 3 | TEMPO, b0) | np.where(still, STILLBIT, 0)


@torch.no_grad()
def q_ready(net, h, adv_min, q_go):
    ap = net.adv(h).float().softmax(-1).cpu().numpy()
    qa = net.q(h).float().cpu().numpy()
    return np.array([max(qa[i, q_index(c)] for c in move_prior([int(c) for c in np.argsort(-ap[i])[:4] if c and ap[i, c] >= adv_min])) > q_go
                     for i in range(len(ap))])


def pick_move(prior, qrow, rng, mix=0.5, temp=0.2):
    ks = sorted(prior)
    q = np.array([qrow[q_index(k)] for k in ks], np.float64)
    pq = np.exp((q - q.max()) / temp)
    p0 = np.array([prior[k] for k in ks], np.float64)
    p = (1.0 - mix) * pq / pq.sum() + mix * p0 / p0.sum()
    return ks[int(rng.choice(len(ks), p=p / p.sum()))]


def move_prior(terra, floor=0.02, trust=0.9, wander=False):
    pr = {}
    add = lambda c, v: pr.__setitem__(c, pr.get(c, 0.0) + v)
    rk = [1.0 / (1 + r) for r in range(len(terra))]
    for c, wr in zip(terra, rk):
        vs = [c] if move_still(c) or not move_steps(c) else [c, c | STILLBIT]
        vs = vs + [v | TEMPO for v in vs] if len(move_steps(c)) > 1 else vs
        for v in vs:
            add(v, trust * wr / sum(rk) / len(vs))
    add(OWN, (1.0 - trust) if terra else 1.0)
    for c in BASIC:
        add(c, floor)
        add(c | STILLBIT, floor / 2)
    if wander:
        add(WANDER, floor * len(BASIC))
    s = sum(pr.values())
    return {c: v / s for c, v in pr.items()}


class Way:
    def __init__(self, n, d, cap=400_000):
        self.n, self.c, self.cap = n, max(cap // n, 64), cap
        self.h, self.pad = np.zeros((self.c, n, d), np.float16), np.zeros((self.c, n, CHUNK, 1 + NB), np.uint8)
        self.life, self.at, self.lay = np.full((self.c, n), -1, np.int64), np.zeros((self.c, n), np.int64), np.zeros((self.c, n), np.int16)
        self.lit, self.won, self.dead, self.r = np.zeros((self.c, n), bool), np.zeros((self.c, n), bool), np.zeros((self.c, n), bool), np.zeros((self.c, n), np.float32)
        self.t, self.played, self.past, self.reads, self.job, self.due, self.owed, self.loads, self.vr, self.qr, self.rst = 0, 0, [], {}, None, set(), [], 0, None, None, {}

    def add(self, h, pad, life, lay, lit, tick):
        k = self.t % self.c
        self.h[k], self.pad[k], self.life[k], self.lay[k], self.lit[k], self.at[k], self.won[k], self.dead[k], self.r[k] = h, pad, life, lay, lit, tick, False, False, 0.0
        self.t += 1
        self.played += int(np.sum(lit))
        owed, self.owed = self.owed, []
        for p in owed:
            self.pay(*p)

    def pay(self, tick, i, v, death=False):
        m = min(self.t, 200)
        ks = (self.t - 1 - np.arange(m)) % self.c
        if not m or tick >= self.at[ks[0], i] + CHUNK:
            self.owed.append((tick, i, v, death))
            return
        ks = ks[self.at[ks, i] <= tick]
        ks = ks[self.lit[ks, i] & (self.life[ks, i] == self.life[ks[0], i])] if len(ks) else ks
        if len(ks):
            self.r[ks[0], i] += v
            self.dead[ks[0], i] |= bool(death)

    def ring(self, i):
        m = min(self.t, self.c)
        ks = (self.t - m + np.arange(m)) % self.c
        return ks[self.lit[ks, i] & ~self.won[ks, i]], ks

    def chain(self, ks, i, end=-1):
        pos = (ks - self.t) % self.c
        return {"h": self.h[ks, i].copy(), "pad": self.pad[ks, i].copy(), "life": self.life[ks, i].copy(), "lay": self.lay[ks, i].copy(), "r": self.r[ks, i].copy(), "dead": self.dead[ks, i].copy(),
                "link": np.r_[(np.diff(pos) == 1) & (np.diff(self.life[ks, i]) == 0), False], "end": int(end)}

    def success(self, i, tick):
        ks = self.ring(i)[0]
        ks = ks[self.at[ks, i] <= tick]
        if not len(ks):
            return 0
        ks = ks[self.life[ks, i] == self.life[ks[-1], i]]
        self.past.append(self.chain(ks, i, tick - self.at[ks[-1], i]))
        self.won[ks, i] = True
        return len(ks)

    def chains(self):
        return [self.chain(self.ring(i)[0], i) for i in range(self.n)] + self.past

    def rows(self, lay=None):
        parts, base = [], 0
        for c in self.chains():
            m = np.ones(len(c["lay"]), bool) if lay is None else c["lay"] == lay
            if not m.any():
                continue
            pos = np.flatnonzero(m)
            link = c["link"][pos] & np.r_[np.diff(pos) == 1, False]
            end = np.full(len(pos), -1, np.int64)
            if c["end"] >= 0:
                end[-1] = c["end"]
            life = c["life"][pos] - c["life"][pos].min()
            parts.append((c["h"][pos], c["pad"][pos], base + life, link, np.full(len(pos), c["end"] >= 0), end, c["r"][pos], c["dead"][pos], c["life"][pos]))
            base += int(life.max()) + 1
        return [np.concatenate([p[j] for p in parts]) for j in range(9)] if parts else None

    @torch.no_grad()
    def val_fit(self, net, dev, data, dyns, k=10, steps=0, bs=4096, lr=3e-4, star=50.0, tau=0.9):
        import copy
        H, P, link, end, r, dead = data[0], data[1], data[3], data[5], data[6], data[7]
        N = len(H)
        if N < 64 or not steps:
            return None
        rr, G, g3 = r + np.where(end >= 0, star * GAMMA ** np.maximum(end, 0), 0.0), np.zeros(N, np.float32), GAMMA ** CHUNK
        on = link & ~dead & (end < 0)
        for i in range(N - 1, -1, -1):
            G[i] = rr[i] + (g3 * G[i + 1] if on[i] else 0.0)
        run = np.r_[0, np.cumsum(link)]
        ok = torch.as_tensor(np.flatnonzero(run[np.minimum(np.arange(N) + k, N)] - run[np.arange(N)] == k), device=dev)
        Hd, Pd, y, th = torch.as_tensor(H).to(dev), torch.as_tensor(P[:, 0]).to(dev), torch.as_tensor(G, device=dev), TwoHot().to(dev)
        lg = lambda m, x: m(x).view(*x.shape[:-1], 2, BINS)
        vh = copy.deepcopy(net.v).float().train()
        opt = torch.optim.AdamW(vh.parameters(), lr=lr, weight_decay=0.01)
        g = torch.Generator(device=dev).manual_seed(N)
        with torch.enable_grad():
            for _ in range(steps):
                i = torch.randint(0, N, (bs,), device=dev, generator=g)
                o = lg(vh, Hd[i].float())
                w = torch.where(y[i][:, None] > th.mean(o).detach(), tau, 1 - tau)
                loss = l_v = (w * th.loss(o, y[i][:, None].expand(-1, 2))).mean()
                if len(ok):
                    j = ok[torch.randint(0, len(ok), (bs // 4,), device=dev, generator=g)]
                    n = int(torch.randint(1, k + 1, (1,), device=dev, generator=g))
                    with torch.no_grad():
                        h1 = h2 = Hd[j].float()
                        for s in range(n):
                            ach = pad32(Pd[j + s]).float().unsqueeze(1).expand(-1, CHUNK, -1)
                            h1, h2 = dyns[0](h1, ach), dyns[1](h2, ach)
                        pt = lg(vh, Hd[j + n].float()).softmax(-1)
                    loss = loss + 0.5 * sum(-(pt * lg(vh, x).log_softmax(-1)).sum(-1).mean() for x in (h1, h2))
                opt.zero_grad()
                loss.backward()
                opt.step()
        vm = torch.cat([th.mean(lg(vh, Hd[i:i + 65536].float())).mean(-1) for i in range(0, N, 65536)])
        return {kk: v.detach() for kk, v in vh.state_dict().items()}, {"value_rows": N, "value_loss": round(float(l_v), 5), "value_median": round(float(vm.median()), 4), "value_p99": round(float(vm.quantile(0.99)), 3),
                                                                      "value_max": round(float(vm.max()), 3), "return_max": round(float(G.max()), 3)}

    def held(self, data, k=10):
        P, link, end, r, dead = data[1], data[3], data[5], data[6], data[7]
        s, N = P[:, 0, 0].astype(np.int64), len(P)
        ok = np.isin(s, EDGE) & (P[:, :, 0] == P[:, :1, 0]).all(1)
        i, out = 0, []
        while i < N:
            if not ok[i]:
                i += 1
                continue
            pay, j, done = 0.0, 0, False
            while j < k and i + j < N and ok[i + j] and s[i + j] == s[i]:
                pay += GAMMA ** (CHUNK * j) * (r[i + j] + (50.0 * GAMMA ** max(end[i + j], 0) if end[i + j] >= 0 else 0.0))
                j += 1
                if dead[i + j - 1] or end[i + j - 1] >= 0:
                    done = True
                    break
                if not link[i + j - 1]:
                    j = -j
                    break
            if done or j == k:
                out.append((i, -1 if done else i + j, EDGE.index(int(s[i])), pay, abs(j)))
            i += max(abs(j), 1)
        return out

    @torch.no_grad()
    def run_fit(self, net, dev, data, dyns, k=10, steps=0, star=50.0, tau=0.99, bs=256, lr=1e-3):
        import copy
        import types
        runs = self.held(data, k)
        if len(runs) < bs or not steps:
            return None
        first = self.vr is None
        if first:
            self.vr = copy.deepcopy(net.v).float()
        v = self.val_fit(types.SimpleNamespace(v=self.vr), dev, data, dyns, k=k, steps=steps * (10 if first else 1), star=star, tau=tau)
        self.vr.load_state_dict(v[0])
        th, Hd = TwoHot().to(dev), torch.as_tensor(data[0]).to(dev)
        val = lambda x: th.mean(self.vr(x.float()).view(len(x), 2, BINS)).mean(-1)
        i0, i1 = torch.as_tensor([q[0] for q in runs], device=dev), torch.as_tensor([q[1] for q in runs], device=dev)
        stick = torch.as_tensor([q[2] for q in runs], device=dev)
        pay, n = torch.as_tensor([q[3] for q in runs], device=dev, dtype=torch.float32), torch.as_tensor([q[4] for q in runs], device=dev, dtype=torch.float32)
        y = symlog(pay + torch.where(i1 >= 0, GAMMA ** (CHUNK * n) * val(Hd[i1.clamp(min=0)]), torch.zeros_like(pay)) - val(Hd[i0]))
        mu, sd = Hd.float().mean(0), Hd.float().std(0) + 1e-4
        q = nn.ModuleDict({"hx": nn.Sequential(nn.Linear(Hd.shape[1], 128), nn.GELU(), nn.Dropout(0.3)), "out": nn.Bilinear(128, len(EDGE), 1), "base": nn.Linear(128, 1)}).to(dev)
        opt = torch.optim.AdamW(q.parameters(), lr=lr, weight_decay=0.1)
        g = torch.Generator(device=dev).manual_seed(len(runs))
        with torch.enable_grad():
            for _ in range(steps):
                b = torch.randint(0, len(runs), (bs,), device=dev, generator=g)
                z = q["hx"]((Hd[i0[b]].float() - mu) / sd)
                loss = F.huber_loss((q["out"](z, F.one_hot(stick[b], len(EDGE)).float()) + q["base"](z))[:, 0], y[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.qr = (q.eval(), mu, sd)
        return {"held_runs": len(runs), "held_run_loss": round(float(loss), 4), "held_runs_that_speak": round(float((y.abs() > 0.4).float().mean()), 4)} | {"run_" + kk: vv for kk, vv in v[1].items() if kk != "value_rows"}

    @torch.no_grad()
    def stick(self, h, rng, mix=0.5, temp=0.2):
        if self.qr is None:
            return int(rng.choice(EDGE))
        q, mu, sd = self.qr
        z = q["hx"]((h.float()[None] - mu) / sd).expand(len(EDGE), -1)
        v = (q["out"](z, torch.eye(len(EDGE), device=h.device)) + q["base"](z))[:, 0].double().cpu().numpy()
        p = np.exp((v - v.max()) / temp)
        p = (1.0 - mix) * p / p.sum() + mix / len(EDGE)
        return int(EDGE[int(rng.choice(len(EDGE), p=p / p.sum()))])

    @torch.no_grad()
    def dyn_fit(self, net, dev, data, k=10, steps=0, bs=1024, lr=1e-4):
        import copy
        H, P, link = data[0], data[1], data[3]
        run = np.r_[0, np.cumsum(link)]
        ok = np.flatnonzero(run[np.minimum(np.arange(len(H)) + k, len(H))] - run[np.arange(len(H))] == k)
        if len(ok) < bs or not steps:
            return None
        Hd, Pd = torch.as_tensor(H).to(dev), torch.as_tensor(P).to(dev)
        out, loss = {}, {}
        for name in ("dyn", "dyn2"):
            m = copy.deepcopy(getattr(net, name)).float().train()
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
            g = np.random.default_rng(len(H) + (name == "dyn2"))
            with torch.enable_grad():
                for _ in range(steps):
                    q = torch.as_tensor(ok[g.integers(0, len(ok), bs)], device=dev)
                    hh = Hd[q].float()
                    for j in range(k):
                        hh = m(hh, pad32(Pd[q + j]).float())
                    l_ = ((hh - Hd[q + k].float()) ** 2).mean()
                    opt.zero_grad()
                    l_.backward()
                    opt.step()
            out[name], loss[name] = {kk: v.detach() for kk, v in m.state_dict().items()}, round(float(l_), 5)
        return out, {"world_model_rows": int(len(ok)), "world_model_loss": loss}

    def start(self, dev, net, wm=0, val=0, runs=0, k=10, star=50.0):
        if self.job is not None and self.job.is_alive():
            return False
        data = self.rows()
        if data is None or len(data[0]) < 64:
            return False

        def run():
            import copy
            try:
                st = {"rows": len(data[0]), "lives_with_the_event": int((data[5] >= 0).sum()), "deaths": int(data[7].sum()), "pay": round(float(data[6].sum()), 2)}
                parts = {}
                w = self.dyn_fit(net, dev, data, k=k, steps=wm) if wm else None
                if w is not None:
                    parts, st = dict(w[0]), st | w[1]
                if val:
                    dyns = [copy.deepcopy(getattr(net, nm)).float().eval() for nm in ("dyn", "dyn2")]
                    for m, nm in zip(dyns, ("dyn", "dyn2")):
                        if nm in parts:
                            m.load_state_dict(parts[nm])
                    v = self.val_fit(net, dev, data, dyns, k=k, steps=val, star=star)
                    if v is not None:
                        parts["v"], st = v[0], st | v[1]
                self.reads[0] = (st | self.rst, parts)
                if val and runs:
                    self.rst = self.run_fit(net, dev, data, dyns, k=k, steps=runs, star=star) or {}
            except Exception as e:
                self.reads[0] = e
        self.job = threading.Thread(target=run, daemon=True)
        self.job.start()
        return True

    def save(self, path):
        other = [c for c in [c for c in self.past if c["end"] < 0] + [self.chain(self.ring(i)[0], i) for i in range(self.n)] if len(c["h"])]
        while len(other) > 1 and sum(len(c["h"]) for c in other) > self.cap:
            other.pop(0)
        cs = other + [c for c in self.past if c["end"] >= 0]
        np.savez(path, **{k: np.concatenate([c[k] for c in cs]) for k in ("h", "pad", "life", "lay", "link", "r", "dead")}, n=np.array([len(c["h"]) for c in cs]), end=np.array([c["end"] for c in cs]), played=self.played)

    def load(self, path):
        self.loads += 1
        with np.load(path) as z:
            off = np.r_[0, np.cumsum(z["n"])]
            arr = {k: z[k] for k in ("h", "pad", "life", "lay", "link")}
            arr["life"] = arr["life"] + (self.loads << 40)
            arr["r"] = z["r"] if "r" in z.files else np.zeros(len(arr["h"]), np.float32)
            arr["dead"] = z["dead"] if "dead" in z.files else np.zeros(len(arr["h"]), bool)
            self.past += [{k: v[a:b] for k, v in arr.items()} | {"end": int(e)} for a, b, e in zip(off[:-1], off[1:], z["end"])]
            self.played += int(z["played"])


class Read:
    def __init__(self, path, dev):
        z = torch.load(path, map_location=dev, weights_only=False)
        self.w, self.b, self.nets = None, 0.0, []
        if "nets" in z:
            self.mu, self.sd, self.cap, self.scale = z["mu"].float(), z["sd"].float(), float(z.get("cap", 1e9)), float(z.get("scale", 1.0))
            for s in z["nets"]:
                m = nn.Sequential(nn.Linear(s["0.weight"].shape[1], s["0.weight"].shape[0]), nn.GELU(), nn.Dropout(0.0), nn.Linear(s["3.weight"].shape[1], s["3.weight"].shape[0]), nn.GELU(),
                                  nn.Linear(s["5.weight"].shape[1], s["5.weight"].shape[0])).to(dev)
                m.load_state_dict(s)
                self.nets.append(m.eval())
        else:
            self.w, self.b = z["w"].float(), float(z["b"])

    @torch.no_grad()
    def __call__(self, h):
        h = h.float()
        if self.w is not None:
            return h @ self.w + self.b
        x = (h - self.mu) / self.sd
        return self.scale * torch.stack([m(x).float().clamp(-self.cap, self.cap).sum(-1) for m in self.nets]).mean(0)


TAPE = {"h": ((), np.float16), "pad": ((1 + NB,), np.uint8), "mu": ((NA,), np.float16), "rew": ((), np.float32), "lid": ((), np.int32), "fresh": ((), np.bool_),
        "lit": ((), np.bool_), "cut": ((), np.bool_), "ok": ((), np.bool_), "best": ((), np.float32)}
TAPE_KEYS = ("h", "pad", "mu", "rew", "lid", "fresh", "lit", "cut", "ok", "best")


class Tape:
    def __init__(self, path=None, n=0, d=0, cap=0, create=False, screen=None, language=None, award_pay=None, basis=None, reward=None):
        self.path = path
        if path is None or create:
            self.n, self.d, self.c = n, d, cap
            self.screen = dict(screen, recording=os.urandom(16).hex()) if screen is not None else None
            if path is not None:
                os.makedirs(path, exist_ok=True)
        else:
            m = json.load(open(os.path.join(path, "meta.json")))
            self.n, self.d, self.c = m["n"], m["d"], m["cap"]
            self.screen = m.get("screen")
            language = m.get("language")
            award_pay = m.get("award_pay")
            basis = m.get("basis")
            reward = m.get("reward")
        self.basis = basis
        self.reward = reward
        self.language = language
        self.award_pay = award_pay
        self.word = np.zeros((self.n, WORDS), np.float32)
        if language is not None:
            for i, name in enumerate(language["bodies"]):
                self.word[i] = language["embeddings"][name]
        def array(name, shape, dtype):
            if path is None:
                return np.zeros(shape, dtype)
            return np.lib.format.open_memmap(os.path.join(path, name + ".npy"), mode="w+" if create else "r+", dtype=dtype, shape=shape if create else None)
        for k, (s, dt) in TAPE.items():
            shape = (self.c, self.n) + ((self.d,) if k == "h" else s)
            setattr(self, k, array(k, shape, dt))
        self.won = array("won", (self.c, self.n), np.bool_) if path is None or create or os.path.isfile(os.path.join(path, "won.npy")) else None
        self.head = array("head", (1,), np.int64)
        if self.screen is not None:
            stride = self.screen["span"]
            if not 0 < stride < self.c or stride % CHUNK:
                raise ValueError("screen horizon must fit in the tape and span whole chunks")
            self.e = array("screen", ((self.c + stride - 1) // stride, self.n, self.d), np.float16)
            self.received = array("received", (self.c, self.n), np.bool_)
        if path is None or create:
            self.ok[:] = False
            if path is not None:
                temp = os.path.join(path, "meta.tmp")
                with open(temp, "w") as f:
                    json.dump({"n": n, "d": d, "cap": cap, "screen": self.screen, "language": language, "award_pay": award_pay, "basis": basis, "reward": reward}, f)
                os.replace(temp, os.path.join(path, "meta.json"))

    @property
    def t(self):
        return int(self.head[0])

    def live(self, t):
        return max(0, self.t - self.c + 1) <= t <= self.t

    def open(self, t):
        k = t % self.c
        self.rew[k], self.cut[k], self.ok[k] = 0.0, False, True
        if self.won is not None:
            self.won[k] = False

    def fill(self, t, h, pad, mu, fresh, lit, lid, best, *, observed=None, received=None, whole=None):
        k = t % self.c
        if received is not None:
            self.ok[k] &= received
        if self.screen is not None:
            if received is None:
                raise ValueError("a screen tape needs a receipt for its outgoing pad")
            self.received[k] = received if whole is None else whole
            stride = self.screen["span"]
            if t % stride == 0:
                if observed is None:
                    raise ValueError("missing observation at a screen horizon boundary")
                self.e[(t // stride) % len(self.e)] = observed
        self.h[k], self.pad[k], self.mu[k], self.fresh[k], self.lit[k], self.lid[k], self.best[k] = h, pad, mu, fresh, lit, lid, best
        self.head[0] = t + 1

    def screen_windows(self, cursor, lag, limit):
        span, head = self.screen["span"], self.t
        lo = max(cursor, head - self.c + 1, 0)
        starts = np.arange((lo + span - 1) // span * span, head - lag - span, span)
        if not len(starts):
            return cursor, None
        rows = (starts[:, None] + np.arange(span + 1)) % self.c
        lid = self.lid[rows]
        outgoing = rows[:, :-1]
        valid = (lid == lid[:, :1]).all(1) & self.lit[rows].all(1) & (self.received[outgoing] & self.ok[outgoing] & ~self.cut[outgoing]).all(1)
        window, body = np.nonzero(valid)
        if len(window) > limit:
            rng = np.random.default_rng([int(self.screen["recording"], 16), int(starts[0])])
            keep = rng.choice(len(window), limit, replace=False)
            window, body = window[keep], body[keep]
        if len(window) == 1:
            return int(starts[window[0]]), None
        batch = None
        if len(window) >= 2:
            anchor = starts[window] // span
            batch = (self.h[rows[window, 0], body], self.e[anchor % len(self.e), body], self.e[(anchor + 1) % len(self.e), body],
                     self.pad[rows[window, :-1], body[:, None]])
        if starts[0] < self.t - self.c + 1:
            return cursor, None
        return int(starts[-1] + span), batch

    def pay(self, t, i, v):
        if self.live(t):
            self.rew[t % self.c, i] += v
            return True
        return False

    def end(self, a, t, i, won=False):
        if not self.live(a):
            return False
        self.cut[a % self.c, i] = True
        if won and self.won is not None:
            self.won[a % self.c, i] = True
        if t > a:
            rows = np.arange(a + 1, t) % self.c
            self.ok[rows[self.lid[rows, i] == self.lid[a % self.c, i]], i] = False
        return True


def award_credit(rew, cut, lid, ok, won, award_pay=None, open_tail=False):
    marker = cut if won is None else won
    edge = ok[:-1] & ~cut[:-1] & (lid[1:] == lid[:-1])
    hit = np.r_[edge & marker[1:], open_tail and ok[-1] and not cut[-1]]
    stop = np.r_[~edge | cut[1:] | marker[1:], True]
    last = np.minimum.accumulate(np.where(stop, np.arange(len(cut)), len(cut))[::-1])[::-1]
    ordinary = np.where(marker, 0., rew) if award_pay is None or won is None else rew - np.asarray(award_pay, dtype=rew.dtype) * won
    return hit[last], ordinary.astype(np.float32)


def tape_windows(tapes, rng, B, T, P=EFF, lag=400):
    spans = []
    for tp in tapes:
        lo, hi = max(0, tp.t - tp.c + 1) + P, tp.t - lag - T - 1
        spans.append((lo, hi, max(0, hi - lo) * tp.n))
    w = np.array([s[2] for s in spans], np.float64)
    if w.sum() <= 0:
        return None
    k = rng.choice(len(tapes), size=B, p=w / w.sum())
    out = {key: [] for key in TAPE_KEYS}
    if any(tp.language is not None for tp in tapes):
        out.update(word=[], unbound=[], ordinary=[])
    for j in k:
        tp, (lo, hi, _) = tapes[j], spans[j]
        s, b = int(rng.integers(lo, hi)), int(rng.integers(tp.n))
        rows = np.arange(s - P, s + T + 1) % tp.c
        for key in TAPE_KEYS:
            out[key].append(getattr(tp, key)[rows, b])
        if "word" in out:
            out["word"].append(tp.word[b])
            unbound, ordinary = award_credit(*(out[key][-1] for key in ("rew", "cut", "lid", "ok")), tp.won[rows, b] if tp.won is not None else None, tp.award_pay)
            out["unbound"].append(unbound)
            out["ordinary"].append(ordinary)
    return {key: np.stack(v) for key, v in out.items()}


def logp_probs(pp, a):
    s, bits = a[..., 0].long(), (a[..., 1:1 + NB] > 0).float()
    ps = pp[..., :STICK].float().gather(-1, s.unsqueeze(-1)).squeeze(-1)
    b = pp[..., STICK:].float()
    return ps.clamp(min=1e-6).log() + (bits * b.clamp(min=1e-6).log() + (1 - bits) * (1 - b).clamp(min=1e-6).log()).sum(-1)


def entropy(logits):
    p, b = policy(logits)
    return -(p * p.log()).sum(-1) - (b * b.log() + (1 - b) * (1 - b).log()).sum(-1)


@torch.no_grad()
def vtrace(v, r, disc, rho, lam=0.95, rho_bar=1.0, c_bar=1.0):
    rc, cc = rho.clamp(max=rho_bar), lam * rho.clamp(max=c_bar)
    delta = rc * (r + disc * v[:, 1:] - v[:, :-1])
    vs = v[:, :-1] + discounted_sum(delta, disc * cc)
    return vs, r + disc * torch.cat([vs[:, 1:], v[:, -1:]], 1) - v[:, :-1]


def rl_batch(bt, dev):
    return {k: torch.as_tensor(v).to(dev, non_blocking=True) for k, v in bt.items()}


def replay_policy(net, bt, P, history, credit=False):
    state = bt["h"][:, P:].float()
    word = bt.get("word")
    conditioned = state
    if word is not None:
        goal = net.say(word.float())[:, None]
        if credit and "unbound" in bt:
            goal = torch.where(bt["unbound"][:, P:, None], goal.detach(), goal)
        conditioned = state + goal
    gid = None
    if word is not None and len(net.steer_task_edges):
        matches = (word[:, None] == net.words[:len(net.steer_task_read) - 1]).all(-1) & word.any(-1, keepdim=True)
        gid = torch.where(matches.any(-1), matches.long().argmax(-1), -1)[:, None].expand_as(state[:, :-1, 0])
    lg = policy_logits(net, state[:, :-1], conditioned[:, :-1], history, bt["pad"][:, P - 1:-2], gid)
    return lg, conditioned


def rl_parts(net, th, bt, P, gamma):
    h, pad = bt["h"], bt["pad"]
    L = h.shape[1]
    T = L - P - 1
    bits = (pad[..., 1:1 + NB] > 0).float()
    ef = bits.unfold(1, EFF, 1)[:, P - EFF:P - EFF + T].transpose(-1, -2).flatten(-2)
    lg, conditioned = replay_policy(net, bt, P, ef, credit=True)
    hs = conditioned[:, :-1]
    vlg, v = net.critic(conditioned, bt["best"][:, P:].float(), th)
    a = pad[:, P:P + T]
    lp = logp(lg, a)
    lid, cut = bt["lid"], bt["cut"]
    same = lid[:, P + 1:P + T + 1] == lid[:, P:P + T]
    f = bt["fresh"][:, P:P + T] & bt["lit"][:, P:P + T]
    valid = bt["ok"][:, P:P + T] & ~cut[:, P:P + T] & same
    r = bt["rew"][:, P + 1:P + T + 1].float() * same
    disc = gamma * (same & ~cut[:, P + 1:P + T + 1]).float()
    return dict(hs=hs, ef=ef, lg=lg, vlg=vlg, v=v, a=a, lp=lp, f=f, valid=valid, r=r, disc=disc)


def word_policy_loss(net, bt, P, q, weight):
    if not bool(weight.any()):
        return q["lp"].new_zeros(())
    lg, _ = replay_policy(net, bt, P, q["ef"])
    return -(weight * (logp(lg, q["a"]) - q["lp"])).sum()


def rl_loss(net, prior, th, bt, P, gamma=0.995, lam=0.95, scale=1.0, ent_w=3e-3, kl_w=0.05, pi_on=True):
    q = rl_parts(net, th, bt, P, gamma)
    lmu = logp_probs(bt["mu"][:, P:P + q["lp"].shape[1]], q["a"])
    rho = torch.where(q["f"], (q["lp"].detach() - lmu).clamp(max=20).exp(), torch.ones_like(lmu))
    vs, adv = vtrace(q["v"].detach(), q["r"], q["disc"], rho * q["valid"], lam)
    vm = q["valid"].float()
    dm = (q["valid"] & q["f"]).float()
    nv, nd = vm.sum().clamp(min=1.0), dm.sum().clamp(min=1.0)
    l_v = ((th.loss(q["vlg"][:, :-1, 0], vs) + th.loss(q["vlg"][:, :-1, 1], vs)) * vm).sum() / nv
    l_pg = -(rho.clamp(max=1.0) * (adv / scale) * q["lp"] * dm).sum() / nd
    if pi_on and "ordinary" in bt and bool(bt["unbound"][:, P:-1].any()):
        ordinary = bt["ordinary"][:, P + 1:].float()
        _, contribution = vtrace(torch.zeros_like(q["v"]), ordinary, q["disc"], rho * q["valid"], lam)
        weight = bt["unbound"][:, P:-1] * dm * rho.clamp(max=1.0) * contribution / (scale * nd)
        l_pg = l_pg + word_policy_loss(net, bt, P, q, weight)
    ent = entropy(q["lg"])
    with torch.no_grad():
        p0 = probs(replay_policy(prior, bt, P, q["ef"])[0])
    kl = kl_probs(p0, q["lg"])
    l_ent, l_kl = -(ent * dm).sum() / nd, (kl * dm).sum() / nd
    loss = l_v + ((l_pg + ent_w * l_ent + kl_w * l_kl) if pi_on else 0.0)
    with torch.no_grad():
        ps, pb = policy(q["lg"])
        st = {"v_loss": float(l_v), "pg": float(l_pg), "ent": float((ent * dm).sum() / nd), "kl": float(l_kl), "rho_mean": float((rho * dm).sum() / nd),
              "rho_clip": float(((rho > 1) * dm).sum() / nd), "adv_sd": float(((adv - (adv * vm).sum() / nv) ** 2 * vm).sum().div(nv).sqrt()),
              "v_mean": float((q["v"][:, :-1] * vm).sum() / nv), "v_max": float(q["v"].max()), "vs_max": float(vs.max()), "r_sum": float((q["r"] * vm).sum()),
              "p_still": float((ps[..., 12] * dm).sum() / nd), "p_cup": float((pb[..., 5] * dm).sum() / nd), "decisions": float(nd), "rows": float(nv)}
    return loss, st, vs.detach(), q["valid"]


def sil_loss(net, th, bt, P, scale=1.0):
    q = rl_parts(net, th, bt, P, 1.0)
    R = bt["ret"][:, P:P + q["lp"].shape[1]].float()
    v = q["v"][:, :-1]
    gap = (R - v.detach()).clamp(min=0.0)
    dm = (q["valid"] & q["f"] & (gap > 0)).float()
    vm = (q["valid"] & (gap > 0)).float()
    nd, nv = dm.sum().clamp(min=1.), vm.sum().clamp(min=1.)
    mixed = "ordinary_ret" in bt and bool(bt["unbound"][:, P:-1].any())
    if mixed:
        nd, nv = (q["valid"] & q["f"]).sum().clamp(min=1), q["valid"].sum().clamp(min=1)
    l_pi = -(gap / scale * q["lp"] * dm).sum() / nd
    if mixed:
        ordinary = bt["ordinary_ret"][:, P:-1]
        weight = (ordinary - v.detach()).clamp_min(0) * (ordinary != 0) * bt["unbound"][:, P:-1] * (q["valid"] & q["f"])
        l_pi = l_pi + word_policy_loss(net, bt, P, q, weight / (scale * nd))
    l_v = ((th.loss(q["vlg"][:, :-1, 0], R) + th.loss(q["vlg"][:, :-1, 1], R)) * vm).sum() / nv
    return l_pi + 0.5 * l_v, {"sil_pi": float(l_pi.detach()), "sil_v": float(l_v.detach()), "sil_rows": float(dm.sum())}


def returns(rew, cut, lid, gamma, ok=None):
    R, acc = np.zeros(len(rew), np.float32), 0.0
    for t in range(len(rew) - 1, -1, -1):
        if t == len(rew) - 1 or cut[t] or lid[t + 1] != lid[t] or (ok is not None and not ok[t]):
            acc = 0.0
        else:
            acc = rew[t + 1] + gamma * acc
        R[t] = acc
    return R


class Vault:
    def __init__(self, k=64, longest=4000, gamma=0.995):
        self.k, self.longest, self.gamma, self.lives = k, longest, gamma, []

    def offer(self, score, life, peak=0, award_pay=None):
        if self.k <= 0 or (len(self.lives) >= self.k and score <= self.lives[-1][0]):
            return False
        if "word" in life and "rew" in life:
            self.credit(life, award_pay)
        start = max(0, min(peak - self.longest // 2, len(life["h"]) - self.longest))
        kept = {key: v if key in ("word", "basis", "reward", "gamma") else v[start:start + self.longest].copy() for key, v in life.items()}
        self.lives.append((float(score), kept))
        self.lives.sort(key=lambda x: -x[0])
        del self.lives[self.k:]
        return True

    def credit(self, life, award_pay=None, open_tail=False):
        life["unbound"], ordinary = award_credit(life["rew"], life["cut"], life["lid"], life["ok"], life.get("won"), award_pay, open_tail)
        life["ordinary_ret"] = returns(ordinary, life["cut"], life["lid"], self.gamma, life["ok"])

    def windows(self, rng, B, T, P=EFF):
        ok = [l for _, l in self.lives if len(l["h"]) >= P + T + 1]
        if not ok:
            return None
        out = {key: [] for key in TAPE_KEYS + ("ret",)}
        words, unbound, ordinary = [], [], []
        for j in rng.integers(len(ok), size=B):
            l = ok[j]
            s = int(rng.integers(P, len(l["h"]) - T))
            for key in out:
                out[key].append(l[key][s - P:s + T + 1])
            words.append(l.get("word"))
            if "word" in l and "unbound" not in l:
                self.credit(l, open_tail=True)
            sl = slice(s - P, s + T + 1)
            unbound.append(l["unbound"][sl] if "unbound" in l else np.zeros(P + T + 1, bool))
            ordinary.append(l.get("ordinary_ret", l["ret"])[sl])
        if any(w is not None for w in words):
            out["word"] = [np.zeros(WORDS, np.float32) if w is None else w[0] for w in words]
            out.update(unbound=unbound, ordinary_ret=ordinary)
        return {key: np.stack(v) for key, v in out.items()}


class Follow:
    def __init__(self, refs, n, dev, k=10, win=40, thr=0.88, miss=30, end=5, back=4, tau=1.0, mix=0.3, resume=300):
        self.dev, self.k, self.win, self.thr, self.miss_max, self.end_k, self.back, self.tau, self.mix, self.resume = dev, k, win, thr, miss, end, back, tau, mix, resume
        self.since = np.zeros(n, np.int64)
        self.r, self.j, self.miss = np.zeros(n, np.int64), np.zeros(n, np.int64), np.full(n, miss, np.int64)
        self.on, self.lid, self.ended, self.ids = np.zeros(n, bool), np.full(n, -1, np.int64), np.zeros(n, bool), []
        self.seen, self.n_seen = None, 0
        self.hist, self.W = None, 4
        self.load(refs)

    def seq(self, S):
        tot = S[0].clone()
        for k in range(1, len(S)):
            sh = torch.cat([S[0][..., :k], S[k][..., :-k]], -1)
            sh = torch.maximum(sh, torch.maximum(torch.cat([sh[..., :1], sh[..., :-1]], -1), torch.cat([sh[..., 1:], sh[..., -1:]], -1)))
            tot = tot + sh
        return torch.minimum(tot / len(S), S[0])

    @torch.no_grad()
    def remember(self, E, cap=100000):
        E = torch.as_tensor(E).to(self.dev, torch.float16)[::3]
        if self.seen is None:
            self.seen = torch.zeros(cap, E.shape[-1], device=self.dev, dtype=torch.float16)
        k = (self.n_seen + torch.arange(len(E), device=self.dev)) % cap
        self.seen[k] = E
        self.n_seen += len(E)

    def load(self, refs):
        old = [self.ids[k] if k < len(self.ids) else None for k in self.r]
        self.ids = [str(r.get("id", k)) for k, r in enumerate(refs)]
        pos = {x: k for k, x in enumerate(self.ids)}
        L, d = max(len(r["e"]) for r in refs), refs[0]["e"].shape[-1]
        self.E = torch.zeros(len(refs), L, d, device=self.dev, dtype=torch.float16)
        self.P = torch.zeros(len(refs), L, 1 + NB, device=self.dev, dtype=torch.uint8)
        self.P[..., 0] = STILL
        for i, r in enumerate(refs):
            self.E[i, :len(r["e"])] = torch.as_tensor(r["e"]).to(self.dev, torch.float16)
            if "pad" in r:
                self.P[i, :len(r["pad"])] = torch.as_tensor(np.asarray(r["pad"]), device=self.dev)
        self.L = torch.as_tensor([len(r["e"]) for r in refs], device=self.dev)
        self.Ln = self.L.cpu().numpy()
        self.valid = torch.arange(L, device=self.dev)[None] < self.L[:, None]
        self.early = torch.arange(L, device=self.dev)[None] < (self.L[:, None] - self.end_k - self.k)
        self.sc = np.array([float(r.get("score", -i)) for i, r in enumerate(refs)])
        w = np.exp((self.sc - self.sc.max()) / self.tau)
        top = (self.sc >= self.sc.max() - 3.0).astype(np.float64)
        self.w = (1.0 - self.mix) * w / w.sum() + self.mix * top / top.sum()
        kept = np.array([o in pos for o in old], bool)
        self.r = np.array([pos[o] if o in pos else 0 for o in old], np.int64)
        self.j = np.where(kept, np.minimum(self.j, self.Ln[self.r] - 1), 0)
        self.miss = np.where(kept, self.miss, self.miss_max)

    @torch.no_grad()
    def novel(self, E, chunk=16384):
        E = torch.as_tensor(E).to(self.dev, torch.float16)
        flat, ok = self.E.view(-1, self.E.shape[-1]), self.valid.view(-1)
        best = torch.full((len(E),), -2.0, device=self.dev)
        for i in range(0, len(flat), chunk):
            best = torch.maximum(best, (E @ flat[i:i + chunk].T).float().masked_fill(~ok[i:i + chunk][None], -2.0).max(1).values)
        if self.seen is not None:
            m = min(self.n_seen, len(self.seen))
            for i in range(0, m, chunk):
                best = torch.maximum(best, (E @ self.seen[i:min(i + chunk, m)].T).float().max(1).values)
        return best.cpu().numpy()

    @torch.no_grad()
    def step(self, e, lid, lit, rng):
        e, lid, lit = e.float(), np.asarray(lid, np.int64), np.asarray(lit, bool)
        st = collections.Counter()
        new = lid != self.lid
        self.lid = lid.copy()
        if new.any():
            ids = np.flatnonzero(new)
            self.r[ids] = rng.choice(len(self.w), size=len(ids), p=self.w)
            self.j[ids], self.miss[ids], self.on[ids], self.ended[ids] = 0, self.miss_max, True, False
        self.since += 1
        back_on = ~self.on & self.ended & (self.since >= self.resume)
        if back_on.any():
            ids = np.flatnonzero(back_on)
            self.r[ids] = rng.choice(len(self.w), size=len(ids), p=self.w)
            self.on[ids], self.j[ids], self.miss[ids] = True, 0, self.miss_max
            st["resumed"] = len(ids)
        if self.hist is None:
            self.hist = e[None].repeat(3 * self.W, 1, 1)
        self.hist = torch.cat([self.hist[1:], e[None]])
        self.hist[:, torch.as_tensor(new, device=self.dev)] = e[torch.as_tensor(new, device=self.dev)][None]
        H = [self.hist[-1 - 3 * k] for k in range(self.W)]
        act = self.on & lit
        if act.any():
            R, J = torch.as_tensor(self.r, device=self.dev), torch.as_tensor(self.j, device=self.dev)
            lo_ = (J - self.back - self.W).clamp(min=0)
            idx = torch.minimum(lo_[:, None] + torch.arange(self.back + self.W + self.win, device=self.dev)[None], (self.L[R] - 1)[:, None])
            Ew = self.E[R[:, None], idx].float()
            sc = self.seq([(Ew * hk[:, None]).sum(-1) for hk in H])
            sb, si = sc.max(1)
            hit = act & (sb >= self.thr).cpu().numpy()
            self.j = np.where(hit, idx.gather(1, si[:, None])[:, 0].cpu().numpy(), self.j)
            self.miss = np.where(hit, 0, np.where(act, self.miss + 1, self.miss))
            st["hit"], st["miss"] = int(hit.sum()), int((act & ~hit).sum())
            lost = act & (self.miss >= self.miss_max)
            if lost.any():
                ids = np.flatnonzero(lost)
                ti = torch.as_tensor(ids, device=self.dev)
                S = self.seq([torch.einsum("rld,bd->brl", self.E.float(), hk[ti]) for hk in H]).masked_fill(~self.early[None], -2.0)
                bv, bj = S.max(2)
                okm, bj = (bv >= self.thr).cpu().numpy(), bj.cpu().numpy()
                okm &= (self.w >= 0.25 / len(self.w))[None]
                for q, i in enumerate(ids):
                    if okm[q].any():
                        p = np.where(okm[q], self.w, 0.0)
                        self.r[i] = rng.choice(len(p), p=p / p.sum())
                        self.j[i] = bj[q, self.r[i]]
                self.miss[ids] = np.where(okm.any(1), 0, self.miss_max // 2)
                st["rematch"], st["refound"] = len(ids), int(okm.any(1).sum())
            end = act & (self.j >= self.Ln[self.r] - 1 - self.end_k)
            self.on[end], self.ended[end], self.since[end] = False, True, 0
            st["end"] = int(end.sum())
            st["ends"] = [(int(i), int(self.r[i]), int(self.j[i])) for i in np.flatnonzero(end)]
        R, J = torch.as_tensor(self.r, device=self.dev), torch.as_tensor(self.j, device=self.dev)
        g = self.E[R, torch.minimum(J + self.k, self.L[R] - 1)]
        self.pad, self.fresh_hit = self.P[R, J], self.on & lit & (self.miss == 0)
        return g, self.on & lit & (self.miss < self.miss_max // 2), st

    def nudge(self, lg, kappa):
        m = torch.as_tensor(self.fresh_hit, device=lg.device)
        if kappa <= 0 or not bool(m.any()):
            return lg
        add = torch.cat([F.one_hot(self.pad[:, 0].long(), STICK).float(), 2.0 * (self.pad[:, 1:1 + NB] > 0).float() - 1.0], -1) * kappa
        return lg + add * m[:, None].float()



@torch.no_grad()
def shortcut(E, tau=0.92, w=3):
    E = F.normalize(torch.as_tensor(E).float(), dim=-1)
    S = E @ E.T
    Sw = S.clone()
    for k in range(1, w):
        Sw[k:, k:] += S[:-k, :-k]
    Sw /= w
    keep, i, L = [0], 0, len(E)
    while i < L - 1:
        js = torch.nonzero(Sw[i, i + 1:] >= tau).flatten()
        i = max(int(js[-1]) + i + 1 if len(js) else i + 1, i + 1)
        keep.append(i)
    return np.array(keep)
