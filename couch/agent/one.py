import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID, K = (15, 20), 64
STICK, NB = 25, 7
NA = STICK + NB
NSC = 8
CHUNK = 3
GAMMA = 0.997
BINS = 255
CUT = 30.0
GEDGE = torch.tensor([0, 1, 2, 3, 4, 6, 8, 11, 16, 22, 32, 45, 64, 90, 128, 181, 256, 362, 512, 724, 1024], dtype=torch.float32)
NG = len(GEDGE)
GGAMMA = 0.98
GFAR = 2700
MOVE = 3
BASIC = tuple(range(8))
NMOVE = 512
SIZES ={"S": dict(d=384, layers=6, heads=6, dyn=1024), "M": dict(d=768, layers=12, heads=12, dyn=2048), "L": dict(d=1024, layers=16, heads=16, dyn=3072)}


def tok(x):
    return (x.float() / 32.0).clamp(-4.0, 4.0)


def pad32(p):
    p = torch.as_tensor(p)
    return torch.cat([F.one_hot(p[..., 0].long(), STICK).float(), (p[..., 1:1 + NB] > 0).float()], -1)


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
        A, sd = A - A[on].median(), A[on].std().clamp(min=sig)
    w = torch.exp((A / sd).clamp(-3.0, 3.0) / beta).clamp(max=wmax)
    return w, (w - 1.0) * m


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
        self.inp = nn.Linear(d + CHUNK * NA, d)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, w), nn.GELU(), nn.Linear(w, d)) for _ in range(n))
        self.norm = nn.LayerNorm(d)

    def forward(self, h, ach):
        x = h + self.inp(torch.cat([h, ach.flatten(1)], -1))
        for blk in self.blocks:
            x = x + blk(x)
        return self.norm(x)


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
        self.dyn, self.dec = Dyn(d, c["dyn"]), Dec(d)
        mlp = lambda o, w=512: nn.Sequential(nn.Linear(d, w), nn.GELU(), nn.Linear(w, o))
        self.pi, self.v, self.rew, self.dead, self.pain, self.prog, self.sense = mlp(NA), mlp(2 * BINS), mlp(BINS), mlp(1), mlp(1), mlp(1), mlp(NSC)
        self.adv, self.ev = mlp(NMOVE), mlp(1)
        self.gn = nn.LayerNorm(d)
        self.goal = nn.Sequential(nn.Linear(3 * d, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, NA + NG))
        for m in (self.v, self.rew):
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)
        nn.init.constant_(self.dead[-1].bias, -6.0)

    def gemb(self, x):
        return self.enc(tok(x.reshape(-1, *GRID, K)).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last))

    def gout(self, h, g):
        g = self.gn(g.to(h.dtype))
        return self.goal(torch.cat([h, g, h * g], -1))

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
    mean = lambda on: torch.where(on.sum(1) > 0, ((r * e)[..., None] * on).sum(1) / (r[..., None] * on).sum(1).clamp(min=1e-30), gm)
    ts = p * mean(oh[..., :STICK])
    g1, g0 = mean(oh[..., STICK:]), mean(1 - oh[..., STICK:])
    return torch.cat([ts / ts.sum(-1, keepdim=True), b * g1 / (b * g1 + (1 - b) * g0)], -1)


@torch.no_grad()
def plan(net, th, h, n=64, k=10, kappa=2.0, m=None, goal=None, gen=None, force=None, pw=0.0):
    B = h.shape[0]
    hh = h.repeat_interleave(n, 0)
    gg = None if goal is None else goal.repeat_interleave(n, 0)
    half = ((torch.arange(B * n, device=h.device) % n) < n // 2)[:, None]
    score = torch.zeros(B * n, device=h.device)
    alive = torch.ones(B * n, device=h.device)
    gain = torch.zeros(B * n, device=h.device)
    p0 = net.prog(hh).float()[:, 0] if pw and gg is None else None
    disc, first = 1.0, None
    for j in range(k):
        lg = net.pi(hh).float() if gg is None else torch.where(half, net.gout(hh, gg)[..., :NA].float(), net.pi(hh).float())
        if j == 0:
            lg0 = lg.view(B, n, -1)[:, 0]
        pad = sample(lg, gen)
        if force is not None:
            pad[:, 1:1 + MOVE] = force[:, j].to(pad.device, pad.dtype)
        if j == 0:
            first = pad
        hh = net.dyn(hh, pad32(pad).unsqueeze(1).expand(-1, CHUNK, -1).to(hh.dtype))
        if gg is None:
            score += disc * alive * th.mean(net.rew(hh))
            if p0 is not None:
                gain = torch.maximum(gain, alive * (net.prog(hh).float()[:, 0] - p0))
        else:
            score = torch.maximum(score, alive * GGAMMA ** (j + 1) * reach(net.gout(hh, gg)[..., NA:]))
        alive = alive * (1 - torch.sigmoid(net.dead(hh).float()[:, 0]))
        disc *= GAMMA ** CHUNK
    if gg is None:
        score = score + disc * alive * net.values(hh, th).min(-1).values + pw * gain
    score = score.view(B, n)
    raw = score.std(-1)
    m = raw.median() if m is None else torch.as_tensor(float(m), device=h.device)
    f = (score - score.max(-1, keepdim=True).values) / (kappa * m.clamp(min=1e-8))
    w = f.softmax(-1)
    pick = torch.multinomial(w, 1, generator=gen)[:, 0]
    first = first.view(B, n, -1)
    pad = first[torch.arange(B, device=h.device), pick]
    target = improved(lg0, first, torch.ones_like(f), f.exp())
    st = {"spread": float(raw.mean()), "m": float(raw.median()), "best_gap": float((score.max(-1).values - score.mean(-1)).mean()), "w_max": float(w.max(-1).values.mean()),
          "pick": pick, "gain": float(gain.view(B, n)[torch.arange(B, device=h.device), pick].mean())}
    return pad, target, st


SPEC = {"x": ((GRID[0], GRID[1], K), torch.int8), "a": ((1 + NB,), torch.uint8), "r": ((), torch.float32), "G": ((), torch.float32), "cnt": ((), torch.float32),
        "pain": ((), torch.float32), "f": ((), torch.bool), "dead": ((), torch.bool), "h": ((), torch.bool), "lit": ((), torch.bool), "mode": ((), torch.uint8),
        "lid": ((), torch.int32), "tg": ((), torch.int16), "seg": ((), torch.int64), "sc": ((NSC,), torch.float16), "pp": ((NA,), torch.float16), "rt": ((), torch.float16), "jd": ((), torch.bool),
        "adv": ((4,), torch.int16), "ev": ((), torch.int8)}


class Ring:
    def __init__(self, cap, n, arrays=None):
        self.n, self.c = n, cap // n
        if arrays is None:
            arrays = {k: torch.zeros((self.c, n, *s), dtype=d) for k, (s, d) in SPEC.items()}
            arrays["meta"] = torch.zeros(4, dtype=torch.int64)
            arrays["rt"].fill_(float("nan"))
            arrays["adv"].fill_(-1)
            arrays["ev"].fill_(-1)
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
        return max(0, self.t - self.c)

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
        self.adv[k], self.ev[k] = -1, -1
        self.t = t + 1
        return t

    def judge(self, lo, hi, i):
        lo, hi = max(int(lo), self.lo()), min(int(hi), self.t - 1)
        if hi >= lo:
            k = np.arange(lo, hi + 1) % self.c
            self.meta[1] += int((~self.jd[k, i]).sum())
            self.jd[k, i] = True

    def reward(self, row, i, v, death=False, counter=False, pain=False):
        t, lo = self.t, self.lo()
        if not (lo <= row < t):
            return False
        s = row % self.c
        if counter:
            self.cnt[s, i] += v
        if pain:
            self.pain[s, i] += -v
        c0 = v - (GAMMA * self.G[s, i] if death and not self.dead[s, i] else 0.0)
        self.r[s, i] += v
        if death:
            self.dead[s, i] = True
        n = min(row - lo, 4096)
        if n <= 0 or abs(c0) <= 1e-6:
            return True
        w = c0 * GAMMA ** np.arange(n)
        js = np.arange(row - 1, row - 1 - min(n, int(np.count_nonzero(np.abs(w) > 1e-6))), -1)
        nxt = (js + 1) % self.c
        stop = self.f[nxt, i] | (self.dead[nxt, i] & (js + 1 != row))
        js = js[:int(np.argmax(stop))] if stop.any() else js
        self.G[js % self.c, i] += w[:len(js)]
        return True

    def paid(self, rows, i):
        k = np.asarray(rows) % self.c
        return self.r[k, i] - self.cnt[k, i] + self.pain[k, i]

    def save(self, path):
        np.savez(path, **{k: getattr(self, k) for k in SPEC}, t=self.t)

    def load(self, path):
        with np.load(path) as z:
            for k in SPEC:
                if k in z.files and z[k].shape == getattr(self, k).shape:
                    getattr(self, k)[:] = z[k]
            self.t = int(z["t"])


def windows(ring, rng, B, T, bodies=None, margin=64, tries=8):
    bodies = np.arange(ring.n) if bodies is None else np.asarray(bodies)
    hi = ring.t - T - 2
    lo = ring.lo() + margin
    if hi <= lo:
        return None
    s = rng.integers(lo, hi, B)
    b = bodies[rng.integers(len(bodies), size=B)]
    return s, b


def goals(ring, s, b, T, rng):
    B = len(s)
    u = rng.integers(T // 3 + 1, T + 1, B)
    far = T + np.exp(rng.uniform(0.0, np.log(GFAR), B)).astype(np.int64)
    off = np.where(rng.random(B) < 0.5, u, far)
    off = np.where(s + off <= ring.t - 1, off, u)
    g = (s + off) % ring.c
    ns, nb = rng.integers(ring.lo(), ring.t, B) % ring.c, rng.integers(0, ring.n, B)
    return {"gx": ring.x[g, b], "goff": off, "glid": ring.lid[g, b], "gtg": ring.tg[g, b], "nx": ring.x[ns, nb]}


def fetch(ring, s, b, T, dev, vm=1.0, rng=None):
    rows = (s[:, None] + np.arange(T + 1)) % ring.c
    bb = b[:, None]
    g = lambda k: torch.as_tensor(getattr(ring, k)[rows, bb])
    out = {k: g(k).to(dev, non_blocking=True) for k in ("x", "a", "r", "G", "pain", "f", "dead", "h", "lit", "lid", "tg", "sc", "pp", "rt", "jd", "adv", "ev")}
    out["par"] = torch.as_tensor(ring.tg[s % ring.c, b].astype(np.int64) % 2, device=dev)
    out["vm"] = torch.full((len(b),), float(vm), device=dev)
    out |= {k: torch.as_tensor(np.ascontiguousarray(v)).to(dev, non_blocking=True) for k, v in goals(ring, s, b, T, rng or np.random.default_rng()).items()}
    return out


def chunk_sum(x, k=CHUNK):
    c = torch.cumsum(F.pad(x.float(), (k, 0)), -1)
    return c[..., k:] - c[..., :-k]


def advantage(th, vl, G, par):
    return G - th.mean(vl[torch.arange(len(par), device=vl.device), :, 1 - par])


def train_loss(net, th, bt, P, w, S=16, KD=10, rec_frac=0.125, pi_on=True, gen=None):
    x, a, sc, f = bt["x"], bt["a"], bt["sc"], bt["f"]
    T = x.shape[1] - 1
    h = net(x[:, :T], a[:, :T], sc[:, :T], f[:, :T])
    B, dev = h.shape[0], h.device
    act, held, pp = a[:, 1:T + 1], bt["h"][:, 1:T + 1], bt["pp"][:, :T]
    jd, G, par = bt["jd"][:, :T].float(), bt["G"][:, :T], bt["par"].long()
    vm = bt["vm"][:, None] if "vm" in bt else torch.ones(x.shape[0], 1, device=x.device)
    rew_t = chunk_sum(bt["r"][:, :T]) * jd
    dead_t = (chunk_sum(bt["dead"][:, :T].float()) > 0).float()
    pain_t = chunk_sum(bt["pain"][:, :T])
    pos = torch.zeros(B, T, device=dev)
    pos[:, P:] = 1.0
    st = {}
    hm = h[:, P:]
    msk = pos[:, P:]
    eg = None
    if "gx" in bt:
        eg, en = net.gemb(bt["gx"]), net.gemb(bt["nx"])
        dt = bt["goff"][:, None].float() - torch.arange(T, device=dev)[None].float()
        gok = (dt > 0) & (bt["lid"][:, :T] == bt["glid"][:, None]) & (bt["tg"][:, :T] == bt["gtg"][:, None]) & (pos > 0)
    n_rec = max(1, int(rec_frac * hm.shape[1]))
    ri = torch.randint(P, T, (B, n_rec), device=dev, generator=gen)
    hr = h[torch.arange(B, device=dev)[:, None], ri]
    xr = tok(x[torch.arange(B, device=dev)[:, None], ri])
    l_rec = (net.dec(hr.reshape(-1, net.d)).float() - xr.reshape(-1, *GRID, K)).pow(2).mean()
    vl = net.v(hm).view(B, -1, 2, BINS)
    jm = jd[:, P:] * msk * vm
    own = vl[torch.arange(B, device=dev), :, par]
    l_v = (th.loss(own, G[:, P:]) * jm).sum() / jm.sum().clamp(min=1.0)
    l_rew = (th.loss(net.rew(hm), rew_t[:, P:]) * jm).sum() / jm.sum().clamp(min=1.0)
    l_dead = (F.binary_cross_entropy_with_logits(net.dead(hm).float()[..., 0], dead_t[:, P:], reduction="none") * msk).sum() / msk.sum().clamp(min=1.0)
    l_pain = ((net.pain(hm).float()[..., 0] - symlog(pain_t[:, P:])).pow(2) * msk).sum() / msk.sum().clamp(min=1.0)
    rt, lid = bt["rt"][:, :T].float(), bt["lid"][:, :T]
    phi = net.prog(h).float()[..., 0]
    l_prog = torch.zeros((), device=dev)
    rated = torch.isfinite(rt) & (pos > 0)
    if int(rated.sum()) >= 1:
        l_prog = 0.5 * F.huber_loss(phi[rated], torch.nan_to_num(rt)[rated] / 5.0, delta=2.0)
    if int(rated.sum()) >= 2:
        same = (lid[:, :, None] == lid[:, None, :]) & rated[:, :, None] & rated[:, None, :]
        same = same & torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), 1)[None]
        if int(same.sum()) > 0:
            d_phi = phi[:, None, :] - phi[:, :, None]
            d_rt = (torch.nan_to_num(rt)[:, None, :] - torch.nan_to_num(rt)[:, :, None]) / 5.0
            l_prog = l_prog + F.huber_loss(d_phi[same], d_rt[same], delta=2.0)
            st["prog_pairs"] = float(same.sum())
    t0 = torch.randint(P, T - CHUNK * KD - 1, (B, S), device=dev, generator=gen)
    bi = torch.arange(B, device=dev)[:, None].expand(B, S)
    hh = h[bi, t0].reshape(B * S, -1)
    bpar = par[:, None].expand(B, S).reshape(-1)
    l_cons = l_dec = l_ih = torch.zeros((), device=dev)
    for k in range(1, KD + 1):
        idx = t0 + CHUNK * (k - 1)
        ach = torch.stack([pad32(act[bi, idx + j]) for j in range(CHUNK)], 2).reshape(B * S, CHUNK, NA).to(hh.dtype)
        hh = net.dyn(hh, ach)
        tgt = (t0 + CHUNK * k).reshape(-1)
        bb = bi.reshape(-1)
        m = pos[bb, tgt]
        jm2 = jd[bb, tgt] * m * vm[bb, 0]
        l_cons = l_cons + ((hh.float() - h[bb, tgt].detach().float()).pow(2).mean(-1) * m).sum() / m.sum().clamp(min=1.0)
        vi = net.v(hh).view(-1, 2, BINS)[torch.arange(len(bb), device=dev), bpar]
        l_ih = l_ih + (th.loss(vi, G[bb, tgt]) * jm2).sum() / jm2.sum().clamp(min=1.0)
        l_ih = l_ih + (th.loss(net.rew(hh), rew_t[bb, tgt]) * jm2).sum() / jm2.sum().clamp(min=1.0)
        l_ih = l_ih + (F.binary_cross_entropy_with_logits(net.dead(hh).float()[:, 0], dead_t[bb, tgt], reduction="none") * m).sum() / m.sum().clamp(min=1.0)
        l_ih = l_ih + ((net.sense(hh).float() - sc[bb, tgt].float()).pow(2).mean(-1) * m).sum() / m.sum().clamp(min=1.0)
        if eg is not None:
            oki = gok[bb, tgt].float()
            ce = F.cross_entropy(net.gout(hh, eg[bb]).float()[:, NA:], gbin(dt[bb, tgt] / CHUNK), reduction="none")
            l_ih = l_ih + (ce * oki).sum() / oki.sum().clamp(min=1.0)
        if k in (1, KD // 2, KD):
            sub = torch.randperm(len(bb), device=dev, generator=gen)[: max(1, len(bb) // 4)]
            l_dec = l_dec + (net.dec(hh[sub]).float() - tok(x[bb[sub], tgt[sub]])).pow(2).mean()
    l_cons, l_ih = l_cons / KD, l_ih / KD
    hd = hm.detach()
    lg = net.pi(hd).float()
    fresh = (~held[:, P:]).float() * bt["lit"][:, P:T].float()
    pm = fresh * jd[:, P:]
    A = advantage(th, vl.detach(), G[:, P:], par) * pm
    wt, wc = centred(A.reshape(-1), pm.reshape(-1), w.get("sig", 0.5), w.get("beta", 1.0))
    lp = logp(lg, act[:, P:])
    l_awr = -(wc.view(B, -1) * lp).sum() / pm.sum().clamp(min=1.0)
    has_pp = (pp[:, P:].float().sum(-1) > 0.5).float() * fresh
    kl = kl_probs(pp[:, P:], lg)
    l_kl = (kl * has_pp).sum() / has_pp.sum().clamp(min=1.0)
    l_adv = l_ev = torch.zeros((), device=dev)
    if "adv" in bt:
        adv = bt["adv"][:, :T].long()
        on = (adv[..., 0] >= 0) & (pos > 0)
        if int(on.sum()):
            lpa = net.adv(h[on]).float().log_softmax(-1)
            codes = adv[on]
            ok_ = (codes >= 0).float()
            l_adv = -((lpa.gather(-1, codes.clamp(min=0)) * ok_).sum(-1) / ok_.sum(-1)).mean()
        evl = bt["ev"][:, :T].float()
        on = (evl >= 0) & (pos > 0)
        if int(on.sum()):
            l_ev = F.binary_cross_entropy_with_logits(net.ev(h[on]).float()[:, 0], evl[on], pos_weight=torch.tensor(5.0, device=dev))
        st |= {"adv_rows": float(((adv[..., 0] >= 0) & (pos > 0)).sum()), "ev_rows": float(on.sum()), "ev_pos": float(((evl > 0.5) & (pos > 0)).sum())}
    l_goal = l_gpi = torch.zeros((), device=dev)
    if eg is not None:
        ok = gok[:, P:].float()
        go = net.gout(hm, eg[:, None].expand(-1, hm.shape[1], -1))
        ce = F.cross_entropy(go[..., NA:].float().reshape(-1, NG), gbin(dt[:, P:] / CHUNK).reshape(-1), reduction="none").view(B, -1)
        ni = torch.randint(P, T, (B, 8), device=dev, generator=gen)
        ng_ = net.gout(h[torch.arange(B, device=dev)[:, None], ni], en[:, None].expand(-1, 8, -1))[..., NA:].float()
        l_goal = (ce * ok).sum() / ok.sum().clamp(min=1.0) + F.cross_entropy(ng_.reshape(-1, NG), torch.full((B * 8,), NG - 1, device=dev))
        gm = ok * fresh
        gl = net.gout(hd, eg.detach()[:, None].expand(-1, hm.shape[1], -1))[..., :NA]
        l_gpi = -(logp(gl, act[:, P:]) * gm).sum() / gm.sum().clamp(min=1.0)
        with torch.no_grad():
            st |= {"goal_rows": float(ok.mean()), "reach_pos": float(reach(go[..., NA:])[ok > 0].mean()) if int(ok.sum()) else 0.0, "reach_neg": float(reach(ng_).mean())}
    loss = (w.get("rec", 1.0) * l_rec + w.get("cons", 1.0) * l_cons + w.get("dec", 1.0) * l_dec + w.get("v", 1.0) * l_v + w.get("rew", 1.0) * l_rew
            + w.get("dead", 1.0) * l_dead + w.get("pain", 1.0) * l_pain + w.get("prog", 1.0) * l_prog + w.get("imag", 1.0) * l_ih
            + (w.get("awr", 1.0) * l_awr if pi_on else 0.0) + w.get("kl", 0.5) * l_kl + w.get("goal", 1.0) * l_goal + w.get("gpi", 1.0) * l_gpi
            + w.get("adv", 0.5) * l_adv + w.get("ev", 0.1) * l_ev)
    with torch.no_grad():
        st |= {"rec": float(l_rec), "cons": float(l_cons), "dec": float(l_dec), "v": float(l_v), "rew": float(l_rew), "dead": float(l_dead), "pain": float(l_pain),
               "prog": float(l_prog), "imag": float(l_ih), "awr": float(l_awr), "kl": float(l_kl), "goal": float(l_goal), "gpi": float(l_gpi), "adv": float(l_adv), "ev": float(l_ev), "adv_sd": float(A[pm > 0].std()) if int((pm > 0).sum()) > 1 else 0.0,
               "wc_abs": float(wc.abs().sum() / pm.sum().clamp(min=1.0)), "judged": float(jm.mean()), "fresh": float(fresh.mean())}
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


def keep(res, ring, lo, hi, i):
    lo, hi = max(int(lo), ring.lo()), min(int(hi), ring.t - 1)
    k = np.arange(lo, hi + 1) % ring.c
    m = len(k)
    if m < 50 or m >= res.c // 4:
        return 0
    dst = (res.t + np.arange(m)) % res.c
    res.jd[dst, 0] = False
    for name in ("x", "a", "r", "G", "cnt", "pain", "f", "dead", "h", "lit", "mode", "lid", "tg", "sc", "pp", "rt", "adv", "ev"):
        getattr(res, name)[dst, 0] = getattr(ring, name)[k, i]
    res.seg[dst, 0] = int(res.meta[2]) + 1
    res.f[dst[0], 0] = True
    res.jd[dst[:-1], 0] = True
    res.meta[2] += 1
    res.t = res.t + m
    return m


def res_windows(res, rng, B, T, tries=16):
    out = []
    for _ in range(tries):
        if res.t - res.lo() < T + 2:
            return None
        s = rng.integers(res.lo() + 1, res.t - T - 1, B * 2)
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
        self.star = np.zeros(cap, np.int16)
        self.visits, self.tries, self.hits, self.born = (np.zeros(cap, np.int64) for _ in range(4))
        self.n, self.delta, self.wide, self.e, self.ready = 0, 0.9, 0.8, None, False
        self.att, self.kinds, self.moves = {}, {}, {}

    def score(self):
        n = self.n
        key = self.star[:n].astype(np.float64) * 1e6 + self.prog[:n]
        r = (np.argsort(np.argsort(key, kind="stable"), kind="stable") + 1) / n
        return np.exp((r - 1.0) / self.q) * (1.0 + self.hits[:n]) / (2.0 + self.tries[:n]) / np.sqrt(1.0 + self.visits[:n])

    def pick(self, rng, w=None):
        if not self.n:
            return -1
        s = self.score() * (1.0 if w is None else np.asarray(w, np.float64)[:self.n])
        p = (1.0 - self.floor) * s / s.sum() + self.floor / self.n
        return int(rng.choice(self.n, p=p / p.sum()))

    def forget(self, j):
        for c in self.kinds.pop(j, set()):
            self.att.pop((j, c), None)
        self.moves.pop(j, None)

    def record(self, j, c, body, r0, r1, gain, born, cap=256):
        if j < 0 or j >= self.n or int(self.born[j]) != int(born):
            return False
        a = self.att.setdefault((j, int(c)), [0, []])
        a[0] += 1
        a[1] = (a[1] + [(int(body), int(r0), int(r1), float(gain))])[-16:]
        ks = self.kinds.setdefault(j, set())
        ks.add(int(c))
        if sum(self.att[(j, k)][0] for k in ks) >= cap:
            for k in ks:
                self.att[(j, k)][0] //= 2
        return True

    def outcomes(self, ring, j, c, after=10):
        out = []
        for b, r0, r1, g in self.att.get((j, int(c)), [0, []])[1]:
            lo, hi = max(r0, ring.lo()), min(r1 + after, ring.t - 1)
            out.append(g + (float(ring.r[np.arange(lo, hi + 1) % ring.c, b].sum()) if hi >= lo else 0.0))
        return out

    def choose(self, j, prior, ring, rng, c=1.0):
        ks = sorted(prior)
        n = np.array([self.att.get((j, k), [0])[0] for k in ks], np.float64)
        qs = [self.outcomes(ring, j, k) for k in ks]
        seen = [np.mean(v) for v in qs if v]
        base = float(np.mean(seen)) if seen else 0.0
        q = np.array([np.mean(v) if v else base for v in qs])
        s = q + c * np.array([prior[k] for k in ks]) * np.sqrt(n.sum() + 1.0) / (1.0 + n)
        top = np.flatnonzero(s >= s.max() - 1e-9)
        return ks[int(rng.choice(top))]

    @torch.no_grad()
    def advice(self, j, e):
        if self.moves.get(j):
            return self.moves[j]
        ks = [k for k in self.moves if k < self.n and self.moves[k]]
        if not ks:
            return []
        s = self.e[torch.as_tensor(ks, device=self.e.device)] @ e.float()
        k = int(s.argmax())
        return self.moves[ks[k]] if float(s[k]) >= self.wide else []

    def advise(self, j, codes, most=8):
        if 0 <= j < self.n and codes:
            old = self.moves.get(j, [])
            self.moves[j] = (list(dict.fromkeys([int(c) for c in codes] + old)))[:most]

    def note(self, j, ring, most=8):
        if j is None or not 0 <= j < self.n:
            return ""
        rows = sorted(((self.att[(j, c)][0], c, max(self.outcomes(ring, j, c) or [0.0])) for c in self.kinds.get(j, ())), reverse=True)[:most]
        return "; ".join(f"{move_name(c)}: {n} tries, best rise {5.0 * b:+.1f}" for n, c, b in rows)

    def evict(self):
        s = self.score()
        key = self.star[:self.n].astype(np.float64) * 1e6 + self.prog[:self.n]
        s[key >= np.quantile(key, 1.0 - self.q)] = np.inf
        return int(np.argmin(s))

    def tried(self, g):
        if self.tries[g] >= 16:
            self.tries[g] //= 2
            self.hits[g] //= 2
        self.tries[g] += 1

    @torch.no_grad()
    def see(self, e, x, prog, star, t, count=True):
        if self.e is None or self.e.shape[1] != e.shape[1]:
            self.e = torch.zeros(self.cap, e.shape[1], device=e.device)
        out = np.full(len(x), -1)
        for i in range(len(x)):
            if self.n:
                s = self.e[:self.n] @ e[i].float()
                j = int(s.argmax())
                if float(s[j]) >= self.delta:
                    self.visits[j] += int(count)
                    if (int(star[i]), float(prog[i])) > (int(self.star[j]), float(self.prog[j])):
                        self.x[j], self.prog[j], self.star[j], self.e[j] = x[i], prog[i], star[i], e[i].float()
                    out[i] = j
                    continue
            j = self.n if self.n < self.cap else self.evict()
            self.forget(j)
            self.x[j], self.prog[j], self.star[j], self.e[j] = x[i], prog[i], star[i], e[i].float()
            self.visits[j], self.tries[j], self.hits[j], self.born[j] = 1, 0, 0, t
            self.n = max(self.n, j + 1)
            out[i] = j
        return out

    @torch.no_grad()
    def refresh(self, net, dev, ring=None, rng=None, span=50):
        if self.n:
            e = torch.cat([net.gemb(torch.as_tensor(self.x[i:min(i + 512, self.n)], device=dev)).float() for i in range(0, self.n, 512)])
            self.e = torch.zeros(self.cap, e.shape[1], device=dev)
            self.e[:self.n] = F.normalize(e, dim=-1)
        if ring is not None and rng is not None and ring.t - ring.lo() > 8 * span:
            r = rng.integers(ring.lo(), ring.t - 2 * span, 512)
            b = rng.integers(0, ring.n, 512)
            ok = (ring.lid[r % ring.c, b] == ring.lid[(r + 2 * span) % ring.c, b]) & ring.lit[r % ring.c, b] & ring.lit[(r + span) % ring.c, b] & ring.lit[(r + 2 * span) % ring.c, b]
            if ok.sum() >= 64:
                e0, e1, e2 = (F.normalize(net.gemb(torch.as_tensor(ring.x[(r[ok] + d) % ring.c, b[ok]], device=dev)).float(), dim=-1) for d in (0, span, 2 * span))
                self.delta, self.wide, self.ready = float((e0 * e1).sum(-1).median()), float((e0 * e2).sum(-1).median()), True

    @torch.no_grad()
    def nearest(self, e):
        return (self.e[:self.n] @ e.float().T).argmax(0).cpu().numpy() if self.n else np.full(len(e), -1)

    def save(self, path, ring=None):
        n = self.n
        far = -10 ** 12
        att = [[j, c, a[0], [(r[0], far, far, v) for r, v in zip(a[1], self.outcomes(ring, j, c))] if ring is not None else [(r[0], far, far, r[3]) for r in a[1]]]
               for (j, c), a in self.att.items()]
        np.savez(path, x=self.x[:n], prog=self.prog[:n], star=self.star[:n], visits=self.visits[:n], tries=self.tries[:n], hits=self.hits[:n], born=self.born[:n],
                 delta=self.delta, wide=self.wide, att=json.dumps(att), moves=json.dumps({str(j): m for j, m in self.moves.items()}))

    def load(self, path):
        with np.load(path) as z:
            n = min(len(z["prog"]), self.cap)
            for k in ("x", "prog", "star", "visits", "tries", "hits", "born"):
                getattr(self, k)[:n] = z[k][:n]
            self.n, self.delta, self.ready = n, float(z["delta"]), True
            self.wide = float(z["wide"]) if "wide" in z.files else self.delta - 0.1
            self.att, self.kinds, self.moves = {}, {}, {}
            for j, c, cnt, rows in json.loads(str(z["att"])) if "att" in z.files else []:
                if j < n:
                    self.att[(j, c)] = [cnt, [tuple(r) for r in rows]]
                    self.kinds.setdefault(j, set()).add(c)
            self.moves = {int(j): m for j, m in json.loads(str(z["moves"])).items() if int(j) < n} if "moves" in z.files else {}


def move_code(steps):
    steps = [int(s) & 7 for s in steps if int(s) & 7][:3]
    return sum(s << (3 * i) for i, s in enumerate(steps))


def move_steps(c):
    out = []
    while c:
        out.append(c & 7)
        c >>= 3
    return out


def move_name(c):
    return " then ".join("+".join(b for j, b in enumerate("ABZ") if s >> j & 1) for s in move_steps(c)) or "no press"


def move_of(bits):
    b = np.asarray(bits).astype(np.int64).reshape(-1, MOVE)
    steps, prev = [], 0
    for v in (b[:, 0] | b[:, 1] << 1 | b[:, 2] << 2).tolist():
        if v and v != prev:
            steps.append(v)
        prev = v
    return move_code(steps)


def schedules(c, n, k, rng):
    st = move_steps(c)
    out = np.zeros((n, k, MOVE), np.uint8)
    for r in range(n):
        for tries in range(2):
            t, at = (int(rng.integers(0, 3)), []) if tries == 0 else (0, [])
            for i, s in enumerate(st):
                hold = int(rng.integers(1, 3)) if tries == 0 else 1
                at.append((t, hold, s))
                same = i + 1 < len(st) and st[i + 1] == s
                t += hold + (int(rng.integers(0, 3)) if tries == 0 else 0) + same
            if not at or at[-1][0] + at[-1][1] <= k:
                break
        for t, hold, s in at:
            out[r, t:min(k, t + hold)] = [(s >> j) & 1 for j in range(MOVE)]
    return out


def move_prior(terra, b, rng, k=10, n=64, floor=0.02):
    pr = {}
    for c in terra:
        pr[c] = pr.get(c, 0.0) + 0.5 / len(terra)
    bits = rng.random((n, k, MOVE)) < np.asarray(b, np.float64)[:MOVE]
    for r in range(n):
        c = move_of(bits[r])
        pr[c] = pr.get(c, 0.0) + (0.5 if terra else 1.0) / n
    for c in BASIC:
        pr[c] = pr.get(c, 0.0) + floor
    s = sum(pr.values())
    return {c: v / s for c, v in pr.items()}
