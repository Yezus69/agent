import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID, K = (15, 20), 64
STICK, NB = 25, 7
NA = STICK + NB
L = 12
GAMMA = 0.997
BINS = 255
NEUTRAL = 12
CUT = 30.0
DARK = 10.0
XY = torch.tensor([[(c % 5 - 2) / 2, (c // 5 - 2) / 2] for c in range(STICK)])


UNIFORM = np.load(Path(__file__).with_name("aim_uniform_tokens.npy")).astype(np.int16)


def dark_tokens(x):
    x = np.asarray(x).astype(np.int16)
    d = np.stack([np.abs(x - u).mean((-3, -2, -1)) for u in UNIFORM])
    return d.min(0) < DARK


def tok(x):
    return (x.float() / 32.0).clamp(-4.0, 4.0)


def pad9(p):
    p = torch.as_tensor(p)
    return torch.cat([XY.to(p.device)[p[..., 0].long()], (p[..., 1:1 + NB] > 0).float()], -1)


def trunk(c_in):
    return nn.Sequential(nn.Conv2d(c_in, 96, 3, 1, 1), nn.SiLU(), nn.Conv2d(96, 128, 3, 2, 1), nn.SiLU(), nn.Conv2d(128, 192, 3, 2, 1), nn.SiLU(), nn.Flatten())


FLAT = 192 * 4 * 5


EDGES = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
CENT = torch.tensor([0.0, 1.0, 2.5, 5.5, 11.5, 23.5, 47.5, 95.5, 191.5, 383.5, 700.0, 1000.0])
FAR = len(EDGES)


def gap_bin(dt):
    dt = torch.as_tensor(dt)
    return (torch.bucketize(dt.float(), torch.tensor(EDGES[1:], dtype=torch.float32, device=dt.device), right=True)).clamp(max=FAR - 1)


class World(nn.Module):
    def __init__(self, h=512, e=256, edge_top=0, edge_bottom=0):
        super().__init__()
        self.cfg = {"h": h, "e": e, "edge_top": edge_top, "edge_bottom": edge_bottom}
        rows = torch.ones(GRID[0])
        rows[:edge_top] = 0.0
        if edge_bottom:
            rows[GRID[0] - edge_bottom:] = 0.0
        self.register_buffer("rows", rows.view(1, GRID[0], 1, 1), persistent=False)
        self.conv = trunk(2 * K)
        self.pads = nn.Sequential(nn.Linear(2 * (2 + NB), 64), nn.SiLU())
        self.mix = nn.Sequential(nn.LayerNorm(FLAT + 64), nn.Linear(FLAT + 64, h), nn.SiLU())
        self.zout = nn.Linear(h, e)
        self.cemb = nn.Sequential(nn.Linear(L * (2 + NB), h), nn.SiLU(), nn.Linear(h, h))
        self.fz, self.fc = nn.Sequential(nn.LayerNorm(e + h), nn.Linear(e + h, h)), nn.Linear(h, h, bias=False)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, e))
        self.head = nn.Sequential(nn.Linear(4 * e, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, FAR + 1))
        self.register_buffer("cent", CENT.clone())

    def encode(self, x0, x2, a0, a1):
        img = (torch.cat([tok(x0), tok(x2)], -1) * self.rows).permute(0, 3, 1, 2)
        hid = self.mix(torch.cat([self.conv(img), self.pads(torch.cat([pad9(a0), pad9(a1)], -1))], -1))
        return F.normalize(self.zout(hid).float(), dim=-1), hid

    def chunks(self, ch):
        return self.fc(self.cemb(ch.flatten(-2)))

    def step(self, z, hid, ch=None, ce=None):
        ce = self.chunks(ch) if ce is None else ce
        base = self.fz(torch.cat([z, hid.to(z.dtype)], -1))
        if ce.shape[0] == z.shape[0]:
            return F.normalize(z + self.out(base + ce).float(), dim=-1)
        y = self.out(base[:, None] + ce[None]).float()
        return F.normalize(z[:, None] + y, dim=-1).flatten(0, 1)

    def logits(self, a, b):
        a, b = torch.broadcast_tensors(a.float(), b.float())
        return self.head(torch.cat([a, b, a * b, b - a], -1)).float()

    def dist(self, a, b):
        return (self.logits(a, b).softmax(-1) * self.cent).sum(-1)

    def near(self, a, b, k=4):
        return self.logits(a, b).softmax(-1)[..., :k].sum(-1)


def world_from(path, dev):
    s = torch.load(path, map_location=dev, weights_only=False)
    m = World(**s.get("cfg", {})).to(dev)
    m.load_state_dict(s["net"])
    return m, s


def world_loss(m, x0, x2, a0, a1, ch, gdt, grp=None, rows=None, temp=0.1, far_w=0.3, nce_mode="life", sep=32, cross=None):
    B = len(ch)
    z, hid = m.encode(x0, x2, a0, a1)
    zt, zk, zg = z.split(B)
    lg = zt @ zk.T / temp
    y = torch.arange(B, device=z.device)
    if nce_mode == "life" and grp is not None:
        eye = torch.eye(B, dtype=torch.bool, device=z.device)
        keep = ((grp[:, None] == grp[None, :]) & ((rows[:, None] - rows[None, :]).abs() >= sep)) | eye
        lg = lg.masked_fill(~keep, float("-inf"))
    nce = 0.5 * (F.cross_entropy(lg, y) + F.cross_entropy(lg.T, y)) if nce_mode != "off" else torch.zeros((), device=z.device)
    lab = torch.where(gdt >= 0, gap_bin(gdt.clamp(min=0)), torch.full_like(gdt, FAR))
    w = torch.where(gdt >= 0, torch.ones_like(gdt, dtype=torch.float32), torch.full_like(gdt, far_w, dtype=torch.float32))
    ce_all = F.cross_entropy(m.logits(zt, zg), lab, reduction="none")
    ce_g = (ce_all * w).sum() / w.sum()
    ce_k = F.cross_entropy(m.logits(zt, zk), gap_bin(torch.full_like(gdt, L)))
    zp = m.step(zt, hid[:B], ch)
    dyn = (1 - (zp * zk.detach()).sum(-1)).mean()
    later = gdt >= L
    ce_p = F.cross_entropy(m.logits(zp[later], zg[later].detach()), gap_bin(gdt[later] - L)) if later.any() else torch.zeros((), device=z.device)
    loss = nce + ce_g + ce_k + dyn + 0.5 * ce_p
    with torch.no_grad():
        st = {"nce": float(nce), "nce_acc": float((lg.argmax(1) == y).float().mean()), "ce_g": float(ce_g), "ce_k": float(ce_k), "dyn_cos": float(1 - dyn), "ce_p": float(ce_p),
              "id_cos": float((zt * zk).sum(-1).mean())}
        if cross is not None and cross.any():
            st["ce_x"], st["ce_s"] = float(ce_all[cross].mean()), float(ce_all[~cross].mean()) if (~cross).any() else 0.0
    return loss, st


class Hands(nn.Module):
    STACK = (0, 1, 2, 4)

    def __init__(self, h=512, g=256):
        super().__init__()
        self.conv = trunk(len(self.STACK) * K)
        self.pads = nn.Sequential(nn.Linear(2 * (2 + NB), 64), nn.SiLU())
        self.mix = nn.Sequential(nn.LayerNorm(FLAT + 64), nn.Linear(FLAT + 64, h), nn.SiLU())
        self.gconv = trunk(K)
        self.gmix = nn.Sequential(nn.LayerNorm(FLAT), nn.Linear(FLAT, g), nn.SiLU())
        self.pi = nn.Sequential(nn.Linear(h + g + 1, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, NA))
        self.v = nn.Sequential(nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, BINS))
        nn.init.zeros_(self.v[-1].weight)
        nn.init.zeros_(self.v[-1].bias)
        with torch.no_grad():
            self.pi[-1].bias[STICK:] = -2.0

    def feat(self, xs, a0, a1):
        img = torch.cat([tok(x) for x in xs], -1).permute(0, 3, 1, 2)
        return self.mix(torch.cat([self.conv(img), self.pads(torch.cat([pad9(a0), pad9(a1)], -1))], -1))

    def goal(self, xg):
        return self.gmix(self.gconv(tok(xg).permute(0, 3, 1, 2)))

    def logits(self, f, gz, m):
        m = m.float().unsqueeze(-1)
        return self.pi(torch.cat([f, gz * m, m], -1)).float()


def policy(logits):
    p = 0.99 * logits[..., :STICK].float().softmax(-1) + 0.01 / STICK
    b = 0.98 * torch.sigmoid(logits[..., STICK:].float()) + 0.01
    return p, b


def logp(logits, a):
    p, b = policy(logits)
    s, bits = a[..., 0].long(), (a[..., 1:1 + NB] > 0).float()
    return p.log().gather(-1, s.unsqueeze(-1)).squeeze(-1) + (bits * b.log() + (1 - bits) * (1 - b).log()).sum(-1)


def sample(logits, gen=None):
    p, b = policy(logits)
    s = torch.multinomial(p.reshape(-1, STICK), 1, generator=gen).reshape(p.shape[:-1])
    return torch.cat([s.unsqueeze(-1), torch.bernoulli(b, generator=gen).long()], -1).to(torch.uint8)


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


def hands_loss(hd, th, xs, a0, a1, xg, gm, act, G, prac, beta=1.0, wmax=20.0):
    f = hd.feat(xs, a0, a1)
    gz = hd.goal(xg)
    lg = hd.logits(f, gz, gm)
    vl = hd.v(f)
    v = th.mean(vl).detach()
    lv = th.loss(vl, G)
    A = G - v
    sd = A.std().clamp(min=1e-3)
    keep = (~prac | (A > 0)).float()
    w = (torch.exp((A / sd).clamp(-3.0, 3.0) / beta).clamp(max=wmax) * keep).detach()
    lp = logp(lg, act)
    lpi = -(w * lp).sum() / w.sum().clamp(min=1.0)
    with torch.no_grad():
        st = {"awr_w": float(w.mean()), "adv_sd": float(sd), "v": float(v.mean()), "G": float(G.mean()), "lp": float(lp.mean()), "kept": float(keep.mean())}
    return lpi, lv.mean(), st


class Resid(nn.Module):
    STACK = Hands.STACK

    def __init__(self, h=512):
        super().__init__()
        self.conv = trunk(len(self.STACK) * K)
        self.pads = nn.Sequential(nn.Linear(2 * (2 + NB), 64), nn.SiLU())
        self.mix = nn.Sequential(nn.LayerNorm(FLAT + 64), nn.Linear(FLAT + 64, h), nn.SiLU())
        self.d = nn.Sequential(nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, NA))
        self.v = nn.Sequential(nn.Linear(h, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, 2 * BINS))
        for m in (self.d[-1], self.v[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    feat = Hands.feat

    def forward(self, xs, a0, a1):
        f = self.feat(xs, a0, a1)
        return self.d(f).float(), self.v(f).view(-1, 2, BINS)


def resid_from(path, dev):
    net = Resid().to(dev)
    s = torch.load(path, map_location=dev, weights_only=False) if path and Path(path).exists() else {}
    sd = s.get("net", {})
    if s.get("kind") == "resid":
        net.load_state_dict(sd)
    elif sd:
        sd = {k: v for k, v in sd.items() if k.split(".")[0] in ("conv", "pads", "mix", "v")}
        for k in ("v.3.weight", "v.3.bias"):
            if k in sd:
                sd[k] = torch.cat([sd[k], sd[k]])
        net.load_state_dict(sd, strict=False)
    return net, s


def kl_ref(ref, cur):
    p0, b0 = policy(ref)
    p1, b1 = policy(cur)
    return (p0 * (p0.log() - p1.log())).sum(-1) + (b0 * (b0.log() - b1.log()) + (1 - b0) * ((1 - b0).log() - (1 - b1).log())).sum(-1)


@torch.no_grad()
def centred(A, m, sig=0.5, beta=1.0, wmax=20.0):
    on = m > 0
    sd = A[on].std().clamp(min=sig) if int(on.sum()) > 1 else torch.as_tensor(sig, device=A.device)
    w = torch.exp((A / sd).clamp(-3.0, 3.0) / beta).clamp(max=wmax)
    return w, w - (w * m).sum() / m.sum().clamp(min=1.0)


def resid_loss(net, th, xs, a0, a1, hl, act, G, lb, par, kl=0.5, beta=1.0, sig=0.5, wmax=20.0, pi=True, vmask=None):
    d, vl = net(xs, a0, a1)
    lg = hl.float() + d
    idx = torch.arange(len(G), device=G.device)
    par = torch.as_tensor(par, device=G.device).long()
    v = th.mean(vl[idx, 1 - par]).detach()
    m = vmask if vmask is not None else torch.ones_like(G)
    lv = (th.loss(vl[idx, par], G) * m).sum() / m.sum().clamp(min=1.0)
    A = G - v
    w, wc = centred(A, m, sig, beta, wmax)
    lp = logp(lg, act)
    lpi = -(wc * lp).mean()
    k = kl_ref(hl.float(), lg).mean()
    loss = lv + (lpi + kl * k if pi else 0.0)
    with torch.no_grad():
        ratio = torch.exp(logp(hl.float(), act) - lb.float())
        st = {"awr_w": float(w.mean()), "w_max": float(w.max()), "wc_abs": float(wc.abs().mean()), "ratio": float(ratio.mean()), "ratio_lo": float((ratio < 0.5).float().mean()),
              "adv_sd": float(A.std()), "v": float(v.mean()), "G": float(G.mean()), "lp": float(lp.mean()), "kl": float(k), "d_abs": float(d.abs().mean()), "d_max": float(d.abs().max())}
    return loss, st


def key_of(ch):
    ch = np.asarray(ch)
    btn = (ch[:, 1:1 + NB] > 0)
    mask = int(sum(1 << j for j in range(NB) if btn[:, j].any()))
    az = int((btn[:, 0] & btn[:, 2]).any())
    still = int(ch[0, 0] == NEUTRAL)
    return mask * 4 + az * 2 + still


class Library:
    def __init__(self, chunks, keys=None, wins=None):
        self.pads = np.asarray(chunks, np.uint8)
        self.keys = np.array([key_of(c) for c in self.pads]) if keys is None else np.asarray(keys)
        self.wins = np.zeros(len(self.pads), bool) if wins is None else np.asarray(wins, bool)
        self.groups = {k: np.flatnonzero(self.keys == k) for k in np.unique(self.keys)}
        self.dev = None
        self.t = None

    def to(self, dev):
        self.dev = dev
        self.t = pad9(torch.as_tensor(self.pads, device=dev))
        return self

    def __len__(self):
        return len(self.pads)

    def even(self, rng, allowed):
        allowed = np.asarray(allowed, bool)
        ks = [k for k, ix in self.groups.items() if allowed[ix].any()]
        if not ks:
            return -1
        k = ks[int(rng.integers(len(ks)))]
        ix = self.groups[k][allowed[self.groups[k]]]
        w = 1.0 + 3.0 * self.wins[ix]
        return int(ix[rng.choice(len(ix), p=w / w.sum())])

    def allow(self, masks):
        hit = np.isin(self.keys // 4, list(masks))
        return hit if hit.any() else np.ones(len(self.pads), bool)


def combo_masks(texts, names):
    idx = {n.upper().replace("-", "_"): j for j, n in enumerate(names)}
    out = []
    for s in texts or []:
        parts = [p for p in re.split(r"\+|,|\bthen\b|\s+", str(s).upper().replace("-", "_")) if p]
        bits = [idx[p] for p in parts if p in idx]
        if bits and len(bits) == len(parts):
            out.append(sum(1 << b for b in set(bits)))
    return sorted(set(out))


def ridge_fit(z, v, lam=1.0):
    X = np.c_[np.asarray(z, np.float64), np.ones(len(z))]
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ np.asarray(v, np.float64))


def ridge_above(z, w, bar):
    return np.asarray(z, np.float64) @ w[:-1] + w[-1] >= bar


def merge_plans(hp, held, mode, plans):
    for i, (pad, md, keep_stick) in plans.items():
        if keep_stick:
            hp[i, 1:] = pad[1:]
        else:
            hp[i] = pad
        held[i], mode[i] = False, md
    return hp, held, mode

    def state(self):
        return {"pads": self.pads, "keys": self.keys, "wins": self.wins}


def build_library(pads_ring, starts, rng, size=1024, wins=()):
    cands = np.stack([pads_ring(s) for s in starts]) if len(starts) else np.zeros((0, L, 1 + NB), np.uint8)
    keys = np.array([key_of(c) for c in cands])
    groups = {k: np.flatnonzero(keys == k) for k in np.unique(keys)}
    groups = {k: v for k, v in groups.items() if len(v) >= 3}
    out, ks = [], sorted(groups)
    win_pads = [np.asarray(w, np.uint8) for w in wins][: size // 8]
    while ks and len(out) < size - len(win_pads):
        for k in rng.permutation(ks):
            out.append(cands[groups[k][int(rng.integers(len(groups[k])))]])
            if len(out) >= size - len(win_pads):
                break
    pads = np.stack(out + win_pads) if out or win_pads else np.zeros((0, L, 1 + NB), np.uint8)
    flags = np.array([False] * len(out) + [True] * len(win_pads), bool)
    return Library(pads, wins=flags)


@torch.no_grad()
def pairwise(m, za, zb, chunk=64):
    with torch.autocast("cuda", torch.bfloat16, enabled=za.is_cuda):
        return torch.cat([m.dist(za[i:i + chunk, None], zb[None]).float() for i in range(0, len(za), chunk)])


class Graph:
    def __init__(self, m, zl, edge=50.0, k=8):
        self.m, self.zl = m, zl
        D = pairwise(m, zl, zl)
        D.fill_diagonal_(float("inf"))
        knn = D.topk(min(k, len(D) - 1), dim=1, largest=False).values[:, -1] if len(D) > 1 else D[:, :1]
        self.edge = max(float(edge), float(knn.median()))
        self.D = torch.where(D <= self.edge, D, torch.full_like(D, float("inf")))
        self.ctg = None

    @torch.no_grad()
    def plan(self, zt, iters=400):
        if not len(zt):
            self.ctg = torch.zeros(len(self.zl), 0, device=self.zl.device)
            return self.ctg
        to_t = pairwise(self.m, self.zl, zt)
        ctg = torch.where(to_t <= self.edge, to_t, torch.full_like(to_t, float("inf")))
        for _ in range(iters):
            new = torch.minimum(ctg, torch.stack([(self.D + ctg[None, :, j]).amin(1) for j in range(ctg.shape[1])], 1))
            if torch.equal(new, ctg):
                break
            ctg = new
        self.ctg = ctg
        return ctg

    @torch.no_grad()
    def waypoint(self, z, zt, j, lo=10.0):
        dz = self.m.dist(z[:, None], self.zl[None])
        direct = self.m.dist(z, zt[j])
        ctg = self.ctg[:, torch.as_tensor(j, device=self.ctg.device)].T
        cost = torch.where((dz >= lo) & (dz <= self.edge) & torch.isfinite(ctg), dz + ctg, torch.full_like(dz, float("inf")))
        best, k = cost.min(1)
        near = direct <= self.edge
        use = torch.isfinite(best) & ~near
        wz = torch.where(use[:, None], self.zl[k], zt[j])
        total = torch.where(near, direct, best)
        return wz, total, use


@torch.no_grad()
def search(m, z, hid, lib, wz, bodies_chunk=8):
    out, R = [], len(lib)
    ce = lib.ce if getattr(lib, "ce", None) is not None else m.chunks(lib.t)
    for s in range(0, len(z), bodies_chunk):
        zz, hh, ww = z[s:s + bodies_chunk], hid[s:s + bodies_chunk], wz[s:s + bodies_chunk]
        zp = m.step(zz, hh, ce=ce)
        out.append(m.dist(zp, ww.repeat_interleave(R, 0)).view(len(zz), R))
    return torch.cat(out) if out else torch.zeros(0, R, device=z.device)



SPEC = {"x": ((GRID[0], GRID[1], K), torch.int8), "a": ((1 + NB,), torch.uint8), "r": ((), torch.float32), "G": ((), torch.float32), "cnt": ((), torch.float32),
        "f": ((), torch.bool), "dead": ((), torch.bool), "h": ((), torch.bool), "lit": ((), torch.bool), "mode": ((), torch.uint8), "tg": ((), torch.int16), "seg": ((), torch.int64),
        "hl": ((NA,), torch.float16), "lb": ((), torch.float32), "jd": ((), torch.bool)}
MC_H = 1500


class Ring:
    def __init__(self, cap, n, arrays=None):
        self.n, self.c = n, cap // n
        if arrays is None:
            arrays = {k: torch.zeros((self.c, n, *s), dtype=d) for k, (s, d) in SPEC.items()}
            arrays["meta"] = torch.zeros(4, dtype=torch.int64)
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

    def add(self, x, a, f, lit, h, mode, tg):
        k, t = self.t % self.c, self.t
        prev = (t - 1) % self.c
        if t > 0:
            jump = np.abs(x.astype(np.int16) - self.x[prev].astype(np.int16)).mean((1, 2, 3)) > CUT
            cut = np.asarray(f, bool) | ~np.asarray(lit, bool) | ~self.lit[prev] | jump
            seg = self.seg[prev] + cut
        else:
            seg = np.zeros(self.n, np.int64)
        self.x[k], self.a[k], self.f[k], self.lit[k], self.h[k], self.mode[k], self.tg[k], self.seg[k] = x, a, f, lit, h, mode, tg, seg
        self.r[k], self.G[k], self.cnt[k], self.dead[k], self.hl[k], self.lb[k], self.jd[k] = 0.0, 0.0, 0.0, False, 0.0, 0.0, False
        self.t = t + 1
        return t

    def judge(self, lo, hi, i):
        lo, hi = max(int(lo), self.lo()), min(int(hi), self.t - 1)
        if hi >= lo:
            k = np.arange(lo, hi + 1) % self.c
            self.meta[1] += int((~self.jd[k, i]).sum())
            self.jd[k, i] = True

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
        return self.r[k, i] - self.cnt[k, i]

    def valid(self, rows, back, ahead):
        rows = np.asarray(rows)
        return (rows - back >= self.lo()) & (rows + ahead < self.t)

    def same(self, r1, r2, b):
        return self.seg[np.asarray(r1) % self.c, b] == self.seg[np.asarray(r2) % self.c, b]

    def anchors(self, rng, B, bodies=None, back=2, ahead=L, tries=8):
        bodies = np.arange(self.n) if bodies is None else np.asarray(bodies)
        out_r, out_b = [], []
        for _ in range(tries):
            r = rng.integers(self.lo() + back, self.t - ahead, B * 2)
            b = bodies[rng.integers(len(bodies), size=B * 2)]
            ok = self.same(r - back, r + ahead, b) & self.lit[r % self.c, b]
            out_r.append(r[ok])
            out_b.append(b[ok])
            if sum(map(len, out_r)) >= B:
                break
        r, b = np.concatenate(out_r)[:B], np.concatenate(out_b)[:B]
        return (r, b) if len(r) == B else (None, None)

    def lits(self, rng, B, bodies=None):
        bodies = np.arange(self.n) if bodies is None else np.asarray(bodies)
        r = rng.integers(self.lo() + 2, self.t, B * 4)
        b = bodies[rng.integers(len(bodies), size=B * 4)]
        ok = self.lit[r % self.c, b] & self.same(r - 2, r, b)
        return r[ok][:B], b[ok][:B]

    def state_rows(self, r, b):
        r = np.asarray(r)
        r2 = np.where(self.same(r - 2, r, b), r - 2, r)
        r1 = np.where(self.same(r - 1, r, b), r - 1, r)
        return r % self.c, r2 % self.c, r1 % self.c

    def chunk(self, r, b):
        k = (np.asarray(r)[:, None] + 1 + np.arange(L)) % self.c
        return self.a[k, np.asarray(b)[:, None]]

    def save(self, path):
        np.savez(path, **{k: getattr(self, k) for k in SPEC}, t=self.t)

    def load(self, path):
        with np.load(path) as z:
            for k in SPEC:
                if k in z.files and z[k].shape == getattr(self, k).shape:
                    getattr(self, k)[:] = z[k]
            self.t = int(z["t"])


def serve_inputs(hist_x, hist_a, age, offsets):
    xs = [np.where((age >= o)[:, None, None, None], hist_x[-1 - o], hist_x[-1]) for o in offsets]
    return xs, hist_a[-1], np.where((age >= 1)[:, None], hist_a[-2], hist_a[-1])


def gather(src, rows, bodies, dev):
    idx = torch.as_tensor(np.asarray(rows) * src.shape[1] + np.asarray(bodies), dtype=torch.long)
    flat = src.reshape(src.shape[0] * src.shape[1], *src.shape[2:])
    return torch.index_select(flat, 0, idx).pin_memory().to(dev, non_blocking=True)


def trajectory_goals(ring, r, b, rng, horizon=300, floor=L):
    dt = (np.exp(rng.uniform(0.0, np.log(horizon + 1), len(r))) - 1).astype(np.int64)
    ok = np.zeros(len(r), bool)
    for _ in range(6):
        g = r + dt
        good = (g < ring.t) & ring.same(r, np.minimum(g, ring.t - 1), b) & ring.lit[np.minimum(g, ring.t - 1) % ring.c, b]
        ok |= good
        dt = np.where(ok, dt, np.minimum(dt, np.maximum(dt // 4, floor)))
    return r + dt, ok


def grouped_anchors(ring, rng, B, bodies=None, group=8, spread=300):
    s, sb = ring.anchors(rng, max(1, B // group), bodies)
    if s is None:
        return None, None, None
    G = len(s)
    r = s[:, None] + rng.integers(-spread, spread + 1, (G, group * 3))
    r[:, 0] = s
    b = np.repeat(sb[:, None], group * 3, 1)
    rr = np.clip(r, ring.lo() + 2, ring.t - L - 1)
    ok = (rr == r) & ring.same(r - 2, r + L, b) & ring.same(r, s[:, None], b) & ring.lit[rr % ring.c, b]
    out_r, out_b, out_g = [], [], []
    for g in range(G):
        k = np.flatnonzero(ok[g])[:group]
        out_r.append(r[g, k])
        out_b.append(b[g, k])
        out_g.append(np.full(len(k), g))
    return np.concatenate(out_r), np.concatenate(out_b), np.concatenate(out_g)


def fetch(ring, X, A, rows, bs, dev):
    k0, k2, k1 = ring.state_rows(rows, bs)
    return gather(X, k0, bs, dev), gather(X, k2, bs, dev), gather(A, k0, bs, dev), gather(A, k1, bs, dev)


def world_batch(ring, X, A, rng, B, dev, bodies=None, horizon=600, group=8):
    if group > 1:
        r, b, grp = grouped_anchors(ring, rng, B, bodies, group)
    else:
        (r, b), grp = ring.anchors(rng, B, bodies), None
    if r is None or len(r) < 16:
        return None
    tg, ok = trajectory_goals(ring, r, b, rng, horizon)
    gr = np.where(ok, tg, r + L)
    gdt = torch.as_tensor(gr - r, device=dev)
    x0, x2, a0, a1 = fetch(ring, X, A, np.concatenate([r, r + L, gr]), np.concatenate([b, b, b]), dev)
    ch = pad9(torch.as_tensor(ring.chunk(r, b), device=dev))
    grp_t = torch.as_tensor(grp if grp is not None else np.arange(len(r)), device=dev)
    return x0, x2, a0, a1, ch, gdt, grp_t, torch.as_tensor(r, device=dev), (r, b)


def cross_batch(rings, XA, tab, rng, B, dev, bodies, horizon=600):
    k = rng.integers(len(tab["run_i"]), size=B * 4)
    f = rng.random(B * 4) < 0.5
    side = lambda u, v: np.where(f, tab[v][k], tab[u][k])
    qa, ra, ba = side("run_i", "run_j"), side("row_i", "row_j"), side("body_i", "body_j")
    qp, rp, bp = side("run_j", "run_i"), side("row_j", "row_i"), side("body_j", "body_i")
    ok = np.isin(ba, bodies) & np.isin(bp, bodies)
    gr = rp.copy()
    for q, ring in enumerate(rings):
        s = qa == q
        ok[s] &= ring.valid(ra[s], 2, L) & ring.same(ra[s] - 2, ra[s] + L, ba[s]) & ring.lit[ra[s] % ring.c, ba[s]]
        s = qp == q
        g, good = trajectory_goals(ring, rp[s], bp[s], rng, horizon)
        gr[s], ok[s] = np.where(good, g, rp[s]), ok[s] & ring.valid(rp[s], 0, 0)
    use = np.flatnonzero(ok)[:B]
    if len(use) < 16:
        return None
    qa, ra, ba, qp, rp, bp, gr = (v[use] for v in (qa, ra, ba, qp, rp, bp, gr))
    parts = [fetch_mixed(rings, XA, qa, ra, ba, dev), fetch_mixed(rings, XA, qa, ra + L, ba, dev), fetch_mixed(rings, XA, qp, gr, bp, dev)]
    ch = np.zeros((len(use), L, 1 + NB), np.uint8)
    for q, ring in enumerate(rings):
        s = qa == q
        if s.any():
            ch[s] = ring.chunk(ra[s], ba[s])
    xs = [torch.cat([p[j] for p in parts]) for j in range(4)]
    return xs[0], xs[1], xs[2], xs[3], pad9(torch.as_tensor(ch, device=dev)), torch.as_tensor(gr - rp, device=dev)


def fetch_mixed(rings, XA, q, rows, bs, dev):
    order = np.argsort(q, kind="stable")
    parts = [fetch(rings[k], XA[k][0], XA[k][1], rows[order][q[order] == k], bs[order][q[order] == k], dev) for k in np.unique(q)]
    inv = torch.as_tensor(np.argsort(order), device=dev)
    return [torch.cat([p[j] for p in parts])[inv] for j in range(4)]


def merge_batches(s, c):
    bs, bc = len(s[4]), len(c[4])
    xs = [torch.cat([u for pair in zip(s[j].split(bs), c[j].split(bc)) for u in pair]) for j in range(4)]
    cross = torch.cat([torch.zeros(bs, dtype=torch.bool), torch.ones(bc, dtype=torch.bool)]).to(s[4].device)
    return xs[0], xs[1], xs[2], xs[3], torch.cat([s[4], c[4]]), torch.cat([s[5], c[5]]), cross
