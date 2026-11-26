import hashlib
import json
import math
import os
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import contextlib

from couch.adapter.base import BETWEEN, CELLS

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
EVENTS = ("objective", "progress", "hurt")
OUTCOMES = EVENTS + ("death",)
LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
SPAN = 27
UNIT = 100.0
BAND = 3  # curiosity is paid at a place at most this far behind the furthest a body has reached since power-on
EASE_P, RATE, HOLD = 0.2, 0.05, 20  # progress: the soft reading's easing a tick, and the most the potential moves a tick (places)
JUMP, SURE = 2.5, 10  # a step of the reading further than the rate limit pays in 5 s, held by most readings from SURE ticks before to SURE after, is taken at once
STILL_PICTURE = 2.0  # mean token change a tick under which the picture is frozen (a paused screen changes ~0.9, running ~12.7)
MARGIN = 64
PLACES, NAMED = 32, 3
GUESS, VIEW = 6, 48
SIZES = {"S": dict(d=384, layers=6, heads=6), "M": dict(d=768, layers=12, heads=12), "L": dict(d=1024, layers=16, heads=16)}
EYES = ("enc.",)
BRAIN = ("inp_a", "inp_s", "inp_f", "blocks.", "norm.", "mem.", "mem_out.")
WORLD = ("roll", "dec.", "hind.", "out.", "gain", "guess")
POLICY = ("pi.", "eff.", "fast_", "sw.", "hold_b")
CRITIC = ("v.",)
CREDIT = ("u.",)
DEPTH = ("depth.", "where.")
PARTS = {"eyes": EYES, "brain": BRAIN, "world": WORLD, "policy": POLICY, "critic": CRITIC, "credit": CREDIT, "depth": DEPTH}
DRAWN, HELD = 0.995, 0.005
FIELDS = {"tok": ((*GRID, K), np.int8), "pad": ((1 + NB,), np.uint8), "mu": ((NA + 1,), np.float16), "m": ((NMEM,), np.float16), "sc": ((NSC,), np.float16),
          "ev": ((len(EVENTS),), np.float16), "since": ((), np.uint8), "lid": ((), np.int32), "first": ((), np.bool_), "lit": ((), np.bool_), "fresh": ((), np.bool_),
          "cut": ((), np.bool_), "ok": ((), np.bool_), "went": ((), np.float16), "rung": ((), np.int8), "top": ((), np.int8)}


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
    return ((s - DRAWN).abs() < 1e-3) | ((s - HELD).abs() < 1e-3)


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


def kl_pp(pp, qq):
    """KL of two sets of pad odds as kl_probs weighs them (stick and buttons by the first's switch odds), both given as odds."""
    p0, b0, s0 = pp[..., :STICK].float().clamp(min=1e-6), pp[..., STICK:NA].float().clamp(1e-6, 1 - 1e-6), pp[..., NA].float().clamp(1e-6, 1 - 1e-6)
    p1, b1, s1 = qq[..., :STICK].float().clamp(min=1e-6), qq[..., STICK:NA].float().clamp(1e-6, 1 - 1e-6), qq[..., NA].float().clamp(1e-6, 1 - 1e-6)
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
    """Weights of the depth pay removed 11-25 (v2), kept so a checkpoint and its optimizer state load; nothing reads or trains them."""

    def __init__(self, d=256):
        super().__init__()
        self.eye = nn.Sequential(nn.Conv2d(K, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 256, 3, 2, 1), nn.GELU(), nn.Conv2d(256, 256, 3, 2, 1), nn.GELU(), nn.Flatten(),
                                 nn.Linear(256 * 4 * 5, d))
        self.time = nn.ModuleList(nn.Conv1d(d, d, 3, dilation=k) for k in (1, 3, 9))
        self.out = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, 3))
        self.register_buffer("far", torch.zeros(()))
        self.register_buffer("seen", torch.zeros((), dtype=torch.long))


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


def heat(seen, most):
    on = np.asarray(seen, np.float64)[1:]
    reach = np.r_[1.0, on[::-1].cumsum()[::-1] / max(on.sum(), 1.0)]
    w = (reach + 0.002) ** -0.5
    return 1.0 + (most - 1.0) * (w - w.min()) / max(w.max() - w.min(), 1e-9)


def sunk(logits, floor=0.01, margin=2.0):
    lo = math.log(floor / (1 - floor)) - margin
    cells = logits[..., :STICK].float().log_softmax(-1)
    return F.relu(lo - logits[..., STICK:NA].float()).square().sum(-1), F.relu(math.log(0.01 / STICK) - margin - cells).square().sum(-1)


def tempered(logits, temp):
    # the buttons only (11-25 review: the stick was half of tempering's distance from the policy, which the far rule reads as drift, and it gained nothing
    # for B or Z; flattening the stick's top direction by 30-45% on the path risked falls)
    return torch.cat([logits[..., :STICK], logits[..., STICK:NA] / temp[..., None], logits[..., NA:]], -1)


def cooled(odds, temp, floor=0.01):
    b = ((odds[..., STICK:NA].float() - floor) / (1 - 2 * floor)).clamp(1e-9, 1 - 1e-9)
    return torch.cat([odds[..., :STICK].float(), (1 - 2 * floor) * torch.sigmoid(torch.logit(b) * temp[..., None]) + floor, odds[..., NA:].float()], -1)


class Progress:
    """Each body's progress on the goal's ladder: the place reader's soft reading (the expected place under its odds), eased (EASE_P a tick) and rate-limited
    (RATE places a tick). The pay is the change of that potential, both signs: going back and forth nets nothing, a fall costs what was gained, a brief misread
    moves little. A power-on or a death starts it again at the first reading (no pay); top is the furthest place since power-on (curiosity's frontier).
    11-25 (v2): the one-place-at-a-time tracker's steps did not follow height on the mountain (corr 0.00 with height gained over 3 s; look-alike neighbours
    flickered 13 steps on and 12 back a body-minute at the foot), while the eased soft reading did (+0.34, +0.44 on big changes). The actor reads the expected
    place over places on the way only and holds the potential (passes lit False) where "off the way" (0) is the reader's main reading: averaged in, it made
    a real plank crossing pay +0.20 net and 40% of crossings negative."""

    def __init__(self, n, record=False):
        self.phi, self.psi, self.top, self.fresh = np.zeros(n), np.zeros(n), np.zeros(n, np.int64), np.ones(n, bool)
        self.record, self.rec = record, np.zeros(n)  # record: pay only progress past the furthest this life has been (rec), nothing for going back
        self.held = np.zeros((HOLD, n))  # the potential's last HOLD ticks: the record moves only to ground held that long, so a brief misread pays nothing

    def reset(self):
        self.top[:], self.fresh[:] = 0, True

    @property
    def at(self):
        return np.clip(np.floor(self.psi + 0.5), 0, PLACES - 1).astype(np.int64)

    def step(self, soft, lit, first, died, ahead=None):
        soft, lit, first, died = np.asarray(soft, np.float64), np.asarray(lit, bool), np.asarray(first, bool), np.asarray(died, bool)
        self.top[first] = 0
        self.fresh |= first | died
        start = lit & self.fresh
        self.phi = np.where(start, soft, np.where(lit, self.phi + EASE_P * (soft - self.phi), self.phi))
        step = np.where(lit & ~start, np.clip(self.phi - self.psi, -RATE, RATE), 0.0)
        self.psi = np.where(start, self.phi, self.psi + step)
        if ahead is not None:
            # where the reading has made a sustained step further than JUMP (a warp, a door, a scene change, a fall: `ahead`, the reading the window settles at,
            # known at learn time) the potential takes it when it happens. 11-25: a warp is three places and the rate limit paid it over 7 s, so the crouch
            # that fired it had 0.2-0.6 of its 1.5 inside the two seconds credit reaches; on seven fresh warps its uncut credit was -0.3 sd, with the step
            # taken at once +1.7 (a Z press there that did nothing +0.04), and the potential moved a place within 2 s in 4 of 33 other visits (3 without)
            far = lit & ~start & np.isfinite(ahead) & (np.abs(np.where(np.isfinite(ahead), ahead, self.psi) - self.psi) > JUMP)
            step = np.where(far, ahead - (self.psi - step), step)
            self.phi, self.psi = np.where(far, ahead, self.phi), np.where(far, ahead, self.psi)
        self.fresh &= ~start
        self.top = np.where(lit, np.maximum(self.top, self.at), self.top)
        if self.record:
            # 11-25: a two-signed potential discounted per tick prices a fall or a death charge that comes later as a smaller loss, and a paused game cannot fall:
            # the fleet held START down on 15-34% of mountain ticks. Paying the life's record leaves nothing negative ahead to defer; a fall still costs through
            # the critic (new ground is further away). A death or a power-on starts a new record at the first reading.
            self.held = np.where(start[None], self.psi[None], np.where(lit[None], np.concatenate([self.held[1:], self.psi[None]]), self.held))
            self.rec = np.where(start, self.psi, self.rec)
            floor = self.held.min(0)
            pay = np.maximum(floor - self.rec, 0.0)
            self.rec = np.maximum(self.rec, floor)
            return pay.astype(np.float32)
        return step.astype(np.float32)


class Reader:
    def __init__(self, path, dev="cpu", k=15):
        self.dir, self.dev, self.k = Path(path), torch.device(dev), k
        self.known, self.goal, self.mem, self.at, self.files = set(), None, None, None, np.zeros(PLACES, np.int64)

    def __len__(self):
        return 0 if self.at is None else len(self.at)

    @staticmethod
    def see(x):
        return F.normalize(F.avg_pool2d(tok(x.reshape(-1, *GRID, K)).permute(0, 3, 1, 2), (3, 4)).flatten(1), dim=1)

    def scan(self):
        aim = self.dir / "goal.json"
        try:
            g = json.load(open(aim)) if aim.exists() else None
        except (OSError, ValueError):
            return False
        goal = (g["star"], tuple(p["name"] for p in g.get("know", {}).get("places", []))) if g else None
        changed = goal != self.goal
        if changed:
            self.goal, self.known, self.mem, self.at, self.files = goal, set(), None, None, np.zeros(PLACES, np.int64)
        new, at = [], []
        for f in sorted(self.dir.glob("*.npz")):
            if f.name in self.known or f.name.endswith(".tmp.npz"):
                continue
            try:
                with np.load(f) as z:
                    on = "ladder" not in z.files or goal is None or str(z["ladder"]) == json.dumps(list(goal[1]))
                    if (goal is None or str(z["goal"]) == goal[0]) and on and 0 <= int(z["at"]) < PLACES:
                        new.append(np.asarray(z["tok"]))
                        at += [int(z["at"])] * len(z["tok"])
                        self.files[int(z["at"])] += 1
            except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
                continue
            self.known.add(f.name)
        if new:
            x = torch.as_tensor(np.concatenate(new))
            with torch.no_grad():
                mem = torch.cat([self.see(x[i:i + 4096].to(self.dev)) for i in range(0, len(x), 4096)]).to(torch.float16 if self.dev.type == "cuda" else torch.float32)
            at = torch.as_tensor(at, device=self.dev)
            self.mem, self.at = (mem, at) if self.mem is None else (torch.cat([self.mem, mem]), torch.cat([self.at, at]))
        return changed

    @torch.no_grad()
    def read(self, x):
        x = x.reshape(-1, *GRID, K)
        if self.mem is None:
            z = torch.zeros(len(x), device=self.dev)
            return z, z + 1.0, z
        k, vals, idx = min(self.k, len(self.at)), [], []
        for i in range(0, len(x), 1024):
            top = (self.see(x[i:i + 1024].to(self.dev)).to(self.mem.dtype) @ self.mem.T).float().topk(k, dim=1)
            vals.append(top.values)
            idx.append(top.indices)
        vals, idx = torch.cat(vals), torch.cat(idx)
        p = torch.zeros(len(x), PLACES, device=self.dev).scatter_add_(1, self.at[idx], vals.clamp(min=0) ** 8)
        p = p / p.sum(1, keepdim=True).clamp(min=1e-9)
        way = p[:, 1:].sum(1)
        return (p[:, 1:] @ torch.arange(1, PLACES, device=self.dev, dtype=torch.float32)) / way.clamp(min=1e-9), 1.0 - way, vals[:, 0]


@torch.no_grad()
def reads(net, bt, readable, reader=None):
    dev = bt["tok"].device
    if reader is not None:
        soft, off, _ = reader.read(bt["tok"].flatten(0, 1))
        return soft.view(bt["tok"].shape[:2]).cpu().numpy(), off.view(bt["tok"].shape[:2]).cpu().numpy()
    place, ok = torch.arange(PLACES, device=dev), readable.to(dev).clone()
    ok[0] = False
    flat = bt["tok"].flatten(0, 1)
    odds = torch.cat([net.where(flat[i:i + 2048]).float() for i in range(0, len(flat), 2048)]).masked_fill(~(ok | (place == 0)), -float("inf")).softmax(-1).view(*bt["tok"].shape[:2], PLACES)
    way = odds * ok
    return ((way @ place.float()) / way.sum(-1).clamp(min=1e-9)).cpu().numpy(), odds[..., 0].cpu().numpy()


def settled(soft, on, lid, H=SURE):
    """The reading each tick's surroundings agree on: the median of the readable readings from H ticks before to H after it within the same life; nan where
    fewer than half of them can be read."""
    v = np.pad(np.where(on, soft, np.nan), ((0, 0), (H, H)), constant_values=np.nan)
    life = np.pad(lid, ((0, 0), (H, H)), constant_values=-2)
    w = np.lib.stride_tricks.sliding_window_view(v, 2 * H + 1, axis=1)
    w = np.where(np.lib.stride_tricks.sliding_window_view(life, 2 * H + 1, axis=1) == lid[..., None], w, np.nan)
    n = np.isfinite(w).sum(-1)
    return np.where(n > H, np.nanmedian(np.where((n > 0)[..., None], w, 0.0), -1), np.nan)


def repaid(bt, soft, off, home=None, jump=False):
    lit, first, lid, cut, rung = (bt[k].cpu().numpy() for k in ("lit", "first", "lid", "cut", "rung"))
    B, L = lit.shape
    ahead = settled(soft, lit & (off < 0.5), lid) if jump else None
    ladder, went, after, born = Progress(B), np.zeros((B, L), np.float32), np.zeros(B, bool), []
    known = rung[:, 0] > 0
    ladder.phi[known] = ladder.psi[known] = rung[known, 0]
    ladder.fresh[known] = False
    for j in range(L):
        died = (lid[:, j] != lid[:, j - 1]) & (lid[:, j - 1] >= 0) & ~first[:, j] if j else np.zeros(B, bool)
        after = (after | died) & ~first[:, j]
        on = lit[:, j] & (off[:, j] < 0.5)
        begins = on & (ladder.fresh | first[:, j] | died)
        went[:, j] = ladder.step(soft[:, j], on, first[:, j], died, None if ahead is None else ahead[:, j])
        born += soft[begins & after, j].tolist()
        after &= ~begins
        if home is not None:
            went[:, j] -= np.where(cut[:, j] & ~ladder.fresh, np.maximum(ladder.psi - home, 0.0), 0.0)
    return torch.as_tensor(went, device=bt["tok"].device), born


def reread(net, bt, readable, home=None, reader=None, jump=False):
    return repaid(bt, *reads(net, bt, readable, reader), home, jump)


def renumber(w, b, was=None):
    """A place reading's last layer carried over to a new ladder: was[j] is the old number of new place j (0: a new place, read nowhere until the store teaches it);
    without was (a new goal) every place is unread and every frame reads 0, off the way."""
    if was is None:
        return torch.zeros_like(w), torch.zeros_like(b)
    W, B = w.clone(), b.clone()
    for j, old in enumerate(was):
        W[j], B[j] = (w[old], b[old]) if old > 0 or j == 0 else (torch.zeros_like(w[0]), b.min() - 1)
    return W, B


def follow(net, stepped, before, after, aim, *more):
    """The goal or its ladder changed under a running learner (before, after: the store's (goal, place names)): its place reading and its counts of steps on to each
    place (and any other per-place counts in `more`) are carried over to the new numbers on the same goal (aim["was"]), and cleared for a new goal. True when renumbered."""
    was = aim.get("was") if after[0] == before[0] and len(aim.get("was") or []) == len(after[1]) + 1 else None
    if was is not None and [after[1][j - 1] for j, o in sorted(enumerate(was), key=lambda x: x[1]) if o > 0] != list(before[1]):
        was = None
    last = net.where.eye[-1]
    with torch.no_grad():
        w, b = renumber(last.weight, last.bias, was)
        last.weight.copy_(w)
        last.bias.copy_(b)
    for counts in (stepped, *more):
        counts[:] = [counts[o] if o > 0 or j == 0 else 0 for j, o in enumerate(was)] + [0] * (len(counts) - len(was)) if was else 0
    return was is not None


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
    cur = net.state_dict()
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


def forecast_loss(net, h, bt, P, anchors=48, gen=None, shuffle=False, views=None):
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
        if len(apart):
            st["g_loss"] = float(apart.mean())
    return loss, st


def where_loss(net, lb):
    y = net.where(lb["tok"])
    loss = F.cross_entropy(y, lb["at"])
    with torch.no_grad():
        return loss, {"w_loss": float(loss), "w_right": float((y.argmax(-1) == lb["at"]).float().mean()), "w_n": len(lb["at"])}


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

    def charge(self, a, since, i):
        """A death at row a: the progress the life was paid from row `since` up to a is paid back on the death row, the life's last trained transition (the rows
        after it are out of training), so a dying life's progress nets zero, as a fall back to where it began would (11-25 review: the potential restarted free
        at a death, so to the critic dying at a height cost less than surviving a fall back). Returns the places charged."""
        if not self.live(a):
            return 0.0
        rows = np.arange(max(int(since), self.oldest), a + 1) % self.c
        gain = float(np.asarray(self.went[rows, i], np.float64).sum())
        if gain > 0:
            self.went[a % self.c, i] = np.float16(float(self.went[a % self.c, i]) - gain)
        return max(gain, 0.0)

    def fill(self, t, tok, pad, mu, m, sc, first, lit, fresh, lid, since, received, settled=None, went=0.0, rung=0, top=0):
        k = t % self.c
        self.went[k], self.rung[k], self.top[k] = went, rung, top
        self.ok[k] &= received
        self.tok[k], self.pad[k], self.mu[k], self.m[k], self.sc[k], self.first[k], self.lit[k], self.fresh[k], self.lid[k], self.since[k] = tok, pad, mu, m, sc, first, lit, fresh, lid, since
        self.head[1:] = t + 1 if settled is None else settled
        self.head[0] = t + 1


def left_pad(win, L):
    n = L - len(win["lit"])
    if n <= 0:
        return win
    out = {"pg": win["pg"], "m0": np.zeros_like(win["m0"]), "bold": win.get("bold", np.float32(1.0))}
    for k, v in win.items():
        if k in out:
            continue
        fill = np.repeat(v[:1], n, 0)
        if k in ("lit", "ok", "fresh", "first", "went", "rung", "top"):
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
    return {k: np.asarray(tp.read(k, rows, b)) for k in FIELDS if k not in ("m", "tok")} | {"tok": tp.frames(rows, b), "m0": np.asarray(tp.m[rows[1], b]), "pg": tp.native, "bold": np.float32(tp.meta.get("bold", 1.0))}


def stack_windows(wins):
    return {k: np.stack([w[k] for w in wins]) for k in wins[0]}


class Kept:
    def __init__(self, path, sure=False):
        self.dir, self.sure, self.at = Path(path), sure, {}
        self.dir.mkdir(parents=True, exist_ok=True)
        self.files = sorted(self.dir.glob("*.npz"))

    def ready(self):
        return [f for f in self.files if not self.sure or f.with_suffix(".ok").exists()]

    def place(self, f):
        if f not in self.at:
            try:
                self.at[f] = int(json.load(open(f.with_suffix(".ok"))).get("at", 0))
            except (OSError, ValueError, TypeError):
                self.at[f] = 0
        return self.at[f]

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
            np.savez(f, pg=tp.native, bold=np.float32(tp.meta.get("bold", 1.0)), **clip)
        tmp.replace(name)
        self.files.append(name)
        return True

    def window(self, rng, T, P, files=None, odds=None):
        files = self.ready() if files is None else files
        with np.load(files[rng.integers(len(files)) if odds is None else rng.choice(len(files), p=odds)]) as z:
            clip = {k: z[k] if k in z.files else np.zeros((len(z["lit"]),) + FIELDS[k][0], FIELDS[k][1]) for k in FIELDS}
            pg, bold = bool(z["pg"]), np.float32(z["bold"]) if "bold" in z.files else np.float32(1.0)
        clip["mu"] = wide_mu(clip["mu"])
        n, L = len(clip["lit"]), P + T + 1
        end = n if n <= L or rng.random() < 0.5 else int(rng.integers(L, n + 1))
        lo = max(0, end - L)
        return left_pad({k: v[lo:end] for k, v in clip.items() if k != "m"} | {"m0": clip["m"][min(lo + 1, n - 1)], "pg": pg, "bold": bold}, L)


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
                        self.shown.append(np.full(len(z["tok"]), "kind" in z.files and str(z["kind"]) in ("screen", "pause")))  # a look of its own that ordinary frames would swamp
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
            # a choice screen, and the pause screen 'off the way' (11-25: 120 pause frames among ~13,000 at place 0 were drawn 0.1 times an update and the
            # potential still moved on 3 of 4 ticks after a START press), get half of their place's draws
            looks = [rest, scr] if (k in self.choices or k + 1 in self.choices or k == 0) and len(scr) >= NAMED and len(rest) else [np.flatnonzero(at == k)]
            pick += [rng.choice(g, size=(n // len(kinds) + 1) // len(looks) + 1) for g in looks]
        pick = rng.permutation(np.concatenate(pick))[:n]
        return {"tok": tok[pick], "at": at[pick]}


@torch.no_grad()
def vtrace(v, r, disc, rho, lam=0.95, rho_bar=1.0, c_bar=1.0):
    rc, cc = rho.clamp(max=rho_bar), lam * rho.clamp(max=c_bar)
    delta = rc * (r + disc * v[:, 1:] - v[:, :-1])
    vs = v[:, :-1] + discounted_sum(delta, disc * cc)
    return vs, r + disc * torch.cat([vs[:, 1:], v[:, -1:]], 1) - v[:, :-1]


def credited(v, r, disc, rho, valid, lam=0.95, near=None, free=None):
    """V-trace's value targets (the critic's), and the advantage the credit head is fitted on: V-trace's, or on windows inside the trust region (near, a mask
    over windows) the plain lambda-return, whose trace no importance weight cuts. 11-25: with a 51-way pad lam x min(1, rho) kept half of a pay 1 s after a
    decision and a third 2 s after on ordinary play (medians 0.47 and 0.17), and one redraw the learner found unlikely zeroed everything behind it: the crouch
    that fired each of five warps was credited -0.27 sd on average (uncut +1.8) and the credit head's worth of Z on the warp point stood at -0.27. Inside the
    trust region the play is the policy's own to within the anchor's step, as in PPO; a seam or an unlogged row still ends the trace. free: the weights of
    that return (default 1 on valid rows; the caller keeps V-trace's weight on a forced draw, which was never the policy's)."""
    vs, adv = vtrace(v, r, disc, rho * valid, lam)
    if near is not None:
        adv = torch.where(near[:, None], vtrace(v, r, disc, valid.float() if free is None else free, lam)[1], adv)
    return vs, adv


def rewards(ev, cut, prices):
    w = torch.tensor([prices["objective"], prices["progress"], -prices["hurt"]], device=ev.device)
    return ev.float() @ w - prices["death"] * cut.float()


def priced(prices):
    return {"place": 0.0, "wonder": 0.0, "effort": 0.0, "press": 0.0, "still": 0.0} | prices


def returns(rew, cut, lid, gamma, ok=None):
    R, acc = np.zeros(len(rew), np.float32), 0.0
    for t in range(len(rew) - 1, -1, -1):
        if t == len(rew) - 1 or cut[t] or lid[t + 1] != lid[t] or (ok is not None and not ok[t]):
            acc = 0.0
        else:
            acc = rew[t + 1] + gamma * acc
        R[t] = acc
    return R


def parts(net, th, bt, h, P, prices, gamma, track=True):
    pad, lid, cut = bt["pad"], bt["lid"], bt["cut"]
    T = pad.shape[1] - P - 1
    now, nxt = slice(P, P + T), slice(P + 1, P + T + 1)
    ef = (pad[..., 1:] > 0).float().unfold(1, EFF, 1)[:, P - EFF:P - EFF + T].transpose(-1, -2).flatten(-2)
    sw = bt["fresh"][:, now]
    with torch.autocast(h.device.type, enabled=False):
        h = h.float()
        still = h.detach()
        vlg, worth = net.v(still[:, P:]), net.u(still[:, now])
        lg, held = net.act(still[:, now], ef, bt["since"][:, now]), net.act(h[:, now], ef, bt["since"][:, now])
    same = lid[:, nxt] == lid[:, now]
    continuing = same & ~cut[:, nxt]
    went, awe = bt["went"][:, nxt].float() * same, torch.zeros_like(same, dtype=torch.float32)
    if priced(prices)["wonder"] > 0:
        with torch.no_grad():
            unsure, whole = wonders(net, still, pad, P, T)
            # paid at the body's frontier on the goal's ladder: a place at most BAND behind the furthest it has reached since power-on (11-25 v2: the mask by scene
            # changes since power-on flipped off and on as game sessions aged; the ladder's frontier needs no clock)
            top, rung = bt["top"][:, now].long(), bt["rung"][:, now].long()
            deep = (top > 0) & (rung >= top - BAND) & bt["lit"][:, now] & whole & same
            if deep.any() and track:
                net.guess_mean.copy_(unsure[deep].mean() if net.guess_mean == 0 else net.guess_mean.lerp(unsure[deep].mean(), 0.01))
            change = (bt["tok"][:, 1:].float() - bt["tok"][:, :-1].float()).abs().mean((-3, -2, -1))
            moved = torch.minimum(change[:, P:P + T], change[:, P - 1:P + T - 1])  # into the next tick and into this one: a pause toggle sits between frozen frames
            typical = torch.quantile(moved[deep].float(), 0.75) if int(deep.sum()) > 8 else moved.new_ones(())
            awe = (unsure / net.guess_mean.clamp(min=1e-9)).clamp(max=5.0) * deep * (moved / typical.clamp(min=1e-6)).clamp(max=1.0)
    r = (rewards(bt["ev"][:, nxt], cut[:, nxt], prices) + priced(prices)["place"] * went) * same + priced(prices)["wonder"] * awe
    effort = torch.zeros_like(r)
    if priced(prices)["effort"] > 0 or priced(prices)["press"] > 0 or priced(prices)["still"] > 0:  # a person's play costs effort: a new stick draw, a button newly pressed, time on a frozen picture
        with torch.no_grad():
            lit_now = bt["lit"][:, now].float()
            pressed = ((pad[:, now, 1:] > 0) & ~(pad[:, P - 1:P + T - 1, 1:] > 0)).float().sum(-1)
            frozen = (bt["tok"][:, P + 1:P + T + 1].float() - bt["tok"][:, P:P + T].float()).abs().mean((-3, -2, -1)) < STILL_PICTURE
            effort = (priced(prices)["effort"] * sw.float() + priced(prices)["press"] * pressed + priced(prices)["still"] * frozen.float()) * lit_now
        r = r - effort
    return dict(lg=lg, held=held, vlg=vlg, v=th.mean(vlg), u=worth, a=pad[:, now], sw=sw, lp=logp(lg, pad[:, now], sw, net.floor), f=bt["lit"][:, now],
                valid=bt["ok"][:, now] & ~cut[:, now] & same, r=r, rx=r - priced(prices)["wonder"] * awe, disc=gamma * continuing.float(), went=went, awe=awe, effort=effort)


@torch.no_grad()
def own_policy(net, bt, P):
    T = bt["pad"].shape[1] - P - 1
    ef = (bt["pad"][..., 1:] > 0).float().unfold(1, EFF, 1)[:, P - EFF:P - EFF + T].transpose(-1, -2).flatten(-2)
    h = unroll(net, bt)[:, P:P + T].float()
    with torch.autocast(h.device.type, enabled=False):
        return probs(net.act(h, ef, bt["since"][:, P:P + T]), net.floor)


def rl_loss(net, th, bt, h, P, prices, gamma=0.995, lam=0.95, ent_w=3e-3, kl_w=1.0, adv_sd=1.0, tilt=10.0, q=None, ref=None, base=None, step=0.0, cap=1.5, alive_w=0.0, stick_w=None, plain=None, reach=False, fill=True):
    """The policy, critic and credit losses on a replayed window; the wonder-free critic vx is fitted on the real rows. A burst's first tick (a forced draw: the actor
    drew the pad at random) keeps its odds for the off-policy correction, while the anchor and the credit score read the policy's own odds there.
    ref = (mask over windows, odds): windows replayed from an earlier run, where
    the anchor's target is those odds (the network the run started from) with no lean, while the taped odds still correct the critic.
    base (odds of a reference network on every row) with step > 0: the anchor's target is base leaned by the credit head, the lean scaled so the target sits
    `step` nats a decision from base on average (each part capped at `cap` logits): every update moves toward one reference by a bounded step, instead of
    re-leaning the odds just played by tilt (11-25: that compounded each step on the last, 0.5 nats a decision in 30 minutes, the learning fleet below its start).
    fill False: the lean is tilt times the credit head's worth, scaled DOWN to the budget where it exceeds it and never up to it. 11-25: scaled up to fill the
    budget (1.5-1.75x in the fleet) the lean was the sign of the credit head's worth times the cap on every part it had any opinion of, so the cap flattened
    strong evidence and weak into the same step: on held-out visits the credit head put a crouch in the hollow at +0.25 spreads and on ordinary play at +0.09,
    and the target raised Z 4x in both."""
    q = q if q is not None else parts(net, th, bt, h, P, prices, gamma)
    T = q["lp"].shape[1]
    mu = bt["mu"][:, P:P + T].float()
    lmu = logp_probs(mu, q["a"], q["sw"])
    logged = torch.isfinite(mu).all(-1) & (mu[..., :STICK].sum(-1) > 0) & lmu.isfinite() & q["lp"].isfinite()
    valid = q["valid"] & logged
    rho = torch.where(logged, (q["lp"].detach() - lmu).clamp(max=20).exp(), 0.0)
    vm, dm = valid.float(), (valid & q["f"]).float()
    nv, nd = vm.sum().clamp(min=1.0), dm.sum().clamp(min=1.0)
    # reach: on the run's own fresh play inside the trust region (not far, not replayed from an earlier hour, not a rehearsed clip) credit reaches as far as lam lets it;
    # reach 2: on a window replayed from the last hour as well, where it sits inside the trust region (the far rule moved the rest out of pg). 11-25: on 32 saved
    # warps the crouch's advantage with the pay at once was +0.73..+0.88 uncut and +0.04..+0.22 under V-trace's cut trace, which is what a third of every batch
    # (the replay) got; a rehearsed clip stays V-trace's, it was chosen for how it ended
    near = None if not reach else bt["pg"] if "rp" not in bt or "clip" not in bt else bt["pg"] & ~bt["clip"] & (~bt["rp"] if int(reach) < 2 else True)
    vs, adv = credited(q["v"].detach(), q["r"], q["disc"], rho, valid, lam, near, torch.where(forced(mu[..., NA]), rho * valid, vm))
    l_v = (th.loss(q["vlg"][:, :-1], vs) * vm).sum() / nv
    paid = [p for p in prices.values() if p > 0]
    credit = adv / max(adv_sd, 0.05 * min(paid)) if paid else torch.zeros_like(adv)
    own_odds = probs(q["held"], net.floor).detach()
    burst = logged & q["sw"] & ((mu[..., NA] - DRAWN).abs() < 1e-3)
    played = torch.where(logged[..., None], torch.where(burst[..., None], torch.cat([own_odds[..., :NA], mu[..., NA:]], -1), mu if plain is None else plain.float()), own_odds)
    if ref is not None:
        played = torch.where(ref[0][:, None, None], ref[1].float(), played)
    drew = q["sw"].float()
    drawn = torch.cat([F.one_hot(q["a"][..., 0].long(), STICK).float(), (q["a"][..., 1:1 + NB] > 0).float()], -1)
    # a button's score is the draw less the odds it was drawn with: on a boldly drawn tape the taped (tempered) odds, not the policy's own taken back out of them
    # (11-25 review: against the cooled odds a rare button's score had a positive mean where play is tempered, and the credit head's worth of B and Z took up
    # the average credit there)
    faced = played if plain is None else torch.where((logged & ~burst)[..., None], torch.cat([played[..., :STICK], mu[..., STICK:NA], played[..., NA:]], -1), played)
    score = torch.cat([(drawn - faced[..., :NA]) * drew[..., None], torch.where(forced(played[..., NA]), 0.0, drew - played[..., NA])[..., None]], -1)
    own = dm * bt["pg"][:, None]
    l_u = (((q["u"] * score).sum(-1) - credit).square() * own).sum() / own.sum().clamp(min=1.0)
    lean = tilt * q["u"].detach() * bt["pg"][:, None, None] if paid else torch.zeros_like(q["u"])
    d_st = {}
    if base is not None and step > 0:
        base = base.float()
        with torch.no_grad():
            k = torch.ones((), device=lean.device)
            for _ in range(3):  # the KL grows about as the square of the lean's scale: three rescalings land near the budget
                got = (kl_pp(tilted(base, (lean * k).clamp(-cap, cap)), base) * dm).sum() / nd
                k = (k * (step / got.clamp(min=1e-9)).sqrt()).clamp(max=50.0 if fill else 1.0)
            lean = (lean * k).clamp(-cap, cap)
            d_st |= {"lean_k": float(k), "kl_step": float((kl_pp(tilted(base, lean), base) * dm).sum() / nd), "kl_base": float((kl_probs(base, q["held"], net.floor) * dm).sum() / nd)}
        kl = kl_probs(tilted(base, lean), q["held"], net.floor)
    else:
        kl = kl_probs(tilted(played, lean), q["held"], net.floor)
    ent = entropy(q["lg"], net.floor)
    l_ent, l_kl = -(ent * dm).sum() / nd, (kl * dm).sum() / nd
    buttons, cells = sunk(q["lg"], net.floor)
    l_alive, l_cells = (buttons * dm).sum() / nd, (cells * dm).sum() / nd
    loss = l_v + l_u + ent_w * l_ent + kl_w * l_kl + alive_w * l_alive + (alive_w if stick_w is None else stick_w) * l_cells
    with torch.no_grad():
        ps = policy(q["lg"], net.floor)[0]
        st = {"v_loss": float(l_v), "u_loss": float(l_u), "u_abs": float((q["u"].abs().mean(-1) * dm).sum() / nd), "ent": float(-l_ent), "kl": float(l_kl),
              "kl_played": float((kl_probs(played, q["held"], net.floor) * dm).sum() / nd), "rho_mean": float((rho * dm).sum() / nd), "v_mean": float((q["v"][:, :-1] * vm).sum() / nv),
              "vs_max": float(vs.max()), "r_sum": float((q["r"] * vm).sum()), "p_still": float((ps[..., STILL] * dm).sum() / nd), "decisions": float(dm.sum()),
              "adv_sd_batch": float(adv[(own if reach else dm) > 0].std()) if int(((own if reach else dm) > 0).sum()) > 1 else 0.0, "bursts": float((burst.float() * dm).sum()),
              "burst_rho": float((rho * burst * dm).sum() / (burst.float() * dm).sum().clamp(min=1.0))} | d_st
        if ref is not None:
            dr = dm * ref[0][:, None].float()
            st["kl_ref"], st["replayed"] = float(torch.where(dr > 0, kl, 0.0).sum() / dr.sum().clamp(min=1.0)), float(dr.sum())
        st["went"] = float((q["went"] * vm).sum() / nv) * 600
        st["went_abs"] = float((q["went"].abs() * vm).sum() / nv) * 600
        st["awe"] = float((q["awe"] * vm).sum() / nv)
        st["effort"] = float((q["effort"] * vm).sum() / nv)
        st["sunk"], st["sunk_stick"] = float(l_alive), float(l_cells)
    return loss, st
