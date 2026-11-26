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

from couch.adapter.base import BETWEEN, CELLS, stick_dir

GRID, K = (15, 20), 64
STICK, NB = CELLS, 9
NA = STICK + NB
NSC, NSC_F = 8, 16
PROP = 6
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
EASE_P, RATE = 0.2, 0.05  # progress: the soft reading's easing a tick, and the most the potential moves a tick (places)
JUMP, SURE = 2.5, 10  # a step of the reading further than the rate limit pays in 5 s, held by most readings from SURE ticks before to SURE after, is taken at once
OFF_GRACE, OFF_SIM, JUMP_SIM, JUMP_OFF = 45, 0.72, 0.86, 0.25  # off-the-way decay grace (4.5s) & certainty; upward jump visual certainty
MAX_PER_PLACE = 500  # diverse embedding cap per positive place in Reader (keeps all place-0 frames; stops over-recorded places swamping neighbors)
STILL_PICTURE = 2.0  # mean token change a tick under which the picture is frozen (a paused screen changes ~0.9, running ~12.7)
MARGIN = 64
PLACES, NAMED = 64, 3
GUESS, VIEW = 6, 48
SIZES = {"S": dict(d=384, layers=6, heads=6), "M": dict(d=768, layers=12, heads=12), "L": dict(d=1024, layers=16, heads=16)}
EYES = ("enc.",)
BRAIN = ("inp_a", "inp_s", "inp_f", "inp_p", "blocks.", "norm.", "mem.", "mem_out.")
WORLD = ("roll", "dec.", "hind.", "out.", "gain", "guess")
POLICY = ("pi.", "eff.", "prev_s.", "prop_pi.", "sc_pi.", "fast_", "sw.", "hold_b")
CRITIC = ("v.", "sc_v.")
CREDIT = ("u.",)
DEPTH = ("depth.", "where.", "pref.")
PARTS = {"eyes": EYES, "brain": BRAIN, "world": WORLD, "policy": POLICY, "critic": CRITIC, "credit": CREDIT, "depth": DEPTH}
_STICK_XY_CPU = torch.tensor([stick_dir(c)[:2] if c != STILL else (0.0, 0.0) for c in range(STICK)], dtype=torch.float32)
DRAWN, HELD = 0.995, 0.005
FIELDS = {"tok": ((*GRID, K), np.int8), "pad": ((1 + NB,), np.uint8), "mu": ((NA + 1,), np.float16), "m": ((NMEM,), np.float16), "sc": ((NSC,), np.float16),
          "ev": ((len(EVENTS),), np.float16), "since": ((), np.uint8), "lid": ((), np.int32), "first": ((), np.bool_), "lit": ((), np.bool_), "fresh": ((), np.bool_),
          "cut": ((), np.bool_), "ok": ((), np.bool_), "went": ((), np.float16), "rung": ((), np.int8), "top": ((), np.int8)}


def tok(x):
    return (x.float() / 32.0).clamp(-4.0, 4.0)


def pad32(p):
    p = torch.as_tensor(p)
    return torch.cat([F.one_hot(p[..., 0].long(), STICK).float(), (p[..., 1:1 + NB] > 0).float()], -1)


def pure_policy(logits):
    p = logits[..., :STICK].float().softmax(-1).clamp(min=1e-6)
    b = torch.sigmoid(logits[..., STICK:NA].float()).clamp(min=1e-6, max=1 - 1e-6)
    s = torch.sigmoid(logits[..., NA].float()).clamp(min=1e-6, max=1 - 1e-6)
    return p, b, s


def pure_logp_pad(logits, a):
    s, bits = a[..., 0].long(), (a[..., 1:1 + NB] > 0).float()
    lp_s = F.log_softmax(logits[..., :STICK].float(), dim=-1).gather(-1, s.unsqueeze(-1)).squeeze(-1)
    lp_b = -F.binary_cross_entropy_with_logits(logits[..., STICK:NA].float(), bits, reduction="none").sum(-1)
    return lp_s + lp_b


def pure_logp_choice(logits, a, sw, free_sw=None):
    lp_sw = -F.binary_cross_entropy_with_logits(logits[..., NA].float(), sw.float(), reduction="none")
    if free_sw is not None:
        lp_sw = torch.where(free_sw, lp_sw, torch.zeros_like(lp_sw))
    return lp_sw + torch.where(sw, pure_logp_pad(logits, a), torch.zeros_like(lp_sw))


def sc_feat(sc):
    """Expand 8 game-agnostic HUD gauges [..., 8] -> [..., 16] with multi-scale sinusoidal phase features on
    progress & objective counters so multi-star / multi-phase / low-HP states are crisply separable for pi & v (H1/H6)."""
    s = sc.float()
    obj = s[..., 5:6] * 120.0
    prog = s[..., 4:5] * 100.0
    ang = torch.cat([obj * (2 * math.pi / 2.0), obj * (2 * math.pi / 8.0), obj * (2 * math.pi / 32.0), prog * (2 * math.pi / 16.0)], -1)
    return torch.cat([s, ang.sin(), ang.cos()], -1)


def pure_kl_logits(ref_logits, cur_logits, free_sw=None, btn_w=1.0):
    p0, b0, s0 = pure_policy(ref_logits.detach())
    lp1_s = F.log_softmax(cur_logits[..., :STICK].float(), dim=-1)
    kl_s = (p0 * (p0.log() - lp1_s)).sum(-1)
    z1_b = cur_logits[..., STICK:NA].float()
    kl_b = (b0 * (b0.log() - F.logsigmoid(z1_b)) + (1 - b0) * ((1 - b0).log() - F.logsigmoid(-z1_b))).sum(-1)
    z1_sw = cur_logits[..., NA].float()
    kl_sw = s0 * (s0.log() - F.logsigmoid(z1_sw)) + (1 - s0) * ((1 - s0).log() - F.logsigmoid(-z1_sw))
    if free_sw is not None:
        kl_sw = torch.where(free_sw, kl_sw, torch.zeros_like(kl_sw))
    return kl_sw + s0 * (kl_s + btn_w * kl_b)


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


def heat(seen, most):
    on = np.asarray(seen, np.float64)[1:]
    reach = np.r_[1.0, on[::-1].cumsum()[::-1] / max(on.sum(), 1.0)]
    w = (reach + 0.002) ** -0.5
    return 1.0 + (most - 1.0) * (w - w.min()) / max(w.max() - w.min(), 1e-9)


def sunk(logits, floor=0.01, margin=2.0):
    lo = math.log(floor / (1 - floor)) - margin
    cells = logits[..., :STICK].float().log_softmax(-1)
    return F.relu(lo - logits[..., STICK:NA].float()).square().sum(-1), F.relu(math.log(0.01 / STICK) - margin - cells).square().sum(-1)


def tempered(logits, temp, mask=None):
    b = logits[..., STICK:NA]
    t = temp[..., None]
    if mask is not None:
        m = torch.as_tensor(mask, device=b.device, dtype=torch.bool)
        b_hot = torch.where(m, b / t, b)
    else:
        b_hot = b / t
    return torch.cat([logits[..., :STICK], b_hot, logits[..., NA:]], -1)


def cooled(odds, temp, floor=0.01, mask=None):
    b = ((odds[..., STICK:NA].float() - floor) / (1 - 2 * floor)).clamp(1e-9, 1 - 1e-9)
    b_cool = (1 - 2 * floor) * torch.sigmoid(torch.logit(b) * temp[..., None]) + floor
    if mask is not None:
        m = torch.as_tensor(mask, device=b.device, dtype=torch.bool)
        b_cool = torch.where(m, b_cool, odds[..., STICK:NA].float())
    return torch.cat([odds[..., :STICK].float(), b_cool, odds[..., NA:].float()], -1)


class Progress:
    """Each body's progress on the goal's ladder: the place reader's soft reading (the expected place under its odds), eased (EASE_P a tick) and rate-limited
    (RATE places a tick). The pay is the change of that potential, both signs: going back and forth nets nothing, a fall costs what was gained, a brief misread
    moves little. A power-on or a death starts it again at the first reading (no pay); top is the furthest place since power-on.
    11-25 (v2): the one-place-at-a-time tracker's steps did not follow height on the mountain (corr 0.00 with height gained over 3 s; look-alike neighbours
    flickered 13 steps on and 12 back a body-minute at the foot), while the eased soft reading did (+0.34, +0.44 on big changes). The actor reads the expected
    place over places on the way only and holds the potential (passes lit False) where "off the way" (0) is the reader's main reading: averaged in, it made
    a real plank crossing pay +0.20 net and 40% of crossings negative."""

    def __init__(self, n):
        self.phi, self.psi, self.top, self.fresh, self.off_streak = np.zeros(n), np.zeros(n), np.zeros(n, np.int64), np.ones(n, bool), np.zeros(n, np.int64)

    def reset(self):
        self.top[:], self.fresh[:], self.off_streak[:] = 0, True, 0

    @property
    def at(self):
        return np.clip(np.floor(self.psi + 0.5), 0, PLACES - 1).astype(np.int64)

    def step(self, soft, lit, first, died, ahead=None, off_known=None, home=None, sure_up=None):
        soft, lit, first, died = np.asarray(soft, np.float64), np.asarray(lit, bool), np.asarray(first, bool), np.asarray(died, bool)
        self.top[first] = 0
        self.fresh |= first | died
        start = lit & self.fresh
        self.phi = np.where(start, soft, np.where(lit, self.phi + EASE_P * (soft - self.phi), self.phi))
        step = np.where(lit & ~start, np.clip(self.phi - self.psi, -RATE, RATE), 0.0)
        self.psi = np.where(start, self.phi, self.psi + step)
        if ahead is not None:
            far = lit & ~start & np.isfinite(ahead) & (np.abs(np.where(np.isfinite(ahead), ahead, self.psi) - self.psi) > JUMP)
            if sure_up is not None:
                far &= (np.where(np.isfinite(ahead), ahead, self.psi) <= self.psi) | np.asarray(sure_up, bool)
            step = np.where(far, ahead - (self.psi - step), step)
            self.phi, self.psi = np.where(far, ahead, self.phi), np.where(far, ahead, self.psi)
        if off_known is not None and home is not None:
            off_m = np.asarray(off_known, bool) & ~lit & ~self.fresh & ~first & ~died
            self.off_streak = np.where(lit | first | died, 0, np.where(off_m, self.off_streak + 1, self.off_streak))
            decay_m = off_m & (self.off_streak > OFF_GRACE) & (self.psi > home)
            drop = np.where(decay_m, np.minimum(RATE, self.psi - home), 0.0)
            step = np.where(decay_m, -drop, step)
            self.psi = np.where(decay_m, self.psi - drop, self.psi)
            self.phi = np.where(decay_m, np.minimum(self.phi, self.psi), self.phi)
        else:
            self.off_streak = np.where(lit | first | died, 0, self.off_streak)
        self.fresh &= ~start
        self.top = np.where(lit, np.maximum(self.top, self.at), self.top)
        return step.astype(np.float32)


PAUSE_THR = 0.75


class Reader:
    def __init__(self, path, dev="cpu", k=15):
        self.dir, self.dev, self.k = Path(path), torch.device(dev), k
        self.known, self.goal, self.mem, self.at, self.files = set(), None, None, None, np.zeros(PLACES, np.int64)
        self.pause_w, self.pause_b, self._p_pos, self._p_neg = None, None, [], []

    def __len__(self):
        return 0 if self.at is None else len(self.at)

    @staticmethod
    def see(x):
        return F.normalize(F.avg_pool2d(tok(x.reshape(-1, *GRID, K)).permute(0, 3, 1, 2), (3, 4)).flatten(1), dim=1)

    def _fit_pause(self):
        if not self._p_pos or not self._p_neg:
            return
        xp, xn = torch.cat(self._p_pos), torch.cat(self._p_neg)
        if len(xp) < 10 or len(xn) < 30:
            return
        self._p_pos, self._p_neg = [xp], [xn]
        x = torch.cat([xp, xn]).float().to(self.dev)
        y = torch.cat([torch.ones(len(xp), device=self.dev), torch.zeros(len(xn), device=self.dev)])
        wt = torch.cat([torch.full((len(xp),), 0.5 / len(xp), device=self.dev), torch.full((len(xn),), 0.5 / len(xn), device=self.dev)])
        w = torch.zeros(x.shape[1], device=self.dev, requires_grad=True)
        b = torch.zeros(1, device=self.dev, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.15)
        with torch.enable_grad(), torch.autocast(self.dev.type, enabled=False):
            for _ in range(250):
                opt.zero_grad()
                loss = (F.binary_cross_entropy_with_logits(x @ w + b, y, reduction="none") * wt).sum() + 1e-5 * (w @ w)
                loss.backward()
                opt.step()
        self.pause_w, self.pause_b = w.detach(), b.detach()

    @torch.no_grad()
    def pause_prob_emb(self, q):
        if self.pause_w is None:
            return torch.zeros(len(q), device=q.device, dtype=torch.float32)
        return torch.sigmoid(q.float() @ self.pause_w + self.pause_b)

    @torch.no_grad()
    def pause_prob(self, x):
        x = x.reshape(-1, *GRID, K)
        if self.pause_w is None:
            return torch.zeros(len(x), device=self.dev, dtype=torch.float32)
        out = []
        for i in range(0, len(x), 1024):
            out.append(self.pause_prob_emb(self.see(x[i:i + 1024].to(self.dev))))
        return torch.cat(out)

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
            self.pause_w, self.pause_b, self._p_pos, self._p_neg = None, None, [], []
        new, at, new_pos, new_neg = [], [], [], []
        for f in sorted(self.dir.glob("*.npz")):
            if f.name in self.known or f.name.endswith(".tmp.npz"):
                continue
            try:
                with np.load(f) as z:
                    on = "ladder" not in z.files or goal is None or str(z["ladder"]) == json.dumps(list(goal[1]))
                    if (goal is None or str(z["goal"]) == goal[0]) and on and 0 <= int(z["at"]) < PLACES:
                        tk = np.asarray(z["tok"])
                        k_at = int(z["at"])
                        kind = str(z["kind"]) if "kind" in z.files else ""
                        new.append(tk)
                        at += [k_at] * len(tk)
                        self.files[k_at] += 1
                        if kind == "pause":
                            new_pos.append(tk)
                        elif k_at > 0 and kind == "film":
                            new_neg.append(tk[-1:])
            except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
                continue
            self.known.add(f.name)
        if new_pos:
            with torch.no_grad():
                x = torch.as_tensor(np.concatenate(new_pos))
                self._p_pos.append(torch.cat([self.see(x[i:i + 2048].to(self.dev)).cpu() for i in range(0, len(x), 2048)]))
        if new_neg:
            with torch.no_grad():
                x = torch.as_tensor(np.concatenate(new_neg))
                self._p_neg.append(torch.cat([self.see(x[i:i + 2048].to(self.dev)).cpu() for i in range(0, len(x), 2048)]))
        refit = bool(new_pos) or (self.pause_w is None and bool(self._p_pos) and bool(self._p_neg))
        if refit:
            self._fit_pause()
        if new:
            x = torch.as_tensor(np.concatenate(new))
            with torch.no_grad():
                mem = torch.cat([self.see(x[i:i + 4096].to(self.dev)) for i in range(0, len(x), 4096)]).to(torch.float16 if self.dev.type == "cuda" else torch.float32)
            at_t = torch.as_tensor(at, device=self.dev)
            if self.pause_w is not None:
                keep = (at_t == 0) | (self.pause_prob_emb(mem) <= PAUSE_THR)
                mem, at_t = mem[keep], at_t[keep]
            self.mem, self.at = (mem, at_t) if self.mem is None else (torch.cat([self.mem, mem]), torch.cat([self.at, at_t]))
            self._cap_positive()
        elif refit and self.pause_w is not None and self.mem is not None:
            keep = (self.at == 0) | (self.pause_prob_emb(self.mem) <= PAUSE_THR)
            self.mem, self.at = self.mem[keep], self.at[keep]
        return changed

    @torch.no_grad()
    def _cap_positive(self, cap=MAX_PER_PLACE, dedup_cos=0.985):
        if self.mem is None:
            return
        mems, ats = [], []
        for k in torch.unique(self.at).tolist():
            idx = torch.nonzero(self.at == k, as_tuple=True)[0]
            ek = self.mem[idx]
            if k > 0 and len(ek) > cap:
                ef = ek.float()
                gen = torch.Generator(device=ek.device).manual_seed(k)
                ep = ef[torch.randperm(len(ef), device=ek.device, generator=gen)]
                sel = ep[:1]
                for i in range(1, len(ep), 256):
                    ch = ep[i:i + 256]
                    cand = ch[(ch @ sel.T).max(1).values < dedup_cos]
                    if len(cand):
                        sel = torch.cat([sel, cand])
                        if len(sel) >= cap * 2:
                            break
                if len(sel) > cap:
                    sel = sel[torch.linspace(0, len(sel) - 1, cap, device=ek.device).long()]
                ek = sel.to(self.mem.dtype)
            mems.append(ek)
            ats.append(torch.full((len(ek),), k, device=self.dev, dtype=self.at.dtype))
        self.mem, self.at = torch.cat(mems), torch.cat(ats)

    @torch.no_grad()
    def read(self, x, return_paused=False):
        x = x.reshape(-1, *GRID, K)
        if self.mem is None:
            z = torch.zeros(len(x), device=self.dev)
            return (z, z + 1.0, z, torch.zeros(len(x), device=self.dev, dtype=torch.bool)) if return_paused else (z, z + 1.0, z)
        k, vals, idx, ps = min(self.k, len(self.at)), [], [], []
        for i in range(0, len(x), 1024):
            q = self.see(x[i:i + 1024].to(self.dev))
            top = (q.to(self.mem.dtype) @ self.mem.T).float().topk(k, dim=1)
            vals.append(top.values)
            idx.append(top.indices)
            ps.append(self.pause_prob_emb(q) > PAUSE_THR)
        vals, idx, paused = torch.cat(vals), torch.cat(idx), torch.cat(ps)
        p = torch.zeros(len(x), PLACES, device=self.dev).scatter_add_(1, self.at[idx], vals.clamp(min=0) ** 8)
        p = p / p.sum(1, keepdim=True).clamp(min=1e-9)
        way = p[:, 1:].sum(1)
        soft = (p[:, 1:] @ torch.arange(1, PLACES, device=self.dev, dtype=torch.float32)) / way.clamp(min=1e-9)
        off = torch.where(paused, torch.ones_like(way), 1.0 - way)
        return (soft, off, vals[:, 0], paused) if return_paused else (soft, off, vals[:, 0])


class HintGuide:
    """Teacher-guided frontier exploration hints for learning actors only (never loaded on frozen controls or exams, H7).
    Each hint file (*.npz) holds visual anchor frame tokens `tok`, an exploration logit bias `bias` [NA+1], a cosine
    similarity threshold `thresh`, and `goal`. When a learning body sees a frame matching an anchor, its sampling logits
    are biased so it can discover novel control sequences; the learner trains net.pi only on experienced RL outcomes."""

    def __init__(self, path, dev="cpu", goal=None):
        self.dir, self.dev, self.goal = Path(path), torch.device(dev), goal
        self.known, self.mem, self.biases, self.thresh = set(), None, None, None

    def __len__(self):
        return 0 if self.mem is None else len(self.mem)

    def scan(self, goal=None):
        if goal is not None and goal != self.goal:
            self.goal, self.known, self.mem, self.biases, self.thresh = goal, set(), None, None, None
        if not self.dir.exists():
            return 0
        toks, biases, thrs = [], [], []
        for f in sorted(self.dir.glob("*.npz")):
            if f.name in self.known or f.name.endswith(".tmp.npz"):
                continue
            try:
                with np.load(f) as z:
                    if self.goal is not None and "goal" in z.files and str(z["goal"]) != self.goal:
                        self.known.add(f.name)
                        continue
                    tk = np.asarray(z["tok"])
                    if tk.ndim == 3:
                        tk = tk[None]
                    b = np.asarray(z["bias"], np.float32)
                    if b.shape != (NA + 1,):
                        continue
                    thr = float(z["thresh"]) if "thresh" in z.files else 0.78
                    toks.append(tk)
                    biases.append(np.repeat(b[None], len(tk), 0))
                    thrs.append(np.full(len(tk), thr, np.float32))
            except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
                continue
            self.known.add(f.name)
        if toks:
            x = torch.as_tensor(np.concatenate(toks))
            with torch.no_grad():
                mem = Reader.see(x.to(self.dev)).float()
            b_t = torch.as_tensor(np.concatenate(biases), device=self.dev, dtype=torch.float32)
            t_t = torch.as_tensor(np.concatenate(thrs), device=self.dev, dtype=torch.float32)
            if self.mem is None:
                self.mem, self.biases, self.thresh = mem, b_t, t_t
            else:
                self.mem = torch.cat([self.mem, mem])
                self.biases = torch.cat([self.biases, b_t])
                self.thresh = torch.cat([self.thresh, t_t])
        return len(self)

    @torch.no_grad()
    def guide(self, x, mask=None):
        n = x.shape[0]
        zero = torch.zeros(n, NA + 1, device=self.dev, dtype=torch.float32)
        if self.mem is None or len(self.mem) == 0:
            return zero, torch.zeros(n, device=self.dev, dtype=torch.bool)
        q = Reader.see(x.to(self.dev)).float()
        margin = q @ self.mem.T - self.thresh[None]
        best_m, best_i = margin.max(1)
        gate = (best_m / 0.12).clamp(0.0, 1.0)
        if mask is not None:
            gate = gate * torch.as_tensor(mask, device=self.dev, dtype=torch.float32)
        return gate[:, None] * self.biases[best_i], gate > 0.05


@torch.no_grad()
def reads(net, bt, readable, reader=None, return_paused=False, return_sim=False):
    dev = bt["tok"].device
    if reader is not None:
        soft, off, sim, paused = reader.read(bt["tok"].flatten(0, 1), return_paused=True)
        out = (soft.view(bt["tok"].shape[:2]).cpu().numpy(), off.view(bt["tok"].shape[:2]).cpu().numpy())
        if return_sim:
            out = (*out, sim.view(bt["tok"].shape[:2]).cpu().numpy())
        return (*out, paused.view(bt["tok"].shape[:2])) if return_paused else out
    place, ok = torch.arange(PLACES, device=dev), readable.to(dev).clone()
    ok[0] = False
    flat = bt["tok"].flatten(0, 1)
    odds = torch.cat([net.where(flat[i:i + 2048]).float() for i in range(0, len(flat), 2048)]).masked_fill(~(ok | (place == 0)), -float("inf")).softmax(-1).view(*bt["tok"].shape[:2], PLACES)
    way = odds * ok
    out = (((way @ place.float()) / way.sum(-1).clamp(min=1e-9)).cpu().numpy(), odds[..., 0].cpu().numpy())
    if return_sim:
        out = (*out, np.ones(bt["tok"].shape[:2], np.float32))
    return (*out, torch.zeros(bt["tok"].shape[:2], device=dev, dtype=torch.bool)) if return_paused else out


def settled(soft, on, lid, H=SURE):
    """The reading each tick's surroundings agree on: the median of the readable readings from H ticks before to H after it within the same life; nan where
    fewer than half of them can be read."""
    v = np.pad(np.where(on, soft, np.nan), ((0, 0), (H, H)), constant_values=np.nan)
    life = np.pad(lid, ((0, 0), (H, H)), constant_values=-2)
    w = np.lib.stride_tricks.sliding_window_view(v, 2 * H + 1, axis=1)
    w = np.where(np.lib.stride_tricks.sliding_window_view(life, 2 * H + 1, axis=1) == lid[..., None], w, np.nan)
    n = np.isfinite(w).sum(-1)
    return np.where(n > H, np.nanmedian(np.where((n > 0)[..., None], w, 0.0), -1), np.nan)


def moving(tok):
    """Per tick of a window: the picture is not the one before it (a standing picture - a pause screen, a menu, a body at rest - shows no progress)."""
    t = torch.as_tensor(tok).float()
    return F.pad((t[:, 1:] - t[:, :-1]).abs().mean((-3, -2, -1)) >= STILL_PICTURE, (1, 0), value=True)


def repaid(bt, soft, off, home=None, paused=None, sim=None):
    raw_lit, first, lid, cut, rung = (bt[k].cpu().numpy() for k in ("lit", "first", "lid", "cut", "rung"))
    B, L = raw_lit.shape
    paused_np = np.zeros((B, L), bool) if paused is None else np.asarray(paused.cpu() if torch.is_tensor(paused) else paused, bool)
    lit = raw_lit & moving(bt["tok"]).cpu().numpy() & ~paused_np
    on_all = lit & (off < 0.5)
    ahead = settled(soft, on_all, lid)
    sim_med = settled(sim, on_all, lid) if sim is not None else None
    off_med = settled(off, raw_lit & ~paused_np, lid) if sim is not None else None
    ladder, went, after, born = Progress(B), np.zeros((B, L), np.float32), np.zeros(B, bool), []
    dark_ago = np.full(B, 999, np.int64)
    known = rung[:, 0] > 0
    ladder.phi[known] = ladder.psi[known] = rung[known, 0]
    ladder.fresh[known] = False
    for j in range(L):
        died = (lid[:, j] != lid[:, j - 1]) & (lid[:, j - 1] >= 0) & ~first[:, j] if j else np.zeros(B, bool)
        after = (after | died) & ~first[:, j]
        dark_ago = np.where(~raw_lit[:, j], 0, dark_ago + 1)
        on = on_all[:, j]
        begins = on & (ladder.fresh | first[:, j] | died)
        sure_up = None if sim is None else (dark_ago <= 25) | (np.isfinite(sim_med[:, j]) & (sim_med[:, j] >= JUMP_SIM) & np.isfinite(off_med[:, j]) & (off_med[:, j] <= JUMP_OFF))
        off_known = raw_lit[:, j] & ~paused_np[:, j] & (off[:, j] >= 0.5) & (True if sim is None else (sim[:, j] >= OFF_SIM))
        went[:, j] = ladder.step(soft[:, j], on, first[:, j], died, ahead[:, j], off_known=off_known, home=home, sure_up=sure_up)
        born += soft[begins & after, j].tolist()
        after &= ~begins
        if home is not None:
            went[:, j] -= np.where(cut[:, j] & ~ladder.fresh, np.maximum(ladder.psi - home, 0.0), 0.0)
    return torch.as_tensor(went, device=bt["tok"].device), born


def reread(net, bt, readable, home=None, reader=None):
    soft, off, sim, paused = reads(net, bt, readable, reader, return_paused=True, return_sim=True)
    return repaid(bt, soft, off, home, paused=paused, sim=sim if reader is not None else None)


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
        self.enc = nn.Sequential(nn.Conv2d(2 * K, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 256, 3, 2, 1), nn.GELU(), nn.Conv2d(256, 512, 3, 2, 1), nn.GELU(), nn.Flatten(),
                                 nn.Linear(512 * 4 * 5, d))
        self.inp_a, self.inp_s, self.inp_f, self.inp_p = nn.Linear(NA, d), nn.Linear(NSC, d), nn.Parameter(torch.zeros(d)), nn.Linear(PROP, d)
        self.blocks = nn.ModuleList(Block(d, self.heads) for _ in range(c["layers"]))
        self.norm = nn.LayerNorm(d)
        self.register_buffer("slopes", torch.tensor([2.0 ** (-8.0 * (i + 1) / self.heads) for i in range(self.heads)]))
        self.mem, self.mem_out = nn.GRU(d, NMEM, batch_first=True), nn.Linear(NMEM, d)
        self.pi = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, NA))
        self.eff = nn.Linear(EFF * NB, 512)
        self.prev_s = nn.Linear(STICK, 512)
        self.prop_pi = nn.Linear(PROP, 512)
        self.sc_pi = nn.Linear(NSC_F, 512)
        self.fast_w, self.fast_b = nn.Parameter(torch.zeros(NA, d)), nn.Parameter(torch.zeros(NA))
        self.sw = nn.Linear(512, 1)
        self.hold_b = nn.Parameter(torch.zeros(HK))
        self.v = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, BINS))
        self.sc_v = nn.Linear(NSC_F, 512)
        self.u = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, NA + 1))
        self.roll_in, self.roll, self.dec = nn.Linear(d, ROLL), nn.GRUCell(NA, ROLL), Decoder(ROLL)
        self.roll_h, self.roll_m, self.roll_c, self.roll_r = nn.Linear(ROLL, d), nn.Linear(ROLL, 1), nn.Linear(ROLL, 1), nn.Linear(ROLL, 1)
        self.hind = nn.Sequential(nn.Linear(2 * d, 512), nn.GELU(), nn.Linear(512, NA))
        self.out, self.depth, self.where = nn.Linear(ROLL, len(OUTCOMES) + 3), Depth(), Where()
        self.pref = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 1))
        self.gain = nn.Linear(ROLL, len(HORIZONS))
        self.register_buffer("gain_sd", torch.ones(()))
        self.guess = nn.ModuleList(nn.Sequential(nn.Linear(ROLL, 128), nn.GELU(), nn.Linear(128, VIEW)) for _ in range(GUESS))
        self.register_buffer("guess_view", torch.randn(d, VIEW, generator=torch.Generator().manual_seed(7)) / d ** 0.5)
        self.register_buffer("guess_scale", torch.zeros(()))
        self.register_buffer("guess_mean", torch.zeros(()))  # read by nothing since the curiosity pay went (11-26): kept so a checkpoint written now resumes under older code
        nn.init.zeros_(self.sw.weight)
        nn.init.constant_(self.sw.bias, SW0)
        for m in (self.mem_out, self.eff, self.prev_s, self.inp_p, self.prop_pi, self.sc_pi, self.sc_v, self.v[-1], self.u[-1],
                  self.roll_h, self.roll_m, self.roll_c, self.roll_r, self.hind[-1], self.out, self.pref[-1], self.gain):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def encode(self, x, prev=None, first=None):
        B, T = x.shape[:2]
        t = tok(x)
        if prev is not None:
            dt = t - tok(prev)
        elif T > 1:
            dt = F.pad(t[:, 1:] - t[:, :-1], (0, 0, 0, 0, 0, 0, 1, 0))
        else:
            dt = torch.zeros_like(t)
        if first is not None:
            dt = dt * ~first[..., None, None, None]
        z = torch.cat([t, dt], -1).reshape(B * T, *GRID, 2 * K).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        return self.enc(z).view(B, T, -1)

    def embed(self, a, sc, f, e, prop=None):
        z = e + self.inp_a(pad32(a)) + self.inp_s(sc.float()) + f.float().unsqueeze(-1) * self.inp_f
        return z if prop is None else z + self.inp_p(prop.to(z.dtype))

    def bias(self, T, dev, dtype, born=None):
        i = torch.arange(T, device=dev)
        dist = (i[:, None] - i[None, :]).float()
        b = (-self.slopes[:, None, None] * dist).masked_fill((dist < 0) | (dist >= self.ctx), float("-inf"))
        if born is not None:
            b = b[None].masked_fill(i[None, None, None, :] < born[:, None, :, None], float("-inf"))
        return b.to(dtype)

    def forward(self, a, sc, f, e, prop=None):
        z = self.embed(a, sc, f, e, prop)
        born = torch.where(f, torch.arange(f.shape[1], device=f.device), 0).cummax(1).values if f.any() else None
        bias = self.bias(z.shape[1], z.device, z.dtype, born)
        for blk in self.blocks:
            z = blk(z, bias)
        return self.norm(z)

    def value(self, h, sc=None):
        pre = self.v[0](h)
        if sc is not None:
            pre = pre + self.sc_v(sc_feat(sc).to(h.dtype))
        return self.v[2](self.v[1](pre))

    def act(self, h, e, since=None, prev_stick=None, prop=None, sc=None):
        pre = self.pi[0](h) + self.eff(e.to(h.dtype))
        if prev_stick is not None:
            pre = pre + self.prev_s(F.one_hot(prev_stick.long().clamp(0, STICK - 1), STICK).to(h.dtype))
        if prop is not None:
            pre = pre + self.prop_pi(prop.to(h.dtype))
        if sc is not None:
            pre = pre + self.sc_pi(sc_feat(sc).to(h.dtype))
        y = self.pi[1](pre)
        pad = self.pi[2](y).float() + 4.0 * torch.tanh((h.float() @ self.fast_w.T + self.fast_b) / 4.0)
        sw = self.sw(y).float()
        if since is not None:
            k = since.long()
            sw = sw + torch.where(k > 0, self.hold_b[k.clamp(1, HK) - 1], 0.0)[..., None]
        return torch.cat([pad, sw], -1)

    @torch.no_grad()
    def plan(self, h, lg, th, blk_streak=None, w_v=0.6, w_haz=8.0, w_mot=3.5, btn_plan=True, sc=None):
        """Proactive real-time world-model lookahead (<1.0 ms on GPU, 100% pure frozen weights, H1/H5/H6/H7).
        Pass 1 rolls all STICK cells 16 ticks ahead through net.roll, scoring:
          - 1.6s value V(roll_h(s16)) + imagined reward r_acc (avoids cliffs, climbs toward objectives),
          - raw hurt/death hazard avoidance (zero effect when safe; proactive dodge before enemy/boss hits),
          - proactive solid-obstacle affordance roll_c(s8) gated on predicted blockage or blk_streak.
        Pass 2 (btn_plan=True) rolls 1+NB button candidates on top planned stick for 8 ticks (~0.15 ms) to anticipate jumps/grabs/dodges."""
        N, dev = h.shape[0], h.device
        use_c = bool(self.roll_c.weight.abs().max() > 1e-4)
        use_r = bool(self.roll_r.weight.abs().max() > 1e-4)
        s0 = torch.tanh(self.roll_in(h.float()))
        s = s0[:, None].expand(N, STICK, -1).reshape(N * STICK, -1)
        pads = torch.zeros(STICK, 1 + NB, dtype=torch.uint8, device=dev)
        pads[:, 0] = torch.arange(STICK, device=dev, dtype=torch.uint8)
        a = pad32(pads).to(s.dtype)[None].expand(N, STICK, -1).reshape(N * STICK, -1)
        r_acc = torch.zeros(N * STICK, device=dev, dtype=torch.float32)
        s8, disc = s, 1.0
        for step_k in range(1, 17):
            s = self.roll(a, s)
            if use_r:
                r_acc = r_acc + disc * symexp(self.roll_r(s).float().squeeze(-1)).clamp(-2.0, 5.0)
            disc *= 0.995
            if step_k == 8:
                s8 = s
        s16 = s
        mot8 = (self.roll_c(s8) if use_c else self.roll_m(s8)).float().view(N, STICK)
        out8 = torch.sigmoid(self.out(s8).float().view(N, STICK, -1))
        out16 = torch.sigmoid(self.out(s16).float().view(N, STICK, -1))
        haz = 0.5 * (out8[..., OUTCOMES.index("hurt")] + out16[..., OUTCOMES.index("hurt")]) + 2.0 * out16[..., OUTCOMES.index("death")]
        sc_exp = None if sc is None else sc[:, None].expand(N, STICK, -1).reshape(N * STICK, -1)
        v16 = th.mean(self.value(self.roll_h(s16).float(), sc_exp)).view(N, STICK)
        q16 = r_acc.view(N, STICK) + disc * v16
        p0 = lg[:, :STICK].float().softmax(-1)
        v_adv = (q16 - (p0 * q16).sum(1, keepdim=True)).clamp(-2.0, 2.0)
        haz_pi = (p0 * haz).sum(1, keepdim=True)
        # Raw hazard avoidance: fires only when current policy faces meaningful incoming damage/death risk (> 6%)
        haz_gate = ((haz_pi - 0.06) / 0.08).clamp(0.0, 1.0)
        haz_adv = -(haz - haz_pi) * haz_gate
        e_mot = (p0 * mot8).sum(1, keepdim=True)
        # Wall avoidance fires ONLY on true physical blockage (actively pushing stick into solid wall with zero 3D motion, blk_streak > 4),
        # NEVER shoving deliberate slow alignment on narrow ledges, crouching/warping, or timing boss openings (blk_streak == 0)!
        wall_gate = torch.zeros_like(e_mot) if blk_streak is None else ((blk_streak[:, None].float() - 4.0) / 8.0).clamp(0.0, 1.0)
        mot_adv = ((mot8 - e_mot) / mot8.std(1, keepdim=True).clamp(min=0.05)).clamp(-2.0, 2.0)
        mot_adv[:, STILL] = -0.5
        lg_plan = lg.float().clone()
        lg_plan[:, :STICK] = lg_plan[:, :STICK] + w_v * v_adv + w_haz * haz_adv + w_mot * wall_gate * mot_adv
        # Pass 2: 8-tick button lookahead on planned top stick direction (evaluates none vs each of NB buttons)
        if btn_plan and use_r:
            best_s = lg_plan[:, :STICK].argmax(1)  # [N]
            bp = torch.zeros(N, 1 + NB, 1 + NB, dtype=torch.uint8, device=dev)
            bp[..., 0] = best_s[:, None].to(torch.uint8)
            for bi_i in range(NB):
                bp[:, 1 + bi_i, 1 + bi_i] = 1
            sb = s0[:, None].expand(N, 1 + NB, -1).reshape(N * (1 + NB), -1)
            ab = pad32(bp).to(sb.dtype).reshape(N * (1 + NB), -1)
            rb_acc, db = torch.zeros(N * (1 + NB), device=dev, dtype=torch.float32), 1.0
            for _ in range(8):
                sb = self.roll(ab, sb)
                rb_acc = rb_acc + db * symexp(self.roll_r(sb).float().squeeze(-1)).clamp(-2.0, 5.0)
                db *= 0.995
            sc_b = None if sc is None else sc[:, None].expand(N, 1 + NB, -1).reshape(N * (1 + NB), -1)
            vb = th.mean(self.value(self.roll_h(sb).float(), sc_b)).view(N, 1 + NB)
            ob = torch.sigmoid(self.out(sb).float().view(N, 1 + NB, -1))
            hzb = ob[..., OUTCOMES.index("hurt")] + 2.0 * ob[..., OUTCOMES.index("death")]
            qb = rb_acc.view(N, 1 + NB) + db * vb - 0.5 * w_haz * hzb
            b_adv = qb[:, 1:] - qb[:, :1]  # [N, NB]
            b_lean = torch.where(b_adv.abs() > 0.08, (0.4 * b_adv).clamp(-1.5, 1.5), torch.zeros_like(b_adv))
            lg_plan[:, STICK:NA] = lg_plan[:, STICK:NA] + b_lean
        p1 = lg_plan[:, :STICK].softmax(-1)
        kl_shift = (p1 * (lg_plan[:, :STICK].log_softmax(-1) - lg[:, :STICK].float().log_softmax(-1))).sum(-1)
        return lg_plan, {"kl_shift": kl_shift, "wall_gate": wall_gate.squeeze(1), "haz_pi": haz_pi.squeeze(1), "mot_pi": e_mot.squeeze(1)}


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
    enc_wide = "enc.0.weight" in state and state["enc.0.weight"].shape[1] == K
    if enc_wide:
        w = state["enc.0.weight"]
        state = state | {"enc.0.weight": torch.cat([w, torch.zeros_like(w)], 1)}
    where_wide = "where.eye.9.weight" in state and state["where.eye.9.weight"].shape[0] < PLACES
    if where_wide:
        w, b = state["where.eye.9.weight"], state["where.eye.9.bias"]
        pad_n = PLACES - w.shape[0]
        state = state | {
            "where.eye.9.weight": torch.cat([w, torch.zeros(pad_n, w.shape[1], dtype=w.dtype)], 0),
            "where.eye.9.bias": torch.cat([b, torch.full((pad_n,), float(b.min()) - 1.0, dtype=b.dtype)], 0),
        }
    net = Net(cfg["size"], cfg["ctx"], cfg.get("button_floor", 0.01))
    fresh = (sorted(k for k in net.state_dict() if k not in state) + ["out (one output dropped)"] * wide +
             ["the stick's 16 finer directions (from their neighbours)"] * widened +
             ["spatial motion channels zero-padded in enc.0"] * enc_wide +
             [f"place reader widened to {PLACES} places"] * where_wide)
    if any(k.startswith(EYES + BRAIN + POLICY) and not k.startswith(("prev_s.", "inp_p.", "prop_pi.", "sc_pi.")) for k in fresh):
        raise SystemExit(f"{path} does not hold the eyes, brain and policy of One: missing {fresh}")
    net.load_state_dict(state, strict=False)
    net.to(dev).eval().mem.flatten_parameters()
    return net, s, fresh


def publish(obj, path):
    path = str(path)
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


@torch.no_grad()
def prop_seq(x, a, first):
    """6-dim game-agnostic embodied proprioception over a sequence [B, T, ...]: multi-scale visual change (1, 5, 15 ticks),
    5x5 scene cosine displacement (5, 15 ticks), and sustained stick-push blockage streak. Pure pixels + own pad (H1/H6)."""
    B, T = x.shape[:2]
    dev = x.device
    emb = Reader.see(x.reshape(B * T, *GRID, K)).float().view(B, T, -1)
    rst = first.clone()
    rst[:, 0] = True
    idx = torch.arange(T, device=dev)[None]
    born = torch.where(rst, idx, torch.zeros_like(idx)).cummax(1).values
    age = idx - born
    xf = x.float()
    d = []
    for k in (1, 5, 15):
        if T > k:
            diff = F.pad((xf[:, k:] - xf[:, :-k]).abs().mean((-3, -2, -1)) / 16.0, (k, 0))
        else:
            diff = torch.zeros(B, T, device=dev)
        d.append(torch.where(age >= k, diff, torch.zeros_like(diff)))
    cd = []
    for k in (5, 15):
        if T > k:
            c = F.pad((1.0 - (emb[:, k:] * emb[:, :-k]).sum(-1)).clamp(0.0, 2.0), (k, 0))
        else:
            c = torch.zeros(B, T, device=dev)
        cd.append(torch.where(age >= k, c, torch.zeros_like(c)))
    pushing = (~rst) & (a[..., 0].long() != STILL)
    last_stop = torch.where(~pushing, idx, torch.full_like(idx, -1)).cummax(1).values
    push_run = (idx - last_stop).clamp(min=0)
    blk_now = (age >= 15) & (push_run >= 15) & (cd[1] < 0.07) & (cd[0] < 0.06)
    last_ok = torch.where(~blk_now, idx, torch.full_like(idx, -1)).cummax(1).values
    blk_streak = (idx - last_ok).clamp(min=0)
    return torch.stack([d[0], d[1], d[2], cd[0], cd[1], (blk_streak.float() / 20.0).clamp(0.0, 2.0)], -1)


class Cache:
    def __init__(self, net, n, dev, dtype=torch.bfloat16):
        L, dh = len(net.blocks), net.d // net.heads
        self.k = torch.zeros(L, n, net.heads, net.ctx, dh, device=dev, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.tick = torch.full((net.ctx,), -10 ** 9, device=dev, dtype=torch.long)
        self.born = torch.zeros(n, device=dev, dtype=torch.long)
        self.tok_ring = torch.zeros(16, n, *GRID, K, device=dev, dtype=torch.int8)
        self.emb_ring = torch.zeros(16, n, 1600, device=dev, dtype=torch.float32)
        self.age = torch.zeros(n, device=dev, dtype=torch.long)
        self.push_run = torch.zeros(n, device=dev, dtype=torch.long)
        self.blk_streak = torch.zeros(n, device=dev, dtype=torch.long)
        self.last_prop = torch.zeros(n, PROP, device=dev, dtype=torch.float32)
        self.has_prev = torch.zeros(n, device=dev, dtype=torch.bool)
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
    rslot = cache.t % 16
    prev_tok = cache.tok_ring[(rslot - 1) % 16]
    rst = f | ~cache.has_prev
    age = torch.where(rst, torch.zeros_like(cache.age), cache.age + 1)
    emb = Reader.see(x).float()
    xf = x.float()
    d1 = torch.where(age >= 1, (xf - prev_tok.float()).abs().mean((1, 2, 3)) / 16.0, 0.0)
    d5 = torch.where(age >= 5, (xf - cache.tok_ring[(rslot - 5) % 16].float()).abs().mean((1, 2, 3)) / 16.0, 0.0)
    d15 = torch.where(age >= 15, (xf - cache.tok_ring[(rslot - 15) % 16].float()).abs().mean((1, 2, 3)) / 16.0, 0.0)
    cd5 = torch.where(age >= 5, (1.0 - (emb * cache.emb_ring[(rslot - 5) % 16]).sum(-1)).clamp(0.0, 2.0), 0.0)
    cd15 = torch.where(age >= 15, (1.0 - (emb * cache.emb_ring[(rslot - 15) % 16]).sum(-1)).clamp(0.0, 2.0), 0.0)
    pushing = (~rst) & (a[:, 0].long() != STILL)
    push_run = torch.where(pushing, cache.push_run + 1, torch.zeros_like(cache.push_run))
    blk_now = (age >= 15) & (push_run >= 15) & (cd15 < 0.07) & (cd5 < 0.06)
    blk_streak = torch.where(blk_now, cache.blk_streak + 1, torch.zeros_like(cache.blk_streak))
    prop = torch.stack([d1, d5, d15, cd5, cd15, (blk_streak.float() / 20.0).clamp(0.0, 2.0)], -1)
    e = net.encode(x[:, None], prev=prev_tok[:, None], first=rst[:, None])
    cache.tok_ring[rslot].copy_(x)
    cache.emb_ring[rslot].copy_(emb)
    cache.age.copy_(age)
    cache.push_run.copy_(push_run)
    cache.blk_streak.copy_(blk_streak)
    cache.last_prop.copy_(prop)
    cache.has_prev[:] = True
    z = net.embed(a[:, None], sc[:, None], f[:, None], e, prop[:, None])
    slot = cache.t % net.ctx
    cache.tick[slot] = cache.t
    cache.born[f] = cache.t
    bias = cache.bias(net, z.dtype)
    for l, blk in enumerate(net.blocks):
        z = blk(z, bias, (cache.k[l], cache.v[l], slot))
    cache.t += 1
    return net.norm(z)[:, 0]


def unroll(net, bt, warm=0, views=False, return_prop=False):
    x = bt["tok"][:, 1:]
    first = bt["first"][:, 1:]
    prop = prop_seq(x, bt["pad"][:, :-1], first)
    if warm > 1:
        with torch.no_grad():
            before = net.encode(x[:, :warm - 1], first=first[:, :warm - 1])
        e = torch.cat([before, net.encode(x[:, warm - 1:], prev=x[:, warm - 2:-1], first=first[:, warm - 1:])], 1)
    else:
        e = net.encode(x, first=first)
    y = net(bt["pad"][:, :-1], bt["sc"][:, 1:], first, e, prop)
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
    prop_pad = F.pad(prop, (0, 0, 1, 0))
    if views and return_prop:
        return h, F.pad(e, (0, 0, 1, 0)), prop_pad
    if views:
        return h, F.pad(e, (0, 0, 1, 0))
    return (h, prop_pad) if return_prop else h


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


def forecast_loss(net, h, bt, P, anchors=48, gen=None, shuffle=False, views=None, paused=None, prop=None, q_ret=None):
    B, L = bt["lit"].shape
    T, dev, H = L - P - 1, h.device, max(HORIZONS)
    rows = P + torch.stack([torch.randperm(T, device=dev, generator=gen)[:anchors] for _ in range(B)])
    at, valid = forecast_pairs(bt, P, rows)
    if paused is not None:
        valid = valid & ~paused.gather(1, rows)[..., None] & ~paused.gather(1, at.flatten(1)).view_as(at)
    b = torch.arange(B, device=dev)
    pads = bt["pad"][b[:, None, None], (rows[..., None] + torch.arange(H, device=dev)).clamp(max=L - 1)].flatten(0, 1)
    if shuffle:
        pads = pads[torch.randperm(len(pads), device=dev, generator=gen)]
    h_anc = h[b[:, None], rows].flatten(0, 1)
    start, rolled = forecast(net, h_anc, pads)
    states = rolled[valid.flatten(0, 1)]
    pred = net.dec(states).float()
    who = b[:, None, None].expand_as(at)[valid]
    with torch.no_grad():
        target, now = tok(bt["tok"][who, at[valid]]), tok(bt["tok"][who, rows[..., None].expand_as(at)[valid]])
    err = (pred - target).square().mean((1, 2, 3))
    loss = err.mean() if len(err) else h.sum() * 0
    rh_loss, rm_loss, rc_loss, rr_loss, act_loss, act_acc, gain_loss = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if len(err):
        with torch.no_grad():
            h_tgt = F.layer_norm(h[who, at[valid]].detach().float(), (net.d,))
            m_tgt = (target - now).abs().mean((1, 2, 3))
            e_tgt = Reader.see(bt["tok"][who, at[valid]]).float()
            e_now = Reader.see(bt["tok"][who, rows[..., None].expand_as(at)[valid]]).float()
            c_tgt = (1.0 - (e_tgt * e_now).sum(-1)).clamp(0.0, 2.0)
        l_rh = (net.roll_h(states).float() - h_tgt).square().mean()
        l_rm = (net.roll_m(states).float().squeeze(-1) - m_tgt).square().mean()
        l_rc = (net.roll_c(states).float().squeeze(-1) - c_tgt).square().mean()
        loss = loss + 0.25 * l_rh + 0.5 * l_rm + 0.5 * l_rc
        rh_loss, rm_loss, rc_loss = float(l_rh.detach()), float(l_rm.detach()), float(l_rc.detach())
    # Action-contrastive loss on 16-tick roll: real pads must predict h[t+16] better than 3 other anchors' pads (deterministic negatives)
    v16 = valid[..., -1].flatten()
    idx16 = torch.nonzero(v16, as_tuple=True)[0]
    if len(idx16) >= 4:
        sub = idx16[:48]
        N = len(sub)
        h_sub = h_anc[sub].detach()
        with torch.no_grad():
            t_sub = F.normalize(F.layer_norm(h[b[:, None], at[..., -1]].detach().float(), (net.d,)).flatten(0, 1)[sub], dim=-1)
        offs = torch.tensor([1, max(1, N // 3), max(2, (2 * N) // 3)], device=dev).clamp(max=N - 1)
        neg = (torch.arange(N, device=dev)[:, None] + offs[None]) % N
        p_all = torch.cat([pads[sub][:, None], pads[sub][neg]], 1).reshape(N * 4, H, 1 + NB)
        _, r_c = forecast(net, h_sub[:, None].expand(N, 4, -1).reshape(N * 4, -1), p_all)
        hp_c = F.normalize(net.roll_h(r_c[:, -1]).float(), dim=-1).view(N, 4, -1)
        lg_c = (hp_c * t_sub[:, None]).sum(-1) * 10.0
        l_act = F.cross_entropy(lg_c, torch.zeros(N, dtype=torch.long, device=dev))
        loss = loss + 0.1 * l_act
        act_loss, act_acc = float(l_act.detach()), float((lg_c.detach().argmax(1) == 0).float().mean())
    # Multi-step advantage forecast (net.gain) & symlog reward forecast (net.roll_r): detached from net.roll so return noise never corrupts frame dynamics
    if q_ret is not None:
        r_q, v_q, disc_q, sd_q = q_ret
        rel = rows - P
        gt = torch.zeros(B, rows.shape[1], len(HORIZONS), device=dev)
        rt = torch.zeros(B, rows.shape[1], len(HORIZONS), device=dev)
        with torch.no_grad():
            for hi_i, hz in enumerate(HORIZONS):
                g_h = torch.zeros(B, rows.shape[1], device=dev)
                d_h = torch.ones(B, rows.shape[1], device=dev)
                for sk in range(hz):
                    ik = (rel + sk).clamp(max=T - 1)
                    g_h = g_h + d_h * r_q[b[:, None], ik]
                    d_h = d_h * disc_q[b[:, None], ik]
                g_h = g_h + d_h * v_q[b[:, None], (rel + hz).clamp(max=T)] - v_q[b[:, None], rel]
                gt[..., hi_i] = (g_h / max(float(sd_q), 0.1)).clamp(-5.0, 5.0)
                rt[..., hi_i] = symlog(r_q[b[:, None], (rel + hz - 1).clamp(max=T - 1)])
        r_det = rolled.detach()
        pred_g = torch.diagonal(net.gain(r_det).float().view(B, -1, len(HORIZONS), len(HORIZONS)), dim1=2, dim2=3)
        pred_r = net.roll_r(r_det).float().view(B, -1, len(HORIZONS))
        if valid.any():
            l_g = F.smooth_l1_loss(pred_g[valid], gt[valid])
            l_rr = F.smooth_l1_loss(pred_r[valid], rt[valid])
            loss = loss + 0.15 * l_g + 0.20 * l_rr
            gain_loss, rr_loss = float(l_g.detach()), float(l_rr.detach())
    live, known = outcomes(bt, rows)
    if paused is not None:
        live = live & ~paused.gather(1, rows)[..., None]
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
            pr_r = None if prop is None else prop[who, row]
            expected = net.act(h[who, row].float(), ef, bt["since"][who, row], bt["pad"][who, row - 1, 0], pr_r, bt["sc"][who, row])
            prior = pad_logp(*policy(expected, net.floor)[:2], pad)
        hint = F.pad(net.hind(torch.cat([h[who, row], views[other, later]], -1)).float(), (0, 1))
        back = pad_logp(*policy(expected + hint, net.floor)[:2], pad)
        loss = loss - back.mean()
    with torch.no_grad():
        k = torch.arange(len(HORIZONS), device=dev).expand_as(at)[valid]
        copy = (now - target).square().mean((1, 2, 3))
        st = {"f_loss": float(err.mean()) if len(err) else 0.0, "f_pairs": len(err), "f_var": float((target - target.mean(0)).square().mean()) if len(err) > 1 else 0.0,
              "rh_loss": rh_loss, "rm_loss": rm_loss, "rc_loss": rc_loss, "rr_loss": rr_loss, "act_loss": act_loss, "act_acc": act_acc, "gain_loss": gain_loss}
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


class Prefs:
    """Teacher pairwise clip preference store (pool/prefs) for general boss/combat/non-linear progress learning (H1/H6/H7).
    Each .npz holds two short temporal clips (tok_a, pad_a, sc_a, first_a; tok_b, pad_b, sc_b, first_b), preference y in
    {-2, -1, 1, 2} (+: A better, -: B better), and goal. Reserves 20% deterministic hash-split for held-out validation."""

    def __init__(self, path):
        self.dir, self.known, self.goal, self.train_items, self.val_items = Path(path), set(), None, [], []
        self.val_acc = 0.0

    def __len__(self):
        return len(self.train_items) + len(self.val_items)

    def scan(self, goal=None):
        if goal is not None and goal != self.goal:
            self.goal, self.known, self.train_items, self.val_items, self.val_acc = goal, set(), [], [], 0.0
        if not self.dir.exists():
            return 0
        for f in sorted(self.dir.glob("*.npz")):
            if f.name in self.known or f.name.endswith(".tmp.npz"):
                continue
            try:
                with np.load(f) as z:
                    if self.goal is not None and "goal" in z.files and str(z["goal"]) != self.goal:
                        self.known.add(f.name)
                        continue
                    y = float(z["y"])
                    if y == 0.0:
                        self.known.add(f.name)
                        continue
                    item = {k: np.asarray(z[k]) for k in ("tok_a", "pad_a", "sc_a", "first_a", "tok_b", "pad_b", "sc_b", "first_b")}
                    item["y"] = np.float32(y)
            except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
                continue
            self.known.add(f.name)
            h_val = int(hashlib.md5(f.name.encode()).hexdigest()[:8], 16) % 5 == 0
            (self.val_items if h_val else self.train_items).append(item)
        return len(self)

    def batch(self, rng, n=8, val=False):
        pool = self.val_items if val else self.train_items
        if not pool:
            return None
        idx = rng.integers(len(pool), size=min(n, len(pool))) if not val else np.arange(min(n, len(pool)))
        picks = [pool[int(i)] for i in idx]
        L = min(min(len(p["tok_a"]) for p in picks), min(len(p["tok_b"]) for p in picks))
        out = {}
        for k in ("tok_a", "pad_a", "sc_a", "first_a", "tok_b", "pad_b", "sc_b", "first_b"):
            out[k] = np.stack([p[k][-L:] for p in picks])
        out["y"] = np.array([p["y"] for p in picks], np.float32)
        return out


def pref_loss(net, pb):
    """Train temporal preference reward head net.pref on detached spacetime state h_t via Bradley-Terry pairwise loss.
    Zeroes paused/frozen/wall-stuck ticks so camera-angle or pause farming can never exploit preferences."""
    def score_clip(tok_c, pad_c, sc_c, first_c):
        B = tok_c.shape[0]
        bt_c = {"tok": tok_c, "pad": pad_c, "sc": sc_c, "first": first_c, "m0": torch.zeros(B, NMEM, device=tok_c.device, dtype=torch.float32)}
        with torch.no_grad():
            h_c, pr_c = unroll(net, bt_c, return_prop=True)
            mov = moving(tok_c).to(tok_c.device)
            active = mov[:, 1:] & (pr_c[:, 1:, 5] == 0)
        with torch.autocast(tok_c.device.type, enabled=False):
            r = net.pref(h_c[:, 1:].detach().float()).squeeze(-1)  # [B, L-1]
        m = active.float()
        return (r * m).sum(1) / m.sum(1).clamp(min=1.0)
    ra = score_clip(pb["tok_a"], pb["pad_a"], pb["sc_a"], pb["first_a"])
    rb = score_clip(pb["tok_b"], pb["pad_b"], pb["sc_b"], pb["first_b"])
    y = pb["y"].float()
    sign = torch.sign(y)
    wt = y.abs().clamp(1.0, 2.0)
    diff = ra - rb
    loss = (wt * F.softplus(-sign * diff)).mean() + 0.01 * (ra.square().mean() + rb.square().mean())
    with torch.no_grad():
        acc = float(((sign * diff) > 0).float().mean())
        return loss, {"pref_loss": float(loss), "pref_acc": acc, "pref_std": float(torch.cat([ra, rb]).std())}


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
    return {"place": 0.0, "effort": 0.0, "press": 0.0, "hold": 0.0, "jerk": 0.0, "still": 0.0, "stuck": 0.0, "pref": 0.0} | prices


def parts(net, th, bt, h, P, prices, gamma, paused=None, h_v_scale=0.0, h_pi_scale=0.0, prop=None):
    pad, lid, cut = bt["pad"], bt["lid"], bt["cut"]
    T = pad.shape[1] - P - 1
    now, nxt = slice(P, P + T), slice(P + 1, P + T + 1)
    ef = (pad[..., 1:] > 0).float().unfold(1, EFF, 1)[:, P - EFF:P - EFF + T].transpose(-1, -2).flatten(-2)
    prev_s = pad[:, P - 1:P + T - 1, 0]
    sw = bt["fresh"][:, now]
    if prop is None:
        prop = F.pad(prop_seq(bt["tok"][:, 1:], pad[:, :-1], bt["first"][:, 1:]), (0, 0, 1, 0))
    pr_now = prop[:, now]
    sc_v = bt["sc"][:, P:]
    sc_now = bt["sc"][:, now]
    with torch.autocast(h.device.type, enabled=False):
        h = h.float()
        still = h.detach()
        h_v = h_v_scale * h + (1.0 - h_v_scale) * still if h_v_scale > 0 else still
        h_pi = h_pi_scale * h + (1.0 - h_pi_scale) * still if h_pi_scale > 0 else still
        vlg, worth = net.value(h_v[:, P:], sc_v), net.u(still[:, now])
        lg = net.act(h_pi[:, now], ef, bt["since"][:, now], prev_s, pr_now, sc_now)
        held = net.act(h[:, now], ef, bt["since"][:, now], prev_s, pr_now, sc_now)
    same = lid[:, nxt] == lid[:, now]
    continuing = same & ~cut[:, nxt]
    went = bt["went"][:, nxt].float() * same
    pr_c = priced(prices)
    r = (rewards(bt["ev"][:, nxt], cut[:, nxt], prices) + pr_c["place"] * went) * same
    p_now = paused[:, now] if paused is not None else None
    effort = torch.zeros_like(r)
    stuck_mask = torch.zeros_like(r, dtype=torch.bool)
    with torch.no_grad():
        lit_now = bt["lit"][:, now]
        frozen = (bt["tok"][:, P + 1:P + T + 1].float() - bt["tok"][:, P:P + T].float()).abs().mean((-3, -2, -1)) < STILL_PICTURE
        if p_now is not None:
            frozen = frozen | p_now
        stuck_mask = lit_now & (pr_now[..., 5] > 0) & (~p_now if p_now is not None else True)
        if pr_c["pref"] > 0:
            pf_all = net.pref(still[:, P:].float()).squeeze(-1).clamp(-3.0, 3.0)
            pf_mask = bt["lit"][:, P:] & (prop[:, P:, 5] == 0)
            if paused is not None:
                pf_mask = pf_mask & ~paused[:, P:]
            pf_pot = torch.where(pf_mask, pf_all, torch.zeros_like(pf_all))
            r = r + pr_c["pref"] * (pf_pot[:, 1:] - pf_pot[:, :-1]).clamp(-0.5, 0.5) * same.float() * (~frozen).float()
        if any(pr_c[k] > 0 for k in ("effort", "press", "hold", "jerk", "still", "stuck")):
            pressed = ((pad[:, now, 1:] > 0) & ~(pad[:, P - 1:P + T - 1, 1:] > 0)).float().sum(-1)
            held_btns = (pad[:, now, 1:] > 0).float().sum(-1)
            jerk = torch.zeros_like(r)
            if pr_c["jerk"] > 0:
                xy = _STICK_XY_CPU.to(h.device)
                cur_s, prv_s = pad[:, now, 0].long(), prev_s.long()
                both_mv = (cur_s != STILL) & (prv_s != STILL) & sw & ~stuck_mask
                cos_d = (xy[cur_s] * xy[prv_s]).sum(-1).clamp(-1.0, 1.0)
                jerk = torch.where(both_mv, (1.0 - cos_d), torch.zeros_like(cos_d))
            effort = (pr_c["effort"] * sw.float() + pr_c["press"] * pressed + pr_c["hold"] * held_btns + pr_c["jerk"] * jerk +
                      pr_c["still"] * frozen.float() + pr_c["stuck"] * stuck_mask.float()) * lit_now.float()
            r = r - effort
    disc = torch.where(p_now & continuing, torch.ones_like(continuing, dtype=torch.float32), gamma * continuing.float()) if p_now is not None else gamma * continuing.float()
    return dict(lg=lg, held=held, vlg=vlg, v=th.mean(vlg), u=worth, a=pad[:, now], sw=sw, lp=logp(lg, pad[:, now], sw, net.floor), f=bt["lit"][:, now],
                valid=bt["ok"][:, now] & ~cut[:, now] & same, r=r, disc=disc, went=went, effort=effort, stuck=stuck_mask)


@torch.no_grad()
def own_logits(net, bt, P):
    T = bt["pad"].shape[1] - P - 1
    ef = (bt["pad"][..., 1:] > 0).float().unfold(1, EFF, 1)[:, P - EFF:P - EFF + T].transpose(-1, -2).flatten(-2)
    prev_s = bt["pad"][:, P - 1:P + T - 1, 0]
    h, prop = unroll(net, bt, return_prop=True)
    h = h[:, P:P + T].float()
    with torch.autocast(h.device.type, enabled=False):
        return net.act(h, ef, bt["since"][:, P:P + T], prev_s, prop[:, P:P + T], bt["sc"][:, P:P + T])


@torch.no_grad()
def own_policy(net, bt, P):
    return probs(own_logits(net, bt, P), net.floor)


def rl_loss_direct(net, th, bt, h, P, prices, gamma=0.995, lam=0.95, ent_w=1e-3, pg_w=1.0, awr_w=0.15, kl_ema_w=0.4, kl_ref_w=0.4, adv_sd=1.0, alive_w=3e-4, stick_w=1e-4,
                   h_v_scale=0.05, h_pi_scale=0.05, paused=None, prop=None, wm_pi_w=0.0, btn_sparse_w=0.0, *, ema_lg, ref_lg=None, return_q=False):
    """Direct Dual-Clip PPO + symmetric unchoked AWR + closed-loop world-model policy iteration on pure policy logits
    (with uncut return on confirmed frontier clips, button-spam un-anchoring from ref, embodied blockage sensing, and pause-immune discounting)."""
    q = parts(net, th, bt, h, P, prices, gamma, paused=paused, h_v_scale=h_v_scale, h_pi_scale=h_pi_scale, prop=prop)
    T = q["lp"].shape[1]
    mu = bt["mu"][:, P:P + T].float()
    lmu = logp_probs(mu, q["a"], q["sw"])
    logged = torch.isfinite(mu).all(-1) & (mu[..., :STICK].sum(-1) > 0) & lmu.isfinite() & q["lp"].isfinite()
    valid = q["valid"] & logged
    rho = torch.where(logged, (q["lp"].detach() - lmu).clamp(max=20).exp(), 0.0)
    vm, dm = valid.float(), (valid & q["f"]).float()
    nv, nd = vm.sum().clamp(min=1.0), dm.sum().clamp(min=1.0)
    has_clip = "clip" in bt
    near = bt["pg"] & ~bt["clip"] if has_clip else bt["pg"]
    free_sw = ~forced(mu[..., NA])
    vs, adv = credited(q["v"].detach(), q["r"], q["disc"], rho, valid, lam, near, torch.where(~free_sw, rho * valid, vm))
    # Uncut lambda-return for AWR on confirmed frontier/objective clips so rare multi-step successes keep full credit
    if has_clip and bt["clip"].any():
        _, adv_awr = credited(q["v"].detach(), q["r"], q["disc"], rho, valid, lam, bt["pg"] | bt["clip"], torch.where(~free_sw, rho * valid, vm))
    else:
        adv_awr = adv
    l_v = (th.loss(q["vlg"][:, :-1], vs) * vm).sum() / nv
    paid = [p for p in prices.values() if p > 0]
    own = dm * near[:, None]
    n_own = own.sum().clamp(min=1.0)
    if paid:
        denom = max(adv_sd, 0.05 * min(paid))
        adv_mean = (adv * own).sum() / n_own if own.sum() > 0 else torch.zeros((), device=adv.device)
        credit = ((adv - adv_mean) / denom).clamp(-4.0, 4.0)
        credit_awr = ((adv_awr - adv_mean) / denom).clamp(-4.0, 4.0)
    else:
        credit = credit_awr = torch.zeros_like(adv)
    lg = q["lg"]
    lp_cur = pure_logp_choice(lg, q["a"], q["sw"], free_sw)
    lp_ema = pure_logp_choice(ema_lg.detach(), q["a"], q["sw"], free_sw).detach()
    ratio = (lp_cur - lp_ema).clamp(-2.0, 2.0).exp()
    ppo_obj = torch.minimum(ratio * credit, ratio.clamp(0.8, 1.25) * credit)
    ppo_obj = torch.where(credit < 0, torch.maximum(ppo_obj, 1.5 * credit), ppo_obj)
    l_ppo = -(ppo_obj * own).sum() / n_own
    kl_ema_t = pure_kl_logits(ema_lg, lg, free_sw)
    # Split kl_ref: full 1.0x on stick navigation retention, light 0.15x on buttons so old camera/START spam sheds cleanly under hold/press cost
    kl_ref_t = pure_kl_logits(ref_lg, lg, free_sw, btn_w=0.15) if ref_lg is not None else torch.zeros_like(kl_ema_t)
    kl_ref_full = pure_kl_logits(ref_lg, lg, free_sw, btn_w=1.0) if ref_lg is not None else torch.zeros_like(kl_ema_t)
    is_clip = bt["clip"][:, None].expand_as(q["sw"]) if has_clip else torch.zeros_like(q["sw"])
    awr_elig = dm * ((bt["pg"] | bt["clip"]) if has_clip else bt["pg"])[:, None] * q["sw"].float()
    p_s, p_b, p_sw = pure_policy(lg)
    awr_lp = pure_logp_pad(lg, q["a"])
    headroom = (kl_ema_t.detach() < 1.2).float()
    thr = torch.where(is_clip, torch.full_like(credit_awr, 0.75), torch.full_like(credit_awr, 1.5))
    w_pos = torch.where(credit_awr > thr, (credit_awr - thr).clamp(max=3.0), torch.zeros_like(credit_awr)) * headroom * awr_elig
    l_awr = -(w_pos * awr_lp).sum() / w_pos.sum().clamp(min=96.0)
    # Closed-loop World-Model Policy Iteration (MuZero/AlphaZero distillation on high-stakes anchors where WM disagrees strongly: walls/cliffs/hits)
    l_wm_pi, wm_pi_hits = torch.zeros((), device=lg.device), 0.0
    if wm_pi_w > 0 and dm.sum() > 0:
        B_w = lg.shape[0]
        k_anc = min(4, T)
        idx_t = torch.linspace(0, T - 1, k_anc, device=lg.device).long()
        bi_w = torch.arange(B_w, device=lg.device)[:, None].expand(B_w, k_anc)
        m_w = dm[bi_w, idx_t].flatten() > 0
        if m_w.any():
            h_w = h[bi_w, P + idx_t].detach().float().flatten(0, 1)[m_w]
            lg_w = lg[bi_w, idx_t].flatten(0, 1)[m_w]
            sc_w = bt["sc"][bi_w, P + idx_t].flatten(0, 1)[m_w]
            blk_w = (prop[bi_w, P + idx_t, 5].flatten(0, 1)[m_w] * 20.0) if prop is not None else None
            with torch.no_grad():
                plan_lg, p_info = net.plan(h_w, lg_w.detach(), th, blk_streak=blk_w, btn_plan=False, sc=sc_w)
                act_m = (p_info["kl_shift"] > 0.35) | (p_info["haz_pi"] > 0.10) | (p_info["wall_gate"] > 0.30)
                p_tgt = plan_lg[:, :STICK].softmax(-1)
            if act_m.any():
                lp_cur_w = F.log_softmax(lg_w[act_m, :STICK].float(), dim=-1)
                l_wm_pi = (p_tgt[act_m] * (p_tgt[act_m].clamp(min=1e-6).log() - lp_cur_w)).sum(-1).mean()
                wm_pi_hits = float(act_m.sum())
    l_pg = l_ppo + awr_w * l_awr + wm_pi_w * l_wm_pi
    l_kl_ema = (kl_ema_t * dm).sum() / nd
    if ref_lg is not None and "rp" in bt:
        keep_ref = bt["rp"][:, None] & (credit <= 0.5) & ~is_clip
        free_ref = is_clip | (credit_awr > 1.25)
        ref_w = torch.where(keep_ref, torch.ones_like(kl_ref_t),
                            torch.where(free_ref, torch.full_like(kl_ref_t, 0.05), torch.full_like(kl_ref_t, 0.35)))
        l_kl_ref = (kl_ref_t * ref_w * dm).sum() / nd
    else:
        l_kl_ref = (kl_ref_t * dm).sum() / nd
    l_ent = -((p_sw.detach() * -(p_s * p_s.log()).sum(-1)) * dm).sum() / nd
    # Universal resting-hand hinge sparsity prior on non-positive-advantage ticks: sheds chronically spammed buttons (>12%, e.g. camera spam)
    # with ZERO penalty on rare purposeful action buttons (<12%, e.g. jump/grab/crouch/dodge) and zero game-specific button names (H6)
    l_btn_sparse = (F.relu(p_b - 0.12).sum(-1) * (credit <= 0.5).float() * dm).sum() / nd if btn_sparse_w > 0 else torch.zeros((), device=lg.device)
    buttons, cells = sunk(lg, net.floor)
    l_alive, l_cells = (buttons * dm).sum() / nd, (cells * dm).sum() / nd
    loss = l_v + pg_w * l_pg + kl_ema_w * l_kl_ema + kl_ref_w * l_kl_ref + ent_w * l_ent + btn_sparse_w * l_btn_sparse + alive_w * l_alive + (alive_w if stick_w is None else stick_w) * l_cells
    with torch.no_grad():
        st = {"v_loss": float(l_v), "pg_loss": float(l_ppo), "awr_loss": float(l_awr), "wm_pi_loss": float(l_wm_pi), "wm_pi_hits": wm_pi_hits,
              "ent": float(-l_ent), "kl": float(l_kl_ema), "kl_base": float((kl_ref_full * dm).sum() / nd), "rho_mean": float((rho * dm).sum() / nd),
              "v_mean": float((q["v"][:, :-1] * vm).sum() / nv), "vs_max": float(vs.max()), "r_sum": float((q["r"] * vm).sum()),
              "p_still": float((p_s[..., STILL] * dm).sum() / nd), "btn_mean": float((p_b.mean(-1) * dm).sum() / nd),
              "btn_start": float((p_b[..., 7] * dm).sum() / nd), "decisions": float(dm.sum()),
              "adv_sd_batch": float(adv[own > 0].std()) if int((own > 0).sum()) > 1 else 0.0,
              "awr_hits": float((w_pos > 0).sum()), "stuck_rate": float((q["stuck"].float() * vm).sum() / nv),
              "went": float((q["went"] * vm).sum() / nv) * 600, "went_abs": float((q["went"].abs() * vm).sum() / nv) * 600,
              "effort": float((q["effort"] * vm).sum() / nv), "sunk": float(l_alive), "sunk_stick": float(l_cells)}
    return (loss, st, q) if return_q else (loss, st)


def rl_loss(net, th, bt, h, P, prices, gamma=0.995, lam=0.95, ent_w=3e-3, kl_w=1.0, adv_sd=1.0, tilt=10.0, q=None, *, base, step=0.1, cap=3.0, alive_w=0.0, stick_w=None, plain=None):
    """The policy, critic and credit losses on a replayed window. A burst's first tick (a forced draw: the actor drew the pad at random) keeps its odds for the
    off-policy correction, while the credit score reads the policy's own odds there.
    base (odds of the reference network on every row): the anchor's target is base leaned by the credit head, tilt times its worth (each part capped at `cap`
    logits), scaled down where the target would sit more than `step` nats a decision from base on average and never up to it, so a part of the pad moves in
    proportion to the credit head's worth of it: every update moves toward one reference by a bounded step, instead of re-leaning the odds just played by tilt
    (11-25: that compounded each step on the last, 0.5 nats a decision in 30 minutes, the learning fleet below its start). 11-25: scaled up to fill the budget
    (1.5-1.75x in the fleet) the lean was the sign of the credit head's worth times the cap on every part it had any opinion of, so the cap flattened strong
    evidence and weak into the same step: on held-out visits the credit head put a crouch in the hollow at +0.25 spreads and on ordinary play at +0.09, and the
    target raised Z 4x in both."""
    q = q if q is not None else parts(net, th, bt, h, P, prices, gamma)
    T = q["lp"].shape[1]
    mu = bt["mu"][:, P:P + T].float()
    lmu = logp_probs(mu, q["a"], q["sw"])
    logged = torch.isfinite(mu).all(-1) & (mu[..., :STICK].sum(-1) > 0) & lmu.isfinite() & q["lp"].isfinite()
    valid = q["valid"] & logged
    rho = torch.where(logged, (q["lp"].detach() - lmu).clamp(max=20).exp(), 0.0)
    vm, dm = valid.float(), (valid & q["f"]).float()
    nv, nd = vm.sum().clamp(min=1.0), dm.sum().clamp(min=1.0)
    # inside the trust region (pg: the far rule moved the rest out), on the run's own play and on a window replayed from the last hour alike, credit reaches as far
    # as lam lets it; a rehearsed clip stays V-trace's, it was chosen for how it ended. 11-25: on 32 saved warps the crouch's advantage with the pay at once was
    # +0.73..+0.88 uncut and +0.04..+0.22 under V-trace's cut trace, which is what a third of every batch (the replay) got
    near = bt["pg"] & ~bt["clip"] if "clip" in bt else bt["pg"]
    vs, adv = credited(q["v"].detach(), q["r"], q["disc"], rho, valid, lam, near, torch.where(forced(mu[..., NA]), rho * valid, vm))
    l_v = (th.loss(q["vlg"][:, :-1], vs) * vm).sum() / nv
    paid = [p for p in prices.values() if p > 0]
    credit = adv / max(adv_sd, 0.05 * min(paid)) if paid else torch.zeros_like(adv)
    own_odds = probs(q["held"], net.floor).detach()
    burst = logged & q["sw"] & ((mu[..., NA] - DRAWN).abs() < 1e-3)
    played = torch.where(logged[..., None], torch.where(burst[..., None], torch.cat([own_odds[..., :NA], mu[..., NA:]], -1), mu if plain is None else plain.float()), own_odds)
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
    base = base.float()
    with torch.no_grad():
        k = torch.ones((), device=lean.device)
        for _ in range(3):  # the KL grows about as the square of the lean's scale: three rescalings land near the budget
            got = (kl_pp(tilted(base, (lean * k).clamp(-cap, cap)), base) * dm).sum() / nd
            k = (k * (step / got.clamp(min=1e-9)).sqrt()).clamp(max=1.0)
        lean = (lean * k).clamp(-cap, cap)
        d_st = {"lean_k": float(k), "kl_step": float((kl_pp(tilted(base, lean), base) * dm).sum() / nd), "kl_base": float((kl_probs(base, q["held"], net.floor) * dm).sum() / nd)}
    kl = kl_probs(tilted(base, lean), q["held"], net.floor)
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
              "adv_sd_batch": float(adv[own > 0].std()) if int((own > 0).sum()) > 1 else 0.0, "bursts": float((burst.float() * dm).sum()),
              "burst_rho": float((rho * burst * dm).sum() / (burst.float() * dm).sum().clamp(min=1.0))} | d_st
        st["went"] = float((q["went"] * vm).sum() / nv) * 600
        st["went_abs"] = float((q["went"].abs() * vm).sum() / nv) * 600
        st["effort"] = float((q["effort"] * vm).sum() / nv)
        st["sunk"], st["sunk_stick"] = float(l_alive), float(l_cells)
    return loss, st
