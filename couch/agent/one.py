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

from couch.adapter.base import BETWEEN, CELLS

GRID, K = (15, 20), 64
STICK, NB = CELLS, 9
NA = STICK + NB
NSC = 8
PROP = 6
EFF = 8
BINS = 255
NMEM = 256
STILL = 12
HK = 32
SW0 = -1.126
ROLL = 512
LOGIT_CAP = 12.0
HORIZONS = (1, 2, 4, 8, 16)
TAUS = (0.4, 1.6, 6.4, 25.6, 102.4, 409.6)
GAMMAS = tuple(math.exp(-0.1 / tau) for tau in TAUS)
K_TAU = len(TAUS)
_LOG_W = tuple(math.sqrt(math.log1p(t)) for t in TAUS)
HORIZON_W = tuple(w / sum(_LOG_W) for w in _LOG_W)
STREAMS = ("obj", "surv", "pref")
EVENTS = ("objective", "progress", "hurt")
OUTCOMES = EVENTS + ("death",)
EASE_P, RATE = 0.2, 0.05
JUMP, SURE = 2.5, 10
OFF_GRACE, OFF_SIM, JUMP_SIM, JUMP_OFF = 45, 0.72, 0.86, 0.25
MAX_PER_PLACE = 500
STILL_PICTURE = 2.0
MARGIN = 64
PLACES, NAMED = 64, 3
GUESS, VIEW = 6, 48
PAUSE_THR = 0.75
DRAWN, HELD = 0.995, 0.005
SIZES = {"S": dict(d=384, layers=6, heads=6), "M": dict(d=768, layers=12, heads=12), "L": dict(d=1024, layers=16, heads=16)}
EYES = ("enc.", "enc_n.")
BRAIN = ("inp_a", "inp_s", "inp_f", "inp_p", "blocks.", "norm.", "mem.", "mem_out.")
WORLD = ("roll", "dec.", "hind", "out.", "guess")
POLICY = ("pi", "eff.", "prev_s.", "prop_pi.", "sc_pi.", "fast_", "sw.", "hold_b")
CRITIC = ("v_obj.", "v_surv.", "v_pref.")
DEPTH = ("where.", "pref.", "pref_n.")
PARTS = {"eyes": EYES, "brain": BRAIN, "world": WORLD, "policy": POLICY, "critic": CRITIC, "depth": DEPTH}


def fields_for(stick_n=STICK, n_buttons=NB, n_sc=NSC):
    na = stick_n + n_buttons
    return {
        "tok": ((*GRID, K), np.int8), "pad": ((1 + n_buttons,), np.uint8), "mu": ((na + 1,), np.float16),
        "m": ((NMEM,), np.float16), "sc": ((n_sc,), np.float16), "ev": ((len(EVENTS),), np.float16),
        "since": ((), np.uint8), "lid": ((), np.int32), "first": ((), np.bool_), "lit": ((), np.bool_),
        "fresh": ((), np.bool_), "cut": ((), np.bool_), "ok": ((), np.bool_), "went": ((), np.float16),
        "rung": ((), np.int8), "top": ((), np.int8),
    }


FIELDS = fields_for()


def tok(x):
    return (x.float() / 32.0).clamp(-4.0, 4.0)


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


def softcap(z, cap=LOGIT_CAP):
    return cap * torch.tanh(z / cap) if cap and cap > 0 else z


def cap_logits(logits, stick_n=STICK, cap=LOGIT_CAP):
    zs = logits[..., :stick_n] - logits[..., :stick_n].mean(-1, keepdim=True)
    if cap and cap > 0:
        zs = softcap(zs, cap)
        rest = softcap(logits[..., stick_n:], cap)
    else:
        rest = logits[..., stick_n:]
    return torch.cat([zs, rest], -1)


def pad32(p, stick_n=STICK, n_buttons=None):
    p = torch.as_tensor(p)
    if n_buttons is not None and p.shape[-1] != 1 + n_buttons:
        raise ValueError(f"pad has {p.shape[-1] - 1} buttons, expected {n_buttons}")
    nb = (p.shape[-1] - 1) if n_buttons is None else n_buttons
    return torch.cat([F.one_hot(p[..., 0].long().clamp(0, stick_n - 1), stick_n).float(), (p[..., 1:1 + nb] > 0).float()], -1)


def sc_feat(sc):
    s = symlog(sc.float())
    return torch.cat([s, torch.sin(math.pi * s), torch.sin(8.0 * math.pi * s), torch.sin(64.0 * math.pi * s)], -1)


def pure_policy(logits, stick_n=STICK):
    na = logits.shape[-1] - 1
    p = logits[..., :stick_n].float().softmax(-1).clamp(min=1e-6)
    b = torch.sigmoid(logits[..., stick_n:na].float()).clamp(min=1e-6, max=1 - 1e-6)
    s = torch.sigmoid(logits[..., na].float()).clamp(min=1e-6, max=1 - 1e-6)
    return p, b, s


def pure_kl_parts(ref_logits, cur_logits, free_sw=None, stick_n=STICK):
    na = cur_logits.shape[-1] - 1
    p0, b0, s0 = pure_policy(ref_logits.detach(), stick_n)
    lp1_s = F.log_softmax(cur_logits[..., :stick_n].float(), dim=-1)
    kl_s = (p0 * (p0.log() - lp1_s)).sum(-1)
    z1_b = cur_logits[..., stick_n:na].float()
    kl_b = (b0 * (b0.log() - F.logsigmoid(z1_b)) + (1 - b0) * ((1 - b0).log() - F.logsigmoid(-z1_b))).sum(-1)
    z1_sw = cur_logits[..., na].float()
    kl_sw = s0 * (s0.log() - F.logsigmoid(z1_sw)) + (1 - s0) * ((1 - s0).log() - F.logsigmoid(-z1_sw))
    if free_sw is not None:
        kl_sw = torch.where(free_sw, kl_sw, torch.zeros_like(kl_sw))
    return kl_s, kl_b, kl_sw, s0


def policy(logits, floor=0.01, stick_n=STICK):
    na = logits.shape[-1] - 1
    p = 0.99 * logits[..., :stick_n].float().softmax(-1) + 0.01 / stick_n
    b = (1 - 2 * floor) * torch.sigmoid(logits[..., stick_n:na].float()) + floor
    return p, b, 0.98 * torch.sigmoid(logits[..., na].float()) + 0.01


def probs(logits, floor=0.01, stick_n=STICK):
    p, b, s = policy(logits, floor, stick_n)
    return torch.cat([p, b, s[..., None]], -1)


def pad_logp(p, b, a):
    nb = b.shape[-1]
    s, bits = a[..., 0].long().clamp(0, p.shape[-1] - 1), a[..., 1:1 + nb] > 0
    bit_lp = torch.where(bits, b.clamp(min=1e-6).log(), (1 - b).clamp(min=1e-6).log())
    return p.clamp(min=1e-6).log().gather(-1, s.unsqueeze(-1)).squeeze(-1) + bit_lp.sum(-1)


def choice_logp(p, b, s, a, sw):
    return torch.where(sw, s.log() + pad_logp(p, b, a), (1 - s).log())


def logp(logits, a, sw, floor=0.01, stick_n=STICK):
    return choice_logp(*policy(logits, floor, stick_n), a, sw)


def forced(s):
    return ((s - DRAWN).abs() < 1e-3) | ((s - HELD).abs() < 1e-3)


def spo_objective(r, adv, eps=0.2):
    return r * adv - (adv.abs() / (2.0 * max(float(eps), 1e-4))) * (r - 1.0).square()


def sample(logits, gen=None, floor=0.01, stick_n=STICK):
    p, b, s = policy(logits, floor, stick_n)
    stick = torch.multinomial(p.reshape(-1, stick_n), 1, generator=gen).reshape(p.shape[:-1])
    bits = torch.bernoulli(b, generator=gen)
    return torch.cat([stick.unsqueeze(-1), bits.long()], -1).to(torch.uint8), torch.bernoulli(s, generator=gen).bool()


def entropy(logits, floor=0.01, stick_n=STICK):
    p, _, s = policy(logits, floor, stick_n)
    return s.detach() * -(p * p.log()).sum(-1)


def kl_probs(pp, logits, floor=0.01, stick_n=STICK):
    na = logits.shape[-1] - 1
    p0, b0 = pp[..., :stick_n].float().clamp(min=1e-6), pp[..., stick_n:na].float().clamp(min=1e-6, max=1 - 1e-6)
    p1, b1, s1 = policy(logits, floor, stick_n)
    s_raw = pp[..., na].float()
    s0 = torch.where(forced(s_raw), s1.detach(), s_raw.clamp(min=1e-6, max=1 - 1e-6))
    kp = (p0 * (p0.log() - p1.log())).sum(-1) + (b0 * (b0.log() - b1.log()) + (1 - b0) * ((1 - b0).log() - (1 - b1).log())).sum(-1)
    return s0 * (s0.log() - s1.log()) + (1 - s0) * ((1 - s0).log() - (1 - s1).log()) + s0 * kp


def kl_pp(pp, qq, stick_n=STICK):
    na = pp.shape[-1] - 1
    p0, b0 = pp[..., :stick_n].float().clamp(min=1e-6), pp[..., stick_n:na].float().clamp(min=1e-6, max=1 - 1e-6)
    p1, b1, s1 = qq[..., :stick_n].float().clamp(min=1e-6), qq[..., stick_n:na].float().clamp(min=1e-6, max=1 - 1e-6), qq[..., na].float().clamp(min=1e-6, max=1 - 1e-6)
    s_raw = pp[..., na].float()
    s0 = torch.where(forced(s_raw), s1, s_raw.clamp(min=1e-6, max=1 - 1e-6))
    kp = (p0 * (p0.log() - p1.log())).sum(-1) + (b0 * (b0.log() - b1.log()) + (1 - b0) * ((1 - b0).log() - (1 - b1).log())).sum(-1)
    return s0 * (s0.log() - s1.log()) + (1 - s0) * ((1 - s0).log() - (1 - s1).log()) + s0 * kp


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)


class TwoHot(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("bins", torch.linspace(-20.0, 20.0, BINS))

    def mean(self, logits):
        return symexp((logits.float().softmax(-1) * self.bins).sum(-1))

    def loss(self, logits, x):
        x = symlog(x.float()).clamp(-20.0, 20.0).contiguous()
        i = torch.bucketize(x, self.bins).clamp(1, BINS - 1)
        lo, hi = self.bins[i - 1], self.bins[i]
        w = ((x - lo) / (hi - lo)).clamp(0.0, 1.0)
        logp_t = logits.float().log_softmax(-1)
        return -((1 - w) * logp_t.gather(-1, (i - 1).unsqueeze(-1)).squeeze(-1) + w * logp_t.gather(-1, i.unsqueeze(-1)).squeeze(-1))


def discounted_sum(values, discount):
    width = 1
    while width < values.shape[1]:
        values = torch.cat((values[:, :-width] + discount[:, :-width] * values[:, width:], values[:, -width:]), dim=1)
        discount = torch.cat((discount[:, :-width] * discount[:, width:], discount[:, -width:]), dim=1)
        width *= 2
    return values


class Block(nn.Module):
    def __init__(self, d, h, layers=6, qk_norm=True, legacy_norm=False):
        super().__init__()
        self.h, self.dh, self.use_qk = h, d // h, qk_norm
        self.n1 = nn.LayerNorm(d) if legacy_norm else RMSNorm(d)
        self.n2 = nn.LayerNorm(d) if legacy_norm else RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        if qk_norm:
            self.qn, self.kn = RMSNorm(self.dh), RMSNorm(self.dh)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        nn.init.normal_(self.qkv.weight, std=d ** -0.5)
        nn.init.zeros_(self.qkv.bias)
        nn.init.normal_(self.o.weight, std=(2.0 * layers * d) ** -0.5)
        nn.init.zeros_(self.o.bias)
        nn.init.normal_(self.mlp[0].weight, std=d ** -0.5)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.normal_(self.mlp[2].weight, std=(2.0 * layers * 4 * d) ** -0.5)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x, bias, cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if self.use_qk:
            q, k = self.qn(q), self.kn(k)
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


class CriticHead(nn.Module):
    def __init__(self, d, hid=256, n_sc=NSC, k_tau=K_TAU, bins=BINS):
        super().__init__()
        self.k_tau, self.bins, self.hid = k_tau, bins, hid
        self.fc1 = nn.Linear(d, hid)
        self.sc_in = nn.Linear(4 * n_sc, hid)
        self.norm = RMSNorm(hid)
        self.fc2 = nn.Linear(hid, k_tau * bins)
        nn.init.normal_(self.fc1.weight, std=d ** -0.5)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.sc_in.weight)
        nn.init.zeros_(self.sc_in.bias)
        nn.init.normal_(self.fc2.weight, std=0.25 * (hid ** -0.5))
        prior = -0.5 * (torch.linspace(-20.0, 20.0, bins) / 4.0) ** 2
        with torch.no_grad():
            self.fc2.bias.copy_(prior.repeat(k_tau))

    def forward(self, h, sc=None, return_hid=False):
        pre = self.fc1(h)
        if sc is not None:
            pre = pre + self.sc_in(sc_feat(sc).to(h.dtype))
        y = F.gelu(self.norm(pre))
        out = self.fc2(y).view(*h.shape[:-1], self.k_tau, self.bins)
        return (out, y) if return_hid else out


@torch.no_grad()
def agc_clip_(params, clip_factor=0.1, eps=0.1, max_group_norm=10.0):
    total_sq = 0.0
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.float()
        total_sq += float(g.square().sum())
        if p.ndim >= 2:
            dims = tuple(range(1, p.ndim))
            w_norm = p.detach().float().norm(2, dim=dims, keepdim=True).clamp(min=eps)
            g_norm = g.norm(2, dim=dims, keepdim=True)
            max_n = clip_factor * w_norm
            scale = torch.where(g_norm > max_n, max_n / g_norm.clamp(min=1e-8), torch.ones_like(g_norm))
            p.grad.mul_(scale.to(p.grad.dtype))
        else:
            w_norm = p.detach().float().norm(2).clamp(min=eps)
            g_norm = g.norm(2)
            max_n = clip_factor * w_norm
            if g_norm > max_n:
                p.grad.mul_(float(max_n / g_norm.clamp(min=1e-8)))
    unclipped = total_sq ** 0.5
    if max_group_norm is not None and max_group_norm > 0:
        torch.nn.utils.clip_grad_norm_(params, max_group_norm)
    return unclipped


class L2InitAdamW(torch.optim.AdamW):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-6, weight_decay=1e-3, init_params=None):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=0.0)
        self.l2_wd = weight_decay
        self.init_params = {p: p0.detach().clone() for p, p0 in init_params.items()} if init_params else {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim >= 2 and p not in self.init_params:
                    self.init_params[p] = p.detach().clone()

    @torch.no_grad()
    def step(self, closure=None):
        loss = super().step(closure)
        for group in self.param_groups:
            wd = group.get("l2_wd", self.l2_wd)
            if wd <= 0:
                continue
            lr = group["lr"]
            for p in group["params"]:
                if p.ndim < 2 or not p.requires_grad:
                    continue
                p0 = self.init_params.get(p)
                if p0 is None:
                    p0 = p.detach().clone()
                    self.init_params[p] = p0
                if p0.device != p.device or p0.dtype != p.dtype:
                    p0 = p0.to(device=p.device, dtype=p.dtype)
                    self.init_params[p] = p0
                p.add_(p0 - p, alpha=lr * wd)
        return loss


def effective_rank(mat, power=2):
    sv = torch.linalg.svdvals(mat.detach().float())
    p = sv ** power
    p = p / p.sum().clamp(min=1e-12)
    return float(torch.exp(-(p * p.clamp(min=1e-12).log()).sum()))


def heat(seen, most):
    on = np.asarray(seen, np.float64)[1:]
    reach = np.r_[1.0, on[::-1].cumsum()[::-1] / max(on.sum(), 1.0)]
    w = (reach + 0.002) ** -0.5
    return 1.0 + (most - 1.0) * (w - w.min()) / max(w.max() - w.min(), 1e-9)


def tempered(logits, temp, mask=None, stick_n=STICK, stick_scale=0.0):
    na = logits.shape[-1] - 1
    s, b, t = logits[..., :stick_n], logits[..., stick_n:na], temp[..., None]
    if stick_scale > 0.0:
        s = s / (1.0 + float(stick_scale) * (t - 1.0))
    b_hot = torch.where(torch.as_tensor(mask, device=b.device, dtype=torch.bool), b / t, b) if mask is not None else b / t
    return torch.cat([s, b_hot, logits[..., na:]], -1)


class Progress:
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
        return torch.cat([self.pause_prob_emb(self.see(x[i:i + 1024].to(self.dev))) for i in range(0, len(x), 1024)])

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
    def read(self, x, return_paused=False, distribution=False):
        x = x.reshape(-1, *GRID, K)
        if self.mem is None:
            z = torch.zeros(len(x), device=self.dev)
            result = (z, z + 1.0, z, z.bool()) if return_paused else (z, z + 1.0, z)
            return (*result, None) if distribution else result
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
        result = (soft, off, vals[:, 0], paused) if return_paused else (soft, off, vals[:, 0])
        return (*result, p) if distribution else result


class HintGuide:
    def __init__(self, path, dev="cpu", goal=None, stick_n=STICK, n_buttons=NB):
        self.dir, self.dev, self.goal = Path(path), torch.device(dev), goal
        self.na = stick_n + n_buttons
        self.known, self.mem, self.biases, self.thresh, self.places = set(), None, None, None, None

    def __len__(self):
        return 0 if self.mem is None else len(self.mem)

    def scan(self, goal=None):
        if goal is not None and goal != self.goal:
            self.goal, self.known, self.mem, self.biases, self.thresh, self.places = goal, set(), None, None, None, None
        if not self.dir.exists():
            return 0
        toks, biases, thrs, places = [], [], [], []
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
                    if b.shape != (self.na + 1,):
                        continue
                    thr = float(z["thresh"]) if "thresh" in z.files else 0.78
                    place = int(z["place"]) if "place" in z.files else -1
                    places.extend([place] * len(tk))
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
            place_ids = torch.as_tensor(places, device=self.dev)
            self.places = place_ids if self.places is None else torch.cat((self.places, place_ids))
            if self.mem is None:
                self.mem, self.biases, self.thresh = mem, b_t, t_t
            else:
                self.mem, self.biases, self.thresh = torch.cat([self.mem, mem]), torch.cat([self.biases, b_t]), torch.cat([self.thresh, t_t])
        return len(self)

    @torch.no_grad()
    def guide(self, x, mask=None, distribution=None):
        n = x.shape[0]
        zero = torch.zeros(n, self.na + 1, device=self.dev, dtype=torch.float32)
        if self.mem is None or len(self.mem) == 0:
            return zero, torch.zeros(n, device=self.dev, dtype=torch.bool)
        q = Reader.see(x.to(self.dev)).float()
        margin = q @ self.mem.T - self.thresh[None]
        if distribution is None:
            score, best_i = margin.max(1)
            gate = (score / 0.12).clamp(0.0, 1.0)
        else:
            valid = (self.places >= 0) & (self.places < distribution.shape[1])
            confidence = torch.where(valid, distribution[:, self.places.clamp(0, distribution.shape[1] - 1)], 1.0)
            best_i = (margin.clamp_min(0.0) * confidence).argmax(1)
            index = best_i[:, None]
            gate = (margin.gather(1, index)[:, 0] / 0.12).clamp(0.0, 1.0) * confidence.gather(1, index)[:, 0]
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
    if getattr(net, "where", None) is None:
        z = np.zeros(bt["tok"].shape[:2], np.float32)
        out = (z, np.ones_like(z))
        if return_sim:
            out = (*out, z)
        return (*out, torch.zeros(bt["tok"].shape[:2], device=dev, dtype=torch.bool)) if return_paused else out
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
    v = np.pad(np.where(on, soft, np.nan), ((0, 0), (H, H)), constant_values=np.nan)
    life = np.pad(lid, ((0, 0), (H, H)), constant_values=-2)
    w = np.lib.stride_tricks.sliding_window_view(v, 2 * H + 1, axis=1)
    w = np.where(np.lib.stride_tricks.sliding_window_view(life, 2 * H + 1, axis=1) == lid[..., None], w, np.nan)
    n = np.isfinite(w).sum(-1)
    return np.where(n > H, np.nanmedian(np.where((n > 0)[..., None], w, 0.0), -1), np.nan)


def moving(tok_x):
    t = torch.as_tensor(tok_x).float()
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


def renumber(w, b, was=None):
    if was is None:
        return torch.zeros_like(w), torch.zeros_like(b)
    W, B = w.clone(), b.clone()
    for j, old in enumerate(was):
        W[j], B[j] = (w[old], b[old]) if old > 0 or j == 0 else (torch.zeros_like(w[0]), b.min() - 1)
    return W, B


def follow(net, stepped, before, after, aim, *more):
    was = aim.get("was") if after[0] == before[0] and len(aim.get("was") or []) == len(after[1]) + 1 else None
    if was is not None and [after[1][j - 1] for j, o in sorted(enumerate(was), key=lambda x: x[1]) if o > 0] != list(before[1]):
        was = None
    if getattr(net, "where", None) is not None:
        last = net.where.eye[-1]
        with torch.no_grad():
            w, b = renumber(last.weight, last.bias, was)
            last.weight.copy_(w)
            last.bias.copy_(b)
    for counts in (stepped, *more):
        counts[:] = [counts[o] if o > 0 or j == 0 else 0 for j, o in enumerate(was)] + [0] * (len(counts) - len(was)) if was else 0
    return was is not None


class Net(nn.Module):
    def __init__(self, size="S", ctx=256, floor=0.01, stick_n=STICK, n_buttons=NB, n_sc=NSC,
                 with_where=True, qk_norm=True, legacy_norm=False, logit_cap=LOGIT_CAP, init_seed=None):
        super().__init__()
        rng_state = torch.random.get_rng_state() if init_seed is not None else None
        if init_seed is not None:
            torch.default_generator.manual_seed(int(init_seed))
        try:
            c = SIZES[size]
            d = c["d"]
            self.stick_n, self.nb, self.na, self.n_sc = int(stick_n), int(n_buttons), int(stick_n + n_buttons), int(n_sc)
            self.still_cell = STILL if self.stick_n == CELLS else 0
            self.ctx, self.heads, self.d, self.floor, self.logit_cap = ctx, c["heads"], d, floor, float(logit_cap)
            self.legacy_norm, self.qk_norm = bool(legacy_norm), bool(qk_norm)
            self.cfg = {
                "one": 6, "size": size, "ctx": ctx, "button_floor": floor, "stick_n": self.stick_n,
                "n_buttons": self.nb, "n_sc": self.n_sc, "qk_norm": self.qk_norm, "legacy_norm": self.legacy_norm,
                "logit_cap": self.logit_cap, "with_where": bool(with_where), "init_seed": init_seed,
            }
            self.enc = nn.Sequential(nn.Conv2d(2 * K, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 256, 3, 2, 1), nn.GELU(), nn.Conv2d(256, 512, 3, 2, 1), nn.GELU(), nn.Flatten(),
                                     nn.Linear(512 * 4 * 5, d))
            self.enc_n = nn.Identity() if legacy_norm else nn.LayerNorm(d)
            self.inp_a, self.inp_s, self.inp_f, self.inp_p = nn.Linear(self.na, d), nn.Linear(self.n_sc, d), nn.Parameter(torch.zeros(d)), nn.Linear(PROP, d)
            self.blocks = nn.ModuleList(Block(d, self.heads, layers=c["layers"], qk_norm=qk_norm, legacy_norm=legacy_norm) for _ in range(c["layers"]))
            self.norm = nn.LayerNorm(d)
            self.register_buffer("slopes", torch.tensor([2.0 ** (-8.0 * (i + 1) / self.heads) for i in range(self.heads)]))
            self.mem, self.mem_out = nn.GRU(d, NMEM, batch_first=True), nn.Linear(NMEM, d)

            self.pi = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, self.na))
            self.pi_n = nn.Identity() if legacy_norm else RMSNorm(512)
            self.eff = nn.Linear(EFF * self.nb, 512)
            self.prev_s = nn.Linear(self.stick_n, 512)
            self.prop_pi = nn.Linear(PROP, 512)
            self.sc_pi = nn.Linear(4 * self.n_sc, 512)
            self.fast_w, self.fast_b = nn.Parameter(torch.zeros(self.na, d)), nn.Parameter(torch.zeros(self.na))
            self.sw = nn.Linear(512, 1)
            self.hold_b = nn.Parameter(torch.zeros(HK))

            self.v_obj = CriticHead(d, 256, self.n_sc, K_TAU, BINS)
            self.v_surv = CriticHead(d, 256, self.n_sc, K_TAU, BINS)
            self.v_pref = CriticHead(d, 256, self.n_sc, K_TAU, BINS)

            self.roll_in, self.roll, self.dec = nn.Linear(d, ROLL), nn.GRUCell(self.na, ROLL), Decoder(ROLL)
            self.roll_n = nn.Identity() if legacy_norm else RMSNorm(ROLL)
            self.roll_h, self.roll_r = nn.Linear(ROLL, d), nn.Linear(ROLL, len(STREAMS))
            self.hind_hn, self.hind_vn, self.hind_n = RMSNorm(d), RMSNorm(d), RMSNorm(512)
            self.hind = nn.Sequential(nn.Linear(2 * d, 512), nn.GELU(), nn.Linear(512, self.na))
            self.out = nn.Linear(ROLL, len(OUTCOMES))
            self.pref = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 1))
            self.pref_n = RMSNorm(128)
            self.where = Where() if with_where else None
            self.guess = nn.ModuleList(nn.Sequential(nn.Linear(ROLL, 128), RMSNorm(128), nn.GELU(), nn.Linear(128, VIEW)) for _ in range(GUESS))
            self.register_buffer("guess_view", torch.randn(d, VIEW, generator=torch.Generator().manual_seed(7)) / d ** 0.5)
            self.register_buffer("guess_scale", torch.zeros(()))

            nn.init.normal_(self.pi[0].weight, std=d ** -0.5)
            nn.init.zeros_(self.pi[0].bias)
            nn.init.normal_(self.pi[2].weight, std=(512.0 ** -0.5) * 0.1)
            nn.init.zeros_(self.pi[2].bias)
            nn.init.normal_(self.hind[0].weight, std=(2 * d) ** -0.5)
            nn.init.zeros_(self.hind[0].bias)
            nn.init.normal_(self.pref[0].weight, std=d ** -0.5)
            nn.init.zeros_(self.pref[0].bias)
            nn.init.zeros_(self.sw.weight)
            nn.init.constant_(self.sw.bias, SW0)
            nn.init.normal_(self.roll_h.weight, std=(ROLL ** -0.5) * 0.1)
            nn.init.zeros_(self.roll_h.bias)
            for m in (self.mem_out, self.eff, self.prev_s, self.inp_p, self.prop_pi, self.sc_pi, self.roll_r, self.hind[2], self.out, self.pref[2]):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        finally:
            if rng_state is not None:
                torch.random.set_rng_state(rng_state)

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
        return self.enc_n(self.enc(z).view(B, T, -1))

    def embed(self, a, sc, f, e, prop=None):
        sc_in = sc.float() if self.legacy_norm else symlog(sc.float())
        z = e + self.inp_a(pad32(a, self.stick_n, self.nb)) + self.inp_s(sc_in) + f.float().unsqueeze(-1) * self.inp_f
        if prop is not None:
            z = z + self.inp_p(prop.to(z.dtype))
        return z

    def bias(self, T, dev, dtype, born=None):
        i = torch.arange(T, device=dev)
        dist = (i[:, None] - i[None, :]).float()
        b = (-self.slopes[:, None, None] * dist).masked_fill((dist < 0) | (dist >= self.ctx), float("-inf"))
        if born is not None:
            b = b[None].masked_fill(i[None, None, None, :] < born[:, None, :, None], float("-inf"))
        return b.to(dtype)

    def forward(self, a, sc, f, e, prop=None, reset=None):
        z = self.embed(a, sc, f, e, prop)
        boundary = f if reset is None else reset
        born = torch.where(boundary, torch.arange(f.shape[1], device=f.device), 0).cummax(1).values if boundary.any() else None
        bias = self.bias(z.shape[1], z.device, z.dtype, born)
        for blk in self.blocks:
            z = blk(z, bias)
        return self.norm(z)

    def value_all(self, h, sc=None, return_hid=False):
        heads = (("obj", self.v_obj), ("surv", self.v_surv), ("pref", self.v_pref))
        if not return_hid:
            return {k: m(h, sc) for k, m in heads}
        vlg, hids = {}, {}
        for k, m in heads:
            vlg[k], hids[k] = m(h, sc, return_hid=True)
        return vlg, hids

    def value_scalar(self, h, th, sc=None):
        va = self.value_all(h, sc)
        hw = torch.tensor(HORIZON_W, device=h.device, dtype=torch.float32)
        return sum((th.mean(va[k]).mean(-1) if k == "surv" else (th.mean(va[k]) * hw).sum(-1)) for k in STREAMS)

    def pref_score(self, h):
        y = self.pref[1](self.pref_n(self.pref[0](h)))
        return self.pref[2](y).squeeze(-1)

    def hindsight(self, h_row, v_later):
        h_in = 0.2 * h_row + 0.8 * h_row.detach()
        x = torch.cat([self.hind_hn(h_in), self.hind_vn(v_later.detach())], -1)
        y = self.hind[1](self.hind_n(self.hind[0](x)))
        return softcap(self.hind[2](y).float(), self.logit_cap)

    def act(self, h, e, since=None, prev_stick=None, prop=None, sc=None, return_hid=False, cap=True):
        pre = self.pi[0](h) + self.eff(e.to(h.dtype))
        if prev_stick is not None:
            previous = prev_stick.long().clamp(0, self.stick_n - 1)
            pre = pre + self.prev_s(F.one_hot(previous, self.stick_n).to(h.dtype))
        if prop is not None:
            pre = pre + self.prop_pi(prop.to(h.dtype))
        if sc is not None:
            pre = pre + self.sc_pi(sc_feat(sc).to(h.dtype))
        y = self.pi[1](self.pi_n(pre))
        pad = self.pi[2](y).float() + 4.0 * torch.tanh((h.float() @ self.fast_w.T + self.fast_b) / 4.0)
        sw = self.sw(y).float()
        if since is not None:
            k = since.long()
            sw = sw + torch.where(k > 0, self.hold_b[k.clamp(1, HK) - 1], 0.0)[..., None]
        lg = torch.cat([pad, sw], -1)
        if cap:
            lg = cap_logits(lg, self.stick_n, self.logit_cap)
        return (lg, y) if return_hid else lg

    def roll_init(self, h):
        return self.roll_n(torch.tanh(self.roll_in(h)))

    def roll_step(self, s, a_onehot):
        return self.roll_n(self.roll(a_onehot.to(s.dtype), s))

    @torch.no_grad()
    def plan(self, h, lg, th, sc=None, plan_scale=1.0, w_v=0.6, w_haz=6.0):
        if plan_scale <= 0:
            return lg, {"kl_shift": lg.new_zeros(lg.shape[:-1]), "haz_pi": lg.new_zeros(lg.shape[:-1])}
        N, dev = h.shape[0], h.device
        S = self.stick_n
        s0 = self.roll_init(h)
        s = s0[:, None].expand(N, S, -1).reshape(N * S, -1)
        pads = torch.zeros(S, 1 + self.nb, dtype=torch.uint8, device=dev)
        pads[:, 0] = torch.arange(S, device=dev, dtype=torch.uint8)
        a = pad32(pads, S, self.nb).to(s.dtype)[None].expand(N, S, -1).reshape(N * S, -1)
        r_acc = torch.zeros(N * S, device=dev, dtype=torch.float32)
        use_r = bool(self.roll_r.weight.abs().max() > 1e-4)
        s8, disc = s, 1.0
        for step_k in range(1, 17):
            s = self.roll_step(s, a)
            if use_r:
                r_acc = r_acc + disc * symexp(self.roll_r(s).float()).sum(-1).clamp(-2.0, 5.0)
            disc *= GAMMAS[3]
            if step_k == 8:
                s8 = s
        out8 = torch.sigmoid(self.out(s8).float().view(N, S, -1))
        out16 = torch.sigmoid(self.out(s).float().view(N, S, -1))
        haz = 0.5 * (out8[..., OUTCOMES.index("hurt")] + out16[..., OUTCOMES.index("hurt")]) + 2.0 * out16[..., OUTCOMES.index("death")]
        sc_exp = None if sc is None else sc[:, None].expand(N, S, -1).reshape(N * S, -1)
        v16 = self.value_scalar(self.roll_h(s), th, sc_exp).view(N, S)
        q16 = r_acc.view(N, S) + disc * v16
        p0 = lg[:, :S].float().softmax(-1)
        v_adv = (q16 - (p0 * q16).sum(1, keepdim=True)).clamp(-2.0, 2.0)
        haz_pi = (p0 * haz).sum(1, keepdim=True)
        haz_gate = ((haz_pi - 0.06) / 0.08).clamp(0.0, 1.0)
        haz_adv = -(haz - haz_pi) * haz_gate
        planned = lg.float().clone()
        planned[:, :S] = planned[:, :S] + plan_scale * (w_v * v_adv + w_haz * haz_adv)
        planned = cap_logits(planned, S, self.logit_cap)
        p1 = planned[:, :S].softmax(-1).clamp(min=1e-6)
        kl = (p0.clamp(min=1e-6) * (p0.clamp(min=1e-6).log() - p1.log())).sum(-1)
        return planned, {"kl_shift": kl, "haz_pi": haz_pi.squeeze(1)}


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
    s = {k: v for k, v in old.items() if k.startswith(EYES + BRAIN + POLICY + ("slopes",))}
    if "rs_pi.bias" in old:
        s["pi.0.bias"] = old["pi.0.bias"] + old["rs_pi.bias"]
    return s


def widen(state, stick_n=STICK, n_buttons=NB, axes=(("inp_a.weight", 1), ("pi.2.weight", 0), ("pi.2.bias", 0), ("fast_w", 0), ("fast_b", 0),
                                                    ("hind.2.weight", 0), ("hind.2.bias", 0), ("roll.weight_ih", 1))):
    if stick_n != CELLS or "inp_a.weight" not in state or state["inp_a.weight"].shape[1] != 25 + n_buttons:
        return state, False
    out = dict(state)
    for name, ax in axes:
        if name not in state:
            continue
        x = state[name].movedim(ax, 0)
        fine = torch.stack([(x[a] + x[b]) / 2 for a, b in BETWEEN]) - (math.log(2) if name == "pi.2.bias" else 0.0)
        out[name] = torch.cat([x[:25], fine, x[25:]]).movedim(0, ax).contiguous()
    return out, True


def wide_mu(mu, stick_n=STICK, n_buttons=NB):
    na = stick_n + n_buttons
    if mu.shape[-1] == na + 1:
        return mu
    if stick_n == CELLS and mu.shape[-1] == 25 + n_buttons + 1:
        return np.concatenate([mu[..., :25], np.zeros(mu.shape[:-1] + (stick_n - 25,), mu.dtype), mu[..., 25:]], -1)
    return mu


def load_net(path, dev):
    s = torch.load(path, map_location="cpu", weights_only=False)
    cfg = s["cfg"]
    ver = cfg.get("one", 0)
    state = s["net"] if ver in (2, 6, 7) else adopt(s["net"], cfg)
    stick_n = int(cfg.get("stick_n", STICK))
    n_buttons = int(cfg.get("n_buttons", NB))
    n_sc = int(cfg.get("n_sc", NSC))
    is_legacy = ver < 6
    state, widened = widen(state, stick_n, n_buttons)
    out_trimmed = "out.weight" in state and state["out.weight"].shape[0] != len(OUTCOMES)
    if out_trimmed:
        state = state | {"out.weight": state["out.weight"][:len(OUTCOMES)], "out.bias": state["out.bias"][:len(OUTCOMES)]}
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
    net = Net(
        cfg["size"], cfg["ctx"], cfg.get("button_floor", 0.01),
        stick_n=stick_n, n_buttons=n_buttons, n_sc=n_sc,
        with_where=cfg.get("with_where", True),
        qk_norm=cfg.get("qk_norm", not is_legacy),
        legacy_norm=cfg.get("legacy_norm", is_legacy),
        logit_cap=cfg.get("logit_cap", LOGIT_CAP),
        init_seed=cfg.get("init_seed", None),
    )
    target_sd = net.state_dict()
    skip_hind = "hind_hn.weight" not in state
    skip_pref = "pref_n.weight" not in state
    filtered = {}
    for k, v in state.items():
        if (skip_hind and k.startswith("hind.")) or (skip_pref and k.startswith("pref.")):
            continue
        if k in target_sd and target_sd[k].shape == v.shape:
            filtered[k] = v
    fresh = (
        sorted(k for k in target_sd if k not in filtered)
        + ["out (trimmed to 4 outcomes)"] * out_trimmed
        + ["the stick's 16 finer directions (from their neighbours)"] * widened
        + ["spatial motion channels zero-padded in enc.0"] * enc_wide
        + [f"place reader widened to {PLACES} places"] * where_wide
    )
    must_have = ("enc.", "inp_a.", "inp_s.", "blocks.", "norm.", "mem.", "pi.")
    opt_new = ("prev_s.", "inp_p.", "prop_pi.", "sc_pi.", "pi_n.", "enc_n.", "qn.", "kn.")
    if any(k.startswith(must_have) and not any(k.startswith(o) or f".{o}" in k for o in opt_new) for k in fresh):
        raise SystemExit(f"{path} does not hold the eyes, brain and policy of One: missing {fresh}")
    net.load_state_dict(filtered, strict=False)
    net.to(dev).eval().mem.flatten_parameters()
    return net, s, fresh


def publish(obj, path):
    path = str(path)
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


@torch.no_grad()
def prop_seq(x, a, first, still_cell=STILL):
    B, T = x.shape[:2]
    dev = x.device
    xf = x.float()
    emb = Reader.see(x).view(B, T, -1).float()
    first_b = first.bool()
    age = torch.zeros(B, T, device=dev, dtype=torch.long)
    push_run = torch.zeros(B, T, device=dev, dtype=torch.long)
    cur_age = torch.zeros(B, device=dev, dtype=torch.long)
    cur_push = torch.zeros(B, device=dev, dtype=torch.long)
    moving_s = a[..., 0].long() != still_cell
    for t in range(T):
        f = first_b[:, t] | (t == 0)
        cur_age = torch.where(f, torch.zeros_like(cur_age), cur_age + 1)
        cur_push = torch.where((~f) & moving_s[:, t], cur_push + 1, torch.zeros_like(cur_push))
        age[:, t], push_run[:, t] = cur_age, cur_push

    def lag_diff(k):
        if T <= k:
            return torch.zeros(B, T, device=dev), torch.zeros(B, T, device=dev), torch.zeros(B, T, device=dev)
        df = (xf[:, k:] - xf[:, :-k]).abs()
        m_df = F.pad(df.mean((-3, -2, -1)) / 16.0, (k, 0))
        p_df = F.pad(df.mean(-1).flatten(2).topk(8, dim=-1).values.mean(-1) / 32.0, (k, 0))
        cd = F.pad((1.0 - (emb[:, k:] * emb[:, :-k]).sum(-1)).clamp(0.0, 2.0), (k, 0))
        ok = age >= k
        return torch.where(ok, m_df, 0.0), torch.where(ok, p_df, 0.0), torch.where(ok, cd, 0.0)

    d1, _, _ = lag_diff(1)
    d5, _, cd5 = lag_diff(5)
    d15, p15, cd15 = lag_diff(15)
    blk_now = (age >= 15) & (push_run >= 15) & (cd15 < 0.07) & (cd5 < 0.06) & (p15 < 0.62)
    blk = torch.zeros(B, T, device=dev, dtype=torch.float32)
    cur_blk = torch.zeros(B, device=dev, dtype=torch.long)
    for t in range(T):
        cur_blk = torch.where(blk_now[:, t], cur_blk + 1, torch.zeros_like(cur_blk))
        blk[:, t] = (cur_blk.float() / 20.0).clamp(0.0, 2.0)
    return torch.stack([d1, d5, d15, cd5, cd15, blk], -1)


class Cache:
    def __init__(self, net, B, dev, dtype):
        dh = net.d // net.heads
        self.k = [torch.zeros(B, net.heads, net.ctx, dh, device=dev, dtype=dtype) for _ in net.blocks]
        self.v = [torch.zeros(B, net.heads, net.ctx, dh, device=dev, dtype=dtype) for _ in net.blocks]
        self.tick, self.born, self.t = torch.full((net.ctx,), -10**9, device=dev), torch.zeros(B, dtype=torch.long, device=dev), 0
        self.tok_ring = torch.zeros(16, B, *GRID, K, device=dev, dtype=torch.int8)
        self.emb_ring = torch.zeros(16, B, 5 * 5 * K, device=dev, dtype=torch.float32)
        self.age = torch.zeros(B, device=dev, dtype=torch.long)
        self.push_run = torch.zeros(B, device=dev, dtype=torch.long)
        self.blk_streak = torch.zeros(B, device=dev, dtype=torch.long)
        self.has_prev = torch.zeros(B, device=dev, dtype=torch.bool)
        self.last_prop = torch.zeros(B, PROP, device=dev, dtype=torch.float32)
        self.still_cell = net.still_cell

    def bias(self, net, dtype):
        dist = (self.t - self.tick).float()
        bad = (self.tick[None] < self.born[:, None]) | (dist[None] < 0) | (dist[None] >= net.ctx)
        return (-net.slopes[None, :, None, None] * dist[None, None, None, :]).masked_fill(bad[:, None, None, :], float("-inf")).to(dtype)


def mem_cell(net, h, m):
    r, z, n = (F.linear(h.float(), net.mem.weight_ih_l0.float(), net.mem.bias_ih_l0.float())).chunk(3, -1)
    rh, zh, nh = (F.linear(m.float(), net.mem.weight_hh_l0.float(), net.mem.bias_hh_l0.float())).chunk(3, -1)
    r, z = torch.sigmoid(r + rh), torch.sigmoid(z + zh)
    return (1 - z) * torch.tanh(n + r * nh) + z * m.float()


def mem_tick(net, y, m, f):
    was = m.float() * ~f[:, None]
    return y + net.mem_out(was.to(y.dtype)).to(y.dtype), mem_cell(net, y, was), was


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
    d15_diff = (xf - cache.tok_ring[(rslot - 15) % 16].float()).abs()
    d15 = torch.where(age >= 15, d15_diff.mean((1, 2, 3)) / 16.0, 0.0)
    p15 = torch.where(age >= 15, d15_diff.mean(-1).flatten(1).topk(8, dim=-1).values.mean(-1) / 32.0, 0.0)
    cd5 = torch.where(age >= 5, (1.0 - (emb * cache.emb_ring[(rslot - 5) % 16]).sum(-1)).clamp(0.0, 2.0), 0.0)
    cd15 = torch.where(age >= 15, (1.0 - (emb * cache.emb_ring[(rslot - 15) % 16]).sum(-1)).clamp(0.0, 2.0), 0.0)
    pushing = (~rst) & (a[:, 0].long() != cache.still_cell)
    push_run = torch.where(pushing, cache.push_run + 1, torch.zeros_like(cache.push_run))
    blk_now = (age >= 15) & (push_run >= 15) & (cd15 < 0.07) & (cd5 < 0.06) & (p15 < 0.62)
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
    reset = first | ((bt["lid"][:, 1:] >= 0) & (bt["lid"][:, :-1] < 0)) if "lid" in bt else first
    prop = prop_seq(x, bt["pad"][:, :-1], reset, still_cell=net.still_cell)
    if warm > 1:
        with torch.no_grad():
            before = net.encode(x[:, :warm - 1], first=reset[:, :warm - 1])
        e = torch.cat([before, net.encode(x[:, warm - 1:], prev=x[:, warm - 2:-1], first=reset[:, warm - 1:])], 1)
    else:
        e = net.encode(x, first=reset)
    y = net(bt["pad"][:, :-1], bt["sc"][:, 1:], first, e, prop, reset=reset)
    m0 = bt["m0"].float() * ~reset[:, :1]
    with torch.autocast(y.device.type, enabled=False):
        out, _ = net.mem(y.float(), m0[None].contiguous())
        again = torch.nonzero(reset[:, 1:]).tolist()
        if again:
            out = out.clone()
            for b, p in again:
                out[b, p + 1:] = net.mem(y[b:b + 1, p + 1:].float())[0][0]
    m = torch.cat([m0[:, None], out[:, :-1]], 1) * ~reset[..., None]
    h = F.pad(y + net.mem_out(m.to(y.dtype)).to(y.dtype), (0, 0, 1, 0))
    ret = [h]
    if views:
        ret.append(F.pad(e, (0, 0, 1, 0)))
    if return_prop:
        ret.append(F.pad(prop, (0, 0, 1, 0)))
    return ret[0] if len(ret) == 1 else tuple(ret)


def forecast(net, h, pads, horizons=HORIZONS):
    s0 = net.roll_init(h)
    s, keep = s0, []
    for k in range(1, max(horizons) + 1):
        s = net.roll_step(s, pad32(pads[:, k - 1], net.stick_n, net.nb))
        if k in horizons:
            keep.append(s)
    return s0, torch.stack(keep, 1)


def seams(bt):
    return F.pad(bt["first"][:, 1:] | (bt["lid"][:, 1:] != bt["lid"][:, :-1]), (1, 0)).cumsum(1)


def forecast_pairs(bt, P, rows, horizons=HORIZONS, lit_end=True):
    L, dev = bt["lit"].shape[1], rows.device
    b = torch.arange(len(rows), device=dev)[:, None, None]
    at = rows[..., None] + torch.tensor(horizons, device=dev)
    inside = at < L
    at = at.clamp(max=L - 1)
    s = seams(bt)
    valid = inside & bt["lit"][b, rows[..., None]] & (s[b, at] == s[b, rows[..., None]])
    if lit_end:
        valid = valid & bt["lit"][b, at]
    return at, valid


def outcomes(bt, rows):
    B, L = bt["lit"].shape
    dev = rows.device
    b = torch.arange(B, device=dev)[:, None, None]
    s = seams(bt)
    h0, lit0, same = rows[..., None], bt["lit"][b, rows[..., None]], s[b, rows[..., None]]
    cut_c = F.pad(bt["cut"].cumsum(1), (1, 0))
    ev_f = bt["ev"].float()
    ev_c = F.pad(ev_f.nan_to_num().cumsum(1), (0, 0, 1, 0))
    unk_c = F.pad((~ev_f.isfinite()).cumsum(1), (0, 0, 1, 0))
    at = h0 + torch.tensor(HORIZONS, device=dev)
    inside = at < L
    at = at.clamp(max=L - 1)
    dead = (cut_c[b, at + 1] - cut_c[b, h0 + 1]) > 0
    still = s[b, at] == same
    live = inside & lit0 & (still | dead)
    ev_hit = ((ev_c[b, at + 1] - ev_c[b, h0 + 1]) > 0).float()
    ev_unk = (unk_c[b, at + 1] - unk_c[b, h0 + 1]) > 0
    return live, torch.cat([ev_hit.masked_fill(ev_unk, torch.nan), dead[..., None].float()], -1)


def guessed(net, s):
    return torch.stack([head(s) for head in net.guess], -2)


def forecast_loss(net, h, bt, P, anchors=48, gen=None, shuffle=False, views=None, paused=None, prop=None, r_streams=None):
    B, L = bt["lit"].shape
    T, dev, H = L - P - 1, h.device, max(HORIZONS)
    n_anc = min(anchors, T)
    rows = P + torch.stack([torch.randperm(T, device=dev, generator=gen)[:n_anc] for _ in range(B)])
    at, valid = forecast_pairs(bt, P, rows)
    if paused is not None:
        valid = valid & ~paused.gather(1, rows)[..., None] & ~paused.gather(1, at.flatten(1)).view_as(at)
    b = torch.arange(B, device=dev)
    pads = bt["pad"][b[:, None, None], (rows[..., None] + torch.arange(H, device=dev)).clamp(max=L - 1)].flatten(0, 1)
    if shuffle:
        pads = pads[torch.randperm(len(pads), device=dev, generator=gen)]
    h_anc = h[b[:, None], rows].flatten(0, 1)
    _, rolled = forecast(net, h_anc, pads)
    states = rolled[valid.flatten(0, 1)]
    pred = net.dec(states).float()
    who = b[:, None, None].expand_as(at)[valid]
    with torch.no_grad():
        target, now = tok(bt["tok"][who, at[valid]]), tok(bt["tok"][who, rows[..., None].expand_as(at)[valid]])
        diff_p = (target - now).abs().mean(-1, keepdim=True)
        w_p = 1.0 + 3.0 * diff_p / diff_p.mean((1, 2, 3), keepdim=True).clamp(min=1e-4)
    err = (pred - target).square().mean((1, 2, 3))
    w_err = ((pred - target).square() * w_p).mean((1, 2, 3)) / w_p.mean((1, 2, 3))
    loss = 0.5 * w_err.mean() if len(w_err) else h.sum() * 0
    rh_loss = rr_loss = 0.0
    if len(err) and not shuffle:
        with torch.no_grad():
            h_tgt = F.rms_norm(h[who, at[valid]].detach().float(), (net.d,))
        _, rolled_rh = forecast(net, h_anc.detach(), pads)
        l_rh = 0.5 * (net.roll_h(rolled_rh[valid.flatten(0, 1)]).float() - h_tgt).square().mean()
        loss = loss + l_rh
        rh_loss = float(l_rh.detach())
    if r_streams is not None and valid.any():
        rel = rows - P
        r_stack = torch.stack([r_streams[k].detach() for k in STREAMS], -1)
        rt = torch.zeros(B, rows.shape[1], len(HORIZONS), len(STREAMS), device=dev)
        with torch.no_grad():
            for hi_i, hz in enumerate(HORIZONS):
                rt[..., hi_i, :] = symlog(r_stack[b[:, None], (rel + hz - 1).clamp(max=T - 1)])
        pred_r = net.roll_r(rolled.detach()).float().view(B, -1, len(HORIZONS), len(STREAMS))
        rr_mask = valid[..., None] & rt.isfinite()
        l_rr = 0.5 * (pred_r[rr_mask] - rt[rr_mask]).square().sum() / rr_mask.sum().clamp(min=1)
        loss = loss + l_rr
        rr_loss = float(l_rr.detach())
    live, known = outcomes(bt, rows)
    if paused is not None:
        live = live & ~paused.gather(1, rows)[..., None]
    event_mask = live[..., None] & known.isfinite()
    miss = F.binary_cross_entropy_with_logits(net.out(rolled).float().reshape_as(known), known.nan_to_num(), reduction="none")
    event_n = event_mask.sum((0, 1, 2))
    event_nll = (miss * event_mask).sum((0, 1, 2)) / event_n.clamp(min=1)
    loss = loss + event_nll.sum()
    with torch.no_grad(), torch.autocast(dev.type, enabled=False):
        turned, near = (h[b[:, None], at[..., -1]] - h[b[:, None], rows]).float() @ net.guess_view, valid[..., -1]
        if net.training and int(near.sum()) > 8:
            t_std = turned[near].std().clamp(min=1e-4)
            net.guess_scale.copy_(t_std if net.guess_scale == 0 else net.guess_scale.lerp(t_std, 0.01))
        turned, near = turned / net.guess_scale.clamp(min=1e-4), near & (net.guess_scale > 0)
    with torch.autocast(dev.type, enabled=False):
        g_all = guessed(net, rolled[:, -1].detach().float()).view(B, -1, GUESS, VIEW)
        apart = 0.5 * (g_all - turned[:, :, None]).square().mean(-1)[near]
    if len(apart):
        loss = loss + apart.mean()
    drawn = bt["fresh"].gather(1, rows)[..., None].expand_as(at)[valid]
    looked = views is not None and bool(drawn.any())
    if looked:
        row = rows[..., None].expand_as(at)[valid][drawn]
        who_h, later = who[drawn], at[valid][drawn]
        if shuffle:
            mix = torch.randperm(len(who_h), device=dev, generator=gen)
            later, other = later[mix], who_h[mix]
        else:
            other = who_h
        pad = bt["pad"][who_h, row]
        with torch.no_grad(), torch.autocast(dev.type, enabled=False):
            ef = (bt["pad"][..., 1:1 + net.nb] > 0).float().unfold(1, EFF, 1)[who_h, row - EFF].transpose(-1, -2).flatten(-2)
            pr_r = None if prop is None else prop[who_h, row]
            expected = net.act(h[who_h, row].float(), ef, bt["since"][who_h, row], bt["pad"][who_h, row - 1, 0], pr_r, bt["sc"][who_h, row])
            prior = pad_logp(*policy(expected, net.floor, net.stick_n)[:2], pad)
        hint = F.pad(net.hindsight(h[who_h, row], views[other, later].detach()), (0, 1))
        back = pad_logp(*policy(expected + hint, net.floor, net.stick_n)[:2], pad)
        loss = loss - back.mean()
    with torch.no_grad():
        k = torch.arange(len(HORIZONS), device=dev).expand_as(at)[valid]
        copy = (now - target).square().mean((1, 2, 3))
        st = {"f_loss": float(err.mean()) if len(err) else 0.0, "f_pairs": len(err),
              "f_var": float((target - target.mean(0)).square().mean()) if len(err) > 1 else 0.0, "rh_loss": rh_loss, "rr_loss": rr_loss}
        if looked:
            st |= {"hind": float(-back.mean()), "hind_prior": float(-prior.mean()), "hind_pairs": len(back)}
        for j, horizon in enumerate(HORIZONS):
            if (k == j).any():
                st[f"f{horizon}"], st[f"c{horizon}"] = float(err[k == j].mean()), float(copy[k == j].mean())
        rate = ((known.nan_to_num() * event_mask).sum((0, 1, 2)) / event_n.clamp(min=1)).clamp(1e-6, 1 - 1e-6)
        st["o_pairs"] = int(live.sum())
        for j, name in enumerate(OUTCOMES):
            st[f"o_{name}_n"] = int(event_n[j])
            if event_n[j]:
                st[f"o_{name}"] = float(event_nll[j])
                st[f"o_{name}_rate"] = float(-(rate[j] * rate[j].log() + (1 - rate[j]) * (1 - rate[j]).log()))
        if len(apart):
            st["g_loss"] = float(apart.mean())
    return loss, st


class Prefs:
    def __init__(self, path):
        self.dir = Path(path)
        self.known, self.train_frames = set(), set()
        self.train_items, self.held, self.val_items = [], [], []
        self.goal, self.val_acc = None, 0.0

    def __len__(self):
        return len(self.train_items) + len(self.val_items)

    def scan(self, goal=None):
        if goal is not None and goal != self.goal:
            self.__init__(self.dir)
            self.goal = goal
        if not self.dir.exists():
            return 0
        added = False
        for f in sorted(self.dir.glob("*.npz")):
            if f.name in self.known or f.name.endswith(".tmp.npz"):
                continue
            try:
                with np.load(f) as z:
                    if self.goal is not None and "goal" in z.files and str(z["goal"]) != self.goal:
                        self.known.add(f.name)
                        continue
                    y = float(z["y"])
                    if not y:
                        self.known.add(f.name)
                        continue
                    source = str(z["source_run"]) if "source_run" in z.files else f.name
                    held = int(hashlib.md5(source.encode()).hexdigest()[:8], 16) % 5 == 0
                    item = {k: np.asarray(z[k]) for k in ("tok_a", "pad_a", "sc_a", "first_a", "tok_b", "pad_b", "sc_b", "first_b")}
                    item.update(y=np.float32(y), name=f.name)
            except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
                continue
            frames = {hashlib.blake2b(np.ascontiguousarray(frame), digest_size=12).digest() for k in ("tok_a", "tok_b") for frame in item[k]}
            if held:
                self.held.append((item, frames))
            else:
                self.train_frames.update(frames)
                self.train_items.append(item)
            self.known.add(f.name)
            added = True
        if added:
            self.held = [(p, f) for p, f in self.held if f.isdisjoint(self.train_frames)]
            self.val_items, seen = [], set()
            for p, frames in sorted(self.held, key=lambda pair: pair[0]["name"]):
                if frames.isdisjoint(seen):
                    self.val_items.append(p)
                    seen.update(frames)
            self.val_acc = 0.0
        return len(self)

    @staticmethod
    def pack(picks):
        L = min(min(len(p["tok_a"]), len(p["tok_b"])) for p in picks)
        out = {k: np.stack([p[k][-L:] for p in picks]) for k in ("tok_a", "pad_a", "sc_a", "first_a", "tok_b", "pad_b", "sc_b", "first_b")}
        out["y"] = np.array([p["y"] for p in picks], np.float32)
        return out

    def batch(self, rng, n=8, val=False):
        pool = self.val_items if val else self.train_items
        if not pool:
            return None
        idx = rng.integers(len(pool), size=min(n, len(pool))) if not val else np.arange(min(n, len(pool)))
        return self.pack([pool[int(i)] for i in idx])

    @torch.no_grad()
    def validate(self, net, dev):
        if not self.val_items:
            return {}
        was = net.training
        net.eval()
        ok = tot = 0
        for i in range(0, len(self.val_items), 16):
            pb = {k: torch.as_tensor(v, device=dev) for k, v in self.pack(self.val_items[i:i + 16]).items()}
            _, st = pref_loss(net, pb)
            n = len(pb["y"])
            ok += st["pref_acc"] * n
            tot += n
        if was:
            net.train()
        self.val_acc = ok / max(tot, 1)
        return {"pref_val_acc": self.val_acc, "pref_val_n": tot}


def pref_loss(net, pb):
    def score_clip(tok_c, pad_c, sc_c, first_c):
        bt_c = {"tok": tok_c, "pad": pad_c, "sc": sc_c, "first": first_c, "m0": torch.zeros(tok_c.shape[0], NMEM, device=tok_c.device, dtype=torch.float32)}
        with torch.no_grad():
            h_c, pr_c = unroll(net, bt_c, return_prop=True)
            active = moving(tok_c).to(tok_c.device)[:, 1:] & (pr_c[:, 1:, 5] == 0)
        with torch.autocast(tok_c.device.type, enabled=False):
            r = net.pref_score(h_c[:, 1:].detach().float())
        m = active.float()
        return (r * m).sum(1) / m.sum(1).clamp(min=1.0)

    ra, rb = score_clip(pb["tok_a"], pb["pad_a"], pb["sc_a"], pb["first_a"]), score_clip(pb["tok_b"], pb["pad_b"], pb["sc_b"], pb["first_b"])
    y = pb["y"].float()
    diff = ra - rb
    sign = torch.sign(y)
    w = y.abs().clamp(min=1.0)
    loss = (w * F.softplus(-sign * diff)).sum() / w.sum().clamp(min=1.0) + 1e-3 * (ra.square().mean() + rb.square().mean())
    acc = float(((diff * sign) > 0).float().mean())
    return loss, {"pref_loss": float(loss.detach()), "pref_acc": acc}


class Tape:
    def __init__(self, path, n=0, cap=0, create=False, meta=None, stick_n=STICK, n_buttons=NB, n_sc=NSC):
        self.path = str(path)
        if create:
            self.stick_n, self.nb, self.n_sc = int(stick_n), int(n_buttons), int(n_sc)
            self.n, self.c = n, cap
            self.meta = dict(meta or {}) | {"id": os.urandom(16).hex(), "one": 2, "stick_n": self.stick_n, "n_buttons": self.nb, "n_sc": self.n_sc}
            os.makedirs(self.path, exist_ok=True)
        else:
            m = json.load(open(os.path.join(self.path, "meta.json")))
            self.n, self.c, self.meta = m["n"], m["cap"], m.get("meta", {})
            pad_f = os.path.join(self.path, "pad.npy")
            if "n_buttons" in self.meta:
                self.nb = int(self.meta["n_buttons"])
            elif "buttons" in self.meta:
                self.nb = len(self.meta["buttons"])
            elif os.path.exists(pad_f):
                self.nb = int(np.load(pad_f, mmap_mode="r").shape[-1]) - 1
            else:
                self.nb = NB
            self.stick_n = int(self.meta.get("stick_n", STICK))
            self.n_sc = int(self.meta.get("n_sc", NSC))
        self.fields = fields_for(self.stick_n, self.nb, self.n_sc)
        self.native = self.meta.get("one") in (2, 6, 7)
        if not create and not self.native and not self.meta.get("record_high_objectives"):
            raise ValueError(f"{self.path}: objective marks of this old tape need a review this code no longer does")
        for k, (shape, dt) in self.fields.items():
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
        shape = self.fields["tok"][0]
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
        if not self.live(a):
            return 0.0
        rows = np.arange(max(int(since), self.oldest), a + 1) % self.c
        gain = float(np.asarray(self.went[rows, i], np.float64).sum())
        if gain > 0:
            self.went[a % self.c, i] = np.float16(float(self.went[a % self.c, i]) - gain)
        return max(gain, 0.0)

    def fill(self, t, tok_x, pad, mu, m, sc, first, lit, fresh, lid, since, received, settled=None, went=0.0, rung=0, top=0):
        k = t % self.c
        self.went[k], self.rung[k], self.top[k] = went, rung, top
        self.ok[k] &= received
        self.tok[k], self.pad[k], self.mu[k], self.m[k], self.sc[k], self.first[k], self.lit[k], self.fresh[k], self.lid[k], self.since[k] = tok_x, pad, mu, m, sc, first, lit, fresh, lid, since
        self.head[1:] = t + 1 if settled is None else settled
        self.head[0] = t + 1


def left_pad(win, L, still_cell=STILL, incoming_pad=None, left=None):
    n = L - len(win["lit"])
    if n <= 0:
        return win
    left = n if left is None else min(n, max(0, left))
    out = {"pg": win["pg"], "m0": np.zeros_like(win["m0"]) if left else win["m0"], "bold": win.get("bold", np.float32(1.0))}
    for k, v in win.items():
        if k in out:
            continue
        fill = np.empty((n,) + v.shape[1:], v.dtype)
        if k in ("lit", "ok", "fresh", "first", "went", "rung", "top"):
            fill[:] = 0
        elif k == "cut":
            fill[:] = True
        elif k == "lid":
            fill[:] = -1
        elif k in ("ev", "mu"):
            fill[:] = np.nan
        elif k == "pad":
            fill[:] = 0
            fill[:, 0] = still_cell
            if left and incoming_pad is not None:
                fill[left - 1] = incoming_pad
        else:
            fill[:] = 0
        out[k] = np.concatenate([fill[:left], v, fill[left:]], 0)
    return out


def pick_windows(tapes, rng, B, T, P):
    need = P + T + 1
    live = [(tp, tp.oldest + MARGIN, tp.ready()) for tp in tapes]
    spans = [(tp, b, lo, int(hi[b]) - need) for tp, lo, hi in live for b in range(tp.n) if int(hi[b]) - need >= lo]
    if not spans:
        return None
    w = np.array([hi - lo + 1 for _, _, lo, hi in spans], np.float64)
    idx = rng.choice(len(spans), size=B, p=w / w.sum())
    out = []
    for i in idx:
        tp, b, lo, hi = spans[i]
        out.append((tp, b, int(rng.integers(lo, hi + 1))))
    return out


def read_window(tp, b, s, T, P):
    rows = np.arange(s - P, s + T + 1) % tp.c
    out = {k: np.asarray(tp.read(k, rows, b)) for k in tp.fields if k != "m"}
    out["mu"] = wide_mu(out["mu"], tp.stick_n, tp.nb)
    return out | {"tok": tp.frames(rows, b), "m0": np.asarray(tp.m[rows[1], b]), "pg": np.bool_(tp.native), "bold": np.float32(tp.meta.get("bold", 1.0))}


def stack_windows(wins):
    return {k: np.stack([w[k] for w in wins]) for k in wins[0]}


class Kept:
    def __init__(self, path, sure=False, stick_n=STICK, n_buttons=NB, n_sc=NSC):
        self.dir, self.sure, self.at = Path(path), sure, {}
        self.stick_n, self.nb, self.n_sc = int(stick_n), int(n_buttons), int(n_sc)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.files = sorted(self.dir.glob("*.npz"))
        if not sure:
            self.files.extend(sorted((self.dir / "recovered").glob("*.npz")))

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
        clip = {k: np.asarray(tp.read(k, rows, body)) for k in tp.fields}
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
            nb = int(z["pad"].shape[-1]) - 1 if "pad" in z.files else self.nb
            flds = fields_for(self.stick_n, nb, self.n_sc)
            clip = {k: z[k] if k in z.files else np.full((len(z["lit"]),) + flds[k][0], np.nan if k == "mu" else 0, flds[k][1]) for k in flds}
            pg, bold = bool(z["pg"]), np.float32(z["bold"]) if "bold" in z.files else np.float32(1.0)
            incoming_pad = z["initial_incoming_pad"] if "initial_incoming_pad" in z.files else None
            burn = int(z["replay_burn"]) if "replay_burn" in z.files else None
        clip["mu"] = wide_mu(clip["mu"], self.stick_n, nb)
        n, L = len(clip["lit"]), P + T + 1
        end = n if n <= L or rng.random() < 0.5 else int(rng.integers(L, n + 1))
        lo = max(0, end - L)
        return left_pad({k: v[lo:end] for k, v in clip.items() if k != "m"} | {"m0": clip["m"][min(lo + 1, n - 1)], "pg": pg, "bold": bold}, L,
                        incoming_pad=incoming_pad, left=None if burn is None else P - burn)


class Places:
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
                        self.shown.append(np.full(len(z["tok"]), "kind" in z.files and str(z["kind"]) in ("screen", "pause")))
                        self.files[int(z["at"])] += 1


@torch.no_grad()
def vtrace_multi(v, r, disc_k, rho, lam=0.95, fade=None):
    B, T, K_t = disc_k.shape
    vf = v.permute(0, 2, 1).reshape(B * K_t, T + 1)
    rf = r[:, None, :].expand(B, K_t, T).reshape(B * K_t, T)
    df = disc_k.permute(0, 2, 1).reshape(B * K_t, T)
    rh = rho[:, None, :].expand(B, K_t, T).reshape(B * K_t, T)
    fm = (torch.zeros_like(rho, dtype=torch.bool) if fade is None else fade)[:, None, :].expand(B, K_t, T).reshape(B * K_t, T)
    rc = torch.where(fm, torch.ones_like(rh), rh.clamp(max=1.0))
    cc = torch.where(fm, torch.ones_like(rh), lam * rh.clamp(max=1.0))
    delta = rc * (rf + df * vf[:, 1:] - vf[:, :-1])
    vs = vf[:, :-1] + discounted_sum(delta, df * cc)
    adv = rf + df * torch.cat([vs[:, 1:], vf[:, -1:]], 1) - vf[:, :-1]
    return vs.view(B, K_t, T).permute(0, 2, 1), adv.view(B, K_t, T).permute(0, 2, 1)


def priced(prices):
    return {"objective": 50.0, "progress": 0.0, "hurt": 0.0, "death": 0.0, "place": 0.0, "pref": 0.0} | prices


def lexicographic_advantage(a_obj, a_surv, a_pref):
    m_obj = a_obj.abs()
    conflict = (a_obj * a_pref < 0) & (m_obj > 0.25)
    return a_obj + 0.5 * torch.exp(-0.5 * m_obj) * a_surv + torch.exp(-2.0 * m_obj) * (~conflict).float() * a_pref


def window_action(net, bt, P, h, prop, return_hid=False):
    T = h.shape[1]
    now = slice(P, P + T)
    history = (bt["pad"][..., 1:1 + net.nb] > 0).float().unfold(1, EFF, 1)[:, P - EFF:P - EFF + T].transpose(-1, -2).flatten(-2)
    previous = bt["pad"][:, P - 1:P + T - 1, 0]
    with torch.autocast(h.device.type, enabled=False):
        return net.act(h.float(), history, bt["since"][:, now], previous, prop, bt["sc"][:, now], return_hid=return_hid)


def parts(net, th, bt, h, P, prices, gamma=None, paused=None, h_v_scale=0.0, h_pi_scale=0.0, prop=None, return_hids=False):
    pad, lid, cut = bt["pad"], bt["lid"], bt["cut"]
    T = pad.shape[1] - P - 1
    now, nxt = slice(P, P + T), slice(P + 1, P + T + 1)
    sw = bt["fresh"][:, now]
    if prop is None:
        prop = F.pad(prop_seq(bt["tok"][:, 1:], pad[:, :-1], bt["first"][:, 1:], still_cell=net.still_cell), (0, 0, 1, 0))
    pr_now = prop[:, now]
    with torch.autocast(h.device.type, enabled=False):
        hf = h.float()
        still = hf.detach()
        h_v = h_v_scale * hf + (1.0 - h_v_scale) * still if h_v_scale > 0 else still
        h_pi = h_pi_scale * hf + (1.0 - h_pi_scale) * still if h_pi_scale > 0 else still
        vlg, v_hids = net.value_all(h_v[:, P:], bt["sc"][:, P:], return_hid=True)
        lg, pi_hid = window_action(net, bt, P, h_pi[:, now], pr_now, return_hid=True)
    real_now, real_nxt = lid[:, now] >= 0, lid[:, nxt] >= 0
    same_session = ~bt["first"][:, nxt] & real_now & real_nxt
    same_life = (lid[:, nxt] == lid[:, now]) & same_session
    valid = bt["ok"][:, now] & ~cut[:, now] & real_now
    fade = same_session & ~valid
    pr_c = priced(prices)
    p_now = paused[:, now] if paused is not None else None
    ev_nxt = bt["ev"][:, nxt].float()
    prices_t = ev_nxt.new_tensor([pr_c["objective"], pr_c["progress"], -pr_c["hurt"]])
    paid = torch.where(prices_t != 0, ev_nxt * prices_t, 0.0)
    r_obj = torch.where(same_session, paid[..., :2].sum(-1), 0.0)
    r_surv = torch.where(same_session, paid[..., 2] - pr_c["death"] * cut[:, nxt].float(), 0.0)
    went = bt["went"][:, nxt].float() * same_life.float()
    pref_r = torch.zeros_like(went)
    if pr_c["pref"] > 0:
        with torch.no_grad():
            pf_mask = bt["lit"][:, P:] & (prop[:, P:, 5] == 0) & (~paused[:, P:] if paused is not None else True)
            u_all = torch.sigmoid(net.pref_score(still[:, P:]).clamp(-6.0, 6.0))
            delta_u = (u_all[:, 1:] - u_all[:, :-1]).clamp(-0.5, 0.5)
            pref_r = torch.where(pf_mask[:, 1:] & same_life, torch.where(pf_mask[:, :-1], delta_u, 0.0) + RATE * (u_all[:, 1:] - 0.5), 0.0)
    r_pref = pr_c["place"] * went + pr_c["pref"] * pref_r
    r_streams = {"obj": r_obj, "surv": r_surv, "pref": r_pref}
    r = r_obj + r_surv + r_pref
    gammas_t = torch.tensor(GAMMAS, device=h.device, dtype=torch.float32)
    disc_pos = gammas_t[None, None, :] * same_session[..., None].float()
    if p_now is not None:
        disc_pos = torch.where((p_now & same_session)[..., None], torch.ones_like(disc_pos), disc_pos)
    disc_surv = torch.where(fade[..., None], torch.ones_like(disc_pos), disc_pos)
    disc_streams = {"obj": disc_pos, "surv": disc_surv, "pref": disc_pos}
    g_s = GAMMAS[3] if gamma is None else float(gamma)
    disc_scalar = torch.where(p_now & same_session, torch.ones_like(r), g_s * same_session.float()) if p_now is not None else g_s * same_session.float()
    v_means = {k: th.mean(vlg[k]) for k in STREAMS}
    hw_v = torch.tensor(HORIZON_W, device=h.device, dtype=torch.float32)
    v_scalar = sum((v_means[k].mean(-1) if k == "surv" else (v_means[k] * hw_v).sum(-1)) for k in STREAMS)
    out = dict(lg=lg, vlg=vlg, v=v_means, v_scalar=v_scalar, a=pad[:, now], sw=sw,
               lp=logp(lg, pad[:, now], sw, net.floor, net.stick_n), f=bt["lit"][:, now],
               valid=valid, fade=fade, v_valid=valid | fade, same_session=same_session,
               r=r, r_streams=r_streams, disc=disc_scalar, disc_streams=disc_streams, went=went, pref_r=pref_r)
    if return_hids:
        out["pi_hid"], out["v_hids"] = pi_hid, v_hids
    return out


@torch.no_grad()
def own_logits(net, bt, P):
    h, prop = unroll(net, bt, return_prop=True)
    return window_action(net, bt, P, h[:, P:-1], prop[:, P:-1])


def rl_loss(net, th, bt, h, P, prices, lam=0.95, h_v_scale=0.05, h_pi_scale=0.05, paused=None, prop=None, *,
            ema_lg, ref_lg=None, spo_eps=0.2, kl_ema=0.2, kl_ref=0.4, ent_w=1e-3, return_q=False):
    q = parts(net, th, bt, h, P, prices, paused=paused, h_v_scale=h_v_scale, h_pi_scale=h_pi_scale, prop=prop, return_hids=True)
    T, lg, sw = q["lp"].shape[1], q["lg"], q["sw"]
    s_idx = q["a"][..., 0].long().clamp(0, net.stick_n - 1)
    bits_bool = q["a"][..., 1:1 + net.nb] > 0
    bits_f = bits_bool.float()
    mu = bt["mu"][:, P:P + T].float()
    free_sw = ~forced(mu[..., net.na])
    with torch.no_grad():
        p_s_cur, p_b_cur, p_sw_cur = policy(lg.detach(), net.floor, net.stick_n)
        p_s_ema, p_b_ema, p_sw_ema = policy(ema_lg.detach(), net.floor, net.stick_n)
        mu_s = mu[..., :net.stick_n].clamp(min=1e-6)
        mu_b = mu[..., net.stick_n:net.na].clamp(1e-6, 1.0 - 1e-6)
        mu_sw = torch.where(free_sw, mu[..., net.na].clamp(1e-6, 1.0 - 1e-6), p_sw_cur)
        logged = torch.isfinite(mu).all(-1) & (mu[..., :net.stick_n].sum(-1) > 0) & q["lp"].isfinite()
        p_s_cur_a = p_s_cur.clamp(min=1e-6).gather(-1, s_idx.unsqueeze(-1)).squeeze(-1)
        mu_s_a = mu_s.gather(-1, s_idx.unsqueeze(-1)).squeeze(-1)
        l_rs_cur = p_s_cur_a.log() - mu_s_a.log()
        if net.nb > 0:
            p_b_cur_a = torch.where(bits_bool, p_b_cur, 1.0 - p_b_cur).clamp(min=1e-6)
            mu_b_a = torch.where(bits_bool, mu_b, 1.0 - mu_b).clamp(min=1e-6)
            l_rb_mean = (p_b_cur_a.log() - mu_b_a.log()).mean(-1)
        else:
            mu_b_a, l_rb_mean = torch.ones_like(mu_b), torch.zeros_like(l_rs_cur)
        p_sw_cur_a = torch.where(sw, p_sw_cur, 1.0 - p_sw_cur).clamp(min=1e-6)
        mu_sw_a = torch.where(sw, mu_sw, 1.0 - mu_sw).clamp(min=1e-6)
        l_rsw_cur = torch.where(free_sw, p_sw_cur_a.log() - mu_sw_a.log(), torch.zeros_like(l_rs_cur))
        log_rho_vt = l_rsw_cur + torch.where(sw, l_rs_cur + l_rb_mean, torch.zeros_like(l_rs_cur))
        rho_vt = torch.where(logged & log_rho_vt.isfinite(), log_rho_vt.clamp(-20.0, 20.0).exp(), torch.zeros_like(log_rho_vt))
        p_s_ema_a = p_s_ema.clamp(min=1e-6).gather(-1, s_idx.unsqueeze(-1)).squeeze(-1)
        rho_s_ema = torch.where(logged, (p_s_ema_a / mu_s_a).clamp(0.0, 2.0), torch.zeros_like(l_rs_cur))
        if net.nb > 0:
            p_b_ema_a = torch.where(bits_bool, p_b_ema, 1.0 - p_b_ema).clamp(min=1e-6)
            rho_b_ema = torch.where(logged[..., None], (p_b_ema_a / mu_b_a).clamp(0.0, 2.0), torch.zeros_like(mu_b))
        else:
            rho_b_ema = torch.zeros_like(mu_b)
        p_sw_ema_a = torch.where(sw, p_sw_ema, 1.0 - p_sw_ema).clamp(min=1e-6)
        rho_sw_ema = torch.where(logged & free_sw, (p_sw_ema_a / mu_sw_a).clamp(0.0, 2.0), torch.zeros_like(l_rs_cur))

    valid = q["valid"] & logged
    value_only = ~bt["pg"][:, None] & ~logged & q["valid"]
    v_valid = valid | value_only | q["fade"]
    value_rho = torch.where(value_only, 1.0, rho_vt * valid)
    dm = (valid & q["f"]).float()
    nd = dm.sum().clamp(min=1.0)
    hw_t = torch.tensor(HORIZON_W, device=h.device, dtype=torch.float32)
    l_v_total = torch.zeros((), device=h.device)
    a_norm, v_losses = {}, {}
    for k in STREAMS:
        reward = q["r_streams"][k]
        observed = torch.isfinite(reward)
        labeled = v_valid & observed
        vs_k, adv_k = vtrace_multi(q["v"][k].detach(), reward.nan_to_num(), q["disc_streams"][k], value_rho * observed, lam=lam, fade=q["fade"] & observed)
        l_vk = (th.loss(q["vlg"][k][:, :-1], vs_k) * labeled[..., None]).sum() / (labeled.sum().clamp(min=1) * K_TAU)
        l_v_total = l_v_total + l_vk
        v_losses[k] = float(l_vk.detach())
        a_raw = adv_k.mean(-1) if k == "surv" else (adv_k * hw_t).sum(-1)
        m_a = valid & q["f"] & observed
        scale = a_raw[m_a].std().clamp(min=0.05) if int(m_a.sum()) >= 4 else a_raw.new_tensor(1.0)
        a_norm[k] = torch.where(observed, (a_raw / scale).clamp(-4.0, 4.0), 0.0)
    adv_eff = lexicographic_advantage(a_norm["obj"], a_norm["surv"], a_norm["pref"]).detach()
    has_clip = "clip" in bt
    elig_base = valid & q["f"] & ((bt["pg"] | bt["clip"]) if has_clip else bt["pg"])[:, None]
    elig_sw = elig_base & free_sw
    elig_pad = elig_base & free_sw & sw
    l_pi = l_pi_s = l_pi_b = l_pi_sw = torch.zeros((), device=lg.device)
    if int((elig_sw | elig_pad).sum()) >= 2:
        with torch.no_grad():
            def _norm(m):
                if int(m.sum()) >= 2 and float(adv_eff[m].std()) > 1e-6:
                    x = adv_eff[m]
                    return ((adv_eff - x.mean()) / x.std().clamp(min=0.05)).clamp(-4.0, 4.0)
                return adv_eff.clamp(-4.0, 4.0)
            a_pad, a_sw = _norm(elig_pad), _norm(elig_sw)
        w_pad, w_sw = elig_pad.float(), elig_sw.float()
        n_pad, n_sw = w_pad.sum().clamp(min=1.0), w_sw.sum().clamp(min=1.0)
        lp_s_cur = F.log_softmax(lg[..., :net.stick_n].float(), dim=-1).gather(-1, s_idx.unsqueeze(-1)).squeeze(-1)
        lp_s_ema = F.log_softmax(ema_lg[..., :net.stick_n].detach().float(), dim=-1).gather(-1, s_idx.unsqueeze(-1)).squeeze(-1)
        l_pi_s = -(rho_s_ema * spo_objective((lp_s_cur - lp_s_ema).clamp(-2.5, 2.5).exp(), a_pad, spo_eps) * w_pad).sum() / n_pad
        if net.nb > 0:
            lp_b_cur = -F.binary_cross_entropy_with_logits(lg[..., net.stick_n:net.na].float(), bits_f, reduction="none")
            lp_b_ema = -F.binary_cross_entropy_with_logits(ema_lg[..., net.stick_n:net.na].detach().float(), bits_f, reduction="none")
            l_pi_b = -(rho_b_ema * spo_objective((lp_b_cur - lp_b_ema).clamp(-2.5, 2.5).exp(), a_pad[..., None], spo_eps) * w_pad[..., None]).sum() / (n_pad * net.nb)
        lp_sw_cur = -F.binary_cross_entropy_with_logits(lg[..., net.na].float(), sw.float(), reduction="none")
        lp_sw_ema = -F.binary_cross_entropy_with_logits(ema_lg[..., net.na].detach().float(), sw.float(), reduction="none")
        l_pi_sw = -(rho_sw_ema * spo_objective((lp_sw_cur - lp_sw_ema).clamp(-2.5, 2.5).exp(), a_sw, spo_eps) * w_sw).sum() / n_sw
        l_pi = l_pi_s + l_pi_b + l_pi_sw
    kl_s, kl_b_sum, kl_sw, s0 = pure_kl_parts(ema_lg, lg, free_sw, stick_n=net.stick_n)
    m_kl_ema = ((kl_sw + s0 * (kl_s + kl_b_sum)) * dm).sum() / nd
    p_s, p_b, p_sw = pure_policy(lg, stick_n=net.stick_n)
    ent_s = (p_sw.detach() * -(p_s * p_s.log()).sum(-1) * dm).sum() / (p_sw.detach() * dm).sum().clamp(min=1.0)
    m_kl_ref = torch.zeros((), device=lg.device)
    if ref_lg is not None and kl_ref > 0:
        rs, rb, rsw, rs0 = pure_kl_parts(ref_lg, lg, free_sw, stick_n=net.stick_n)
        kl_ref_t = rsw + rs0 * (rs + rb)
        ref_w = torch.where(bt["rp"][:, None], torch.ones_like(kl_ref_t), torch.full_like(kl_ref_t, 0.1)) if "rp" in bt and bool(bt["rp"].any()) else torch.ones_like(kl_ref_t)
        ref_m = ref_w * dm
        m_kl_ref = (kl_ref_t * ref_m).sum() / ref_m.sum().clamp(min=1.0)
    loss = l_v_total + l_pi + kl_ema * m_kl_ema + kl_ref * m_kl_ref - ent_w * ent_s
    with torch.no_grad():
        st = {
            "v_loss": float(l_v_total), "v_obj_loss": v_losses["obj"], "v_surv_loss": v_losses["surv"], "v_pref_loss": v_losses["pref"],
            "pg_loss": float(l_pi), "pg_s": float(l_pi_s), "pg_b": float(l_pi_b), "pg_sw": float(l_pi_sw),
            "ent": float(ent_s), "kl_ema": float(m_kl_ema), "kl_ref": float(m_kl_ref),
            "btn_mean": float((p_b.mean(-1) * dm).sum() / nd) if net.nb > 0 else 0.0,
            "went": float(q["went"].mean()) * 600, "r_sum": float(q["r"].sum()),
        }
    return (loss, st, q) if return_q else (loss, st)
