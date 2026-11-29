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

from couch.adapter.base import BETWEEN, CELLS, stick_dir

GRID, K = (15, 20), 64
STICK, NB = CELLS, 9
NA = STICK + NB
NSC, NSC_F = 8, 32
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
STREAM_TAU = {"obj": 0.50, "surv": 0.50, "pref": 0.50}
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
SIZES = {"S": dict(d=384, layers=6, heads=6), "M": dict(d=768, layers=12, heads=12), "L": dict(d=1024, layers=16, heads=16)}
EYES = ("enc.", "enc_n.", "spatial_enc.")
BRAIN = ("inp_a", "inp_s", "inp_f", "inp_p", "blocks.", "norm.", "mem.", "mem_out.", "spatial_h.")
WORLD = ("roll", "dec.", "hind", "out.", "guess", "spatial_dec.", "spatial_roll.", "quasimetric.", "search.", "agency.", "subgoal_proposer.")
POLICY = ("pi", "eff.", "prev_s.", "prop_pi.", "sc_pi.", "fast_", "sw.", "hold_b", "spatial_pi.")
CRITIC = ("v_obj.", "v_surv.", "v_pref.", "spatial_v.")
DEPTH = ("where.", "pref.", "pref_n.", "pref_ens.")
DUAL = ("dual.",)
PARTS = {"eyes": EYES, "brain": BRAIN, "world": WORLD, "policy": POLICY, "critic": CRITIC, "depth": DEPTH, "dual": DUAL}
DRAWN, HELD, PLAN_SW = 0.995, 0.005, 0.998


def fields_for(stick_n=STICK, n_buttons=NB, n_sc=NSC):
    na = stick_n + n_buttons
    return {
        "tok": ((*GRID, K), np.int8), "pad": ((1 + n_buttons,), np.uint8), "mu": ((na + 1,), np.float16),
        "m": ((NMEM,), np.float16), "sc": ((n_sc,), np.float16), "ev": ((len(EVENTS),), np.float16),
        "since": ((), np.uint8), "lid": ((), np.int32), "first": ((), np.bool_), "lit": ((), np.bool_),
        "fresh": ((), np.bool_), "cut": ((), np.bool_), "ok": ((), np.bool_), "went": ((), np.float16),
        "rung": ((), np.int8), "top": ((), np.int8), "opt": ((), np.int8),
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


def pure_logp_pad(logits, a, stick_n=STICK):
    na = logits.shape[-1] - 1
    nb = na - stick_n
    s, bits = a[..., 0].long().clamp(0, stick_n - 1), (a[..., 1:1 + nb] > 0).float()
    lp_s = F.log_softmax(logits[..., :stick_n].float(), dim=-1).gather(-1, s.unsqueeze(-1)).squeeze(-1)
    lp_b = -F.binary_cross_entropy_with_logits(logits[..., stick_n:na].float(), bits, reduction="none").sum(-1)
    return lp_s + lp_b


def pure_logp_choice(logits, a, sw, free_sw=None, stick_n=STICK):
    na = logits.shape[-1] - 1
    lp_sw = -F.binary_cross_entropy_with_logits(logits[..., na].float(), sw.float(), reduction="none")
    if free_sw is not None:
        lp_sw = torch.where(free_sw, lp_sw, torch.zeros_like(lp_sw))
    return lp_sw + torch.where(sw, pure_logp_pad(logits, a, stick_n), torch.zeros_like(lp_sw))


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


def pure_kl_logits(ref_logits, cur_logits, free_sw=None, btn_w=1.0, stick_n=STICK):
    kl_s, kl_b, kl_sw, s0 = pure_kl_parts(ref_logits, cur_logits, free_sw, stick_n)
    return kl_sw + s0 * (kl_s + btn_w * kl_b)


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


def logp_probs(pp, a, sw, stick_n=STICK, s_sub=None):
    na = pp.shape[-1] - 1
    s = pp[..., na].float()
    if s_sub is not None:
        s = torch.where(plan_sw(s), s_sub.detach().float(), s)
    return choice_logp(pp[..., :stick_n].float(), pp[..., stick_n:na].float(), s.clamp(1e-6, 1 - 1e-6), a, sw)


def forced(s):
    return ((s - DRAWN).abs() < 1e-3) | ((s - HELD).abs() < 1e-3)


def plan_sw(s):
    return (s - PLAN_SW).abs() < 1e-3


def eff_buttons(bt, nb):
    """Button history features with forced exploration bursts (DRAWN/HELD) masked to zero.

    Ensures `eff` tracks ONLY the agent's own intentional button rhythm (never cloning random
    `EpistemicExplorer` bursts into a self-reinforcing `eff -> pi` button-mash feedback loop).
    """
    btns = (bt["pad"][..., 1:1 + nb] > 0).float()
    mu = bt.get("mu")
    if mu is not None and mu.shape[-1] > nb:
        s = mu[..., -1].float()
        is_f = torch.isfinite(s) & forced(s)
        if "opt" in bt:
            is_f = is_f & (bt["opt"] == 0)
        btns = btns * (~is_f)[..., None].to(btns.dtype)
    return btns


def spo_objective(r, adv, eps=0.2):
    """Simple Policy Optimization (Xie et al. 2024): smooth, symmetric positive+negative trust region.

    `L_spo(r, A) = r * A - (|A| / (2 * eps)) * (r - 1)^2` has stationary point `r* = 1 + sign(A) * eps`,
    zero flat clipping dead-zone, and active suppression on `A < 0`.
    """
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
    p0, b0 = pp[..., :stick_n].float().clamp(min=1e-6), pp[..., stick_n:na].float().clamp(1e-6, 1 - 1e-6)
    p1, b1, s1 = policy(logits, floor, stick_n)
    s_raw = pp[..., na].float()
    s0 = torch.where(forced(s_raw) | plan_sw(s_raw), s1.detach(), s_raw.clamp(1e-6, 1 - 1e-6))
    kp = (p0 * (p0.log() - p1.log())).sum(-1) + (b0 * (b0.log() - b1.log()) + (1 - b0) * ((1 - b0).log() - (1 - b1).log())).sum(-1)
    return s0 * (s0.log() - s1.log()) + (1 - s0) * ((1 - s0).log() - (1 - s1).log()) + s0 * kp


def kl_pp(pp, qq, stick_n=STICK):
    na = pp.shape[-1] - 1
    p0, b0 = pp[..., :stick_n].float().clamp(min=1e-6), pp[..., stick_n:na].float().clamp(1e-6, 1 - 1e-6)
    p1, b1, s1 = qq[..., :stick_n].float().clamp(min=1e-6), qq[..., stick_n:na].float().clamp(1e-6, 1 - 1e-6), qq[..., na].float().clamp(1e-6, 1 - 1e-6)
    s_raw = pp[..., na].float()
    s0 = torch.where(forced(s_raw) | plan_sw(s_raw), s1, s_raw.clamp(1e-6, 1 - 1e-6))
    kp = (p0 * (p0.log() - p1.log())).sum(-1) + (b0 * (b0.log() - b1.log()) + (1 - b0) * ((1 - b0).log() - (1 - b1).log())).sum(-1)
    return s0 * (s0.log() - s1.log()) + (1 - s0) * ((1 - s0).log() - (1 - s1).log()) + s0 * kp


def tilted(pp, w, stick_n=STICK):
    na = pp.shape[-1] - 1
    nb = na - stick_n
    stick = pp[..., :stick_n].float().clamp(min=1e-6) * w[..., :stick_n].exp()
    rest = torch.sigmoid(torch.logit(pp[..., stick_n:].float().clamp(1e-4, 1 - 1e-4)) + w[..., stick_n:])
    s_raw = pp[..., na].float()
    return torch.cat([stick / stick.sum(-1, keepdim=True), rest[..., :nb], torch.where(forced(s_raw) | plan_sw(s_raw), s_raw, rest[..., nb])[..., None]], -1)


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
    def __init__(self, d, h, layers=6, qk_norm=True, legacy_norm=False):
        super().__init__()
        self.h, self.dh, self.use_qk = h, d // h, qk_norm
        self.n1 = nn.LayerNorm(d) if legacy_norm else RMSNorm(d)
        self.n2 = nn.LayerNorm(d) if legacy_norm else RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        if qk_norm:
            self.qn, self.kn = RMSNorm(self.dh), RMSNorm(self.dh)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.register_buffer("redo_ema", torch.zeros(4 * d))
        self.register_buffer("redo_n", torch.zeros((), dtype=torch.long))
        # muP fan-in scaling with depth-scaled residual projections
        nn.init.normal_(self.qkv.weight, std=d ** -0.5)
        nn.init.zeros_(self.qkv.bias)
        res_std = (2.0 * layers * d) ** -0.5
        nn.init.normal_(self.o.weight, std=res_std)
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
        hid = self.mlp[1](self.mlp[0](self.n2(x)))
        if self.training and cache is None:
            with torch.no_grad():
                m = hid.detach().float().abs().mean((0, 1))
                self.redo_ema.copy_(m if self.redo_n == 0 else self.redo_ema.lerp(m, 0.02))
                self.redo_n.add_(1)
        return x + self.mlp[2](hid)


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
        self.register_buffer("redo_ema", torch.zeros(hid))
        self.register_buffer("redo_n", torch.zeros((), dtype=torch.long))
        nn.init.normal_(self.fc1.weight, std=d ** -0.5)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.sc_in.weight)
        nn.init.zeros_(self.sc_in.bias)
        nn.init.normal_(self.fc2.weight, std=0.25 * (hid ** -0.5))
        # Smooth symmetric symlog log-prior over [-20, 20]: exact V=0 at init while preventing
        # Adam from building a rank-1 negative wall in fc2.weight to suppress unused ±485M bins.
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


class ReturnScale(nn.Module):
    def __init__(self, n_streams=len(STREAMS), k_tau=K_TAU, decay=0.01):
        super().__init__()
        self.decay = decay
        self.register_buffer("lo", torch.zeros(n_streams, k_tau))
        self.register_buffer("hi", torch.zeros(n_streams, k_tau))
        self.register_buffer("r_scale", torch.zeros(n_streams))
        self.register_buffer("seen", torch.zeros(n_streams, dtype=torch.bool))

    @torch.no_grad()
    def update(self, idx, ret, rew, mask):
        m = mask.bool()
        if not m.any():
            return
        rw = rew[m].float().abs()
        nz = rw[rw > 1e-12]
        if len(nz) > 0:
            rs = torch.quantile(nz, 0.95)
            if not self.seen[idx]:
                self.r_scale[idx] = rs
                self.seen[idx] = True
            else:
                self.r_scale[idx].lerp_(rs, self.decay)
        if not self.seen[idx]:
            return
        rv = ret[m].float()
        qs = torch.tensor([0.05, 0.95], device=rv.device)
        q = torch.quantile(rv, qs, dim=0)
        if not self.hi[idx].any() and not self.lo[idx].any():
            self.lo[idx].copy_(q[0])
            self.hi[idx].copy_(q[1])
        else:
            self.lo[idx].lerp_(q[0], self.decay)
            self.hi[idx].lerp_(q[1], self.decay)

    def scale(self, idx):
        if not self.seen[idx]:
            return None
        floor = self.r_scale[idx].clamp(min=1e-6)
        return (self.hi[idx] - self.lo[idx]).clamp(min=float(floor))


class PrimalDual(nn.Module):
    ALPHA_S_MIN = 0.08
    ALPHA_B_MIN = 0.12
    ALPHA_SW_MIN = 0.08
    ALPHA_MIN = ALPHA_S_MIN
    ALPHA_REF_MAX = 0.60
    BETA_BTN_MAX = 0.15

    def __init__(self, eps_eta=0.5, eps_kl_s=0.05, eps_kl_b=0.02, eps_kl_sw=0.02, eps_kl_ref=0.05, ent_frac=0.25, eps_btn_prior=0.05, btn_rest=0.30):
        super().__init__()
        self.eps_eta, self.eps_kl_s, self.eps_kl_b, self.eps_kl_sw = eps_eta, eps_kl_s, eps_kl_b, eps_kl_sw
        self.eps_kl_ref, self.ent_frac, self.eps_btn_prior, self.btn_rest = eps_kl_ref, ent_frac, eps_btn_prior, btn_rest
        self.raw_eta = nn.Parameter(torch.tensor(0.5413))
        self.raw_alpha_s = nn.Parameter(torch.tensor(0.49))
        self.raw_alpha_b = nn.Parameter(torch.tensor(0.49))
        self.raw_alpha_sw = nn.Parameter(torch.tensor(0.49))
        self.raw_alpha_ref = nn.Parameter(torch.tensor(0.0))
        self.raw_beta_ent = nn.Parameter(torch.tensor(-4.6))
        self.raw_beta_btn = nn.Parameter(torch.tensor(-3.0))

    @property
    def eta(self):
        return F.softplus(self.raw_eta).clamp(min=1e-3, max=50.0)

    @property
    def alpha_s(self):
        return (self.ALPHA_S_MIN + F.softplus(self.raw_alpha_s)).clamp(min=self.ALPHA_S_MIN, max=50.0)

    @property
    def alpha_b(self):
        return (self.ALPHA_B_MIN + F.softplus(self.raw_alpha_b)).clamp(min=self.ALPHA_B_MIN, max=50.0)

    @property
    def alpha_sw(self):
        return (self.ALPHA_SW_MIN + F.softplus(self.raw_alpha_sw)).clamp(min=self.ALPHA_SW_MIN, max=50.0)

    @property
    def alpha_ref(self):
        return self.ALPHA_REF_MAX * torch.sigmoid(self.raw_alpha_ref)

    @property
    def beta_ent(self):
        return F.softplus(self.raw_beta_ent).clamp(min=0.0, max=2.0)

    @property
    def beta_btn(self):
        return self.BETA_BTN_MAX * torch.sigmoid(self.raw_beta_btn)

    @torch.no_grad()
    def clamp_(self):
        self.raw_eta.clamp_(-6.0, 50.0)
        self.raw_alpha_s.clamp_(-6.0, 50.0)
        self.raw_alpha_b.clamp_(-6.0, 50.0)
        self.raw_alpha_sw.clamp_(-6.0, 50.0)
        self.raw_alpha_ref.clamp_(-6.0, 6.0)
        self.raw_beta_ent.clamp_(-6.0, 4.0)
        self.raw_beta_btn.clamp_(-6.0, 6.0)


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
        # Never shrink unanchored 2D+ parameters toward 0.0 (e.g. resumed/warm-started checkpoints with init_seed=None):
        # snapshot initial theta_0 cleanly for any 2D+ parameter not already provided in init_params.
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
    s = logits[..., :stick_n]
    b = logits[..., stick_n:na]
    t = temp[..., None]
    if stick_scale > 0.0:
        s = s / (1.0 + float(stick_scale) * (t - 1.0))
    if mask is not None:
        m = torch.as_tensor(mask, device=b.device, dtype=torch.bool)
        b_hot = torch.where(m, b / t, b)
    else:
        b_hot = b / t
    return torch.cat([s, b_hot, logits[..., na:]], -1)


def cooled(odds, temp, floor=0.01, mask=None, stick_n=STICK):
    na = odds.shape[-1] - 1
    b = ((odds[..., stick_n:na].float() - floor) / (1 - 2 * floor)).clamp(1e-9, 1 - 1e-9)
    b_cool = (1 - 2 * floor) * torch.sigmoid(torch.logit(b) * temp[..., None]) + floor
    if mask is not None:
        m = torch.as_tensor(mask, device=b.device, dtype=torch.bool)
        b_cool = torch.where(m, b_cool, odds[..., stick_n:na].float())
    return torch.cat([odds[..., :stick_n].float(), b_cool, odds[..., na:].float()], -1)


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
    def __init__(self, path, dev="cpu", goal=None, stick_n=STICK, n_buttons=NB):
        self.dir, self.dev, self.goal = Path(path), torch.device(dev), goal
        self.na = stick_n + n_buttons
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
                    if b.shape != (self.na + 1,):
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
        zero = torch.zeros(n, self.na + 1, device=self.dev, dtype=torch.float32)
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


def reread(net, bt, readable, home=None, reader=None):
    soft, off, sim, paused = reads(net, bt, readable, reader, return_paused=True, return_sim=True)
    return repaid(bt, soft, off, home, paused=paused, sim=sim if reader is not None else None)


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
                 with_where=True, qk_norm=True, legacy_norm=False, logit_cap=LOGIT_CAP, init_seed=None,
                 spatial=False, quasimetric=False, pref_ens=False, search=False, agency=False):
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
                "spatial": bool(spatial), "quasimetric": bool(quasimetric),
                "pref_ens": bool(pref_ens), "search": bool(search), "agency": bool(agency),
            }
            # Phase-2 modular breakthroughs (None when disabled; zero-init residuals preserve step-0 warm-start KL < 0.01)
            self.spatial_enc = None
            self.spatial_dec = None
            self.spatial_h = None
            self.spatial_pi = None
            self.spatial_v = None
            self.spatial_roll = None
            self.quasimetric = None
            self.pref_ens = None
            self.search = None
            self.agency = None
            self.subgoal_proposer = None
            self._last_slots = None
            self._last_coords = None
            self._last_spread = None
            self._last_attn = None
            self._last_unroll_spatial_full = None
            self._search_kw = None
            if spatial:
                from couch.agent.spatial import SpatialPatchDecoder, SpatialReadout, SpatialTokenizer
                self.spatial_enc = SpatialTokenizer(k_in=K, d_out=d, num_slots=16, d_tok=128)
                self.spatial_dec = SpatialPatchDecoder(k_out=K, d_tok=128, d_summary=d)
                self.spatial_h = SpatialReadout(d_query=d, d_tok=128, zero_init=True)
                self.spatial_pi = SpatialReadout(d_query=d, d_tok=128, zero_init=True)
                self.spatial_v = SpatialReadout(d_query=d, d_tok=128, zero_init=True)
                self.spatial_roll = SpatialReadout(d_query=d, d_tok=128, zero_init=True)
            if quasimetric:
                from couch.agent.quasimetric import QuasimetricModule
                self.quasimetric = QuasimetricModule(
                    d_model=d, d_mem=NMEM, stick_n=self.stick_n, n_buttons=self.nb, n_events=len(EVENTS), n_sc=self.n_sc,
                )
            if pref_ens:
                from couch.agent.pref import PrefEnsemble
                self.pref_ens = PrefEnsemble(d=d, n_heads=5, hidden=32)
            if search:
                from couch.agent.search import SearchModule
                self.search = SearchModule(r_dim=ROLL, k_heads=6)
            if agency:
                from couch.agent.agency import AgencyConfig, CausalAgency
                num_slots = int(self.spatial_enc.num_slots) if self.spatial_enc is not None else 16
                d_tok = int(self.spatial_enc.d_tok) if self.spatial_enc is not None else 128
                self.agency = CausalAgency(
                    stick_n=self.stick_n, n_buttons=self.nb, still_cell=self.still_cell,
                    cfg=AgencyConfig(num_slots=num_slots, d_tok=d_tok, k_patch=K), grid_hw=GRID,
                )

            self.enc = nn.Sequential(nn.Conv2d(2 * K, 128, 3, 1, 1), nn.GELU(), nn.Conv2d(128, 256, 3, 2, 1), nn.GELU(), nn.Conv2d(256, 512, 3, 2, 1), nn.GELU(), nn.Flatten(),
                                     nn.Linear(512 * 4 * 5, d))
            self.enc_n = nn.Identity() if legacy_norm else nn.LayerNorm(d)
            self.inp_a, self.inp_s, self.inp_f, self.inp_p = nn.Linear(self.na, d), nn.Linear(self.n_sc, d), nn.Parameter(torch.zeros(d)), nn.Linear(PROP, d)
            self.blocks = nn.ModuleList(Block(d, self.heads, layers=c["layers"], qk_norm=qk_norm, legacy_norm=legacy_norm) for _ in range(c["layers"]))
            self.norm = nn.LayerNorm(d)
            self.register_buffer("slopes", torch.tensor([2.0 ** (-8.0 * (i + 1) / self.heads) for i in range(self.heads)]))
            self.mem, self.mem_out = nn.GRU(d, NMEM, batch_first=True), nn.Linear(NMEM, d)

            # Policy head with RMSNorm + ReDo EMA
            self.pi = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, self.na))
            self.pi_n = nn.Identity() if legacy_norm else RMSNorm(512)
            self.eff = nn.Linear(EFF * self.nb, 512)
            self.prev_s = nn.Linear(self.stick_n, 512)
            self.prop_pi = nn.Linear(PROP, 512)
            self.sc_pi = nn.Linear(4 * self.n_sc, 512)
            self.fast_w, self.fast_b = nn.Parameter(torch.zeros(self.na, d)), nn.Parameter(torch.zeros(self.na))
            self.sw = nn.Linear(512, 1)
            self.hold_b = nn.Parameter(torch.zeros(HK))
            self.register_buffer("redo_pi_ema", torch.zeros(512))
            self.register_buffer("redo_pi_n", torch.zeros((), dtype=torch.long))

            # Decomposed geometric-timescale critics (V_obj, V_surv, V_pref) + DreamerV3 P5-P95 scaling
            self.v_obj = CriticHead(d, 256, self.n_sc, K_TAU, BINS)
            self.v_surv = CriticHead(d, 256, self.n_sc, K_TAU, BINS)
            self.v_pref = CriticHead(d, 256, self.n_sc, K_TAU, BINS)
            self.ret_scale = ReturnScale(len(STREAMS), K_TAU)
            self.dual = PrimalDual()

            self.roll_in, self.roll, self.dec = nn.Linear(d, ROLL), nn.GRUCell(self.na, ROLL), Decoder(ROLL)
            self.roll_n = nn.Identity() if legacy_norm else RMSNorm(ROLL)
            self.roll_gate_s = nn.Linear(ROLL, 256)
            self.roll_gate_a = nn.Linear(self.na, 256)
            self.roll_gate_out = nn.Linear(256, ROLL)
            self.roll_h, self.roll_e, self.roll_r = nn.Linear(ROLL, d), nn.Linear(ROLL, d), nn.Linear(ROLL, len(STREAMS))
            self.hind_hn, self.hind_vn, self.hind_n = RMSNorm(d), RMSNorm(d), RMSNorm(512)
            self.hind = nn.Sequential(nn.Linear(2 * d, 512), nn.GELU(), nn.Linear(512, self.na))
            self.register_buffer("redo_hind_ema", torch.zeros(512))
            self.register_buffer("redo_hind_n", torch.zeros((), dtype=torch.long))
            self.out = nn.Linear(ROLL, len(OUTCOMES))
            self.pref = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 1))
            self.pref_n = RMSNorm(128)
            self.where = Where() if with_where else None
            self.guess = nn.ModuleList(nn.Sequential(nn.Linear(ROLL, 128), RMSNorm(128), nn.GELU(), nn.Linear(128, VIEW)) for _ in range(GUESS))
            self.register_buffer("guess_view", torch.randn(d, VIEW, generator=torch.Generator().manual_seed(7)) / d ** 0.5)
            self.register_buffer("guess_scale", torch.zeros(()))

            # muP fan-in init & zero-init residual/readout heads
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
            nn.init.normal_(self.roll_e.weight, std=(ROLL ** -0.5) * 0.1)
            nn.init.zeros_(self.roll_e.bias)
            nn.init.normal_(self.roll_gate_s.weight, std=ROLL ** -0.5)
            nn.init.zeros_(self.roll_gate_s.bias)
            nn.init.normal_(self.roll_gate_a.weight, std=self.na ** -0.5)
            nn.init.zeros_(self.roll_gate_a.bias)
            for m in (self.mem_out, self.eff, self.prev_s, self.inp_p, self.prop_pi, self.sc_pi,
                      self.roll_gate_out, self.roll_r, self.hind[2], self.out, self.pref[2]):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        finally:
            if rng_state is not None:
                torch.random.set_rng_state(rng_state)

    def encode_with_spatial(self, x, prev=None, first=None):
        """Encode `[B, T, H, W, K]` once per tick, returning `(e [B, T, d], spatial=(tokens, coords) | None)`.

        When `spatial_enc` + zero-init `spatial_h` are attached, preserves `self.enc` as the warm-start base
        (`KL < 0.01` at step 0) and adds the zero-init `SpatialReadout` residual from a SINGLE `SpatialTokenizer` pass.
        """
        if self.spatial_enc is not None and self.spatial_h is None:
            res = self.spatial_enc(x, prev=prev, first=first)
            if hasattr(res, "summary"):
                toks = getattr(res, "tokens", getattr(res, "slots", None))
                crds = getattr(res, "coords", None)
                self._last_slots, self._last_coords = toks, crds
                self._last_spread, self._last_attn = getattr(res, "spread", None), getattr(res, "attn", None)
                return res.summary, (None if toks is None else (toks, crds))
            if isinstance(res, tuple):
                self._last_slots, self._last_coords = res[1], None
                self._last_spread, self._last_attn = None, None
                return res[0], (res[1], None)
            self._last_spread, self._last_attn = None, None
            return res, None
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
        e_base = self.enc_n(self.enc(z).view(B, T, -1))
        if self.spatial_enc is None:
            self._last_spread, self._last_attn = None, None
            return e_base, None
        sp = self.spatial_enc(x, prev=prev, first=first)
        self._last_slots, self._last_coords = sp.tokens, sp.coords
        self._last_spread, self._last_attn = getattr(sp, "spread", None), getattr(sp, "attn", None)
        e = e_base + self.spatial_h(e_base, sp.tokens, sp.coords).to(e_base.dtype)
        return e, (sp.tokens, sp.coords)

    def encode(self, x, prev=None, first=None):
        return self.encode_with_spatial(x, prev=prev, first=first)[0]

    def embed(self, a, sc, f, e, prop=None, attempt_ctx=None):
        sc_in = sc.float() if self.legacy_norm else symlog(sc.float())
        z = e + self.inp_a(pad32(a, self.stick_n, self.nb)) + self.inp_s(sc_in) + f.float().unsqueeze(-1) * self.inp_f
        if prop is not None:
            z = z + self.inp_p(prop.to(z.dtype))
        if attempt_ctx is not None:
            z = z + attempt_ctx.to(z.dtype)
        return z

    def bias(self, T, dev, dtype, born=None):
        i = torch.arange(T, device=dev)
        dist = (i[:, None] - i[None, :]).float()
        b = (-self.slopes[:, None, None] * dist).masked_fill((dist < 0) | (dist >= self.ctx), float("-inf"))
        if born is not None:
            b = b[None].masked_fill(i[None, None, None, :] < born[:, None, :, None], float("-inf"))
        return b.to(dtype)

    def forward(self, a, sc, f, e, prop=None, attempt_ctx=None):
        z = self.embed(a, sc, f, e, prop, attempt_ctx=attempt_ctx)
        born = torch.where(f, torch.arange(f.shape[1], device=f.device), 0).cummax(1).values if f.any() else None
        bias = self.bias(z.shape[1], z.device, z.dtype, born)
        for blk in self.blocks:
            z = blk(z, bias)
        return self.norm(z)

    def value_all(self, h, sc=None, return_hid=False, spatial=None):
        if spatial is not None and self.spatial_v is not None and spatial[0] is not None:
            h = h + self.spatial_v(h, spatial[0], spatial[1]).to(h.dtype)
        heads = (("obj", self.v_obj), ("surv", self.v_surv), ("pref", self.v_pref))
        if not return_hid:
            return {k: m(h, sc) for k, m in heads}
        vlg, hids = {}, {}
        for k, m in heads:
            vlg[k], hids[k] = m(h, sc, return_hid=True)
        return vlg, hids

    def value(self, h, sc=None, spatial=None):
        # Summary critic logits (middle 25.6s horizon of pref stream)
        if spatial is not None and self.spatial_v is not None and spatial[0] is not None:
            h = h + self.spatial_v(h, spatial[0], spatial[1]).to(h.dtype)
        return self.v_pref(h, sc)[..., 3, :]

    def value_scalar(self, h, th, sc=None, spatial=None):
        va = self.value_all(h, sc, spatial=spatial)
        hw = torch.tensor(HORIZON_W, device=h.device, dtype=torch.float32)
        return sum((th.mean(va[k]).mean(-1) if k == "surv" else (th.mean(va[k]) * hw).sum(-1)) for k in STREAMS)

    def pref_score(self, h):
        if self.pref_ens is not None:
            out = self.pref_ens(h)
            return out if isinstance(out, tuple) else (out.squeeze(-1), torch.zeros_like(out.squeeze(-1)))
        y = self.pref[1](self.pref_n(self.pref[0](h)))
        s = self.pref[2](y).squeeze(-1)
        return s, torch.zeros_like(s)

    def hindsight(self, h_row, v_later):
        h_in = 0.2 * h_row + 0.8 * h_row.detach()
        x = torch.cat([self.hind_hn(h_in), self.hind_vn(v_later.detach())], -1)
        y = self.hind[1](self.hind_n(self.hind[0](x)))
        if self.training:
            with torch.no_grad():
                m = y.detach().float().abs().reshape(-1, y.shape[-1]).mean(0)
                self.redo_hind_ema.copy_(m if self.redo_hind_n == 0 else self.redo_hind_ema.lerp(m, 0.02))
                self.redo_hind_n.add_(1)
        return softcap(self.hind[2](y).float(), self.logit_cap)

    def act(self, h, e, since=None, prev_stick=None, prop=None, sc=None, goal=None, spatial=None, return_hid=False, goal_scale=1.0, cap=True):
        h_raw = h
        if spatial is not None and self.spatial_pi is not None and spatial[0] is not None:
            h = h + self.spatial_pi(h, spatial[0], spatial[1]).to(h.dtype)
        pre = self.pi[0](h) + self.eff(e.to(h.dtype))
        if prev_stick is not None:
            pre = pre + self.prev_s(F.one_hot(prev_stick.long().clamp(0, self.stick_n - 1), self.stick_n).to(h.dtype))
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
        if self.quasimetric is not None and goal is not None and float(goal_scale) > 0.0:
            if hasattr(self.quasimetric, "goal_logits"):
                u_s = self.quasimetric.encode(h_raw)
                gp = self.quasimetric.goal_logits(h_raw, u_s, goal, base_logits=lg, tilt_scale=float(goal_scale))
                lg = torch.cat([gp["stick_logits"], gp["btn_logits"], lg[..., -1:]], -1)
            elif hasattr(self.quasimetric, "policy_bias"):
                lg = lg + float(goal_scale) * self.quasimetric.policy_bias(h_raw, goal)
        if cap:
            lg = cap_logits(lg, self.stick_n, self.logit_cap)
        return (lg, y) if return_hid else lg

    def roll_init(self, h, spatial=None):
        if spatial is not None and self.spatial_roll is not None and spatial[0] is not None:
            h = h + self.spatial_roll(h, spatial[0], spatial[1]).to(h.dtype)
        return self.roll_n(torch.tanh(self.roll_in(h)))

    def roll_step(self, s, a_onehot):
        a = a_onehot.to(s.dtype)
        y = self.roll(a, s)
        if getattr(self, "roll_gate_out", None) is not None:
            y = y + self.roll_gate_out(F.silu(self.roll_gate_s(s) * self.roll_gate_a(a)))
        return self.roll_n(y)

    def roll_readout(self, s, th, sc=None):
        h_p = self.roll_h(s).float()
        rew = symexp(self.roll_r(s).float())
        out_p = torch.sigmoid(self.out(s).float())
        v_all = {k: th.mean(v) for k, v in self.value_all(h_p, sc).items()}
        g = guessed(self, s.float())
        ep_std = g.std(dim=-2).mean(-1)
        return {"h": h_p, "rew": rew, "out": out_p, "v": v_all, "guess": g, "ep_std": ep_std}

    @torch.no_grad()
    def propose_goal(self, h, sc=None, deterministic=False, *, external_goal=None, has_external=None, frozen=None):
        """Query internal frozen SubgoalProposer hook (Breakthrough B, H7-clean) when attached.
        Always unwraps dict/tuple outputs and strictly returns `torch.Tensor | None`."""
        def _unwrap(out):
            if out is None:
                return None
            if isinstance(out, dict):
                for k in ("z_g", "goal", "goal_emb"):
                    if k in out and torch.is_tensor(out[k]):
                        return out[k]
                return None
            if isinstance(out, (tuple, list)):
                return _unwrap(out[0]) if out else None
            return out if torch.is_tensor(out) else None

        is_frozen = bool(deterministic if frozen is None else frozen)
        qm = self.quasimetric
        # 1. Prefer QuasimetricModule.resolve_goal (enforces H7, passes u_now, returns (z_g, ...))
        if (qm is not None and hasattr(qm, "resolve_goal")
                and (self.subgoal_proposer is None or self.subgoal_proposer is getattr(qm, "subgoal_proposer", None))):
            out = qm.resolve_goal(
                h, sc, external_goal=external_goal, has_external=has_external,
                frozen=is_frozen, sample=not deterministic,
            )
            return _unwrap(out)
        # 2. Standalone subgoal_proposer (either on Net or on QuasimetricModule)
        prop_mod = self.subgoal_proposer if self.subgoal_proposer is not None else (getattr(qm, "subgoal_proposer", None) if qm is not None else None)
        if prop_mod is not None:
            import inspect
            u_now = qm.encode(h) if (qm is not None and hasattr(qm, "encode")) else None
            fn = prop_mod.propose if hasattr(prop_mod, "propose") else prop_mod.forward
            pnames = set(inspect.signature(fn).parameters.keys())
            kw = {}
            if "sc" in pnames:
                kw["sc"] = sc
            if "u_now" in pnames and u_now is not None:
                kw["u_now"] = u_now
            if "sample" in pnames:
                kw["sample"] = not deterministic
            elif "deterministic" in pnames:
                kw["deterministic"] = deterministic
            return _unwrap(fn(h, **kw) if hasattr(prop_mod, "propose") else prop_mod(h, **kw))
        # 3. QuasimetricModule.propose_subgoal fallback
        if qm is not None and hasattr(qm, "propose_subgoal"):
            import inspect
            pnames = set(inspect.signature(qm.propose_subgoal).parameters.keys())
            kw = {}
            if "sc" in pnames:
                kw["sc"] = sc
            if "sample" in pnames:
                kw["sample"] = not deterministic
            elif "deterministic" in pnames:
                kw["deterministic"] = deterministic
            return _unwrap(qm.propose_subgoal(h, **kw))
        return None

    @torch.no_grad()
    def plan(self, h, lg, th, blk_streak=None, w_v=0.6, w_haz=8.0, w_ep=0.5, btn_plan=True, sc=None,
             spatial=None, action_mask=None, plan_scale=1.0, enable_cg=False, held_stick=None,
             goal=None, goal_weight=None, agency_info=None, head_idx=None, gumbel_scale=None, gen=None):
        h_r = h + self.spatial_roll(h, spatial[0], spatial[1]).to(h.dtype) if (spatial is not None and self.spatial_roll is not None and spatial[0] is not None) else h
        if self.search is not None:
            if hasattr(self.search, "get_planner"):
                extra = {}
                if (goal is not None or goal_weight is not None or agency_info is not None
                        or head_idx is not None or gumbel_scale is not None or gen is not None):
                    if self._search_kw is None or self._search_kw[0] != id(self.search):
                        import inspect
                        sig = inspect.signature(self.search.forward)
                        has_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                        self._search_kw = (id(self.search), set(sig.parameters.keys()), has_var)
                    _, pnames, has_var = self._search_kw
                    if goal is not None:
                        if "goal" in pnames:
                            extra["goal"] = goal
                        elif "goal_emb" in pnames or has_var:
                            extra["goal_emb"] = goal
                    if goal_weight is not None and (has_var or "goal_weight" in pnames):
                        extra["goal_weight"] = goal_weight
                    if head_idx is not None and (has_var or "head_idx" in pnames):
                        extra["head_idx"] = head_idx
                    if gumbel_scale is not None and (has_var or "gumbel_scale" in pnames):
                        extra["gumbel_scale"] = gumbel_scale
                    if gen is not None and (has_var or "gen" in pnames):
                        extra["gen"] = gen
                    if agency_info is not None:
                        if "agency_info" in pnames:
                            extra["agency_info"] = agency_info
                        else:
                            extracted = False
                            for k_a in ("blocked_dir", "obstacle_score"):
                                if has_var or k_a in pnames:
                                    val = agency_info.get(k_a) if isinstance(agency_info, dict) else getattr(agency_info, k_a, None)
                                    if val is not None:
                                        extra[k_a] = val
                                        extracted = True
                            if "goal_weight" not in extra and (has_var or "goal_weight" in pnames):
                                gw = agency_info.get("goal_weight") if isinstance(agency_info, dict) else getattr(agency_info, "goal_weight", None)
                                if gw is not None:
                                    extra["goal_weight"] = gw
                            if has_var and not extracted:
                                extra["agency_info"] = agency_info
                lg_p, info = self.search(self, h_r, lg, th, blk_streak=blk_streak, sc=sc,
                                         action_mask=action_mask, plan_scale=plan_scale, enable_cg=enable_cg,
                                         held_stick=held_stick, **extra)
                if self.logit_cap and self.logit_cap > 0:
                    zs = (lg_p[..., :self.stick_n] - lg_p[..., :self.stick_n].mean(-1, keepdim=True)).clamp(-self.logit_cap, self.logit_cap)
                    rest = lg_p[..., self.stick_n:].clamp(-self.logit_cap, self.logit_cap)
                    lg_p = torch.cat([zs, rest], -1)
                return lg_p, info
            return self.search(self, h_r, lg, th, blk_streak=blk_streak, sc=sc)
        N, dev = h_r.shape[0], h_r.device
        s0 = self.roll_init(h_r.float())
        s = s0[:, None].expand(N, self.stick_n, -1).reshape(N * self.stick_n, -1)
        pads = torch.zeros(self.stick_n, 1 + self.nb, dtype=torch.uint8, device=dev)
        pads[:, 0] = torch.arange(self.stick_n, device=dev, dtype=torch.uint8)
        a = pad32(pads, self.stick_n, self.nb).to(s.dtype)[None].expand(N, self.stick_n, -1).reshape(N * self.stick_n, -1)
        r_acc = torch.zeros(N * self.stick_n, device=dev, dtype=torch.float32)
        s8, disc = s, 1.0
        for step_k in range(1, 17):
            s = self.roll_step(s, a)
            r_acc = r_acc + disc * symexp(self.roll_r(s).float()).sum(-1).clamp(-5.0, 10.0)
            disc *= GAMMAS[3]
            if step_k == 8:
                s8 = s
        s16 = s
        out8 = torch.sigmoid(self.out(s8).float().view(N, self.stick_n, -1))
        out16 = torch.sigmoid(self.out(s16).float().view(N, self.stick_n, -1))
        haz = 0.5 * (out8[..., OUTCOMES.index("hurt")] + out16[..., OUTCOMES.index("hurt")]) + 2.0 * out16[..., OUTCOMES.index("death")]
        sc_exp = None if sc is None else sc[:, None].expand(N, self.stick_n, -1).reshape(N * self.stick_n, -1)
        v16 = self.value_scalar(self.roll_h(s16).float(), th, sc_exp).view(N, self.stick_n)
        ep16 = guessed(self, s16.float()).std(dim=-2).mean(-1).view(N, self.stick_n)
        q16 = r_acc.view(N, self.stick_n) + disc * v16 - w_ep * ep16
        p0 = lg[:, :self.stick_n].float().softmax(-1)
        v_adv = (q16 - (p0 * q16).sum(1, keepdim=True)).clamp(-2.0, 2.0)
        haz_pi = (p0 * haz).sum(1, keepdim=True)
        haz_gate = ((haz_pi - 0.06) / 0.08).clamp(0.0, 1.0)
        haz_adv = -(haz - haz_pi) * haz_gate
        lg_plan = lg.float().clone()
        lg_plan[:, :self.stick_n] = lg_plan[:, :self.stick_n] + w_v * v_adv + w_haz * haz_adv
        if btn_plan:
            best_s = lg_plan[:, :self.stick_n].argmax(1)
            bp = torch.zeros(N, 1 + self.nb, 1 + self.nb, dtype=torch.uint8, device=dev)
            bp[..., 0] = best_s[:, None].to(torch.uint8)
            for bi_i in range(self.nb):
                bp[:, 1 + bi_i, 1 + bi_i] = 1
            sb = s0[:, None].expand(N, 1 + self.nb, -1).reshape(N * (1 + self.nb), -1)
            ab = pad32(bp, self.stick_n, self.nb).to(sb.dtype).reshape(N * (1 + self.nb), -1)
            rb_acc, db = torch.zeros(N * (1 + self.nb), device=dev, dtype=torch.float32), 1.0
            for _ in range(8):
                sb = self.roll_step(sb, ab)
                rb_acc = rb_acc + db * symexp(self.roll_r(sb).float()).sum(-1).clamp(-5.0, 10.0)
                db *= GAMMAS[3]
            sc_b = None if sc is None else sc[:, None].expand(N, 1 + self.nb, -1).reshape(N * (1 + self.nb), -1)
            vb = self.value_scalar(self.roll_h(sb).float(), th, sc_b).view(N, 1 + self.nb)
            epb = guessed(self, sb.float()).std(dim=-2).mean(-1).view(N, 1 + self.nb)
            ob = torch.sigmoid(self.out(sb).float().view(N, 1 + self.nb, -1))
            hzb = ob[..., OUTCOMES.index("hurt")] + 2.0 * ob[..., OUTCOMES.index("death")]
            qb = rb_acc.view(N, 1 + self.nb) + db * vb - w_ep * epb - 0.5 * w_haz * hzb
            b_adv = qb[:, 1:] - qb[:, :1]
            b_lean = torch.where(b_adv.abs() > 0.08, (0.4 * b_adv).clamp(-1.5, 1.5), torch.zeros_like(b_adv))
            lg_plan[:, self.stick_n:self.na] = lg_plan[:, self.stick_n:self.na] + b_lean
        lg_plan = cap_logits(lg_plan, self.stick_n, self.logit_cap)
        p1 = lg_plan[:, :self.stick_n].softmax(-1)
        kl_shift = (p1 * (lg_plan[:, :self.stick_n].log_softmax(-1) - lg[:, :self.stick_n].float().log_softmax(-1))).sum(-1)
        return lg_plan, {"kl_shift": kl_shift, "haz_pi": haz_pi.squeeze(1), "ep_pi": (p0 * ep16).sum(1)}

    @torch.no_grad()
    def recycle_dormant(self, opt=None, tau=0.025, min_steps=20):
        def _zero_opt(param, idx, dim):
            if opt is None or param not in opt.state:
                return
            st = opt.state[param]
            for k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if k in st and torch.is_tensor(st[k]) and st[k].ndim > dim:
                    st[k].index_fill_(dim, idx, 0.0)

        def _recycle_pair(ema, count, in_mods, out_mods, norm_mod=None, fan_in=None):
            if int(count) < min_steps:
                return 0, 0.0
            mean_a = float(ema.mean().clamp(min=1e-8))
            dorm = ema < tau * mean_a
            frac = float(dorm.float().mean())
            idx = torch.nonzero(dorm, as_tuple=True)[0]
            if len(idx) == 0:
                return 0, frac
            base_std = (fan_in or in_mods[0].weight.shape[1]) ** -0.5
            w0 = in_mods[0].weight
            active = torch.nonzero(~dorm, as_tuple=True)[0]
            use_pair = len(active) > 0 and w0.ndim == 2
            if use_pair:
                med_norm = float(w0[active].detach().float().norm(dim=1).median().clamp(min=1e-4))
                std = max(base_std, med_norm * (w0.shape[1] ** -0.5))
                a1 = active[torch.randint(len(active), (len(idx),), device=w0.device)]
                a2 = active[torch.randint(len(active), (len(idx),), device=w0.device)]
            else:
                std = base_std
            for k_i, m in enumerate(in_mods):
                if k_i == 0:
                    if use_pair:
                        noise = torch.randn((len(idx), *m.weight.shape[1:]), device=m.weight.device, dtype=m.weight.dtype) * (0.25 * std)
                        m.weight[idx] = 0.5 * (m.weight[a1] + m.weight[a2]) + noise
                    else:
                        m.weight[idx] = torch.randn((len(idx), *m.weight.shape[1:]), device=m.weight.device, dtype=m.weight.dtype) * std
                else:
                    m.weight[idx] = 0.0
                _zero_opt(m.weight, idx, 0)
                if m.bias is not None:
                    if k_i == 0 and use_pair:
                        m.bias[idx] = 0.5 * (m.bias[a1] + m.bias[a2])
                    else:
                        m.bias[idx] = 0.0
                    _zero_opt(m.bias, idx, 0)
            if norm_mod is not None and hasattr(norm_mod, "weight"):
                norm_mod.weight[idx] = 1.0
                _zero_opt(norm_mod.weight, idx, 0)
            for m in out_mods:
                m.weight[:, idx] = 0.0
                _zero_opt(m.weight, idx, 1)
            ema[idx] = mean_a
            return int(len(idx)), frac

        stats = {}
        n_pi, f_pi = _recycle_pair(self.redo_pi_ema, self.redo_pi_n, [self.pi[0], self.eff, self.prev_s, self.prop_pi, self.sc_pi],
                                   [self.pi[2], self.sw], norm_mod=self.pi_n, fan_in=self.d)
        stats["redo_pi"], stats["dorm_pi"] = n_pi, f_pi
        tot_v, f_vs = 0, []
        for k, head in (("obj", self.v_obj), ("surv", self.v_surv), ("pref", self.v_pref)):
            nv, fv = _recycle_pair(head.redo_ema, head.redo_n, [head.fc1, head.sc_in], [head.fc2], norm_mod=head.norm, fan_in=self.d)
            tot_v += nv
            f_vs.append(fv)
            stats[f"dorm_v_{k}"] = fv
        stats["redo_v"], stats["dorm_v"] = tot_v, float(np.mean(f_vs))
        tot_mlp, f_mlps = 0, []
        for blk in self.blocks:
            nm, fm = _recycle_pair(blk.redo_ema, blk.redo_n, [blk.mlp[0]], [blk.mlp[2]], fan_in=self.d)
            tot_mlp += nm
            f_mlps.append(fm)
        stats["redo_mlp"], stats["dorm_mlp"] = tot_mlp, float(np.mean(f_mlps)) if f_mlps else 0.0
        n_h, f_h = _recycle_pair(self.redo_hind_ema, self.redo_hind_n, [self.hind[0]], [self.hind[2]], norm_mod=self.hind_n, fan_in=2 * self.d)
        stats["redo_hind"], stats["dorm_hind"] = n_h, f_h
        stats["redo_total"] = n_pi + tot_v + tot_mlp + n_h
        return stats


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


def load_net(path, dev, force_v6=False, spatial=None, quasimetric=None, pref_ens=None, search=None, agency=None):
    s = torch.load(path, map_location="cpu", weights_only=False)
    cfg = s["cfg"]
    ver = cfg.get("one", 0)
    state = s["net"] if ver in (2, 6, 7) else adopt(s["net"], cfg)
    stick_n = int(cfg.get("stick_n", STICK))
    n_buttons = int(cfg.get("n_buttons", NB))
    n_sc = int(cfg.get("n_sc", NSC))
    is_legacy = (ver < 6) and not force_v6
    use_spatial = bool(cfg.get("spatial", False)) if spatial is None else bool(spatial)
    use_quasimetric = bool(cfg.get("quasimetric", False)) if quasimetric is None else bool(quasimetric)
    use_pref_ens = bool(cfg.get("pref_ens", False)) if pref_ens is None else bool(pref_ens)
    use_search = bool(cfg.get("search", False)) if search is None else bool(search)
    use_agency = bool(cfg.get("agency", False)) if agency is None else bool(agency)
    state, widened = widen(state, stick_n, n_buttons)
    # Adapt old out.weight (7 or 8 outputs) -> len(OUTCOMES)=4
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
        spatial=use_spatial,
        quasimetric=use_quasimetric,
        pref_ens=use_pref_ens,
        search=use_search,
        agency=use_agency,
    )
    target_sd = net.state_dict()
    skip_hind = "hind_hn.weight" not in state
    skip_pref = "pref_n.weight" not in state
    filtered, dropped = {}, []
    for k, v in state.items():
        if skip_hind and k.startswith("hind."):
            dropped.append(k)
            continue
        if skip_pref and k.startswith("pref."):
            dropped.append(k)
            continue
        if k in target_sd and target_sd[k].shape == v.shape:
            filtered[k] = v
        else:
            dropped.append(k)
    fresh = (
        sorted(k for k in target_sd if k not in filtered)
        + ["out (trimmed to 4 outcomes)"] * out_trimmed
        + ["the stick's 16 finer directions (from their neighbours)"] * widened
        + ["spatial motion channels zero-padded in enc.0"] * enc_wide
        + [f"place reader widened to {PLACES} places"] * where_wide
    )
    must_have = ("enc.", "inp_a.", "inp_s.", "blocks.", "norm.", "mem.", "pi.")
    opt_new = ("prev_s.", "inp_p.", "prop_pi.", "sc_pi.", "pi_n.", "enc_n.", "qn.", "kn.", "redo_")
    if any(k.startswith(must_have) and not any(k.startswith(o) or f".{o}" in k for o in opt_new) for k in fresh):
        raise SystemExit(f"{path} does not hold the eyes, brain and policy of One: missing {fresh}")
    net.load_state_dict(filtered, strict=False)
    if (net.quasimetric is not None and hasattr(net.quasimetric, "subgoal_proposer")
            and "quasimetric.subgoal_proposer.out_scale" in fresh):
        net.quasimetric.subgoal_proposer.sync_scale_from(net.quasimetric.reach)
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
    if T > 15:
        p15 = F.pad((xf[:, 15:] - xf[:, :-15]).abs().mean(-1).flatten(2).topk(8, dim=-1).values.mean(-1) / 32.0, (15, 0))
    else:
        p15 = torch.zeros(B, T, device=dev)
    p15 = torch.where(age >= 15, p15, torch.zeros_like(p15))
    pushing = (~rst) & (a[..., 0].long() != still_cell)
    last_stop = torch.where(~pushing, idx, torch.full_like(idx, -1)).cummax(1).values
    push_run = (idx - last_stop).clamp(min=0)
    blk_now = (age >= 15) & (push_run >= 15) & (cd[1] < 0.07) & (cd[0] < 0.06) & (p15 < 0.62)
    last_ok = torch.where(~blk_now, idx, torch.full_like(idx, -1)).cummax(1).values
    blk_streak = (idx - last_ok).clamp(min=0)
    return torch.stack([d[0], d[1], d[2], cd[0], cd[1], (blk_streak.float() / 20.0).clamp(0.0, 2.0)], -1)


class Cache:
    def __init__(self, net, n, dev, dtype=torch.bfloat16):
        L, dh = len(net.blocks), net.d // net.heads
        self.stick_n, self.nb, self.still_cell = net.stick_n, net.nb, net.still_cell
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
        self.last_spatial = None
        self.last_spatial_full = None
        self.has_prev = torch.zeros(n, device=dev, dtype=torch.bool)
        self.att_mem = torch.zeros(n, NMEM, device=dev, dtype=torch.float32)
        if getattr(net, "quasimetric", None) is not None and hasattr(net.quasimetric, "attempt_mem"):
            from couch.agent.quasimetric import AttemptState
            self.att_state = AttemptState.zeros(n, len(EVENTS), device=dev)
        else:
            self.att_state = None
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
def step(net, cache, x, a, sc, f, attempt_ctx=None, ev_prev=None, died=None, goal=None):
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
    e, sp = net.encode_with_spatial(x[:, None], prev=prev_tok[:, None], first=rst[:, None])
    if sp is not None:
        cache.last_spatial = (sp[0][:, 0], None if sp[1] is None else sp[1][:, 0])
        spr = None if getattr(net, "_last_spread", None) is None else net._last_spread[:, 0]
        att = None if getattr(net, "_last_attn", None) is None else net._last_attn[:, 0]
        cache.last_spatial_full = (sp[0][:, 0], None if sp[1] is None else sp[1][:, 0], spr, att)
    else:
        cache.last_spatial = None
        cache.last_spatial_full = None
    cache.tok_ring[rslot].copy_(x)
    cache.emb_ring[rslot].copy_(emb)
    cache.age.copy_(age)
    cache.push_run.copy_(push_run)
    cache.blk_streak.copy_(blk_streak)
    cache.last_prop.copy_(prop)
    cache.has_prev[:] = True
    has_qm = net.quasimetric is not None and hasattr(net.quasimetric, "attempt_ctx") and hasattr(net.quasimetric, "attempt_mem")
    if has_qm:
        if cache.att_state is None:
            from couch.agent.quasimetric import AttemptState
            cache.att_state = AttemptState.zeros(x.shape[0], len(EVENTS), device=x.device)
        ev_t = torch.zeros(x.shape[0], len(EVENTS), device=x.device, dtype=torch.float32) if ev_prev is None else ev_prev.to(device=x.device, dtype=torch.float32)
        died_t = torch.zeros(x.shape[0], device=x.device, dtype=torch.bool) if died is None else died.to(device=x.device, dtype=torch.bool)
        if attempt_ctx is None:
            f_b = f.bool()
            d_b = died_t & ~f_b
            att_idx_now = torch.where(f_b, torch.zeros_like(cache.att_state.attempt_idx), cache.att_state.attempt_idx + d_b.long())
            attempt_ctx = net.quasimetric.attempt_ctx(ev_t, died_t, None, a, g_emb=goal, attempt_idx=att_idx_now, first=f_b)
    z = net.embed(a[:, None], sc[:, None], f[:, None], e, prop[:, None], attempt_ctx=None if attempt_ctx is None else attempt_ctx[:, None])
    slot = cache.t % net.ctx
    cache.tick[slot] = cache.t
    cache.born[f] = cache.t
    bias = cache.bias(net, z.dtype)
    for l, blk in enumerate(net.blocks):
        z = blk(z, bias, (cache.k[l], cache.v[l], slot))
    cache.t += 1
    y = net.norm(z)[:, 0]
    if has_qm:
        y, att_m_next, next_st = net.quasimetric.attempt_mem.step(y, cache.att_mem, f, died_t, ev_t, state=cache.att_state)
        cache.att_mem.copy_(att_m_next)
        cache.att_state = next_st
    return y


def unroll(net, bt, warm=0, views=False, return_prop=False, return_spatial=False, attempt_ctx=None):
    x = bt["tok"][:, 1:]
    first = bt["first"][:, 1:]
    prop = prop_seq(x, bt["pad"][:, :-1], first, still_cell=net.still_cell)
    if warm > 1:
        with torch.no_grad():
            before, sp0 = net.encode_with_spatial(x[:, :warm - 1], first=first[:, :warm - 1])
            spr0 = None if getattr(net, "_last_spread", None) is None else net._last_spread.detach()
            att0 = None if getattr(net, "_last_attn", None) is None else net._last_attn.detach()
        after, sp1 = net.encode_with_spatial(x[:, warm - 1:], prev=x[:, warm - 2:-1], first=first[:, warm - 1:])
        spr1 = None if getattr(net, "_last_spread", None) is None else net._last_spread.detach()
        att1 = None if getattr(net, "_last_attn", None) is None else net._last_attn.detach()
        e = torch.cat([before, after], 1)
        if sp0 is not None and sp1 is not None:
            sp = (torch.cat([sp0[0], sp1[0]], 1), None if sp0[1] is None else torch.cat([sp0[1], sp1[1]], 1))
            spr_cat = torch.cat([spr0, spr1], 1) if (spr0 is not None and spr1 is not None) else None
            att_cat = torch.cat([att0, att1], 1) if (att0 is not None and att1 is not None) else None
        else:
            sp, spr_cat, att_cat = None, None, None
    else:
        e, sp = net.encode_with_spatial(x, first=first)
        spr_cat = None if getattr(net, "_last_spread", None) is None else net._last_spread.detach()
        att_cat = None if getattr(net, "_last_attn", None) is None else net._last_attn.detach()
    has_qm = net.quasimetric is not None and hasattr(net.quasimetric, "attempt_ctx") and hasattr(net.quasimetric, "attempt_mem")
    ev_prev = died = None
    if has_qm:
        B, T_seq = first.shape
        ev_prev = bt["ev"][:, :-1].float() if "ev" in bt else torch.zeros(B, T_seq, len(EVENTS), device=e.device, dtype=torch.float32)
        if "lid" in bt:
            died = (bt["lid"][:, 1:] != bt["lid"][:, :-1]) & (bt["lid"][:, :-1] >= 0) & ~first
        else:
            died = torch.zeros_like(first)
        if attempt_ctx is None:
            d_eff = (died & ~first).long()
            c_d = d_eff.cumsum(1)
            rst_base = torch.where(first, c_d, torch.zeros_like(c_d)).cummax(1).values
            att_idx = c_d - rst_base
            attempt_ctx = net.quasimetric.attempt_ctx(ev_prev, died, None, bt["pad"][:, :-1], attempt_idx=att_idx, first=first)
    y = net(bt["pad"][:, :-1], bt["sc"][:, 1:], first, e, prop, attempt_ctx=attempt_ctx)
    if has_qm:
        att_m0 = torch.zeros(y.shape[0], NMEM, device=y.device, dtype=torch.float32)
        y, _, _ = net.quasimetric.attempt_mem.unroll(y, att_m0, first, died, ev_prev)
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
    sp_pad = (F.pad(sp[0], (0, 0, 0, 0, 1, 0)), None if sp[1] is None else F.pad(sp[1], (0, 0, 0, 0, 1, 0))) if sp is not None else None
    if sp_pad is not None:
        net._last_unroll_spatial_full = (
            sp_pad[0].detach(),
            None if sp_pad[1] is None else sp_pad[1].detach(),
            None if spr_cat is None else F.pad(spr_cat, (0, 0, 0, 0, 1, 0)),
            None if att_cat is None else F.pad(att_cat, (0, 0, 0, 0, 1, 0)),
        )
    else:
        net._last_unroll_spatial_full = None
    ret = [h]
    if views:
        ret.append(F.pad(e, (0, 0, 1, 0)))
    if return_prop:
        ret.append(prop_pad)
    if return_spatial:
        ret.append(sp_pad)
    return ret[0] if len(ret) == 1 else tuple(ret)


def forecast(net, h, pads, spatial=None):
    start = s = net.roll_init(h, spatial=spatial)
    out = []
    for i in range(pads.shape[1]):
        s = net.roll_step(s, pad32(pads[:, i], net.stick_n, net.nb))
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


def forecast_loss(net, h, bt, P, anchors=48, gen=None, shuffle=False, views=None, paused=None, prop=None,
                  r_streams=None, v_scalar=None, spatial=None, return_wm_std=False):
    B, L = bt["lit"].shape
    T, dev, H = L - P - 1, h.device, max(HORIZONS)
    n_anc = min(anchors, T)
    n_btn = n_anc // 2 if net.nb > 0 else 0
    rows_list = []
    p_win = bt["pad"][:, P:P + T]
    if n_btn > 0 and T > 1:
        b_now = p_win[..., 1:1 + net.nb] > 0
        b_prv = bt["pad"][:, max(0, P - 1):P + T - 1, 1:1 + net.nb] > 0
        b_act = (b_now != b_prv).any(-1) | b_now.any(-1)
    else:
        b_act = None
    for bi_r in range(B):
        perm_u = torch.randperm(T, device=dev, generator=gen)
        if b_act is not None and bool(b_act[bi_r].any()):
            idx_b = torch.nonzero(b_act[bi_r], as_tuple=True)[0]
            take_b = min(n_btn, len(idx_b))
            sel_b = idx_b[torch.randperm(len(idx_b), device=dev, generator=gen)[:take_b]]
            sel_u = perm_u[:n_anc - take_b]
            rows_list.append(P + torch.cat([sel_b, sel_u]))
        else:
            rows_list.append(P + perm_u[:n_anc])
    rows = torch.stack(rows_list)
    at, valid = forecast_pairs(bt, P, rows)
    if paused is not None:
        valid = valid & ~paused.gather(1, rows)[..., None] & ~paused.gather(1, at.flatten(1)).view_as(at)
    b = torch.arange(B, device=dev)
    pads = bt["pad"][b[:, None, None], (rows[..., None] + torch.arange(H, device=dev)).clamp(max=L - 1)].flatten(0, 1)
    if shuffle:
        pads = pads[torch.randperm(len(pads), device=dev, generator=gen)]
    h_anc = h[b[:, None], rows].flatten(0, 1)
    sp_anc = None
    if spatial is not None and spatial[0] is not None:
        sp_anc = (spatial[0][b[:, None], rows].flatten(0, 1), None if spatial[1] is None else spatial[1][b[:, None], rows].flatten(0, 1))
    start, rolled = forecast(net, h_anc, pads, spatial=sp_anc)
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
    re_loss = 0.0
    if views is not None and getattr(net, "roll_e", None) is not None and len(err) and not shuffle:
        with torch.no_grad():
            e_tgt = views[who, at[valid]].detach().float()
            e_var = e_tgt.var().clamp(min=0.1)
        l_re = 0.5 * (net.roll_e(states).float() - e_tgt).square().mean() / e_var
        loss = loss + l_re
        re_loss = float(l_re.detach())
    rh_loss, rr_loss, act_loss, act_acc = 0.0, 0.0, 0.0, 0.0
    v16 = valid[..., -1].flatten()
    idx16 = torch.nonzero(v16, as_tuple=True)[0]
    live, known = outcomes(bt, rows)
    if paused is not None:
        live = live & ~paused.gather(1, rows)[..., None]

    with torch.no_grad(), torch.autocast(dev.type, enabled=False):
        turned, near = (h[b[:, None], at[..., -1]] - h[b[:, None], rows]).float() @ net.guess_view, valid[..., -1]
        if net.training and int(near.sum()) > 8:
            t_std = turned[near].std().clamp(min=1e-4)
            net.guess_scale.copy_(t_std if net.guess_scale == 0 else net.guess_scale.lerp(t_std, 0.01))
        turned, near = turned / net.guess_scale.clamp(min=1e-4), near & (net.guess_scale > 0)

    use_search_cal = (
        getattr(net, "search", None) is not None
        and hasattr(net.search, "q_ens")
        and r_streams is not None
        and v_scalar is not None
        and len(idx16) >= 8
        and not shuffle
    )
    st_cal = {}
    if use_search_cal:
        from couch.agent.search import world_model_calibration_loss
        sub_q = idx16[:min(len(idx16), 96)]
        who_q = b[:, None].expand_as(rows).flatten()[sub_q]
        row_q = rows.flatten()[sub_q]
        at4_q = at[..., 2].flatten()[sub_q]
        at16_q = at[..., 4].flatten()[sub_q]
        h0_q = h_anc[sub_q].detach()
        if sp_anc is not None and net.spatial_roll is not None:
            sp_q0 = sp_anc[0][sub_q].detach()
            sp_q1 = None if sp_anc[1] is None else sp_anc[1][sub_q].detach()
            h0_q = h0_q + net.spatial_roll(h0_q, sp_q0, sp_q1).to(h0_q.dtype)
        h4_q = h[who_q, at4_q].detach()
        h16_q = h[who_q, at16_q].detach()
        e4_q = None if views is None else views[who_q, at4_q].detach().float()
        e16_q = None if views is None else views[who_q, at16_q].detach().float()
        pads_q = pads[sub_q]
        r_tot = sum(r_streams[k].detach().float() for k in STREAMS)
        rel_q = (row_q - P).clamp(0, T - 1)
        idx_r = (rel_q[:, None] + torch.arange(H, device=dev)[None]).clamp(max=T - 1)
        r_seq = r_tot[who_q[:, None], idx_r]
        cut_seq = bt["cut"][who_q[:, None], (row_q[:, None] + torch.arange(1, H + 1, device=dev)[None]).clamp(max=L - 1)]
        alive = (~cut_seq).float().cumprod(1)
        disc_v = (0.99 ** torch.arange(H, device=dev, dtype=torch.float32))[None]
        r_cum4 = (disc_v[:, :4] * r_seq[:, :4] * alive[:, :4]).sum(1)
        r_cum16 = (disc_v * r_seq * alive).sum(1)
        v_d = v_scalar.detach().float()
        v0 = v_d[who_q, rel_q]
        v4 = v_d[who_q, (rel_q + 4).clamp(max=T)]
        v16_v = v_d[who_q, (rel_q + 16).clamp(max=T)]
        v_adv4 = (0.99 ** 4) * alive[:, 3] * v4 - v0
        v_adv16 = (0.99 ** 16) * alive[:, -1] * v16_v - v0
        out_tgt = known.flatten(0, 1)[sub_q, -1]
        with torch.autocast(dev.type, enabled=False):
            l_cal, st_cal = world_model_calibration_loss(
                net, net.search.q_ens, h0_q.float(), h4_q.float(), h16_q.float(),
                pads_q, r_cum4, v_adv4, r_cum16, v_adv16, out_tgt, gen=gen,
                e_mid=e4_q, e_end=e16_q, mid_h=4,
            )
        loss = loss + l_cal
        rh_loss, act_loss, act_acc = st_cal["l_rh"], st_cal["l_act"], st_cal["act_acc"]
    else:
        if len(err):
            with torch.no_grad():
                h_tgt = F.rms_norm(h[who, at[valid]].detach().float(), (net.d,))
            # Roll from detached h_anc for self-latent prediction so ungrounded JEPA targets never collapse trunk rank
            sp_anc_d = None if sp_anc is None else (sp_anc[0].detach(), None if sp_anc[1] is None else sp_anc[1].detach())
            _, rolled_rh = forecast(net, h_anc.detach(), pads, spatial=sp_anc_d)
            l_rh = 0.5 * (net.roll_h(rolled_rh[valid.flatten(0, 1)]).float() - h_tgt).square().mean()
            loss = loss + l_rh
            rh_loss = float(l_rh.detach())
        # Action-contrastive InfoNCE (pure nats, unit weight 1.0; detached h_sub so it trains roll dynamics cleanly)
        if len(idx16) >= 4:
            sub = idx16[:48]
            N = len(sub)
            h_sub = h_anc[sub].detach()
            with torch.no_grad():
                t_sub = F.normalize(F.rms_norm(h[b[:, None], at[..., -1]].detach().float(), (net.d,)).flatten(0, 1)[sub], dim=-1)
            offs = torch.tensor([1, max(1, N // 3), max(2, (2 * N) // 3)], device=dev).clamp(max=N - 1)
            neg = (torch.arange(N, device=dev)[:, None] + offs[None]) % N
            p_all = torch.cat([pads[sub][:, None], pads[sub][neg]], 1).reshape(N * 4, H, 1 + net.nb)
            sp_sub = None if sp_anc is None else (
                sp_anc[0][sub].detach()[:, None].expand(N, 4, -1, -1).reshape(N * 4, *sp_anc[0].shape[1:]),
                None if sp_anc[1] is None else sp_anc[1][sub].detach()[:, None].expand(N, 4, -1, -1).reshape(N * 4, *sp_anc[1].shape[1:]),
            )
            _, r_c = forecast(net, h_sub[:, None].expand(N, 4, -1).reshape(N * 4, -1), p_all, spatial=sp_sub)
            raw_c = net.roll_h(r_c[:, -1]).float()
            hp_c = (raw_c * torch.rsqrt(raw_c.square().sum(-1, keepdim=True) + 1e-4)).view(N, 4, -1)
            lg_c = (hp_c * t_sub[:, None]).sum(-1) * 10.0
            l_act = F.cross_entropy(lg_c, torch.zeros(N, dtype=torch.long, device=dev))
            loss = loss + l_act
            act_loss, act_acc = float(l_act.detach()), float((lg_c.detach().argmax(1) == 0).float().mean())

    # Symlog 3-stream reward forecast (detached from roll, pure Gaussian NLL nats at unit weight 1.0)
    if r_streams is not None and valid.any():
        rel = rows - P
        r_stack = torch.stack([r_streams[k].detach() for k in STREAMS], -1)  # [B, T, 3]
        rt = torch.zeros(B, rows.shape[1], len(HORIZONS), len(STREAMS), device=dev)
        with torch.no_grad():
            for hi_i, hz in enumerate(HORIZONS):
                rt[..., hi_i, :] = symlog(r_stack[b[:, None], (rel + hz - 1).clamp(max=T - 1)])
        pred_r = net.roll_r(rolled.detach()).float().view(B, -1, len(HORIZONS), len(STREAMS))
        l_rr = 0.5 * (pred_r[valid] - rt[valid]).square().mean()
        loss = loss + l_rr
        rr_loss = float(l_rr.detach())

    # Outcomes BCE (pure nats, unit weight 1.0)
    miss = F.binary_cross_entropy_with_logits(net.out(rolled).float().view(B, -1, len(HORIZONS), len(OUTCOMES)), known, reduction="none")[live]
    if len(miss) and not use_search_cal:
        loss = loss + miss.sum(-1).mean()

    # Epistemic ensemble (detached from roll, standardized target -> unit-variance Gaussian NLL nats at unit weight 1.0)
    with torch.autocast(dev.type, enabled=False):
        g_all = guessed(net, rolled[:, -1].detach().float()).view(B, -1, GUESS, VIEW)
        apart = 0.5 * (g_all - turned[:, :, None]).square().mean(-1)[near]
        wm_std_per_win = g_all.detach().std(dim=-2).mean(dim=(-1, -2))  # [B] for ReplayPriorityScorer
    if len(apart) and not use_search_cal:
        loss = loss + apart.mean()

    # Breakthrough #1: pure-nat self-supervised 3D spatial preservation loss (SpatialTokenizer + SpatialPatchDecoder)
    st_sp = {}
    if getattr(net, "spatial_enc", None) is not None and getattr(net, "spatial_dec", None) is not None and (L - P) >= 2 and not shuffle:
        from couch.agent.spatial import spatial_loss
        l_sp_len = min(L - P, 48)
        s0_max = max(1, (L - P) - l_sp_len + 1)
        s0_off = int(torch.randint(0, s0_max, (1,), device=dev, generator=gen).item()) if s0_max > 1 else 0
        s0 = P + s0_off
        lit_sp = bt["lit"][:, s0:s0 + l_sp_len]
        if paused is not None:
            lit_sp = lit_sp & ~paused[:, s0:s0 + l_sp_len]
        l_sp, st_sp_raw = spatial_loss(net.spatial_enc, net.spatial_dec, bt["tok"][:, s0:s0 + l_sp_len],
                                       first=bt["first"][:, s0:s0 + l_sp_len], lit=lit_sp, gen=gen)
        loss = loss + l_sp
        st_sp = {"sp_loss": st_sp_raw["loss"], "sp_mi": st_sp_raw["slot_mi_frac"], "sp_cur": st_sp_raw["l_cur"], "sp_nxt": st_sp_raw["l_nxt"]}

    # Hindsight (pure nats, unit weight 1.0; RMSNorm + detached views eliminates 43x grad bomb!)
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
            ef = eff_buttons(bt, net.nb).unfold(1, EFF, 1)[who_h, row - EFF].transpose(-1, -2).flatten(-2)
            pr_r = None if prop is None else prop[who_h, row]
            sp_h = None if spatial is None or spatial[0] is None else (spatial[0][who_h, row].detach(), None if spatial[1] is None else spatial[1][who_h, row].detach())
            expected = net.act(h[who_h, row].float(), ef, bt["since"][who_h, row], bt["pad"][who_h, row - 1, 0], pr_r, bt["sc"][who_h, row], spatial=sp_h)
            prior = pad_logp(*policy(expected, net.floor, net.stick_n)[:2], pad)
        hint = F.pad(net.hindsight(h[who_h, row], views[other, later].detach()), (0, 1))
        back = pad_logp(*policy(expected + hint, net.floor, net.stick_n)[:2], pad)
        loss = loss - back.mean()
    with torch.no_grad():
        k = torch.arange(len(HORIZONS), device=dev).expand_as(at)[valid]
        copy = (now - target).square().mean((1, 2, 3))
        st = {
            "f_loss": float(err.mean()) if len(err) else 0.0, "f_pairs": len(err),
            "f_var": float((target - target.mean(0)).square().mean()) if len(err) > 1 else 0.0,
            "rh_loss": rh_loss, "re_loss": re_loss, "rr_loss": rr_loss, "act_loss": act_loss, "act_acc": act_acc,
        } | st_sp
        if st_cal:
            st |= {"wm_q_loss": st_cal["l_q"], "wm_cql": st_cal["l_cql"]}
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
    return (loss, st, wm_std_per_win) if return_wm_std else (loss, st)


def quasimetric_loss(net, h, bt, P, lg=None, gen=None, max_anchors=128, adv=None):
    """Breakthrough #2 / One-v7 learner loss: asymmetric IQE CMD InfoNCE + multi-horizon Fisher-KL
    GoalPolicyHead + advancing/high-advantage SubgoalProposer (pure nats, strictly fresh non-forced, H1/H6/H7)."""
    if getattr(net, "quasimetric", None) is None or not hasattr(net.quasimetric, "reach"):
        return h.sum() * 0.0, {}
    dev = h.device
    B, L = bt["lit"].shape
    reach, gp = net.quasimetric.reach, net.quasimetric.goal_policy
    seam = seams(bt)
    idx = torch.arange(L, device=dev)
    same_next = F.pad(seam[:, 1:] == seam[:, :-1], (0, 1), value=False)
    break_pos = torch.where(~same_next, idx[None], torch.full((B, L), L - 1, device=dev))
    seam_end = break_pos.flip(1).cummin(1).values.flip(1)

    lit = bt["lit"] & bt["ok"]
    cand = torch.zeros(B, L, dtype=torch.bool, device=dev)
    if L - P >= 3:
        cand[:, P:L - 2] = lit[:, P:L - 2] & lit[:, P + 1:L - 1] & (seam_end[:, P:L - 2] >= idx[None, P:L - 2] + 2)
    bi, ti = torch.nonzero(cand, as_tuple=True)
    if len(bi) < 8:
        return h.sum() * 0.0, {}
    if len(bi) > max_anchors:
        perm = torch.randperm(len(bi), device=dev, generator=gen)[:max_anchors]
        bi, ti = bi[perm], ti[perm]
    N_q = len(bi)
    span = (seam_end[bi, ti] - ti).clamp(min=1)
    h_s = h[bi, ti].detach().float()
    h_g_list, t_gs, fn_masks = [], [], []
    same_traj = (bi[:, None] == bi[None, :]) & (seam[bi, ti][:, None] == seam[bi, ti][None, :])
    for gamma_k in reach.gammas:
        u = torch.rand(N_q, device=dev, generator=gen).clamp(1e-6, 1.0 - 1e-6)
        delta = (torch.floor(torch.log(u) / math.log(gamma_k)).long() + 1).clamp(min=1)
        delta = torch.minimum(delta, span)
        tg = (ti + delta).clamp(max=L - 1)
        t_gs.append(tg)
        h_g_list.append(h[bi, tg].detach().float())
        near_w = max(4, int(0.25 / max(1.0 - gamma_k, 1e-3)))
        fn_masks.append(same_traj & (tg[None, :] >= ti[:, None]) & (tg[None, :] <= ti[:, None] + near_w))

    with torch.autocast(dev.type, enabled=False):
        l_reach, st_r = reach.contrastive_loss(h_s, h_g_list, false_neg_mask=fn_masks)

        # Strictly filter GoalPolicyHead & SubgoalProposer to FRESH, non-forced decisions with valid taped `mu`
        mu = bt.get("mu")
        mu_ok = None
        fresh_cand = torch.zeros(B, L, dtype=torch.bool, device=dev)
        if mu is not None and L - P >= 3:
            mu_f = mu.float()
            mu_ok = (
                torch.isfinite(mu_f).all(-1)
                & (mu_f[..., :net.stick_n].sum(-1) > 0.5)
                & ~forced(mu_f[..., net.na])
            )
            fresh_cand[:, P:L - 2] = cand[:, P:L - 2] & bt["fresh"][:, P:L - 2] & mu_ok[:, P:L - 2]

        # Multi-horizon (0.5s - 10s) Fisher-KL trust-region GoalPolicyHead (zero log pi_beta shortcut)
        n_fresh = int(fresh_cand.sum())
        if n_fresh >= 4 and hasattr(gp, "multi_horizon_goal_loss"):
            horizons_gp = (5, 10, 15, 35, 70, 100) if (L - P) >= 8 else (2, 4, 8)
            l_gp, st_gp = gp.multi_horizon_goal_loss(
                reach,
                h[:, P:L].detach().float(),
                bt["pad"][:, P:L],
                mu[:, P:L].float(),
                lit[:, P:L],
                bt["fresh"][:, P:L] & mu_ok[:, P:L],
                seam[:, P:L],
                horizons_ticks=horizons_gp,
                max_anchors=max_anchors,
                generator=gen,
            )
            n_fresh_used = float(st_gp.get("gp_mh_n", 0.0))
        elif n_fresh >= 4:
            bi_f, ti_f = torch.nonzero(fresh_cand, as_tuple=True)
            if len(bi_f) > max_anchors:
                perm_f = torch.randperm(len(bi_f), device=dev, generator=gen)[:max_anchors]
                bi_f, ti_f = bi_f[perm_f], ti_f[perm_f]
            span_f = (seam_end[bi_f, ti_f] - ti_f).clamp(min=1)
            u_f = torch.rand(len(bi_f), device=dev, generator=gen).clamp(1e-6, 1.0 - 1e-6)
            delta_f = torch.minimum((torch.floor(torch.log(u_f) / math.log(reach.gammas[0])).long() + 1).clamp(min=1), span_f)
            tg_f = (ti_f + delta_f).clamp(max=L - 1)
            t_next = (ti_f + torch.minimum(torch.full_like(span_f, 4), span_f)).clamp(max=L - 1)
            h_sf, h_nf, h_gf = h[bi_f, ti_f].detach().float(), h[bi_f, t_next].detach().float(), h[bi_f, tg_f].detach().float()
            with torch.no_grad():
                u_sf, u_nf, u_gf = reach.encode(h_sf), reach.encode(h_nf), reach.encode(h_gf)
                d_sg, d_ng = reach.pairwise_distance(u_sf, u_gf), reach.pairwise_distance(u_nf, u_gf)
            mu_sel = mu[bi_f, ti_f, :net.na].detach().float()
            p_s = mu_sel[:, :net.stick_n].clamp(min=1e-6)
            p_s = p_s / p_s.sum(-1, keepdim=True)
            pi_beta = torch.cat([p_s, mu_sel[:, net.stick_n:net.na].clamp(1e-4, 1.0 - 1e-4)], dim=-1)
            l_gp, st_gp = gp.goal_policy_loss(
                h_sf, u_sf, u_gf, bt["pad"][bi_f, ti_f], pi_beta,
                d_s_g_mat=d_sg, d_next_g_mat=d_ng, n_neg_goals=min(16, len(bi_f) - 1),
            )
            n_fresh_used = float(len(bi_f))
        else:
            l_gp = l_reach * 0.0
            st_gp = {"gp_gain_nats": 0.0, "gp_cf_lift": 0.0}
            n_fresh_used = 0.0

        # Breakthrough B: Train internal frozen SubgoalProposer on advancing/high-advantage trajectory futures
        # (strictly fresh non-forced decisions, passing pi_beta_probs & pad_a with w_steer=0.0 per #165,
        # and freezing `reach` params locally so proposer_loss never distorts reach.log_scale!).
        # Uses a lightweight ephemeral learner-only FIFO anchor ring (`net._sp_ring`, never saved in
        # state_dict, never used in eval/frozen) so small-B learner updates train SubgoalProposer on
        # cross-trajectory diverse futures freshly re-encoded by current `reach`.
        l_sp = l_reach * 0.0
        st_sp = {"sp_loss": 0.0, "sp_beat_id": 0.0, "sp_gap": 0.0, "sp_prog_top": 0.0}
        n_sp = 0
        proposer = getattr(net.quasimetric, "subgoal_proposer", None)
        if proposer is not None and mu_ok is not None and L - P >= 4:
            min_span = min(42, max(4, (L - P) // 2))
            min_d = min(10, max(2, min_span // 4))
            max_d = min(40, max(min_d, min_span - 2))
            sp_cand = fresh_cand & ((seam_end - idx[None]) >= min_span)
            bi_p, ti_p = torch.nonzero(sp_cand, as_tuple=True)
            if len(bi_p) >= 4:
                cand_cap = min(len(bi_p), max_anchors * 2)
                if len(bi_p) > cand_cap:
                    perm_p = torch.randperm(len(bi_p), device=dev, generator=gen)[:cand_cap]
                    bi_p, ti_p = bi_p[perm_p], ti_p[perm_p]
                span_p = (seam_end[bi_p, ti_p] - ti_p).clamp(min=min_d)
                delta_p = torch.minimum(
                    torch.randint(min_d, max_d + 1, (len(bi_p),), device=dev, generator=gen),
                    span_p,
                )
                tg_p = (ti_p + delta_p).clamp(max=L - 1)
                with torch.no_grad():
                    h_now_c = h[bi_p, ti_p].detach().float()
                    h_fut_c = h[bi_p, tg_p].detach().float()
                    u_now_c = reach.encode(h_now_c)
                    u_fut_c = reach.encode(h_fut_c)
                    d_move = reach.distance(u_now_c, u_fut_c)
                    pf_now, _ = net.pref_score(h_now_c)
                    pf_fut, _ = net.pref_score(h_fut_c)
                    util_gain = torch.sigmoid(pf_fut.float().clamp(-6.0, 6.0)) - torch.sigmoid(pf_now.float().clamp(-6.0, 6.0))
                    tm_p = (ti_p + delta_p // 2).clamp(max=L - 1)
                    hurt_hit = (bt["ev"][bi_p, ti_p, 2] > 0) | (bt["ev"][bi_p, tm_p, 2] > 0) | (bt["ev"][bi_p, tg_p, 2] > 0)
                    ev_pos = bt["ev"][bi_p, tg_p, 0].float().clamp(min=0.0) + 0.5 * bt["ev"][bi_p, tg_p, 1].float().clamp(min=0.0)
                    adv_score = d_move + 2.0 * util_gain + 3.0 * ev_pos - 4.0 * hurt_hit.float()
                    if adv is not None and adv.shape[1] > 0:
                        rel_ti = (ti_p - P).clamp(0, adv.shape[1] - 1)
                        adv_score = adv_score + 0.25 * adv[bi_p, rel_ti].detach().float().clamp(-2.0, 4.0)
                    k_nxt_c = torch.minimum(torch.full_like(span_p, min(6, min_d)), span_p)
                    t_nxt_c = (ti_p + k_nxt_c).clamp(max=L - 1)
                    h_nxt_c = h[bi_p, t_nxt_c].detach().float()
                    sc_c = bt["sc"][bi_p, ti_p].detach().float()
                    pad_c = bt["pad"][bi_p, ti_p].detach()
                    mu_c = mu[bi_p, ti_p, :net.na].detach().float()
                    ps_c = mu_c[:, :net.stick_n].clamp(min=1e-6)
                    ps_c = ps_c / ps_c.sum(-1, keepdim=True)
                    pi_beta_c = torch.cat([ps_c, mu_c[:, net.stick_n:net.na].clamp(1e-4, 1.0 - 1e-4)], dim=-1)

                    # Ephemeral learner-only FIFO anchor ring (cross-trajectory diversity, freshly re-encoded!)
                    ring = getattr(net, "_sp_ring", None)
                    use_ring = bool(net.training) and (L - P) >= 48
                    if use_ring:
                        ring_cap = 4096
                        if (
                            ring is None
                            or ring["hn"].device != dev
                            or ring["hn"].shape[1] != net.d
                            or ring["sc"].shape[1] != sc_c.shape[1]
                            or ring["pad"].shape[1] != pad_c.shape[1]
                            or ring["pb"].shape[1] != pi_beta_c.shape[1]
                        ):
                            ring = {
                                "hn": torch.empty((ring_cap, net.d), device=dev, dtype=torch.float16),
                                "sc": torch.empty((ring_cap, sc_c.shape[1]), device=dev, dtype=torch.float16),
                                "hf": torch.empty((ring_cap, net.d), device=dev, dtype=torch.float16),
                                "hx": torch.empty((ring_cap, net.d), device=dev, dtype=torch.float16),
                                "pad": torch.empty((ring_cap, pad_c.shape[1]), device=dev, dtype=pad_c.dtype),
                                "pb": torch.empty((ring_cap, pi_beta_c.shape[1]), device=dev, dtype=torch.float16),
                                "ad": torch.empty((ring_cap,), device=dev, dtype=torch.float16),
                                "ptr": 0,
                                "filled": 0,
                            }
                            net._sp_ring = ring
                        n_push = min(len(bi_p), 64)
                        if len(bi_p) > n_push:
                            push_i = torch.randperm(len(bi_p), device=dev, generator=gen)[:n_push]
                        else:
                            push_i = torch.arange(len(bi_p), device=dev)
                        iw = (torch.arange(n_push, device=dev) + ring["ptr"]) % ring_cap
                        ring["hn"][iw] = h_now_c[push_i].to(torch.float16)
                        ring["sc"][iw] = sc_c[push_i].to(torch.float16)
                        ring["hf"][iw] = h_fut_c[push_i].to(torch.float16)
                        ring["hx"][iw] = h_nxt_c[push_i].to(torch.float16)
                        ring["pad"][iw] = pad_c[push_i]
                        ring["pb"][iw] = pi_beta_c[push_i].to(torch.float16)
                        ring["ad"][iw] = adv_score[push_i].to(torch.float16)
                        ring["ptr"] = (ring["ptr"] + n_push) % ring_cap
                        ring["filled"] = min(ring_cap, ring["filled"] + n_push)

                    if use_ring and ring["filled"] >= 256:
                        filled = ring["filled"]
                        cand_n = min(filled, max_anchors * 2)
                        cand = torch.randint(0, filled, (cand_n,), device=dev, generator=gen)
                        n_sp = min(max_anchors, max(4, cand_n // 2))
                        pick = cand[torch.topk(ring["ad"][cand].float(), k=n_sp).indices]
                        h_now_a = ring["hn"][pick].float()
                        sc_a = ring["sc"][pick].float()
                        u_now_a = reach.encode(h_now_a)
                        u_tgt_a = reach.encode(ring["hf"][pick].float())
                        u_nxt_a = reach.encode(ring["hx"][pick].float())
                        pad_a_sp = ring["pad"][pick]
                        pi_beta_a = ring["pb"][pick].float()
                        fn_sp = None
                    else:
                        n_sp = min(max_anchors, max(4, len(bi_p) // 2))
                        top_k = torch.topk(adv_score, k=n_sp).indices
                        bi_a, ti_a = bi_p[top_k], ti_p[top_k]
                        h_now_a = h_now_c[top_k]
                        sc_a = sc_c[top_k]
                        u_now_a = u_now_c[top_k]
                        u_tgt_a = u_fut_c[top_k]
                        u_nxt_a = reach.encode(h_nxt_c[top_k])
                        pad_a_sp = pad_c[top_k]
                        pi_beta_a = pi_beta_c[top_k]
                        fn_sp = (bi_a[:, None] == bi_a[None, :]) & (seam[bi_a, ti_a][:, None] == seam[bi_a, ti_a][None, :])
                r_flags = [p.requires_grad for p in reach.parameters()]
                for p in reach.parameters():
                    p.requires_grad_(False)
                try:
                    l_sp, st_sp = proposer.proposer_loss(
                        reach,
                        h_now_a,
                        sc_a,
                        u_tgt_a,
                        u_now=u_now_a,
                        u_next=u_nxt_a,
                        goal_policy=gp,
                        pad_a=pad_a_sp,
                        pi_beta_probs=pi_beta_a,
                        w_steer=0.0,
                        false_neg_mask=fn_sp,
                    )
                finally:
                    for p, fl in zip(reach.parameters(), r_flags):
                        p.requires_grad_(fl)

    total_qm = l_reach + l_gp + l_sp
    return total_qm, {
        "qm_loss": float(total_qm.detach()),
        "qm_reach": st_r["q_loss"],
        "qm_asym": st_r["q_asym_mean"],
        "qm_gp_gain": st_gp.get("gp_gain_nats", 0.0),
        "qm_gp_cf": st_gp.get("gp_cf_lift", 0.0),
        "qm_gp_n": n_fresh_used,
        "qm_sp_loss": st_sp.get("sp_loss", 0.0),
        "qm_sp_beat_id": st_sp.get("sp_beat_id", 0.0),
        "qm_sp_gap": st_sp.get("sp_gap", 0.0),
        "qm_sp_prog": st_sp.get("sp_prog_top", 0.0),
        "qm_sp_n": float(n_sp),
    }


def agency_loss(net, h, bt, P, paused=None, spatial=None, calibrate=True, cal_every=8, max_pairs=512, gen=None):
    """Breakthrough C learner loss & 100% H1 pixel-only online self-calibration for `Net.agency` (ZERO telemetry)."""
    ag = getattr(net, "agency", None)
    if ag is None:
        return h.sum() * 0.0, {}
    dev = h.device
    B, L = bt["lit"].shape
    if L - P < 2:
        return h.sum() * 0.0, {}

    sp_full = getattr(net, "_last_unroll_spatial_full", None)
    toks = crds = sprs = atts = None
    if sp_full is not None and sp_full[0] is not None and sp_full[0].shape[:2] == (B, L):
        toks, crds, sprs, atts = sp_full
    elif getattr(net, "spatial_enc", None) is not None:
        with torch.no_grad():
            sp_o = net.spatial_enc(bt["tok"][:, P:L], prev=bt["tok"][:, max(0, P - 1):L - 1] if P > 0 else None, first=bt["first"][:, P:L])
        toks = F.pad(sp_o.tokens.detach(), (0, 0, 0, 0, P, 0))
        crds = F.pad(sp_o.coords.detach(), (0, 0, 0, 0, P, 0))
        sprs = F.pad(sp_o.spread.detach(), (0, 0, 0, 0, P, 0))
        atts = F.pad(sp_o.attn.detach(), (0, 0, 0, 0, P, 0))

    lit_ok = bt["lit"] & bt["ok"]
    if paused is not None:
        lit_ok = lit_ok & ~paused
    same_l = bt["lid"][:, P + 1:L] == bt["lid"][:, P:L - 1]
    valid = lit_ok[:, P:L - 1] & lit_ok[:, P + 1:L] & ~bt["first"][:, P + 1:L] & ~bt["cut"][:, P:L - 1] & same_l

    l_ag = h.sum() * 0.0
    st_ag = {"ag_loss": 0.0, "ag_r2_pan": float(ag.r2_pan.item()), "ag_stat_seen": float(ag.stat_seen.item())}
    if toks is not None and crds is not None and sprs is not None and valid.any():
        bi, ti = torch.nonzero(valid, as_tuple=True)
        if len(bi) > max_pairs:
            perm = torch.randperm(len(bi), device=dev, generator=gen)[:max_pairs]
            bi, ti = bi[perm], ti[perm]
        t_prev = P + ti
        t_cur = t_prev + 1
        with torch.autocast(dev.type, enabled=False):
            l_ag, st_raw = ag.self_supervised_loss(
                toks[bi, t_prev].detach().float(),
                crds[bi, t_prev].detach().float(),
                sprs[bi, t_prev].detach().float(),
                toks[bi, t_cur].detach().float(),
                crds[bi, t_cur].detach().float(),
                sprs[bi, t_cur].detach().float(),
                bt["pad"][bi, t_prev],
            )
        st_ag["ag_loss"] = st_raw["agency_loss"]

    if calibrate and net.training:
        cal_calls = int(getattr(ag, "_cal_calls", 0))
        ag._cal_calls = cal_calls + 1
        prev_seen = int(ag.stat_seen.item())
        if prev_seen < 2000 or (cal_calls % max(int(cal_every), 1) == 0):
            with torch.no_grad(), torch.autocast(dev.type, enabled=False):
                T_c = min(L - P, 64)
                s0, s1 = P, P + T_c
                # Exact aligned 1-tick causal world-model surprise: roll(h_{t}, pad_{t}) -> h_{t+1}
                h_p = h[:, s0:s1 - 1].detach().float()
                h_c = h[:, s0 + 1:s1].detach().float()
                pad_tr = bt["pad"][:, s0:s1 - 1]
                Ba, Ta, Da = h_p.shape
                r_s0 = net.roll_init(h_p.reshape(Ba * Ta, Da))
                a_oh = pad32(pad_tr.reshape(Ba * Ta, -1), net.stick_n, net.nb).to(r_s0.dtype)
                rh_c = net.roll_h(net.roll_step(r_s0, a_oh)).float().view(Ba, Ta, Da)
                wm_surp_tr = (1.0 - F.cosine_similarity(rh_c, h_c, dim=-1)).clamp(0.0, 2.0)

                lit_c = lit_ok[:, s0:s1]
                fst_c = bt["first"][:, s0:s1] | F.pad(bt["lid"][:, s0 + 1:s1] != bt["lid"][:, s0:s1 - 1], (1, 0), value=False) | F.pad(bt["cut"][:, s0:s1 - 1], (1, 0), value=False)
                buf_names = (
                    "patch_mean", "patch_var", "patch_act", "hud_w_buf",
                    "slot_mean", "slot_var",
                    "trans_mean", "trans_var", "pan_mean", "pan_var",
                    "slot_flow_mean", "slot_flow_var", "wm_surp_mean", "wm_surp_var",
                    "slot_surp_mean", "slot_surp_var",
                )
                log_buf_names = (
                    "log_trans_mean", "log_trans_var",
                    "log_pan_mean", "log_pan_var",
                    "log_slot_flow_mean", "log_slot_flow_var",
                )
                loc_buf_names = ("loc_surp_mean", "loc_surp_var")
                saved_bufs = {bn: getattr(ag, bn).clone() for bn in buf_names}
                saved_log_bufs = {bn: getattr(ag, bn).clone() for bn in log_buf_names}
                saved_loc_bufs = {bn: getattr(ag, bn).clone() for bn in loc_buf_names}
                saved_pan_w, saved_r2_pan = ag.pan_w.clone(), ag.r2_pan.clone()
                prev_patch_seen = int(ag.patch_seen.item())
                prev_has_pb = float(ag.has_patch_bias.item())
                prev_has_ss = float(ag.has_slot_stats.item())
                prev_has_log = float(ag.has_log_stats.item())
                prev_has_loc = float(ag.has_loc_surp_stats.item())

                cal_st = ag.calibrate_from_unlabeled(
                    bt["tok"][:, s0:s1],
                    bt["pad"][:, s0:s1],
                    lit_seq=lit_c,
                    first_seq=fst_c,
                    wm_surp_seq=wm_surp_tr,
                    slot_tokens_seq=None if toks is None else toks[:, s0:s1].detach(),
                    slot_coords_seq=None if crds is None else crds[:, s0:s1].detach(),
                    slot_spread_seq=None if sprs is None else sprs[:, s0:s1].detach(),
                    slot_attn_seq=None if atts is None else atts[:, s0:s1].detach(),
                    pan_ema_decay=0.95 if prev_seen > 0 else 0.0,
                )
                m_new = int(cal_st.get("valid_transitions", 0.0))
                if m_new < 16:
                    for bn, old_v in saved_bufs.items():
                        getattr(ag, bn).copy_(old_v)
                    for bn, old_v in saved_log_bufs.items():
                        getattr(ag, bn).copy_(old_v)
                    for bn, old_v in saved_loc_bufs.items():
                        getattr(ag, bn).copy_(old_v)
                    ag.pan_w.copy_(saved_pan_w)
                    ag.r2_pan.copy_(saved_r2_pan)
                    ag.stat_seen.fill_(prev_seen)
                    ag.patch_seen.fill_(prev_patch_seen)
                    ag.has_patch_bias.fill_(prev_has_pb)
                    ag.has_slot_stats.fill_(prev_has_ss)
                    ag.has_log_stats.fill_(prev_has_log)
                    ag.has_loc_surp_stats.fill_(prev_has_loc)
                elif prev_seen > 0:
                    alpha = max(0.03, min(0.25, float(m_new) / float(prev_seen + m_new)))
                    for bn, old_v in saved_bufs.items():
                        cur_b = getattr(ag, bn)
                        cur_b.copy_(old_v.lerp(cur_b, alpha))
                    if prev_has_log >= 0.5:
                        for bn, old_v in saved_log_bufs.items():
                            cur_b = getattr(ag, bn)
                            cur_b.copy_(old_v.lerp(cur_b, alpha))
                    if prev_has_loc >= 0.5:
                        for bn, old_v in saved_loc_bufs.items():
                            cur_b = getattr(ag, bn)
                            cur_b.copy_(old_v.lerp(cur_b, alpha))
                    med = ag.patch_act.median().clamp(min=1e-4)
                    ag.hud_w_buf.copy_(torch.sigmoid((ag.patch_act - ag.cfg.hud_ratio * med) / (ag.cfg.hud_slope * med)))
                    ag.has_patch_bias.fill_(1.0 if (prev_has_pb > 0.5 or (prev_patch_seen + m_new) >= 16) else 0.0)
                    if toks is not None:
                        ag.has_slot_stats.fill_(1.0 if (prev_has_ss > 0.5 or (prev_seen + m_new) >= 16) else 0.0)
                    ag.has_log_stats.fill_(1.0)
                    if prev_has_loc >= 0.5 or float(ag.has_loc_surp_stats.item()) >= 0.5:
                        ag.has_loc_surp_stats.fill_(1.0)
                    ag.stat_seen.fill_(prev_seen + m_new)
                    ag.patch_seen.fill_(prev_patch_seen + m_new)
            st_ag["ag_r2_pan"] = float(ag.r2_pan.item())
            st_ag["ag_stat_seen"] = float(ag.stat_seen.item())
    return l_ag, st_ag


def where_loss(net, lb):
    if getattr(net, "where", None) is None:
        return torch.zeros((), device=lb["tok"].device), {}
    y = net.where(lb["tok"])
    loss = F.cross_entropy(y, lb["at"])
    with torch.no_grad():
        return loss, {"w_loss": float(loss), "w_right": float((y.argmax(-1) == lb["at"]).float().mean()), "w_n": len(lb["at"])}


class Prefs:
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
                    pa = int(z["place_a"]) if "place_a" in z.files else 0
                    pb = int(z["place_b"]) if "place_b" in z.files else 0
                    if pa > 0 and pb > 0 and abs(pa - pb) > 3 and (pa - pb) * y < 0.0:
                        self.known.add(f.name)
                        continue
                    item = {k: np.asarray(z[k]) for k in ("tok_a", "pad_a", "sc_a", "first_a", "tok_b", "pad_b", "sc_b", "first_b")}
                    item["y"] = np.float32(y)
                    item["name"] = f.name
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
        out["pair_id"] = np.array([int(hashlib.md5(str(p.get("name", f"pair-{i}")).encode()).hexdigest()[:8], 16) for i, p in enumerate(picks)], np.int64)
        return out


def way_anchor_pref_loss(net, h, bt, P, soft_r, off_r, paused=None, n=16):
    if getattr(net, "pref_ens", None) is None or not hasattr(net.pref_ens, "head_scores"):
        return torch.zeros((), device=h.device), {}
    from couch.agent.pref import pref_ensemble_loss
    dev = h.device
    hw = h[:, P:-1].detach().float().reshape(-1, net.d)
    sr = torch.as_tensor(soft_r, device=dev, dtype=torch.float32)[:, P:-1].reshape(-1)
    of = torch.as_tensor(off_r, device=dev, dtype=torch.float32)[:, P:-1].reshape(-1)
    ok = bt["lit"][:, P:-1].to(dev).reshape(-1)
    if paused is not None:
        ok = ok & ~torch.as_tensor(paused, device=dev, dtype=torch.bool)[:, P:-1].reshape(-1)
    on_i = torch.nonzero(ok & (of < 0.35) & (sr >= 2.0), as_tuple=True)[0]
    off_i = torch.nonzero(ok & (of > 0.65) & (sr < 2.0), as_tuple=True)[0]
    prog_i = torch.nonzero(ok & (sr >= 1.0), as_tuple=True)[0]
    ha_l, hb_l, y_l = [], [], []
    if len(on_i) >= 2 and len(off_i) >= 2:
        k = min(n, len(on_i), len(off_i))
        ia = on_i[torch.randint(len(on_i), (k,), device=dev)]
        ib = off_i[torch.randint(len(off_i), (k,), device=dev)]
        flip = torch.rand(k, device=dev) < 0.5
        ha_l.append(torch.where(flip[:, None], hw[ib], hw[ia]))
        hb_l.append(torch.where(flip[:, None], hw[ia], hw[ib]))
        y_l.append(torch.where(flip, torch.full((k,), -2.0, device=dev), torch.full((k,), 2.0, device=dev)))
    if len(prog_i) >= 4:
        m = n * 4
        ia = prog_i[torch.randint(len(prog_i), (m,), device=dev)]
        ib = prog_i[torch.randint(len(prog_i), (m,), device=dev)]
        diff = sr[ia] - sr[ib]
        keep = torch.nonzero(diff.abs() >= 2.0, as_tuple=True)[0][:n]
        if len(keep) >= 2:
            ha_l.append(hw[ia[keep]])
            hb_l.append(hw[ib[keep]])
            y_l.append(torch.where(diff[keep] > 0, torch.full((len(keep),), 2.0, device=dev), torch.full((len(keep),), -2.0, device=dev)))
    if not y_l:
        return torch.zeros((), device=dev), {}
    with torch.autocast(dev.type, enabled=False):
        sa = net.pref_ens.head_scores(torch.cat(ha_l, 0))
        sb = net.pref_ens.head_scores(torch.cat(hb_l, 0))
        loss, st = pref_ensemble_loss(net.pref_ens, sa, sb, torch.cat(y_l, 0))
    return loss, {"way_pref_acc": st["pref_acc"]}


def pref_loss(net, pb, boot_weights=None, tail_only=False):
    def encode_clip(tok_c, pad_c, sc_c, first_c):
        B = tok_c.shape[0]
        bt_c = {"tok": tok_c, "pad": pad_c, "sc": sc_c, "first": first_c, "m0": torch.zeros(B, NMEM, device=tok_c.device, dtype=torch.float32)}
        with torch.no_grad():
            h_c, pr_c = unroll(net, bt_c, return_prop=True)
            mov = moving(tok_c).to(tok_c.device)
            active = mov[:, 1:] & (pr_c[:, 1:, 5] == 0)
        return h_c[:, 1:].detach().float(), active

    if getattr(net, "pref_ens", None) is not None and hasattr(net.pref_ens, "score_clip_states"):
        from couch.agent.pref import bootstrap_head_weights, pref_ensemble_loss
        ha, act_a = encode_clip(pb["tok_a"], pb["pad_a"], pb["sc_a"], pb["first_a"])
        hb, act_b = encode_clip(pb["tok_b"], pb["pad_b"], pb["sc_b"], pb["first_b"])
        with torch.autocast(ha.device.type, enabled=False):
            if tail_only:
                k_t = min(16, ha.shape[1], hb.shape[1])
                ra_k = net.pref_ens.score_clip_states(ha[:, -k_t:], act_a[:, -k_t:], tail_decay=0.0)
                rb_k = net.pref_ens.score_clip_states(hb[:, -k_t:], act_b[:, -k_t:], tail_decay=0.0)
            else:
                ra_k = net.pref_ens.score_clip_states(ha, act_a)
                rb_k = net.pref_ens.score_clip_states(hb, act_b)
            if boot_weights is None:
                if "names" in pb:
                    boot_weights = bootstrap_head_weights(pb["names"], n_heads=net.pref_ens.n_heads, device=ha.device)
                elif "pair_id" in pb:
                    keys = [str(int(x)) for x in pb["pair_id"].detach().cpu().tolist()]
                    boot_weights = bootstrap_head_weights(keys, n_heads=net.pref_ens.n_heads, device=ha.device)
            return pref_ensemble_loss(net.pref_ens, ra_k, rb_k, pb["y"], boot_weights=boot_weights)

    def score_clip(tok_c, pad_c, sc_c, first_c):
        h_s, active = encode_clip(tok_c, pad_c, sc_c, first_c)
        with torch.autocast(tok_c.device.type, enabled=False):
            r, _ = net.pref_score(h_s)
        m = active.float()
        return (r * m).sum(1) / m.sum(1).clamp(min=1.0)

    ra = score_clip(pb["tok_a"], pb["pad_a"], pb["sc_a"], pb["first_a"])
    rb = score_clip(pb["tok_b"], pb["pad_b"], pb["sc_b"], pb["first_b"])
    y = pb["y"].float()
    sign = torch.sign(y)
    wt = y.abs().clamp(1.0, 2.0)
    diff = ra - rb
    loss = (wt * F.softplus(-sign * diff)).mean() + 0.002 * (ra.square().mean() + rb.square().mean())
    with torch.no_grad():
        acc = float(((sign * diff) > 0).float().mean())
        return loss, {"pref_loss": float(loss), "pref_acc": acc, "pref_std": float(torch.cat([ra, rb]).std())}


def self_outcome_batch_pref_loss(net, h, bt, prop, P, paused=None):
    """Free H1 pixel-sensed own-outcome Bradley-Terry preference loss directly on the active replay batch `bt`.

    Universal H6 rule: a window may ONLY be a self-generated winner when it achieved genuine positive
    outcome/progress (`obj_sum > 0` OR `prog_sum > 0` OR `went_sum > 0`, AND not dead/wall-stuck/frozen).
    Passive zero-progress windows (`obj==0 & prog<=0 & went<=0`) NEVER beat another window, and instead serve
    as losers against genuine progress/objective windows.
    """
    if getattr(net, "pref_ens", None) is None or not hasattr(net.pref_ens, "score_clip_states"):
        return h.sum() * 0.0, {}
    from couch.agent.pref import pref_ensemble_loss
    dev = h.device
    B, L = bt["lit"].shape
    T = L - P - 1
    if B < 2 or T < 8:
        return h.sum() * 0.0, {}
    h_w = h[:, P:P + T].detach().float()
    ev_w = bt["ev"][:, P + 1:P + T + 1].float()
    cut_w = bt["cut"][:, P + 1:P + T + 1]
    lit_w = bt["lit"][:, P:P + T]
    mov_w = moving(bt["tok"][:, P:P + T + 1]).to(dev)[:, :-1]
    stk_w = (prop[:, P:P + T, 5] > 0) if prop is not None else torch.zeros_like(lit_w)
    act_w = lit_w & mov_w & ~stk_w
    if paused is not None:
        act_w = act_w & ~paused[:, P:P + T]
    if "went" in bt:
        same_life_w = (
            (bt["lid"][:, P + 1:P + T + 1] == bt["lid"][:, P:P + T])
            & ~bt["first"][:, P + 1:P + T + 1]
            & (bt["lid"][:, P:P + T] >= 0)
        )
        went_step = bt["went"][:, P + 1:P + T + 1].float() * same_life_w.float()
    else:
        went_step = torch.zeros_like(cut_w, dtype=torch.float32)
    # Pure H1 per-window universal outcome quality tier:
    # genuine positive outcome/progress (clean) > passive zero-progress / hurt / stuck / frozen / death
    with torch.no_grad():
        obj_s = ev_w[..., 0].sum(1)
        prg_s = ev_w[..., 1].sum(1)
        hrt_s = ev_w[..., 2].sum(1)
        ded_s = cut_w.float().sum(1)
        went_s = went_step.sum(1)
        went_tail = went_step[:, T // 2 :].sum(1)
        stk_f = stk_w.float().mean(1)
        act_f = act_w.float().mean(1)
        act_tail = act_w[:, T // 2 :].float().mean(1)
        obj_win = (obj_s > 0) & (ded_s == 0) & (stk_f < 0.15) & (act_f >= 0.25)
        prog_win = (
            (ded_s == 0) & (hrt_s == 0) & (stk_f < 0.10) & (act_f >= 0.50) & (act_tail >= 0.50)
            & (((prg_s > 0) & (went_s >= 0)) | ((went_s >= 0.25) & (went_tail >= 0)))
        )
        good_mask = obj_win | prog_win
        bad_mask = (obj_s == 0) & ~good_mask & (
            (ded_s > 0) | (hrt_s > 0) | (stk_f >= 0.25) | (act_f < 0.25)
            | ((prg_s <= 0) & (went_s <= 0))
        )
        # Universal H6 depth & visual-context guard: transient progress (`went > 0`) in an earlier stage
        # (e.g. safe early corridor/foyer) NEVER teaches the state-preference model that an earlier stage
        # beats a deeper stage (`rung_end[w] >= rung_end[l]`, trivially True when no ladder exists / rung==0),
        # and at equal depth only beats passive/hurt losers from a matched visual context (cos >= 0.45).
        rung_end = bt["rung"][:, P + T].float() if "rung" in bt else torch.zeros(B, device=dev)
        emb0 = Reader.see(bt["tok"][:, P]).float()
        sim_mat = emb0 @ emb0.T
        depth_ok = rung_end[:, None] >= rung_end[None, :]
        degraded_j = (ded_s > 0) | (stk_f >= 0.25) | (act_f < 0.25)
        ctx_or_deeper = (sim_mat >= 0.45) | (rung_end[:, None] > rung_end[None, :]) | degraded_j[None, :]
        pair_ok = (obj_win[:, None] & bad_mask[None, :]) | (prog_win[:, None] & bad_mask[None, :] & depth_ok & ctx_or_deeper)
        ia, ib = torch.nonzero(pair_ok, as_tuple=True)
        if len(ia) == 0:
            return h.sum() * 0.0, {}
        if len(ia) > 16:
            sel = torch.linspace(0, len(ia) - 1, 16, device=dev).long()
            ia, ib = ia[sel], ib[sel]
        n_p = len(ia)
        # Stronger label when separating objective or death vs mild hurt/stuck/passive
        strong = (obj_s[ia] > 0) | (ded_s[ib] > 0)
        y = torch.where(strong, torch.full((n_p,), 2.0, device=dev), torch.full((n_p,), 1.0, device=dev))
        flip = (torch.arange(n_p, device=dev) % 2) == 1
        a_i = torch.where(flip, ib, ia)
        b_i = torch.where(flip, ia, ib)
        y = torch.where(flip, -y, y)
    with torch.autocast(dev.type, enabled=False):
        scores = net.pref_ens.score_clip_states(h_w, act_w)  # [B, K]
        loss, st = pref_ensemble_loss(net.pref_ens, scores[a_i], scores[b_i], y, label_smooth=0.10, weak_smooth=0.20)
    return loss, {"self_pref_loss": st["pref_loss"], "self_pref_acc": st["pref_acc"]}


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

    def fill(self, t, tok, pad, mu, m, sc, first, lit, fresh, lid, since, received, settled=None, went=0.0, rung=0, top=0, opt=0):
        k = t % self.c
        self.went[k], self.rung[k], self.top[k], self.opt[k] = went, rung, top, opt
        self.ok[k] &= received
        self.tok[k], self.pad[k], self.mu[k], self.m[k], self.sc[k], self.first[k], self.lit[k], self.fresh[k], self.lid[k], self.since[k] = tok, pad, mu, m, sc, first, lit, fresh, lid, since
        self.head[1:] = t + 1 if settled is None else settled
        self.head[0] = t + 1


def left_pad(win, L, still_cell=STILL):
    n = L - len(win["lit"])
    if n <= 0:
        return win
    out = {"pg": win["pg"], "m0": np.zeros_like(win["m0"]), "bold": win.get("bold", np.float32(1.0))}
    for k, v in win.items():
        if k in out:
            continue
        fill = np.repeat(v[:1], n, 0)
        if k in ("lit", "ok", "fresh", "first", "went", "rung", "top", "opt"):
            fill[:] = 0
        elif k == "cut":
            fill[:] = True
        elif k == "lid":
            fill[:] = -1
        elif k == "pad":
            fill[:] = 0
            fill[:, 0] = still_cell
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
    return {k: np.asarray(tp.read(k, rows, b)) for k in tp.fields if k not in ("m", "tok")} | {"tok": tp.frames(rows, b), "m0": np.asarray(tp.m[rows[1], b]), "pg": tp.native, "bold": np.float32(tp.meta.get("bold", 1.0))}


def stack_windows(wins):
    return {k: np.stack([w[k] for w in wins]) for k in wins[0]}


class Kept:
    def __init__(self, path, sure=False, stick_n=STICK, n_buttons=NB, n_sc=NSC):
        self.dir, self.sure, self.at = Path(path), sure, {}
        self.stick_n, self.nb, self.n_sc = int(stick_n), int(n_buttons), int(n_sc)
        self.fields = fields_for(self.stick_n, self.nb, self.n_sc)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.files = sorted(self.dir.glob("*.npz"))
        self._stage_sig = -1
        self._stage_by_pl = {}
        self._stage_edges = []

    def _refresh_stages(self):
        rdy = self.ready()
        if len(rdy) == self._stage_sig:
            return
        self._stage_sig = len(rdy)
        by_pl = {}
        for f in rdy:
            try:
                info = json.load(open(f.with_suffix(".ok")))
                at = int(info.get("at", 0))
                if at > 0 and info.get("sure", True):
                    by_pl.setdefault(at, []).append(f)
            except (OSError, ValueError, TypeError):
                continue
        pls = sorted(by_pl)
        edges = []
        for i, p_lo in enumerate(pls):
            for p_hi in pls[i + 1:]:
                gap = p_hi - p_lo
                if gap <= 8:
                    edges.append((p_lo, p_hi, 3.0 if gap <= 2 else 1.0))
        self._stage_by_pl = by_pl
        self._stage_edges = edges

    def stage_pair_batch(self, rng, n=6, span=80):
        self._refresh_stages()
        if not self._stage_edges:
            return None
        ws = np.array([e[2] for e in self._stage_edges], dtype=np.float64)
        ws /= ws.sum()
        picks = []
        for _ in range(n * 2):
            if len(picks) >= n:
                break
            p_lo, p_hi, _ = self._stage_edges[int(rng.choice(len(self._stage_edges), p=ws))]
            f_hi = self._stage_by_pl[p_hi][int(rng.integers(len(self._stage_by_pl[p_hi])))]
            f_lo = self._stage_by_pl[p_lo][int(rng.integers(len(self._stage_by_pl[p_lo])))]
            try:
                with np.load(f_hi) as zh, np.load(f_lo) as zl:
                    if len(zh["lit"]) < 24 or len(zl["lit"]) < 24:
                        continue
                    if int(zh["pad"].shape[-1]) - 1 != self.nb or int(zl["pad"].shape[-1]) - 1 != self.nb:
                        continue
                    L_c = min(span + 1, len(zh["lit"]), len(zl["lit"]))
                    ch = {k: np.asarray(zh[k][-L_c:]) for k in ("tok", "pad", "sc", "first")}
                    cl = {k: np.asarray(zl[k][-L_c:]) for k in ("tok", "pad", "sc", "first")}
            except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
                continue
            flip = bool(rng.random() < 0.5)
            ca, cb = (cl, ch) if flip else (ch, cl)
            y = -2.0 if flip else 2.0
            picks.append((ca, cb, y, f"stage-{f_hi.stem}-{f_lo.stem}"))
        if not picks:
            return None
        L = min(len(p[0]["tok"]) for p in picks)
        out = {}
        for k in ("tok", "pad", "sc", "first"):
            out[f"{k}_a"] = np.stack([p[0][k][-L:] for p in picks])
            out[f"{k}_b"] = np.stack([p[1][k][-L:] for p in picks])
        out["y"] = np.array([p[2] for p in picks], np.float32)
        out["names"] = [p[3] for p in picks]
        return out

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
            clip = {k: z[k] if k in z.files else np.zeros((len(z["lit"]),) + flds[k][0], flds[k][1]) for k in flds}
            pg, bold = bool(z["pg"]), np.float32(z["bold"]) if "bold" in z.files else np.float32(1.0)
        clip["mu"] = wide_mu(clip["mu"], self.stick_n, nb)
        n, L = len(clip["lit"]), P + T + 1
        end = n if n <= L or rng.random() < 0.5 else int(rng.integers(L, n + 1))
        lo = max(0, end - L)
        return left_pad({k: v[lo:end] for k, v in clip.items() if k != "m"} | {"m0": clip["m"][min(lo + 1, n - 1)], "pg": pg, "bold": bold}, L)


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

    def batch(self, rng, n):
        if not self.at:
            return None
        at, shown = np.concatenate(self.at), np.concatenate(self.shown)
        tok_a = np.concatenate(self.tok) if len(self.tok) > 1 else self.tok[0]
        self.tok, self.at, self.shown = [tok_a], [at], [shown]
        kinds = [k for k in np.unique(at) if self.files[k] >= NAMED]
        if not kinds:
            return None
        pick = []
        for k in kinds:
            rest, scr = np.flatnonzero((at == k) & ~shown), np.flatnonzero((at == k) & shown)
            looks = [rest, scr] if (k in self.choices or k + 1 in self.choices or k == 0) and len(scr) >= NAMED and len(rest) else [np.flatnonzero(at == k)]
            pick += [rng.choice(g, size=(n // len(kinds) + 1) // len(looks) + 1) for g in looks]
        pick = rng.permutation(np.concatenate(pick))[:n]
        return {"tok": tok_a[pick], "at": at[pick]}


@torch.no_grad()
def vtrace(v, r, disc, rho, lam=0.95, rho_bar=1.0, c_bar=1.0, c_override=None):
    rc = rho.clamp(max=rho_bar)
    cc = lam * rho.clamp(max=c_bar) if c_override is None else c_override
    delta = rc * (r + disc * v[:, 1:] - v[:, :-1])
    vs = v[:, :-1] + discounted_sum(delta, disc * cc)
    return vs, r + disc * torch.cat([vs[:, 1:], v[:, -1:]], 1) - v[:, :-1]


@torch.no_grad()
def vtrace_multi(v, r, disc_k, rho, lam=0.95, fade=None):
    # v: [B, T+1, K_TAU], r: [B, T], disc_k: [B, T, K_TAU], rho: [B, T], fade: [B, T] bool (autonomous death-fade ticks)
    B, T, K_t = disc_k.shape
    vf = v.permute(0, 2, 1).reshape(B * K_t, T + 1)
    rf = r[:, None, :].expand(B, K_t, T).reshape(B * K_t, T)
    df = disc_k.permute(0, 2, 1).reshape(B * K_t, T)
    rh = rho[:, None, :].expand(B, K_t, T).reshape(B * K_t, T)
    if fade is not None:
        fm = fade[:, None, :].expand(B, K_t, T).reshape(B * K_t, T)
        rc = torch.where(fm, torch.ones_like(rh), rh.clamp(max=1.0))
        cc = torch.where(fm, torch.ones_like(rh), lam * rh.clamp(max=1.0))
        delta = rc * (rf + df * vf[:, 1:] - vf[:, :-1])
        vs = vf[:, :-1] + discounted_sum(delta, df * cc)
        adv = rf + df * torch.cat([vs[:, 1:], vf[:, -1:]], 1) - vf[:, :-1]
    else:
        vs, adv = vtrace(vf, rf, df, rh, lam=lam)
    return vs.view(B, K_t, T).permute(0, 2, 1), adv.view(B, K_t, T).permute(0, 2, 1)


def credited(v, r, disc, rho, valid, lam=0.95, near=None, free=None):
    vs, adv = vtrace(v, r, disc, rho * valid, lam)
    if near is not None:
        adv = torch.where(near[:, None], vtrace(v, r, disc, valid.float() if free is None else free, lam)[1], adv)
    return vs, adv


def rewards(ev, cut, prices):
    w = torch.tensor([prices["objective"], prices["progress"], -prices["hurt"]], device=ev.device)
    return ev.float() @ w - prices["death"] * cut.float()


def priced(prices):
    return {"objective": 50.0, "progress": 0.0, "hurt": 0.0, "death": 0.0, "place": 0.0, "pref": 0.0} | prices


def lexicographic_advantage(a_obj, a_surv, a_pref):
    """Strict lexicographic priority: once real V_obj distinguishes outcomes, V_obj dominates V_pref (and vetoes conflicting V_pref)."""
    m_obj = a_obj.abs()
    conflict = (a_obj * a_pref < 0) & (m_obj > 0.25)
    w_pref = torch.exp(-2.0 * m_obj) * (~conflict).float()
    w_surv = 0.5 * torch.exp(-0.5 * m_obj)
    return a_obj + w_surv * a_surv + w_pref * a_pref


def parts(net, th, bt, h, P, prices, gamma=None, paused=None, h_v_scale=0.0, h_pi_scale=0.0, prop=None, spatial=None, return_hids=False):
    pad, lid, cut = bt["pad"], bt["lid"], bt["cut"]
    T = pad.shape[1] - P - 1
    now, nxt = slice(P, P + T), slice(P + 1, P + T + 1)
    ef = eff_buttons(bt, net.nb).unfold(1, EFF, 1)[:, P - EFF:P - EFF + T].transpose(-1, -2).flatten(-2)
    prev_s = pad[:, P - 1:P + T - 1, 0]
    sw = bt["fresh"][:, now]
    if prop is None:
        prop = F.pad(prop_seq(bt["tok"][:, 1:], pad[:, :-1], bt["first"][:, 1:], still_cell=net.still_cell), (0, 0, 1, 0))
    pr_now = prop[:, now]
    sc_v = bt["sc"][:, P:]
    sc_now = bt["sc"][:, now]
    sp_v = None if spatial is None or spatial[0] is None else (
        (h_v_scale * spatial[0][:, P:] + (1.0 - h_v_scale) * spatial[0][:, P:].detach()) if h_v_scale > 0 else spatial[0][:, P:].detach(),
        None if spatial[1] is None else spatial[1][:, P:].detach(),
    )
    sp_now = None if spatial is None or spatial[0] is None else (
        (h_pi_scale * spatial[0][:, now] + (1.0 - h_pi_scale) * spatial[0][:, now].detach()) if h_pi_scale > 0 else spatial[0][:, now].detach(),
        None if spatial[1] is None else spatial[1][:, now].detach(),
    )
    with torch.autocast(h.device.type, enabled=False):
        h = h.float()
        still = h.detach()
        h_v = h_v_scale * h + (1.0 - h_v_scale) * still if h_v_scale > 0 else still
        h_pi = h_pi_scale * h + (1.0 - h_pi_scale) * still if h_pi_scale > 0 else still
        vlg, v_hids = net.value_all(h_v[:, P:], sc_v, return_hid=True, spatial=sp_v)
        lg, pi_hid = net.act(h_pi[:, now], ef, bt["since"][:, now], prev_s, pr_now, sc_now, spatial=sp_now, return_hid=True)
    # Embodied Respawn Continuity (H4): NEVER cut discount on natural deaths/respawns; cut ONLY on first/match-end or left-padding!
    real_now = lid[:, now] >= 0
    real_nxt = lid[:, nxt] >= 0
    same_session = ~bt["first"][:, nxt] & real_now & real_nxt
    same_life = (lid[:, nxt] == lid[:, now]) & same_session
    valid = bt["ok"][:, now] & ~cut[:, now] & real_now
    fade = same_session & ~valid
    v_valid = valid | fade
    pr_c = priced(prices)
    p_now = paused[:, now] if paused is not None else None
    ev_nxt = bt["ev"][:, nxt].float()
    cut_nxt = cut[:, nxt].float()
    r_obj = (pr_c["objective"] * ev_nxt[..., 0] + pr_c["progress"] * ev_nxt[..., 1]) * same_session.float()
    r_surv = (-pr_c["hurt"] * ev_nxt[..., 2] - pr_c["death"] * cut_nxt) * same_session.float()
    went = bt["went"][:, nxt].float() * same_life.float()
    stuck_mask = torch.zeros_like(went, dtype=torch.bool)
    pref_r = torch.zeros_like(went)
    pref_std = torch.zeros_like(went)
    with torch.no_grad():
        lit_now = bt["lit"][:, now]
        # Only penalize a sustained frozen/camped screen (>=10 ticks = 1.0s unmoving) or explicit pause menu,
        # NEVER a brief 1-9 tick stand (doors, elevators, switches, waiting out a boss attack — H6 universal).
        still_all = (bt["tok"][:, 1:].float() - bt["tok"][:, :-1].float()).abs().mean((-3, -2, -1)) < STILL_PICTURE
        st_win = min(10, P + 1)
        if st_win > 1 and P >= st_win - 1:
            frozen = still_all[:, P - st_win + 1 : P + T].unfold(1, st_win, 1).all(dim=-1)
        else:
            frozen = still_all[:, P : P + T]
        if p_now is not None:
            frozen = frozen | p_now
        stuck_mask = lit_now & (pr_now[..., 5] > 0) & (~p_now if p_now is not None else True)
        pf_mask = bt["lit"][:, P:] & (prop[:, P:, 5] == 0)
        if paused is not None:
            pf_mask = pf_mask & ~paused[:, P:]
        if getattr(net, "pref_ens", None) is not None and hasattr(net.pref_ens, "bounded_utility"):
            u_all, u_std = net.pref_ens.bounded_utility(still[:, P:].float(), valid_mask=pf_mask)
            pref_std = u_std[:, 1:]
            if pr_c["pref"] > 0:
                # Telescoping potential-based preference shaping (Ng-Harada-Russell 1999, H6 universal):
                # - Zero camping rent at any constant-u bottleneck (`u[t+1] - u[t] == 0.0`!).
                # - Both endpoints must be active/unfrozen so entering or leaving degraded states can never
                #   be sign-flipped or toggle-farmed; sustained degraded ticks (`>=1s` frozen / paused / wall-stuck)
                #   pay strictly `-0.5 * RATE < 0`.
                ok_prev = pf_mask[:, :-1] & ~frozen
                ok_next = pf_mask[:, 1:] & same_life & ~frozen
                degraded = same_life & ~ok_next
                delta_u = (u_all[:, 1:] - u_all[:, :-1]).clamp(-0.5, 0.5)
                rate_u = RATE * (u_all[:, 1:] - 0.5)
                pref_r = torch.where(
                    ok_next,
                    torch.where(ok_prev, delta_u, torch.zeros_like(delta_u)) + rate_u,
                    torch.where(degraded, torch.full_like(went, -0.5 * RATE), torch.zeros_like(went)),
                )
        elif pr_c["pref"] > 0:
            pf_raw, _ = net.pref_score(still[:, P:].float())
            u_all = torch.sigmoid(pf_raw.clamp(-6.0, 6.0))
            ok_prev = pf_mask[:, :-1] & ~frozen
            ok_next = pf_mask[:, 1:] & same_life & ~frozen
            degraded = same_life & ~ok_next
            delta_u = (u_all[:, 1:] - u_all[:, :-1]).clamp(-0.5, 0.5)
            rate_u = RATE * (u_all[:, 1:] - 0.5)
            pref_r = torch.where(
                ok_next,
                torch.where(ok_prev, delta_u, torch.zeros_like(delta_u)) + rate_u,
                torch.where(degraded, torch.full_like(went, -0.5 * RATE), torch.zeros_like(went)),
            )
    r_pref = pr_c["place"] * went + pr_c["pref"] * pref_r
    r_streams = {"obj": r_obj, "surv": r_surv, "pref": r_pref}
    r = r_obj + r_surv + r_pref

    gammas_t = torch.tensor(GAMMAS, device=h.device, dtype=torch.float32)
    disc_pos = gammas_t[None, None, :] * same_session[..., None].float()
    if p_now is not None:
        disc_pos = torch.where((p_now & same_session)[..., None], torch.ones_like(disc_pos), disc_pos)
    # For negative-event survival stream, death-fade cutscene ticks also get disc=1.0 so cutscene deferral is impossible
    disc_surv = torch.where(fade[..., None], torch.ones_like(disc_pos), disc_pos)
    disc_streams = {"obj": disc_pos, "surv": disc_surv, "pref": disc_pos}
    g_s = GAMMAS[3] if gamma is None else float(gamma)
    disc_scalar = torch.where(p_now & same_session, torch.ones_like(r), g_s * same_session.float()) if p_now is not None else g_s * same_session.float()

    v_means = {k: th.mean(vlg[k]) for k in STREAMS}
    hw_v = torch.tensor(HORIZON_W, device=h.device, dtype=torch.float32)
    v_scalar = sum((v_means[k].mean(-1) if k == "surv" else (v_means[k] * hw_v).sum(-1)) for k in STREAMS)
    out = dict(
        lg=lg, vlg=vlg, v=v_means, v_scalar=v_scalar, a=pad[:, now], sw=sw,
        lp=logp(lg, pad[:, now], sw, net.floor, net.stick_n), f=bt["lit"][:, now],
        valid=valid, fade=fade, v_valid=v_valid, same_session=same_session,
        r=r, r_streams=r_streams, disc=disc_scalar, disc_streams=disc_streams,
        went=went, pref_r=pref_r, pref_std=pref_std, stuck=stuck_mask,
    )
    if return_hids:
        out["pi_hid"] = pi_hid
        out["v_hids"] = v_hids
    return out


@torch.no_grad()
def own_logits(net, bt, P):
    T = bt["pad"].shape[1] - P - 1
    ef = eff_buttons(bt, net.nb).unfold(1, EFF, 1)[:, P - EFF:P - EFF + T].transpose(-1, -2).flatten(-2)
    prev_s = bt["pad"][:, P - 1:P + T - 1, 0]
    h, prop, sp = unroll(net, bt, return_prop=True, return_spatial=True)
    h = h[:, P:P + T].float()
    sp_now = None if sp is None or sp[0] is None else (sp[0][:, P:P + T], None if sp[1] is None else sp[1][:, P:P + T])
    with torch.autocast(h.device.type, enabled=False):
        return net.act(h, ef, bt["since"][:, P:P + T], prev_s, prop[:, P:P + T], bt["sc"][:, P:P + T], spatial=sp_now)


@torch.no_grad()
def own_policy(net, bt, P):
    return probs(own_logits(net, bt, P), net.floor, net.stick_n)


def rl_loss_v6(net, th, bt, h, P, prices, lam=0.95, h_v_scale=0.05, h_pi_scale=0.05, paused=None, prop=None,
               spatial=None, *, ema_lg, ref_lg=None, return_q=False):
    """One-v6 Scale-Invariant Primal-Dual V-MPO + Decomposed Geometric-Timescale Critics + Embodied Respawn Continuity."""
    q = parts(net, th, bt, h, P, prices, paused=paused, h_v_scale=h_v_scale, h_pi_scale=h_pi_scale, prop=prop, spatial=spatial, return_hids=True)
    # Update ReDo activation EMAs for policy & critics (no extra forward pass)
    if net.training:
        with torch.no_grad():
            pm = q["pi_hid"].detach().float().abs().mean((0, 1))
            net.redo_pi_ema.copy_(pm if net.redo_pi_n == 0 else net.redo_pi_ema.lerp(pm, 0.02))
            net.redo_pi_n.add_(1)
            for k, head in (("obj", net.v_obj), ("surv", net.v_surv), ("pref", net.v_pref)):
                vm_h = q["v_hids"][k].detach().float().abs().mean((0, 1))
                head.redo_ema.copy_(vm_h if head.redo_n == 0 else head.redo_ema.lerp(vm_h, 0.02))
                head.redo_n.add_(1)

    T = q["lp"].shape[1]
    mu = bt["mu"][:, P:P + T].float()
    _, _, s_cur = policy(q["lg"].detach(), net.floor, net.stick_n)
    lmu = logp_probs(mu, q["a"], q["sw"], net.stick_n, s_sub=s_cur)
    logged = torch.isfinite(mu).all(-1) & (mu[..., :net.stick_n].sum(-1) > 0) & lmu.isfinite() & q["lp"].isfinite()
    valid = q["valid"] & logged
    v_valid = (valid | q["fade"])
    rho = torch.where(logged, (q["lp"].detach() - lmu).clamp(max=20).exp(), 0.0)
    vm, dm = valid.float(), (valid & q["f"]).float()
    vvm = v_valid.float()
    nv, nvv, nd = vm.sum().clamp(min=1.0), vvm.sum().clamp(min=1.0), dm.sum().clamp(min=1.0)
    has_clip = "clip" in bt
    near = bt["pg"] & ~bt["clip"] if has_clip else bt["pg"]
    free_sw = ~forced(mu[..., net.na])
    is_plan_sw = plan_sw(mu[..., net.na])
    free_sw_loss = free_sw & ~is_plan_sw
    free_w = torch.where(~free_sw, rho * valid, vm)

    # Decomposed geometric-timescale critics with DreamerV3 P5-P95 scale-invariant normalization
    l_v_total = torch.zeros((), device=h.device)
    a_norm, a_awr_norm, v_losses, v_means_log = {}, {}, {}, {}
    td_err_win = torch.zeros(h.shape[0], device=h.device, dtype=torch.float32)
    for s_idx, k in enumerate(STREAMS):
        vs_k, adv_k = vtrace_multi(q["v"][k].detach(), q["r_streams"][k], q["disc_streams"][k], rho * valid, lam=lam, fade=q["fade"])
        # Inside trust region: uncut lambda-return for own play (and confirmed clips for awr)
        _, adv_free = vtrace_multi(q["v"][k].detach(), q["r_streams"][k], q["disc_streams"][k], free_w, lam=lam, fade=q["fade"])
        adv_use = torch.where(near[:, None, None], adv_free, adv_k)
        adv_clip = torch.where((bt["pg"] | bt["clip"])[:, None, None], adv_free, adv_k) if has_clip and bt["clip"].any() else adv_use
        l_vk = (th.loss(q["vlg"][k][:, :-1], vs_k) * vvm[..., None]).sum() / (nvv * K_TAU)
        l_v_total = l_v_total + l_vk
        v_losses[k] = float(l_vk.detach())
        v_means_log[k] = float((q["v"][k][:, :-1].detach().mean(-1) * vm).sum() / nv)
        net.ret_scale.update(s_idx, vs_k, q["r_streams"][k], v_valid)
        sc_k = net.ret_scale.scale(s_idx)
        if sc_k is None:
            a_norm[k] = torch.zeros_like(q["r"])
            a_awr_norm[k] = torch.zeros_like(q["r"])
        else:
            sc_b = sc_k[None, None, :].clamp(min=1e-6)
            a_norm[k] = softcap(adv_use / sc_b, 4.0).mean(-1)
            a_awr_norm[k] = softcap(adv_clip / sc_b, 4.0).mean(-1)
            with torch.no_grad():
                td_k = ((vs_k - q["v"][k][:, :-1].detach()).abs() / sc_b).clamp(max=10.0).mean(-1)
                td_err_win = td_err_win + (td_k * vm).sum(1) / vm.sum(1).clamp(min=1.0)
    q["td_err_win"] = td_err_win / len(STREAMS)

    # Strict lexicographic V_obj priority
    adv_comb = lexicographic_advantage(a_norm["obj"], a_norm["surv"], a_norm["pref"])
    adv_awr = lexicographic_advantage(a_awr_norm["obj"], a_awr_norm["surv"], a_awr_norm["pref"])
    is_clip = bt["clip"][:, None].expand_as(q["sw"]) if has_clip else torch.zeros_like(q["sw"])
    adv_eff = torch.where(is_clip, adv_awr, adv_comb)

    # V-MPO E-step (top-50% advantage weighting with learned dual temperature eta)
    lg = q["lg"]
    dual = net.dual
    elig_base = (valid & q["f"]) & ((bt["pg"] | bt["clip"]) if has_clip else bt["pg"])[:, None]
    forced_bt = (~free_sw) & q["sw"] & (adv_eff > 1.5)
    elig_mask = elig_base & (free_sw_loss | (is_plan_sw & q["sw"]) | forced_bt)
    l_pi = torch.zeros((), device=lg.device)
    l_eta = torch.zeros((), device=lg.device)
    has_signal = bool(net.ret_scale.seen.any())
    n_top = 0
    if has_signal and int(elig_mask.sum()) >= 2:
        a_e = adv_eff[elig_mask]
        if float(a_e.std()) > 1e-8:
            med = a_e.median()
            top_m = a_e >= med
            if int(top_m.sum()) >= 1:
                a_top = a_e[top_m]
                n_top = int(top_m.sum())
                eta = dual.eta
                l_eta = eta * dual.eps_eta + eta * (torch.logsumexp(a_top / eta, dim=0) - math.log(n_top))
                iw_all = torch.where(free_sw, torch.ones_like(rho), rho.clamp(max=1.0))
                iw_top = iw_all[elig_mask][top_m]
                psi = F.softmax(a_top / eta.detach(), dim=0) * iw_top
                lp_cur = pure_logp_choice(lg, q["a"], q["sw"], free_sw_loss, stick_n=net.stick_n)
                l_pi = -(psi * lp_cur[elig_mask][top_m]).sum()

    # V-MPO M-step decoupled primal-dual KL trust regions (pure nats)
    kl_s, kl_b_sum, kl_sw, s0 = pure_kl_parts(ema_lg, lg, free_sw_loss, stick_n=net.stick_n)
    m_kl_s = (s0 * kl_s * dm).sum() / nd
    m_kl_b = (s0 * (kl_b_sum / max(net.nb, 1)) * dm).sum() / nd
    m_kl_sw = (kl_sw * dm).sum() / nd
    l_kl_p = dual.alpha_s.detach() * m_kl_s + dual.alpha_b.detach() * m_kl_b + dual.alpha_sw.detach() * m_kl_sw
    l_kl_d = (dual.alpha_s * (dual.eps_kl_s - m_kl_s.detach()) +
              dual.alpha_b * (dual.eps_kl_b - m_kl_b.detach()) +
              dual.alpha_sw * (dual.eps_kl_sw - m_kl_sw.detach()))

    # Retention KL tether to ref_lg (replayed / non-breakthrough states)
    l_ref_p = torch.zeros((), device=lg.device)
    l_ref_d = torch.zeros((), device=lg.device)
    m_kl_ref_full = torch.zeros((), device=lg.device)
    if ref_lg is not None:
        kl_ref_t = pure_kl_logits(ref_lg, lg, free_sw_loss, stick_n=net.stick_n)
        m_kl_ref_full = (kl_ref_t * dm).sum() / nd
        if "rp" in bt:
            keep_ref = bt["rp"][:, None] & (adv_eff <= 0.5) & ~is_clip
            free_ref = is_clip | (adv_eff > 1.25)
            ref_w = torch.where(keep_ref, torch.ones_like(kl_ref_t), torch.where(free_ref, torch.full_like(kl_ref_t, 0.05), torch.full_like(kl_ref_t, 0.35)))
            m_kl_ref = (kl_ref_t * ref_w * dm).sum() / nd
        else:
            m_kl_ref = m_kl_ref_full
        l_ref_p = dual.alpha_ref.detach() * m_kl_ref
        l_ref_d = dual.alpha_ref * (dual.eps_kl_ref - m_kl_ref.detach())

    # Primal-dual stick entropy target & natural resting-hand Bernoulli prior on buttons (replaces effort/press/hold/jerk/still/stuck/sunk/alive/btn_sparse!)
    p_s, p_b, p_sw = pure_policy(lg, stick_n=net.stick_n)
    ent_s = (p_sw.detach() * -(p_s * p_s.log()).sum(-1) * dm).sum() / (p_sw.detach() * dm).sum().clamp(min=1.0)
    h_tgt = dual.ent_frac * math.log(net.stick_n)
    l_ent_p = -dual.beta_ent.detach() * ent_s
    l_ent_d = dual.beta_ent * (ent_s.detach() - h_tgt)

    # Hinged multi-button mashing guard (H6 universal): penalizes ONLY excessive simultaneous multi-button mashing
    # above dual.btn_rest (0.30); NEVER squashes decisive single/dual action button presses or lifts idle buttons!
    btn_mash = F.relu(p_b.mean(-1) - dual.btn_rest)
    calm_m = (adv_eff <= 0.5).float() * dm
    m_kl_rest = (btn_mash * calm_m).sum() / calm_m.sum().clamp(min=1.0)
    l_btn_p = dual.beta_btn.detach() * m_kl_rest
    l_btn_d = dual.beta_btn * (dual.eps_btn_prior - m_kl_rest.detach())

    loss = l_v_total + l_pi + l_eta + l_kl_p + l_kl_d + l_ref_p + l_ref_d + l_ent_p + l_ent_d + l_btn_p + l_btn_d

    with torch.no_grad():
        st = {
            "v_loss": float(l_v_total), "v_obj_loss": v_losses["obj"], "v_surv_loss": v_losses["surv"], "v_pref_loss": v_losses["pref"],
            "v_obj": v_means_log["obj"], "v_surv": v_means_log["surv"], "v_pref": v_means_log["pref"],
            "v_mean": float((q["v_scalar"][:, :-1] * vm).sum() / nv),
            "pg_loss": float(l_pi), "eta_loss": float(l_eta), "top_n": float(n_top),
            "ent": float(ent_s), "kl": float(m_kl_s + m_kl_b * net.nb + m_kl_sw),
            "kl_s": float(m_kl_s), "kl_b": float(m_kl_b), "kl_sw": float(m_kl_sw),
            "kl_base": float(m_kl_ref_full), "kl_rest": float(m_kl_rest),
            "eta": float(dual.eta), "alpha_s": float(dual.alpha_s), "alpha_b": float(dual.alpha_b),
            "alpha_sw": float(dual.alpha_sw), "alpha_ref": float(dual.alpha_ref),
            "beta_ent": float(dual.beta_ent), "beta_btn": float(dual.beta_btn),
            "rho_mean": float((rho * dm).sum() / nd), "r_sum": float((q["r"] * vm).sum()),
            "p_still": float((p_s[..., net.still_cell] * dm).sum() / nd),
            "btn_mean": float((p_b.mean(-1) * dm).sum() / nd),
            "btn_max": float((p_b.max(-1).values * dm).sum() / nd),
            "decisions": float(dm.sum()),
            "adv_sd_batch": float(adv_eff[elig_mask].std()) if int(elig_mask.sum()) > 1 else 0.0,
            "stuck_rate": float((q["stuck"].float() * vm).sum() / nv),
            "went": float((q["went"] * vm).sum() / nv) * 600,
            "went_abs": float((q["went"].abs() * vm).sum() / nv) * 600,
        }
    return (loss, st, q) if return_q else (loss, st)


def rl_loss_v7(net, th, bt, h, P, prices, lam=0.95, h_v_scale=0.05, h_pi_scale=0.05, paused=None, prop=None,
               spatial=None, *, ema_lg, ref_lg=None, action_mask=None,
               spo_eps=0.2, btn_rest_min=0.005, btn_rest_max=0.95, p_rest=0.05,
               p_excess=0.15, p_min=0.03, w_viab=0.30,
               obj_boost=8.0, return_q=False):
    """One-v7 Monotonic Two-Sided Factored Off-Policy SPO + Decomposed Geometric-Timescale Critics
    + Per-State Advantage-Gated Natural Human-Hand Control (H1-H7 universal, zero game constants).

    Fixes all 4 One-v6 multi-leg regression modes:
      1. Signed, zero-centered advantages with Simple Policy Optimization (SPO, Xie et al. 2024)
         actively push bad actions DOWN (`A < 0`) as well as reinforcing good actions (`A > 0`),
         eliminating the 32x positive-only rare-button cloning bias of top-50% V-MPO.
      2. Exact per-factor importance sampling (`rho_s`, per-button `rho_b`, `rho_sw`) and
         NB-invariant factored V-trace `rho_vt` eliminate 11-way product collapse.
      3. Forced exploration bursts (`DRAWN`/`HELD`) are masked out of `eff` button history and
         blocked from routine cloning (updating only on `|A| > 1.5` breakthroughs/disasters with
         `w_is <= 1.0`); `PLAN_SW` interrupts keep exact 0.0 gradient on the `sw` head.
      4. Per-state advantage-gated resting-hand Bernoulli KL prior (`A <= 0` and `sum(p_b) > 1.0`,
         with non-sleeping floor `btn_rest_min`) kills localized multi-button explosions while
         leaving `A > 0` decisive action presses 100% unpenalized.
    """
    q = parts(net, th, bt, h, P, prices, paused=paused, h_v_scale=h_v_scale, h_pi_scale=h_pi_scale, prop=prop, spatial=spatial, return_hids=True)
    if net.training:
        with torch.no_grad():
            pm = q["pi_hid"].detach().float().abs().mean((0, 1))
            net.redo_pi_ema.copy_(pm if net.redo_pi_n == 0 else net.redo_pi_ema.lerp(pm, 0.02))
            net.redo_pi_n.add_(1)
            for k, head in (("obj", net.v_obj), ("surv", net.v_surv), ("pref", net.v_pref)):
                vm_h = q["v_hids"][k].detach().float().abs().mean((0, 1))
                head.redo_ema.copy_(vm_h if head.redo_n == 0 else head.redo_ema.lerp(vm_h, 0.02))
                head.redo_n.add_(1)

    T = q["lp"].shape[1]
    lg = q["lg"]
    sw = q["sw"]
    s_idx = q["a"][..., 0].long().clamp(0, net.stick_n - 1)
    bits_bool = q["a"][..., 1:1 + net.nb] > 0
    bits_f = bits_bool.float()
    mu = bt["mu"][:, P:P + T].float()
    free_sw = ~forced(mu[..., net.na])
    is_plan_sw = plan_sw(mu[..., net.na])
    free_sw_loss = free_sw & ~is_plan_sw

    with torch.no_grad():
        p_s_cur, p_b_cur, p_sw_cur = policy(lg.detach(), net.floor, net.stick_n)
        p_s_ema, p_b_ema, p_sw_ema = policy(ema_lg.detach(), net.floor, net.stick_n)
        mu_s = mu[..., :net.stick_n].clamp(min=1e-6)
        mu_b = mu[..., net.stick_n:net.na].clamp(1e-6, 1.0 - 1e-6)
        mu_sw_raw = mu[..., net.na]
        mu_sw_cur = torch.where(is_plan_sw, p_sw_cur, mu_sw_raw.clamp(1e-6, 1.0 - 1e-6))
        mu_sw_ema = torch.where(is_plan_sw, p_sw_ema, mu_sw_raw.clamp(1e-6, 1.0 - 1e-6))
        logged = torch.isfinite(mu).all(-1) & (mu[..., :net.stick_n].sum(-1) > 0) & q["lp"].isfinite()

        # Factored V-trace log-ratio (NB-invariant mean over buttons prevents 2-button shift from collapsing credit horizon)
        p_s_cur_a = p_s_cur.clamp(min=1e-6).gather(-1, s_idx.unsqueeze(-1)).squeeze(-1)
        mu_s_a = mu_s.gather(-1, s_idx.unsqueeze(-1)).squeeze(-1)
        l_rs_cur = p_s_cur_a.log() - mu_s_a.log()
        if net.nb > 0:
            p_b_cur_a = torch.where(bits_bool, p_b_cur, 1.0 - p_b_cur).clamp(min=1e-6)
            mu_b_a = torch.where(bits_bool, mu_b, 1.0 - mu_b).clamp(min=1e-6)
            l_rb_cur = p_b_cur_a.log() - mu_b_a.log()
            l_rb_mean = l_rb_cur.mean(-1)
        else:
            mu_b_a = torch.ones_like(mu_b)
            l_rb_mean = torch.zeros_like(l_rs_cur)
        p_sw_cur_a = torch.where(sw, p_sw_cur, 1.0 - p_sw_cur).clamp(min=1e-6)
        mu_sw_cur_a = torch.where(sw, mu_sw_cur, 1.0 - mu_sw_cur).clamp(min=1e-6)
        l_rsw_cur = torch.where(free_sw_loss, p_sw_cur_a.log() - mu_sw_cur_a.log(), torch.zeros_like(l_rs_cur))
        log_rho_vt = l_rsw_cur + torch.where(sw, l_rs_cur + l_rb_mean, torch.zeros_like(l_rs_cur))
        rho_vt = torch.where(logged & log_rho_vt.isfinite(), log_rho_vt.clamp(-20.0, 20.0).exp(), torch.zeros_like(log_rho_vt))

        # Exact per-factor off-policy IS weights from taped behavior `mu` to proximal `ema`
        p_s_ema_a = p_s_ema.clamp(min=1e-6).gather(-1, s_idx.unsqueeze(-1)).squeeze(-1)
        rho_s_ema = torch.where(logged, (p_s_ema_a / mu_s_a).clamp(0.0, 20.0), torch.zeros_like(l_rs_cur))
        if net.nb > 0:
            p_b_ema_a = torch.where(bits_bool, p_b_ema, 1.0 - p_b_ema).clamp(min=1e-6)
            rho_b_ema = torch.where(logged[..., None], (p_b_ema_a / mu_b_a).clamp(0.0, 20.0), torch.zeros_like(mu_b))
        else:
            rho_b_ema = torch.zeros_like(mu_b)
        p_sw_ema_a = torch.where(sw, p_sw_ema, 1.0 - p_sw_ema).clamp(min=1e-6)
        mu_sw_ema_a = torch.where(sw, mu_sw_ema, 1.0 - mu_sw_ema).clamp(min=1e-6)
        rho_sw_ema = torch.where(logged & free_sw_loss, (p_sw_ema_a / mu_sw_ema_a).clamp(0.0, 20.0), torch.zeros_like(l_rs_cur))

    valid = q["valid"] & logged
    v_valid = valid | q["fade"]
    vm, dm = valid.float(), (valid & q["f"]).float()
    vvm = v_valid.float()
    nv, nvv, nd = vm.sum().clamp(min=1.0), vvm.sum().clamp(min=1.0), dm.sum().clamp(min=1.0)
    has_clip = "clip" in bt
    near = bt["pg"] & ~bt["clip"] if has_clip else bt["pg"]
    free_w = torch.where(~free_sw, rho_vt * valid, vm)

    l_v_total = torch.zeros((), device=h.device)
    a_norm, a_awr_norm, v_losses, v_means_log = {}, {}, {}, {}
    td_err_win = torch.zeros(h.shape[0], device=h.device, dtype=torch.float32)
    td_err_tok = torch.zeros(h.shape[0], T, device=h.device, dtype=torch.float32)
    hw_t = torch.tensor(HORIZON_W, device=h.device, dtype=torch.float32)
    for s_idx_i, k in enumerate(STREAMS):
        vs_k, adv_k = vtrace_multi(q["v"][k].detach(), q["r_streams"][k], q["disc_streams"][k], rho_vt * valid, lam=lam, fade=q["fade"])
        _, adv_free = vtrace_multi(q["v"][k].detach(), q["r_streams"][k], q["disc_streams"][k], free_w, lam=lam, fade=q["fade"])
        adv_use = torch.where(near[:, None, None], adv_free, adv_k)
        adv_clip = torch.where((bt["pg"] | bt["clip"])[:, None, None], adv_free, adv_k) if has_clip and bt["clip"].any() else adv_use
        tau_s = STREAM_TAU.get(k, 0.5)
        v_ce = th.loss(q["vlg"][k][:, :-1], vs_k)
        if tau_s != 0.5:
            w_exp = torch.where(vs_k > q["v"][k][:, :-1].detach(), tau_s, 1.0 - tau_s) * 2.0
            v_ce = v_ce * w_exp
        l_vk = (v_ce * vvm[..., None]).sum() / (nvv * K_TAU)
        l_v_total = l_v_total + l_vk
        v_losses[k] = float(l_vk.detach())
        v_means_log[k] = float((q["v"][k][:, :-1].detach().mean(-1) * vm).sum() / nv)
        net.ret_scale.update(s_idx_i, vs_k, q["r_streams"][k], v_valid)
        sc_k = net.ret_scale.scale(s_idx_i)
        if sc_k is None:
            a_norm[k] = torch.zeros_like(q["r"])
            a_awr_norm[k] = torch.zeros_like(q["r"])
        else:
            sc_b = sc_k[None, None, :].clamp(min=1e-6)
            if k == "surv":
                a_norm[k] = softcap(adv_use / sc_b, 4.0).mean(-1)
                a_awr_norm[k] = softcap(adv_clip / sc_b, 4.0).mean(-1)
            else:
                a_norm[k] = (softcap(adv_use / sc_b, 4.0) * hw_t).sum(-1)
                a_awr_norm[k] = (softcap(adv_clip / sc_b, 4.0) * hw_t).sum(-1)
            with torch.no_grad():
                td_k = ((vs_k - q["v"][k][:, :-1].detach()).abs() / sc_b).clamp(max=10.0).mean(-1)
                td_err_tok = td_err_tok + td_k
                td_err_win = td_err_win + (td_k * vm).sum(1) / vm.sum(1).clamp(min=1.0)
    q["td_err_win"] = td_err_win / len(STREAMS)
    q["td_err_tok"] = td_err_tok / len(STREAMS)

    # Strict lexicographic V_obj priority
    adv_comb = lexicographic_advantage(a_norm["obj"], a_norm["surv"], a_norm["pref"])
    adv_awr = lexicographic_advantage(a_awr_norm["obj"], a_awr_norm["surv"], a_awr_norm["pref"])
    is_clip = bt["clip"][:, None].expand_as(sw) if has_clip else torch.zeros_like(sw)
    adv_eff = torch.where(is_clip, adv_awr, adv_comb).detach()
    q["adv_eff"] = adv_eff
    q["dm"] = dm

    # Two-sided zero-centered factored off-policy SPO
    dual = net.dual
    elig_base = (valid & q["f"]) & ((bt["pg"] | bt["clip"]) if has_clip else bt["pg"])[:, None]
    elig_sw = elig_base & free_sw_loss
    elig_pad_norm = elig_base & (free_sw_loss | is_plan_sw) & sw

    l_pi = torch.zeros((), device=lg.device)
    l_pi_s = torch.zeros((), device=lg.device)
    l_pi_b = torch.zeros((), device=lg.device)
    l_pi_sw = torch.zeros((), device=lg.device)
    a_hat = torch.zeros_like(adv_eff)
    a_ref_norm = torch.zeros_like(adv_eff)
    has_signal = bool(net.ret_scale.seen.any())

    with torch.no_grad():
        def _norm_adv(mask):
            if int(mask.sum()) >= 2 and float(adv_eff[mask].std()) > 1e-6:
                a_b = adv_eff[mask]
                return ((adv_eff - a_b.mean()) / a_b.std().clamp(min=0.02)).clamp(-4.0, 4.0)
            return adv_eff.clamp(-4.0, 4.0)

        if has_signal:
            a_hat_pad = _norm_adv(elig_pad_norm & ~is_clip)
            a_hat_sw = _norm_adv(elig_sw & ~is_clip)
            a_ref_norm = _norm_adv((valid & q["f"]) & ~is_clip)
        else:
            a_hat_pad = torch.zeros_like(adv_eff)
            a_hat_sw = torch.zeros_like(adv_eff)

    forced_bt = (~free_sw) & sw & (a_hat_pad.abs() > 1.5)
    elig_pad = elig_pad_norm | (elig_base & forced_bt)
    elig_any = elig_sw | elig_pad

    n_pos, n_neg = 0, 0
    if has_signal and int(elig_any.sum()) >= 1:
        with torch.no_grad():
            a_obj_eff = torch.where(is_clip, a_awr_norm["obj"], a_norm["obj"]).detach()
            # Universal H6 positive-objective saliency: real positive objective wins (SM64 stars, Doom frags)
            # are never drowned 300:1 inside flat non-objective ticks; 1.0 everywhere when no win occurred.
            w_obj = 1.0 + float(obj_boost) * a_obj_eff.clamp(min=0.0, max=1.0)
            w_pad_m = elig_pad.float() * w_obj
            w_sw_m = elig_sw.float() * w_obj
            n_pad = w_pad_m.sum().clamp(min=1.0)
            n_sw = w_sw_m.sum().clamp(min=1.0)
            a_hat = torch.where(elig_pad, a_hat_pad, a_hat_sw)
            n_pos = int((elig_any & (a_hat > 0)).sum())
            n_neg = int((elig_any & (a_hat < 0)).sum())

        # 1. Stick factor (on sw=True eligible ticks; exact per-decision mean, invariant to p_sw across games!)
        lp_s_cur = F.log_softmax(lg[..., :net.stick_n].float(), dim=-1).gather(-1, s_idx.unsqueeze(-1)).squeeze(-1)
        lp_s_ema = F.log_softmax(ema_lg[..., :net.stick_n].detach().float(), dim=-1).gather(-1, s_idx.unsqueeze(-1)).squeeze(-1)
        r_s = (lp_s_cur - lp_s_ema).clamp(-2.5, 2.5).exp()
        w_s = torch.where(free_sw, rho_s_ema.clamp(max=2.0), rho_s_ema.clamp(max=1.0))
        l_pi_s = -(w_s * spo_objective(r_s, a_hat_pad, spo_eps) * w_pad_m).sum() / n_pad

        # 2. Per-button factors (separate ratio per button -> zero 11-way collapse!)
        if net.nb > 0:
            lp_b_cur = -F.binary_cross_entropy_with_logits(lg[..., net.stick_n:net.na].float(), bits_f, reduction="none")
            lp_b_ema = -F.binary_cross_entropy_with_logits(ema_lg[..., net.stick_n:net.na].detach().float(), bits_f, reduction="none")
            r_b = (lp_b_cur - lp_b_ema).clamp(-2.5, 2.5).exp()
            w_b = torch.where(free_sw[..., None], rho_b_ema.clamp(max=2.0), rho_b_ema.clamp(max=1.0))
            l_pi_b = -(w_b * spo_objective(r_b, a_hat_pad[..., None], spo_eps) * w_pad_m[..., None]).sum() / n_pad

        # 3. Switch factor (strictly on free_sw_loss -> exact 0.0 grad on PLAN_SW & forced bursts!)
        lp_sw_cur = -F.binary_cross_entropy_with_logits(lg[..., net.na].float(), sw.float(), reduction="none")
        lp_sw_ema = -F.binary_cross_entropy_with_logits(ema_lg[..., net.na].detach().float(), sw.float(), reduction="none")
        r_sw = (lp_sw_cur - lp_sw_ema).clamp(-2.5, 2.5).exp()
        w_sw = rho_sw_ema.clamp(max=2.0)
        l_pi_sw = -(w_sw * spo_objective(r_sw, a_hat_sw, spo_eps) * w_sw_m).sum() / n_sw

        l_pi = l_pi_s + l_pi_b + l_pi_sw
    q["a_hat"] = a_hat

    # Decoupled primal-dual KL trust regions (SPO already provides proximal trust region; duals tighten on excess)
    kl_s, kl_b_sum, kl_sw, s0 = pure_kl_parts(ema_lg, lg, free_sw_loss, stick_n=net.stick_n)
    n_s0 = (s0 * dm).sum().clamp(min=1.0)
    m_kl_s = (s0 * kl_s * dm).sum() / nd
    m_kl_b = (s0 * (kl_b_sum / max(net.nb, 1)) * dm).sum() / nd
    m_kl_sw = (kl_sw * dm).sum() / nd
    l_kl_p = dual.alpha_s.detach() * m_kl_s + dual.alpha_b.detach() * (m_kl_b * max(net.nb, 1)) + dual.alpha_sw.detach() * m_kl_sw
    l_kl_d = (dual.alpha_s * (dual.eps_kl_s - m_kl_s.detach()) +
              dual.alpha_b * (dual.eps_kl_b - m_kl_b.detach()) +
              dual.alpha_sw * (dual.eps_kl_sw - m_kl_sw.detach()))

    # Primal-dual stick entropy target & policy probabilities
    p_s, p_b, p_sw = pure_policy(lg, stick_n=net.stick_n)
    ent_s = (p_sw.detach() * -(p_s * p_s.log()).sum(-1) * dm).sum() / (p_sw.detach() * dm).sum().clamp(min=1.0)
    h_tgt = dual.ent_frac * math.log(net.stick_n)
    l_ent_p = -dual.beta_ent.detach() * ent_s
    l_ent_d = dual.beta_ent * (ent_s.detach() - h_tgt)

    # Per-state advantage-gated button anti-spam + symmetric log-odds anti-extinction floor (H6 universal):
    # 1. Excess-duty anti-spam on calm (A <= 0) states ONLY using reverse KL(Bern(p_excess) || Bern(p_b)) gated to
    #    p_b > p_excess (0.15): exact 0.0 value & grad at p_b <= 0.15 (C^1 smooth), while d/dz = (p_b - p_excess) stays
    #    non-vanishing (~0.85) even on saturated spam buttons (p=0.997, z=+6), matching l_ref_p/l_kl_p units!
    #    Gated by max(excess_duty, over_rest_clean) WITHOUT sparing is_top1: high-duty spam buttons never drag an
    #    innocent sparse button down via sum>1, while true localized multi-button chords still get full suppression.
    # 2. Log-odds anti-extinction viability floor across active (action_mask) buttons: fires ONLY when a button's
    #    decision-weighted batch mean p_b_bar < p_min (exact 0.000 when >= p_min!), using logsigmoid(z_b) on sub-floor
    #    states so gradients stay non-vanishing (~1.0) even at p=0.0002 (logit -8.5) without boosting states >= p_min.
    calm_m = (adv_eff <= 0.0).float() * dm
    am_btn = None
    spam_w = None
    if net.nb > 0:
        z_b = lg[..., net.stick_n:net.na].float()
        p_b_bar = (s0[..., None] * p_b * dm[..., None]).sum((0, 1)) / n_s0
        lp_e1, lp_e0 = math.log(p_excess), math.log(1.0 - p_excess)
        kl_b_e = p_excess * (lp_e1 - F.logsigmoid(z_b)) + (1.0 - p_excess) * (lp_e0 - F.logsigmoid(-z_b))
        kl_b_e = torch.where(p_b > p_excess, kl_b_e, torch.zeros_like(kl_b_e))
        excess_duty = ((p_b_bar.detach() - p_excess) / 0.10).clamp(0.0, 1.0)
        # Non-spam button sum > 1.5 allows normal 2-button plays (e.g. jump+camera, strafe+fire) while killing 3+ button chords!
        non_spam_sum = (p_b.detach() * (1.0 - excess_duty[None, None, :])).sum(-1)
        over_rest = ((non_spam_sum - 1.5) / 0.5).clamp(0.0, 1.0)
        spam_w = torch.maximum(excess_duty[None, None, :], over_rest[..., None])
        rest_state = (kl_b_e * spam_w).sum(-1)
        m_kl_rest = (s0 * rest_state * calm_m).sum() / n_s0
        w_btn_cap = max(float(btn_rest_min), float(btn_rest_max))
        w_btn_rest = (dual.beta_btn.detach() * (w_btn_cap / max(float(dual.BETA_BTN_MAX), 1e-6))).clamp(min=float(btn_rest_min), max=w_btn_cap)
        l_btn_p = w_btn_rest * m_kl_rest
        l_btn_d = dual.beta_btn * (dual.eps_btn_prior - m_kl_rest.detach())

        am_btn = torch.ones(net.nb, device=lg.device, dtype=torch.float32) if action_mask is None else torch.as_tensor(action_mask, device=lg.device, dtype=torch.float32)
        if float(w_viab) > 0.0 and float(p_min) > 0.0:
            log_p_min = math.log(float(p_min))
            deficit = torch.tanh(F.relu(log_p_min - torch.log(p_b_bar.detach().clamp(min=1e-6))))
            state_def = F.relu(log_p_min - F.logsigmoid(z_b))
            m_state_def = (s0[..., None] * state_def * dm[..., None]).sum((0, 1)) / n_s0
            l_btn_viab = float(w_viab) * (deficit * m_state_def * am_btn).sum()
        else:
            l_btn_viab = torch.zeros((), device=lg.device)
    else:
        m_kl_rest = torch.zeros((), device=lg.device)
        l_btn_p = torch.zeros((), device=lg.device)
        l_btn_d = torch.zeros((), device=lg.device)
        l_btn_viab = torch.zeros((), device=lg.device)

    # Retention KL tether to ref_lg (replayed / non-breakthrough states):
    # Retains 100% of stick navigation, switch timing, A>0 decisions, and healthy buttons, while never dragging an
    # extinct active button back below viability or dragging a calm-state (A<=0) spamming button back into spam.
    l_ref_p = torch.zeros((), device=lg.device)
    l_ref_d = torch.zeros((), device=lg.device)
    m_kl_ref_full = torch.zeros((), device=lg.device)
    if ref_lg is not None:
        ref_p_s, ref_p_b, ref_p_sw = pure_policy(ref_lg.detach(), stick_n=net.stick_n)
        kl_ref_s = (ref_p_s * (ref_p_s.log() - F.log_softmax(lg[..., :net.stick_n].float(), dim=-1))).sum(-1)
        z_sw = lg[..., net.na].float()
        kl_ref_sw = torch.where(
            free_sw_loss,
            ref_p_sw * (ref_p_sw.log() - F.logsigmoid(z_sw)) + (1.0 - ref_p_sw) * ((1.0 - ref_p_sw).log() - F.logsigmoid(-z_sw)),
            torch.zeros_like(kl_ref_s),
        )
        if net.nb > 0:
            z_b = lg[..., net.stick_n:net.na].float()
            kl_ref_b_el = ref_p_b * (ref_p_b.log() - F.logsigmoid(z_b)) + (1.0 - ref_p_b) * ((1.0 - ref_p_b).log() - F.logsigmoid(-z_b))
            kl_ref_full_t = kl_ref_sw + ref_p_sw * (kl_ref_s + kl_ref_b_el.sum(-1))
            # Release ONLY sick ref buttons moving in the healing direction (reviving from extinction or dropping from excess spam)
            heal_ext = (am_btn[None, None, :] > 0.5) & (ref_p_b < float(p_min)) & (p_b.detach() > ref_p_b) & (p_b.detach() <= 0.10)
            heal_spam = (spam_w > 0.0) & (ref_p_b > float(p_excess)) & (p_b.detach() < ref_p_b)
            kl_ref_b_keep = torch.where(heal_ext | heal_spam, torch.zeros_like(kl_ref_b_el), kl_ref_b_el)
            kl_ref_t = kl_ref_sw + ref_p_sw * (kl_ref_s + kl_ref_b_keep.sum(-1))
        else:
            kl_ref_full_t = kl_ref_sw + ref_p_sw * kl_ref_s
            kl_ref_t = kl_ref_full_t
        m_kl_ref_full = (kl_ref_full_t * dm).sum() / nd
        free_ref_frac = 0.0
        if "rp" in bt and bool(bt["rp"].any()):
            free_ref = is_clip | (a_ref_norm.abs() > 1.0) | ~bt["rp"][:, None]
            keep_ref = bt["rp"][:, None] & ~free_ref
        else:
            free_ref = is_clip | (a_ref_norm.abs() > 1.0)
            keep_ref = ~free_ref
        free_ref_frac = float((free_ref.float() * dm).sum() / nd)
        ref_w = torch.where(keep_ref, torch.ones_like(kl_ref_t), torch.full_like(kl_ref_t, 0.05))
        ref_m = ref_w * dm
        m_kl_ref = (kl_ref_t * ref_m).sum() / ref_m.sum().clamp(min=1.0)
        l_ref_p = dual.alpha_ref.detach() * m_kl_ref
        l_ref_d = dual.alpha_ref * (dual.eps_kl_ref - m_kl_ref.detach())
    else:
        free_ref_frac = 0.0

    loss = l_v_total + l_pi + l_kl_p + l_kl_d + l_ref_p + l_ref_d + l_ent_p + l_ent_d + l_btn_p + l_btn_d + l_btn_viab

    with torch.no_grad():
        st = {
            "v_loss": float(l_v_total), "v_obj_loss": v_losses["obj"], "v_surv_loss": v_losses["surv"], "v_pref_loss": v_losses["pref"],
            "v_obj": v_means_log["obj"], "v_surv": v_means_log["surv"], "v_pref": v_means_log["pref"],
            "v_mean": float((q["v_scalar"][:, :-1] * vm).sum() / nv),
            "pg_loss": float(l_pi), "pg_s": float(l_pi_s), "pg_b": float(l_pi_b), "pg_sw": float(l_pi_sw),
            "pos_n": float(n_pos), "neg_n": float(n_neg), "top_n": float(n_pos + n_neg),
            "ent": float(ent_s), "kl": float(m_kl_s + m_kl_b * net.nb + m_kl_sw),
            "kl_s": float(m_kl_s), "kl_b": float(m_kl_b), "kl_sw": float(m_kl_sw),
            "kl_base": float(m_kl_ref_full), "free_ref_frac": float(free_ref_frac), "kl_rest": float(m_kl_rest), "btn_viab": float(l_btn_viab),
            "eta": float(dual.eta), "alpha_s": float(dual.alpha_s), "alpha_b": float(dual.alpha_b),
            "alpha_sw": float(dual.alpha_sw), "alpha_ref": float(dual.alpha_ref),
            "beta_ent": float(dual.beta_ent), "beta_btn": float(dual.beta_btn),
            "rho_mean": float((rho_vt * dm).sum() / nd),
            "rho_s_mean": float((rho_s_ema * elig_pad.float()).sum() / elig_pad.float().sum().clamp(min=1.0)),
            "rho_b_mean": float((rho_b_ema.mean(-1) * elig_pad.float()).sum() / elig_pad.float().sum().clamp(min=1.0)) if net.nb > 0 else 1.0,
            "r_sum": float((q["r"] * vm).sum()),
            "p_still": float((p_s[..., net.still_cell] * dm).sum() / nd),
            "btn_mean": float((p_b.mean(-1) * dm).sum() / nd) if net.nb > 0 else 0.0,
            "btn_sum": float((p_b.sum(-1) * dm).sum() / nd) if net.nb > 0 else 0.0,
            "btn_max": float((p_b.max(-1).values * dm).sum() / nd) if net.nb > 0 else 0.0,
            "decisions": float(dm.sum()),
            "adv_sd_batch": float(adv_eff[elig_any].std()) if int(elig_any.sum()) > 1 else 0.0,
            "stuck_rate": float((q["stuck"].float() * vm).sum() / nv),
            "went": float((q["went"] * vm).sum() / nv) * 600,
            "went_abs": float((q["went"].abs() * vm).sum() / nv) * 600,
        }
    return (loss, st, q) if return_q else (loss, st)


def pi_distill_loss(net, th, h, lg, bt, P, *, valid_mask=None, spatial=None, action_mask=None,
                    n_samples=64, snr_min=1.5, plan_scale=1.0, weight=0.5, gen=None):
    """Gumbel-MuZero Policy-Iteration Distillation (H1-H7 clean).

    On sampled high-SNR states (`snr >= snr_min`) in the learner batch, computes
    `lg_improve = net.plan(...)` under `no_grad()` and minimizes confidence-weighted
    pure-nat forward KL `tanh(snr / 2.0) * KL(pi_improve || pi_cur)` on stick & action
    buttons ONLY (exact 0.0 grad on `sw`, `roll`, and `q_ens`).
    """
    zero = lg.sum() * 0.0
    if weight <= 0.0 or getattr(net, "search", None) is None:
        return zero, {}
    dev = lg.device
    B, T = lg.shape[:2]
    vm = (bt["lit"][:, P:P + T] & bt["ok"][:, P:P + T]) if valid_mask is None else valid_mask.bool()
    bi, ti = torch.nonzero(vm, as_tuple=True)
    if len(bi) == 0:
        return zero, {}
    n_pick = min(int(n_samples), len(bi))
    if len(bi) > n_pick:
        perm = torch.randperm(len(bi), device=dev, generator=gen)[:n_pick]
        bi, ti = bi[perm], ti[perm]

    with torch.no_grad():
        if hasattr(net.search, "invalidate"):
            net.search.invalidate()
        h_sel = h[bi, P + ti].detach()
        lg_sel_d = lg[bi, ti].detach()
        sp_sel = None if spatial is None or spatial[0] is None else (
            spatial[0][bi, P + ti].detach(),
            None if spatial[1] is None else spatial[1][bi, P + ti].detach(),
        )
        lg_imp, p_info = net.plan(
            h_sel, lg_sel_d, th, sc=None, spatial=sp_sel,
            action_mask=action_mask, plan_scale=plan_scale, enable_cg=False,
        )
    snr = p_info.get("snr")
    if snr is None:
        return zero, {}
    conf = snr >= float(snr_min)
    w_conf = torch.tanh(snr / 2.0) * conf.float()
    with torch.autocast(dev.type, enabled=False):
        lg_sel = lg[bi, ti]
        p0, b0, _ = pure_policy(lg_imp.detach(), net.stick_n)
        lp1_s = F.log_softmax(lg_sel[..., :net.stick_n].float(), dim=-1)
        kl_s = (p0 * (p0.log() - lp1_s)).sum(-1)
        if net.nb > 0:
            z1_b = lg_sel[..., net.stick_n:net.na].float()
            kl_b_el = b0 * (b0.log() - F.logsigmoid(z1_b)) + (1.0 - b0) * ((1.0 - b0).log() - F.logsigmoid(-z1_b))
            if action_mask is not None:
                am = torch.as_tensor(action_mask, device=dev, dtype=torch.float32)
                kl_b_el = kl_b_el * am[None]
            kl_b = kl_b_el.sum(-1)
        else:
            kl_b = torch.zeros_like(kl_s)
        kl_tot = kl_s + kl_b
        loss = float(weight) * (w_conf * kl_tot).sum() / max(len(snr), 1)

    with torch.no_grad():
        n_c = conf.float().sum()
        st = {
            "distill_loss": float(loss.detach()),
            "distill_frac": float(conf.float().mean()),
            "distill_snr": float(snr.mean()),
            "distill_kl": float((kl_tot.detach() * conf.float()).sum() / n_c.clamp(min=1.0)) if int(n_c) > 0 else 0.0,
        }
    return loss, st


def dream_loss_v7(net, th, h, bt, P, q_out, *, ema_lg=None, spatial=None, action_mask=None,
                  n_roots=32, n_branches=4, horizon=16, beta_ep=1.0, beta_dyn=0.15,
                  w_haz=0.5, spo_eps=0.2, weight=0.08, gen=None):
    """H3-Clean World-Model Latent Imagination Practice (2-ply 16-tick unrolls, M-branch LOO baseline,
    pessimistic LCB scoring via EpistemicQEnsemble + out survival hazards).

    - Starts from real decision states prioritized by pixel-sensed TD error, epistemic uncertainty,
      and confirmed frontier/`kept` clips (ZERO telemetry — H1).
    - Rolls `net.roll` strictly under `no_grad()` so world-model dynamics (`f16/c16`) are NEVER
      destabilized by RL gradients (Legs 9-11 lesson).
    - Leave-one-out multi-branch baseline across `M` futures per root gives EXACT 0.0 push when
      `roll` is action-blind and zero positive-only button bias (`sum_m A_dream[i, m] == 0`).
    - Pessimistic LCB (`Q_mean - beta_ep * Q_std`) actively rejects high-variance OOD hallucinations.
    """
    lg = q_out["lg"]
    zero = lg.sum() * 0.0
    M = int(n_branches)
    if weight <= 0.0 or M < 2 or horizon < 2:
        return zero, {}
    dev = lg.device
    B, T = lg.shape[:2]
    vm = (q_out["valid"] & q_out["f"])
    n_avail = int(vm.sum())
    if n_avail == 0:
        return zero, {}

    R = min(int(n_roots), n_avail)
    with torch.no_grad():
        td_tok = q_out.get("td_err_tok", torch.zeros(B, T, device=dev))
        ep_tok = q_out.get("pref_std", torch.zeros(B, T, device=dev))
        clip_w = bt["clip"][:, None].float().expand(B, T) if "clip" in bt else torch.zeros(B, T, device=dev)
        prio = (0.25 + td_tok.detach().float() + 0.5 * ep_tok.detach().float() + 1.5 * clip_w).clamp(min=0.05) * vm.float()
        flat_idx = torch.multinomial(prio.reshape(-1), R, replacement=False, generator=gen)
        bi, ti = flat_idx // T, flat_idx % T

    am = torch.ones(net.nb, dtype=torch.bool, device=dev) if (action_mask is None or net.nb == 0) else torch.as_tensor(action_mask, dtype=torch.bool, device=dev)
    lg0 = lg[bi, ti]  # [R, na+1], requires_grad=True on pi
    ema_lg0 = None if ema_lg is None else ema_lg[bi, ti].detach()
    h1 = max(1, int(horizon) // 2)
    h2 = max(1, int(horizon) - h1)

    with torch.no_grad():
        h0 = h[bi, P + ti].detach().float()
        sc0 = bt["sc"][bi, P + ti].detach()
        sp0 = None if spatial is None or spatial[0] is None else (
            spatial[0][bi, P + ti].detach(),
            None if spatial[1] is None else spatial[1][bi, P + ti].detach(),
        )
        p1_s, p1_b, _ = policy(lg0.detach(), net.floor, net.stick_n)
        s1_idx = torch.multinomial(p1_s, M, replacement=True, generator=gen)  # [R, M]
        if net.nb > 0:
            b1_bits = (torch.rand(R, M, net.nb, device=dev, generator=gen) < p1_b[:, None, :]) & am[None, None, :]
            a1 = torch.cat([F.one_hot(s1_idx, net.stick_n).float(), b1_bits.float()], -1)
        else:
            b1_bits = torch.zeros(R, M, 0, dtype=torch.bool, device=dev)
            a1 = F.one_hot(s1_idx, net.stick_n).float()

        s0 = net.roll_init(h0, spatial=sp0).float()
        s0_m = s0[:, None].expand(R, M, -1).reshape(R * M, -1)
        s = s0_m
        a1_f = a1.reshape(R * M, net.na).to(s.dtype)
        use_q_ens = getattr(net, "search", None) is not None and hasattr(net.search, "q_ens")
        r_acc1 = torch.zeros(R * M, device=dev, dtype=torch.float32)
        disc = 1.0
        for _ in range(h1):
            s = net.roll_step(s, a1_f)
            if not use_q_ens:
                r_acc1 = r_acc1 + disc * symexp(net.roll_r(s).float()).sum(-1).clamp(-5.0, 10.0)
            disc *= GAMMAS[3]
        s_mid = s
        h_mid = net.roll_h(s_mid).float()
        ef_mid = b1_bits.float().reshape(R * M, 1, net.nb).expand(R * M, EFF, net.nb).reshape(R * M, EFF * net.nb)
        since_mid = torch.full((R * M,), h1, device=dev, dtype=torch.long)
        prev_s_mid = s1_idx.reshape(R * M)
        sc_mid = sc0[:, None].expand(R, M, -1).reshape(R * M, -1)

        lg_mid_d = net.act(h_mid, ef_mid, since=since_mid, prev_stick=prev_s_mid, sc=sc_mid)
        p2_s, p2_b, _ = policy(lg_mid_d, net.floor, net.stick_n)
        s2_idx = torch.multinomial(p2_s, 1, generator=gen).squeeze(-1)  # [R*M]
        if net.nb > 0:
            b2_bits = (torch.rand(R * M, net.nb, device=dev, generator=gen) < p2_b) & am[None, :]
            a2 = torch.cat([F.one_hot(s2_idx, net.stick_n).float(), b2_bits.float()], -1).to(s_mid.dtype)
        else:
            b2_bits = torch.zeros(R * M, 0, dtype=torch.bool, device=dev)
            a2 = F.one_hot(s2_idx, net.stick_n).float().to(s_mid.dtype)

        s = s_mid
        r_acc2 = r_acc1.clone()
        for _ in range(h2):
            s = net.roll_step(s, a2)
            if not use_q_ens:
                r_acc2 = r_acc2 + disc * symexp(net.roll_r(s).float()).sum(-1).clamp(-5.0, 10.0)
            disc *= GAMMAS[3]
        s_end = s

        hurt_i, death_i = OUTCOMES.index("hurt"), OUTCOMES.index("death")
        out_mid = torch.sigmoid(net.out(s_mid).float())
        out_end = torch.sigmoid(net.out(s_end).float())
        cont_mid = (1.0 - out_mid[..., death_i]).clamp(0.0, 1.0)
        cont_end = (1.0 - out_end[..., death_i]).clamp(0.0, 1.0)
        haz_mid = out_mid[..., hurt_i] + 2.0 * out_mid[..., death_i]
        haz_end = out_end[..., hurt_i] + 2.0 * out_end[..., death_i]
        g_mid = guessed(net, s_mid.float()).std(dim=-2).mean(-1)
        g_end = guessed(net, s_end.float()).std(dim=-2).mean(-1)

        if use_q_ens:
            q_ens = net.search.q_ens
            q_mid, _, q_mid_std = q_ens.score(s_mid, s0_m, beta_ep=beta_ep, guess_std=g_mid, beta_dyn=beta_dyn, cont=cont_mid)
            q_end, _, q_end_std = q_ens.score(s_end, s0_m, beta_ep=beta_ep, guess_std=g_end, beta_dyn=beta_dyn, cont=cont_end)
            v_scale = q_ens.value_scale.to(dev).clamp(min=0.25)
        else:
            v_mid = net.value_scalar(h_mid, th, sc_mid).float()
            v_end = net.value_scalar(net.roll_h(s_end).float(), th, sc_mid).float()
            v_scale = (v_end.std() * 2.0).clamp(min=0.25)
            g_ref = net.guess_scale.clamp(min=0.05) if float(net.guess_scale) > 0 else torch.tensor(0.15, device=dev)
            q_mid_std = v_scale * (g_mid / g_ref)
            q_end_std = v_scale * (g_end / g_ref)
            q_mid = r_acc1 + (GAMMAS[3] ** h1) * cont_mid * v_mid - (beta_ep + beta_dyn) * q_mid_std
            q_end = r_acc2 + (GAMMAS[3] ** (h1 + h2)) * cont_end * v_end - (beta_ep + beta_dyn) * q_end_std

        ret_m = (0.35 * q_mid + 0.65 * q_end - w_haz * v_scale * (0.5 * haz_mid + haz_end)).view(R, M)
        q_std_m = q_end_std.view(R, M)
        loo_base = (ret_m.sum(dim=-1, keepdim=True) - ret_m) / (M - 1)
        a_loo = ret_m - loo_base
        u_root = q_std_m.median(dim=-1, keepdim=True).values + 1e-4 * v_scale
        spread = (ret_m.max(dim=-1, keepdim=True).values - ret_m.median(dim=-1, keepdim=True).values).clamp(min=0.0)
        snr_root = spread / u_root
        snr_gate = torch.tanh(0.5 * snr_root).square()
        a_dream = (snr_gate * a_loo / (ret_m.std(dim=-1, keepdim=True, unbiased=False) + u_root)).clamp(-2.0, 2.0)

    with torch.autocast(dev.type, enabled=False):
        lg_mid = net.act(h_mid.detach(), ef_mid, since=since_mid, prev_stick=prev_s_mid, sc=sc_mid)
        lp1_s = F.log_softmax(lg0[..., :net.stick_n].float(), dim=-1).unsqueeze(1).expand(R, M, -1).gather(-1, s1_idx.unsqueeze(-1)).squeeze(-1)
        lp2_s = F.log_softmax(lg_mid[..., :net.stick_n].float(), dim=-1).gather(-1, s2_idx.unsqueeze(-1)).squeeze(-1).view(R, M)
        if ema_lg0 is not None:
            lp1_s_ema = F.log_softmax(ema_lg0[..., :net.stick_n].float(), dim=-1).unsqueeze(1).expand(R, M, -1).gather(-1, s1_idx.unsqueeze(-1)).squeeze(-1)
            r1_s = (lp1_s - lp1_s_ema).clamp(-2.5, 2.5).exp()
            l_d1 = -spo_objective(r1_s, a_dream, spo_eps).mean()
        else:
            l_d1 = -(a_dream * lp1_s).mean()
        l_d2 = -(a_dream * lp2_s).mean()

        if net.nb > 0:
            am_f = am.float()
            lp1_b = -F.binary_cross_entropy_with_logits(lg0[..., net.stick_n:net.na].float().unsqueeze(1).expand(R, M, -1), b1_bits.float(), reduction="none")
            lp2_b = -F.binary_cross_entropy_with_logits(lg_mid[..., net.stick_n:net.na].float(), b2_bits.float(), reduction="none").view(R, M, net.nb)
            if ema_lg0 is not None:
                lp1_b_ema = -F.binary_cross_entropy_with_logits(ema_lg0[..., net.stick_n:net.na].float().unsqueeze(1).expand(R, M, -1), b1_bits.float(), reduction="none")
                r1_b = (lp1_b - lp1_b_ema).clamp(-2.5, 2.5).exp()
                l_d1 = l_d1 - (spo_objective(r1_b, a_dream[..., None], spo_eps) * am_f).sum(-1).mean()
            else:
                l_d1 = l_d1 - (a_dream[..., None] * lp1_b * am_f).sum(-1).mean()
            l_d2 = l_d2 - (a_dream[..., None] * lp2_b * am_f).sum(-1).mean()

        loss = float(weight) * (l_d1 + 0.25 * l_d2)

    with torch.no_grad():
        st = {
            "dream_loss": float(loss.detach()),
            "dream_snr": float(snr_root.mean()),
            "dream_adv_sd": float(a_dream.std()),
            "dream_q_std": float(q_std_m.mean()),
            "dream_haz": float(haz_end.mean()),
        }
    return loss, st


# Backward-compat alias for callers referencing rl_loss_direct
rl_loss_direct = rl_loss_v7
