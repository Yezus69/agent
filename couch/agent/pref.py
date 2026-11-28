"""Calibrated 5-Head Temporal Preference Ensemble, Free Self-Generated Own-Outcome Pairs,
Active Epistemic Query Selection, and Ladder-Free Replay Prioritization (H1-H7 compliant).

Drop-in Phase-2 integration contract for `Net.pref_ens` (`couch/agent/one.py`):
- `ens = PrefEnsemble(d=net.d, n_heads=5, hidden=64, goal_dim=0)`
- Per-tick forward: `mean_score, std_unc = ens(h, g=None)` where `h: [..., d]` (detached spacetime state).
- Bounded non-negative utility: `u, u_std = ens.bounded_utility(h, valid_mask=pf_mask, g=None)` in `[0, 1]`
  (zero on masked ticks, strictly non-negative so wall-stuck/paused ticks are NEVER rewarded).
- Endpoint-masked utility delta: `delta = pref_utility_delta(u, valid_mask, same_life, moving_mask)`
  (masks BOTH `t` and `t+1`, eliminating the `pref_pay` sign-flip bug and wall-bounce farming).
- Pairwise clip scoring: `ra_k = ens.score_clip_states(h_a, active_a, g_a)` -> `[B, K]`,
  `mean_p, std_p = ens.pair_probs(ra_k, rb_k)` where `std_p = std_k(p_k)` drives active Astra querying (H7).
- Ladder-free replay prioritization: `ReplayPriorityScorer.score_windows(td_err, pref_var, wm_var)`
  combines scale-invariant `|TD-error|` and epistemic variance with zero 1D ladder dependence.

Zero telemetry is imported or read anywhere in this module (H1). Zero per-game/per-star constants (H6).
"""

import hashlib
import math
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.one import NMEM, STILL, STILL_PICTURE, moving, prop_seq, unroll


class RMSNorm(nn.Module):
    """Scale-invariant RMS normalization without mean-centering drift."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class PrefEnsemble(nn.Module):
    """Regularized K-head temporal preference ensemble with randomized prior functions (Osband et al. 2018),
    RMSNorm, per-head feature dropout, soft score capping, optional goal conditioning, and temperature calibration.

    Outputs:
    - `forward(h, g=None)` -> `(mean_score, std_uncertainty)` (scores in `(-score_cap, score_cap)`).
    - `utility(h, g=None)` -> `(u, u_std)` where `u = sigmoid(mean_score / T)` is strictly in `(0, 1)`.
    - `bounded_utility(h, valid_mask, g=None)` -> `(u_masked, u_std)` strictly in `[0, 1]` with `0` on invalid ticks.
    - `pair_probs(ra_heads, rb_heads)` -> `(mean_prob, std_prob)` with epistemic disagreement `std(p_k)`.
    """

    def __init__(
        self,
        d=384,
        n_heads=5,
        hidden=32,
        goal_dim=0,
        dropout=0.35,
        score_cap=4.0,
        prior_scale=0.35,
        prior_hidden=32,
        init_temp=1.0,
        seed=17,
    ):
        super().__init__()
        self.d = int(d)
        self.n_heads = int(n_heads)
        self.hidden = int(hidden)
        self.goal_dim = int(goal_dim)
        self.dropout = float(dropout)
        self.score_cap = float(score_cap)
        self.prior_scale = float(prior_scale)
        self.prior_hidden = int(prior_hidden)

        self.in_norm = RMSNorm(self.d)
        gen = torch.Generator().manual_seed(seed)

        # Batched K-head trainable residual MLPs: [K, d, hidden] -> RMSNorm -> GELU -> Dropout -> [K, hidden]
        w1 = torch.empty(self.n_heads, self.d, self.hidden)
        for k in range(self.n_heads):
            nn.init.normal_(w1[k], mean=0.0, std=(1.0 / math.sqrt(self.d)), generator=gen)
        self.w1 = nn.Parameter(w1)
        self.b1 = nn.Parameter(torch.zeros(self.n_heads, self.hidden))
        self.h_norm_w = nn.Parameter(torch.ones(self.n_heads, self.hidden))

        w2 = torch.empty(self.n_heads, self.hidden)
        nn.init.normal_(w2, mean=0.0, std=(0.05 / math.sqrt(self.hidden)), generator=gen)
        self.w2 = nn.Parameter(w2)
        self.b2 = nn.Parameter(torch.zeros(self.n_heads))

        # Optional goal conditioning g: [..., goal_dim] (zero-initialized residual so g=None or cold start is clean)
        if self.goal_dim > 0:
            self.goal_norm = RMSNorm(self.goal_dim)
            self.g_w1 = nn.Parameter(torch.zeros(self.n_heads, self.goal_dim, self.hidden))
        else:
            self.goal_norm = None
            self.g_w1 = None

        # Frozen randomized prior networks per head (epistemic disagreement on OOD / unlabelled states)
        pw1 = torch.empty(self.n_heads, self.d, self.prior_hidden)
        pw2 = torch.empty(self.n_heads, self.prior_hidden)
        for k in range(self.n_heads):
            nn.init.normal_(pw1[k], mean=0.0, std=(1.0 / math.sqrt(self.d)), generator=gen)
            nn.init.normal_(pw2[k], mean=0.0, std=(1.0 / math.sqrt(self.prior_hidden)), generator=gen)
        self.register_buffer("prior_w1", pw1)
        self.register_buffer("prior_w2", pw2)
        if self.goal_dim > 0:
            pgw1 = torch.empty(self.n_heads, self.goal_dim, self.prior_hidden)
            for k in range(self.n_heads):
                nn.init.normal_(pgw1[k], mean=0.0, std=(1.0 / math.sqrt(self.goal_dim)), generator=gen)
            self.register_buffer("prior_gw1", pgw1)
        else:
            self.register_buffer("prior_gw1", None)

        self.log_temp = nn.Parameter(torch.tensor(math.log(max(float(init_temp), 1e-3)), dtype=torch.float32))

    @property
    def temperature(self):
        return self.log_temp.float().exp().clamp(0.25, 10.0)

    def _head_rmsnorm(self, z, eps=1e-6):
        return z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + eps) * self.h_norm_w

    def head_scores(self, h, g=None):
        """Return soft-capped per-head preference scores of shape `[..., n_heads]` in `(-score_cap, score_cap)`."""
        lead = h.shape[:-1]
        x = self.in_norm(h.float()).reshape(-1, self.d)  # [N, d]
        # Independent per-head input feature dropout during training
        if self.training and self.dropout > 0.0:
            xk = F.dropout(x.unsqueeze(1).expand(-1, self.n_heads, -1), p=self.dropout, training=True)
            hid = torch.einsum("nkd,kdh->nkh", xk, self.w1) + self.b1
        else:
            hid = torch.einsum("nd,kdh->nkh", x, self.w1) + self.b1

        g_flat = None
        if g is not None and self.goal_dim > 0 and self.g_w1 is not None:
            g_flat = self.goal_norm(g.float()).reshape(-1, self.goal_dim)
            if self.training and self.dropout > 0.0:
                gk = F.dropout(g_flat.unsqueeze(1).expand(-1, self.n_heads, -1), p=self.dropout, training=True)
                hid = hid + torch.einsum("nkg,kgh->nkh", gk, self.g_w1)
            else:
                hid = hid + torch.einsum("ng,kgh->nkh", g_flat, self.g_w1)

        hid = F.gelu(self._head_rmsnorm(hid))
        if self.training and self.dropout > 0.0:
            hid = F.dropout(hid, p=self.dropout, training=True)
        raw = (hid * self.w2).sum(dim=-1) + self.b2  # [N, K]

        if self.prior_scale > 0.0:
            with torch.no_grad():
                p_hid = torch.einsum("nd,kdp->nkp", x, self.prior_w1)
                if g_flat is not None and self.prior_gw1 is not None:
                    p_hid = p_hid + torch.einsum("ng,kgp->nkp", g_flat, self.prior_gw1)
                p_out = (torch.tanh(p_hid) * self.prior_w2).sum(dim=-1)
            raw = raw + self.prior_scale * p_out

        capped = self.score_cap * torch.tanh(raw / self.score_cap)
        return capped.view(*lead, self.n_heads)

    def forward(self, h, g=None):
        """Return `(mean_score, std_uncertainty)`, each of shape `h.shape[:-1]`."""
        s = self.head_scores(h, g=g)
        return s.mean(dim=-1), s.std(dim=-1, unbiased=(self.n_heads > 1))

    def utility(self, h, g=None, temp=None):
        s = self.head_scores(h, g=g)
        sc = max(self.score_cap, 1e-6)
        u_k = (0.5 + 0.5 * (s / sc)).clamp(1e-6, 1.0 - 1e-6)
        u = u_k.mean(dim=-1)
        u_std = u_k.std(dim=-1, unbiased=(self.n_heads > 1))
        return u, u_std

    def bounded_utility(self, h, valid_mask=None, g=None, temp=None):
        """Bounded non-negative utility masked to `0.0` on invalid ticks (wall-stuck, paused, dark).
        Because `u = sigmoid(mean_score / T) > 0` strictly on valid ticks, invalid ticks are ALWAYS <= valid ticks."""
        u, u_std = self.utility(h, g=g, temp=temp)
        if valid_mask is not None:
            m = valid_mask.to(device=u.device, dtype=torch.bool)
            u = torch.where(m, u, torch.zeros_like(u))
        return u, u_std

    def pair_probs(self, ra_heads, rb_heads, temp=None):
        """Compute per-head Bradley-Terry probabilities `p_k = sigmoid((ra_k - rb_k) / T)` and return
        `(mean_prob, std_prob)` where `std_prob = std_k(p_k)` is epistemic disagreement in `[0, 0.5]`."""
        t = self.temperature if temp is None else torch.as_tensor(temp, device=ra_heads.device, dtype=torch.float32).clamp(0.25, 10.0)
        p_k = torch.sigmoid((ra_heads.float() - rb_heads.float()) / t)
        return p_k.mean(dim=-1), p_k.std(dim=-1, unbiased=(p_k.shape[-1] > 1))

    def bald_mi(self, ra_heads, rb_heads, temp=None):
        """BALD epistemic mutual information `H(mean(p_k)) - mean(H(p_k))` >= 0 for pairwise queries."""
        t = self.temperature if temp is None else torch.as_tensor(temp, device=ra_heads.device, dtype=torch.float32).clamp(0.25, 10.0)
        p_k = torch.sigmoid((ra_heads.float() - rb_heads.float()) / t).clamp(1e-6, 1.0 - 1e-6)
        p_bar = p_k.mean(dim=-1).clamp(1e-6, 1.0 - 1e-6)
        h_bar = -(p_bar * p_bar.log() + (1.0 - p_bar) * (1.0 - p_bar).log())
        h_k = -(p_k * p_k.log() + (1.0 - p_k) * (1.0 - p_k).log()).mean(dim=-1)
        return (h_bar - h_k).clamp(min=0.0)

    def score_clip_states(self, h_seq, active_mask=None, g_seq=None, tail_decay=3.0):
        """Pool per-tick head scores over active ticks of clip sequences `h_seq: [B, T, d]` -> `[B, K]`.

        Uses causal exponential recency weighting `exp(tail_decay * (t/(T-1) - 1))` by default (`tail_decay=3.0`)
        because (1) causal state `h_t` at the start of an unrolled clip has cold zero memory whereas later ticks
        hold full clip context, and (2) pairwise trajectory outcomes (reaching vs falling off a platform/boss)
        crystallize in the second half of the clip. Pass `tail_decay=0.0` for uniform averaging.
        """
        s = self.head_scores(h_seq, g=g_seq)  # [B, T, K]
        T = s.shape[1]
        if tail_decay > 0.0 and T > 1:
            tw = torch.exp(torch.linspace(-float(tail_decay), 0.0, T, device=s.device, dtype=torch.float32))[None, :, None]
        else:
            tw = torch.ones((1, T, 1), device=s.device, dtype=torch.float32)
        if active_mask is None:
            return (s * tw).sum(dim=1) / tw.sum(dim=1).clamp(min=1e-6)
        m = active_mask.to(device=s.device, dtype=torch.float32).unsqueeze(-1) * tw  # [B, T, 1]
        denom = m.sum(dim=1)
        # If an entire clip is frozen/wall-stuck, fall back to recency-weighted mean so gradients remain finite
        return torch.where(denom > 1e-4, (s * m).sum(dim=1) / denom.clamp(min=1e-6), (s * tw).sum(dim=1) / tw.sum(dim=1).clamp(min=1e-6))

    @torch.no_grad()
    def calibrate_temperature(self, ra_heads, rb_heads, y, t_min=0.25, t_max=8.0, grid=120):
        """Fit scalar temperature `log_temp` by exact 1D minimization of held-out Bradley-Terry NLL on a calibration split.
        Never peeks at evaluation test folds when called strictly on a calibration/validation subset."""
        diff = (ra_heads.detach().float() - rb_heads.detach().float())  # [N, K]
        y_bin = (torch.as_tensor(y, device=diff.device, dtype=torch.float32) > 0).float()
        if len(y_bin) == 0:
            return float(self.temperature)
        ts = torch.exp(torch.linspace(math.log(t_min), math.log(t_max), grid, device=diff.device))
        best_t, best_nll = float(self.temperature), float("inf")
        for t_val in ts:
            p = torch.sigmoid(diff / t_val).mean(dim=-1).clamp(1e-6, 1.0 - 1e-6)
            nll = float(-(y_bin * p.log() + (1.0 - y_bin) * (1.0 - p).log()).mean())
            if nll < best_nll:
                best_nll, best_t = nll, float(t_val)
        # Fine local search around best_t
        lo, hi = max(t_min, best_t / 1.25), min(t_max, best_t * 1.25)
        for t_val in torch.linspace(lo, hi, 80, device=diff.device):
            p = torch.sigmoid(diff / t_val).mean(dim=-1).clamp(1e-6, 1.0 - 1e-6)
            nll = float(-(y_bin * p.log() + (1.0 - y_bin) * (1.0 - p).log()).mean())
            if nll < best_nll:
                best_nll, best_t = nll, float(t_val)
        self.log_temp.fill_(math.log(best_t))
        return best_t


def pref_utility_delta(u, valid_mask, same_life, moving_mask=None, clip_delta=0.5):
    """Compute sign-flip-free preference utility transitions from bounded non-negative utility `u: [B, T+1]`.

    Fixes the `pref_pay` sign-flip bug (`couch/agent/one.py:1656-1661`), where masking negative raw
    potentials to `0.0` paid `+0.5` for transitioning into wall-stuck/paused states.
    Here:
    1. `u` is bounded non-negative (`u = sigmoid(mean_score / T)` in `[0, 1]`).
    2. BOTH endpoints `t` and `t+1` must be valid (`valid_mask[:, :-1] & valid_mask[:, 1:]`),
       so entering a wall-stuck/paused state yields `0.0` (NEVER positive) and bouncing off a wall
       back to valid play also yields `0.0` (cannot be farmed).
    """
    u = u.float().clamp(min=0.0)
    v = valid_mask.to(device=u.device, dtype=torch.bool)
    both_valid = v[:, :-1] & v[:, 1:] & same_life.to(device=u.device, dtype=torch.bool)
    if moving_mask is not None:
        both_valid = both_valid & moving_mask.to(device=u.device, dtype=torch.bool)
    delta = (u[:, 1:] - u[:, :-1]).clamp(-clip_delta, clip_delta)
    return torch.where(both_valid, delta, torch.zeros_like(delta))


def bootstrap_head_weights(keys, n_heads=5, alpha=1.0, bag_frac=0.72, device="cpu"):
    """Deterministic per-pair, per-head bagged bootstrap weights so ensemble heads see genuinely distinct
    subsamples of training pairs (driving calibrated epistemic disagreement on sparse/OOD states)."""
    N = len(keys)
    w = np.zeros((N, n_heads), dtype=np.float32)
    for i, key in enumerate(keys):
        seed = int(hashlib.blake2b(str(key).encode(), digest_size=4).hexdigest(), 16)
        rng = np.random.default_rng(seed)
        if n_heads == 1:
            w[i, 0] = 1.0
            continue
        # Ensure each pair trains at least 2 heads and at most n_heads - 1 (when bag_frac < 1) for crisp diversity
        mask = rng.random(n_heads) < bag_frac
        if mask.sum() < min(2, n_heads):
            mask[rng.choice(n_heads, size=min(2, n_heads), replace=False)] = True
        if bag_frac < 0.99 and mask.sum() == n_heads and n_heads >= 3:
            mask[int(rng.integers(n_heads))] = False
        g = rng.gamma(shape=max(alpha, 0.5), scale=1.0 / max(alpha, 0.5), size=n_heads).astype(np.float32)
        g = g * mask.astype(np.float32)
        w[i] = g / max(float(g.mean()), 1e-6)
    return torch.as_tensor(w, device=device, dtype=torch.float32)


def pref_ensemble_loss(
    ens,
    ra_heads,
    rb_heads,
    y,
    label_smooth=0.05,
    weak_smooth=0.15,
    strength_smooth=True,
    boot_weights=None,
    pair_weights=None,
    l2_score=0.002,
    train_temp=False,
):
    """Regularized per-head Bradley-Terry loss with strength-aware label smoothing & bootstrap weighting.

    - `y`: float tensor `[B]` in `{-2, -1, +1, +2}` (positive means A > B, magnitude is strength).
    - `strength_smooth`: uses target `1 - label_smooth` for decisive pairs (`|y| >= 1.5`) and
      `1 - weak_smooth` for slight-advantage pairs (`|y| < 1.5`), preventing logit overconfidence.
    - `l2_score`: centers head scores around 0 so `sigmoid(mean_score)` spans `(0, 1)` cleanly.
    """
    ra = ra_heads.float()
    rb = rb_heads.float()
    yf = y.to(device=ra.device, dtype=torch.float32)
    is_pos = (yf > 0).float()
    if strength_smooth:
        eps = torch.where(yf.abs() >= 1.5, torch.full_like(yf, label_smooth), torch.full_like(yf, weak_smooth))
    else:
        eps = torch.full_like(yf, label_smooth)
    target = is_pos * (1.0 - eps) + (1.0 - is_pos) * eps  # [B]

    temp = ens.temperature if train_temp else ens.temperature.detach()
    diff_k = (ra - rb) / temp  # [B, K]
    bce_k = F.binary_cross_entropy_with_logits(diff_k, target[:, None].expand_as(diff_k), reduction="none")  # [B, K]

    if boot_weights is not None:
        bw = boot_weights.to(device=ra.device, dtype=torch.float32)
        bce_k = bce_k * bw
    loss_per_pair = bce_k.mean(dim=-1)  # [B]

    if pair_weights is not None:
        pw = pair_weights.to(device=ra.device, dtype=torch.float32)
        bt_loss = (loss_per_pair * pw).sum() / pw.sum().clamp(min=1e-6)
    else:
        bt_loss = loss_per_pair.mean()

    reg = l2_score * 0.5 * (ra.square().mean() + rb.square().mean())
    loss = bt_loss + reg

    with torch.no_grad():
        mean_p, std_p = ens.pair_probs(ra, rb, temp=temp)
        acc = float(((mean_p > 0.5) == (yf > 0)).float().mean())
        p_cl = mean_p.clamp(1e-6, 1.0 - 1e-6)
        nll = float(-(is_pos * p_cl.log() + (1.0 - is_pos) * (1.0 - p_cl).log()).mean())
        st = {
            "pref_loss": float(loss),
            "pref_bt": float(bt_loss),
            "pref_nll": nll,
            "pref_acc": acc,
            "pref_std_p": float(std_p.mean()),
            "pref_score_std": float(torch.cat([ra, rb]).std()),
            "pref_temp": float(temp),
        }
    return loss, st


@torch.no_grad()
def eval_pref_metrics(ra_heads, rb_heads, y, temp=1.0, n_bins=10):
    """Compute held-out accuracy, unsmoothed Bradley-Terry NLL, Expected Calibration Error (ECE),
    Brier score, and correlation between ensemble disagreement `std(p_k)` and prediction error."""
    ra = torch.as_tensor(ra_heads, dtype=torch.float32)
    rb = torch.as_tensor(rb_heads, dtype=torch.float32)
    if ra.ndim == 1:
        ra = ra[:, None]
        rb = rb[:, None]
    yf = torch.as_tensor(y, dtype=torch.float32, device=ra.device)
    y_bin = (yf > 0).float()
    diff = (ra - rb) / max(float(temp), 1e-4)
    p_k = torch.sigmoid(diff)  # [N, K]
    mean_p = p_k.mean(dim=-1).clamp(1e-6, 1.0 - 1e-6)
    std_p = p_k.std(dim=-1, unbiased=(p_k.shape[-1] > 1)) if p_k.shape[-1] > 1 else torch.zeros_like(mean_p)
    std_diff = diff.std(dim=-1, unbiased=(diff.shape[-1] > 1)) if diff.shape[-1] > 1 else torch.zeros_like(mean_p)

    pred = (mean_p >= 0.5).float()
    acc = float((pred == y_bin).float().mean())
    nll = float(-(y_bin * mean_p.log() + (1.0 - y_bin) * (1.0 - mean_p).log()).mean())
    brier = float((mean_p - y_bin).square().mean())

    # Standard ECE over confidence = max(p, 1-p) in [0.5, 1.0] (or full [0, 1] bins)
    conf = torch.maximum(mean_p, 1.0 - mean_p).cpu().numpy()
    correct = (pred == y_bin).float().cpu().numpy()
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf <= hi if hi == 1.0 else conf < hi)
        if m.any():
            ece += (m.sum() / max(n, 1)) * abs(float(correct[m].mean()) - float(conf[m].mean()))

    # Uncertainty vs error correlation (both continuous |y - p| and binary wrongness)
    abs_err = (y_bin - mean_p).abs().cpu().numpy()
    wrong = (pred != y_bin).float().cpu().numpy()
    sp = std_p.cpu().numpy()
    sd = std_diff.cpu().numpy()

    def _pearson(a, b):
        if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    def _spearman(a, b):
        if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
            return 0.0
        ra_r = np.argsort(np.argsort(a)).astype(np.float64)
        rb_r = np.argsort(np.argsort(b)).astype(np.float64)
        return _pearson(ra_r, rb_r)

    def _auroc(scores, labels):
        pos = scores[labels > 0.5]
        neg = scores[labels <= 0.5]
        if len(pos) == 0 or len(neg) == 0:
            return float("nan")
        wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
        return float(wins / (len(pos) * len(neg)))

    return {
        "n": int(n),
        "acc": acc,
        "nll": nll,
        "brier": brier,
        "ece": float(ece),
        "std_p_mean": float(sp.mean()),
        "std_diff_mean": float(sd.mean()),
        "corr_std_p_abs_err": _pearson(sp, abs_err),
        "spearman_std_p_abs_err": _spearman(sp, abs_err),
        "corr_std_p_wrong": _pearson(sp, wrong),
        "corr_std_diff_abs_err": _pearson(sd, abs_err),
        "auroc_std_p_wrong": _auroc(sp, wrong),
        "auroc_std_diff_wrong": _auroc(sd, wrong),
    }


@torch.no_grad()
def encode_clips_with_net(net, clips, dev, batch_size=16, reader=None):
    """Run frozen trunk `unroll(net, ...)` on a list of clip dicts `{tok, pad, sc, first}`.
    Returns `(h_list, active_list)` where each `h` is `[T-1, d]` float32 CPU and `active` is `[T-1]` bool CPU.
    Zero telemetry; handles arbitrary `pad` width by projecting/matching `net`."""
    dev = torch.device(dev)
    net.eval()
    h_out, act_out = [], []
    half = dev.type == "cuda"
    for i in range(0, len(clips), batch_size):
        chunk = clips[i:i + batch_size]
        L = min(len(c["tok"]) for c in chunk)
        tok_b = torch.as_tensor(np.stack([c["tok"][-L:] for c in chunk]), device=dev)
        pad_b = torch.as_tensor(np.stack([c["pad"][-L:] for c in chunk]), device=dev)
        sc_b = torch.as_tensor(np.stack([c["sc"][-L:] for c in chunk]), device=dev)
        first_b = torch.as_tensor(np.stack([c["first"][-L:] for c in chunk]), device=dev)
        bt = {
            "tok": tok_b,
            "pad": pad_b,
            "sc": sc_b,
            "first": first_b,
            "m0": torch.zeros(len(chunk), NMEM, device=dev, dtype=torch.float32),
        }
        with torch.autocast(dev.type, torch.bfloat16, enabled=half):
            h_c, pr_c = unroll(net, bt, return_prop=True)
        mov = moving(tok_b).to(dev)
        active = mov[:, 1:] & (pr_c[:, 1:, 5] == 0)
        if reader is not None and len(reader) > 0:
            p_flat = reader.pause_prob(tok_b[:, 1:].reshape(-1, *tok_b.shape[2:])) > 0.5
            active = active & ~p_flat.view(len(chunk), L - 1).to(dev)
        h_cpu = h_c[:, 1:].float().cpu()
        a_cpu = active.cpu()
        for j in range(len(chunk)):
            h_out.append(h_cpu[j])
            act_out.append(a_cpu[j])
    return h_out, act_out


def _clip_motion_stats(tok_c, pad_c, first_c):
    """Game-agnostic pixel-only clip motion & wall-blockage stats (works for ANY `(H, W, K)` and ANY `NB`, H1/H6)."""
    tf = torch.as_tensor(tok_c, dtype=torch.float32)  # [L, H, W, K]
    L, H, W, K = tf.shape
    # Moving ticks (picture not frozen)
    d1 = (tf[1:] - tf[:-1]).abs().mean(dim=(1, 2, 3))
    frozen_frac = float((d1 < STILL_PICTURE).float().mean()) if L > 1 else 1.0

    # Resolution-agnostic 5x5 spatial cosine displacement
    pooled = F.adaptive_avg_pool2d((tf / 32.0).clamp(-4.0, 4.0).permute(0, 3, 1, 2), (5, 5)).flatten(1)
    emb = F.normalize(pooled, dim=1)  # [L, 25*K]
    cd5 = (1.0 - (emb[5:] * emb[:-5]).sum(dim=-1)).clamp(0.0, 2.0) if L > 5 else torch.zeros(1)
    cd15 = (1.0 - (emb[15:] * emb[:-15]).sum(dim=-1)).clamp(0.0, 2.0) if L > 15 else torch.zeros(1)
    scene_disp = float(cd15.mean()) if L > 15 else float(cd5.mean())

    # Sustained stick-push blockage (independent of NB; uses only stick cell col 0 != STILL)
    pad_s = torch.as_tensor(pad_c[:, 0], dtype=torch.long)
    fst = torch.as_tensor(first_c, dtype=torch.bool)
    push_run, blk_count, total = 0, 0, max(L - 15, 1)
    for t in range(L):
        if t == 0 or bool(fst[t]):
            push_run = 0
        elif int(pad_s[t]) != STILL:
            push_run += 1
        else:
            push_run = 0
        if t >= 15 and push_run >= 15 and float(cd15[t - 15]) < 0.07 and float(cd5[t - 5]) < 0.06:
            blk_count += 1
    stuck_frac = float(blk_count / total)
    return {"frozen_frac": frozen_frac, "stuck_frac": stuck_frac, "scene_disp": scene_disp}


class SelfOutcomePairs:
    """Free, unlimited, 100% H1 pixel-sensed own-outcome Bradley-Terry pair generator (zero LLM, zero telemetry, H6).

    Extracts clips from own replay tapes and pairs strictly outcome-separated clips using ONLY universal
    pixel-sensed signals present in every game (SM64, Bloodborne, Doom):
    - Universal H6 winner rule: a clip may ONLY be a winner when it achieved genuine positive outcome/progress
      (`ev[:, 0]` objective rise OR `ev[:, 1]` progress rise OR `went_sum > 0`, AND not dead/wall-stuck/frozen).
    - Passive zero-progress clips (`obj==0 & prog<=0 & went<=0`, e.g. safe-hub/moat camping) are NEVER winners;
      they serve strictly as losers against genuine progress/objective clips (alongside death/hurt/stuck/stall).
    """

    def __init__(self, span=80, stride=40, seed=0):
        self.span = int(span)
        self.stride = int(stride)
        self.seed = int(seed)

    def extract_clips(self, tapes, max_per_tape=600, reader=None, rng=None):
        """Scan own replay `Tape` objects and classify valid clips into universal outcome buckets."""
        rng = np.random.default_rng(self.seed) if rng is None else rng
        buckets = {k: [] for k in ("objective", "clean_prog", "passive", "death", "hurt", "stuck", "stall")}

        for tp in tapes:
            lo = tp.oldest + 2
            hi = int(tp.t) - 1
            if hi - lo <= self.span + 2:
                continue
            ticks = np.arange(lo + self.span, hi, self.stride)
            if len(ticks) == 0:
                continue
            # Vectorized fast scan of cheap tape channels before touching tok frames
            lit_all = np.asarray(tp.lit)
            first_all = np.asarray(tp.first)
            cut_all = np.asarray(tp.cut)
            lid_all = np.asarray(tp.lid) if hasattr(tp, "lid") and tp.lid is not None else None
            ev_all = np.asarray(tp.ev) if tp.ev is not None else None
            went_all = np.asarray(tp.went, dtype=np.float32) if hasattr(tp, "went") and tp.went is not None else None

            cands = []
            for t in ticks:
                rows = np.arange(t - self.span, t + 1) % tp.c
                tr_rows = rows[1:]
                lit_w = lit_all[rows]
                fst_w = first_all[rows]
                cut_w = cut_all[tr_rows]
                # Require mostly lit frames and no session restart mid-clip
                ok_b = (lit_w.mean(axis=0) >= 0.85) & (~fst_w[1:].any(axis=0))
                bs = np.flatnonzero(ok_b)
                if not len(bs):
                    continue
                if ev_all is not None:
                    ev_w = ev_all[tr_rows][:, bs]  # [span, nb, 3]
                    obj_s = ev_w[:, :, 0].sum(axis=0)
                    prg_s = ev_w[:, :, 1].sum(axis=0)
                    hrt_s = ev_w[:, :, 2].sum(axis=0)
                else:
                    obj_s = np.zeros(len(bs))
                    prg_s = np.zeros(len(bs))
                    hrt_s = np.zeros(len(bs))
                if went_all is not None:
                    if lid_all is not None:
                        lid_w = lid_all[rows][:, bs]
                        same_l = (lid_w[1:] == lid_w[:-1]) & (lid_w[:-1] >= 0)
                    else:
                        same_l = np.ones((len(tr_rows), len(bs)), dtype=bool)
                    w_tr = went_all[tr_rows][:, bs] * same_l.astype(np.float32)
                    went_s = w_tr.sum(axis=0)
                    went_tail = w_tr[len(tr_rows) // 2 :].sum(axis=0)
                else:
                    went_s = np.zeros(len(bs), dtype=np.float32)
                    went_tail = np.zeros(len(bs), dtype=np.float32)
                ded_s = cut_w[:, bs].sum(axis=0)
                for idx_b, b in enumerate(bs):
                    prio = (
                        (100 if obj_s[idx_b] > 0 else 0)
                        + (40 if ded_s[idx_b] > 0 else 0)
                        + (30 if hrt_s[idx_b] > 0 else 0)
                        + (20 if (prg_s[idx_b] > 0 or went_s[idx_b] > 0) else 0)
                    )
                    cands.append((
                        prio, int(b), int(t),
                        float(obj_s[idx_b]), float(prg_s[idx_b]), float(hrt_s[idx_b]),
                        float(ded_s[idx_b]), float(went_s[idx_b]), float(went_tail[idx_b]),
                    ))

            if not cands:
                continue
            # Keep all rare event clips + random subsample of normal clips up to max_per_tape
            rare = [c for c in cands if c[0] > 0]
            norm = [c for c in cands if c[0] == 0]
            rng.shuffle(rare)
            rng.shuffle(norm)
            take_rare = rare[: max_per_tape // 2]
            take_norm = norm[: max(0, max_per_tape - len(take_rare))]
            chosen = take_rare + take_norm

            for _, b, t, obj_s, prg_s, hrt_s, ded_s, went_s, went_tail in chosen:
                rows = np.arange(t - self.span, t + 1) % tp.c
                tok_c = tp.frames(rows, b)
                pad_c = np.asarray(tp.pad[rows, b])
                sc_c = np.asarray(tp.sc[rows, b])
                fst_c = np.asarray(tp.first[rows, b])
                st = _clip_motion_stats(tok_c, pad_c, fst_c)
                pause_frac = 0.0
                if reader is not None and len(reader) > 0:
                    pause_frac = float((reader.pause_prob(torch.as_tensor(tok_c[::10])) > 0.5).float().mean())
                clip = {
                    "tok": tok_c,
                    "pad": pad_c,
                    "sc": sc_c,
                    "first": fst_c,
                    "meta": {
                        "tape": tp.key,
                        "body": b,
                        "t": t,
                        "obj": obj_s,
                        "prog": prg_s,
                        "went": went_s,
                        "hurt": hrt_s,
                        "death": ded_s,
                        "pause_frac": pause_frac,
                        **st,
                    },
                }
                clean_motion = st["frozen_frac"] < 0.25 and st["stuck_frac"] < 0.10 and pause_frac < 0.20
                obj_motion = st["frozen_frac"] < 0.40 and st["stuck_frac"] < 0.15 and pause_frac < 0.30
                if obj_s > 0 and ded_s == 0 and obj_motion:
                    buckets["objective"].append(clip)
                elif ded_s > 0 and obj_s == 0:
                    buckets["death"].append(clip)
                elif hrt_s > 0 and obj_s == 0:
                    buckets["hurt"].append(clip)
                elif st["stuck_frac"] >= 0.30 and obj_s == 0 and prg_s <= 0 and went_s <= 0:
                    buckets["stuck"].append(clip)
                elif (st["frozen_frac"] >= 0.45 or pause_frac >= 0.50 or st["scene_disp"] < 0.03) and obj_s == 0 and prg_s <= 0 and went_s <= 0:
                    buckets["stall"].append(clip)
                elif ((prg_s > 0 and went_s >= 0) or (went_s > 0 and went_tail >= 0)) and ded_s == 0 and hrt_s == 0 and clean_motion:
                    buckets["clean_prog"].append(clip)
                elif obj_s == 0 and prg_s <= 0 and went_s <= 0 and ded_s == 0 and hrt_s == 0 and clean_motion:
                    buckets["passive"].append(clip)

        return buckets

    def _start_emb(self, tok_c):
        """Resolution-agnostic L2-normalized 5x5 visual embedding of clip start frame for H1 context matching."""
        tf = torch.as_tensor(tok_c[:1], dtype=torch.float32)
        pooled = F.adaptive_avg_pool2d((tf / 32.0).clamp(-4.0, 4.0).permute(0, 3, 1, 2), (5, 5)).flatten(1)
        return F.normalize(pooled, dim=1)[0].numpy()

    def generate_pairs(self, tapes, n_pairs=160, max_per_tape=600, reader=None, rng=None, match_context=True, max_loser_reuse=3):
        """Generate balanced, strictly separated, context-matched own-outcome Bradley-Terry clip pairs.

        - Universal H6 rule: ONLY genuine positive outcome/progress clips (`objective`, `clean_prog`) may
          appear in a winner pool; passive zero-progress clips (`passive`) NEVER win and instead lose to
          genuine progress/objective clips (preventing safe-hub / moat camping from beating risky frontier play).
        - Context matching (`match_context=True`, 100% H1 pixel-sensed via start-frame embedding cosine) pairs
          `hurt`/`death` clips preferentially with `clean_prog` clips from a *similar visual setting*.
        - `max_loser_reuse` prevents tiny buckets (e.g. 3 stall clips) from being duplicated dozens of times.
        """
        rng = np.random.default_rng(self.seed) if rng is None else rng
        buckets = self.extract_clips(tapes, max_per_tape=max_per_tape, reader=reader, rng=rng)
        good_prog = buckets["clean_prog"]
        non_obj = good_prog + buckets["passive"] + buckets["death"] + buckets["hurt"] + buckets["stuck"] + buckets["stall"]

        # Precompute start embeddings for H1 pixel-only context matching
        if match_context:
            for pool in (buckets["objective"], good_prog, buckets["passive"], buckets["death"], buckets["hurt"], buckets["stuck"], buckets["stall"]):
                for c in pool:
                    if "_emb0" not in c:
                        c["_emb0"] = self._start_emb(c["tok"])

        # Contrast recipes: (name, winner_pool, loser_pool, strength, use_ctx_match)
        # Passive zero-progress clips are NEVER in any winner_pool!
        recipes = [
            ("obj_vs_other", buckets["objective"], non_obj, 2.0, False),
            ("prog_vs_passive", good_prog, buckets["passive"], 1.0, False),
            ("prog_vs_death", good_prog, buckets["death"], 2.0, True),
            ("prog_vs_hurt", good_prog, buckets["hurt"], 1.0, True),
            ("prog_vs_stuck", good_prog, buckets["stuck"], 1.5, False),
            ("prog_vs_stall", good_prog, buckets["stall"], 1.5, False),
        ]
        avail = [(name, wp, lp, s, cm) for name, wp, lp, s, cm in recipes if len(wp) > 0 and len(lp) > 0]
        if not avail:
            return [], {"buckets": {k: len(v) for k, v in buckets.items()}, "pair_types": {}, "total_pairs": 0}

        per_recipe = max(1, n_pairs // len(avail))
        pairs = []
        counts = {}
        for name, wp, lp, strength, use_ctx in avail:
            k_take = min(per_recipe, len(lp) * max_loser_reuse, len(wp) * max_loser_reuse)
            w_embs = np.stack([c["_emb0"] for c in wp]) if (match_context and use_ctx and len(wp) > 1) else None
            made = 0
            l_order = rng.permutation(len(lp))
            for idx_k in range(k_take):
                l_c = lp[int(l_order[idx_k % len(lp)])]
                if w_embs is not None:
                    sims = w_embs @ l_c["_emb0"]
                    top_k = min(8, len(wp))
                    top_idx = np.argpartition(-sims, top_k - 1)[:top_k]
                    # Pick among visually similar contexts (cos >= 0.45 if available)
                    close = [int(i) for i in top_idx if sims[i] >= 0.45 and wp[int(i)] is not l_c]
                    if close:
                        w_c = wp[close[int(rng.integers(len(close)))]]
                    elif name == "prog_vs_hurt":
                        # Skip cross-region hurt pairs (don't penalize boss combat hits vs unrelated zones)
                        continue
                    else:
                        w_c = wp[int(top_idx[int(rng.integers(top_k))])]
                else:
                    w_c = wp[int(rng.integers(len(wp)))]
                if w_c is l_c:
                    continue
                flip = bool(rng.random() < 0.5)
                ca, cb = (l_c, w_c) if flip else (w_c, l_c)
                y = -strength if flip else strength
                pairs.append({
                    "tok_a": ca["tok"],
                    "pad_a": ca["pad"],
                    "sc_a": ca["sc"],
                    "first_a": ca["first"],
                    "tok_b": cb["tok"],
                    "pad_b": cb["pad"],
                    "sc_b": cb["sc"],
                    "first_b": cb["first"],
                    "y": np.float32(y),
                    "source": f"self:{name}",
                    "name": f"self-{name}-{len(pairs):05d}",
                })
                made += 1
                if len(pairs) >= n_pairs:
                    break
            counts[name] = made
            if len(pairs) >= n_pairs:
                break

        rng.shuffle(pairs)
        stats = {"buckets": {k: len(v) for k, v in buckets.items()}, "pair_types": counts, "total_pairs": len(pairs)}
        return pairs, stats


class PrefStore:
    """Preference dataset loader for real teacher `.npz` pairs (and optional self-generated pairs)
    with deterministic stratified K-fold splitting and backward compatibility with `runs/core/one/prefs`."""

    def __init__(self, path):
        self.dir = Path(path)
        self.known = set()
        self.goal = None
        self.items = []

    def __len__(self):
        return len(self.items)

    def scan(self, goal=None):
        if goal is not None and goal != self.goal:
            self.goal, self.known, self.items = goal, set(), []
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
                    item["name"] = f.name
                    item["why"] = str(z["why"]) if "why" in z.files else ""
                    item["source"] = str(z["source"]) if "source" in z.files else "teacher"
                    item["goal"] = str(z["goal"]) if "goal" in z.files else ""
            except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
                continue
            self.known.add(f.name)
            self.items.append(item)
        return len(self.items)

    def stratified_kfold(self, k=5, seed=0):
        """Return list of `k` `(train_idx, val_idx)` stratified on `(sign(y), |y|>=1.5)` so every fold has balanced labels."""
        rng = np.random.default_rng(seed)
        strata = {}
        for i, it in enumerate(self.items):
            yv = float(it["y"])
            key = (1 if yv > 0 else -1, 2 if abs(yv) >= 1.5 else 1)
            strata.setdefault(key, []).append(i)
        fold_bins = [[] for _ in range(k)]
        for key in sorted(strata):
            idxs = np.array(strata[key], dtype=np.int64)
            rng.shuffle(idxs)
            for j, idx in enumerate(idxs):
                fold_bins[j % k].append(int(idx))
        folds = []
        all_set = set(range(len(self.items)))
        for f in range(k):
            val_idx = sorted(fold_bins[f])
            tr_idx = sorted(all_set - set(val_idx))
            folds.append((tr_idx, val_idx))
        return folds


class ActiveQuerySelector:
    """Ranks candidate clip pairs by ensemble epistemic disagreement `std(p_k)` (H7: Astra calls fall toward zero
    as `PrefEnsemble` converges). Enforces diversity and clip-reuse caps so queries cover distinct behaviors."""

    def __init__(self, ens, min_disagree=0.04, max_uses_per_clip=2, dup_cos=0.92):
        self.ens = ens
        self.min_disagree = float(min_disagree)
        self.max_uses_per_clip = int(max_uses_per_clip)
        self.dup_cos = float(dup_cos)

    @torch.no_grad()
    def rank_pairs(self, clip_scores, clip_embs=None, clip_prios=None, n_select=48, rng=None, frontier_frac=0.70, within_frontier_frac=0.45, boundary_adv=None, boundary_stall=None, boundary_frac=0.50, clip_places=None, max_place_gap=0):
        """Select up to `n_select` informative pairs `(i, j, info)` from `M` candidate clips.

        Args:
            clip_scores: Tensor `[M, K]` of per-head clip scores from `PrefEnsemble`.
            clip_embs: optional Tensor `[M, D]` L2-normalized visual embeddings to avoid near-duplicate pairs.
            clip_prios: optional 1D array `[M]` of H1-clean priority scores (e.g. frontier rung / hurt / wonder).
            n_select: maximum number of pairs to select.
            frontier_frac: total fraction of pairs involving high-priority/frontier clips.
            within_frontier_frac: fraction of pairs comparing TWO frontier clips against each other (teaches
                fine-grained boss/summit combat nuance beyond a 1D ladder).
        Returns:
            `(selected, summary)` where `selected` is a list of `(i, j, dict(std_p, mean_p, bald_mi, prio))`
            and `summary` reports full-pool vs selected disagreement statistics and H7 budget stopping diagnostics.
        """
        rng = np.random.default_rng(0) if rng is None else rng
        scores = torch.as_tensor(clip_scores, dtype=torch.float32)
        M, K = scores.shape
        if M < 2:
            return [], {"candidates": 0, "above_threshold": 0, "selected": 0, "mean_disagree": 0.0, "max_disagree": 0.0}

        # Pairwise matrices [M, M]
        iu, ju = torch.triu_indices(M, M, offset=1, device=scores.device)
        ra = scores[iu]  # [P, K]
        rb = scores[ju]  # [P, K]
        mean_p, std_p = self.ens.pair_probs(ra, rb)
        mi = self.ens.bald_mi(ra, rb)

        valid = torch.ones(len(iu), dtype=torch.bool, device=scores.device)
        if clip_embs is not None:
            em = F.normalize(torch.as_tensor(clip_embs, dtype=torch.float32, device=scores.device), dim=-1)
            cos = (em[iu] * em[ju]).sum(dim=-1)
            valid = valid & (cos < self.dup_cos)

        if clip_places is not None and int(max_place_gap) > 0 and len(clip_places) == M:
            pl_t = torch.as_tensor(clip_places, dtype=torch.long, device=scores.device)
            near = (pl_t[iu] <= 0) | (pl_t[ju] <= 0) | ((pl_t[iu] - pl_t[ju]).abs() <= int(max_place_gap))
            if int((valid & near).sum()) >= max(1, min(n_select, int(valid.sum()))):
                valid = valid & near

        std_np = std_p.cpu().numpy()
        mean_np = mean_p.cpu().numpy()
        mi_np = mi.cpu().numpy()
        iu_np = iu.cpu().numpy()
        ju_np = ju.cpu().numpy()
        valid_np = valid.cpu().numpy()

        idx_valid = np.flatnonzero(valid_np)
        if len(idx_valid) == 0:
            return [], {"candidates": 0, "above_threshold": 0, "selected": 0, "mean_disagree": 0.0, "max_disagree": 0.0}

        above = idx_valid[std_np[idx_valid] >= self.min_disagree]
        # Primary ranking: epistemic disagreement `std(p_k)` (with tiny BALD tie-breaker)
        score_rank = std_np + 0.05 * mi_np
        # Optional H1-clean frontier indicator (top half of clip_prios)
        if clip_prios is not None and len(clip_prios) == M and np.std(clip_prios) > 1e-6:
            pr = np.asarray(clip_prios, dtype=np.float32)
            p_thr = float(np.quantile(pr, 0.5))
            fi = pr[iu_np] >= p_thr
            fj = pr[ju_np] >= p_thr
            both_front = fi & fj
            cross_front = fi ^ fj
            neither_front = (~fi) & (~fj)
        else:
            pr = np.zeros(M, dtype=np.float32)
            both_front = np.ones(len(iu_np), dtype=bool)
            cross_front = np.zeros(len(iu_np), dtype=bool)
            neither_front = np.zeros(len(iu_np), dtype=bool)

        pool_idx = above if len(above) > 0 else np.array([], dtype=np.int64)
        # Optional universal H1/H6 bottleneck-boundary contrast pairs: breakthrough/front clips directly vs
        # modal-bottleneck stall/drop-off clips, ranked by epistemic disagreement `std(p_k)`!
        if boundary_adv is not None and boundary_stall is not None and len(boundary_adv) == M and len(boundary_stall) == M:
            ba = np.asarray(boundary_adv, dtype=bool)
            bs = np.asarray(boundary_stall, dtype=bool)
            is_bnd = (ba[iu_np] & bs[ju_np]) | (bs[iu_np] & ba[ju_np])
            bnd_order = pool_idx[is_bnd[pool_idx]]
            bnd_order = bnd_order[np.argsort(-score_rank[bnd_order])]
        else:
            bnd_order = np.array([], dtype=np.int64)
        both_order = pool_idx[both_front[pool_idx]]
        both_order = both_order[np.argsort(-score_rank[both_order])]
        cross_order = pool_idx[cross_front[pool_idx]]
        cross_order = cross_order[np.argsort(-score_rank[cross_order])]
        other_order = pool_idx[neither_front[pool_idx]]
        other_order = other_order[np.argsort(-score_rank[other_order])]

        want_bnd = int(round(n_select * boundary_frac)) if len(bnd_order) > 0 else 0
        want_both = min(n_select, want_bnd + (int(round((n_select - want_bnd) * min(within_frontier_frac, frontier_frac))) if len(both_order) > 0 else 0))
        want_front = min(n_select, want_bnd + (int(round((n_select - want_bnd) * frontier_frac)) if (len(both_order) + len(cross_order)) > 0 else 0))
        uses = np.zeros(M, dtype=np.int64)
        selected = []
        used_pairs = set()

        def _take(order, limit):
            for p_idx in order:
                if len(selected) >= limit:
                    break
                i, j = int(iu_np[p_idx]), int(ju_np[p_idx])
                if uses[i] >= self.max_uses_per_clip or uses[j] >= self.max_uses_per_clip:
                    continue
                if (i, j) in used_pairs:
                    continue
                used_pairs.add((i, j))
                uses[i] += 1
                uses[j] += 1
                # Randomize A/B presentation order to eliminate positional bias
                if rng.random() < 0.5:
                    ai, bi, mp = i, j, float(mean_np[p_idx])
                else:
                    ai, bi, mp = j, i, float(1.0 - mean_np[p_idx])
                selected.append((ai, bi, {
                    "std_p": float(std_np[p_idx]),
                    "mean_p": mp,
                    "bald_mi": float(mi_np[p_idx]),
                    "prio": float(max(pr[i], pr[j])),
                }))

        _take(bnd_order, want_bnd)
        _take(both_order, want_both)
        _take(cross_order, want_front)
        _take(other_order, n_select)
        # Top up from remaining high-disagreement pairs if any bucket ran dry
        _take(bnd_order, n_select)
        _take(both_order, n_select)
        _take(cross_order, n_select)
        _take(other_order, n_select)

        summary = {
            "candidates": int(len(idx_valid)),
            "above_threshold": int(len(above)),
            "above_threshold_frac": float(len(above) / max(len(idx_valid), 1)),
            "selected": int(len(selected)),
            "pool_mean_disagree": float(std_np[idx_valid].mean()),
            "pool_p90_disagree": float(np.quantile(std_np[idx_valid], 0.90)),
            "pool_max_disagree": float(std_np[idx_valid].max()),
            "selected_mean_disagree": float(np.mean([s[2]["std_p"] for s in selected])) if selected else 0.0,
            "selected_min_disagree": float(np.min([s[2]["std_p"] for s in selected])) if selected else 0.0,
            "min_disagree_threshold": self.min_disagree,
        }
        return selected, summary


class ReplayPriorityScorer:
    """Ladder-free replay window prioritization combining scale-invariant `|TD-error|` and epistemic variance.

    Replaces static 1D ladder rarity (`--rare` over `rung` counts) with a purely general, game-agnostic
    (SM64, Bloodborne, Doom; H6) priority score:
      `prio_i = (w_td * norm(|TD_i|) + w_ep * norm(ep_var_i) + eps) ** alpha`
    where `norm(x)` uses robust P5-P95 percentile scaling (matching DreamerV3 / One-v6 scale invariance)
    so neither term depends on raw reward magnitude or game-specific constants.
    """

    def __init__(self, w_td=0.5, w_ep=0.5, alpha=0.6, beta=0.4, eps=0.05, ema=0.98):
        self.w_td = float(w_td)
        self.w_ep = float(w_ep)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.eps = float(eps)
        self.ema = float(ema)
        self.td_scale = None
        self.ep_scale = None

    def _robust_scale(self, x, prev_scale):
        x = np.asarray(x, dtype=np.float64)
        p5, p95 = float(np.percentile(x, 5)), float(np.percentile(x, 95))
        span = max(p95 - p5, float(np.mean(x)), 1e-6)
        scale = span if prev_scale is None else self.ema * prev_scale + (1.0 - self.ema) * span
        return max(scale, 1e-6)

    def score_windows(self, td_err, pref_std=None, wm_std=None, update_stats=True):
        """Score a batch/pool of `B` replay windows and return `(probs, is_weights, raw_scores)`.

        Args:
            td_err: `[B]` or `[B, T]` TD-errors (abs taken automatically; reduced via mean over T).
            pref_std: optional `[B]` or `[B, T]` epistemic std from `PrefEnsemble` (squared to variance).
            wm_std: optional `[B]` or `[B, T]` world-model ensemble std (squared to variance and combined).
        """
        td = np.abs(np.asarray(td_err, dtype=np.float64))
        if td.ndim > 1:
            td = td.reshape(td.shape[0], -1).mean(axis=1)
        B = len(td)
        if B == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z, z

        ep = np.zeros(B, dtype=np.float64)
        has_ep = False
        if pref_std is not None:
            ps = np.asarray(pref_std, dtype=np.float64)
            if ps.ndim > 1:
                ps = ps.reshape(B, -1).mean(axis=1)
            ep = ep + np.square(np.maximum(ps, 0.0))
            has_ep = True
        if wm_std is not None:
            ws = np.asarray(wm_std, dtype=np.float64)
            if ws.ndim > 1:
                ws = ws.reshape(B, -1).mean(axis=1)
            ep = ep + np.square(np.maximum(ws, 0.0))
            has_ep = True

        td_s = self._robust_scale(td, self.td_scale)
        ep_s = self._robust_scale(ep, self.ep_scale) if has_ep and ep.max() > 0 else 1.0
        if update_stats:
            self.td_scale = td_s
            if has_ep and ep.max() > 0:
                self.ep_scale = ep_s

        td_norm = np.clip(td / td_s, 0.0, 10.0)
        ep_norm = np.clip(ep / ep_s, 0.0, 10.0) if has_ep else np.zeros(B, dtype=np.float64)

        w_ep_eff = self.w_ep if has_ep else 0.0
        w_td_eff = self.w_td if has_ep else 1.0
        raw = np.power(w_td_eff * td_norm + w_ep_eff * ep_norm + self.eps, self.alpha)
        probs = raw / max(float(raw.sum()), 1e-12)
        # PER importance-sampling weights normalized to max=1.0
        is_w = np.power(np.maximum(B * probs, 1e-12), -self.beta)
        is_w = is_w / max(float(is_w.max()), 1e-12)
        return probs.astype(np.float64), is_w.astype(np.float32), raw.astype(np.float32)


def _pad_stack_seq(seqs, masks):
    """Stack variable-length `[T_i, d]` tensors and `[T_i]` bool masks by taking the common trailing length."""
    L = min(len(s) for s in seqs)
    h = torch.stack([s[-L:] for s in seqs], dim=0)
    m = torch.stack([mk[-L:] for mk in masks], dim=0)
    return h, m


def fit_pref_ensemble(
    ha_list,
    acta_list,
    hb_list,
    actb_list,
    y_arr,
    keys=None,
    d=None,
    n_heads=5,
    hidden=32,
    goal_dim=0,
    dropout=0.35,
    score_cap=3.0,
    prior_scale=0.6,
    lr=2e-3,
    weight_decay=0.5,
    weight_l2=1e-2,
    steps=180,
    batch_size=32,
    label_smooth=0.08,
    weak_smooth=0.18,
    l2_score=0.02,
    boot_alpha=1.0,
    bag_frac=0.72,
    pair_weights=None,
    aux_data=None,
    aux_weight=0.25,
    cal_split=None,
    device="cpu",
    seed=17,
):
    """Fit a regularized, calibrated `PrefEnsemble` on pre-encoded clip states `(ha_list, hb_list)`.

    Args:
        aux_data: optional `(s_ha, s_aa, s_hb, s_ab, s_y, s_keys)` free self-generated own-outcome pairs;
            added as a separate auxiliary loss term scaled by `aux_weight` so self-pairs regularize without
            ever drowning out teacher preference gradients.
        cal_split: optional `(ha_cal, acta_cal, hb_cal, actb_cal, y_cal)` strictly inside the training fold
            for post-hoc temperature calibration (never pass the evaluation test fold!).
    Returns:
        `(ens, train_stats)` with `ens` in `.eval()` mode.
    """
    dev = torch.device(device)
    if d is None:
        d = int(ha_list[0].shape[-1])
    ens = PrefEnsemble(
        d=d,
        n_heads=n_heads,
        hidden=hidden,
        goal_dim=goal_dim,
        dropout=dropout,
        score_cap=score_cap,
        prior_scale=prior_scale,
        seed=seed,
    ).to(dev)

    ha_t, acta_t = _pad_stack_seq(ha_list, acta_list)
    hb_t, actb_t = _pad_stack_seq(hb_list, actb_list)
    ha_t, acta_t = ha_t.to(dev), acta_t.to(dev)
    hb_t, actb_t = hb_t.to(dev), actb_t.to(dev)
    y_t = torch.as_tensor(np.asarray(y_arr, dtype=np.float32), device=dev)
    N = len(y_t)
    if keys is None:
        keys = [f"pair-{i}" for i in range(N)]
    boot_all = bootstrap_head_weights(keys, n_heads=n_heads, alpha=boot_alpha, bag_frac=bag_frac, device=dev)
    pw_all = None if pair_weights is None else torch.as_tensor(np.asarray(pair_weights, dtype=np.float32), device=dev)

    # Optional separate auxiliary self-generated outcome pair tensors
    aux_tensors = None
    if aux_data is not None and len(aux_data[4]) > 0 and aux_weight > 0:
        sha, saa, shb, sab, sy, sk = aux_data
        sha_t, saa_t = _pad_stack_seq(sha, saa)
        shb_t, sab_t = _pad_stack_seq(shb, sab)
        aux_tensors = (
            sha_t.to(dev),
            saa_t.to(dev),
            shb_t.to(dev),
            sab_t.to(dev),
            torch.as_tensor(np.asarray(sy, dtype=np.float32), device=dev),
            bootstrap_head_weights(sk, n_heads=n_heads, alpha=boot_alpha, bag_frac=bag_frac, device=dev),
        )

    # Decoupled weight decay on MLP weights only (not norms/biases/temperature)
    decay_p, no_decay_p = [], []
    for name, p in ens.named_parameters():
        if not p.requires_grad or name == "log_temp":
            continue
        if p.ndim >= 2 and "norm" not in name:
            decay_p.append(p)
        else:
            no_decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": weight_decay}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=lr,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    rng = np.random.default_rng(seed)

    ens.train()
    last_st = {}
    bs = min(batch_size, N)
    for _ in range(steps):
        if bs < N:
            idx = torch.as_tensor(rng.choice(N, size=bs, replace=False), device=dev, dtype=torch.long)
        else:
            idx = torch.arange(N, device=dev)
        ra = ens.score_clip_states(ha_t[idx], acta_t[idx])
        rb = ens.score_clip_states(hb_t[idx], actb_t[idx])
        loss, last_st = pref_ensemble_loss(
            ens,
            ra,
            rb,
            y_t[idx],
            label_smooth=label_smooth,
            weak_smooth=weak_smooth,
            boot_weights=boot_all[idx],
            pair_weights=None if pw_all is None else pw_all[idx],
            l2_score=l2_score,
            train_temp=False,
        )
        if aux_tensors is not None:
            sha_t, saa_t, shb_t, sab_t, sy_t, sboot = aux_tensors
            na = len(sy_t)
            bs_a = min(batch_size, na)
            ia = torch.as_tensor(rng.choice(na, size=bs_a, replace=False), device=dev, dtype=torch.long) if bs_a < na else torch.arange(na, device=dev)
            ra_a = ens.score_clip_states(sha_t[ia], saa_t[ia])
            rb_a = ens.score_clip_states(shb_t[ia], sab_t[ia])
            l_aux, _ = pref_ensemble_loss(
                ens, ra_a, rb_a, sy_t[ia], label_smooth=0.10, weak_smooth=0.20,
                boot_weights=sboot[ia], l2_score=l2_score, train_temp=False,
            )
            loss = loss + float(aux_weight) * l_aux
        if weight_l2 > 0:
            l2_reg = sum(p.square().mean() for p in decay_p)
            loss = loss + float(weight_l2) * l2_reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ens.parameters(), 2.0)
        opt.step()
        sched.step()

    ens.eval()
    if cal_split is not None and len(cal_split[4]) >= 4:
        ca_h, ca_m = _pad_stack_seq(cal_split[0], cal_split[1])
        cb_h, cb_m = _pad_stack_seq(cal_split[2], cal_split[3])
        with torch.no_grad():
            ra_cal = ens.score_clip_states(ca_h.to(dev), ca_m.to(dev))
            rb_cal = ens.score_clip_states(cb_h.to(dev), cb_m.to(dev))
            t_cal = ens.calibrate_temperature(ra_cal, rb_cal, cal_split[4])
        last_st["cal_temp"] = t_cal
    return ens, last_st


def save_pref_ensemble(ens, path, meta=None):
    """Atomically save a `PrefEnsemble` checkpoint with architecture config."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "d": ens.d,
        "n_heads": ens.n_heads,
        "hidden": ens.hidden,
        "goal_dim": ens.goal_dim,
        "dropout": ens.dropout,
        "score_cap": ens.score_cap,
        "prior_scale": ens.prior_scale,
        "prior_hidden": ens.prior_hidden,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"kind": "pref_ensemble", "cfg": cfg, "state": ens.state_dict(), "meta": meta or {}}, tmp)
    tmp.replace(path)


def load_pref_ensemble(path, device="cpu"):
    """Load a saved `PrefEnsemble` checkpoint."""
    ck = torch.load(path, map_location=device, weights_only=False)
    ens = PrefEnsemble(**ck["cfg"]).to(device)
    ens.load_state_dict(ck["state"])
    ens.eval()
    return ens, ck.get("meta", {})

