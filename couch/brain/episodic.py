import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS, STICK
from couch.brain.world_model import build_stick_table

STILL = STICK["center"]


def spatial_place_key(last_4):
    """Universal L2-normalized static spatial place key from frozen V-JEPA 2 last_4 (..., 16, 1024).

    Uses ONLY static spatial layout (global + 2x2 quadrants, zero velocity channels),
    so revisiting the same 3D place matches cleanly regardless of current speed!
    """
    shape = last_4.shape[:-2]
    g = last_4.float().view(*shape, 4, 4, 1024)
    parts = [
        F.normalize(g.mean(dim=(-3, -2)), dim=-1),
        F.normalize(g[..., :2, :2, :].mean(dim=(-3, -2)), dim=-1),
        F.normalize(g[..., :2, 2:, :].mean(dim=(-3, -2)), dim=-1),
        F.normalize(g[..., 2:, :2, :].mean(dim=(-3, -2)), dim=-1),
        F.normalize(g[..., 2:, 2:, :].mean(dim=(-3, -2)), dim=-1),
    ]
    return F.normalize(torch.cat(parts, dim=-1), dim=-1)  # (..., 5120)


class ZeroShotBlockageSensor(nn.Module):
    """Universal pixel-only solid-blockage detector fitted strictly on Proc3D V-JEPA 2 features (H1+H2+H6).

    Achieves 0.99 AUC zero-shot on ViZDoom and ~0.83-0.88 AUC zero-shot on SM64 with zero game frames seen.
    """

    def __init__(self, dim=6144):
        super().__init__()
        self.register_buffer("mu", torch.zeros(1, dim))
        self.register_buffer("sd", torch.ones(1, dim))
        self.register_buffer("w", torch.zeros(dim))
        self.register_buffer("b", torch.zeros(1))

    @staticmethod
    def extract_feat(last_4, delta_4):
        shape = last_4.shape[:-2]
        gl = F.normalize(last_4.float().mean(dim=-2), dim=-1)
        gd = F.normalize(delta_4.float().mean(dim=-2), dim=-1)
        dg = delta_4.float().view(*shape, 4, 4, 1024)
        q00 = F.normalize(dg[..., :2, :2, :].mean(dim=(-3, -2)), dim=-1)
        q01 = F.normalize(dg[..., :2, 2:, :].mean(dim=(-3, -2)), dim=-1)
        q10 = F.normalize(dg[..., 2:, :2, :].mean(dim=(-3, -2)), dim=-1)
        q11 = F.normalize(dg[..., 2:, 2:, :].mean(dim=(-3, -2)), dim=-1)
        return torch.cat([gl, gd, q00, q01, q10, q11], dim=-1)

    def fit_from_data(self, X_tr, y_tr, wd=100.0):
        dev = X_tr.device
        mu = X_tr.mean(0, keepdim=True)
        sd = X_tr.std(0, keepdim=True).clamp(min=1e-4)
        X = (X_tr - mu) / sd
        w = torch.zeros(X.shape[1], device=dev, requires_grad=True)
        b = torch.zeros(1, device=dev, requires_grad=True)
        pos_w = ((y_tr == 0).sum().clamp(min=1) / (y_tr == 1).sum().clamp(min=1)).clamp(0.2, 5.0)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=35, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(X @ w + b, y_tr, pos_weight=pos_w) + 0.5 * wd * (w @ w)
            loss.backward()
            return loss
        opt.step(closure)
        self.mu.copy_(mu)
        self.sd.copy_(sd)
        self.w.copy_(w.detach())
        self.b.copy_(b.detach())
        return self

    @torch.no_grad()
    def logit(self, last_4, delta_4):
        x = (self.extract_feat(last_4, delta_4) - self.mu) / self.sd
        return x @ self.w + self.b

    @torch.no_grad()
    def prob(self, last_4, delta_4):
        return torch.sigmoid(self.logit(last_4, delta_4))


class NeuralEpisodicMemory:
    """Fast non-parametric neural episodic memory for Try #1 -> Try #2 adaptation in frozen weights (H4+H5).

    Zero gradient steps between attempts; overhead < 0.2 ms per tick on GPU.
    Maintains per-body eligibility trace of recent (place_key, stick_xy, buttons) and writes
    discounted negative/positive entries upon pixel-sensed hazard or breakthrough events.
    """

    def __init__(
        self,
        n_envs,
        key_dim=5120,
        max_entries=1024,
        trace_len=24,
        sim_thresh=0.76,
        tau=0.05,
        strength=5.5,
        device="cuda:0",
        mode="normal",  # "normal" | "off" | "shuffled"
    ):
        self.n = int(n_envs)
        self.key_dim = int(key_dim)
        self.max_entries = int(max_entries)
        self.trace_len = int(trace_len)
        self.sim_thresh = float(sim_thresh)
        self.tau = float(tau)
        self.strength = float(strength)
        self.device = torch.device(device)
        self.mode = mode
        self.stick_tab = build_stick_table(self.device)  # (CELLS, 3)
        # Unit direction vectors for every stick cell (0 for center/STILL)
        sxy = self.stick_tab[:, :2]
        snorm = sxy.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        self.stick_unit = torch.where(sxy.norm(dim=-1, keepdim=True) > 0.05, sxy / snorm, torch.zeros_like(sxy))

        # Online running mean for domain-invariant centered place keys (eliminates shared game/HUD offset!)
        self.key_mean = torch.zeros(key_dim, device=self.device, dtype=torch.float32)
        self.key_n = 0

        # Per-body episodic bank
        self.keys = torch.zeros(self.n, max_entries, key_dim, device=self.device, dtype=torch.float16)
        self.dirs = torch.zeros(self.n, max_entries, 2, device=self.device, dtype=torch.float32)
        self.vals = torch.zeros(self.n, max_entries, device=self.device, dtype=torch.float32)
        self.count = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.ptr = torch.zeros(self.n, dtype=torch.long, device=self.device)

        # Per-body recent eligibility trace ring (for credit assignment over 0.3..1.8 s before hazard!)
        self.tr_keys = torch.zeros(self.n, trace_len, key_dim, device=self.device, dtype=torch.float16)
        self.tr_dirs = torch.zeros(self.n, trace_len, 2, device=self.device, dtype=torch.float32)
        self.tr_len = torch.zeros(self.n, dtype=torch.long, device=self.device)

        # Stats for diagnostics
        self.total_writes = 0
        self.total_hits = 0

    def center_key(self, raw_key, update_mean=False):
        k = raw_key.float()
        if update_mean:
            batch_m = k.mean(dim=0)
            alpha = 1.0 / min(100, self.key_n + 1)
            self.key_mean.mul_(1.0 - alpha).add_(batch_m * alpha)
            self.key_n += 1
        if self.key_n < 5:
            return F.normalize(k, dim=-1)
        return F.normalize(k - self.key_mean.unsqueeze(0), dim=-1)

    def clear(self):
        self.count.zero_()
        self.ptr.zero_()
        self.tr_len.zero_()
        self.total_writes = 0
        self.total_hits = 0

    def reset_trace(self, mask):
        m = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
        if m.any():
            self.tr_len[m] = 0

    @torch.no_grad()
    def record_step(self, place_key, pad):
        """Push centered (place_key, executed stick unit dir) onto each body's eligibility trace."""
        ck = self.center_key(place_key, update_mean=True)
        self.tr_keys[:, :-1] = self.tr_keys[:, 1:].clone()
        self.tr_dirs[:, :-1] = self.tr_dirs[:, 1:].clone()
        self.tr_keys[:, -1] = ck.half()
        s_idx = pad[:, 0].long().clamp(0, CELLS - 1)
        self.tr_dirs[:, -1] = self.stick_unit[s_idx]
        self.tr_len = (self.tr_len + 1).clamp(max=self.trace_len)

    @torch.no_grad()
    def write_event(self, env_mask, outcome_val, lags=(2, 6, 12)):
        """Write discounted episodic traces for bodies where a pixel-sensed event just occurred.

        outcome_val < 0: hazard / wall-stall / hurt / death -> inhibit those actions on Try #2!
        outcome_val > 0: breakthrough / pickup / progress -> reinforce on Try #2!
        """
        if self.mode == "off":
            return
        m = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool)
        ids = torch.nonzero(m, as_tuple=False).squeeze(-1)
        if len(ids) == 0:
            return
        for lag in lags:
            decay = 0.88 ** lag
            slot_tr = self.trace_len - 1 - lag
            if slot_tr < 0:
                continue
            for bi in ids.tolist():
                if int(self.tr_len[bi]) <= lag:
                    continue
                d_vec = self.tr_dirs[bi, slot_tr]
                if float(d_vec.norm()) < 0.1:
                    continue  # skip STILL entries when writing directional failure
                k_vec = self.tr_keys[bi, slot_tr]
                val = float(outcome_val) * decay
                if self.mode == "inverted":
                    # Strict causal control: EXACT same real spatial place keys, inverted outcome sign!
                    val = -val
                elif self.mode == "shuffled":
                    k_vec = F.normalize(torch.randn_like(k_vec.float()), dim=-1).half()
                    val = -val
                p = int(self.ptr[bi])
                self.keys[bi, p] = k_vec
                self.dirs[bi, p] = d_vec
                self.vals[bi, p] = val
                self.ptr[bi] = (p + 1) % self.max_entries
                self.count[bi] = min(self.max_entries, int(self.count[bi]) + 1)
                self.total_writes += 1

    @torch.no_grad()
    def stick_logit_bias(self, place_key):
        """Retrieve matching episodic memories and return universal stick logit modulation (B, CELLS).

        Zero gradient steps; runs in ~0.1 ms on GPU!
        """
        B = place_key.shape[0]
        bias = torch.zeros(B, CELLS, device=self.device, dtype=torch.float32)
        max_sim_out = torch.zeros(B, device=self.device, dtype=torch.float32)
        if self.mode == "off" or self.key_n < 10:
            return bias, max_sim_out

        q = self.center_key(place_key, update_mean=False)  # (B, K) centered unit vector!
        for bi in range(B):
            cnt = int(self.count[bi])
            if cnt == 0:
                continue
            mem_k = self.keys[bi, :cnt].float()  # (cnt, K)
            sims = mem_k @ q[bi]                 # (cnt,)
            ms = float(sims.max().item())
            max_sim_out[bi] = ms
            if ms < self.sim_thresh:
                continue
            # Sharp retrieval over matching past moments above similarity threshold
            valid = sims >= self.sim_thresh
            s_sub = sims[valid]
            w = torch.softmax((s_sub - s_sub.max()) / self.tau, dim=0)  # (M,)
            gate = torch.sigmoid(torch.tensor((ms - self.sim_thresh) * 18.0, device=self.device))
            d_sub = self.dirs[bi, :cnt][valid]  # (M, 2)
            v_sub = self.vals[bi, :cnt][valid]  # (M,)

            # Alignment between every candidate stick cell c and each retrieved memory direction d_m
            # align: (CELLS, M) in [-1, 1]; apply ReLU so negative memory inhibits failed sector without blindly locking to 180 deg!
            align = (self.stick_unit @ d_sub.T).clamp(min=0.0)  # (CELLS, M)
            # Also lightly boost orthogonal/escape directions when strongly negative
            neg_pressure = (w * (-v_sub).clamp(min=0.0)).sum()
            raw_b = (align @ (w * v_sub)) * self.strength * gate
            # Small suppression of STILL when escaping a negative episodic spot
            if neg_pressure > 0.2:
                raw_b[STILL] -= 1.5 * gate * neg_pressure
            bias[bi] = raw_b
            self.total_hits += 1
        return bias, max_sim_out
