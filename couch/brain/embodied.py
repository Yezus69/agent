import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS, stick_dir
from couch.brain.core import Block, encode_pad, rope
from couch.brain.perception import RMSNorm

N_STICK = CELLS
N_SENSE = 8
LOG_2PI = math.log(2.0 * math.pi)
STICK_XY_41 = torch.tensor([[ux * r / 2.0, uy * r / 2.0] for ux, uy, r in map(stick_dir, range(CELLS))], dtype=torch.float32)


def make_grid_coords(g=8):
    c = torch.linspace(-1.0, 1.0, g)
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([xx.flatten(), yy.flatten()], -1)  # (64, 2)


def xy_to_cell(xy, table=None):
    # xy: (..., 2) in [-1, 1]^2 -> nearest of 41 adapter stick cells
    tab = STICK_XY_41.to(xy.device, xy.dtype) if table is None else table
    d2 = (xy.unsqueeze(-2) - tab).pow(2).sum(-1)
    return d2.argmin(dim=-1)


def cell_to_xy(cell, table=None):
    tab = STICK_XY_41.to(cell.device) if table is None else table
    return tab[cell.long().clamp(0, CELLS - 1)]


def cross_mnn_sim(V, G):
    # Bidirectional max-patch correspondence similarity (zero-parameter, view-shift tolerant)
    orig = V.shape[:-2]
    N = math.prod(orig)
    v = V.reshape(N, 64, -1).float()
    g = G.reshape(N, 64, -1).float()
    C = torch.bmm(v, g.transpose(1, 2))
    s = 0.5 * (C.amax(dim=-1).mean(dim=-1) + C.amax(dim=-2).mean(dim=-1))
    return s.view(*orig)


def goal_correspondence(V, G, has_goal, coords, temp=15.0):
    # Bidirectional geometric landmark correspondence: [shift_f(2), max_f(1), distinct_f(1), mnn_gap(1), self_s(1)]
    orig = V.shape[:-2]
    N = math.prod(orig)
    v = V.reshape(N, 64, -1).float()
    g = G.reshape(N, 64, -1).float()
    hg = has_goal.reshape(N, 1, 1).float()
    cc = coords.to(v.device, v.dtype)
    C = torch.bmm(v, g.transpose(1, 2))  # (N, 64, 64)
    w_f = F.softmax(C * temp, dim=-1)
    shift_f = (w_f @ cc) - cc[None]  # (N, 64, 2)
    max_f = C.amax(dim=-1, keepdim=True)
    distinct_f = max_f - C.mean(dim=-1, keepdim=True)
    c_rev = C - C.amax(dim=-2, keepdim=True)
    mnn_gap = (w_f * c_rev).sum(dim=-1, keepdim=True)
    self_s = C.diagonal(dim1=1, dim2=2)[..., None]
    out = torch.cat([shift_f, max_f, distinct_f, mnn_gap, self_s], -1) * hg  # (N, 64, 6)
    return out.view(*orig, 64, 6)


def pair_correspondence_stats(V_a, V_b, coords, temp=15.0):
    # Compact 12-d geometric summary between two (N, 64, D) unit patch grids
    v = V_a.float()
    g = V_b.float()
    cc = coords.to(v.device, v.dtype)
    C = torch.bmm(v, g.transpose(1, 2))  # (N, 64, 64)
    w_f = F.softmax(C * temp, dim=-1)
    shift_f = (w_f @ cc) - cc[None]
    max_f = C.amax(dim=-1)  # (N, 64)
    max_r = C.amax(dim=-2)  # (N, 64)
    distinct_f = max_f - C.mean(dim=-1)
    c_rev = C - max_r.unsqueeze(1)
    mnn_gap = (w_f * c_rev).sum(dim=-1)
    self_s = C.diagonal(dim1=1, dim2=2)
    top_f = max_f.topk(16, dim=-1).values.mean(-1)
    top_r = max_r.topk(16, dim=-1).values.mean(-1)
    return torch.stack([
        max_f.mean(-1), max_f.std(-1), top_f,
        max_r.mean(-1), max_r.std(-1), top_r,
        self_s.mean(-1), distinct_f.mean(-1), mnn_gap.mean(-1),
        shift_f.norm(dim=-1).mean(-1), shift_f[..., 0].mean(-1), shift_f[..., 1].mean(-1),
    ], dim=-1)


class ProximityHead(nn.Module):
    def __init__(self, d_vis=128, d_p=64):
        super().__init__()
        self.register_buffer("coords", make_grid_coords(8), persistent=False)
        self.proj = nn.Linear(d_vis, d_p)
        self.mlp = nn.Sequential(nn.Linear(24, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1))

    def encode_patches(self, S):
        return F.normalize(self.proj(S.to(self.proj.weight.dtype)).float(), dim=-1)

    def forward(self, S_a, V_a, S_b, V_b):
        lead = S_a.shape[:-2]
        N = math.prod(lead)
        va, vb = V_a.reshape(N, 64, -1), V_b.reshape(N, 64, -1)
        pa = self.encode_patches(S_a.reshape(N, 64, -1))
        pb = self.encode_patches(S_b.reshape(N, 64, -1))
        s_raw = pair_correspondence_stats(va, vb, self.coords)
        s_lrn = pair_correspondence_stats(pa, pb, self.coords)
        feat = torch.cat([s_raw, s_lrn], dim=-1).to(self.mlp[0].weight.dtype)
        return self.mlp(feat).squeeze(-1).float().view(*lead)

    @torch.no_grad()
    def score_against_bank(self, S_q, V_q, S_bank, V_bank):
        # S_q, V_q: (64, D); S_bank, V_bank: (M, 64, D) -> logits (M,)
        M = S_bank.shape[0]
        if M == 0:
            return S_q.new_zeros((0,), dtype=torch.float32)
        return self.forward(S_q[None].expand(M, -1, -1), V_q[None].expand(M, -1, -1), S_bank, V_bank)


class SpatialStem(nn.Module):
    def __init__(self, d_vis=128, d_out=384, d_mid=160):
        super().__init__()
        self.register_buffer("coords", make_grid_coords(8), persistent=False)
        # Per-patch inputs: S (d_vis), M (d_vis), G_masked (d_vis), corr (6), xy (2)
        c_in = 3 * d_vis + 8
        self.in_proj = nn.Conv2d(c_in, d_mid, kernel_size=1)
        self.res1 = nn.Sequential(nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, padding=1),
                                  nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, padding=1))
        self.res2 = nn.Sequential(nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, padding=1),
                                  nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, padding=1))
        self.down = nn.Sequential(nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, 64, 3, stride=2, padding=1),
                                  nn.GroupNorm(8, 64), nn.SiLU())
        self.fc = nn.Linear(64 * 16, d_out)

    def forward(self, S, M, V, G_s, G_v, has_goal):
        lead = S.shape[:-2]
        N = math.prod(lead)
        dt = self.in_proj.weight.dtype
        corr = goal_correspondence(V, G_v, has_goal, self.coords).to(dt)
        hg = has_goal.reshape(N, 1, 1).to(dt)
        xy = self.coords.to(S.device, dt)[None].expand(N, -1, -1)
        x = torch.cat([S.reshape(N, 64, -1).to(dt), M.reshape(N, 64, -1).to(dt),
                       G_s.reshape(N, 64, -1).to(dt) * hg, corr.reshape(N, 64, 6), xy], -1)
        x = x.view(N, 8, 8, -1).permute(0, 3, 1, 2).contiguous()
        x = self.in_proj(x)
        x = x + self.res1(x)
        x = x + self.res2(x)
        x = self.down(x).flatten(1)
        return self.fc(x).view(*lead, -1)


class CortexStream:
    def __init__(self, n, L, layers, heads, dh, device, dtype):
        self.L, self.ptr = L, 0
        self.k = torch.zeros(layers, n, heads, L, dh, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.valid = torch.zeros(n, L, dtype=torch.bool, device=device)
        self.pos = torch.zeros(n, dtype=torch.long, device=device)


class EmbodiedBrain(nn.Module):
    def __init__(self, d_vis=128, d=384, layers=4, heads=6, L=128, n_buttons=9, d_crl=128, dropout=0.0):
        cfg = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        super().__init__()
        self.cfg = cfg
        self.d_vis, self.d, self.n_heads, self.L, self.nb, self.d_crl = d_vis, d, heads, L, n_buttons, d_crl
        self.register_buffer("stick_xy_tab", STICK_XY_41.clone(), persistent=False)
        self.stem = SpatialStem(d_vis=d_vis, d_out=d)
        self.pad_enc = nn.Sequential(nn.Linear(3 + n_buttons, d), nn.SiLU(), nn.Linear(d, d))
        self.sense_enc = nn.Sequential(nn.Linear(N_SENSE, d // 2), nn.SiLU(), nn.Linear(d // 2, d))
        self.in_norm = RMSNorm(d)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.norm = RMSNorm(d)

        # Smooth continuous 2D analog stick policy with learned Stick-Hold Gate (human temporal commitment!) + independent buttons
        self.pi_hold = nn.Linear(d, 1)
        self.pi_stick_mu = nn.Linear(d, 2)
        self.pi_stick_logstd = nn.Linear(d, 2)
        self.pi_btn = nn.Linear(d, n_buttons)
        nn.init.normal_(self.pi_hold.weight, std=0.01)
        nn.init.constant_(self.pi_hold.bias, 0.4)  # ~60% initial hold -> smooth ~0.25-0.5s runs without wall-lock!
        nn.init.normal_(self.pi_stick_mu.weight, std=0.01)
        nn.init.zeros_(self.pi_stick_mu.bias)
        nn.init.normal_(self.pi_stick_logstd.weight, std=0.01)
        nn.init.constant_(self.pi_stick_logstd.bias, -1.1)  # std ~ 0.33: smooth local exploration
        nn.init.normal_(self.pi_btn.weight, std=0.01)
        nn.init.constant_(self.pi_btn.bias, -2.2)

        # Twin mode value heads: explore (has_goal=0) vs goal-homing (has_goal=1)
        self.v_exp = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.v_goal = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))

        # Self-supervised sensorimotor aux heads (in-context system ID)
        self.inv_head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 2 + n_buttons))
        self.fwd_head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 17))

        # Self-supervised proximity / arrival detector (H1-strict, zero telemetry)
        self.prox = ProximityHead(d_vis=d_vis, d_p=64)

        # Prior-free Dueling Contrastive Goal Q-Critic: Q_crl(h, a, G) = (z_s(h) + A(h, a)) . z_g(G)
        # Contrasts ONLY over goals (never a_exec vs uniform a), so it is mathematically immune to action-prior cheating!
        self.crl_s = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d_crl))
        self.crl_sa = nn.Sequential(nn.Linear(d + 2 + n_buttons, d), nn.SiLU(), nn.Linear(d, d_crl))
        self.crl_g_conv = nn.Sequential(nn.Conv2d(d_vis, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
                                        nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU())
        self.crl_g_fc = nn.Linear(64 * 4, d_crl)
        self.crl_log_temp = nn.Parameter(torch.tensor(math.log(10.0)))

    def _tick_emb(self, S, M, V, G_s, G_v, has_goal, prev_pad, sense):
        vis = self.stem(S, M, V, G_s, G_v, has_goal)
        pe = self.pad_enc(encode_pad(prev_pad, self.nb).to(vis.device, vis.dtype))
        se = self.sense_enc(sense.to(vis.device, vis.dtype))
        return self.in_norm(vis + pe + se), vis

    def heads(self, h, has_goal):
        hl = self.pi_hold(h).squeeze(-1).float().clamp(-2.5, 1.35)  # hold prob capped at <= 79.4% (never wall-locks!)
        mu = self.pi_stick_mu(h).float().clamp(-3.5, 3.5)
        logstd = self.pi_stick_logstd(h).float().clamp(-2.0, -0.85)
        bl = self.pi_btn(h).float()
        ve = self.v_exp(h).squeeze(-1).float()
        vg = self.v_goal(h).squeeze(-1).float()
        hg = has_goal.float()
        val = (1.0 - hg) * ve + hg * vg
        return hl, mu, logstd, bl, val

    def forward_seq(self, S, M, V, G_s, G_v, has_goal, prev_pad, sense, seg):
        B, T = S.shape[:2]
        x, vis = self._tick_emb(S, M, V, G_s, G_v, has_goal, prev_pad, sense)
        tick = torch.arange(T, device=x.device)
        dt = tick[:, None] - tick[None]
        mask = ((dt >= 0) & (dt < self.L))[None] & (seg[:, :, None] == seg[:, None])
        cs = tuple(a[None, None] for a in rope(tick, self.d // self.n_heads))
        for blk in self.blocks:
            x = blk(x, mask[:, None], cs)
        h = self.norm(x)
        hl, mu, logstd, bl, val = self.heads(h, has_goal)
        return h, vis, hl, mu, logstd, bl, val

    forward = forward_seq

    def new_stream(self, n=1, device=None, dtype=None):
        p = next(self.parameters())
        return CortexStream(n, self.L, len(self.blocks), self.n_heads, self.d // self.n_heads,
                            device or p.device, dtype or p.dtype)

    def step(self, st, S, M, V, G_s, G_v, has_goal, prev_pad, sense, new=None):
        if new is not None:
            m = torch.as_tensor(new, device=st.valid.device).bool()
            st.valid[m] = False
            st.pos[m] = 0
        x, _ = self._tick_emb(S, M, V, G_s, G_v, has_goal, prev_pad, sense)
        x = x.unsqueeze(1)
        st.valid[:, st.ptr] = True
        mask = st.valid[:, None, None]
        cs = tuple(a[:, None, None] for a in rope(st.pos, self.d // self.n_heads))
        for i, blk in enumerate(self.blocks):
            x = blk.step(x, st.k[i], st.v[i], st.ptr, mask, cs)
        h = self.norm(x.squeeze(1))
        st.ptr = (st.ptr + 1) % st.L
        st.pos += 1
        hl, mu, logstd, bl, val = self.heads(h, has_goal)
        return h, hl, mu, logstd, bl, val

    @staticmethod
    def _squash_logp(mu, logstd, u):
        std = logstd.exp()
        lp = -0.5 * (((u - mu) / std).pow(2) + 2.0 * logstd + LOG_2PI)
        corr = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        return (lp - corr).sum(-1)

    def sample_pad(self, hl, mu, logstd, bl, prev_stick=None, allowed=None, deterministic=False):
        can_hold = (prev_stick is not None)
        if deterministic:
            keep = (hl > 0).float() if can_hold else torch.zeros_like(hl)
            u = mu
            btn = (bl > 0).long()
        else:
            keep = torch.distributions.Bernoulli(logits=hl).sample() if can_hold else torch.zeros_like(hl)
            u = mu + logstd.exp() * torch.randn_like(mu)
            btn = torch.distributions.Bernoulli(logits=bl).sample().long()
        if can_hold:
            # Never lock onto center-still (12) on the very first tick via hold
            is_still = (prev_stick.long() == 12)
            keep = torch.where(is_still, torch.zeros_like(keep), keep)
        u = u.clamp(-4.0, 4.0)
        xy_new = torch.tanh(u)
        stick_new = xy_to_cell(xy_new, self.stick_xy_tab)
        if can_hold:
            stick = torch.where(keep > 0.5, prev_stick.long(), stick_new)
            xy = torch.where((keep > 0.5)[..., None], cell_to_xy(prev_stick, self.stick_xy_tab), xy_new)
            lp_h = -F.binary_cross_entropy_with_logits(hl, keep, reduction="none") * (~is_still).float()
        else:
            stick = stick_new
            xy = xy_new
            lp_h = torch.zeros_like(hl)
        if allowed is not None:
            m = torch.as_tensor(allowed, device=btn.device, dtype=torch.bool)
            btn = btn * m[:btn.shape[-1]].long()
        lp_s = self._squash_logp(mu, logstd, u) * (1.0 - keep)
        lp_b = -F.binary_cross_entropy_with_logits(bl, btn.float(), reduction="none")
        if allowed is not None:
            m = torch.as_tensor(allowed, device=btn.device, dtype=torch.float32)
            lp_b = lp_b * m[:btn.shape[-1]]
        logp = lp_h + lp_s + lp_b.sum(-1)
        pad = torch.cat([stick[..., None], btn], -1)
        return pad, u, xy, keep, logp

    def eval_pad(self, hl, mu, logstd, bl, stick_u, keep, pad, prev_stick=None, allowed=None):
        btn = (pad[..., 1:1 + self.nb] > 0).float()
        if prev_stick is not None:
            is_still = (prev_stick.long() == 12)
            lp_h = -F.binary_cross_entropy_with_logits(hl, keep.float(), reduction="none") * (~is_still).float()
            ph = torch.sigmoid(hl).clamp(1e-6, 1.0 - 1e-6)
            ent_h = -(ph * ph.log() + (1.0 - ph) * (1.0 - ph).log()) * (~is_still).float()
        else:
            lp_h = torch.zeros_like(hl)
            ent_h = torch.zeros_like(hl)
        lp_s = self._squash_logp(mu, logstd, stick_u.float().clamp(-4.0, 4.0)) * (1.0 - keep.float())
        ent_s = (0.5 * (1.0 + LOG_2PI) + logstd).sum(-1) * (1.0 - keep.float()) + 0.5 * ent_h
        lp_b = -F.binary_cross_entropy_with_logits(bl, btn, reduction="none")
        pb = torch.sigmoid(bl).clamp(1e-6, 1.0 - 1e-6)
        ent_b = -(pb * pb.log() + (1.0 - pb) * (1.0 - pb).log())
        if allowed is not None:
            m = torch.as_tensor(allowed, device=bl.device, dtype=torch.float32)
            lp_b = lp_b * m[:bl.shape[-1]]
            ent_b = ent_b * m[:bl.shape[-1]]
        return lp_h + lp_s + lp_b.sum(-1), ent_s, ent_b.sum(-1)

    def aux_losses(self, h, vis, pad, M, d_step, seg):
        ok = seg[:, :-1] == seg[:, 1:]
        if not bool(ok.any()):
            z = h.new_zeros(())
            return z, z, z
        ht = h[:, :-1][ok]
        vn = vis[:, 1:][ok]
        pt = pad[:, :-1][ok]
        # 1. Inverse dynamics: (h_t, vis_{t+1}) -> continuous (sx, sy) + buttons
        inv = self.inv_head(torch.cat([ht, vn], -1)).float()
        xy_t = cell_to_xy(pt[:, 0], self.stick_xy_tab)
        l_inv_s = F.smooth_l1_loss(inv[:, :2], xy_t)
        l_inv_b = F.binary_cross_entropy_with_logits(inv[:, 2:], (pt[:, 1:1 + self.nb] > 0).float())
        l_inv = l_inv_s + 0.5 * l_inv_b
        # Direction cosine metric on non-center stick ticks
        moving = xy_t.norm(dim=-1) > 0.2
        inv_cos = F.cosine_similarity(inv[moving, :2], xy_t[moving], dim=-1).mean() if bool(moving.any()) else h.new_zeros(())
        # 2. Forward visual-motion effect: (h_t, pad_t) -> (4x4 motion norm, d_step_{t+1})
        pe = self.pad_enc(encode_pad(pt, self.nb).to(ht.device, ht.dtype))
        fwd = self.fwd_head(torch.cat([ht, pe], -1)).float()
        mn = M[:, 1:][ok].float().norm(dim=-1).view(-1, 8, 8)
        m4 = F.avg_pool2d(mn[:, None], 2).flatten(1)
        ds = d_step[:, 1:][ok].float().unsqueeze(-1)
        l_fwd = F.smooth_l1_loss(fwd, torch.cat([m4, ds], -1))
        return l_inv, l_fwd, inv_cos

    def prox_loss(self, S, V, seg, d_step, n_pos=64, n_hard=64, n_cross=32):
        # Self-supervised same-episode proximity/arrival training (zero telemetry, H1-strict)
        B, T = S.shape[:2]
        dev = S.device
        if T < 18:
            z = S.new_zeros((), dtype=torch.float32)
            return z, z
        cum_d = d_step.float().cumsum(dim=1)
        bp = torch.randint(0, B, (n_pos,), device=dev)
        t1p = torch.randint(0, T - 2, (n_pos,), device=dev)
        t2p = (t1p + torch.randint(0, 3, (n_pos,), device=dev)).clamp(max=T - 1)
        ok_p = (seg[bp, t1p] == seg[bp, t2p]) & ((cum_d[bp, t2p] - cum_d[bp, t1p]).abs() < 0.16)
        bh = torch.randint(0, B, (n_hard,), device=dev)
        t1h = torch.randint(0, T - 14, (n_hard,), device=dev)
        t2h = (t1h + torch.randint(12, min(T - 1, 80), (n_hard,), device=dev)).clamp(max=T - 1)
        ok_h = (seg[bh, t1h] == seg[bh, t2h]) & ((cum_d[bh, t2h] - cum_d[bh, t1h]).abs() > 0.24)
        bc1 = torch.randint(0, B, (n_cross,), device=dev)
        bc2 = (bc1 + torch.randint(1, max(2, B), (n_cross,), device=dev)) % B
        t1c = torch.randint(0, T, (n_cross,), device=dev)
        t2c = torch.randint(0, T, (n_cross,), device=dev)
        if int(ok_p.sum()) < 4 or int(ok_h.sum()) < 4:
            z = S.new_zeros((), dtype=torch.float32)
            return z, z
        bp, t1p, t2p = bp[ok_p], t1p[ok_p], t2p[ok_p]
        bh, t1h, t2h = bh[ok_h], t1h[ok_h], t2h[ok_h]
        Sa = torch.cat([S[bp, t1p], S[bh, t1h], S[bc1, t1c]], 0)
        Va = torch.cat([V[bp, t1p], V[bh, t1h], V[bc1, t1c]], 0)
        Sb = torch.cat([S[bp, t2p], S[bh, t2h], S[bc2, t2c]], 0)
        Vb = torch.cat([V[bp, t2p], V[bh, t2h], V[bc2, t2c]], 0)
        y = torch.cat([torch.ones(len(bp), device=dev), torch.zeros(len(bh) + len(bc1), device=dev)], 0)
        logits = self.prox(Sa, Va, Sb, Vb)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        acc = ((logits > 0).float() == y).float().mean()
        return loss, acc

    def encode_crl_goal(self, S_g):
        lead = S_g.shape[:-2]
        N = math.prod(lead)
        dt = self.crl_g_conv[0].weight.dtype
        x = S_g.reshape(N, 8, 8, -1).permute(0, 3, 1, 2).contiguous().to(dt)
        z = self.crl_g_fc(self.crl_g_conv(x).flatten(1)).float()
        return F.normalize(z, dim=-1).view(*lead, -1)

    def encode_crl_sa(self, h, xy, btn):
        dt = self.crl_sa[0].weight.dtype
        zs = self.crl_s(h.to(dt)).float()
        inp = torch.cat([h.to(dt), xy.to(dt), btn.to(dt)], -1)
        za = self.crl_sa(inp).float()
        return F.normalize(zs + za, dim=-1)

    def crl_loss(self, h, S, pad, seg, d_step, n_anchors=96, gamma=0.92):
        # Strictly Prior-Free Within-Episode Goal Contrast:
        # Contrasts TRUE future goal g+ against 15 same-episode hard negative goals g-!
        # Since action a_t is FIXED across g+ and g-, the critic CANNOT cheat via pi(a)!
        B, T = S.shape[:2]
        dev = S.device
        if T < 24:
            z = h.new_zeros((), dtype=torch.float32)
            return z, z
        cum_d = d_step.float().cumsum(dim=1)
        b = torch.randint(0, B, (n_anchors,), device=dev)
        t = torch.randint(0, T - 6, (n_anchors,), device=dev)
        u = torch.rand(n_anchors, device=dev).clamp(1e-5, 1.0 - 1e-5)
        k = (3 + (u.log() / math.log(gamma)).floor().long()).clamp(3, 28)
        tf = (t + k).clamp(max=T - 1)
        xy = cell_to_xy(pad[b, t, 0], self.stick_xy_tab)
        ok = (seg[b, t] == seg[b, tf]) & ((cum_d[b, tf] - cum_d[b, t]) > 0.12)
        if int(ok.sum()) < 8:
            z = h.new_zeros((), dtype=torch.float32)
            return z, z
        b, t, tf, xy = b[ok], t[ok], tf[ok], xy[ok]
        M = len(b)
        ht = h[b, t].detach()
        btn = (pad[b, t, 1:1 + self.nb] > 0).float()
        z_g = self.encode_crl_goal(S[b, tf])  # (M, d_crl)
        temp = self.crl_log_temp.exp().clamp(2.0, 30.0)

        # Zero-mean action advantage centering across 8 compass directions
        angs = torch.arange(8, device=dev, dtype=torch.float32) * (math.pi / 4.0)
        c8 = torch.stack([angs.cos(), angs.sin()], -1)  # (8, 2)
        dt = self.crl_sa[0].weight.dtype
        zs = self.crl_s(ht.to(dt)).float()  # (M, d_crl)
        za_exec = self.crl_sa(torch.cat([ht.to(dt), xy.to(dt), btn.to(dt)], -1)).float()
        h8 = ht[:, None].expand(-1, 8, -1).to(dt)
        b8 = btn[:, None].expand(-1, 8, -1).to(dt)
        za_mean = self.crl_sa(torch.cat([h8, c8[None].expand(M, -1, -1).to(dt), b8], -1)).float().mean(dim=1)
        z_sa = F.normalize(zs + (za_exec - za_mean), dim=-1)  # (M, d_crl)

        # Within-episode hard-negative goal contrast (1 true future vs 15 distant ticks in the SAME episode!)
        Kneg = 15
        t_neg = torch.randint(0, T, (M, Kneg), device=dev)
        near_f = (t_neg - tf[:, None]).abs() < 16
        t_neg = torch.where(near_f, (tf[:, None] + 24 + torch.arange(Kneg, device=dev)[None] * 5) % T, t_neg)
        S_neg = S[b[:, None].expand(-1, Kneg), t_neg]
        z_gn = self.encode_crl_goal(S_neg)  # (M, Kneg, d_crl)
        z_all_g = torch.cat([z_g[:, None], z_gn], dim=1)  # (M, 1 + Kneg, d_crl)
        lg_goal = (z_sa[:, None] * z_all_g).sum(-1) * temp
        l_goal = F.cross_entropy(lg_goal, torch.zeros(M, dtype=torch.long, device=dev))
        # Also train state-only baseline zs to predict g+ so (za_exec - za_mean) focuses purely on action-dependent residual!
        lg_s = (F.normalize(zs, dim=-1)[:, None] * z_all_g).sum(-1) * temp
        l_s = F.cross_entropy(lg_s, torch.zeros(M, dtype=torch.long, device=dev))
        acc_goal = (lg_goal.argmax(-1) == 0).float().mean()
        return l_goal + 0.5 * l_s, acc_goal

    @torch.no_grad()
    def crl_advantage(self, h, pad, S_g, n_alt=8):
        lead = h.shape[:-1]
        N = math.prod(lead)
        dev = h.device
        hf = h.reshape(N, -1)
        xy = cell_to_xy(pad[..., 0].reshape(N), self.stick_xy_tab)
        btn = (pad[..., 1:1 + self.nb].reshape(N, self.nb) > 0).float()
        z_g = self.encode_crl_goal(S_g.reshape(N, 64, -1))
        dt = self.crl_sa[0].weight.dtype
        za_ex = self.crl_sa(torch.cat([hf.to(dt), xy.to(dt), btn.to(dt)], -1)).float()
        angs = torch.arange(n_alt, device=dev, dtype=torch.float32) * (2.0 * math.pi / n_alt)
        c8 = torch.stack([angs.cos(), angs.sin()], -1).to(dt)
        za_alt = self.crl_sa(torch.cat([hf[:, None].expand(-1, n_alt, -1).to(dt), c8[None].expand(N, -1, -1),
                                        btn[:, None].expand(-1, n_alt, -1).to(dt)], -1)).float()
        adv_vec = za_ex - za_alt.mean(dim=1)
        return (F.normalize(adv_vec, dim=-1) * z_g).sum(-1).view(*lead)

    @torch.no_grad()
    def hindsight_inputs(self, S, M, V, pad, prev_pad, sense, seg, d_step):
        # Chunk-consistent hindsight with REAL temporal d_pb (matches live goal pursuit 1-to-1!)
        B, T = S.shape[:2]
        dev = S.device
        cum_d = d_step.float().cumsum(dim=1)
        C = int(torch.randint(20, 34, (1,)).item())
        phase = torch.randint(0, C, (B, 1), device=dev)
        t_idx = torch.arange(T, device=dev)[None].expand(B, T)
        t_fut = (((t_idx + phase) // C + 1) * C - phase).clamp(max=T - 1)
        b_idx = torch.arange(B, device=dev)[:, None].expand(B, T)
        same_ep = (seg[b_idx, t_fut] == seg) & (t_fut > t_idx + 2)
        G_s = S[b_idx, t_fut]
        G_v = V[b_idx, t_fut]
        cmnn = cross_mnn_sim(V, G_v)
        prox_p = torch.sigmoid(self.prox(S, V, G_s, G_v))
        p_blend = 0.65 * prox_p + 0.35 * cmnn
        d_pb = torch.zeros_like(p_blend)
        same_chunk = (t_fut[:, 1:] == t_fut[:, :-1]) & (seg[:, 1:] == seg[:, :-1])
        d_pb[:, 1:] = torch.where(same_chunk, p_blend[:, 1:] - p_blend[:, :-1], torch.zeros_like(p_blend[:, 1:]))
        moved = ((cum_d[b_idx, t_fut] - cum_d) > 0.14) & (d_step > 0.015) & same_ep
        hg = torch.ones(B, T, device=dev, dtype=torch.float32)
        drop_prev = torch.rand(B, T, device=dev) < 0.35
        pp = prev_pad.clone()
        pp[drop_prev] = 0
        pp[..., 0] = torch.where(drop_prev, torch.full_like(pp[..., 0], 12), pp[..., 0])
        hs_sense = sense.clone()
        hs_sense[..., 2] = cmnn
        hs_sense[..., 3] = prox_p
        hs_sense[..., 4] = d_pb
        hs_sense[..., 5] = 1.0
        return G_s, G_v, hg, pp, hs_sense, moved

    def crl_actor_loss(self, h_detach, mu, bl, G_s, mask):
        # Differentiable Contrastive Actor-Critic: directly steer continuous stick tanh(mu) toward higher Q_crl(h, a, G_s)!
        if not bool(mask.any()):
            return mu.new_zeros((), dtype=torch.float32)
        hd = h_detach[mask]
        xy = torch.tanh(mu[mask])
        btn = torch.sigmoid(bl[mask])
        sg = G_s[mask]
        # Freeze Q_crl weights during actor gradient step so gradients flow strictly into (mu, bl)!
        frozen = (*self.crl_s.parameters(), *self.crl_sa.parameters(), *self.crl_g_conv.parameters(), *self.crl_g_fc.parameters())
        for p in frozen:
            p.requires_grad_(False)
        try:
            with torch.no_grad():
                z_g = self.encode_crl_goal(sg)
            z_sa = self.encode_crl_sa(hd, xy, btn)
            q = (z_sa * z_g).sum(-1)
            return -q.mean()
        finally:
            for p in frozen:
                p.requires_grad_(True)

    def hindsight_awr_loss(self, hl, mu, logstd, bl, stick_u, keep, pad, prev_pad, h_detach, G_s, moved, allowed=None):
        if not bool(moved.any()):
            z = mu.new_zeros((), dtype=torch.float32)
            return z, z
        adv = self.crl_advantage(h_detach, pad, G_s)
        xy_true = cell_to_xy(pad[..., 0], self.stick_xy_tab)
        # 8-sector inverse-frequency directional balancing -> mathematically eliminates UP-prior collapse!
        ang = torch.atan2(xy_true[..., 1], xy_true[..., 0])
        octant = ((ang + math.pi) / (math.pi / 4.0)).long().clamp(0, 7)
        m_f = moved.float()
        counts = torch.zeros(8, device=mu.device)
        counts.scatter_add_(0, octant.reshape(-1), m_f.reshape(-1))
        mean_c = m_f.sum() / 8.0
        dir_w = (mean_c / (counts[octant] + 1.0)).clamp(0.25, 4.0)
        w = m_f * dir_w * torch.where(adv > 0.0, torch.exp((adv * 4.0).clamp(0.0, 1.5)), torch.full_like(adv, 0.25))
        ws = w.sum().clamp(min=1.0)
        zero_keep = torch.zeros_like(keep)
        lp, _, _ = self.eval_pad(hl, mu, logstd, bl, stick_u, zero_keep, pad, prev_stick=None, allowed=allowed)
        loss = -(lp * w).sum() / ws
        xy_pred = torch.tanh(mu)
        cos = (F.cosine_similarity(xy_pred, xy_true, dim=-1) * m_f).sum() / m_f.sum().clamp(min=1.0)
        return loss, cos


class EpisodicViewMemory:
    def __init__(self, n_envs, cap=192, d=128, device="cuda"):
        self.n, self.cap, self.d, self.dev = int(n_envs), int(cap), int(d), torch.device(device)
        self.buf = torch.zeros(self.n, self.cap, 64, self.d, dtype=torch.float16, device=self.dev)
        self.raw = torch.zeros(self.n, self.cap, 64, self.d, dtype=torch.float16, device=self.dev)
        self.count = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.ptr = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.last_v = torch.zeros(self.n, 64, self.d, dtype=torch.float32, device=self.dev)
        self.has_last = torch.zeros(self.n, dtype=torch.bool, device=self.dev)

    def reset(self, mask=None):
        if mask is None:
            self.count.zero_(); self.ptr.zero_(); self.has_last.zero_()
        else:
            m = torch.as_tensor(mask, device=self.dev).bool()
            self.count[m] = 0; self.ptr[m] = 0; self.has_last[m] = False

    @torch.no_grad()
    def step(self, S, V, store=True, add_thresh=0.14):
        # V: (B, 64, d) unit float32, S: (B, 64, d) normed float32
        d_step = torch.where(self.has_last, 1.0 - (V * self.last_v).sum(-1).mean(-1), torch.zeros(self.n, device=self.dev))
        self.last_v.copy_(V)
        self.has_last.fill_(True)
        has_mem = self.count > 0
        # Blended token-wise + global pooled similarity resists in-place camera-wiggle novelty exploits
        sim_tok = torch.einsum("bkd,bmkd->bm", V.half(), self.buf).float().div_(64.0)
        vp = F.normalize(V.mean(1), dim=-1).half()
        bp = F.normalize(self.buf.float().mean(2), dim=-1).half()
        sim_pool = torch.einsum("bd,bmd->bm", vp, bp).float()
        sim_all = 0.65 * sim_tok + 0.35 * sim_pool
        valid = torch.arange(self.cap, device=self.dev)[None] < self.count[:, None]
        sim_max = sim_all.masked_fill(~valid, -1.0).amax(dim=1)
        d_novel = torch.where(has_mem, (1.0 - sim_max).clamp(0.0, 2.0), torch.zeros(self.n, device=self.dev))
        if store is not False:
            s_mask = True if store is True else torch.as_tensor(store, device=self.dev, dtype=torch.bool)
            should_add = (~has_mem) | (s_mask & (d_novel >= add_thresh) & (d_step >= 0.015) & (self.count < self.cap))
            if bool(should_add.any()):
                ii = should_add.nonzero().squeeze(1)
                pp = self.ptr[ii]
                self.buf[ii, pp] = V[ii].half()
                self.raw[ii, pp] = S[ii].half()
                self.ptr[ii] = (pp + 1) % self.cap
                self.count[ii] = (self.count[ii] + 1).clamp(max=self.cap)
        return d_step, d_novel
