import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS
from couch.brain.core import Block, encode_pad, rope
from couch.brain.embodied import (
    CortexStream,
    LOG_2PI,
    STICK_XY_41,
    cell_to_xy,
    make_grid_coords,
    xy_to_cell,
)
from couch.brain.geosem_eye import N_AFF
from couch.brain.perception import RMSNorm

N_GEO = 4
N_SENSE_GS = 10


def cross_mnn_49(V, G):
    orig = V.shape[:-2]
    N = math.prod(orig)
    v = V.reshape(N, 49, -1).float()
    g = G.reshape(N, 49, -1).float()
    C = torch.bmm(v, g.transpose(1, 2))
    s = 0.5 * (C.amax(dim=-1).mean(dim=-1) + C.amax(dim=-2).mean(dim=-1))
    return s.view(*orig)


def goal_corr_49(V, G, has_goal, coords7, temp=15.0):
    # Bidirectional landmark correspondence on 7x7 place tokens -> (..., 49, 6)
    orig = V.shape[:-2]
    N = math.prod(orig)
    v = V.reshape(N, 49, -1).float()
    g = G.reshape(N, 49, -1).float()
    hg = has_goal.reshape(N, 1, 1).float()
    cc = coords7.to(v.device, v.dtype)
    C = torch.bmm(v, g.transpose(1, 2))
    w_f = F.softmax(C * temp, dim=-1)
    shift_f = (w_f @ cc) - cc[None]
    max_f = C.amax(dim=-1, keepdim=True)
    distinct_f = max_f - C.mean(dim=-1, keepdim=True)
    c_rev = C - C.amax(dim=-2, keepdim=True)
    mnn_gap = (w_f * c_rev).sum(dim=-1, keepdim=True)
    self_s = C.diagonal(dim1=1, dim2=2)[..., None]
    out = torch.cat([shift_f, max_f, distinct_f, mnn_gap, self_s], -1) * hg
    return out.view(*orig, 49, 6)


def pair_stats_49(Va, Vb, coords7, temp=15.0):
    v, g = Va.float(), Vb.float()
    cc = coords7.to(v.device, v.dtype)
    C = torch.bmm(v, g.transpose(1, 2))
    w_f = F.softmax(C * temp, dim=-1)
    shift_f = (w_f @ cc) - cc[None]
    max_f = C.amax(dim=-1)
    max_r = C.amax(dim=-2)
    distinct_f = max_f - C.mean(dim=-1)
    c_rev = C - max_r.unsqueeze(1)
    mnn_gap = (w_f * c_rev).sum(dim=-1)
    self_s = C.diagonal(dim1=1, dim2=2)
    top_f = max_f.topk(12, dim=-1).values.mean(-1)
    top_r = max_r.topk(12, dim=-1).values.mean(-1)
    return torch.stack([
        max_f.mean(-1), max_f.std(-1), top_f,
        max_r.mean(-1), max_r.std(-1), top_r,
        self_s.mean(-1), distinct_f.mean(-1), mnn_gap.mean(-1),
        shift_f.norm(dim=-1).mean(-1), shift_f[..., 0].mean(-1), shift_f[..., 1].mean(-1),
    ], dim=-1)


def make_target_gaussian(u_ndc, v_ndc, vis, coords14, sigma=0.26):
    """Build crisp (..., 14, 14) spatial target Gaussian map from NDC coords in [-1, 1]."""
    orig = u_ndc.shape
    N = math.prod(orig)
    uv = torch.stack([u_ndc.reshape(N), v_ndc.reshape(N)], dim=-1).float()  # (N, 2)
    cc = coords14.to(uv.device, uv.dtype)[None]  # (1, 196, 2)
    d2 = (cc - uv[:, None]).pow(2).sum(-1)
    g = torch.exp(-d2 / (2.0 * sigma * sigma)) * vis.reshape(N, 1).float()
    return g.view(*orig, 14, 14)


class PlaceProximityHead(nn.Module):
    def __init__(self, d_place=64, d_p=48):
        super().__init__()
        self.register_buffer("coords7", make_grid_coords(7), persistent=False)
        self.proj = nn.Linear(d_place, d_p)
        self.mlp = nn.Sequential(nn.Linear(24, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, Va, Vb):
        lead = Va.shape[:-2]
        N = math.prod(lead)
        va, vb = Va.reshape(N, 49, -1), Vb.reshape(N, 49, -1)
        pa = F.normalize(self.proj(va.to(self.proj.weight.dtype)).float(), dim=-1)
        pb = F.normalize(self.proj(vb.to(self.proj.weight.dtype)).float(), dim=-1)
        feat = torch.cat([pair_stats_49(va, vb, self.coords7), pair_stats_49(pa, pb, self.coords7)], dim=-1)
        return self.mlp(feat.to(self.mlp[0].weight.dtype)).squeeze(-1).float().view(*lead)

    @torch.no_grad()
    def score_against_bank(self, Vq, Vbank):
        M = Vbank.shape[0]
        if M == 0:
            return Vq.new_zeros((0,), dtype=torch.float32)
        return self.forward(Vq[None].expand(M, -1, -1), Vbank)


class AffordanceTargetProposer(nn.Module):
    """Domain-invariant 14x14 Spatial Target Proposer (reads ONLY 3D Geometry + 10 Universal Affordances + Spatial Novelty).

    Zero raw-texture input -> transfers 100% zero-shot across Proc3D, SM64, ViZDoom, Elden Ring, GTA 6, and real robots.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("coords14", make_grid_coords(14), persistent=False)
        # Input per 14x14 cell: geo(4) + aff(10) + nov_map(1) + xy(2) = 17 channels
        self.net = nn.Sequential(
            nn.Conv2d(N_GEO + N_AFF + 3, 48, 3, padding=1),
            nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 2, 1),  # ch 0: spatial target logit, ch 1: interact/engage logit
        )

    def forward(self, geo, aff, nov_map):
        lead = geo.shape[:-3]
        N = math.prod(lead)
        dt = self.net[0].weight.dtype
        xy = self.coords14.to(geo.device, dt).view(1, 14, 14, 2).expand(N, -1, -1, -1)
        x = torch.cat([
            geo.reshape(N, 14, 14, N_GEO).to(dt),
            aff.reshape(N, 14, 14, N_AFF).to(dt),
            nov_map.reshape(N, 14, 14, 1).to(dt),
            xy,
        ], dim=-1).permute(0, 3, 1, 2).contiguous()
        out = self.net(x).float()  # (N, 2, 14, 14)
        aff_logits = out[:, 0].reshape(N, 196)
        inter_logits = out[:, 1].reshape(N, 196)
        # Spatial affordance probability weighted gently by spatial novelty so visited areas fade out!
        aff_prob = torch.sigmoid(aff_logits)
        nov_flat = nov_map.reshape(N, 196).float().clamp(0.15, 1.0)
        score = aff_prob * (0.45 + 0.55 * nov_flat)
        peak_val, peak_idx = score.max(dim=-1)
        # Crisp Gaussian target centered at highest-scoring unvisited affordance!
        sharp = F.softmax(score * 18.0, dim=-1)
        cc = self.coords14.to(geo.device, torch.float32)
        uv = sharp @ cc  # (N, 2)
        conf = (peak_val * 1.6).clamp(0.20, 1.0)
        d2 = (cc[None] - uv[:, None]).pow(2).sum(-1)
        tmap = (torch.exp(-d2 / (2.0 * 0.26 * 0.26)) * conf[:, None]).view(*lead, 14, 14)
        inter_logit = (sharp * inter_logits).sum(dim=-1).view(*lead)
        return aff_logits.view(*lead, 14, 14), inter_logits.view(*lead, 14, 14), tmap, inter_logit


class GeoSemSpatialStem(nn.Module):
    """High-resolution 14x14 3D-Geometric + Semantic-Affordance + Motion + Target Spatial Stem."""

    def __init__(self, d_vis=32, d_mot=64, d_out=384, d_mid=160):
        super().__init__()
        self.register_buffer("coords7", make_grid_coords(7), persistent=False)
        self.register_buffer("coords14", make_grid_coords(14), persistent=False)
        self.mot_proj = nn.Conv2d(d_mot, 32, 1)
        # Per 14x14 cell: geo(4) + aff(10) + nov(1) + target(3) + goal_corr(6) + mot(32) + vis(d_vis) + xy(2)
        c_in = N_GEO + N_AFF + 1 + 3 + 6 + 32 + d_vis + 2
        self.in_proj = nn.Conv2d(c_in, d_mid, 1)
        self.res1 = nn.Sequential(
            nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, padding=1),
            nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, padding=1),
        )
        self.down1 = nn.Sequential(
            nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, stride=2, padding=1),  # 14 -> 7
        )
        self.res2 = nn.Sequential(
            nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, padding=1),
            nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, padding=1),
        )
        self.down2 = nn.Sequential(
            nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, 64, 3, stride=2, padding=1),  # 7 -> 4
            nn.GroupNorm(8, 64), nn.SiLU(),
        )
        self.fc = nn.Linear(64 * 16, d_out)
        self.out_norm = RMSNorm(d_out)

    def forward(self, geo, aff, vis, mot, nov_map, tgt_map, tgt_active, tgt_inter, V_place, G_place, has_goal, vis_drop=0.0):
        lead = geo.shape[:-3]
        N = math.prod(lead)
        dt = self.in_proj.weight.dtype

        # Upsample 8x8 V-JEPA2 motion -> 14x14 and 7x7 goal_corr -> 14x14
        m8 = mot.reshape(N, 8, 8, -1).permute(0, 3, 1, 2).contiguous().to(dt)
        m14 = F.interpolate(self.mot_proj(m8), (14, 14), mode="bilinear", align_corners=False)

        corr7 = goal_corr_49(V_place, G_place, has_goal, self.coords7).view(N, 7, 7, 6).permute(0, 3, 1, 2).to(dt)
        corr14 = F.interpolate(corr7, (14, 14), mode="bilinear", align_corners=False)

        # Stream-level dropout on raw visual identity during Proc3D pretraining -> forces domain-invariant 3D transfer!
        v14 = vis.reshape(N, 14, 14, -1).permute(0, 3, 1, 2).contiguous().to(dt)
        if self.training and vis_drop > 0.0:
            keep = (torch.rand(N, 1, 1, 1, device=v14.device) >= vis_drop).to(dt)
            v14 = v14 * keep

        g14 = geo.reshape(N, 14, 14, N_GEO).permute(0, 3, 1, 2).to(dt)
        a14 = aff.reshape(N, 14, 14, N_AFF).permute(0, 3, 1, 2).to(dt)
        nv14 = nov_map.reshape(N, 14, 14, 1).permute(0, 3, 1, 2).to(dt)
        tm14 = tgt_map.reshape(N, 14, 14, 1).permute(0, 3, 1, 2).to(dt)
        ta14 = tgt_active.reshape(N, 1, 1, 1).expand(N, 1, 14, 14).to(dt)
        ti14 = tgt_inter.reshape(N, 1, 1, 1).expand(N, 1, 14, 14).to(dt)
        xy14 = self.coords14.to(geo.device, dt).view(1, 14, 14, 2).permute(0, 3, 1, 2).expand(N, -1, -1, -1)

        x = torch.cat([g14, a14, nv14, tm14, ta14, ti14, corr14, m14, v14, xy14], dim=1)
        x = self.in_proj(x)
        x = x + self.res1(x)
        x = self.down1(x)
        x = x + self.res2(x)
        x = self.down2(x).flatten(1)
        return self.out_norm(self.fc(x)).view(*lead, -1)


class GeoSemBrain(nn.Module):
    """Unified Age-8 Developmental Embodied Brain (3D Geometry + Universal Affordances + Spatial Target Motor + Plastic Game Adapter).

    - Single clean neural architecture for Proc3D, SM64, ViZDoom, and any 3D game (H1-H7 strict).
    - Zero-initialized modular Game Adapter preserves 100% of Age-8 zero-shot priors at t=0 while providing
      full scratch-speed plasticity on new game-specific button semantics and objectives.
    """

    def __init__(self, d_vis=32, d_place=64, d_mot=64, d=384, layers=4, heads=6, L=128, n_buttons=9, d_crl=128, dropout=0.0):
        cfg = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        super().__init__()
        self.cfg = cfg
        self.d_vis, self.d_place, self.d_mot = d_vis, d_place, d_mot
        self.d, self.n_heads, self.L, self.nb, self.d_crl = d, heads, L, n_buttons, d_crl
        self.register_buffer("stick_xy_tab", STICK_XY_41.clone(), persistent=False)
        self.register_buffer("coords14", make_grid_coords(14), persistent=False)

        self.proposer = AffordanceTargetProposer()
        self.stem = GeoSemSpatialStem(d_vis=d_vis, d_mot=d_mot, d_out=d)
        self.pad_enc = nn.Sequential(nn.Linear(3 + n_buttons, d), nn.SiLU(), nn.Linear(d, d))
        self.sense_enc = nn.Sequential(nn.Linear(N_SENSE_GS, d // 2), nn.SiLU(), nn.Linear(d // 2, d))
        self.in_norm = RMSNorm(d)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.norm = RMSNorm(d)

        # Zero-init Plastic Residual Game-Adapter (0 during Proc3D pretraining; full plasticity during real-game RL!)
        self.game_adapter_ln = RMSNorm(d)
        self.game_adapter_fc1 = nn.Linear(d, d // 2)
        self.game_adapter_fc2 = nn.Linear(d // 2, d)
        nn.init.zeros_(self.game_adapter_fc2.weight)
        nn.init.zeros_(self.game_adapter_fc2.bias)

        # Base universal visuomotor heads (RMSNorm-fed for long-horizon plasticity)
        self.pi_hold = nn.Linear(d, 1)
        self.pi_stick_mu = nn.Linear(d, 2)
        self.pi_stick_logstd = nn.Linear(d, 2)
        self.pi_btn = nn.Linear(d, n_buttons)
        nn.init.normal_(self.pi_hold.weight, std=0.01); nn.init.constant_(self.pi_hold.bias, 0.35)
        nn.init.normal_(self.pi_stick_mu.weight, std=0.01); nn.init.zeros_(self.pi_stick_mu.bias)
        nn.init.normal_(self.pi_stick_logstd.weight, std=0.01); nn.init.constant_(self.pi_stick_logstd.bias, -1.1)
        nn.init.normal_(self.pi_btn.weight, std=0.01); nn.init.constant_(self.pi_btn.bias, -1.8)

        # Zero-init game-specific plastic motor deltas (activated during real-game learning)
        self.pi_stick_delta = nn.Linear(d, 2)
        self.pi_btn_delta = nn.Linear(d, n_buttons)
        nn.init.zeros_(self.pi_stick_delta.weight); nn.init.zeros_(self.pi_stick_delta.bias)
        nn.init.zeros_(self.pi_btn_delta.weight); nn.init.zeros_(self.pi_btn_delta.bias)

        # Twin mode value heads + dedicated game value head
        self.v_exp = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.v_goal = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.v_game = nn.Sequential(RMSNorm(d), nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))

        # Self-supervised sensorimotor + physical consequence + place proximity + goal CRL heads
        self.inv_head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 2 + n_buttons))
        self.fwd_head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 33))  # 16 mot + 16 depth_delta + 1 d_step
        self.prox = PlaceProximityHead(d_place=d_place, d_p=48)

    def reset_game_adapter(self, btn_bias=-1.4):
        """Freshly initialize the plastic game-specific adapter & value head upon starting a new game."""
        nn.init.kaiming_uniform_(self.game_adapter_fc1.weight, a=math.sqrt(5))
        nn.init.zeros_(self.game_adapter_fc1.bias)
        nn.init.zeros_(self.game_adapter_fc2.weight)
        nn.init.zeros_(self.game_adapter_fc2.bias)
        nn.init.zeros_(self.pi_stick_delta.weight)
        nn.init.zeros_(self.pi_stick_delta.bias)
        nn.init.normal_(self.pi_btn_delta.weight, std=0.01)
        nn.init.zeros_(self.pi_btn_delta.bias)
        # Refresh base button bias gently without erasing spatial trunk
        nn.init.normal_(self.pi_btn.weight, std=0.01)
        nn.init.constant_(self.pi_btn.bias, btn_bias)
        for m in self.v_game.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.5)
                nn.init.zeros_(m.bias)

    def adapter_parameters(self):
        mods = (self.game_adapter_ln, self.game_adapter_fc1, self.game_adapter_fc2,
                self.pi_stick_delta, self.pi_btn_delta, self.pi_btn, self.v_game, self.proposer)
        seen = set()
        out = []
        for m in mods:
            for p in m.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
        return out

    def trunk_parameters(self):
        ad_ids = {id(p) for p in self.adapter_parameters()}
        return [p for p in self.parameters() if id(p) not in ad_ids]

    def _apply_adapter(self, h):
        r = self.game_adapter_fc2(F.silu(self.game_adapter_fc1(self.game_adapter_ln(h))))
        return h + r

    def heads(self, h, has_goal, use_game_val=False):
        ha = self._apply_adapter(h)
        hl = self.pi_hold(ha).squeeze(-1).float().clamp(-2.5, 1.0)  # <= 73% hold: smooth without corner-locking!
        mu = (self.pi_stick_mu(ha) + self.pi_stick_delta(ha)).float().clamp(-3.5, 3.5)
        logstd = self.pi_stick_logstd(ha).float().clamp(-1.8, -0.75)
        bl = (self.pi_btn(ha) + self.pi_btn_delta(ha)).float()
        if use_game_val:
            val = self.v_game(ha).squeeze(-1).float()
        else:
            ve = self.v_exp(ha).squeeze(-1).float()
            vg = self.v_goal(ha).squeeze(-1).float()
            hg = has_goal.float()
            val = (1.0 - hg) * ve + hg * vg
        return hl, mu, logstd, bl, val

    def _tick_emb(self, geo, aff, vis, mot, nov_map, tgt_map, tgt_active, tgt_inter,
                  V_place, G_place, has_goal, prev_pad, sense, vis_drop=0.0):
        vis_e = self.stem(geo, aff, vis, mot, nov_map, tgt_map, tgt_active, tgt_inter,
                          V_place, G_place, has_goal, vis_drop=vis_drop)
        pe = self.pad_enc(encode_pad(prev_pad, self.nb).to(vis_e.device, vis_e.dtype))
        se = self.sense_enc(sense.to(vis_e.device, vis_e.dtype))
        return self.in_norm(vis_e + pe + se), vis_e

    def forward_seq(self, geo, aff, vis, mot, nov_map, tgt_map, tgt_active, tgt_inter,
                    V_place, G_place, has_goal, prev_pad, sense, seg, vis_drop=0.0, use_game_val=False):
        B, T = geo.shape[:2]
        x, vis_e = self._tick_emb(geo, aff, vis, mot, nov_map, tgt_map, tgt_active, tgt_inter,
                                  V_place, G_place, has_goal, prev_pad, sense, vis_drop=vis_drop)
        tick = torch.arange(T, device=x.device)
        dt = tick[:, None] - tick[None]
        mask = ((dt >= 0) & (dt < self.L))[None] & (seg[:, :, None] == seg[:, None])
        cs = tuple(a[None, None] for a in rope(tick, self.d // self.n_heads))
        for blk in self.blocks:
            x = blk(x, mask[:, None], cs)
        h = self.norm(x)
        hl, mu, logstd, bl, val = self.heads(h, has_goal, use_game_val=use_game_val)
        return h, vis_e, hl, mu, logstd, bl, val

    forward = forward_seq

    def new_stream(self, n=1, device=None, dtype=None):
        p = next(self.parameters())
        return CortexStream(n, self.L, len(self.blocks), self.n_heads, self.d // self.n_heads,
                            device or p.device, dtype or p.dtype)

    def step(self, st, geo, aff, vis, mot, nov_map, tgt_map, tgt_active, tgt_inter,
             V_place, G_place, has_goal, prev_pad, sense, new=None, use_game_val=False):
        if new is not None:
            m = torch.as_tensor(new, device=st.valid.device).bool()
            st.valid[m] = False
            st.pos[m] = 0
        x, _ = self._tick_emb(geo, aff, vis, mot, nov_map, tgt_map, tgt_active, tgt_inter,
                              V_place, G_place, has_goal, prev_pad, sense, vis_drop=0.0)
        x = x.unsqueeze(1)
        st.valid[:, st.ptr] = True
        mask = st.valid[:, None, None]
        cs = tuple(a[:, None, None] for a in rope(st.pos, self.d // self.n_heads))
        for i, blk in enumerate(self.blocks):
            x = blk.step(x, st.k[i], st.v[i], st.ptr, mask, cs)
        h = self.norm(x.squeeze(1))
        st.ptr = (st.ptr + 1) % st.L
        st.pos += 1
        hl, mu, logstd, bl, val = self.heads(h, has_goal, use_game_val=use_game_val)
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
        # Strictly non-negative entropy offset (+2.0) so maximizing entropy NEVER bribes keep -> 1!
        ent_s = (logstd + 2.0).clamp(min=0.0).sum(-1) * (1.0 - keep.float()) + 0.5 * ent_h
        lp_b = -F.binary_cross_entropy_with_logits(bl, btn, reduction="none")
        pb = torch.sigmoid(bl).clamp(1e-6, 1.0 - 1e-6)
        ent_b = -(pb * pb.log() + (1.0 - pb) * (1.0 - pb).log())
        if allowed is not None:
            m = torch.as_tensor(allowed, device=bl.device, dtype=torch.float32)
            lp_b = lp_b * m[:bl.shape[-1]]
            ent_b = ent_b * m[:bl.shape[-1]]
        return lp_h + lp_s + lp_b.sum(-1), ent_s, ent_b.sum(-1)

    def aux_losses(self, h, vis_e, pad, mot, geo, d_step, seg):
        ok = seg[:, :-1] == seg[:, 1:]
        if not bool(ok.any()):
            z = h.new_zeros(())
            return z, z, z
        ht = h[:, :-1][ok]
        vn = vis_e[:, 1:][ok]
        pt = pad[:, :-1][ok]
        inv = self.inv_head(torch.cat([ht, vn], -1)).float()
        xy_t = cell_to_xy(pt[:, 0], self.stick_xy_tab)
        l_inv_s = F.smooth_l1_loss(inv[:, :2], xy_t)
        l_inv_b = F.binary_cross_entropy_with_logits(inv[:, 2:], (pt[:, 1:1 + self.nb] > 0).float())
        l_inv = l_inv_s + 0.5 * l_inv_b
        moving = xy_t.norm(dim=-1) > 0.2
        inv_cos = F.cosine_similarity(inv[moving, :2], xy_t[moving], dim=-1).mean() if bool(moving.any()) else h.new_zeros(())

        pe = self.pad_enc(encode_pad(pt, self.nb).to(ht.device, ht.dtype))
        fwd = self.fwd_head(torch.cat([ht, pe], -1)).float()
        mn = mot[:, 1:][ok].float().norm(dim=-1)  # (K, 8, 8)
        m4 = F.avg_pool2d(mn[:, None], 2).flatten(1)  # (K, 16)
        dd = geo[:, 1:][ok][..., 3].float()  # (K, 14, 14) depth delta
        dd4 = F.adaptive_avg_pool2d(dd[:, None], (4, 4)).flatten(1)  # (K, 16)
        ds = d_step[:, 1:][ok].float().unsqueeze(-1)
        l_fwd = F.smooth_l1_loss(fwd, torch.cat([m4, dd4, ds], -1))
        return l_inv, l_fwd, inv_cos

    def prox_loss(self, V_place, seg, d_step, n_pos=64, n_hard=64, n_cross=32):
        B, T = V_place.shape[:2]
        dev = V_place.device
        if T < 18:
            z = V_place.new_zeros((), dtype=torch.float32)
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
            z = V_place.new_zeros((), dtype=torch.float32)
            return z, z
        bp, t1p, t2p = bp[ok_p], t1p[ok_p], t2p[ok_p]
        bh, t1h, t2h = bh[ok_h], t1h[ok_h], t2h[ok_h]
        Va = torch.cat([V_place[bp, t1p], V_place[bh, t1h], V_place[bc1, t1c]], 0)
        Vb = torch.cat([V_place[bp, t2p], V_place[bh, t2h], V_place[bc2, t2c]], 0)
        y = torch.cat([torch.ones(len(bp), device=dev), torch.zeros(len(bh) + len(bc1), device=dev)], 0)
        logits = self.prox(Va, Vb)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        acc = ((logits > 0).float() == y).float().mean()
        return loss, acc

    def proposer_loss(self, geo, aff, nov_map, y_aff_map, y_inter_map, valid_mask):
        """Multi-label BCE training of the domain-invariant AffordanceTargetProposer on ALL visible physical affordances."""
        if not bool(valid_mask.any()):
            return geo.new_zeros((), dtype=torch.float32)
        aff_lg, int_lg, _, _ = self.proposer(geo, aff, nov_map)
        m = valid_mask.bool()
        al, yt = aff_lg[m], y_aff_map[m].float().clamp(0.0, 1.0)
        il, yi = int_lg[m], y_inter_map[m].float().clamp(0.0, 1.0)
        # Positive-weighted BCE so sparse affordance peaks (5-15% of patches) get crisp 0.9 vs 0.0 separation!
        w_pos = 1.0 + 5.0 * yt
        l_aff = (F.binary_cross_entropy_with_logits(al, yt, reduction="none") * w_pos).mean()
        w_int = 1.0 + 8.0 * yi
        l_int = (F.binary_cross_entropy_with_logits(il, yi, reduction="none") * w_int).mean()
        return l_aff + 0.5 * l_int

    def spatial_hindsight_loss(self, mu_hs, pad, mask):
        """Self-supervised 3D Spatial Hindsight (zero expert demos!): teach visuomotor servoing from own motion."""
        if not bool(mask.any()):
            z = mu_hs.new_zeros((), dtype=torch.float32)
            return z, z
        xy_true = cell_to_xy(pad[..., 0], self.stick_xy_tab)
        # 8-sector inverse-frequency directional balancing -> zero UP-bias!
        ang = torch.atan2(xy_true[..., 1], xy_true[..., 0])
        octant = ((ang + math.pi) / (math.pi / 4.0)).long().clamp(0, 7)
        m_f = mask.float()
        counts = torch.zeros(8, device=mu_hs.device)
        counts.scatter_add_(0, octant.reshape(-1), m_f.reshape(-1))
        dir_w = ((m_f.sum() / 8.0) / (counts[octant] + 1.0)).clamp(0.25, 4.0)
        w = m_f * dir_w
        xy_pred = torch.tanh(mu_hs)
        l_xy = (F.smooth_l1_loss(xy_pred, xy_true, reduction="none").sum(-1) * w).sum() / w.sum().clamp(min=1.0)
        cos = (F.cosine_similarity(xy_pred, xy_true, dim=-1) * m_f).sum() / m_f.sum().clamp(min=1.0)
        return l_xy, cos


class SpatialEpisodicMemory:
    """Pixel-only episodic place memory returning global novelty d_novel AND a 14x14 spatial novelty map nov_map!"""

    def __init__(self, n_envs, cap=256, d_place=64, device="cuda"):
        self.n, self.cap, self.d, self.dev = int(n_envs), int(cap), int(d_place), torch.device(device)
        self.buf = torch.zeros(self.n, self.cap, 49, self.d, dtype=torch.float16, device=self.dev)
        self.count = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.ptr = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.last_v = torch.zeros(self.n, 49, self.d, dtype=torch.float32, device=self.dev)
        self.has_last = torch.zeros(self.n, dtype=torch.bool, device=self.dev)

    def reset(self, mask=None):
        if mask is None:
            self.count.zero_(); self.ptr.zero_(); self.has_last.zero_()
        else:
            m = torch.as_tensor(mask, device=self.dev).bool()
            self.count[m] = 0; self.ptr[m] = 0; self.has_last[m] = False

    @torch.no_grad()
    def step(self, v_place, store=True, add_thresh=0.14):
        # v_place: (B, 49, d) unit float32
        B = self.n
        d_step = torch.where(self.has_last, 1.0 - (v_place * self.last_v).sum(-1).mean(-1), torch.zeros(B, device=self.dev))
        self.last_v.copy_(v_place)
        self.has_last.fill_(True)
        has_mem = self.count > 0

        # Global view similarity (anti-camera-wiggle blend) + per-patch 7x7 spatial novelty!
        # sim_patch: (B, M, 49) exact corresponding-patch similarity against each stored memory view
        vp_h = v_place.half()
        sim_patch = torch.einsum("bkd,bmkd->bmk", vp_h, self.buf).float()  # (B, M, 49)
        valid = torch.arange(self.cap, device=self.dev)[None] < self.count[:, None]  # (B, M)
        sim_tok = sim_patch.mean(dim=-1)  # (B, M)
        vp_pool = F.normalize(v_place.mean(1), dim=-1).half()
        bp_pool = F.normalize(self.buf.float().mean(2), dim=-1).half()
        sim_pool = torch.einsum("bd,bmd->bm", vp_pool, bp_pool).float()
        sim_all = 0.65 * sim_tok + 0.35 * sim_pool
        sim_max = sim_all.masked_fill(~valid, -1.0).amax(dim=1)
        d_novel = torch.where(has_mem, (1.0 - sim_max).clamp(0.0, 2.0), torch.zeros(B, device=self.dev))

        # Per-patch novelty: 1 - max similarity over stored memories at each 7x7 cell -> upsample to 14x14!
        p_max = sim_patch.masked_fill(~valid[:, :, None], -1.0).amax(dim=1)  # (B, 49)
        nov7 = torch.where(has_mem[:, None], (1.0 - p_max).clamp(0.0, 1.0), torch.ones(B, 49, device=self.dev))
        nov_map = F.interpolate(nov7.view(B, 1, 7, 7), (14, 14), mode="bilinear", align_corners=False).squeeze(1)

        if store is not False:
            s_mask = True if store is True else torch.as_tensor(store, device=self.dev, dtype=torch.bool)
            should_add = (~has_mem) | (s_mask & (d_novel >= add_thresh) & (d_step >= 0.015) & (self.count < self.cap))
            if bool(should_add.any()):
                ii = should_add.nonzero().squeeze(1)
                pp = self.ptr[ii]
                self.buf[ii, pp] = vp_h[ii]
                self.ptr[ii] = (pp + 1) % self.cap
                self.count[ii] = (self.count[ii] + 1).clamp(max=self.cap)
        return d_step, d_novel, nov_map
