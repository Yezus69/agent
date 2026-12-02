import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.brain.core import Block, encode_pad, rope
from couch.brain.embodied import CortexStream, STICK_XY_41, cell_to_xy, make_grid_coords
from couch.brain.geosem_brain import PlaceProximityHead
from couch.brain.geosem_eye import N_AFF

N_GEO = 4
N_SENSE_JEPA = 6  # [d_step, d_novel, pain_sig, new_life, haz_foot, ui_frac]


class SpatialStateEncoder(nn.Module):
    """Domain-invariant 3D physical state encoder z_t = E(geo, aff, mot, nov) -> R^d."""

    def __init__(self, d_mot=64, d_out=256, d_mid=128):
        super().__init__()
        self.register_buffer("coords14", make_grid_coords(14), persistent=False)
        self.mot_proj = nn.Conv2d(d_mot, 24, 1)
        c_in = N_GEO + N_AFF + 1 + 24 + 2  # 41 domain-invariant physical channels
        self.in_proj = nn.Conv2d(c_in, d_mid, 1)
        self.res1 = nn.Sequential(
            nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, padding=1),
            nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, padding=1),
        )
        self.down1 = nn.Sequential(nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, stride=2, padding=1))
        self.res2 = nn.Sequential(
            nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, padding=1),
            nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, padding=1),
        )
        self.down2 = nn.Sequential(
            nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, 48, 3, stride=2, padding=1),
            nn.GroupNorm(8, 48), nn.SiLU(),
        )
        self.fc = nn.Linear(48 * 16, d_out)
        self.out_norm = nn.LayerNorm(d_out)

    def forward(self, geo, aff, mot, nov_map):
        lead = geo.shape[:-3]
        N = math.prod(lead)
        dt = self.in_proj.weight.dtype
        m8 = mot.reshape(N, 8, 8, -1).permute(0, 3, 1, 2).contiguous().to(dt)
        m14 = F.interpolate(self.mot_proj(m8), (14, 14), mode="bilinear", align_corners=False)
        g14 = geo.reshape(N, 14, 14, N_GEO).permute(0, 3, 1, 2).to(dt)
        a14 = aff.reshape(N, 14, 14, N_AFF).permute(0, 3, 1, 2).to(dt)
        nv14 = nov_map.reshape(N, 14, 14, 1).permute(0, 3, 1, 2).to(dt)
        xy14 = self.coords14.to(geo.device, dt).view(1, 14, 14, 2).permute(0, 3, 1, 2).expand(N, -1, -1, -1)
        x = torch.cat([g14, a14, nv14, m14, xy14], dim=1)
        x = self.in_proj(x)
        x = x + self.res1(x)
        x = self.down1(x)
        x = x + self.res2(x)
        x = self.down2(x).flatten(1)
        return self.out_norm(self.fc(x)).view(*lead, -1)


class JepaWorld(nn.Module):
    """Multi-Step Autoregressive Latent JEPA World Model + Visual Odometry + 2611.24778v1 Residual Reuse.

    - Encodes universal 3D geometry + affordances + video motion into compact abstract latent z_t (R^256).
    - Calibrates body/camera/gravity/controls in-context over L=64 ticks via LayerNorm + residual-scaled Transformer.
    - Visual Odometry head vo(z_t, z_{t+1}) measures actual realized 3D egomotion (d_fwd, d_right, d_z, d_yaw)
      from raw pixels alone (H1-strict) -> powers persistent 3D object permanence AND 2611.24778v1 residuals.
    - Autoregressive multi-step predictor unrolls K macro-steps (e.g. 4 x 0.4s = 1.6s+) in abstract latent space,
      predicting 3D displacement, ballistic gravity arcs, ground support, wall contact, hazards, and hurt.
    - Implements exact Balestriero & LeCun (arXiv:2611.24778v1 Eq. 7) counterfactual residual reuse in smooth
      physical egomotion coordinates for online disturbance cancellation and 1-shot hindsight credit assignment.
    """

    def __init__(self, d_mot=64, d_place=64, d=256, layers=4, heads=4, L=64, n_buttons=9, macro_h=4, dropout=0.0):
        cfg = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        super().__init__()
        self.cfg = cfg
        self.d_mot, self.d_place, self.d, self.n_heads, self.L, self.nb = d_mot, d_place, d, heads, L, n_buttons
        self.macro_h = int(macro_h)
        self.register_buffer("stick_xy_tab", STICK_XY_41.clone(), persistent=False)

        # Online & EMA target latent state encoders (prevents latent JEPA collapse)
        self.enc = SpatialStateEncoder(d_mot=d_mot, d_out=d)
        self.enc_ema = copy.deepcopy(self.enc)
        for p in self.enc_ema.parameters():
            p.requires_grad_(False)

        # Causal in-context embodiment & dynamics calibrator
        self.pad_enc = nn.Sequential(nn.Linear(3 + n_buttons, d), nn.SiLU(), nn.Linear(d, d))
        self.sense_enc = nn.Sequential(nn.Linear(N_SENSE_JEPA, d // 2), nn.SiLU(), nn.Linear(d // 2, d))
        self.in_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.ctx_norm = nn.LayerNorm(d)
        res_std = 0.02 / math.sqrt(2.0 * max(1, layers))
        for blk in self.blocks:
            nn.init.normal_(blk.qkv.weight, std=0.02); nn.init.zeros_(blk.qkv.bias)
            nn.init.normal_(blk.proj.weight, std=res_std); nn.init.zeros_(blk.proj.bias)
            nn.init.normal_(blk.mlp[0].weight, std=0.02); nn.init.zeros_(blk.mlp[0].bias)
            nn.init.normal_(blk.mlp[-1].weight, std=res_std); nn.init.zeros_(blk.mlp[-1].bias)

        # Pure pixel visual odometry head: (z_a, z_b) -> [d_fwd, d_right, d_z, d_yaw] (ZERO action input, ZERO telemetry!)
        self.vo_1 = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.LayerNorm(d), nn.Linear(d, 4))
        self.vo_macro = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.LayerNorm(d), nn.Linear(d, 4))

        # Autoregressive latent JEPA dynamics step: (z_k, c_t, a_k) -> (z_{k+1}, physical readouts)
        self.act_enc = nn.Sequential(nn.Linear(3 + n_buttons, d), nn.SiLU(), nn.Linear(d, d))
        self.dyn_film = nn.Linear(2 * d, 2 * d)  # conditions latent z_k on (embodiment c_t, action a_k)
        self.dyn_mlp = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.SiLU(),
            nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d),
        )
        nn.init.normal_(self.dyn_mlp[-1].weight, std=0.02); nn.init.zeros_(self.dyn_mlp[-1].bias)
        self.z_next_norm = nn.LayerNorm(d)

        # Physical readout heads pi(z_k, z_{k+1}, c_t, a_k):
        # - ego: [d_fwd, d_right, d_z, d_yaw] over macro_h ticks (smooth additive coordinates for 2611.24778v1!)
        # - grav: [grounded_logit, height_above_g] (gravity / ballistic arc readout!)
        # - contact: [blk_logit, haz_logit, hurt_logit] (discontinuous contact & danger readout!)
        self.read_shared = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.LayerNorm(d))
        self.head_ego = nn.Linear(d, 4)
        self.head_grav = nn.Linear(d, 2)
        self.head_contact = nn.Linear(d, 3)

        # Instant state physical readout pi_state(z_t) -> [grounded_logit, height_above_g]
        self.state_grav = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 2))

        # Place recognition head for persistent topological map & anti-looping
        self.prox = PlaceProximityHead(d_place=d_place, d_p=48)

        # Real-game learnable step value (zero at zero-shot; compiles real-game returns!)
        self.v_game = nn.Sequential(nn.Linear(2 * d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        nn.init.zeros_(self.v_game[-1].weight); nn.init.zeros_(self.v_game[-1].bias)

    @torch.no_grad()
    def update_ema(self, decay=0.992):
        for p_e, p in zip(self.enc_ema.parameters(), self.enc.parameters()):
            p_e.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    def encode_state(self, geo, aff, mot, nov_map, ema=False):
        return (self.enc_ema if ema else self.enc)(geo, aff, mot, nov_map)

    def visual_odometry(self, z_prev, z_curr, macro=False):
        """Estimate realized camera-frame 3D egomotion [d_fwd, d_right, d_z, d_yaw] from pixels alone."""
        inp = torch.cat([z_prev, z_curr, z_curr - z_prev], dim=-1)
        head = self.vo_macro if macro else self.vo_1
        return head(inp).float()

    def _tick_emb(self, z, prev_pad, sense):
        pe = self.pad_enc(encode_pad(prev_pad, self.nb).to(z.device, z.dtype))
        se = self.sense_enc(sense.to(z.device, z.dtype))
        return self.in_norm(z + pe + se)

    def forward_context(self, geo, aff, mot, nov_map, prev_pad, sense, seg):
        B, T = geo.shape[:2]
        z = self.enc(geo, aff, mot, nov_map)
        x = self._tick_emb(z, prev_pad, sense)
        tick = torch.arange(T, device=x.device)
        dt = tick[:, None] - tick[None]
        mask = ((dt >= 0) & (dt < self.L))[None] & (seg[:, :, None] == seg[:, None])
        cs = tuple(a[None, None] for a in rope(tick, self.d // self.n_heads))
        for blk in self.blocks:
            x = blk(x, mask[:, None], cs)
        return self.ctx_norm(x), z

    def new_stream(self, n=1, device=None, dtype=None):
        p = next(self.parameters())
        return CortexStream(n, self.L, len(self.blocks), self.n_heads, self.d // self.n_heads,
                            device or p.device, dtype or p.dtype)

    def step_context(self, st, geo, aff, mot, nov_map, prev_pad, sense, new=None):
        if new is not None:
            m = torch.as_tensor(new, device=st.valid.device).bool()
            st.valid[m] = False
            st.pos[m] = 0
        z = self.enc(geo, aff, mot, nov_map)
        x = self._tick_emb(z, prev_pad, sense).unsqueeze(1)
        st.valid[:, st.ptr] = True
        mask = st.valid[:, None, None]
        cs = tuple(a[:, None, None] for a in rope(st.pos, self.d // self.n_heads))
        for i, blk in enumerate(self.blocks):
            x = blk.step(x, st.k[i], st.v[i], st.ptr, mask, cs)
        c = self.ctx_norm(x.squeeze(1))
        st.ptr = (st.ptr + 1) % st.L
        st.pos += 1
        return c, z

    def step_latent(self, z, c, pad, ego_offset=None):
        """One autoregressive macro-step (macro_h ticks = 0.4s) in abstract latent space.

        z, c: (..., d), pad: (..., 1+nb), optional ego_offset: (..., 4) from 2611.24778v1 online residual observer.
        """
        lead = pad.shape[:-1]
        N = math.prod(lead)
        dt = self.act_enc[0].weight.dtype
        zf = z.reshape(N, self.d).to(dt)
        cf = c.reshape(N, self.d).to(dt)
        af = self.act_enc(encode_pad(pad.reshape(N, -1), self.nb).to(zf.device, dt))
        gamma, beta = self.dyn_film(torch.cat([cf, af], dim=-1)).chunk(2, dim=-1)
        z_mod = zf * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        z_next = self.z_next_norm(zf + self.dyn_mlp(z_mod))

        rf = self.read_shared(torch.cat([zf, z_next, af], dim=-1))
        ego = self.head_ego(rf).float()       # [d_fwd, d_right, d_z, d_yaw]
        grav = self.head_grav(rf).float()     # [grounded_logit, height_above_g]
        cont = self.head_contact(rf).float()  # [blk_logit, haz_logit, hurt_logit]
        vg = self.v_game(torch.cat([z_next, cf], dim=-1)).squeeze(-1).float()
        if ego_offset is not None:
            # Gate residual offset smoothly off when discontinuous wall contact is predicted (2611.24778v1 Sec 4.3!)
            p_free = (1.0 - torch.sigmoid(cont[:, 0])).unsqueeze(-1)
            ego = ego + ego_offset.reshape(N, 4).float() * p_free

        return (
            z_next.view(*lead, self.d),
            ego.view(*lead, 4),
            grav.view(*lead, 2),
            cont.view(*lead, 3),
            vg.view(*lead),
        )

    def rollout_plans(self, z0, c0, action_seqs, ego_offset=None):
        """Autoregressively unroll K_plans multi-step action sequences of length S macro-steps in latent space.

        z0, c0: (B, d); action_seqs: (B, K_plans, S, 1+nb); ego_offset: optional (B, 4).
        Returns stacked predictions of shape (B, K_plans, S, ...).
        """
        B, K, S = action_seqs.shape[:3]
        z = z0[:, None].expand(B, K, -1)
        c = c0[:, None].expand(B, K, -1)
        off = None if ego_offset is None else ego_offset[:, None].expand(B, K, -1)
        egos, gravs, conts, vgs = [], [], [], []
        for s in range(S):
            z, eg, gr, ct, vg = self.step_latent(z, c, action_seqs[:, :, s], ego_offset=off)
            egos.append(eg); gravs.append(gr); conts.append(ct); vgs.append(vg)
        return (
            torch.stack(egos, dim=2),
            torch.stack(gravs, dim=2),
            torch.stack(conts, dim=2),
            torch.stack(vgs, dim=2),
        )

    @torch.no_grad()
    def counterfactual_ego(self, z_prev, c_prev, a_exec, s_obs, a_alts):
        """Exact Balestriero & LeCun (arXiv:2611.24778v1 Eq. 7) residual reuse in physical egomotion coordinates.

        z_prev, c_prev: (B, d); a_exec: (B, 1+nb); s_obs: (B, 4) realized [d_fwd, d_right, d_z, d_yaw];
        a_alts: (B, K, 1+nb) alternative candidate actions.
        Returns s_cf: (B, K, 4) = s_obs + mu(H, a_alt) - mu(H, a_exec), plus factual residual r = s_obs - mu(H, a_exec).
        """
        B, K = a_alts.shape[:2]
        _, mu_exec, _, _, _ = self.step_latent(z_prev, c_prev, a_exec)
        _, mu_alt, grav_alt, cont_alt, _ = self.step_latent(
            z_prev[:, None].expand(B, K, -1),
            c_prev[:, None].expand(B, K, -1),
            a_alts,
        )
        res = s_obs.float() - mu_exec  # (B, 4): realized unobserved disturbance in this event!
        s_cf = s_obs.float()[:, None] + (mu_alt - mu_exec[:, None])
        return s_cf, res, grav_alt, cont_alt

    def jepa_losses(self, c_seq, z_seq, z_tgt, pad, ppad, seg, v_ego_1, v_ego_m, grav_true, cont_true, want_move,
                    unroll_k=4, has_physics=True):
        """Self-supervised multi-step latent JEPA + visual odometry + gravity/contact training (zero prev_pad shortcut!)."""
        B, T = pad.shape[:2]
        M = self.macro_h
        dev = pad.device
        zero = z_seq.new_zeros((), dtype=torch.float32)

        # 1. Pure-pixel 1-step & macro-step Visual Odometry + instant gravity/support state readout
        l_vo = zero
        vo_r2 = zero
        if has_physics:
            ok1 = seg[:, :-1] == seg[:, 1:]
            if bool(ok1.any()):
                vo1_hat = self.visual_odometry(z_seq[:, :-1][ok1], z_seq[:, 1:][ok1], macro=False)
                vo1_t = v_ego_1[:, :-1][ok1].float()
                l_vo = l_vo + F.smooth_l1_loss(vo1_hat, vo1_t)
            okM = seg[:, :-M] == seg[:, M:]
            if bool(okM.any()):
                vom_hat = self.visual_odometry(z_seq[:, :-M][okM], z_seq[:, M:][okM], macro=True)
                vom_t = v_ego_m[:, :-M][okM].float()
                l_vo = l_vo + F.smooth_l1_loss(vom_hat, vom_t)
                var_t = (vom_t - vom_t.mean(0, keepdim=True)).pow(2).mean().clamp(min=1e-6)
                vo_r2 = 1.0 - (vom_hat - vom_t).pow(2).mean() / var_t
            sg_hat = self.state_grav(z_seq.reshape(-1, self.d)).float().view(B, T, 2)
            l_vo = l_vo + 0.5 * F.binary_cross_entropy_with_logits(sg_hat[..., 0], grav_true[..., 0].float())
            l_vo = l_vo + 0.5 * F.smooth_l1_loss(sg_hat[..., 1], grav_true[..., 1].float())

        # 2. Multi-step autoregressive latent JEPA unrolling (k = 0..unroll_k-1, total horizon = unroll_k * M ticks!)
        # Build mask of macro-steps where stick was held constant across [t, t+M)
        held_m = torch.ones(B, T - M, dtype=torch.bool, device=dev)
        for j in range(1, M):
            held_m &= (pad[:, j:T - M + j, 0] == pad[:, :T - M, 0])
        held_m &= (seg[:, :-M] == seg[:, M:])

        K = int(unroll_k)
        T_start = T - K * M
        if T_start <= 1:
            return l_vo, zero, zero, vo_r2, zero, zero

        # Anchor rollouts preferentially at FRESH switch boundaries so prev_pad shortcut is impossible!
        valid_0 = held_m[:, :T_start].clone()
        fresh_0 = valid_0 & (pad[:, :T_start, 0] != ppad[:, :T_start, 0])
        start_mask = fresh_0 if int(fresh_0.sum()) >= 16 else valid_0
        if not bool(start_mask.any()):
            return l_vo, zero, zero, vo_r2, zero, zero

        b_idx, t_idx = start_mask.nonzero(as_tuple=True)
        if len(b_idx) > 384:
            sel = torch.randperm(len(b_idx), device=dev)[:384]
            b_idx, t_idx = b_idx[sel], t_idx[sel]

        z_cur = z_seq[b_idx, t_idx]
        c_cur = c_seq[b_idx, t_idx]
        l_lat = zero
        l_phys = zero
        ego_mse_sum = zero
        ego_var_sum = zero
        lat_cos_sum = zero
        n_steps = 0

        alive = torch.ones(len(b_idx), dtype=torch.bool, device=dev)
        for k in range(K):
            tk = t_idx + k * M
            tn = tk + M
            step_ok = alive & held_m[b_idx, tk] & (seg[b_idx, tk] == seg[b_idx, tn])
            if not bool(step_ok.any()):
                break
            a_k = pad[b_idx, tk]
            z_next, ego_hat, grav_hat, cont_hat, _ = self.step_latent(z_cur, c_cur, a_k)

            # Stop-grad EMA target latent (I-JEPA / V-JEPA latent consistency!)
            z_true = z_tgt[b_idx, tn].detach()
            m_f = step_ok.float()
            n_ok = m_f.sum().clamp(min=1.0)
            cos_k = F.cosine_similarity(z_next.float(), z_true.float(), dim=-1)
            l_lat_k = ((1.0 - cos_k) * m_f).sum() / n_ok + 0.5 * ((z_next.float() - z_true.float()).pow(2).mean(-1) * m_f).sum() / n_ok
            l_lat = l_lat + l_lat_k
            lat_cos_sum = lat_cos_sum + (cos_k * m_f).sum() / n_ok

            if has_physics:
                eg_t = v_ego_m[b_idx, tk].float()
                gr_t = grav_true[b_idx, tn].float()
                ct_t = cont_true[b_idx, tk].float()
                wm_k = step_ok & want_move[b_idx, tk].bool()

                l_ego = ((F.smooth_l1_loss(ego_hat, eg_t, reduction="none").mean(-1)) * m_f).sum() / n_ok
                l_gr = (
                    (F.binary_cross_entropy_with_logits(grav_hat[:, 0], gr_t[:, 0].clamp(0, 1), reduction="none") * m_f).sum() / n_ok
                    + (F.smooth_l1_loss(grav_hat[:, 1], gr_t[:, 1], reduction="none") * m_f).sum() / n_ok
                )
                l_blk = (
                    F.binary_cross_entropy_with_logits(cont_hat[wm_k, 0], ct_t[wm_k, 0].clamp(0, 1))
                    if bool(wm_k.any()) else zero
                )
                l_haz = (F.binary_cross_entropy_with_logits(cont_hat[:, 1], ct_t[:, 1].clamp(0, 1), reduction="none") * m_f).sum() / n_ok
                l_hrt = (F.binary_cross_entropy_with_logits(cont_hat[:, 2], ct_t[:, 2].clamp(0, 1), reduction="none") * m_f).sum() / n_ok
                l_phys = l_phys + 2.5 * l_ego + 1.2 * l_gr + 1.8 * l_blk + 1.2 * l_haz + l_hrt

                ego_mse_sum = ego_mse_sum + (ego_hat[step_ok] - eg_t[step_ok]).pow(2).mean()
                ego_var_sum = ego_var_sum + (eg_t[step_ok] - eg_t[step_ok].mean(0, keepdim=True)).pow(2).mean().clamp(min=1e-6)
            else:
                # Real-game H1-strict online adaptation: train latent JEPA + pixel-derived contact/hazard/hurt!
                ct_t = cont_true[b_idx, tk].float()
                wm_k = step_ok & want_move[b_idx, tk].bool()
                l_blk = F.binary_cross_entropy_with_logits(cont_hat[wm_k, 0], ct_t[wm_k, 0].clamp(0, 1)) if bool(wm_k.any()) else zero
                l_haz = (F.binary_cross_entropy_with_logits(cont_hat[:, 1], ct_t[:, 1].clamp(0, 1), reduction="none") * m_f).sum() / n_ok
                l_hrt = (F.binary_cross_entropy_with_logits(cont_hat[:, 2], ct_t[:, 2].clamp(0, 1), reduction="none") * m_f).sum() / n_ok
                l_phys = l_phys + 1.5 * l_blk + 1.2 * l_haz + l_hrt

            z_cur = z_next
            alive = step_ok
            n_steps += 1

        # Variance-regularization (VICReg std hinge) on z_seq to guarantee non-collapsing latent space!
        z_flat = z_seq.float().reshape(-1, self.d)
        z_std = torch.sqrt(z_flat.var(dim=0, unbiased=False) + 1e-4)
        l_var = F.relu(0.75 - z_std).mean()

        denom = max(1, n_steps)
        l_lat = l_lat / denom + 1.0 * l_var
        l_phys = l_phys / denom
        ego_r2 = 1.0 - (ego_mse_sum / ego_var_sum.clamp(min=1e-6)) if (has_physics and n_steps > 0) else zero
        lat_cos = lat_cos_sum / denom
        return l_vo, l_lat, l_phys, vo_r2, ego_r2, lat_cos


def prox_contrastive_loss(prox, vp, seg, d_step, n_pos=64, n_hard=64, n_cross=32):
    B, T = vp.shape[:2]
    dev = vp.device
    if T < 18:
        z = vp.new_zeros((), dtype=torch.float32)
        return z, z
    cum_d = d_step.float().cumsum(dim=1)
    bp = torch.randint(0, B, (n_pos,), device=dev)
    t1p = torch.randint(0, T - 2, (n_pos,), device=dev)
    t2p = (t1p + torch.randint(0, 3, (n_pos,), device=dev)).clamp(max=T - 1)
    ok_p = (seg[bp, t1p] == seg[bp, t2p]) & ((cum_d[bp, t2p] - cum_d[bp, t1p]).abs() < 0.16)
    bh = torch.randint(0, B, (n_hard,), device=dev)
    t1h = torch.randint(0, T - 14, (n_hard,), device=dev)
    t2h = (t1h + torch.randint(12, min(T - 1, 70), (n_hard,), device=dev)).clamp(max=T - 1)
    ok_h = (seg[bh, t1h] == seg[bh, t2h]) & ((cum_d[bh, t2h] - cum_d[bh, t1h]).abs() > 0.24)
    bc1 = torch.randint(0, B, (n_cross,), device=dev)
    bc2 = (bc1 + torch.randint(1, max(2, B), (n_cross,), device=dev)) % B
    t1c = torch.randint(0, T, (n_cross,), device=dev)
    t2c = torch.randint(0, T, (n_cross,), device=dev)
    if int(ok_p.sum()) < 4 or int(ok_h.sum()) < 4:
        z = vp.new_zeros((), dtype=torch.float32)
        return z, z
    bp, t1p, t2p = bp[ok_p], t1p[ok_p], t2p[ok_p]
    bh, t1h, t2h = bh[ok_h], t1h[ok_h], t2h[ok_h]
    Va = torch.cat([vp[bp, t1p], vp[bh, t1h], vp[bc1, t1c]], 0)
    Vb = torch.cat([vp[bp, t2p], vp[bh, t2h], vp[bc2, t2c]], 0)
    y = torch.cat([torch.ones(len(bp), device=dev), torch.zeros(len(bh) + len(bc1), device=dev)], 0)
    logits = prox(Va, Vb)
    loss = F.binary_cross_entropy_with_logits(logits, y)
    acc = ((logits > 0).float() == y).float().mean()
    return loss, acc
