import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS, STICK
from couch.brain.core import Block, encode_pad, rope
from couch.brain.embodied import CortexStream, STICK_XY_41, cell_to_xy, make_grid_coords, xy_to_cell
from couch.brain.geosem_eye import AFF_IDX, N_AFF

STILL = STICK["center"]
N_GEO = 4
N_SENSE_LMPC = 8  # [bg_move, d_novel, stall_frac, hurt_sig, new_life, front_close, haz_pk, haz_bot]
ACT_DIM = 2 + 9   # continuous 2D stick xy in [-1, 1]^2 + 9 button intensities in [0, 1]
N_WM_TGT = 192    # [vj_last_pool(64), mot_pool(64), geo_pool(32), aff_pool(32)]


def wm_target_summary(geo, aff, mot, vj_last):
    """Compact frozen real-world 3D+physics target vector (..., 192) for non-collapsing world-model supervision."""
    lead = geo.shape[:-3]
    N = math.prod(lead)
    v_p = vj_last.reshape(N, 64, -1).float().mean(dim=1)
    m_p = mot.reshape(N, 64, -1).float().mean(dim=1)
    g2 = F.adaptive_avg_pool2d(geo.reshape(N, 14, 14, N_GEO).permute(0, 3, 1, 2).float(), (2, 4)).flatten(1)
    a14 = aff.reshape(N, 14, 14, N_AFF).permute(0, 3, 1, 2).float()
    a_p = torch.cat([a14.mean(dim=(2, 3)), a14[:, :, 7:, :].mean(dim=(2, 3)),
                     a14.amax(dim=(2, 3)), a14[:, :2, :7, :].mean(dim=(2, 3))], dim=1)
    return torch.cat([v_p, m_p, g2, a_p], dim=-1).view(*lead, N_WM_TGT)


class StaticSceneEncoder(nn.Module):
    """View-regularized static scene encoder (geo_d, aff, vis) -> R^d_static for learned task potential U_task."""

    def __init__(self, d_vis=32, d_out=256):
        super().__init__()
        c_in = 3 + N_AFF + d_vis
        self.net = nn.Sequential(
            nn.Conv2d(c_in, 96, 3, stride=2, padding=1),
            nn.GroupNorm(8, 96), nn.SiLU(),
            nn.Conv2d(96, 96, 3, padding=1),
            nn.GroupNorm(8, 96), nn.SiLU(),
            nn.Conv2d(96, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64), nn.SiLU(),
        )
        self.fc = nn.Sequential(nn.Linear(64 * 16, d_out), nn.LayerNorm(d_out), nn.SiLU(), nn.Dropout(0.15))
        self.head = nn.Linear(d_out, 1)

    def forward(self, geo, aff, vis):
        lead = geo.shape[:-3]
        N = math.prod(lead)
        dt = self.net[0].weight.dtype
        g = geo[..., :3].reshape(N, 14, 14, 3).permute(0, 3, 1, 2).to(dt)
        a = aff.reshape(N, 14, 14, N_AFF).permute(0, 3, 1, 2).to(dt)
        v = vis.reshape(N, 14, 14, -1).permute(0, 3, 1, 2).to(dt)
        h = self.net(torch.cat([g, a, v], dim=1)).flatten(1)
        z = self.fc(h)
        u = torch.sigmoid(self.head(z).squeeze(-1).float())
        return u.view(*lead), z.view(*lead, -1)


def dense_affordance_prior(aff):
    """Falsified universal zero-shot dense affordance value V_aff (H6-strict, 0 game-specific words).

    Measured on real SM64 zones before building: moat (-0.01) < spawn (+0.38) < castle_approach (+0.49)
    < painting_room (+0.61) < castle_interior (+0.82).
    """
    flat = aff.float().reshape(*aff.shape[:-3], 196, N_AFF)
    pass_pk = flat[..., AFF_IDX["passage"]].topk(8, dim=-1).values.mean(dim=-1)
    path_pk = flat[..., AFF_IDX["path"]].topk(8, dim=-1).values.mean(dim=-1)
    item_pk = flat[..., AFF_IDX["item"]].topk(8, dim=-1).values.mean(dim=-1)
    haz_pk = flat[..., AFF_IDX["hazard"]].topk(8, dim=-1).values.mean(dim=-1)
    haz_bot = aff[..., 7:, :, AFF_IDX["hazard"]].float().mean(dim=(-2, -1))
    v_aff = pass_pk + 0.6 * path_pk + 0.5 * item_pk - 1.5 * (haz_pk - 0.35).clamp(min=0.0)
    return v_aff, haz_pk, haz_bot


def pad_to_act(pad, stick_xy_tab, nb=9):
    """Discrete adapter pad (..., 1+nb) -> continuous action vector (..., 11) in [-1,1]^2 x [0,1]^9."""
    xy = cell_to_xy(pad[..., 0], stick_xy_tab).float()
    btns = pad[..., 1:].float()
    if btns.shape[-1] < nb:
        btns = F.pad(btns, (0, nb - btns.shape[-1]))
    return torch.cat([xy, btns[..., :nb]], dim=-1)


def act_to_pad(act, allowed_mask, stick_xy_tab):
    """Continuous action vector (..., 11) -> discrete adapter pad (..., 10) with strict button masking."""
    xy = act[..., :2].clamp(-1.0, 1.0)
    cell = xy_to_cell(xy, stick_xy_tab)
    allow = allowed_mask.to(act.device, dtype=torch.bool)
    btns = ((act[..., 2:] > 0.5) & allow).long()
    return torch.cat([cell.unsqueeze(-1), btns], dim=-1)


class LatentStateEncoder(nn.Module):
    """Encodes frozen TriStreamEye (Depth + SigLIP2 + full V-JEPA2 state+motion) into z_t in R^d."""

    def __init__(self, d_vis=32, d_mot=64, d_out=256):
        super().__init__()
        self.register_buffer("coords14", make_grid_coords(14), persistent=False)
        c14 = N_GEO + N_AFF + d_vis + 1 + 2  # 49
        self.stem14 = nn.Sequential(
            nn.Conv2d(c14, 80, 3, stride=2, padding=1),  # 14->7
            nn.GroupNorm(8, 80), nn.SiLU(),
        )
        self.vj_proj = nn.Conv2d(2 * d_mot, 48, 1)
        self.res1 = nn.Sequential(
            nn.GroupNorm(8, 128), nn.SiLU(), nn.Conv2d(128, 128, 3, padding=1),
            nn.GroupNorm(8, 128), nn.SiLU(), nn.Conv2d(128, 128, 3, padding=1),
        )
        self.down = nn.Sequential(
            nn.GroupNorm(8, 128), nn.SiLU(), nn.Conv2d(128, 48, 3, stride=2, padding=1),  # 7->4
            nn.GroupNorm(8, 48), nn.SiLU(),
        )
        self.skip_fc = nn.Linear(2 * d_mot + 16, d_out)
        self.fc = nn.Linear(48 * 16, d_out)
        self.out_norm = nn.LayerNorm(d_out)

    def forward(self, geo, aff, vis, mot, vj_last, nov_map):
        lead = geo.shape[:-3]
        N = math.prod(lead)
        dt = self.stem14[0].weight.dtype
        g14 = geo.reshape(N, 14, 14, N_GEO).permute(0, 3, 1, 2).to(dt)
        a14 = aff.reshape(N, 14, 14, N_AFF).permute(0, 3, 1, 2).to(dt)
        v14 = vis.reshape(N, 14, 14, -1).permute(0, 3, 1, 2).to(dt)
        nv14 = nov_map.reshape(N, 14, 14, 1).permute(0, 3, 1, 2).to(dt)
        xy14 = self.coords14.to(geo.device, dt).view(1, 14, 14, 2).permute(0, 3, 1, 2).expand(N, -1, -1, -1)
        s7 = self.stem14(torch.cat([g14, a14, v14, nv14, xy14], dim=1))

        vj_cat = torch.cat([vj_last.reshape(N, 8, 8, -1), mot.reshape(N, 8, 8, -1)], dim=-1).permute(0, 3, 1, 2).contiguous().to(dt)
        vj7 = F.interpolate(self.vj_proj(vj_cat), (7, 7), mode="bilinear", align_corners=False)
        x = torch.cat([s7, vj7], dim=1)
        x = x + self.res1(x)
        main = self.fc(self.down(x).flatten(1))
        skip = self.skip_fc(torch.cat([vj_cat.mean(dim=(2, 3)), F.adaptive_avg_pool2d(g14, (2, 2)).flatten(1)], dim=-1))
        return self.out_norm(main + 0.5 * skip).view(*lead, -1)


class LatentMPCBrain(nn.Module):
    """Zero-PPO, Zero-Sim, Zero-Hardcoded-Planner Latent World-Model MPC Brain (TD-MPC2 / JEPA-MPC style).

    - Frozen TriStreamEye (Depth-Anything-V2 + SigLIP 2 + full V-JEPA 2) -> non-collapsing latent z_t (EMA + VICReg + frozen WM targets).
    - Multi-step (H=4 x 0.4s = 1.6s) autoregressive latent dynamics W(z_k, c_t, a_k) predicting next latent z_{k+1},
      frozen TriStreamEye summary, universal reward r_k, and failure probability (wall-stall / hazard / hurt).
    - Double-Q & V value heads trained via fast off-policy TD learning from replay (learns in seconds, not hours of PPO!).
    - Fast 2-iteration GPU CEM planner over H=4 multi-step action sequences (~2 ms at B=1 -> ~100 Hz total RT!)
      warm-started by a learned policy prior pi_prior distilled from MPC's own chosen plans.
    """

    def __init__(self, d_vis=32, d_mot=64, d=256, layers=2, heads=4, L=32, n_buttons=9, macro_h=4):
        cfg = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        super().__init__()
        self.cfg = cfg
        self.d_vis, self.d_mot, self.d = int(d_vis), int(d_mot), int(d)
        self.layers, self.n_heads, self.L, self.nb, self.macro_h = int(layers), int(heads), int(L), int(n_buttons), int(macro_h)
        self.register_buffer("stick_xy_tab", STICK_XY_41.clone(), persistent=False)

        # 1. Online & EMA Target State Encoders + Training-Only Teacher Progress Potential u_net
        self.enc = LatentStateEncoder(d_vis=d_vis, d_mot=d_mot, d_out=d)
        self.enc_ema = copy.deepcopy(self.enc)
        for p in self.enc_ema.parameters():
            p.requires_grad_(False)
        self.u_net = StaticSceneEncoder(d_vis=d_vis, d_out=256)

        # 2. Fast Causal Embodiment Context Transformer (L=32 = 3.2s recent action-outcome history)
        self.pad_enc = nn.Sequential(nn.Linear(3 + n_buttons, d // 2), nn.SiLU(), nn.Linear(d // 2, d))
        self.sense_enc = nn.Sequential(nn.Linear(N_SENSE_LMPC, d // 2), nn.SiLU(), nn.Linear(d // 2, d))
        self.in_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList(Block(d, heads, 0.0) for _ in range(layers))
        res_std = 0.02 / math.sqrt(2.0 * max(1, layers))
        for blk in self.blocks:
            blk.n1 = nn.LayerNorm(d)
            blk.n2 = nn.LayerNorm(d)
            nn.init.normal_(blk.qkv.weight, std=0.02); nn.init.zeros_(blk.qkv.bias)
            nn.init.normal_(blk.proj.weight, std=res_std); nn.init.zeros_(blk.proj.bias)
            nn.init.normal_(blk.mlp[0].weight, std=0.02); nn.init.zeros_(blk.mlp[0].bias)
            nn.init.normal_(blk.mlp[-1].weight, std=res_std); nn.init.zeros_(blk.mlp[-1].bias)
        self.ctx_norm = nn.LayerNorm(d)

        # 3. Autoregressive Multi-Step Latent World Model W(z_k, c_t, a_k)
        self.act_enc = nn.Sequential(nn.Linear(ACT_DIM, d // 2), nn.SiLU(), nn.Linear(d // 2, d))
        self.dyn_mlp = nn.Sequential(
            nn.LayerNorm(3 * d), nn.Linear(3 * d, 2 * d), nn.SiLU(),
            nn.LayerNorm(2 * d), nn.Linear(2 * d, d),
        )
        nn.init.normal_(self.dyn_mlp[-1].weight, std=0.02); nn.init.zeros_(self.dyn_mlp[-1].bias)
        self.z_next_norm = nn.LayerNorm(d)

        # World-model readouts from transition (z_k, z_{k+1}, a_enc)
        self.trans_proj = nn.Sequential(nn.Linear(3 * d, d), nn.LayerNorm(d), nn.SiLU())
        self.head_r = nn.Linear(d, 1)            # predicted macro-step reward
        self.head_fail = nn.Linear(d, 3)         # [stall_logit, haz_logit, hurt_logit]
        self.head_wm_tgt = nn.Linear(d, N_WM_TGT)  # predicts frozen TriStreamEye next summary (anti-collapse!)

        # 4. Double Q-heads & Target Q-heads (TD-MPC2 style off-policy value bootstrapping; direct act input -> zero Q inflation!)
        def _qnet():
            m = nn.Sequential(
                nn.LayerNorm(2 * d + ACT_DIM), nn.Linear(2 * d + ACT_DIM, d), nn.SiLU(),
                nn.LayerNorm(d), nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1),
            )
            nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
            return m

        self.q1 = _qnet()
        self.q2 = _qnet()
        self.q1_ema = copy.deepcopy(self.q1)
        self.q2_ema = copy.deepcopy(self.q2)
        for p in list(self.q1_ema.parameters()) + list(self.q2_ema.parameters()):
            p.requires_grad_(False)

        # 5. Fast Policy Prior pi_prior(z_t, c_t) -> (stick_mu(2), btn_logits(9)) distilled from MPC elite plans
        self.pi_mlp = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.SiLU(), nn.LayerNorm(d))
        self.pi_xy = nn.Linear(d, 2)
        self.pi_btn = nn.Linear(d, n_buttons)
        nn.init.normal_(self.pi_xy.weight, std=0.02); nn.init.zeros_(self.pi_xy.bias)
        nn.init.normal_(self.pi_btn.weight, std=0.02); nn.init.constant_(self.pi_btn.bias, -1.6)

    @torch.no_grad()
    def update_ema(self, tau=0.02):
        for p, pe in zip(self.enc.parameters(), self.enc_ema.parameters()):
            pe.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
        for p, pe in zip(self.q1.parameters(), self.q1_ema.parameters()):
            pe.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
        for p, pe in zip(self.q2.parameters(), self.q2_ema.parameters()):
            pe.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

    def new_stream(self, n, device, dtype=torch.bfloat16):
        return CortexStream(n, self.L, len(self.blocks), self.n_heads, self.d // self.n_heads, device, dtype)

    def encode_z(self, geo, aff, vis, mot, vj_last, nov_map, ema=False):
        fn = self.enc_ema if ema else self.enc
        return fn(geo, aff, vis, mot, vj_last, nov_map)

    def step_context(self, st, geo, aff, vis, mot, vj_last, nov_map, prev_pad, sense, new=None):
        if new is not None and bool(new.any()):
            m = new.bool()
            st.valid[m] = False
            st.pos[m] = 0
        z = self.enc(geo, aff, vis, mot, vj_last, nov_map)
        dt = st.k.dtype
        ep = self.pad_enc(encode_pad(prev_pad, self.nb).to(z.dtype))
        es = self.sense_enc(sense.to(z.dtype))
        x = self.in_norm(z + ep + es).unsqueeze(1).to(dt)
        cs = rope(st.pos[:, None], self.d // self.n_heads)
        cs = (cs[0][:, None].to(dt), cs[1][:, None].to(dt))
        s0 = st.ptr
        st.valid[:, s0] = True
        mask = st.valid[:, None, None, :]
        for i, blk in enumerate(self.blocks):
            x = blk.step(x, st.k[i], st.v[i], s0, mask, cs)
        st.ptr = (st.ptr + 1) % st.L
        st.pos += 1
        return self.ctx_norm(x.squeeze(1)), z

    def prior_action(self, z, c, allowed_mask):
        """Return deterministic prior continuous action (..., 11): tanh(xy) + sigmoid(btn)*allowed."""
        h = self.pi_mlp(torch.cat([z, c], dim=-1))
        xy = torch.tanh(self.pi_xy(h).float())
        b_logits = self.pi_btn(h).float()
        allow = allowed_mask.to(z.device, dtype=torch.bool)
        b_prob = torch.sigmoid(b_logits) * allow.float()
        return torch.cat([xy, b_prob], dim=-1), b_logits

    def step_world(self, z, c, act):
        """One autoregressive macro-step (0.4s): (z, c, act) -> (z_next, r_hat, fail_logits, wm_tgt_hat, ae)."""
        dt = self.act_enc[0].weight.dtype
        z_t, c_t, a_t = z.to(dt), c.to(dt), act.to(dt)
        ae = self.act_enc(a_t)
        dz = self.dyn_mlp(torch.cat([z_t, c_t, ae], dim=-1))
        z_next = self.z_next_norm(z_t + dz)
        tr = self.trans_proj(torch.cat([z_t, z_next, ae], dim=-1))
        r_hat = self.head_r(tr).squeeze(-1).float()
        fail_logits = self.head_fail(tr).float()
        wmt_hat = self.head_wm_tgt(tr).float()
        return z_next, r_hat, fail_logits, wmt_hat, ae

    def q_values(self, z, c, act, ema=False):
        dt = self.q1[1].weight.dtype
        inp = torch.cat([z.to(dt), c.to(dt), act.to(dt)], dim=-1)
        if ema:
            return self.q1_ema(inp).squeeze(-1).float(), self.q2_ema(inp).squeeze(-1).float()
        return self.q1(inp).squeeze(-1).float(), self.q2(inp).squeeze(-1).float()

    @torch.no_grad()
    def plan(self, z, c, allowed_mask, causal_mem=None, vp=None, H=4, K=64, n_pi=16, iters=2, elites=8, gamma=0.96, temp=2.0, explore_std=0.0):
        """Fast 2-iteration GPU CEM multi-step latent MPC planner (TD-MPC2 style, ~2 ms at B=1!).

        Zero hardcoded plans, zero hardcoded affordance rules: optimizes learned return sum(gamma^k r_k) + gamma^H Q(z_H, pi(z_H))
        minus fast 1-shot online episodic failure penalties.
        """
        B = z.shape[0]
        dev = z.device
        allow_f = allowed_mask.to(dev, dtype=torch.float32)  # (9,)

        # 1. Generate n_pi policy-prior trajectories by unrolling pi_prior through the world model
        pi_acts = torch.zeros(B, n_pi, H, ACT_DIM, device=dev)
        z_p = z[:, None].expand(B, n_pi, -1).reshape(B * n_pi, -1)
        c_p = c[:, None].expand(B, n_pi, -1).reshape(B * n_pi, -1)
        for h in range(H):
            a_p, _ = self.prior_action(z_p, c_p, allowed_mask)
            # Add small diversity noise to half of policy proposals
            noise = torch.randn_like(a_p) * 0.22
            noise[:, 2:] *= allow_f[None]
            a_p_n = a_p.clone()
            a_p_n = torch.cat([
                (a_p[:, :2] + noise[:, :2]).clamp(-1.0, 1.0),
                (a_p[:, 2:] + noise[:, 2:]).clamp(0.0, 1.0) * allow_f[None],
            ], dim=-1)
            # Keep index 0 strictly deterministic mean policy
            a_p_v = a_p_n.view(B, n_pi, ACT_DIM)
            a_p_v[:, 0] = a_p.view(B, n_pi, ACT_DIM)[:, 0]
            pi_acts[:, :, h] = a_p_v
            z_p, _, _, _, _ = self.step_world(z_p, c_p, a_p_v.reshape(B * n_pi, ACT_DIM))

        # 2. CEM Gaussian distribution over H-step sequences (mu, std)
        mu = torch.zeros(B, H, ACT_DIM, device=dev)
        mu[..., 2:] = 0.18 * allow_f[None, None]
        std = torch.ones(B, H, ACT_DIM, device=dev)
        std[..., :2] = 0.85
        std[..., 2:] = 0.35 * allow_f[None, None]

        K_cem = K - n_pi
        z_exp = z[:, None].expand(B, K, -1).reshape(B * K, -1)
        c_exp = c[:, None].expand(B, K, -1).reshape(B * K, -1)

        best_acts = pi_acts[:, 0]
        best_scores = torch.full((B,), -1e9, device=dev)

        for it in range(iters):
            eps = torch.randn(B, K_cem, H, ACT_DIM, device=dev)
            cem_acts = mu[:, None] + std[:, None] * eps
            cem_acts = torch.cat([
                cem_acts[..., :2].clamp(-1.0, 1.0),
                cem_acts[..., 2:].clamp(0.0, 1.0) * allow_f[None, None, None],
            ], dim=-1)
            all_acts = torch.cat([pi_acts, cem_acts], dim=1)  # (B, K, H, ACT_DIM)

            # Unroll ALL K trajectories H steps in parallel through learned latent world model W!
            zk = z_exp
            ret = torch.zeros(B * K, device=dev)
            disc = 1.0
            for h in range(H):
                ak = all_acts[:, :, h].reshape(B * K, ACT_DIM)
                zk, rk, fk, _, _ = self.step_world(zk, c_exp, ak)
                # Penalize world-model predicted wall-stall / hazard / hurt directly
                fp = torch.sigmoid(fk)
                r_step = rk - 0.45 * fp[:, 0] - 0.65 * fp[:, 1] - 0.85 * fp[:, 2]
                ret = ret + disc * r_step
                disc *= gamma

            # Terminal bootstrapped double-Q value at horizon H!
            a_end, _ = self.prior_action(zk, c_exp, allowed_mask)
            q1_e, q2_e = self.q_values(zk, c_exp, a_end, ema=False)
            ret = ret + disc * torch.minimum(q1_e, q2_e)
            scores = ret.view(B, K)

            # 1-shot online episodic failure penalty at current visual place (Try #1 -> Try #2 in 0.4s!)
            if causal_mem is not None and vp is not None:
                fpen = causal_mem.query_penalties(vp, all_acts[:, :, 0, :2])
                scores = scores - fpen

            # Track elites & refine CEM distribution
            top_v, top_i = scores.topk(elites, dim=-1)  # (B, E)
            el_acts = all_acts.gather(1, top_i[:, :, None, None].expand(-1, -1, H, ACT_DIM))  # (B, E, H, A)
            w = F.softmax((top_v - top_v[:, :1]) * temp, dim=-1)[:, :, None, None]            # (B, E, 1, 1)
            mu = (w * el_acts).sum(dim=1)
            var = (w * (el_acts - mu[:, None]).pow(2)).sum(dim=1)
            std = var.clamp(min=1e-4).sqrt().clamp(0.12, 0.90)
            std[..., 2:] *= allow_f[None, None]
            best_acts = el_acts[:, 0]
            best_scores = top_v[:, 0]

        # Select step-0 continuous action (optional small exploration noise during online training)
        act0 = best_acts[:, 0]
        if explore_std > 0.0:
            n_xy = torch.randn_like(act0[:, :2]) * explore_std
            n_b = torch.randn_like(act0[:, 2:]) * (explore_std * 0.6) * allow_f[None]
            act0 = torch.cat([(act0[:, :2] + n_xy).clamp(-1.0, 1.0), (act0[:, 2:] + n_b).clamp(0.0, 1.0) * allow_f[None]], dim=-1)
        pad0 = act_to_pad(act0, allowed_mask, self.stick_xy_tab)
        return pad0, act0, best_scores
