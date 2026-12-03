import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.brain.geosem_eye import AFF_IDX, N_AFF

SPATIAL_C = 4 + N_AFF + 32  # geo(4) + aff(10) + vis(32) = 46 on 14x14
MOTION_C = 64 + 64          # mot(64) + vj_last(64) = 128 on 8x8
SPATIAL_FLAT = 14 * 14 * SPATIAL_C
MOTION_FLAT = 8 * 8 * MOTION_C
OBS_FLAT = SPATIAL_FLAT + MOTION_FLAT


def pack_tristream(geo, aff, vis, mot, vj_last):
    lead = geo.shape[:-3]
    sp = torch.cat([geo, aff, vis], dim=-1).reshape(*lead, SPATIAL_FLAT)
    mo = torch.cat([mot, vj_last], dim=-1).reshape(*lead, MOTION_FLAT)
    return torch.cat([sp, mo], dim=-1).to(torch.float16)


def unpack_tristream(obs):
    lead = obs.shape[:-1]
    return obs[..., :SPATIAL_FLAT].view(*lead, 14, 14, SPATIAL_C), obs[..., SPATIAL_FLAT:].view(*lead, 8, 8, MOTION_C)


def universal_aff_prior(aff):
    flat = aff.float().reshape(*aff.shape[:-3], 196, N_AFF)
    pass_pk = flat[..., AFF_IDX["passage"]].topk(8, dim=-1).values.mean(dim=-1)
    path_pk = flat[..., AFF_IDX["path"]].topk(8, dim=-1).values.mean(dim=-1)
    item_pk = flat[..., AFF_IDX["item"]].topk(8, dim=-1).values.mean(dim=-1)
    ent_pk = flat[..., AFF_IDX["entity"]].topk(6, dim=-1).values.mean(dim=-1)
    haz_pk = flat[..., AFF_IDX["hazard"]].topk(8, dim=-1).values.mean(dim=-1)
    raw = pass_pk + 0.6 * path_pk + 0.5 * item_pk + 0.25 * ent_pk - 1.5 * (haz_pk - 0.35).clamp_min(0.0)
    return torch.sigmoid((raw - 0.35) * 3.0), haz_pk


class CorrelatedGumbel:
    def __init__(self, n, k, rho=0.85, device="cpu"):
        self.rho, self.s = float(rho), math.sqrt(max(1.0 - float(rho) ** 2, 1e-6))
        self.z = torch.randn(n, k, device=device)

    def reset(self, mask=None):
        if mask is None:
            self.z.normal_()
        elif bool(mask.any()):
            self.z[mask] = torch.randn(int(mask.sum()), self.z.shape[1], device=self.z.device)

    def sample(self, logits, temp=1.0):
        self.z.mul_(self.rho).add_(torch.randn_like(self.z), alpha=self.s)
        u = (0.5 * (1.0 + torch.erf(self.z * 0.70710678))).clamp(1e-6, 1.0 - 1e-6)
        return (logits / max(temp, 1e-3) - torch.log(-torch.log(u))).argmax(dim=-1)


def stick_grid_kernel(sigma=0.65):
    coords = torch.tensor([(c % 5 - 2, c // 5 - 2) for c in range(25)], dtype=torch.float32)
    k = torch.exp(-(coords[:, None, :] - coords[None, :, :]).pow(2).sum(dim=-1) / (2.0 * sigma * sigma))
    return k / k.sum(dim=-1, keepdim=True)


class TriStreamEncoder(nn.Module):
    def __init__(self, state_dim=256):
        super().__init__()
        self.state_dim = int(state_dim)
        self.sp_conv = nn.Sequential(
            nn.Conv2d(SPATIAL_C, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.mo_conv = nn.Sequential(
            nn.Conv2d(MOTION_C, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(1024), nn.Linear(1024, 384), nn.LayerNorm(384), nn.GELU(),
            nn.Linear(384, state_dim), nn.LayerNorm(state_dim),
        )

    def forward(self, obs):
        lead = obs.shape[:-1]
        sp, mo = unpack_tristream(obs.reshape(math.prod(lead), OBS_FLAT))
        h_sp = self.sp_conv(sp.float().permute(0, 3, 1, 2)).flatten(1)
        h_mo = self.mo_conv(mo.float().permute(0, 3, 1, 2)).flatten(1)
        return self.fuse(torch.cat([h_sp, h_mo], dim=-1)).view(*lead, self.state_dim)


class IQEMetric(nn.Module):
    def __init__(self, state_dim=256, groups=32, init_scale=2.0):
        super().__init__()
        assert state_dim % groups == 0
        self.groups = int(groups)
        self.proj = nn.Sequential(
            nn.Linear(state_dim, state_dim), nn.LayerNorm(state_dim), nn.GELU(), nn.Linear(state_dim, state_dim),
        )
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.raw_scale = nn.Parameter(torch.tensor(math.log(math.expm1(max(init_scale - 0.05, 1e-3)))))

    def embed(self, s):
        return self.proj(s)

    def dist_from_embed(self, u, v):
        u, v = u.unflatten(-1, (self.groups, -1)), v.unflatten(-1, (self.groups, -1))
        a, b = u, torch.maximum(u, v)
        order = a.argsort(dim=-1)
        a_s, b_s = a.gather(-1, order), b.gather(-1, order)
        prev_max = torch.cat([a_s[..., :1], b_s.cummax(dim=-1).values[..., :-1]], dim=-1)
        lens = F.relu(b_s - torch.maximum(a_s, prev_max)).sum(dim=-1)
        w = torch.sigmoid(self.alpha)
        return (F.softplus(self.raw_scale) + 0.05) * (w * lens.max(dim=-1).values + (1.0 - w) * lens.mean(dim=-1))

    def forward(self, s, g):
        return self.dist_from_embed(self.embed(s), self.embed(g))


class ValueNet(nn.Module):
    def __init__(self, state_dim=256):
        super().__init__()
        self.net_s2 = nn.Sequential(
            nn.LayerNorm(state_dim), nn.Linear(state_dim, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1),
        )
        self.net_real = nn.Sequential(
            nn.LayerNorm(state_dim), nn.Linear(state_dim, 256), nn.GELU(),
            nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 1),
        )

    def forward(self, s):
        return self.net_s2(s).squeeze(-1), self.net_real(s).squeeze(-1)


class SubgoalPolicy(nn.Module):
    def __init__(self, state_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(state_dim * 3), nn.Linear(state_dim * 3, 384), nn.GELU(),
            nn.Linear(384, 384), nn.GELU(), nn.Linear(384, state_dim),
        )
        self.out_norm = nn.LayerNorm(state_dim)

    def forward(self, s, g):
        return self.out_norm(s + self.net(torch.cat([s, g, g - s], dim=-1)))


class MotorPolicy(nn.Module):
    def __init__(self, state_dim=256, n_stick=25, n_btn=7):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.LayerNorm(state_dim * 3), nn.Linear(state_dim * 3, 384), nn.GELU(), nn.Linear(384, 384), nn.GELU(),
        )
        self.stick_head = nn.Linear(384, n_stick)
        self.btn_head = nn.Linear(384, n_btn)

    def forward(self, s, w):
        h = self.trunk(torch.cat([s, w, w - s], dim=-1))
        return self.stick_head(h), self.btn_head(h)


class AutoPolicy(nn.Module):
    def __init__(self, state_dim=256, n_stick=25, n_btn=7):
        super().__init__()
        self.gru = nn.GRU(state_dim, state_dim, batch_first=True)
        self.post = nn.Sequential(nn.LayerNorm(state_dim), nn.Linear(state_dim, 384), nn.GELU())
        self.stick_head = nn.Linear(384, n_stick)
        self.btn_head = nn.Linear(384, n_btn)

    def forward(self, s_seq, h0=None):
        out, h_n = self.gru(s_seq, h0)
        z = self.post(out)
        return self.stick_head(z), self.btn_head(z), h_n


class TriStreamHQGC(nn.Module):
    def __init__(
        self, state_dim=256, groups=32, n_stick=25, n_btn=7, offset=400.0, push_scale=40.0,
        eps_viol=0.04, beta_l=2.5, beta_h=2.5, beta_auto=3.0, max_awr_w=25.0,
        subgoal_thresh=24.0, step_cost=1.0 / 600.0,
    ):
        super().__init__()
        self.state_dim, self.n_stick, self.n_btn = int(state_dim), int(n_stick), int(n_btn)
        self.offset, self.push_scale, self.eps_viol = float(offset), float(push_scale), float(eps_viol)
        self.beta_l, self.beta_h, self.beta_auto = float(beta_l), float(beta_h), float(beta_auto)
        self.max_awr_w, self.subgoal_thresh, self.step_cost = float(max_awr_w), float(subgoal_thresh), float(step_cost)

        self.encoder = TriStreamEncoder(state_dim=state_dim)
        self.metric = IQEMetric(state_dim=state_dim, groups=groups)
        self.log_lam = nn.Parameter(torch.tensor(math.log(5.0)))
        self.val_net = ValueNet(state_dim=state_dim)
        self.pi_h = SubgoalPolicy(state_dim=state_dim)
        self.pi_l = MotorPolicy(state_dim=state_dim, n_stick=n_stick, n_btn=n_btn)
        self.pi_auto = AutoPolicy(state_dim=state_dim, n_stick=n_stick, n_btn=n_btn)
        self.register_buffer("stick_kernel", stick_grid_kernel(0.45), persistent=False)

    def encode(self, obs):
        return self.encoder(obs)

    def distance(self, s, g):
        return self.metric(s, g)

    def total_desirability(self, s):
        u_s2, v_real = self.val_net(s)
        return u_s2 + v_real, u_s2, v_real

    def qrl_loss(self, obs_t, obs_t1, obs_t4, obs_t8, n_rand_pairs=4):
        u_t = self.metric.embed(self.encoder(obs_t))
        u_t1 = self.metric.embed(self.encoder(obs_t1))
        u_t4 = self.metric.embed(self.encoder(obs_t4))
        u_t8 = self.metric.embed(self.encoder(obs_t8))

        d1 = self.metric.dist_from_embed(u_t, u_t1)
        d4 = self.metric.dist_from_embed(u_t, u_t4)
        d8 = self.metric.dist_from_embed(u_t, u_t8)
        z = torch.zeros_like(d1)
        viol = (
            F.smooth_l1_loss(F.relu(d1 - 1.0), z, beta=1.0)
            + 0.5 * F.smooth_l1_loss(F.relu((d4 - 4.0) / 4.0), z, beta=1.0)
            + 0.25 * F.smooth_l1_loss(F.relu((d8 - 8.0) / 8.0), z, beta=1.0)
        )

        u_all = torch.cat([u_t, u_t4], dim=0)
        d_rand = torch.cat([self.metric.dist_from_embed(u_all, u_all[torch.randperm(u_all.shape[0], device=u_all.device)]) for _ in range(n_rand_pairs)], dim=0)
        push = F.softplus((self.offset - d_rand) / self.push_scale).mean() * self.push_scale

        lam = self.log_lam.clamp(0.0, 4.2).exp()
        primal = push + lam.detach() * viol + 1e-4 * u_t.pow(2).mean()
        dual = -self.log_lam * (viol.detach() - self.eps_viol)
        return primal, dual, {"d1": float(d1.detach().mean()), "d4": float(d4.detach().mean()), "d_rand": float(d_rand.detach().mean()), "viol": float(viol.detach()), "lam": float(lam.detach())}

    def value_loss(self, obs_t, obs_t1, aff_prior, ret_real, pair_a=None, pair_b=None, pair_w=None, s2_blend=0.0):
        with torch.no_grad():
            s_t, s_t1 = self.encoder(obs_t), self.encoder(obs_t1)
        u_t, v_t = self.val_net(s_t)
        u_t1, _ = self.val_net(s_t1)

        aff_tgt = (aff_prior.float() - 0.5) * 4.0
        loss_real = F.smooth_l1_loss(v_t, ret_real.float())
        loss_aff = F.smooth_l1_loss(u_t, aff_tgt)
        loss_smooth = (u_t1 - u_t).pow(2).mean()
        loss_reg = 0.005 * u_t.pow(2).mean()

        loss_bt, bt_acc = torch.zeros((), device=obs_t.device), 0.0
        if pair_a is not None and len(pair_a) >= 4:
            with torch.no_grad():
                sa, sb = self.encoder(pair_a), self.encoder(pair_b)
            ua, _ = self.val_net(sa)
            ub, _ = self.val_net(sb)
            per = F.softplus(-(ua - ub))
            loss_bt = (per * pair_w).mean() if pair_w is not None else per.mean()
            bt_acc = float((ua > ub).float().mean())

        total = loss_real + (1.0 - 0.90 * s2_blend) * 0.25 * loss_aff + (1.5 * s2_blend) * loss_bt + 0.05 * loss_smooth + loss_reg
        return total, {"v_real": float(loss_real.detach()), "u_aff": float(loss_aff.detach()), "u_bt": float(loss_bt.detach()), "bt_acc": bt_acc, "u_mean": float(u_t.detach().mean()), "u_std": float(u_t.detach().std())}

    @torch.no_grad()
    def _bellman_v_and_c(self, u_s, u_goals, goal_u):
        B, D = u_s.shape
        M = u_goals.shape[0]
        d_mat = self.metric.dist_from_embed(u_s[:, None, :].expand(B, M, D), u_goals[None, :, :].expand(B, M, D))
        scale_d = torch.quantile(d_mat.reshape(-1), 0.90).clamp_min(15.0)
        u_span = (goal_u.max() - torch.quantile(goal_u, 0.25)).clamp_min(1.0)
        step_c = 0.12 * u_span / scale_d
        return (goal_u[None, :] - step_c * d_mat).max(dim=1).values, step_c

    @torch.no_grad()
    def quasimetric_bellman_v(self, u_s, u_goals, goal_u):
        return self._bellman_v_and_c(u_s, u_goals, goal_u)[0]

    @staticmethod
    def _awr_weights(adv, beta, max_w):
        # Zero-anchored AWR: only strictly positive Bellman progress gets w > 1; wall-stalls (adv < 0) are suppressed!
        w = torch.exp((beta * adv / adv.std().clamp_min(1e-3)).clamp(-10.0, 10.0)).clamp(0.0, max_w)
        return w / (w.mean() + 1e-6)

    def goal_policy_loss(self, obs_t, obs_th, obs_tk, obs_wl, obs_gh, stick_act, btn_act):
        with torch.no_grad():
            s_t, s_th, s_tk = self.encoder(obs_t), self.encoder(obs_th), self.encoder(obs_tk)
            s_wl, s_gh = self.encoder(obs_wl), self.encoder(obs_gh)
            w_l = self._awr_weights(self.metric(s_t, s_wl) - self.metric(s_th, s_wl) - 0.35 * 4.0, self.beta_l, self.max_awr_w)
            w_h = self._awr_weights(self.metric(s_t, s_gh) - self.metric(s_tk, s_gh) - 0.35 * 16.0, self.beta_h, self.max_awr_w)

        loss_h = (w_h * (self.pi_h(s_t, s_gh) - s_tk).pow(2).mean(dim=-1)).mean()
        st_lg, bt_lg = self.pi_l(s_t, s_wl)
        logp_st = F.log_softmax(st_lg, dim=-1)
        ce_st = -(self.stick_kernel[stick_act.long()] * logp_st).sum(dim=-1)
        bce_bt = F.binary_cross_entropy_with_logits(bt_lg, btn_act.float(), reduction="none").mean(dim=-1)
        ent_st = -(logp_st.exp() * logp_st).sum(dim=-1).mean()
        loss_l = (w_l * (ce_st + bce_bt)).mean() - 0.015 * ent_st
        return loss_h + loss_l, {"loss_h": float(loss_h.detach()), "loss_l": float(loss_l.detach())}

    def auto_policy_loss(self, obs_seq, stick_seq, btn_seq, r_seq, u_goals, goal_u):
        B, L, _ = obs_seq.shape
        T_eff = L - 24
        with torch.no_grad():
            s_seq = self.encoder(obs_seq)
            u_flat = self.metric.embed(s_seq.reshape(B * L, self.state_dim))
            v_flat, step_c = self._bellman_v_and_c(u_flat, u_goals, goal_u)
            v_star = v_flat.view(B, L)
            u_tot = self.total_desirability(s_seq.reshape(B * L, self.state_dim))[0].view(B, L)

            r2 = r_seq[:, :T_eff] + 0.99 * r_seq[:, 1 : T_eff + 1]
            r8 = sum((0.99 ** k) * r_seq[:, k : T_eff + k] for k in range(8))
            r24 = sum((0.99 ** k) * r_seq[:, k : T_eff + k] for k in range(24))
            adv2 = r2 + (v_star[:, 2 : T_eff + 2] - v_star[:, :T_eff]) + 0.4 * (u_tot[:, 2 : T_eff + 2] - u_tot[:, :T_eff]) - 0.5 * step_c * 2.0
            adv8 = r8 + (v_star[:, 8 : T_eff + 8] - v_star[:, :T_eff]) + 0.4 * (u_tot[:, 8 : T_eff + 8] - u_tot[:, :T_eff]) - 0.5 * step_c * 8.0
            adv24 = r24 + (v_star[:, 24 : T_eff + 24] - v_star[:, :T_eff]) + 0.4 * (u_tot[:, 24 : T_eff + 24] - u_tot[:, :T_eff]) - 0.5 * step_c * 24.0
            adv = 0.30 * adv2 + 0.35 * adv8 + 0.35 * adv24
            w = self._awr_weights(adv.reshape(-1), self.beta_auto, self.max_awr_w).view(B, T_eff)

        st_lg, bt_lg, _ = self.pi_auto(s_seq[:, :T_eff])
        logp_st = F.log_softmax(st_lg, dim=-1)
        ce_st = -(self.stick_kernel[stick_seq[:, :T_eff].long()] * logp_st).sum(dim=-1)
        bce_bt = F.binary_cross_entropy_with_logits(bt_lg, btn_seq[:, :T_eff].float(), reduction="none").mean(dim=-1)

        ent_st = -(logp_st.exp() * logp_st).sum(dim=-1).mean()
        p_bt = torch.sigmoid(bt_lg)
        ent_bt = -(p_bt * F.logsigmoid(bt_lg) + (1.0 - p_bt) * F.logsigmoid(-bt_lg)).mean()
        loss = (w * (ce_st + bce_bt)).mean() - 0.015 * ent_st - 0.002 * ent_bt
        acc = float((st_lg.argmax(dim=-1) == stick_seq[:, :T_eff]).float().mean())
        return loss, {"loss_auto": float(loss.detach()), "adv_std": float(adv.std()), "ent_st": float(ent_st.detach()), "ent_bt": float(ent_bt.detach()), "acc": acc}

    @torch.no_grad()
    def act_goal(self, s_t, s_goal, temp=0.40, gumbel=None, deterministic=False):
        d = self.metric(s_t, s_goal)
        w = torch.where((d > self.subgoal_thresh).unsqueeze(-1), self.pi_h(s_t, s_goal), s_goal)
        st_lg, bt_lg = self.pi_l(s_t, w)
        if deterministic:
            return st_lg.argmax(dim=-1), (bt_lg > 0.0).long(), d
        stick = gumbel.sample(st_lg, temp=temp) if gumbel is not None else torch.distributions.Categorical(logits=st_lg / max(temp, 1e-3)).sample()
        return stick, torch.bernoulli(torch.sigmoid(bt_lg)).long(), d

    @torch.no_grad()
    def act_auto(self, s_t, h_prev, temp=0.35, gumbel=None, deterministic=False):
        st_lg, bt_lg, h_next = self.pi_auto(s_t.unsqueeze(1), h_prev)
        st_lg, bt_lg = st_lg.squeeze(1), bt_lg.squeeze(1)
        if deterministic:
            return st_lg.argmax(dim=-1), (bt_lg > 0.0).long(), h_next
        stick = gumbel.sample(st_lg, temp=temp) if gumbel is not None else torch.distributions.Categorical(logits=st_lg / max(temp, 1e-3)).sample()
        return stick, torch.bernoulli(torch.sigmoid(bt_lg)).long(), h_next
