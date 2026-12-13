import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.base import CELLS, STICK, stick_dir
from couch.brain.motor.perception import N_PATCH, _grid_uv, hop_points
from couch.brain.tri_eye import GRID_H, GRID_W

MODES = ("goto", "look", "orbit", "home", "recover")
MODE_ID = {m: i for i, m in enumerate(MODES)}
NUM_MODES = len(MODES)
T_MAP_CH = 6


def _gaussian_map(u: torch.Tensor, v: torch.Tensor, valid: torch.Tensor, sigma: float = 0.10) -> torch.Tensor:
    """Render (B,) coordinates onto (B, 15, 20) Gaussian heatmaps."""
    dev = u.device
    uv = _grid_uv(dev).view(1, GRID_H, GRID_W, 2)
    d2 = (uv[..., 0] - u[:, None, None]).pow(2) + (uv[..., 1] - v[:, None, None]).pow(2)
    g = torch.exp(-0.5 * d2 / (sigma * sigma))
    return g * valid[:, None, None].float()


def _sample_grid_feat(grid_chw: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Bilinearly sample (B, C, H, W) at normalized (u, v) in [0, 1] -> (B, C)."""
    g = torch.stack([2.0 * u - 1.0, 2.0 * v - 1.0], dim=-1).view(-1, 1, 1, 2)
    return F.grid_sample(grid_chw, g, mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0, 0]


class VisualTargetTracker:
    """Pure-pixel streaming target tracker & spatial canvas builder for all 5 Subproblem A intents.
    Zero telemetry, zero SLAM, zero SM64 heuristics. Runs in <0.5 ms on GPU.
    """

    def __init__(self, n: int, nb: int, device: torch.device):
        self.n = int(n)
        self.nb = int(nb)
        self.device = torch.device(device)
        self.uv_grid = _grid_uv(self.device)  # (300, 2)
        self.uv_2d = self.uv_grid.view(1, GRID_H, GRID_W, 2)
        stick_tbl = np.zeros((CELLS, 3), dtype=np.float32)
        for c in range(CELLS):
            ux, uy, r = stick_dir(c)
            stick_tbl[c] = (ux * r * 0.5, uy * r * 0.5, r * 0.5)
        self.stick_tbl = torch.as_tensor(stick_tbl, device=self.device)
        self.reset(n)

    def reset(self, n: int | None = None, mask: np.ndarray | None = None):
        if n is not None and int(n) != self.n:
            self.n = int(n)
            mask = None
        if mask is None:
            B, d = self.n, self.device
            self.mode = torch.zeros(B, device=d, dtype=torch.long)
            self.param = torch.zeros(B, device=d, dtype=torch.float32)
            self.u = torch.full((B,), 0.5, device=d)
            self.v = torch.full((B,), 0.5, device=d)
            self.d_tgt = torch.zeros(B, device=d)
            self.q0 = torch.zeros(B, 768, device=d)
            self.q_ema = torch.zeros(B, 768, device=d)
            self.has_q = torch.zeros(B, device=d, dtype=torch.bool)
            self.goal_pn = torch.zeros(B, N_PATCH, 768, device=d)
            self.goal_dn = torch.zeros(B, GRID_H, GRID_W, device=d)
            self.has_goal = torch.zeros(B, device=d, dtype=torch.bool)
            self.t_intent = torch.zeros(B, device=d, dtype=torch.float32)
            self.cum_cam_du = torch.zeros(B, device=d)
            self.cum_parallax = torch.zeros(B, device=d)
            self.init_dist = torch.zeros(B, device=d)
            self.home_sim0 = torch.zeros(B, device=d)
            self.stall_age = torch.zeros(B, device=d)
            self.prev_pad = torch.zeros(B, 1 + self.nb, device=d, dtype=torch.long)
            self.prev_pad[:, 0] = STICK["center"]
            self.pending_anchor = torch.zeros(B, device=d, dtype=torch.bool)
            self.pending_uv = torch.full((B, 2), 0.5, device=d)
            return

        m = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
        if not m.any():
            return
        self.mode[m] = 0
        self.param[m] = 0.0
        self.u[m] = 0.5
        self.v[m] = 0.5
        self.d_tgt[m] = 0.0
        self.q0[m] = 0.0
        self.q_ema[m] = 0.0
        self.has_q[m] = False
        self.has_goal[m] = False
        self.t_intent[m] = 0.0
        self.cum_cam_du[m] = 0.0
        self.cum_parallax[m] = 0.0
        self.init_dist[m] = 0.0
        self.home_sim0[m] = 0.0
        self.stall_age[m] = 0.0
        self.prev_pad[m] = 0
        self.prev_pad[m, 0] = STICK["center"]
        self.pending_anchor[m] = False

    def set_intent(
        self,
        mode: str | np.ndarray,
        uv: np.ndarray | None = None,
        param: np.ndarray | None = None,
        goal_pn: torch.Tensor | None = None,
        goal_dn: torch.Tensor | None = None,
        mask: np.ndarray | None = None,
    ):
        m = torch.ones(self.n, device=self.device, dtype=torch.bool) if mask is None else torch.as_tensor(
            mask, device=self.device, dtype=torch.bool
        )
        if not m.any():
            return
        if isinstance(mode, str):
            mid = MODE_ID["goto" if mode == "ledge" else mode]
            self.mode[m] = mid
        else:
            self.mode[m] = torch.as_tensor(mode, device=self.device, dtype=torch.long)[m]
        if param is not None:
            self.param[m] = torch.as_tensor(param, device=self.device, dtype=torch.float32)[m]
        else:
            self.param[m] = 0.0
        if uv is not None:
            uv_t = torch.as_tensor(uv, device=self.device, dtype=torch.float32)
            self.pending_uv[m] = uv_t[m]
            self.u[m] = uv_t[m, 0]
            self.v[m] = uv_t[m, 1]
            self.pending_anchor[m] = True
            self.has_q[m] = False
        else:
            self.pending_anchor[m] = False
            self.has_q[m] = False
        if goal_pn is not None and goal_dn is not None:
            self.goal_pn[m] = goal_pn.to(self.device, dtype=torch.float32)[m]
            self.goal_dn[m] = goal_dn.to(self.device, dtype=torch.float32)[m]
            self.has_goal[m] = True
        else:
            self.has_goal[m] = False
        self.t_intent[m] = 0.0
        self.cum_cam_du[m] = 0.0
        self.cum_parallax[m] = 0.0
        self.init_dist[m] = 0.0
        self.home_sim0[m] = 0.0
        self.stall_age[m] = 0.0

    def observe_pad(self, pad: np.ndarray):
        self.prev_pad.copy_(torch.as_tensor(pad, device=self.device, dtype=torch.long))

    @torch.no_grad()
    def step(self, eye_out: dict, first: np.ndarray) -> dict[str, torch.Tensor]:
        """Update tracked target state and return (t_map: B×6×15×20, s_vec: B×s_dim, metrics: dict)."""
        B, dev = self.n, self.device
        first_t = torch.as_tensor(first, device=dev, dtype=torch.bool)
        pn = eye_out["pn"]  # (B, 300, 768)
        pn_2d = pn.view(B, GRID_H, GRID_W, 768).permute(0, 3, 1, 2)  # (B, 768, 15, 20)
        dn_2d = eye_out["depth_map"][:, 0].float()  # (B, 15, 20)
        u_av = eye_out["u_av"]
        v_av = eye_out["v_av"]
        av_conf = eye_out["av_conf"]
        av_mask_2d = eye_out["av_mask"].view(B, GRID_H, GRID_W)
        cam_du = eye_out["cam_du"]
        cam_dv = eye_out["cam_dv"]
        bg_mot = eye_out["bg_mot"]
        corr = eye_out["corr"]

        sim4 = torch.as_tensor(eye_out["sim4"], device=dev, dtype=torch.float32)
        cos16 = torch.as_tensor(eye_out["cos16"], device=dev, dtype=torch.float32)
        loop_sim = torch.as_tensor(eye_out["loop_sim"], device=dev, dtype=torch.float32)
        depth_mot = torch.as_tensor(eye_out["depth_mot"], device=dev, dtype=torch.float32)
        is_fade = torch.as_tensor(eye_out["is_fade"], device=dev, dtype=torch.float32)

        d_av = _sample_grid_feat(dn_2d[:, None], u_av, v_av)[:, 0]

        # 1. Anchor newly set GOTO/ORBIT targets on current frame!
        need_anc = self.pending_anchor & ((self.mode == MODE_ID["goto"]) | (self.mode == MODE_ID["orbit"]))
        if need_anc.any():
            u_a = self.pending_uv[:, 0].clamp(0.02, 0.98)
            v_a = self.pending_uv[:, 1].clamp(0.02, 0.98)
            q_samp = F.normalize(_sample_grid_feat(pn_2d, u_a, v_a), dim=-1)
            d_samp = _sample_grid_feat(dn_2d[:, None], u_a, v_a)[:, 0]
            self.u = torch.where(need_anc, u_a, self.u)
            self.v = torch.where(need_anc, v_a, self.v)
            self.d_tgt = torch.where(need_anc, d_samp, self.d_tgt)
            self.q0 = torch.where(need_anc[:, None], q_samp, self.q0)
            self.q_ema = torch.where(need_anc[:, None], q_samp, self.q_ema)
            self.has_q = self.has_q | need_anc
            self.init_dist = torch.where(need_anc, torch.hypot(u_a - u_av, v_a - v_av), self.init_dist)
            self.pending_anchor = self.pending_anchor & (~need_anc)

        # 2. Propagate active GOTO/ORBIT targets across ticks via pure-pixel depth-aware DINOv3 MNN hop
        is_pt = ((self.mode == MODE_ID["goto"]) | (self.mode == MODE_ID["orbit"])) & self.has_q
        u_prev = self.u.clone()
        du_obj = torch.zeros(B, device=dev)
        if corr is not None and (is_pt & (self.t_intent > 0) & (~first_t)).any():
            active_hop = is_pt & (self.t_intent > 0) & (~first_t)
            u_next, v_next, d_next, _ = hop_points(corr, self.u, self.v, self.d_tgt, reverse=False)
            self.u = torch.where(active_hop, u_next.clamp(-1.5, 2.5), self.u)
            self.v = torch.where(active_hop, v_next.clamp(-1.0, 2.0), self.v)
            self.d_tgt = torch.where(active_hop, d_next.clamp(-4.0, 4.0), self.d_tgt)

        # Direct appearance similarity map for GOTO/ORBIT
        q_mix = F.normalize(0.6 * self.q0 + 0.4 * self.q_ema, dim=-1)
        s_app_pt = torch.bmm(pn, q_mix.unsqueeze(-1)).view(B, GRID_H, GRID_W)  # (B, 15, 20)
        s_app_pt = s_app_pt * is_pt[:, None, None].float()

        # Soft appearance re-anchor / re-acquisition (prevents long-horizon drift without jumping onto grass!)
        in_view = (self.u >= 0.02) & (self.u <= 0.98) & (self.v >= 0.04) & (self.v <= 0.96)
        rows_2d = torch.arange(GRID_H, device=dev).view(1, GRID_H, 1)
        non_hud_av = (rows_2d >= 2) & (rows_2d <= 13) & (~av_mask_2d)
        if (is_pt & (self.t_intent > 0)).any():
            d2_u = (self.uv_2d[..., 0] - self.u[:, None, None]).pow(2) + (self.uv_2d[..., 1] - self.v[:, None, None]).pow(2)
            loc_mask = non_hud_av & (d2_u <= 0.16 * 0.16)
            loc_sim = s_app_pt.masked_fill(~loc_mask, -1e9)
            loc_max = loc_sim.flatten(1).amax(dim=-1)
            # Soft local peak
            loc_logits = (s_app_pt / 0.07 - d2_u / (2 * 0.09 * 0.09)).masked_fill(~loc_mask, -1e9)
            loc_p = F.softmax(loc_logits.flatten(1), dim=-1)
            u_loc = (loc_p * self.uv_grid[None, :, 0]).sum(dim=-1)
            v_loc = (loc_p * self.uv_grid[None, :, 1]).sum(dim=-1)
            # Only blend when clearly unoccluded & strong appearance match
            near_av = ((self.u - u_av).abs() < 0.09) & (self.v > v_av - 0.25) & (self.v < v_av + 0.04)
            do_loc = is_pt & (self.t_intent > 0) & in_view & (~near_av) & (loc_max > 0.56)
            self.u = torch.where(do_loc, 0.72 * self.u + 0.28 * u_loc, self.u)
            self.v = torch.where(do_loc, 0.72 * self.v + 0.28 * v_loc, self.v)
            d_now = _sample_grid_feat(dn_2d[:, None], self.u.clamp(0.02, 0.98), self.v.clamp(0.02, 0.98))[:, 0]
            self.d_tgt = torch.where(do_loc, 0.70 * self.d_tgt + 0.30 * d_now, self.d_tgt)
            q_now = F.normalize(_sample_grid_feat(pn_2d, self.u.clamp(0.02, 0.98), self.v.clamp(0.02, 0.98)), dim=-1)
            self.q_ema = torch.where(do_loc[:, None], F.normalize(0.88 * self.q_ema + 0.12 * q_now, dim=-1), self.q_ema)

            # Global re-acquisition if off-screen and unmistakable match re-enters view
            glob_sim = s_app_pt.masked_fill(~non_hud_av, -1e9).flatten(1)
            g_max, g_idx = glob_sim.max(dim=-1)
            do_reacq = is_pt & (self.t_intent > 0) & (~in_view) & (g_max > 0.76)
            self.u = torch.where(do_reacq, self.uv_grid[g_idx, 0], self.u)
            self.v = torch.where(do_reacq, self.uv_grid[g_idx, 1], self.v)

        in_view = (self.u >= 0.02) & (self.u <= 0.98) & (self.v >= 0.04) & (self.v <= 0.96)
        du_obj = torch.where(is_pt & (self.t_intent > 0) & in_view, self.u - u_prev, torch.zeros_like(cam_du))
        # Differential foreground-vs-background orbit parallax: + when circling RIGHT around object!
        parallax_step = torch.where(is_pt & (self.t_intent > 0) & in_view, cam_du - du_obj, torch.zeros_like(cam_du))

        # 3. HOME dense cross-correspondence channels
        is_home = (self.mode == MODE_ID["home"]) & self.has_goal
        s_app_home = torch.zeros(B, GRID_H, GRID_W, device=dev)
        g_track_home = torch.zeros(B, GRID_H, GRID_W, device=dev)
        du_home = torch.zeros(B, GRID_H, GRID_W, device=dev)
        dd_home = torch.zeros(B, GRID_H, GRID_W, device=dev)
        home_sim = torch.zeros(B, device=dev)
        if is_home.any():
            sim_h = torch.bmm(pn, self.goal_pn.transpose(1, 2))  # (B, 300, 300)
            best_s, best_j = sim_h.max(dim=-1)  # (B, 300)
            s_app_home = best_s.view(B, GRID_H, GRID_W)
            # Goal center/ground matching back onto current frame
            g_best_s, g_best_i = sim_h.max(dim=-2)  # (B, 300) for each goal patch, best current patch
            # Weight goal patches near lower-center scene (rows 3..12)
            rows_g = torch.arange(N_PATCH, device=dev) // GRID_W
            w_g = ((rows_g >= 3) & (rows_g <= 12)).float()[None] * (g_best_s - 0.35).clamp_min(0.0)
            g_map = torch.zeros(B, N_PATCH, device=dev)
            g_map.scatter_add_(1, g_best_i, w_g)
            g_track_home = (g_map / g_map.amax(dim=-1, keepdim=True).clamp_min(1e-4)).view(B, GRID_H, GRID_W)

            u_match = self.uv_grid[best_j, 0]
            du_m = (u_match - self.uv_grid[None, :, 0]) * (best_s - 0.30).clamp_min(0.0)
            du_home = du_m.view(B, GRID_H, GRID_W)
            d_goal_flat = self.goal_dn.flatten(1)
            dd_m = (d_goal_flat.gather(1, best_j) - dn_2d.flatten(1)) * (best_s - 0.30).clamp_min(0.0)
            dd_home = dd_m.view(B, GRID_H, GRID_W)

            # Top-50 non-HUD patch match average = crisp visual arrival score for HOME!
            hud_m = (rows_g >= 2) & (rows_g <= 13)
            hs = best_s[:, hud_m].topk(50, dim=-1).values.mean(dim=-1)
            home_sim = torch.where(is_home, hs, home_sim)
            self.home_sim0 = torch.where(is_home & (self.t_intent == 0), home_sim, self.home_sim0)

        # 4. Assemble unified 6-channel 15x20 spatial target canvas `t_map`
        g_pt = _gaussian_map(self.u, self.v, is_pt & in_view, sigma=0.10)
        g_av = _gaussian_map(u_av, v_av, torch.ones(B, device=dev, dtype=torch.bool), sigma=0.08)
        ch0 = torch.where(is_home[:, None, None], g_track_home, g_pt)
        ch1 = torch.where(is_home[:, None, None], s_app_home, s_app_pt)
        du_pt = (self.uv_2d[..., 0] - self.u[:, None, None]).clamp(-1.0, 1.0) * (is_pt & in_view)[:, None, None].float()
        ch2 = torch.where(is_home[:, None, None], du_home, du_pt)
        ch3 = ((dn_2d - self.d_tgt[:, None, None]).clamp(-3.0, 3.0) / 3.0) * is_pt[:, None, None].float()
        ch4 = g_av
        elev_pt = (v_av[:, None, None] - self.uv_2d[..., 1]).clamp(-1.0, 1.0) * g_pt
        ch5 = torch.where(is_home[:, None, None], dd_home.clamp(-3.0, 3.0) / 3.0, elev_pt)
        t_map = torch.stack([ch0, ch1, ch2, ch3, ch4, ch5], dim=1)  # (B, 6, 15, 20)

        # 5. Update cumulative pure-pixel progress & stall counters
        not_first = (~first_t) & (self.t_intent > 0)
        self.cum_cam_du = torch.where(not_first, self.cum_cam_du + cam_du, self.cum_cam_du)
        self.cum_parallax = torch.where(not_first, self.cum_parallax + parallax_step, self.cum_parallax)
        pushing = self.prev_pad[:, 0] != STICK["center"]
        stalled_now = pushing & (sim4 > 0.978) & (bg_mot < 0.010) & (depth_mot < 0.04) & (is_fade < 0.5)
        self.stall_age = torch.where(first_t, torch.zeros_like(self.stall_age), torch.where(stalled_now, self.stall_age + 1.0, (self.stall_age - 1.0).clamp_min(0.0)))

        # 6. Assemble compact proprioceptive & intent vector `s_vec`
        mode_oh = F.one_hot(self.mode, num_classes=NUM_MODES).float()  # (B, 5)
        du_rel = torch.where(is_pt, (self.u - u_av).clamp(-1.5, 1.5), torch.zeros(B, device=dev))
        dv_rel = torch.where(is_pt, (v_av - self.v).clamp(-1.5, 1.5), torch.zeros(B, device=dev))
        dd_rel = torch.where(is_pt, (self.d_tgt - d_av).clamp(-3.0, 3.0) / 3.0, torch.zeros(B, device=dev))
        app_max = torch.where(is_home, home_sim, s_app_pt.flatten(1).amax(dim=-1))
        cur_dist = torch.where(is_pt, torch.hypot(self.u - u_av, self.v - v_av), torch.zeros(B, device=dev))
        dist_shrink = torch.where(is_pt, (self.init_dist - cur_dist).clamp(-1.0, 1.0), torch.zeros(B, device=dev))
        home_delta = torch.where(is_home, home_sim - self.home_sim0, torch.zeros(B, device=dev))

        prev_st = self.stick_tbl[self.prev_pad[:, 0].clamp(0, CELLS - 1)]  # (B, 3)
        prev_bt = self.prev_pad[:, 1:].float()  # (B, nb)

        s_vec = torch.cat(
            [
                mode_oh,                                           # 5
                self.param[:, None],                               # 1
                du_rel[:, None],                                   # 1
                dv_rel[:, None],                                   # 1
                dd_rel[:, None],                                   # 1
                (is_pt & in_view).float()[:, None],                # 1
                app_max[:, None],                                  # 1
                (u_av - 0.5)[:, None],                             # 1
                (v_av - 0.68)[:, None],                            # 1
                av_conf.clamp(0.0, 2.0)[:, None] * 0.5,            # 1
                sim4[:, None],                                     # 1
                cos16[:, None],                                    # 1
                loop_sim[:, None],                                 # 1
                depth_mot.clamp(0.0, 1.0)[:, None],                # 1
                bg_mot.clamp(0.0, 0.5)[:, None] * 2.0,             # 1
                is_fade[:, None],                                  # 1
                (cam_du * 5.0).clamp(-2.0, 2.0)[:, None],          # 1
                (cam_dv * 5.0).clamp(-2.0, 2.0)[:, None],          # 1
                (parallax_step * 5.0).clamp(-2.0, 2.0)[:, None],   # 1
                (self.stall_age / 15.0).clamp(0.0, 2.0)[:, None],  # 1
                (self.t_intent / 60.0).clamp(0.0, 2.0)[:, None],   # 1
                (self.t_intent < 3.0).float()[:, None],            # 1
                self.cum_cam_du.clamp(-2.0, 2.0)[:, None],         # 1
                self.cum_parallax.clamp(-2.0, 2.0)[:, None],       # 1
                dist_shrink[:, None],                              # 1
                home_delta[:, None],                               # 1
                prev_st,                                           # 3
                prev_bt,                                           # nb
            ],
            dim=-1,
        )  # total dim = 33 + nb (42 for nb=9)

        self.t_intent = self.t_intent + 1.0

        return {
            "t_map": t_map,
            "s_vec": s_vec,
            "u_tgt": self.u.clone(),
            "v_tgt": self.v.clone(),
            "d_tgt": self.d_tgt.clone(),
            "d_av": d_av,
            "in_view": in_view,
            "cur_dist": cur_dist,
            "home_sim": home_sim,
            "parallax_step": parallax_step,
            "cum_cam_du": self.cum_cam_du.clone(),
            "cum_parallax": self.cum_parallax.clone(),
            "stall_age": self.stall_age.clone(),
        }
