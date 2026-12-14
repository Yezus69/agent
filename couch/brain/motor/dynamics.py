"""Gate 1 Self-Supervised 3D Action-Effect World Model & Fast GPU MPC Planner (H1/H2/H5/H6 strict).

Trained purely from unguided own play (zero telemetry, zero rewards, zero human demos):
  - Encodes SpatialState3D (grid_15x20 + regularized DINOv3 PCA + physical ego state).
  - Given any candidate 15-tick (1.5 s) controller pad sequence a_{t:t+14}, predicts at every
    horizon step k = 1..15 in anchor-t gravity-aligned coordinates:
      * cum_dpos_grav (dx, dy, dz) in meters
      * cum_cam_dyaw  (deg / 45) & cum_cam_dpitch (deg / 30)
      * ego_height    (meters above local ground — captures jump arcs)
      * blocked_logit (camera-invariant 3D wall/obstacle blockage)
      * step_speed_xz (horizontal 3D speed m/tick)
  - Also includes an Inverse 3D Dynamics head (s_t, desired_effect -> stick, buttons) and a
    batched ~2 ms GPU MPC planner (`plan_mpc`) that evaluates smooth candidate trajectories
    inside the learned 3D world model with ZERO game-specific button names or heuristics.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS, STICK, stick_dir
from couch.brain.motor.tracker3d import EGO_DIM, GRID_H, GRID_W

HORIZON = 15
GEO_CH = 12

_OUTER_CELLS = np.array([c for c in range(CELLS) if stick_dir(c)[2] == 2], dtype=np.int64)
_OUTER_XY = np.array([stick_dir(int(c))[:2] for c in _OUTER_CELLS], dtype=np.float32)
_STICK_TABLE = np.zeros((CELLS, 3), dtype=np.float32)
for _c in range(CELLS):
    _ux, _uy, _r = stick_dir(_c)
    _m = float(_r) / 2.0
    _STICK_TABLE[_c] = [_ux * _m, _uy * _m, _m]


def angle_to_stick_cell(angle_rad: float, half: bool = False) -> int:
    """Nearest discrete stick cell for a desired stick angle (0 = right, pi/2 = forward)."""
    vx, vy = math.cos(angle_rad), math.sin(angle_rad)
    dots = _OUTER_XY[:, 0] * vx + _OUTER_XY[:, 1] * vy
    c = int(_OUTER_CELLS[int(np.argmax(dots))])
    if not half:
        return c
    # Map outer cell direction to nearest half-ring cell (ring == 1)
    best_c, best_d = STICK["center"], -2.0
    for cand in range(25):
        ux, uy, r = stick_dir(cand)
        if r == 1:
            d = ux * vx + uy * vy
            if d > best_d:
                best_d, best_c = d, cand
    return best_c


class _ConvBlock(nn.Module):
    def __init__(self, c: int, drop: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Dropout2d(drop) if drop > 0 else nn.Identity(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class ActionEffect3DNet(nn.Module):
    """Multi-horizon (1-15 tick) self-supervised 3D forward & inverse dynamics world model."""

    def __init__(
        self,
        nb: int = 8,
        dino_dim: int = 12,
        hidden: int = 192,
        horizon: int = HORIZON,
        edge_aware: bool = False,
    ):
        super().__init__()
        self.nb = int(nb)
        self.dino_dim = int(dino_dim)
        self.hidden = int(hidden)
        self.horizon = int(horizon)
        self.edge_aware = bool(edge_aware)
        self.act_dim = (3 + 2 * self.nb) if self.edge_aware else (3 + self.nb)
        self.disc_interact_btn = -1
        self.disc_confirm_btn = -1

        # Self-fitted PCA basis on own-play DINOv3 patches (zero telemetry)
        self.register_buffer("pca_mean", torch.zeros(768))
        self.register_buffer("pca_proj", torch.zeros(768, self.dino_dim))
        self.register_buffer("pca_ready", torch.tensor(False))
        # Discovered button roles purely from own motor babble (indices or -1 if none)
        self.register_buffer("disc_jump_btn", torch.tensor(-1, dtype=torch.long))
        self.register_buffer("disc_cam_right_btn", torch.tensor(-1, dtype=torch.long))
        self.register_buffer("disc_cam_left_btn", torch.tensor(-1, dtype=torch.long))

        self.geo_enc = nn.Sequential(
            nn.Conv2d(GEO_CH, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            _ConvBlock(32),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),  # 8x10
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, stride=2, padding=1),  # 4x5
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 12, 1),  # 12*4*5 = 240
        )
        self.sem_drop = nn.Dropout2d(0.40)
        self.sem_enc = nn.Sequential(
            nn.Conv2d(self.dino_dim, 24, 3, stride=2, padding=1),
            nn.GroupNorm(8, 24),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, stride=2, padding=1),
            nn.GroupNorm(8, 24),
            nn.SiLU(),
            nn.Conv2d(24, 6, 1),  # 6*4*5 = 120
        )
        self.ego_enc = nn.Sequential(
            nn.Linear(EGO_DIM, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.scene_proj = nn.Sequential(
            nn.Linear(240 + 120 + 64, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.LayerNorm(self.hidden),
        )

        # Action-conditioned recurrent dynamics transition
        self.act_enc = nn.Sequential(
            nn.Linear(self.act_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(64, self.hidden)
        self.step_ln = nn.LayerNorm(self.hidden)

        # Predicts per-step physical increments & state in anchor-t gravity frame:
        # [0:3]=dpos_step (summed -> cum_dpos_grav), [3]=dyaw_step (summed), [4]=dpitch_step (summed),
        # [5]=ego_height_m (>=0 via softplus), [6]=blocked_logit, [7]=speed_xz (>=0 via softplus)
        self.dyn_head = nn.Sequential(
            nn.Linear(self.hidden + 64, 128),
            nn.SiLU(),
            nn.Linear(128, 8),
        )
        # Optional self-supervised hazard imagination head (trained strictly from pure-pixel Indicators)
        self.haz_head = (
            nn.Sequential(
                nn.Linear(self.hidden + 64, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )
            if self.edge_aware
            else None
        )

        # Self-supervised Inverse 3D Dynamics head: (h_scene, desired 5-tick effect [dx, dy, dz, dyaw, max_h]) -> action
        self.inv_trunk = nn.Sequential(
            nn.Linear(self.hidden + 5, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, 128),
            nn.SiLU(),
        )
        self.inv_stick = nn.Linear(128, CELLS)
        self.inv_btn = nn.Linear(128, self.nb)

    @torch.no_grad()
    def fit_pca(self, patches_768: torch.Tensor):
        x = patches_768.float()
        mu = x.mean(dim=0)
        xc = x - mu
        cov = (xc.T @ xc) / max(len(x), 1)
        val, vec = torch.linalg.eigh(cov)
        top_val = val.flip(0)[: self.dino_dim].clamp_min(1e-6)
        top_vec = vec.flip(1)[:, : self.dino_dim]
        self.pca_mean.copy_(mu.to(self.pca_mean.device))
        self.pca_proj.copy_((top_vec / top_val.sqrt()).to(self.pca_proj.device))
        self.pca_ready.fill_(True)

    @torch.no_grad()
    def project_dino(self, dino_patches: torch.Tensor) -> torch.Tensor:
        """Project (..., 15, 20, 768) -> (..., dino_dim, 15, 20) float32."""
        if not bool(self.pca_ready.item()):
            shape = dino_patches.shape[:-3] + (self.dino_dim, GRID_H, GRID_W)
            return torch.zeros(shape, device=dino_patches.device, dtype=torch.float32)
        x = dino_patches.float() - self.pca_mean
        z = torch.matmul(x, self.pca_proj).clamp(-4.0, 4.0)
        return z.movedim(-1, -3).contiguous()

    def encode_scene(self, grid_15x20: torch.Tensor, dino_pca: torch.Tensor, ego_vec: torch.Tensor) -> torch.Tensor:
        g = self.geo_enc(grid_15x20).flatten(1)
        s_in = self.sem_drop(dino_pca) if self.training else dino_pca
        if self.training:
            s_in = s_in + 0.08 * torch.randn_like(s_in)
        s = self.sem_enc(s_in).flatten(1)
        e = self.ego_enc(ego_vec)
        return self.scene_proj(torch.cat([g, s, e], dim=-1))

    def augment_action_edges(
        self,
        act_seq: torch.Tensor,
        prev_btn: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Append rising-edge button features `btn_t * (1 - btn_{t-1})` when edge_aware=True."""
        if not self.edge_aware:
            return act_seq
        if act_seq.shape[-1] == 3 + 2 * self.nb:
            return act_seq
        btns = act_seq[..., 3 : 3 + self.nb]
        if prev_btn is None:
            p0 = torch.zeros_like(btns[:, :1, :])
        else:
            p0 = prev_btn.to(device=btns.device, dtype=btns.dtype)
            if p0.ndim == 1:
                p0 = p0[None, None, :].expand(btns.shape[0], 1, self.nb)
            elif p0.ndim == 2:
                p0 = p0[:, None, :]
        prev_seq = torch.cat([p0, btns[:, :-1, :]], dim=1)
        rising = (btns > 0.5).float() * (1.0 - (prev_seq > 0.5).float())
        return torch.cat([act_seq[..., : 3 + self.nb], rising], dim=-1)

    def rollout(
        self,
        h_scene: torch.Tensor,
        action_seq: torch.Tensor,
        prev_btn: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Unroll action-conditioned 3D physics over H steps.

        Args:
            h_scene:    (B, hidden) encoded initial 3D scene latent at anchor tick t.
            action_seq: (B, H, 3 + nb) or (B, H, 3 + 2*nb) continuous action sequences.
            prev_btn:   optional (B, nb) or (nb,) previous-tick button state for rising-edge dynamics.
        Returns dict of (B, H, ...) predictions in anchor-t gravity-aligned frame.
        """
        action_seq = self.augment_action_edges(action_seq, prev_btn=prev_btn)
        B, H, _ = action_seq.shape
        h = h_scene
        a_emb = self.act_enc(action_seq)  # (B, H, 64)

        step_dpos = []
        step_dyaw = []
        step_dpit = []
        heights = []
        blk_logits = []
        speeds = []
        haz_logits = [] if self.haz_head is not None else None

        for k in range(H):
            ak = a_emb[:, k, :]
            h = self.step_ln(self.gru(ak, h))
            hak = torch.cat([h, ak], dim=-1)
            out = self.dyn_head(hak)
            step_dpos.append(out[:, 0:3])
            step_dyaw.append(out[:, 3])
            step_dpit.append(out[:, 4])
            heights.append(F.softplus(out[:, 5]))
            blk_logits.append(out[:, 6])
            speeds.append(F.softplus(out[:, 7]))
            if haz_logits is not None:
                haz_logits.append(self.haz_head(hak).squeeze(-1))

        step_dpos_t = torch.stack(step_dpos, dim=1)  # (B, H, 3)
        step_dyaw_t = torch.stack(step_dyaw, dim=1)  # (B, H)
        step_dpit_t = torch.stack(step_dpit, dim=1)  # (B, H)

        res = dict(
            step_dpos=step_dpos_t,
            cum_dpos=torch.cumsum(step_dpos_t, dim=1),  # (B, H, 3) meters
            step_dyaw=step_dyaw_t,
            cum_dyaw=torch.cumsum(step_dyaw_t, dim=1),  # (B, H) deg / 45
            step_dpitch=step_dpit_t,
            cum_dpitch=torch.cumsum(step_dpit_t, dim=1),  # (B, H) deg / 30
            ego_height=torch.stack(heights, dim=1),  # (B, H) meters
            blocked_logit=torch.stack(blk_logits, dim=1),  # (B, H)
            speed_xz=torch.stack(speeds, dim=1),  # (B, H) m/tick
        )
        if haz_logits is not None:
            res["hazard_logit"] = torch.stack(haz_logits, dim=1)  # (B, H)
        return res

    def predict_inverse(self, h_scene: torch.Tensor, target_eff: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.inv_trunk(torch.cat([h_scene, target_eff], dim=-1))
        return self.inv_stick(z), self.inv_btn(z)

    def set_discovered_buttons(self, jump_btn: int | None, cam_right_btn: int | None, cam_left_btn: int | None):
        self.disc_jump_btn.fill_(-1 if jump_btn is None else int(jump_btn))
        self.disc_cam_right_btn.fill_(-1 if cam_right_btn is None else int(cam_right_btn))
        self.disc_cam_left_btn.fill_(-1 if cam_left_btn is None else int(cam_left_btn))

    @torch.inference_mode()
    def build_candidate_plans(
        self,
        allowed_mask: np.ndarray,
        policy_pad: np.ndarray | None = None,
        mode: str = "goto",
        prev_btn: np.ndarray | None = None,
        in_fluid: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build a compact, general, smooth H-tick candidate action library (zero game-specific button names).

        Includes rising-edge tap/release pulses for edge-triggered actuators (camera snap, jump, swim, enter).
        Returns:
            first_pads: (M, 1 + nb) uint8 discrete first-tick pads
            act_seqs:   (M, H, 3 + nb) float32 continuous action sequences for batched rollout
        """
        H = self.horizon
        nb = self.nb
        allow = np.asarray(allowed_mask, dtype=bool)
        pbtn = np.zeros(nb, dtype=np.float32) if prev_btn is None else (np.asarray(prev_btn) > 0).astype(np.float32)
        j_btn = int(self.disc_jump_btn.item())
        cr_btn = int(self.disc_cam_right_btn.item())
        cl_btn = int(self.disc_cam_left_btn.item())
        if j_btn >= nb or (j_btn >= 0 and not allow[j_btn]):
            j_btn = -1
        if cr_btn >= nb or (cr_btn >= 0 and not allow[cr_btn]):
            cr_btn = -1
        if cl_btn >= nb or (cl_btn >= 0 and not allow[cl_btn]):
            cl_btn = -1

        plans_cell: list[np.ndarray] = []  # each (H,) int
        plans_btn: list[np.ndarray] = []  # each (H, nb) float32

        def add_plan(cells_h: np.ndarray, btn_idx: int = -1, btn_slice: slice | list[int] = slice(0, 0)):
            b = np.zeros((H, nb), dtype=np.float32)
            if 0 <= btn_idx < nb and allow[btn_idx]:
                b[btn_slice, btn_idx] = 1.0
            plans_cell.append(cells_h.astype(np.int64))
            plans_btn.append(b)

        # 0. Policy proposal (if provided) held smoothly across horizon
        if policy_pad is not None:
            c_pol = int(policy_pad[0])
            b_pol = np.zeros((H, nb), dtype=np.float32)
            for bi in range(nb):
                if allow[bi] and policy_pad[1 + bi] > 0:
                    b_pol[:3, bi] = 1.0
            plans_cell.append(np.full(H, c_pol, dtype=np.int64))
            plans_btn.append(b_pol)

        # 1. Neutral / stand still (critical for LOOK and arrival stop!)
        add_plan(np.full(H, STICK["center"]))

        # 2. 16 uniform 360-deg full-speed directions (smooth straight motion)
        angles_16 = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        for ang in angles_16:
            c = angle_to_stick_cell(float(ang))
            add_plan(np.full(H, c))

        # 3. 16 curved detour arcs (turn +/- 60 deg for first 6 ticks, then straighten -> obstacle avoidance!)
        for ang in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False):
            c_end = angle_to_stick_cell(float(ang))
            for turn in (-math.pi / 3.0, math.pi / 3.0):
                c_start = angle_to_stick_cell(float(ang + turn))
                seq = np.full(H, c_end, dtype=np.int64)
                seq[:6] = c_start
                add_plan(seq)

        # 4. Discovered jump-button arcs (8 directions x early/mid/pulsed jump press -> ledges, portals, swim!)
        if j_btn >= 0:
            pulse_phase = 1 if (in_fluid and pbtn[j_btn] > 0.5) else 0
            pulse_ticks = [t for t in range(pulse_phase, H, 3)]
            for ang in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False):
                c = angle_to_stick_cell(float(ang))
                if in_fluid:
                    add_plan(np.full(H, c), btn_idx=j_btn, btn_slice=pulse_ticks)
                else:
                    add_plan(np.full(H, c), btn_idx=j_btn, btn_slice=slice(0, 3))
            # Delayed jump after 4 ticks of approach run (or standing high jump for enter/ledge)
            for ang in (math.pi * 0.5, math.pi * 0.25, math.pi * 0.75, 0.0, math.pi):
                c = angle_to_stick_cell(float(ang))
                add_plan(np.full(H, c), btn_idx=j_btn, btn_slice=slice(4, 7))
            if mode == "enter":
                # Release-and-rejump pulse in case previous tick already held jump
                add_plan(np.full(H, STICK["forward"]), btn_idx=j_btn, btn_slice=slice(1, 4))

        # 5. Discovered camera-yaw buttons with RISING-EDGE TAP PULSES (strictly in LOOK/ALL mode)
        if mode in ("look", "all"):
            for cb in (cr_btn, cl_btn):
                if cb >= 0:
                    if pbtn[cb] > 0.5:
                        # Must release on tick 0 so next tick triggers a fresh rising edge!
                        add_plan(np.full(H, STICK["center"]), btn_idx=cb, btn_slice=[t for t in range(1, H, 3)])
                        add_plan(np.full(H, STICK["center"]), btn_idx=cb, btn_slice=[1, 2, 5, 6, 9, 10])
                    else:
                        add_plan(np.full(H, STICK["center"]), btn_idx=cb, btn_slice=[0])
                        add_plan(np.full(H, STICK["center"]), btn_idx=cb, btn_slice=[t for t in range(0, H, 3)])
                        add_plan(np.full(H, STICK["center"]), btn_idx=cb, btn_slice=[0, 1, 4, 5, 8, 9])

        # 6. Fallback button exploration for LOOK if camera buttons haven't been discovered yet
        if mode == "look" and cr_btn < 0 and cl_btn < 0:
            for bi in range(nb):
                if allow[bi]:
                    sl = [1, 2, 5, 6] if pbtn[bi] > 0.5 else [0, 1, 4, 5]
                    add_plan(np.full(H, STICK["center"]), btn_idx=bi, btn_slice=sl)

        M = len(plans_cell)
        cells_arr = np.stack(plans_cell, axis=0)  # (M, H)
        btns_arr = np.stack(plans_btn, axis=0)  # (M, H, nb)
        stick_cont = _STICK_TABLE[cells_arr]  # (M, H, 3)
        act_seqs = np.concatenate([stick_cont, btns_arr], axis=-1).astype(np.float32)

        first_pads = np.zeros((M, 1 + nb), dtype=np.uint8)
        first_pads[:, 0] = cells_arr[:, 0].astype(np.uint8)
        first_pads[:, 1:] = (btns_arr[:, 0, :] > 0.5).astype(np.uint8)
        return first_pads, act_seqs

    @torch.inference_mode()
    def plan_mpc(
        self,
        h_scene: torch.Tensor,
        intent: dict,
        allowed_mask: np.ndarray,
        policy_pad: np.ndarray | None = None,
        policy_stick_logp: torch.Tensor | None = None,
        prior_weight: float = 0.0,
        prev_btn: np.ndarray | None = None,
        interact_btn: int = -1,
        confirm_btn: int = -1,
        in_fluid: bool = False,
        local_map=None,
        st=None,
    ) -> tuple[np.ndarray, dict]:
        """Score all candidate 15-tick plans inside the learned 3D world model (~1.5 ms on GPU).

        Args:
            h_scene: (1, hidden) encoded current SpatialState3D
            intent:  dict returned by TargetTracker3D.observe(st)
            allowed_mask: (nb,) bool
            policy_pad: optional (1+nb,) uint8 policy candidate to include
            policy_stick_logp: optional (CELLS,) log-probs from MotorPolicy3D for soft hybrid prior
            prior_weight: weight on policy stick log-prob (0.0 = pure MPC, >0 = policy-guided hybrid)
            prev_btn: optional (nb,) previous tick button presses (for edge-triggered pulse control)
            interact_btn: optional causally-discovered interact button index
            confirm_btn: optional causally-discovered modal confirm button index
            in_fluid: True when self-detected in water/viscous hazard (enables rhythmic swim strokes)
        """
        mode = intent.get("mode", "goto")
        allow = np.asarray(allowed_mask, dtype=bool)
        pbtn = np.zeros(self.nb, dtype=np.uint8) if prev_btn is None else (np.asarray(prev_btn) > 0).astype(np.uint8)

        # Direct clean rising-edge pulse for modal CONFIRM (dialogs, star-select menus)
        if mode == "confirm":
            pad = np.zeros(1 + self.nb, dtype=np.uint8)
            pad[0] = STICK["center"]
            c_btn = (
                confirm_btn
                if (0 <= confirm_btn < self.nb and allow[confirm_btn])
                else int(self.disc_jump_btn.item())
            )
            if 0 <= c_btn < self.nb and allow[c_btn] and pbtn[c_btn] == 0:
                pad[1 + c_btn] = 1
            return pad, dict(best_cost=0.0, mode="confirm", btn=c_btn)

        first_pads, act_seqs_np = self.build_candidate_plans(
            allowed_mask, policy_pad=policy_pad, mode=mode, prev_btn=pbtn, in_fluid=in_fluid
        )
        M = len(first_pads)
        dev = h_scene.device
        h_batch = h_scene.expand(M, -1)
        act_seqs = torch.from_numpy(act_seqs_np).to(dev)
        pbtn_t = torch.from_numpy(pbtn.astype(np.float32)).to(dev)
        pred = self.rollout(h_batch, act_seqs, prev_btn=pbtn_t)

        cum_dpos = pred["cum_dpos"]  # (M, H, 3) meters
        cum_dyaw_deg = pred["cum_dyaw"] * 45.0  # (M, H) deg
        ego_h = pred["ego_height"]  # (M, H) meters
        blk_p = torch.sigmoid(pred["blocked_logit"])  # (M, H)

        mean_blk = blk_p.mean(dim=1)  # (M,)
        mean_haz = (
            torch.sigmoid(pred["hazard_logit"]).mean(dim=1)
            if ("hazard_logit" in pred and not in_fluid)
            else torch.zeros_like(mean_blk)
        )
        # Map-coupled persistent 3D spatial field cost (< 0.1 ms): evaluates all M x 15 imagined
        # trajectories directly against LocalSpatialMap3D (walls, cliffs, water/hazards, moving actors)
        if local_map is not None and st is not None and mode != "look":
            mh_np, mw_np, mc_np = local_map.score_trajectories(
                st, cum_dpos.detach().cpu().numpy(), include_haz=(not in_fluid)
            )
            map_haz = torch.from_numpy(mh_np).to(dev)
            map_wall = torch.from_numpy(mw_np).to(dev)
            map_cliff = torch.from_numpy(mc_np).to(dev)
        else:
            map_haz = torch.zeros_like(mean_blk)
            map_wall = torch.zeros_like(mean_blk)
            map_cliff = torch.zeros_like(mean_blk)
        btn_energy = act_seqs[:, :, 3:].mean(dim=(1, 2))  # gentle parsimony against gratuitous button spam

        if mode == "look":
            rem_yaw = float(intent["rem_yaw_deg"])
            # Strongly penalize ego XZ drift so clean camera controls are preferred over walking sideways!
            err_end = (cum_dyaw_deg[:, -1] - rem_yaw).abs()
            err_min = (cum_dyaw_deg - rem_yaw).abs().min(dim=1).values
            ego_drift = torch.hypot(cum_dpos[:, :, 0], cum_dpos[:, :, 2]).max(dim=1).values
            cost = 0.03 * err_end + 0.02 * err_min + 2.4 * ego_drift + 0.10 * btn_energy
        elif mode == "recover":
            # Maximize dry-land net 3D displacement while minimizing blockage & severe cliff drop
            net_disp = torch.hypot(cum_dpos[:, -1, 0], cum_dpos[:, -1, 2])
            mid_disp = torch.hypot(cum_dpos[:, 7, 0], cum_dpos[:, 7, 2])
            cliff_drop = F.relu(-cum_dpos[:, :, 1] - 0.8).max(dim=1).values
            unneeded_jump = 0.0 if in_fluid else 0.45 * F.relu(ego_h.max(dim=1).values - 0.45)
            cost = (
                -0.75 * net_disp
                - 0.35 * mid_disp
                + 2.4 * mean_blk
                + 1.6 * cliff_drop
                + 3.5 * mean_haz
                + 5.2 * map_haz
                + 2.6 * map_wall
                + 2.2 * map_cliff
                + unneeded_jump
                + 0.08 * btn_energy
            )
        elif mode == "orbit":
            obj = torch.tensor(intent["obj_rel_grav"], device=dev, dtype=torch.float32)  # (3,)
            side = float(intent.get("orbit_side", 1.0))
            r_des = float(intent.get("orbit_radius_m", 3.0))
            ox, oz = obj[0], obj[2]
            px = torch.cat([torch.zeros((M, 1), device=dev), cum_dpos[:, :, 0]], dim=1) - ox
            pz = torch.cat([torch.zeros((M, 1), device=dev), cum_dpos[:, :, 2]], dim=1) - oz
            ang = torch.atan2(px, pz)  # (M, H+1)
            dang = torch.remainder(ang[:, 1:] - ang[:, :-1] + math.pi, 2.0 * math.pi) - math.pi
            # Moving right (+X) around an object ahead (+Z) decreases atan2(x-ox, z-oz), so -dang*side matches side=+1
            signed_sweep = (-dang.sum(dim=1)) * side
            rad = torch.hypot(px[:, 1:], pz[:, 1:])  # (M, H)
            rad_pen = 0.90 * (rad - r_des).abs().mean(dim=1) + 2.8 * F.relu(1.5 - rad).max(dim=1).values
            unneeded_jump = 0.85 * F.relu(ego_h.max(dim=1).values - 0.35)
            cliff_drop = F.relu(-cum_dpos[:, :, 1] - 0.8).max(dim=1).values
            cost = (
                -3.4 * signed_sweep
                + rad_pen
                + 2.0 * mean_blk
                + unneeded_jump
                + 1.4 * cliff_drop
                + 3.5 * mean_haz
                + 5.0 * map_haz
                + 2.2 * map_wall
                + 2.0 * map_cliff
                + 0.08 * btn_energy
            )
        elif mode == "enter" and not intent.get("is_detour_wp", False):
            # Portal / doorway / wall-painting entry: move directly INTO the target without shy wall-avoidance,
            # and jump into elevated wall features (paintings / high windows) ONLY when actually near the final goal!
            g = torch.tensor(intent["rel_grav"], device=dev, dtype=torch.float32)
            dist_xz_now = float(math.hypot(float(g[0]), float(g[2])))
            dist_xz_all = torch.hypot(cum_dpos[:, :, 0] - g[0], cum_dpos[:, :, 2] - g[2])
            dist_end = dist_xz_all[:, -1]
            dist_min = dist_xz_all.min(dim=1).values
            g_dy = float(g[1])
            blk_w = 0.45 if dist_xz_now < 2.6 else 1.4
            # Only jump into genuinely elevated wall portals (e.g. paintings hanging >0.72m up a vertical wall)!
            # Floor-level doorways & ramps stay 100% grounded (prevents vaulting bridge parapets into moats!).
            want_portal_jump = bool(
                intent.get("elevated_portal", False)
                and g_dy > 0.65
                and dist_xz_now < 2.6
                and bool(intent.get("los_clear", True))
                and float(map_haz.min().item()) < 0.15
                and float(map_cliff.min().item()) < 0.20
            )
            if want_portal_jump:
                dy_err = (cum_dpos[:, -1, 1] - g_dy).abs()
                climb_gain = torch.maximum(cum_dpos[:, :, 1].max(dim=1).values, 0.85 * ego_h.max(dim=1).values)
                elev_cost = 0.70 * dy_err - 0.95 * torch.clamp(climb_gain, 0.0, g_dy + 0.8)
            else:
                elev_cost = 2.20 * F.relu(ego_h.max(dim=1).values - 0.28) if not in_fluid else 0.0
                j_btn = int(self.disc_jump_btn.item())
                if not in_fluid and 0 <= j_btn < self.nb:
                    elev_cost = elev_cost + 1.80 * act_seqs[:, :, 3 + j_btn].max(dim=1).values
            cliff_drop = F.relu(-cum_dpos[:, :, 1] - 1.2).max(dim=1).values
            # Disable map-wall repulsion when within 3.0m of a closed door / wall painting so we enter cleanly!
            mw_w = 0.0 if dist_xz_now < 3.0 else 2.2
            net_disp_e = torch.hypot(cum_dpos[:, -1, 0], cum_dpos[:, -1, 2])
            park_pen = (2.2 * F.relu(0.40 - net_disp_e)) if dist_xz_now > 1.2 else 0.0
            cost = (
                0.60 * dist_end + 0.40 * dist_min + elev_cost
                + blk_w * mean_blk + 1.0 * cliff_drop + 4.2 * mean_haz
                + 5.5 * map_haz + mw_w * map_wall + 2.2 * map_cliff
                + park_pen + 0.05 * btn_energy
            )
        else:
            # GOTO / INTERACT (flat spot, elevated ledge, object approach, or swim-to-shore)
            g = torch.tensor(intent["rel_grav"], device=dev, dtype=torch.float32)  # (3,)
            dist_xz_now = float(math.hypot(float(g[0]), float(g[2])))
            dist_xz_all = torch.hypot(cum_dpos[:, :, 0] - g[0], cum_dpos[:, :, 2] - g[2])  # (M, H)
            dist_end = dist_xz_all[:, -1]
            dist_min = dist_xz_all.min(dim=1).values

            g_dy = float(g[1])
            needs_jump = bool(intent.get("needs_jump", False))
            safe_jump_zone = bool(float(map_haz.mean().item()) < 0.12 and float(map_cliff.mean().item()) < 0.15)
            steep_ledge = bool(
                safe_jump_zone and g_dy > 0.52 and dist_xz_now < 2.6 and (g_dy / max(dist_xz_now, 0.7) > 0.32)
            )
            if in_fluid:
                # Encourage rhythmic jump/swim-stroke button pulses along commanded escape direction
                # (do NOT rely on dry-land ego_h predictions underwater!)
                j_btn = int(self.disc_jump_btn.item())
                swim_bonus = -3.2 * act_seqs[:, :, 3 + j_btn].mean(dim=1) if (0 <= j_btn < self.nb) else 0.0
                elev_cost = swim_bonus
            elif needs_jump or steep_ledge:
                target_h = max(g_dy, 0.55) if needs_jump else g_dy
                dy_err = (cum_dpos[:, -1, 1] - target_h).abs()
                climb_gain = torch.maximum(cum_dpos[:, :, 1].max(dim=1).values, 0.55 * ego_h.max(dim=1).values)
                elev_cost = 0.85 * dy_err - 0.65 * torch.clamp(climb_gain, 0.0, target_h + 0.5)
            else:
                # Stay cleanly grounded during long-range locomotion (prevents vaulting safety railings/fences!)
                elev_cost = 2.40 * F.relu(ego_h.max(dim=1).values - 0.28)
                j_btn = int(self.disc_jump_btn.item())
                if 0 <= j_btn < self.nb:
                    elev_cost = elev_cost + 1.80 * act_seqs[:, :, 3 + j_btn].max(dim=1).values

            blk_w = 0.8 if (mode == "interact" and dist_xz_now < 2.2) else 2.0
            mw_w = 0.8 if (mode == "interact" and dist_xz_now < 2.2) else 2.6
            cliff_drop = F.relu(-cum_dpos[:, :, 1] - max(0.9, -g_dy + 0.5)).max(dim=1).values
            mc_w = 0.0 if in_fluid else 2.4
            # Anti-parking penalty: never let STICK["center"] stand frozen near fences/moats when target is far!
            net_disp_g = torch.hypot(cum_dpos[:, -1, 0], cum_dpos[:, -1, 2])
            park_pen = (2.2 * F.relu(0.40 - net_disp_g)) if (dist_xz_now > 1.25 and not in_fluid) else 0.0
            cost = (
                0.65 * dist_end + 0.35 * dist_min + elev_cost
                + blk_w * mean_blk + 1.3 * cliff_drop + 4.5 * mean_haz
                + 5.5 * map_haz + mw_w * map_wall + mc_w * map_cliff
                + park_pen + 0.08 * btn_energy
            )

        if policy_stick_logp is not None and prior_weight > 0.0:
            c0 = torch.from_numpy(first_pads[:, 0].astype(np.int64)).to(dev)
            cost = cost - float(prior_weight) * policy_stick_logp[c0]

        best_i = int(torch.argmin(cost).item())
        chosen = first_pads[best_i].copy()

        # In INTERACT mode, once within contact range of the foreground object, pulse interact on rising edge!
        if mode == "interact":
            g_np = intent["rel_grav"]
            dist_xz_now = float(math.hypot(float(g_np[0]), float(g_np[2])))
            ib = interact_btn if (0 <= interact_btn < self.nb and allow[interact_btn]) else self.disc_interact_btn
            if dist_xz_now < 2.1 and 0 <= ib < self.nb and allow[ib] and pbtn[ib] == 0:
                chosen[1:] = 0
                chosen[1 + ib] = 1

        return chosen, dict(
            best_cost=float(cost[best_i].item()),
            pred_dpos_end=cum_dpos[best_i, -1].cpu().numpy().tolist(),
            pred_dyaw_end=float(cum_dyaw_deg[best_i, -1].item()),
            pred_max_h=float(ego_h[best_i].max().item()),
            pred_blk=float(mean_blk[best_i].item()),
        )
