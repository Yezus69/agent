"""Unified Real-Time 10 Hz Gate 1 Embodied Motor Controller (H1/H5/H6/H7 strict).

Wires together:
  - Gate 0 SpatialEye3D (metric 3D geometry, 6-DoF pose, DINOv3 patches, avatar separation)
  - TargetTracker3D (3D world anchoring + visual-3D drift correction across goto/look/orbit/recover)
  - MotorPolicy3D (fast 10 Hz hindsight-trained visuomotor policy)
  - ActionEffect3DNet (self-supervised 15-tick 3D forward dynamics + optional ~2 ms GPU MPC reranker)

Supports three clean evaluation modes from the exact same frozen checkpoint:
  - planner_mode="policy": pure neural 10 Hz policy (zero test-time planning)
  - planner_mode="mpc"   : pure 15-tick shooting over learned ActionEffect3DNet
  - planner_mode="hybrid": MotorPolicy3D proposal + soft-prior ~2 ms ActionEffect3DNet MPC reranking
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.base import STICK
from couch.brain.local_map3d import LocalSpatialMap3D, TraversabilityNet3D, load_traversability_net
from couch.brain.motor.body_schema import stick_vec
from couch.brain.motor.dynamics import ActionEffect3DNet
from couch.brain.motor.policy import MotorPolicy3D
from couch.brain.motor.tracker3d import TargetTracker3D, extract_ego_vec
from couch.brain.spatial3d import SpatialEye3D, SpatialState3D


def save_gate1_checkpoint(
    path: str | Path,
    dynamics: ActionEffect3DNet,
    policy: MotorPolicy3D,
    buttons: tuple[str, ...],
    meta: dict | None = None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        version="gate1_v2" if dynamics.edge_aware else "gate1_v1",
        edge_aware=bool(dynamics.edge_aware),
        buttons=list(buttons),
        dino_dim=int(policy.dino_dim),
        dyn_hidden=int(dynamics.hidden),
        pol_hidden=int(policy.hidden),
        horizon=int(dynamics.horizon),
        dynamics=dynamics.state_dict(),
        policy=policy.state_dict(),
        meta=meta or {},
    )
    torch.save(payload, path)


def load_gate1_checkpoint(
    path: str | Path,
    device: str | torch.device = "cuda:0",
) -> tuple[ActionEffect3DNet, MotorPolicy3D, dict]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    nb = len(ckpt["buttons"])
    dyn = ActionEffect3DNet(
        nb=nb,
        dino_dim=int(ckpt.get("dino_dim", 12)),
        hidden=int(ckpt.get("dyn_hidden", 192)),
        horizon=int(ckpt.get("horizon", 15)),
        edge_aware=bool(ckpt.get("edge_aware", False)),
    ).to(device)
    pol = MotorPolicy3D(
        nb=nb,
        dino_dim=int(ckpt.get("dino_dim", 12)),
        hidden=int(ckpt.get("pol_hidden", 256)),
    ).to(device)
    dyn.load_state_dict(ckpt["dynamics"], strict=True)
    pol.load_state_dict(ckpt["policy"], strict=True)
    dyn.eval()
    pol.eval()
    return dyn, pol, ckpt


class Gate1MotorArm:
    """Standard exam/gate real-time arm interface for Gate 1 Subproblem A."""

    def __init__(
        self,
        ckpt: str | None = None,
        buttons: tuple[str, ...] = (),
        allowed: np.ndarray | None = None,
        device: str = "cuda:0",
        seed: int = 0,
        profile: str = "rt",
        planner_mode: str = "hybrid",
        prior_weight: float = 0.25,
        btn_thr: float = 0.48,
        eye: SpatialEye3D | None = None,
        use_local_map: bool = False,
        trav_ckpt: str | None = None,
        enable_cam_align: bool = False,
    ):
        self.buttons = tuple(buttons)
        self.nb = len(self.buttons)
        self.allowed = np.ones(self.nb, dtype=bool) if allowed is None else np.asarray(allowed, dtype=bool)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.profile = str(profile)
        self.planner_mode = str(planner_mode)
        self.prior_weight = float(prior_weight)
        self.btn_thr = float(btn_thr)
        self.use_local_map = bool(use_local_map)
        self.enable_cam_align = bool(enable_cam_align)
        self.rng = np.random.default_rng(self.seed + 313)

        # Shared SpatialEye3D backbones (1 instance of GPU weights; per-body temporal state swapped cleanly)
        self._owns_eye = eye is None
        self.eye = SpatialEye3D(profile=self.profile, device=self.device) if eye is None else eye

        if ckpt is not None and Path(ckpt).is_file():
            self.dynamics, self.policy, self.ckpt_meta = load_gate1_checkpoint(ckpt, device=self.device)
            if list(self.ckpt_meta["buttons"]) != list(self.buttons):
                # Map checkpoint buttons by index if caller passed superset/subset, else require matching length
                if len(self.ckpt_meta["buttons"]) != self.nb:
                    raise ValueError(
                        f"Button count mismatch: ckpt={len(self.ckpt_meta['buttons'])} vs arm={self.nb}"
                    )
            # Optional sensorimotor-discovered avatar prototype lock
            av_p = self.ckpt_meta.get("meta", {}).get("avatar_dino")
            bg_p = self.ckpt_meta.get("meta", {}).get("bg_dino")
            self._init_avatar_proto = (
                (np.asarray(av_p, dtype=np.float32), np.asarray(bg_p, dtype=np.float32))
                if (av_p is not None and bg_p is not None)
                else None
            )
        else:
            self.dynamics = ActionEffect3DNet(nb=self.nb).to(self.device).eval()
            self.policy = MotorPolicy3D(nb=self.nb).to(self.device).eval()
            self.ckpt_meta = {}
            self._init_avatar_proto = None

        self.trav_net: TraversabilityNet3D | None = None
        if self.use_local_map:
            if trav_ckpt is None:
                for rel_p in (
                    "runs/lab/G5-evoi/20261213/traversability_v5/traversability_net.pt",
                    "runs/lab/G2-nav/20261213/traversability_v4/traversability_net.pt",
                    "runs/lab/G2-nav/20261213/traversability_v3/traversability_net.pt",
                ):
                    cand_t = Path(__file__).resolve().parents[3] / rel_p
                    if cand_t.is_file():
                        trav_ckpt = str(cand_t)
                        break
            if trav_ckpt is not None and Path(trav_ckpt).is_file():
                self.trav_net, _ = load_traversability_net(trav_ckpt, device=self.device)

        self.n = 1
        self._body_eye_states: list[dict] = []
        self._trackers: list[TargetTracker3D] = []
        self._local_maps: list[LocalSpatialMap3D | None] = []
        self._cam_align_cd: list[int] = []
        self._h: torch.Tensor | None = None
        self._prev_pad: np.ndarray | None = None
        self._last_states: list[SpatialState3D | None] = []
        self._last_intents: list[dict | None] = []
        self._last_plan_info: list[dict | None] = []
        self.reset(1)

    def _snapshot_eye(self) -> dict:
        keys = (
            "_da3_buf", "_t", "_metric_scale", "_g_up_cam", "_cam_R_world", "_cam_pos_world",
            "_ego_pos_world", "_ego_pos_hist", "_prev_av", "_prev_av_t", "_prev_K_moge", "_prev_R_level",
            "_prev_cam_attached", "_cam_lock_streak", "_prev_ego_vel_grav", "_missed_av_ticks",
            "_speed_ema", "_jump_h_int", "_prev_dy_ray", "_was_fade", "_prev_cls_u",
            "_body_h_m", "_body_w_px", "_grounded_z_ema", "_avatar_dino", "_bg_dino",
        )
        return {k: getattr(self.eye, k) for k in keys}

    def _restore_eye(self, snap: dict):
        for k, v in snap.items():
            setattr(self.eye, k, v)

    def _reset_body(self, i: int):
        self.eye.reset()
        if self._init_avatar_proto is not None:
            self.eye.set_avatar_prototype(*self._init_avatar_proto)
        self._body_eye_states[i] = self._snapshot_eye()
        self._trackers[i].reset()
        if self._local_maps and self._local_maps[i] is not None:
            self._local_maps[i].reset()
        if self._cam_align_cd:
            self._cam_align_cd[i] = 0
        self._prev_pad[i] = 0
        self._prev_pad[i, 0] = STICK["center"]
        if self._h is not None:
            self._h[:, i, :].zero_()
        self._last_states[i] = None
        self._last_intents[i] = None
        self._last_plan_info[i] = None

    def reset(self, n: int):
        self.n = int(n)
        self._body_eye_states = [None] * self.n
        self._trackers = [TargetTracker3D() for _ in range(self.n)]
        self._local_maps = [LocalSpatialMap3D() if self.use_local_map else None for _ in range(self.n)]
        self._cam_align_cd = [0] * self.n
        self._h = torch.zeros((1, self.n, self.policy.hidden), device=self.device, dtype=torch.float32)
        self._prev_pad = np.zeros((self.n, 1 + self.nb), dtype=np.uint8)
        self._prev_pad[:, 0] = STICK["center"]
        self._last_states = [None] * self.n
        self._last_intents = [None] * self.n
        self._last_plan_info = [None] * self.n
        for i in range(self.n):
            self._reset_body(i)

    @torch.inference_mode()
    def warm(self, frames: np.ndarray):
        """Warm up GPU kernels (SpatialEye3D + MotorPolicy3D + ActionEffect3DNet) before real-time clock starts."""
        frames = np.asarray(frames)
        if frames.ndim == 3:
            frames = frames[None]
        for i in range(min(self.n, len(frames))):
            self._restore_eye(self._body_eye_states[i])
            st = self.eye.step(frames[i], time_gpu=False)
            self._body_eye_states[i] = self._snapshot_eye()
            self._last_states[i] = st
        if not getattr(self, "_models_warmed", False) and self._last_states[0] is not None:
            st0 = self._last_states[0]
            g_t = torch.from_numpy(st0.grid_15x20[None]).to(self.device)
            c_t = torch.zeros((1, 6, 15, 20), device=self.device)
            d_pol = (
                self.policy.project_dino(torch.from_numpy(st0.dino_patches[None]).to(self.device))
                if st0.dino_patches is not None
                else torch.zeros((1, self.policy.dino_dim, 15, 20), device=self.device)
            )
            d_dyn = (
                self.dynamics.project_dino(torch.from_numpy(st0.dino_patches[None]).to(self.device))
                if st0.dino_patches is not None
                else torch.zeros((1, self.dynamics.dino_dim, 15, 20), device=self.device)
            )
            e_t = torch.from_numpy(extract_ego_vec(st0)[None]).to(self.device)
            p_t = torch.zeros((1, self.policy.prop_dim), device=self.device)
            self.policy(g_t, c_t, d_pol, p_t, h=torch.zeros((1, 1, self.policy.hidden), device=self.device))
            hs = self.dynamics.encode_scene(g_t, d_dyn, e_t)
            a0 = torch.zeros((1, self.dynamics.horizon, self.dynamics.act_dim), device=self.device)
            self.dynamics.rollout(hs, a0)
            if self.trav_net is not None:
                self.trav_net.predict_probs(st0, self.device)
            self._models_warmed = True
        torch.cuda.synchronize(self.device)

    def set_intent(
        self,
        mode: str,
        uv: np.ndarray | None = None,
        rel_3d: np.ndarray | None = None,
        param: np.ndarray | float | None = None,
        mask: np.ndarray | None = None,
        target_world: np.ndarray | None = None,
        target_feat: np.ndarray | None = None,
        elevated_portal: bool = False,
    ):
        m = np.ones(self.n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        for i in np.flatnonzero(m):
            uv_i = None if uv is None else (uv[i] if np.asarray(uv).ndim == 2 else uv)
            r3_i = None if rel_3d is None else (rel_3d[i] if np.asarray(rel_3d).ndim == 2 else rel_3d)
            par_i = 0.0 if param is None else (float(param[i]) if np.ndim(param) > 0 else float(param))
            tw_i = (
                None
                if target_world is None
                else (target_world[i] if np.asarray(target_world).ndim == 2 else target_world)
            )
            tf_i = (
                None
                if target_feat is None
                else (target_feat[i] if np.asarray(target_feat).ndim == 2 else target_feat)
            )
            self._trackers[i].set_intent(
                mode,
                uv=uv_i,
                rel_3d=r3_i,
                param=par_i,
                st=self._last_states[i],
                target_world=tw_i,
                target_feat=tf_i,
                elevated_portal=elevated_portal,
            )
            self._h[:, i, :].zero_()

    def observe(self, executed_pad: np.ndarray):
        arr = np.asarray(executed_pad, dtype=np.uint8)
        if arr.ndim == 1:
            arr = arr[None]
        self._prev_pad[: len(arr)] = arr[: self.n]

    @torch.inference_mode()
    def act_on_state(
        self,
        i: int,
        st: SpatialState3D,
        interact_btn: int = -1,
        confirm_btn: int = -1,
        in_fluid: bool = False,
        local_map: LocalSpatialMap3D | None = None,
        enable_cam_align: bool | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Compute 10 Hz motor pad for body i given an already-computed SpatialState3D (zero duplicate vision!)."""
        self._last_states[i] = st
        lmap = local_map if local_map is not None else (self._local_maps[i] if self._local_maps else None)
        if local_map is None and lmap is not None:
            p_haz, p_blk = self.trav_net.predict_probs(st, self.device) if self.trav_net is not None else (None, None)
            lmap.update(st, trav_haz_15x20=p_haz, trav_blk_15x20=p_blk, prev_pad=self._prev_pad[i])
        intent = self._trackers[i].observe(st, local_map=None if in_fluid else lmap)
        intent["mode"] = self._trackers[i].mode
        self._last_intents[i] = intent

        pad = np.zeros(1 + self.nb, dtype=np.uint8)
        pad[0] = STICK["center"]
        if st.is_fade:
            self._last_plan_info[i] = dict(mode="fade")
            return pad, intent

        ego_v = extract_ego_vec(st)
        prev_s = stick_vec(int(self._prev_pad[i, 0]))
        prev_b = (self._prev_pad[i, 1:] > 0).astype(np.float32)
        prop_v = np.concatenate([ego_v, intent["goal_vec"], prev_s, prev_b], axis=0)

        grid_t = torch.from_numpy(st.grid_15x20[None]).to(self.device)
        canvas_t = torch.from_numpy(intent["canvas"][None]).to(self.device)
        prop_t = torch.from_numpy(prop_v[None]).to(self.device)
        ego_t = torch.from_numpy(ego_v[None]).to(self.device)

        if st.dino_patches is not None:
            dp_t = torch.from_numpy(st.dino_patches[None]).to(self.device)
            dino_pol = self.policy.project_dino(dp_t)
            dino_dyn = self.dynamics.project_dino(dp_t)
        else:
            dino_pol = torch.zeros((1, self.policy.dino_dim, 15, 20), device=self.device)
            dino_dyn = torch.zeros((1, self.dynamics.dino_dim, 15, 20), device=self.device)

        h_i = self._h[:, i : i + 1, :].contiguous()
        pol_out = self.policy(grid_t, canvas_t, dino_pol, prop_t, h=h_i)
        self._h[:, i : i + 1, :] = pol_out["h"]

        stick_logits = pol_out["stick_logits"][0]
        stick_logp = F.log_softmax(stick_logits, dim=-1)
        btn_probs = torch.sigmoid(pol_out["btn_logits"][0]).cpu().numpy()

        pol_pad = np.zeros(1 + self.nb, dtype=np.uint8)
        pol_pad[0] = int(torch.argmax(stick_logits).item())
        pol_pad[1:] = ((btn_probs >= self.btn_thr) & self.allowed).astype(np.uint8)

        if self.planner_mode == "policy" and intent["mode"] not in ("confirm", "interact", "enter") and not in_fluid:
            chosen = pol_pad
            self._last_plan_info[i] = dict(mode="policy")
        else:
            h_scene = self.dynamics.encode_scene(grid_t, dino_dyn, ego_t)
            if self.planner_mode == "mpc":
                chosen, pinfo = self.dynamics.plan_mpc(
                    h_scene,
                    intent,
                    self.allowed,
                    policy_pad=None,
                    policy_stick_logp=None,
                    prior_weight=0.0,
                    prev_btn=self._prev_pad[i, 1:],
                    interact_btn=interact_btn,
                    confirm_btn=confirm_btn,
                    in_fluid=in_fluid,
                    local_map=lmap,
                    st=st,
                )
            else:
                chosen, pinfo = self.dynamics.plan_mpc(
                    h_scene,
                    intent,
                    self.allowed,
                    policy_pad=pol_pad,
                    policy_stick_logp=stick_logp,
                    prior_weight=self.prior_weight,
                    prev_btn=self._prev_pad[i, 1:],
                    interact_btn=interact_btn,
                    confirm_btn=confirm_btn,
                    in_fluid=in_fluid,
                    local_map=lmap,
                    st=st,
                )
            self._last_plan_info[i] = pinfo

        # Gate 3 Active Camera Alignment: when navigating around a corner or toward an off-FOV geodesic
        # sub-waypoint (|bearing| > 68 deg), gently pulse discovered camera yaw button on rising edge!
        do_cam_align = self.enable_cam_align if enable_cam_align is None else bool(enable_cam_align)
        if self._cam_align_cd[i] > 0:
            self._cam_align_cd[i] -= 1
        if (
            do_cam_align
            and not in_fluid
            and intent["mode"] in ("goto", "enter", "interact")
            and st.ego_airborne_prob < 0.35
            and self._cam_align_cd[i] <= 0
        ):
            turn_deg = float(intent.get("turn_angle_deg", 0.0))
            d_xz = math.hypot(float(intent["rel_grav"][0]), float(intent["rel_grav"][2]))
            if d_xz > 2.6 and (not intent.get("in_view", True)) and abs(turn_deg) > 80.0:
                cr = int(self.dynamics.disc_cam_right_btn.item())
                cl = int(self.dynamics.disc_cam_left_btn.item())
                cb = cr if turn_deg > 0 else cl
                if 0 <= cb < self.nb and self.allowed[cb] and self._prev_pad[i, 1 + cb] == 0:
                    chosen[1 + cb] = 1
                    self._cam_align_cd[i] = 5

        chosen[1:] = (chosen[1:] & self.allowed.astype(np.uint8))
        self._prev_pad[i] = chosen
        return chosen, intent

    @torch.inference_mode()
    def act(self, frames: np.ndarray, first: np.ndarray | None = None) -> np.ndarray:
        frames = np.asarray(frames)
        if frames.ndim == 3:
            frames = frames[None]
        first_m = np.zeros(self.n, dtype=bool) if first is None else np.asarray(first, dtype=bool)

        pads = np.zeros((self.n, 1 + self.nb), dtype=np.uint8)
        pads[:, 0] = STICK["center"]

        for i in range(self.n):
            if first_m[i]:
                self._reset_body(i)
            self._restore_eye(self._body_eye_states[i])
            st = self.eye.step(frames[i], time_gpu=False)
            self._body_eye_states[i] = self._snapshot_eye()
            chosen, _ = self.act_on_state(i, st)
            pads[i] = chosen

        return pads

    def close(self):
        if self._owns_eye and self.eye is not None:
            del self.eye
            self.eye = None
            torch.cuda.empty_cache()


class Gate1PolicyArm(Gate1MotorArm):
    def __init__(self, **kw):
        kw.setdefault("planner_mode", "policy")
        super().__init__(**kw)


class Gate1MpcArm(Gate1MotorArm):
    def __init__(self, **kw):
        kw.setdefault("planner_mode", "mpc")
        super().__init__(**kw)


class Gate1HybridArm(Gate1MotorArm):
    def __init__(self, **kw):
        kw.setdefault("planner_mode", "hybrid")
        super().__init__(**kw)


class Gate2NavArm(Gate1MotorArm):
    """Gate 2 + Gate 3 Embodied Arm: persistent LocalSpatialMap3D geodesic routing + active camera alignment."""

    def __init__(self, **kw):
        kw.setdefault("planner_mode", "hybrid")
        kw.setdefault("use_local_map", True)
        kw.setdefault("enable_cam_align", True)
        super().__init__(**kw)
