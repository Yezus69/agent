"""Self-Supervised Sensorimotor Body Schema & Control Effect Discovery (H1/H2/H6 strict).

Solves two fundamental cold-start problems in any unknown 3D game or robot from pure own play
(zero telemetry, zero button names, zero visual appearance priors):
  1. Sensorimotor Avatar Discovery: tracks all compact 3D foreground objects across time and
     identifies the avatar as the foreground 3D body whose gravity-aligned world displacement
     exhibits causal contingency with own controller stick inputs — separating the true avatar
     from static landmarks (trees/signs/pillars), independent moving NPCs/objects, and true
     1st-person embodiments (where ego motion equals camera motion).
  2. Control Effect Calibration: discovers the 3D physical effects of stick axes and every
     controller button (jump height, signed camera yaw/pitch, 1st-person camera lock, speed
     boost/crouch) strictly from action-conditioned statistics on own babbling trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.base import CELLS, stick_dir
from couch.brain.spatial3d import SpatialState3D, _extract_components

_STICK_XY = np.array([stick_dir(c)[:2] for c in range(CELLS)], dtype=np.float32)
_STICK_RING = np.array([stick_dir(c)[2] for c in range(CELLS)], dtype=np.float32)


def stick_vec(cell: int) -> np.ndarray:
    """Convert discrete stick cell to continuous (ux, uy, mag) in [-1, 1]^2 x [0, 1]."""
    c = int(np.clip(cell, 0, CELLS - 1))
    mag = float(_STICK_RING[c]) / 2.0
    if mag <= 0.0:
        return np.zeros(3, dtype=np.float32)
    return np.array([float(_STICK_XY[c, 0]) * mag, float(_STICK_XY[c, 1]) * mag, mag], dtype=np.float32)


def stick_vecs_batch(cells: np.ndarray) -> np.ndarray:
    """Vectorized conversion of stick cell array (...,) -> (..., 3) float32 (sx, sy, mag)."""
    c = np.clip(np.asarray(cells, dtype=np.int64), 0, CELLS - 1)
    mag = _STICK_RING[c] * 0.5
    xy = _STICK_XY[c] * mag[..., None]
    return np.concatenate([xy, mag[..., None]], axis=-1).astype(np.float32)


def extract_foreground_objects(st: SpatialState3D, max_objects: int = 6) -> list[dict]:
    """Extract compact 3D foreground object candidates from a SpatialState3D frame.

    Uses purely geometric depth protrusion + isolated vertical-normal ground islands (zero
    center bias, zero color bias, zero appearance templates) so BOTH the true avatar AND
    distractor objects (trees, signs, NPCs, pillars) are extracted fairly.
    """
    if st.is_fade or st.dino_patches is None or not st.valid_mask.any():
        return []
    H, W = st.depth_m.shape
    h, w = H // 2, W // 2
    d_s = st.depth_m[::2, ::2]
    log_d = np.log(np.maximum(d_s, 0.2))
    n_up = st.normals_grav[::2, ::2, 1]
    mk = st.valid_mask[::2, ::2]

    inv_d = np.where(mk, 1.0 / np.maximum(d_s, 0.2), 0.0)
    pad_w = 24
    inv_pad = np.pad(inv_d, ((0, 0), (pad_w, pad_w)), mode="edge")
    offs = (8, 12, 16, 22)
    bg_left = np.median(np.stack([inv_pad[:, pad_w - o : pad_w - o + w] for o in offs], axis=0), axis=0)
    bg_right = np.median(np.stack([inv_pad[:, pad_w + o : pad_w + o + w] for o in offs], axis=0), axis=0)
    bg_close = np.maximum(bg_left, bg_right)
    rel_prot = (inv_d - bg_close) / np.maximum(inv_d, 1e-4)

    gnd_s = (mk & (n_up > 0.76)).astype(np.float32)
    gnd_pad = np.pad(gnd_s, ((0, 0), (pad_w, pad_w)), mode="edge")
    gnd_l = np.mean(np.stack([gnd_pad[:, pad_w - o : pad_w - o + w] for o in (9, 13, 17)], axis=0), axis=0)
    gnd_r = np.mean(np.stack([gnd_pad[:, pad_w + o : pad_w + o + w] for o in (9, 13, 17)], axis=0), axis=0)
    on_island = (n_up < 0.62) & (gnd_l > 0.65) & (gnd_r > 0.65)

    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    in_frustum = (Y >= 0.12) & (Y <= 0.88) & (X >= 0.08) & (X <= 0.92)
    cand = mk & in_frustum & ((rel_prot > 0.11) | on_island) & (n_up < 0.75) & (d_s > 0.35) & (d_s < 40.0)

    comps = _extract_components(cand, log_d, d_s, min_px=12, max_dlog=0.14)
    if not comps:
        return []

    pts_g_s = st.points_grav[::2, ::2]
    K = st.K_norm.astype(np.float64) if st.K_norm is not None else np.array([[0.9, 0, 0.5], [0, 1.2, 0.5], [0, 0, 1]])
    R_cw_T = st.cam_R_world.astype(np.float64).T
    R_lvl_T = st.R_level.astype(np.float64).T
    cam_pos_w = st.cam_pos_world.astype(np.float64)

    f15 = torch.from_numpy(st.dino_patches.astype(np.float32))
    # Mean-center DINOv3 patches per frame so unrelated objects (trees/signs/avatar) have near-0 cosine!
    f15_raw = F.normalize(f15, dim=-1).numpy()
    f15_c = F.normalize(f15 - f15.mean(dim=(0, 1), keepdim=True), dim=-1).numpy()  # (15, 20, 768)

    objs = []
    for cy_arr, cx_arr in comps:
        px_w = float(cx_arr.max() - cx_arr.min() + 1) / w
        px_h = float(cy_arr.max() - cy_arr.min() + 1) / h
        v_max_c = float(cy_arr.max() + 1) / h
        if px_w > 0.45 or px_h < 0.03:
            continue
        # Exclude large bottom-clipped camera-attached foreground silhouettes (over-the-shoulder 1st-person view)
        if v_max_c >= 0.87 and (px_w * px_h) > 0.06:
            continue
        d_med = float(np.median(d_s[cy_arr, cx_arr]))
        width_m = px_w * d_med / max(float(K[0, 0]), 0.3)
        height_m = px_h * d_med / max(float(K[1, 1]), 0.3)
        if width_m > 4.5 or height_m > 6.5:
            continue

        u_med = float(np.median(cx_arr) + 0.5) / w
        v_med = float(np.median(cy_arr) + 0.5) / h
        p_grav = np.median(pts_g_s[cy_arr, cx_arr], axis=0).astype(np.float64)
        p_cam = R_lvl_T @ p_grav
        p_world = cam_pos_w + R_cw_T @ p_cam

        # Sample both centered (for clustering) and raw (for SpatialEye3D prototype lock) DINOv3 vectors
        py = np.clip((cy_arr * 15) // h, 0, 14)
        px = np.clip((cx_arr * 20) // w, 0, 19)
        feat = f15_c[py, px].mean(axis=0)
        fn = float(np.linalg.norm(feat))
        if fn > 1e-6:
            feat = (feat / fn).astype(np.float32)
        feat_raw = f15_raw[py, px].mean(axis=0)
        fnr = float(np.linalg.norm(feat_raw))
        if fnr > 1e-6:
            feat_raw = (feat_raw / fnr).astype(np.float32)

        # Unit ray in OpenCV camera frame (depth-bleed invariant for sensorimotor contingency!)
        r_cam = np.array([(u_med - float(K[0, 2])) / max(float(K[0, 0]), 1e-4),
                          (v_med - float(K[1, 2])) / max(float(K[1, 1]), 1e-4), 1.0], dtype=np.float64)
        r_cam /= max(float(np.linalg.norm(r_cam)), 1e-6)
        r_world = (R_cw_T @ r_cam).astype(np.float32)

        objs.append(
            dict(
                pos_world=p_world.astype(np.float32),
                pos_grav=p_grav.astype(np.float32),
                r_world=r_world,
                cam_pos_world=cam_pos_w.astype(np.float32),
                uv=np.array([u_med, v_med], dtype=np.float32),
                depth_m=d_med,
                size_m=np.array([width_m, height_m], dtype=np.float32),
                px_count=int(len(cy_arr)),
                feat=feat,
                feat_raw=feat_raw,
                prot=float(np.median(np.maximum(rel_prot[cy_arr, cx_arr], 0.0))),
            )
        )

    objs.sort(key=lambda o: (o["prot"] * min(o["px_count"], 400)), reverse=True)
    return objs[:max_objects]


def _ridge_contingency(U: np.ndarray, Y: np.ndarray, ridge: float = 0.25) -> tuple[float, float, np.ndarray]:
    """5-fold contiguous-block cross-validated sensorimotor contingency between control U (N, d) and 2D motion Y (N, 2).

    Uses zero-intercept linear motor law Y ≈ J @ U (neutral stick -> zero commanded motion) across
    5 contiguous time blocks so neither temporal autocorrelation nor random drift on static landmarks
    or independent NPCs can produce positive out-of-sample R^2.
    """
    N = len(U)
    if N < 15:
        return 0.0, 0.0, np.zeros((2, U.shape[1]), dtype=np.float32)
    U = np.asarray(U, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if float(U.std()) < 0.12:
        return 0.0, 0.0, np.zeros((2, U.shape[1]), dtype=np.float32)

    reg = np.eye(U.shape[1], dtype=np.float64) * ridge
    W_full = np.linalg.solve(U.T @ U + reg, U.T @ Y)  # (d, 2)
    J = W_full.T  # (2, d)
    gain = float(np.linalg.norm(J, ord="fro"))

    n_folds = 5
    fold_ids = (np.arange(N) * n_folds) // N
    preds = np.zeros_like(Y)
    for f in range(n_folds):
        te = fold_ids == f
        tr = ~te
        if tr.sum() < 8 or te.sum() < 2:
            continue
        W_f = np.linalg.solve(U[tr].T @ U[tr] + reg, U[tr].T @ Y[tr])
        preds[te] = U[te] @ W_f

    ss_res = float(np.sum((Y - preds) ** 2))
    ss_tot = float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2))
    if ss_tot < 1e-4:
        return 0.0, gain, J.astype(np.float32)
    cv_r2 = float(1.0 - ss_res / ss_tot)
    # Out-of-sample Pearson correlation between predicted and actual 2D motion (scale-robust against
    # intermittent wall contacts/turns while strictly <= 0 for static landmarks & independent NPCs!)
    corrs = []
    for ax in range(Y.shape[1]):
        sy, sp = float(Y[:, ax].std()), float(preds[:, ax].std())
        if sy > 1e-4 and sp > 1e-4:
            corrs.append(float(np.corrcoef(Y[:, ax], preds[:, ax])[0, 1]))
    cv_corr = float(np.mean(corrs)) if corrs else 0.0
    # Combine positive CV correlation & CV R^2: requires genuine out-of-sample linear alignment
    eff_r2 = max(cv_r2, 0.5 * cv_corr * max(0.0, cv_corr)) if cv_corr > 0.15 else min(cv_r2, 0.0)
    return float(eff_r2), gain, J.astype(np.float32)


@dataclass
class _ObjCluster:
    cluster_id: int
    feat: np.ndarray
    feat_raw: np.ndarray
    count: int = 1
    last_uv: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5], dtype=np.float32))
    uv_hist: list[np.ndarray] = field(default_factory=list)
    obs: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]] = field(
        default_factory=dict
    )


class SensorimotorAvatarDiscovery:
    """Discovers the controllable foreground avatar (or confirms 1st-person) via mean-centered DINOv3
    clustering + multi-tick 3D sensorimotor contingency across one or more babbling episodes."""

    def __init__(self, min_feat_cos: float = 0.42, horizon_k: int = 4):
        self.min_feat_cos = float(min_feat_cos)
        self.horizon_k = int(horizon_k)
        self.reset()

    def reset(self):
        self._ep = 0
        self._t = 0
        self._total_frames = 0
        self._clusters: list[_ObjCluster] = []
        self._u_by_et: dict[tuple[int, int], tuple[np.ndarray, bool]] = {}
        self._cam_by_et: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._bg_sum = np.zeros(768, dtype=np.float64)
        self._bg_n = 0

    def new_episode(self):
        self._ep += 1
        self._t = 0

    def update(self, st: SpatialState3D, prev_pad: np.ndarray | None = None):
        """Ingest one SpatialState3D frame and the pad that produced the transition (prev -> curr)."""
        if st.is_fade or st.scene_cut:
            self._t += 1
            return

        if st.dino_patches is not None:
            f15 = st.dino_patches.astype(np.float64).reshape(-1, 768)
            fn = np.linalg.norm(f15, axis=-1, keepdims=True)
            f15 = f15 / np.maximum(fn, 1e-6)
            self._bg_sum += f15.mean(axis=0)
            self._bg_n += 1

        R_gw = (st.R_level.astype(np.float64) @ st.cam_R_world.astype(np.float64)).astype(np.float32)
        if prev_pad is not None and self._t > 0:
            has_btn = bool(np.any(np.asarray(prev_pad[1:]) > 0))
            self._u_by_et[(self._ep, self._t - 1)] = (stick_vec(int(prev_pad[0]))[:2], has_btn)
        self._cam_by_et[(self._ep, self._t)] = (st.cam_pos_world.copy(), R_gw)

        if st.is_first_person and not st.has_avatar:
            self._t += 1
            self._total_frames += 1
            return

        key = (self._ep, self._t)
        for obj in extract_foreground_objects(st):
            best_c, best_cos = None, self.min_feat_cos
            for c in self._clusters:
                cos = float(np.dot(obj["feat"], c.feat))
                if cos > best_cos:
                    best_cos, best_c = cos, c
            if best_c is None:
                best_c = _ObjCluster(
                    cluster_id=len(self._clusters),
                    feat=obj["feat"].copy(),
                    feat_raw=obj["feat_raw"].copy(),
                )
                self._clusters.append(best_c)
            else:
                nf = best_c.feat * best_c.count + obj["feat"]
                nfr = best_c.feat_raw * best_c.count + obj["feat_raw"]
                best_c.count += 1
                best_c.feat = (nf / max(float(np.linalg.norm(nf)), 1e-6)).astype(np.float32)
                best_c.feat_raw = (nfr / max(float(np.linalg.norm(nfr)), 1e-6)).astype(np.float32)
            best_c.last_uv = obj["uv"].copy()
            best_c.uv_hist.append(obj["uv"].copy())
            if key not in best_c.obs or obj["px_count"] > best_c.obs[key][5]:
                best_c.obs[key] = (
                    obj["pos_world"].copy(),
                    R_gw,
                    obj["r_world"].copy(),
                    obj["cam_pos_world"].copy(),
                    float(obj["depth_m"]),
                    obj["px_count"],
                )

        self._t += 1
        self._total_frames += 1

    def _horizon_pairs(
        self, obs_map: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]]
    ) -> tuple[np.ndarray, np.ndarray]:
        k = self.horizon_k
        Us, Ys = [], []
        for (ep, t) in sorted(obs_map.keys()):
            if (ep, t + k) not in obs_map:
                continue
            if not all((ep, t + j) in self._u_by_et for j in range(k)):
                continue
            pw0, R0, rw0, cw0, d0, _ = obs_map[(ep, t)]
            pw1, _, rw1, cw1, d1, _ = obs_map[(ep, t + k)]
            # Combine depth-bleed-invariant unit-ray lateral motion with clamped radial depth change:
            # for any static world landmark, ray change cancels camera motion -> dp_g == 0!
            d_base = min(d0, d1)
            dd = float(np.clip(d1 - d0, -0.45 * k, 0.45 * k))
            p0_clean = cw0 + d_base * rw0
            p1_clean = cw1 + (d_base + dd) * rw1
            dp_g = R0 @ (p1_clean - p0_clean)
            if float(np.linalg.norm(dp_g)) > 2.0 * k:
                continue
            # Rotate each tick's stick vector into anchor-t gravity frame so camera rotation mid-window cancels!
            u_acc = np.zeros(2, dtype=np.float64)
            clean_window = True
            for j in range(k):
                uj, has_btn = self._u_by_et[(ep, t + j)]
                if has_btn:
                    clean_window = False
                if (ep, t + j) in self._cam_by_et:
                    Rj = self._cam_by_et[(ep, t + j)][1]
                    u_w = Rj.T @ np.array([uj[0], 0.0, uj[1]], dtype=np.float64)
                    u_0 = R0 @ u_w
                    u_acc += np.array([u_0[0], u_0[2]], dtype=np.float64)
                else:
                    u_acc += uj
            if not clean_window and len(obs_map) > 60:
                continue
            Us.append((u_acc / k).astype(np.float32))
            Ys.append(np.array([dp_g[0] / k, dp_g[2] / k], dtype=np.float32))
        if not Us:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)
        return np.stack(Us, axis=0), np.stack(Ys, axis=0)

    def infer_body(self) -> dict:
        """Analyze global semantic foreground clusters and return discovered avatar prototype or 1st-person."""
        reports = []
        best_c = None
        best_score = 0.0

        for c in self._clusters:
            U, Y = self._horizon_pairs(c.obs)
            n_steps = len(U)
            if n_steps < 14:
                continue
            # Reject screen-pinned 2D HUD overlays (near-zero screen UV variance across camera motion)
            uvs = np.stack(c.uv_hist, axis=0)
            uv_std = float(uvs.std(axis=0).sum())
            if uv_std < 0.025:
                continue
            cv_r2, gain, J = _ridge_contingency(U, Y)
            persist = float(len(c.obs)) / max(float(self._total_frames), 1.0)
            score = max(0.0, cv_r2) * gain * min(1.0, persist * 2.0)
            rep = dict(
                cluster_id=c.cluster_id,
                obs_frames=len(c.obs),
                pairs=n_steps,
                persist=round(persist, 3),
                uv_std=round(uv_std, 3),
                cv_r2=round(cv_r2, 4),
                gain_m=round(gain, 4),
                contingency=round(score, 4),
                last_uv=[round(float(c.last_uv[0]), 3), round(float(c.last_uv[1]), 3)],
                J=np.round(J, 4).tolist(),
            )
            reports.append(rep)
            if score > best_score:
                best_score = score
                best_c = c

        reports.sort(key=lambda r: r["contingency"], reverse=True)

        z3 = np.zeros(3, dtype=np.float32)
        cam_obs = {k: (pw, R, z3, pw, 0.0, 1) for k, (pw, R) in self._cam_by_et.items()}
        U_c, Y_c = self._horizon_pairs(cam_obs)
        cam_r2, cam_gain = (0.0, 0.0)
        if len(U_c) >= 12:
            cam_r2, cam_gain, _ = _ridge_contingency(U_c, Y_c)

        bg_dino = (
            (self._bg_sum / max(float(np.linalg.norm(self._bg_sum)), 1e-6)).astype(np.float32)
            if self._bg_n > 0
            else None
        )

        is_third_person = bool(best_c is not None and best_score >= 0.02 and reports[0]["cv_r2"] >= 0.06)
        return dict(
            embodiment="third_person" if is_third_person else "first_person",
            has_avatar=is_third_person,
            best_contingency=round(best_score, 4),
            best_cluster_id=best_c.cluster_id if (is_third_person and best_c is not None) else None,
            avatar_dino=best_c.feat_raw.copy() if (is_third_person and best_c is not None) else None,
            bg_dino=bg_dino,
            cam_cv_r2=round(cam_r2, 4),
            cam_gain_m=round(cam_gain, 4),
            clusters=reports[:6],
        )


def discover_control_effects(
    pads: np.ndarray,
    ego_dpos_grav: np.ndarray,
    cam_dyaw_deg: np.ndarray,
    cam_dpitch_deg: np.ndarray,
    ego_height: np.ndarray,
    is_fp: np.ndarray,
    valid_step: np.ndarray,
    button_names: tuple[str, ...] | None = None,
) -> dict:
    """Discover physical 3D effects of stick & every button purely from unguided babble arrays (H6 strict).

    No button names are ever inspected by the algorithm; `button_names` is attached purely for
    human-readable reporting.
    """
    pads = np.asarray(pads, dtype=np.int64)
    T = len(pads)
    nb = pads.shape[1] - 1
    m = np.asarray(valid_step, dtype=bool)
    if T < 16 or m.sum() < 12:
        return dict(stick_J=[[0.0, 0.0], [0.0, 0.0]], stick_r2=0.0, buttons=[])

    # 1. Stick -> 3D horizontal ego displacement (X_right, Z_fwd) Jacobian over k=4 ticks (high SNR)
    U_all = stick_vecs_batch(pads[:, 0])[:, :2]
    k_s = 4
    Us, Ys = [], []
    for t in range(T - k_s):
        if m[t : t + k_s].all():
            Us.append(U_all[t : t + k_s].mean(axis=0))
            Ys.append(np.array([ego_dpos_grav[t : t + k_s, 0].mean(), ego_dpos_grav[t : t + k_s, 2].mean()]))
    if len(Us) >= 12:
        stick_r2, stick_gain, stick_J = _ridge_contingency(np.stack(Us), np.stack(Ys))
    else:
        stick_r2, stick_gain, stick_J = _ridge_contingency(
            U_all[m], np.stack([ego_dpos_grav[m, 0], ego_dpos_grav[m, 2]], axis=-1)
        )

    # 2. Per-button causal 3D effects (rising-edge jump height gain over +1..+4 ticks, signed cam yaw/pitch, 1P toggle)
    # ego_height may have length T+1 (pre-action height[t] -> post-action height[t+1..t+4]) or T (post-action).
    ego_height = np.asarray(ego_height, dtype=np.float32)
    h_gain = np.zeros(T, dtype=np.float32)
    if len(ego_height) == T + 1:
        h_pre = ego_height[:-1]
        for t in range(T - 4):
            if m[t : t + 4].all():
                h_gain[t] = float(ego_height[t + 1 : t + 5].max() - ego_height[t])
    else:
        h_pre = np.concatenate([[ego_height[0]], ego_height[:-1]])
        for t in range(T - 4):
            if m[t : t + 4].all():
                h_gain[t] = float(ego_height[t : t + 4].max() - h_pre[t])

    btn_reports = []
    for b in range(nb):
        pressed = pads[:, 1 + b] > 0
        rising = pressed & np.concatenate([[True], ~pressed[:-1]])
        on = m & pressed
        on_rise = m & rising & (h_pre < 0.35)
        off = m & (~pressed)
        n_on = int(on.sum())
        if n_on < 5 or int(off.sum()) < 5:
            btn_reports.append(
                dict(
                    idx=b,
                    name=button_names[b] if button_names else f"btn_{b}",
                    n_on=n_on,
                    role="unused",
                    dyaw_deg=0.0,
                    dpitch_deg=0.0,
                    jump_h_m=0.0,
                    fp_delta=0.0,
                )
            )
            continue

        dyaw = float(cam_dyaw_deg[on].mean() - cam_dyaw_deg[off].mean())
        dpitch = float(cam_dpitch_deg[on].mean() - cam_dpitch_deg[off].mean())
        jh_src = on_rise if int(on_rise.sum()) >= 3 else on
        jh = float(h_gain[jh_src].mean() - h_gain[off].mean())
        fp_d = float(is_fp[on].mean() - is_fp[off].mean())

        # Classify dominant physical role purely from measured 3D effect magnitude (no name inspection!)
        role = "other"
        if jh > 0.25 and jh > abs(dyaw) * 0.15:
            role = "jump"
        elif abs(dyaw) > 1.8:
            role = "cam_yaw_right" if dyaw > 0 else "cam_yaw_left"
        elif fp_d > 0.15 or abs(dpitch) > 1.5:
            role = "cam_pitch_or_fp"

        btn_reports.append(
            dict(
                idx=b,
                name=button_names[b] if button_names else f"btn_{b}",
                n_on=n_on,
                role=role,
                dyaw_deg=round(dyaw, 3),
                dpitch_deg=round(dpitch, 3),
                jump_h_m=round(jh, 3),
                fp_delta=round(fp_d, 3),
            )
        )

    jump_btns = sorted([r for r in btn_reports if r["role"] == "jump"], key=lambda r: -r["jump_h_m"])
    yaw_right_btns = sorted([r for r in btn_reports if r["role"] == "cam_yaw_right"], key=lambda r: -r["dyaw_deg"])
    yaw_left_btns = sorted([r for r in btn_reports if r["role"] == "cam_yaw_left"], key=lambda r: r["dyaw_deg"])

    return dict(
        stick_J=np.round(stick_J, 4).tolist(),
        stick_cv_r2=round(stick_r2, 4),
        stick_gain_m=round(stick_gain, 4),
        jump_btn=jump_btns[0]["idx"] if jump_btns else None,
        cam_right_btn=yaw_right_btns[0]["idx"] if yaw_right_btns else None,
        cam_left_btn=yaw_left_btns[0]["idx"] if yaw_left_btns else None,
        buttons=btn_reports,
    )
