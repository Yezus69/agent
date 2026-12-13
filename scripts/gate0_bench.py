"""Gate 0 Open-Weight 3D Foundation Model Shootout on Raw 240x320 SM64 Video.

Evaluates H2-compliant real-world 3D/spatial backbones (ZERO human gameplay data, ZERO telemetry input):
  - Baseline: Depth-Anything-V2-Small (single-frame affine disparity)
  - Depth Anything 3: DA3-SMALL, DA3-BASE, DA3-LARGE (sliding window N=2 and N=4 -> depth + 6-DoF pose + intrinsics)
  - MoGe-2: moge-2-vits-normal, moge-2-vitb-normal, moge-2-vitl-normal (metric 3D pointmap + neural surface normals + FOV)
  - StreamVGGT: lch01/StreamVGGT (causal KV-cached streaming 4D pointmap + 6-DoF camera pose)

All telemetry (TELEM2) is used strictly post-hoc for quantitative scoring.
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STREAMVGGT_SRC = Path.home() / ".cache/gate0_repos/StreamVGGT/src"
if STREAMVGGT_SRC.exists():
    sys.path.insert(0, str(STREAMVGGT_SRC))

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


# ---------------------------------------------------------------------------
# Exact SM64 TELEM2 Geometry Helpers (Post-Hoc Evaluation ONLY — H1 Strict)
# ---------------------------------------------------------------------------

SM64_VFOV_DEG = 45.0


def telem_w2c(tl_row) -> tuple[np.ndarray, np.ndarray]:
    """Return exact OpenCV w2c (R: 3x3, cam_pos: 3) from TELEM2 (cam, focus)."""
    cam = tl_row["cam"].astype(np.float64)
    foc = tl_row["focus"].astype(np.float64)
    fwd = foc - cam
    n = np.linalg.norm(fwd)
    if n < 1e-6:
        fwd = np.array([0.0, 0.0, -1.0])
    else:
        fwd = fwd / n
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up)
    rn = np.linalg.norm(right)
    if rn < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / rn
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)  # X_cam = R @ (X_world - cam)
    return R, cam


def project_sm64_point(tl_row, pt_world: np.ndarray, H: int = 240, W: int = 320) -> tuple[float, float, float]:
    """Project 3D SM64 world point to (u_px, v_px, z_cam) using exact 45-deg VFOV."""
    R, cam = telem_w2c(tl_row)
    xc = R @ (pt_world.astype(np.float64) - cam)
    z = float(xc[2])
    fy = (H / 2.0) / np.tan(np.deg2rad(SM64_VFOV_DEG / 2.0))
    fx = fy  # square pixels at 320x240 (aspect 4/3)
    if z <= 1e-3:
        return -1.0, -1.0, z
    u = W / 2.0 + fx * (xc[0] / z)
    v = H / 2.0 + fy * (xc[1] / z)
    return float(u), float(v), z


def rot_angle_deg(R: np.ndarray) -> float:
    tr = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def rel_yaw_pitch_deg(R_rel: np.ndarray) -> tuple[float, float]:
    """Extract signed yaw (deg, + = turning right) & pitch (deg, + = pitching up) from OpenCV R_rel = R1 @ R0.T."""
    # Forward axis of cam1 expressed in cam0 is R_rel.T @ [0,0,1] = R_rel[2, :] (wait: row 2 of R_rel is cam1_z in cam0?
    # Check: v_c1 = R_rel @ v_c0 => v_c0 = R_rel.T @ [0,0,1] = R_rel[2, :]!)
    f1_in_c0 = R_rel[2, :]  # (x_right, y_down, z_fwd)
    yaw = float(np.degrees(np.arctan2(f1_in_c0[0], f1_in_c0[2])))
    pitch = float(np.degrees(np.arcsin(np.clip(-f1_in_c0[1], -1.0, 1.0))))
    return yaw, pitch


def depth_to_pointmap_normals(depth: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unproject (H,W) depth with 3x3 pixel intrinsics K -> points (H,W,3) and unit camera normals (H,W,3)."""
    H, W = depth.shape
    ys, xs = np.meshgrid(np.arange(H, dtype=np.float32) + 0.5, np.arange(W, dtype=np.float32) + 0.5, indexing="ij")
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    z = np.maximum(depth.astype(np.float32), 1e-4)
    x = (xs - cx) * z / max(fx, 1e-4)
    y = (ys - cy) * z / max(fy, 1e-4)
    pts = np.stack([x, y, z], axis=-1)  # OpenCV cam frame: x right, y down, z fwd
    # Finite differences with stride 2 for less noise
    dx = np.zeros_like(pts)
    dy = np.zeros_like(pts)
    dx[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
    dy[1:-1, :] = pts[2:, :] - pts[:-2, :]
    # Cross product dy x dx points toward camera (-z) for frontal surface, (0,-1,0) for flat ground!
    n = np.cross(dy, dx)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(norm, 1e-6)
    # Orient normals toward camera (dot(n, -pts) > 0)
    flip = (np.sum(n * pts, axis=-1, keepdims=True) > 0).astype(np.float32)
    n = n * (1.0 - 2.0 * flip)
    return pts, n


def roc_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    if len(pos_scores) < 3 or len(neg_scores) < 3:
        return float("nan")
    s = np.concatenate([pos_scores, neg_scores])
    y = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    r_pos = ranks[y == 1].sum()
    n1, n0 = float(len(pos_scores)), float(len(neg_scores))
    return float((r_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def spearman_r(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------------------
# Model Runners (Pure GPU Tensor In/Out — Zero PIL/torchvision overhead)
# ---------------------------------------------------------------------------

class BaseRunner:
    name: str = ""
    has_pose: bool = False
    has_neural_normals: bool = False

    def load(self, device: torch.device):
        raise NotImplementedError

    def run_clip(self, frames_u8: np.ndarray) -> dict:
        """Run online streaming inference on (T, 240, 320, 3) uint8 clip.

        Returns dict:
          depths: (T, 240, 320) float32 (larger = farther)
          normals: (T, 240, 320, 3) float32 OpenCV cam frame (ground ≈ [0, -1, 0])
          masks: (T, 240, 320) bool (True = valid non-sky)
          vfov_deg: (T,) float32
          rel_R: (T-1, 3, 3) float32 or None (OpenCV R_t @ R_{t-1}^T)
          rel_t_in_prev: (T-1, 3) float32 or None (cam center step C_t - C_{t-1} in cam_{t-1} frame)
          R_abs: (T, 3, 3) float32 or None (if model outputs global clip poses)
          C_abs: (T, 3) float32 or None (world camera centers if global)
          step_ms: (T,) float32 per-frame online latency (ms)
        """
        raise NotImplementedError

    def unload(self):
        gc.collect()
        torch.cuda.empty_cache()


class DepthAnythingV2Runner(BaseRunner):
    name = "da2_small_baseline"
    has_pose = False

    def load(self, device: torch.device):
        from transformers import AutoModelForDepthEstimation
        self.device = device
        self.model = AutoModelForDepthEstimation.from_pretrained(
            "depth-anything/Depth-Anything-V2-Small-hf", local_files_only=True
        ).to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def _step_one(self, fr_gpu: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(fr_gpu, size=(224, 294), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            disp = self.model(pixel_values=x).predicted_depth
        disp = F.interpolate(disp.unsqueeze(1).float(), size=(240, 320), mode="bilinear", align_corners=False)[0, 0]
        return disp

    def run_clip(self, frames_u8: np.ndarray) -> dict:
        T = len(frames_u8)
        fr_all = torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float().to(self.device) / 255.0
        # Warmup
        for _ in range(3):
            self._step_one(fr_all[0:1])
        torch.cuda.synchronize()

        depths, normals, masks, vfoves, ms = [], [], [], [], []
        # Assume generic 50 deg VFOV since DA2 predicts no intrinsics
        fy = 120.0 / np.tan(np.deg2rad(25.0))
        K = np.array([[fy, 0.0, 160.0], [0.0, fy, 120.0], [0.0, 0.0, 1.0]], dtype=np.float32)

        for t in range(T):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            disp = self._step_one(fr_all[t : t + 1])
            e1.record()
            torch.cuda.synchronize()
            ms.append(e0.elapsed_time(e1))
            d_np = disp.cpu().numpy()
            # Convert affine disparity -> pseudo-depth (larger = farther)
            d_norm = np.maximum(d_np, 0.05)
            z = 10.0 / d_norm
            _, n = depth_to_pointmap_normals(z, K)
            m = d_np > np.percentile(d_np, 8)
            depths.append(z)
            normals.append(n)
            masks.append(m)
            vfoves.append(50.0)
        return dict(
            depths=np.stack(depths),
            normals=np.stack(normals),
            masks=np.stack(masks),
            vfov_deg=np.array(vfoves, dtype=np.float32),
            rel_R=None,
            rel_t_in_prev=None,
            R_abs=None,
            C_abs=None,
            step_ms=np.array(ms, dtype=np.float32),
        )

    def unload(self):
        del self.model
        super().unload()


class DA3Runner(BaseRunner):
    has_pose = True

    def __init__(self, repo_id: str, name: str, window: int = 2, hw: tuple[int, int] = (238, 322)):
        self.repo_id = repo_id
        self.name = name
        self.window = window
        self.hw = hw

    def load(self, device: torch.device):
        from omegaconf import OmegaConf
        from depth_anything_3.cfg import create_object
        self.device = device
        cfg_p = hf_hub_download(self.repo_id, "config.json", local_files_only=True)
        cfg = json.loads(Path(cfg_p).read_text())["config"]
        self.model = create_object(OmegaConf.create(cfg))
        sf = load_file(hf_hub_download(self.repo_id, "model.safetensors", local_files_only=True))
        sf = {k[6:] if k.startswith("model.") else k: v for k, v in sf.items()}
        msg = self.model.load_state_dict(sf, strict=False)
        if msg.unexpected_keys:
            print(f"[{self.name}] unexpected keys: {msg.unexpected_keys[:4]}")
        self.model = self.model.to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 3, 1, 1)

    @torch.inference_mode()
    def _forward_win(self, x_win: torch.Tensor) -> dict:
        # x_win: (1, N, 3, H, W) normalized
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return self.model(x_win)

    def run_clip(self, frames_u8: np.ndarray) -> dict:
        T = len(frames_u8)
        H_in, W_in = self.hw
        fr = torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float().to(self.device) / 255.0
        fr = F.interpolate(fr, size=(H_in, W_in), mode="bilinear", align_corners=False)
        fr = (fr.unsqueeze(0) - self.mean) / self.std  # (1, T, 3, H_in, W_in)

        # Warmup with full window size
        w_idx = [min(i, T - 1) for i in range(self.window)]
        for _ in range(3):
            self._forward_win(fr[:, w_idx])
        torch.cuda.synchronize()

        depths, normals, masks, vfoves, ms = [], [], [], [], []
        rel_Rs, rel_ts = [], []
        R_acc = [np.eye(3, dtype=np.float64)]
        C_acc = [np.zeros(3, dtype=np.float64)]

        for t in range(T):
            # Causal sliding window ending at t (always includes t-1 and t for t>=1!)
            if t == 0:
                idxs = [0] * self.window
            else:
                start = max(0, t - self.window + 1)
                idxs = list(range(start, t + 1))
                while len(idxs) < self.window:
                    idxs = [0] + idxs

            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            out = self._forward_win(fr[:, idxs])
            e1.record()
            torch.cuda.synchronize()
            ms.append(e0.elapsed_time(e1))

            # Latest frame is index -1
            d_t = out["depth"][0, -1].float()  # (H_in, W_in)
            c_t = out["depth_conf"][0, -1].float()
            d_240 = F.interpolate(d_t[None, None], size=(240, 320), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            c_240 = F.interpolate(c_t[None, None], size=(240, 320), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

            K_t = out["intrinsics"][0, -1].float().cpu().numpy().copy()
            K_240 = K_t.copy()
            K_240[0] *= 320.0 / W_in
            K_240[1] *= 240.0 / H_in
            vfov = float(np.degrees(2.0 * np.arctan(240.0 / (2.0 * max(K_240[1, 1], 1e-4)))))

            _, n_t = depth_to_pointmap_normals(d_240, K_240)
            # Valid mask: non-sky (depth below 96th percentile & positive conf)
            m_t = (d_240 < np.percentile(d_240, 95) * 1.15) & (c_240 > np.percentile(c_240, 5))

            depths.append(d_240)
            normals.append(n_t)
            masks.append(m_t)
            vfoves.append(vfov)

            if t >= 1:
                E_prev = out["extrinsics"][0, -2].float().cpu().numpy().astype(np.float64)
                E_curr = out["extrinsics"][0, -1].float().cpu().numpy().astype(np.float64)
                R0, t0 = E_prev[:3, :3], E_prev[:3, 3]
                R1, t1 = E_curr[:3, :3], E_curr[:3, 3]
                R_rel = R1 @ R0.T
                # Camera centers in window world frame: C = -R.T @ t
                C0 = -R0.T @ t0
                C1 = -R1.T @ t1
                # Displacement expressed in prev camera frame:
                dC_prev = R0 @ (C1 - C0)
                rel_Rs.append(R_rel.astype(np.float32))
                rel_ts.append(dC_prev.astype(np.float32))
                # Accumulate trajectory in frame-0 frame
                R_new = R_rel @ R_acc[-1]
                C_new = C_acc[-1] + R_acc[-1].T @ dC_prev
                R_acc.append(R_new)
                C_acc.append(C_new)

        return dict(
            depths=np.stack(depths),
            normals=np.stack(normals),
            masks=np.stack(masks),
            vfov_deg=np.array(vfoves, dtype=np.float32),
            rel_R=np.stack(rel_Rs),
            rel_t_in_prev=np.stack(rel_ts),
            R_abs=np.stack(R_acc).astype(np.float32),
            C_abs=np.stack(C_acc).astype(np.float32),
            step_ms=np.array(ms, dtype=np.float32),
        )

    def unload(self):
        del self.model
        super().unload()


class MoGe2Runner(BaseRunner):
    has_pose = False
    has_neural_normals = True

    def __init__(self, repo_id: str, name: str, resolution_level: int = 4, num_tokens: int | None = None):
        self.repo_id = repo_id
        self.name = name
        self.resolution_level = resolution_level
        self.num_tokens = num_tokens

    def load(self, device: torch.device):
        from moge.model.v2 import MoGeModel
        self.device = device
        self.model = MoGeModel.from_pretrained(self.repo_id).to(device).eval()

    @torch.inference_mode()
    def _step_one(self, fr_3chw: torch.Tensor) -> dict:
        return self.model.infer(
            fr_3chw,
            num_tokens=self.num_tokens,
            resolution_level=self.resolution_level,
            use_fp16=True,
        )

    def run_clip(self, frames_u8: np.ndarray) -> dict:
        T = len(frames_u8)
        fr = torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float().to(self.device) / 255.0
        for _ in range(3):
            self._step_one(fr[0])
        torch.cuda.synchronize()

        depths, normals, masks, vfoves, ms = [], [], [], [], []
        for t in range(T):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            out = self._step_one(fr[t])
            e1.record()
            torch.cuda.synchronize()
            ms.append(e0.elapsed_time(e1))

            d = out["depth"].float().cpu().numpy()
            n = out["normal"].float().cpu().numpy()
            m = out["mask"].bool().cpu().numpy()
            K = out["intrinsics"].float().cpu().numpy()
            vfov = float(np.degrees(2.0 * np.arctan(0.5 / max(float(K[1, 1]), 1e-4))))
            # Replace inf/nan in depth with max finite
            fin = np.isfinite(d) & m
            d_clean = np.where(fin, d, float(np.nanpercentile(d[fin], 99)) if fin.any() else 50.0)
            n_clean = np.where(np.isfinite(n), n, 0.0)
            depths.append(d_clean.astype(np.float32))
            normals.append(n_clean.astype(np.float32))
            masks.append(fin)
            vfoves.append(vfov)

        return dict(
            depths=np.stack(depths),
            normals=np.stack(normals),
            masks=np.stack(masks),
            vfov_deg=np.array(vfoves, dtype=np.float32),
            rel_R=None,
            rel_t_in_prev=None,
            R_abs=None,
            C_abs=None,
            step_ms=np.array(ms, dtype=np.float32),
        )

    def unload(self):
        del self.model
        super().unload()


class StreamVGGTRunner(BaseRunner):
    has_pose = True

    def __init__(self, name: str = "streamvggt_causal", hw: tuple[int, int] = (238, 322), max_kv_frames: int = 16):
        self.name = name
        self.hw = hw
        self.max_kv_frames = max_kv_frames

    def load(self, device: torch.device):
        from streamvggt.models.streamvggt import StreamVGGT
        self.device = device
        sf_path = hf_hub_download("lch01/StreamVGGT", "model.safetensors", local_files_only=True)
        self.model = StreamVGGT()
        self.model.load_state_dict(load_file(sf_path), strict=True)
        self.model = self.model.to(device).eval()

    @torch.inference_mode()
    def _step_causal(self, img_b1chw: torch.Tensor, past_kv, past_kv_cam, frame_idx: int):
        from streamvggt.utils.pose_enc import pose_encoding_to_extri_intri
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            agg_out = self.model.aggregator(
                img_b1chw, past_key_values=past_kv, use_cache=True, past_frame_idx=frame_idx
            )
            agg_tokens, patch_start_idx, past_kv = agg_out
        with torch.amp.autocast("cuda", enabled=False):
            pose_enc, past_kv_cam = self.model.camera_head(
                agg_tokens, past_key_values_camera=past_kv_cam, use_cache=True
            )
            pose = pose_enc[-1][:, 0, :]  # (1, 9)
            depth, depth_conf = self.model.depth_head(
                agg_tokens, images=img_b1chw, patch_start_idx=patch_start_idx
            )
            depth = depth[:, 0, :, :, 0]  # (1, H, W)
            depth_conf = depth_conf[:, 0]
            ext, intr = pose_encoding_to_extri_intri(pose.unsqueeze(1), self.hw)
        return depth[0], depth_conf[0], ext[0, 0], intr[0, 0], past_kv, past_kv_cam

    def _trim_kv(self, past_kv, tokens_per_frame: int):
        """Bound KV cache to anchor frame 0 + most recent (max_kv_frames - 1) frames for O(1) RT latency."""
        if self.max_kv_frames <= 0:
            return past_kv
        max_toks = self.max_kv_frames * tokens_per_frame
        new_kv = []
        for entry in past_kv:
            if entry is None:
                new_kv.append(None)
                continue
            # entry is (K, V) each shaped (B, heads, seq_len, dim)
            k, v = entry
            if k.shape[2] > max_toks:
                keep_tail = (self.max_kv_frames - 1) * tokens_per_frame
                k = torch.cat([k[:, :, :tokens_per_frame], k[:, :, -keep_tail:]], dim=2)
                v = torch.cat([v[:, :, :tokens_per_frame], v[:, :, -keep_tail:]], dim=2)
            new_kv.append((k, v))
        return new_kv

    def run_clip(self, frames_u8: np.ndarray) -> dict:
        T = len(frames_u8)
        H_in, W_in = self.hw
        fr = torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float().to(self.device) / 255.0
        fr = F.interpolate(fr, size=(H_in, W_in), mode="bilinear", align_corners=False)

        # Warmup 2 steps
        pkv = [None] * self.model.aggregator.depth
        pkvc = [None] * self.model.camera_head.trunk_depth
        for w in range(2):
            _, _, _, _, pkv, pkvc = self._step_causal(fr[w : w + 1].unsqueeze(0), pkv, pkvc, w)
        torch.cuda.synchronize()

        pkv = [None] * self.model.aggregator.depth
        pkvc = [None] * self.model.camera_head.trunk_depth
        toks_per_frame = None
        cam_toks_per_frame = None

        depths, normals, masks, vfoves, ms = [], [], [], [], []
        Rs_abs, Cs_abs, rel_Rs, rel_ts = [], [], [], []

        for t in range(T):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            d_t, c_t, E_t, K_t, pkv, pkvc = self._step_causal(fr[t : t + 1].unsqueeze(0), pkv, pkvc, t)
            if toks_per_frame is None:
                for e in pkv:
                    if e is not None:
                        toks_per_frame = e[0].shape[2]
                        break
                for e in pkvc:
                    if e is not None:
                        cam_toks_per_frame = e[0].shape[2]
                        break
            if toks_per_frame is not None and self.max_kv_frames > 0:
                pkv = self._trim_kv(pkv, toks_per_frame)
            if cam_toks_per_frame is not None and self.max_kv_frames > 0:
                pkvc = self._trim_kv(pkvc, cam_toks_per_frame)
            e1.record()
            torch.cuda.synchronize()
            ms.append(e0.elapsed_time(e1))

            d_240 = F.interpolate(d_t[None, None].float(), size=(240, 320), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            c_240 = F.interpolate(c_t[None, None].float(), size=(240, 320), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            K_240 = K_t.float().cpu().numpy().copy()
            K_240[0] *= 320.0 / W_in
            K_240[1] *= 240.0 / H_in
            vfov = float(np.degrees(2.0 * np.arctan(240.0 / (2.0 * max(K_240[1, 1], 1e-4)))))

            _, n_t = depth_to_pointmap_normals(d_240, K_240)
            m_t = (d_240 < np.percentile(d_240, 95) * 1.15) & (c_240 > np.percentile(c_240, 5))

            depths.append(d_240)
            normals.append(n_t)
            masks.append(m_t)
            vfoves.append(vfov)

            E_np = E_t.float().cpu().numpy().astype(np.float64)
            R = E_np[:3, :3]
            t_vec = E_np[:3, 3]
            C = -R.T @ t_vec
            Rs_abs.append(R.astype(np.float32))
            Cs_abs.append(C.astype(np.float32))
            if t >= 1:
                R_prev = Rs_abs[-2].astype(np.float64)
                C_prev = Cs_abs[-2].astype(np.float64)
                rel_Rs.append((R @ R_prev.T).astype(np.float32))
                rel_ts.append((R_prev @ (C - C_prev)).astype(np.float32))

        return dict(
            depths=np.stack(depths),
            normals=np.stack(normals),
            masks=np.stack(masks),
            vfov_deg=np.array(vfoves, dtype=np.float32),
            rel_R=np.stack(rel_Rs),
            rel_t_in_prev=np.stack(rel_ts),
            R_abs=np.stack(Rs_abs),
            C_abs=np.stack(Cs_abs),
            step_ms=np.array(ms, dtype=np.float32),
        )

    def unload(self):
        del self.model
        super().unload()


# ---------------------------------------------------------------------------
# Quantitative Scoring Against Post-Hoc TELEM2 Ground Truth
# ---------------------------------------------------------------------------

def score_clip(clip_name: str, frames: np.ndarray, tl: np.ndarray, pads: np.ndarray, pred: dict) -> dict:
    T = len(tl)
    R_gts, C_gts = [], []
    for t in range(T):
        R, C = telem_w2c(tl[t])
        R_gts.append(R)
        C_gts.append(C)
    R_gts = np.stack(R_gts)
    C_gts = np.stack(C_gts)

    m = {}
    m["ms_p50"] = float(np.percentile(pred["step_ms"][1:], 50))
    m["ms_p95"] = float(np.percentile(pred["step_ms"][1:], 95))
    m["vfov_pred"] = float(np.median(pred["vfov_deg"]))
    m["vfov_err"] = float(abs(m["vfov_pred"] - SM64_VFOV_DEG))

    # 1. Mario depth correlation & depth protrusion SNR (skip first_person where Mario is right on camera)
    z_gts, z_preds, prot_snrs = [], [], []
    gnd_ny, wall_ny, gnd_deg = [], [], []

    pos = np.stack([tl["x"], tl["y"], tl["z"]], axis=-1)
    dxz = np.linalg.norm(pos[1:, [0, 2]] - pos[:-1, [0, 2]], axis=-1)

    for t in range(T):
        # Project Mario torso (y+60) and feet (y+5)
        u_t, v_t, z_t = project_sm64_point(tl[t], np.array([tl[t]["x"], tl[t]["y"] + 60.0, tl[t]["z"]]))
        u_f, v_f, z_f = project_sm64_point(tl[t], np.array([tl[t]["x"], tl[t]["y"] + 5.0, tl[t]["z"]]))
        act = int(tl[t]["action"])
        is_air = (act & 0x1C0) == 0x80
        is_fp = act == 0x0C000227

        d_map = pred["depths"][t]
        n_map = pred["normals"][t]
        # World-up in OpenCV camera frame is R_gt @ [0, 1, 0] (actually ground normal in world is +Y -> R_gt @ [0,1,0])
        world_up_in_cam = R_gts[t] @ np.array([0.0, 1.0, 0.0])  # approx [0, -1, 0]

        if not is_fp and 20 <= u_t < 300 and 20 <= v_t < 220 and z_t > 150:
            ui, vi = int(round(u_t)), int(round(v_t))
            z_p = float(np.median(d_map[vi - 4 : vi + 5, ui - 4 : ui + 5]))
            z_gts.append(z_t)
            z_preds.append(z_p)

            # Protrusion SNR: Mario inverse depth vs flanking background at same height
            inv_d = 1.0 / np.maximum(d_map, 1e-3)
            fg = float(np.median(inv_d[max(0, vi - 6) : min(240, vi + 7), max(0, ui - 5) : min(320, ui + 6)]))
            bg_l = inv_d[max(0, vi - 6) : min(240, vi + 7), max(0, ui - 42) : max(1, ui - 20)]
            bg_r = inv_d[max(0, vi - 6) : min(240, vi + 7), min(319, ui + 20) : min(320, ui + 42)]
            bg = np.concatenate([bg_l.ravel(), bg_r.ravel()])
            if len(bg) > 10:
                snr = (fg - float(np.median(bg))) / (float(np.std(bg)) + 1e-4)
                prot_snrs.append(snr)

        # Ground normal right beside Mario's feet (walkable ground sample)
        if not is_air and not is_fp and 30 <= u_f < 290 and 20 <= v_f < 225 and z_f > 180:
            uf, vf = int(round(u_f)), int(round(v_f))
            # Sample 18 px left & right of feet (actual walkable floor, avoiding Mario's shoes)
            for du in (-22, 22):
                ux = np.clip(uf + du, 4, 315)
                vy = np.clip(vf + 4, 4, 235)
                nv = n_map[vy - 2 : vy + 3, ux - 2 : ux + 3].mean(axis=(0, 1))
                nn = np.linalg.norm(nv)
                if nn > 0.2:
                    nv = nv / nn
                    up_dot = float(np.dot(nv, world_up_in_cam))
                    gnd_ny.append(up_dot)
                    gnd_deg.append(float(np.degrees(np.arccos(np.clip(up_dot, -1.0, 1.0)))))

        # Vertical wall sample in wall_blockage when Mario is blocked against stone castle wall!
        if clip_name == "wall_blockage" and t >= 52 and t < T - 1:
            # Sample stone castle wall directly ahead of Mario (80-150px above feet, centered on Mario)
            if 40 <= u_f < 280 and 60 <= v_f < 230:
                ux = int(round(u_f))
                for dv in (-55, -80):
                    vy = int(np.clip(v_f + dv, 10, 230))
                    nv = n_map[vy - 3 : vy + 4, ux - 6 : ux + 7].mean(axis=(0, 1))
                    nn = np.linalg.norm(nv)
                    if nn > 0.2:
                        nv = nv / nn
                        wall_ny.append(float(np.dot(nv, world_up_in_cam)))

    m["mario_z_spearman"] = spearman_r(np.array(z_gts), np.array(z_preds))
    if len(z_gts) >= 5:
        zg, zp = np.array(z_gts), np.array(z_preds)
        scale = np.median(zg / np.maximum(zp, 1e-4))
        m["mario_z_abs_rel"] = float(np.median(np.abs(zp * scale - zg) / zg))
    else:
        m["mario_z_abs_rel"] = float("nan")
    m["protrusion_snr"] = float(np.median(prot_snrs)) if prot_snrs else float("nan")
    m["ground_flat_deg"] = float(np.median(gnd_deg)) if gnd_deg else float("nan")
    m["ground_ny_med"] = float(np.median(gnd_ny)) if gnd_ny else float("nan")
    m["wall_ny_med"] = float(np.median(wall_ny)) if wall_ny else float("nan")
    m["_gnd_ny"] = gnd_ny
    m["_wall_ny"] = wall_ny

    # 2. 6-DoF Camera Pose metrics
    if pred["rel_R"] is not None:
        r1_errs, r5_errs, r10_errs = [], [], []
        y_gt, y_pr, p_gt, p_pr = [], [], [], []
        t5_cos, t5_gt_mag, t5_pr_mag = [], [], []

        for t in range(T - 1):
            R_gt_1 = R_gts[t + 1] @ R_gts[t].T
            R_pr_1 = pred["rel_R"][t].astype(np.float64)
            r1_errs.append(rot_angle_deg(R_pr_1 @ R_gt_1.T))
            yg, pg = rel_yaw_pitch_deg(R_gt_1)
            yp, pp = rel_yaw_pitch_deg(R_pr_1)
            y_gt.append(yg); y_pr.append(yp)
            p_gt.append(pg); p_pr.append(pp)

        R_abs = pred["R_abs"].astype(np.float64)
        C_abs = pred["C_abs"].astype(np.float64)
        for k, err_list in [(5, r5_errs), (10, r10_errs)]:
            for t in range(T - k):
                R_gt_k = R_gts[t + k] @ R_gts[t].T
                R_pr_k = R_abs[t + k] @ R_abs[t].T
                err_list.append(rot_angle_deg(R_pr_k @ R_gt_k.T))

        for t in range(T - 5):
            dC_gt = R_gts[t] @ (C_gts[t + 5] - C_gts[t])
            dC_pr = R_abs[t] @ (C_abs[t + 5] - C_abs[t])
            gn = float(np.linalg.norm(dC_gt))
            pn = float(np.linalg.norm(dC_pr))
            t5_gt_mag.append(gn)
            t5_pr_mag.append(pn)
            if gn > 120.0 and pn > 1e-6:
                t5_cos.append(float(np.dot(dC_gt, dC_pr) / (gn * pn)))

        m["rot1_med"] = float(np.median(r1_errs))
        m["rot1_p90"] = float(np.percentile(r1_errs, 90))
        m["rot5_med"] = float(np.median(r5_errs))
        m["rot10_med"] = float(np.median(r10_errs))
        m["yaw_r"] = pearson_r(np.array(y_gt), np.array(y_pr))
        m["pitch_r"] = pearson_r(np.array(p_gt), np.array(p_pr))
        m["trans5_cos"] = float(np.median(t5_cos)) if t5_cos else float("nan")
        m["trans5_mag_r"] = pearson_r(np.array(t5_gt_mag), np.array(t5_pr_mag))
    else:
        for k in ("rot1_med", "rot1_p90", "rot5_med", "rot10_med", "yaw_r", "pitch_r", "trans5_cos", "trans5_mag_r"):
            m[k] = float("nan")

    return m


# ---------------------------------------------------------------------------
# Visual Diagnostic Contact Sheets
# ---------------------------------------------------------------------------

def colorize_depth(d: np.ndarray, mask: np.ndarray) -> np.ndarray:
    inv = 1.0 / np.maximum(d, 1e-3)
    valid = inv[mask] if mask.any() else inv.ravel()
    lo, hi = np.percentile(valid, 2), np.percentile(valid, 98)
    v = np.clip((inv - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    # Turbo-like crisp colormap (near=bright yellow/red, mid=cyan/green, far=deep blue)
    r = np.clip(1.5 - abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - abs(4.0 * v - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    rgb[~mask] = 0.08
    return (rgb * 255).astype(np.uint8)


def colorize_normals_world(n_cam: np.ndarray, mask: np.ndarray, R_w2c: np.ndarray | None = None) -> np.ndarray:
    """Colorize normals: Green = horizontal walkable ground (up), Red/Blue = vertical walls/ledges."""
    if R_w2c is not None:
        # Transform camera normals to gravity-aligned world frame
        n = np.einsum("ij,hwj->hwi", R_w2c.T, n_cam)
    else:
        # Approximate gravity-up = -y in OpenCV camera frame
        n = np.stack([n_cam[..., 0], -n_cam[..., 1], -n_cam[..., 2]], axis=-1)
    # Map (-1..1) -> (0..255), emphasizing Y (up) in green!
    r = np.clip(np.abs(n[..., 0]) * 0.9 + 0.1, 0.0, 1.0)
    g = np.clip(n[..., 1], 0.0, 1.0)  # pure bright green = walkable horizontal ground!
    b = np.clip(np.abs(n[..., 2]) * 0.9 + 0.1, 0.0, 1.0)
    # Make walls vivid magenta/red-blue and ground vivid green
    rgb = np.stack([r * (1.0 - 0.7 * g), g, b * (1.0 - 0.7 * g)], axis=-1)
    rgb[~mask] = 0.1
    return (rgb * 255).astype(np.uint8)


def colorize_semantics_overlay(frame: np.ndarray, d: np.ndarray, n_cam: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pure-pixel 3D geometry classification overlay: green=walkable, red=wall, yellow=cliff edge."""
    # Estimate dominant ground up-axis purely from lower-half normals (NO telemetry!)
    low = n_cam[120:, :, :][mask[120:, :]]
    if len(low) > 50:
        cand = low[low[:, 1] < -0.5]
        up_cam = cand.mean(axis=0) if len(cand) > 30 else np.array([0.0, -1.0, 0.0])
        up_cam = up_cam / max(np.linalg.norm(up_cam), 1e-6)
    else:
        up_cam = np.array([0.0, -1.0, 0.0])
    up_dot = np.sum(n_cam * up_cam[None, None, :], axis=-1)
    walkable = mask & (up_dot > 0.72)
    wall = mask & (np.abs(up_dot) < 0.45)
    # Depth discontinuity cliff/ledge edges
    gx = np.abs(np.diff(np.log(np.maximum(d, 1e-3)), axis=1, prepend=np.log(np.maximum(d[:, :1], 1e-3))))
    gy = np.abs(np.diff(np.log(np.maximum(d, 1e-3)), axis=0, prepend=np.log(np.maximum(d[:1, :], 1e-3))))
    edge = mask & ((gx + gy) > 0.14)

    out = frame.astype(np.float32) * 0.55
    out[walkable] = out[walkable] * 0.5 + np.array([30, 220, 70]) * 0.5
    out[wall] = out[wall] * 0.5 + np.array([235, 55, 75]) * 0.5
    out[edge] = np.array([255, 235, 40])
    return np.clip(out, 0, 255).astype(np.uint8)


def save_model_visual(out_path: Path, model_name: str, samples: list[tuple[str, int, np.ndarray, dict]]):
    """Save 4-column visual inspection sheet: RGB | Depth | World Normals | Pure-Pixel 3D Geometry."""
    W, H, top = 240, 180, 18
    cols = 4
    rows = len(samples)
    canvas = Image.new("RGB", (cols * W, rows * (H + top)), (16, 16, 16))
    dr = ImageDraw.Draw(canvas)
    for r, (cname, t, fr, pred) in enumerate(samples):
        d = pred["depths"][t]
        n = pred["normals"][t]
        mk = pred["masks"][t]
        imgs = [
            fr,
            colorize_depth(d, mk),
            colorize_normals_world(n, mk, None),
            colorize_semantics_overlay(fr, d, n, mk),
        ]
        titles = [
            f"{cname[:12]} t{t} RGB",
            f"Depth (vfov={pred['vfov_deg'][t]:.1f})",
            "Normals (G=flat R/B=wall)",
            "Pure-Pixel Walk/Wall/Edge",
        ]
        for c, (im, title) in enumerate(zip(imgs, titles)):
            x0, y0 = c * W, r * (H + top)
            canvas.paste(Image.fromarray(im).resize((W, H)), (x0, y0 + top))
            dr.text((x0 + 4, y0 + 2), title, fill=(240, 240, 240))
    canvas.save(out_path, quality=92)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="runs/lab/G0-3d/20261213/dataset_v2")
    p.add_argument("--extra-orbit", default="runs/lab/G0-3d/20261213/dataset/orbit_and_castle.npz")
    p.add_argument("--out", default="runs/lab/G0-3d/20261213/bench")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--models", default="all", help="Comma-separated model names or 'all'")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    clip_names = ["walk_hills_bridge", "pure_cam_pan", "jump_and_ledge", "wall_blockage", "first_person_look"]
    clips = {}
    for cn in clip_names:
        d = np.load(Path(args.data) / f"{cn}.npz")
        clips[cn] = dict(frames=d["frames"], telem=d["telem"], pads=d["pads"])
    if Path(args.extra_orbit).exists():
        d = np.load(args.extra_orbit)
        clips["orbit_and_castle"] = dict(frames=d["frames"], telem=d["telem"], pads=d["pads"])

    # Representative visual inspection frames
    vis_spec = [
        ("walk_hills_bridge", 26),  # grass hill + castle + trees
        ("walk_hills_bridge", 64),  # cliff drop-off into moat water
        ("jump_and_ledge", 21),     # Mario mid-jump high above hills
        ("wall_blockage", 68),      # bridge wooden fence + stone castle wall
        ("wall_blockage", 81),      # stone wall + cliff + castle arch
        ("first_person_look", 28),  # C_UP look mode
    ]

    all_runners: list[BaseRunner] = [
        DepthAnythingV2Runner(),
        DA3Runner("depth-anything/DA3-SMALL", "da3_small_w2", window=2, hw=(238, 322)),
        DA3Runner("depth-anything/DA3-SMALL", "da3_small_w4", window=4, hw=(238, 322)),
        DA3Runner("depth-anything/DA3-BASE", "da3_base_w2", window=2, hw=(238, 322)),
        DA3Runner("depth-anything/DA3-BASE", "da3_base_w4", window=4, hw=(238, 322)),
        DA3Runner("depth-anything/DA3-LARGE", "da3_large_w2", window=2, hw=(238, 322)),
        MoGe2Runner("microsoft/moge-2-vits-normal", "moge2_vits_r4", resolution_level=4),
        MoGe2Runner("microsoft/moge-2-vits-normal", "moge2_vits_r9", resolution_level=9),
        MoGe2Runner("microsoft/moge-2-vitb-normal", "moge2_vitb_r4", resolution_level=4),
        MoGe2Runner("microsoft/moge-2-vitl-normal", "moge2_vitl_r4", resolution_level=4),
        StreamVGGTRunner("streamvggt_kv8", hw=(238, 322), max_kv_frames=8),
        StreamVGGTRunner("streamvggt_kv24", hw=(238, 322), max_kv_frames=24),
    ]
    if args.models != "all":
        want = set(args.models.split(","))
        all_runners = [r for r in all_runners if r.name in want]

    results = {}
    torch.zeros(1, device=device)
    print(f"Benchmarking {len(all_runners)} open-weight 3D models on {len(clips)} SM64 clips ({sum(len(c['frames']) for c in clips.values())} frames) on {device}\n", flush=True)

    for runner in all_runners:
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        runner.load(device)
        per_clip = {}
        vis_samples = []
        all_gnd_ny, all_wall_ny = [], []

        for cn, cdata in clips.items():
            pred = runner.run_clip(cdata["frames"])
            sc = score_clip(cn, cdata["frames"], cdata["telem"], cdata["pads"], pred)
            all_gnd_ny.extend(sc.pop("_gnd_ny"))
            all_wall_ny.extend(sc.pop("_wall_ny"))
            per_clip[cn] = sc
            for vcn, vt in vis_spec:
                if vcn == cn:
                    vis_samples.append((vcn, vt, cdata["frames"][vt], pred))

        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        save_model_visual(out_dir / f"vis_{runner.name}.jpg", runner.name, vis_samples)

        # Aggregate summary across clips
        def avg(key, subset=None):
            ks = subset if subset else list(per_clip.keys())
            vals = [per_clip[k][key] for k in ks if np.isfinite(per_clip[k][key])]
            return float(np.mean(vals)) if vals else float("nan")

        agg = dict(
            ms_p50=avg("ms_p50"),
            ms_p95=avg("ms_p95"),
            hz_p50=1000.0 / max(avg("ms_p50"), 1e-3),
            vram_gb=round(peak_gb, 2),
            vfov_pred=avg("vfov_pred"),
            vfov_err=avg("vfov_err"),
            mario_z_spearman=avg("mario_z_spearman"),
            mario_z_abs_rel=avg("mario_z_abs_rel"),
            protrusion_snr=avg("protrusion_snr"),
            ground_flat_deg=avg("ground_flat_deg"),
            walk_vs_wall_auc=roc_auc(np.array(all_gnd_ny), np.array(all_wall_ny)),
            rot1_med=avg("rot1_med"),
            rot1_p90=avg("rot1_p90"),
            rot5_med=avg("rot5_med"),
            rot10_med=avg("rot10_med"),
            yaw_r=avg("yaw_r"),
            pitch_r=avg("pitch_r"),
            fp_yaw_r=per_clip["first_person_look"]["yaw_r"],
            fp_pitch_r=per_clip["first_person_look"]["pitch_r"],
            pan_rot10=per_clip["pure_cam_pan"]["rot10_med"],
            trans5_cos=avg("trans5_cos"),
            trans5_mag_r=avg("trans5_mag_r"),
        )
        results[runner.name] = dict(summary=agg, per_clip=per_clip)
        print(
            f"{runner.name:18s} | {agg['ms_p50']:5.1f}ms (p95 {agg['ms_p95']:5.1f}, {agg['hz_p50']:5.1f}Hz, {agg['vram_gb']:4.2f}GB) "
            f"| vFOV={agg['vfov_pred']:4.1f} | Z_sp={agg['mario_z_spearman']:+.3f} SNR={agg['protrusion_snr']:4.2f} "
            f"| gnd={agg['ground_flat_deg']:4.1f}deg w/W_AUC={agg['walk_vs_wall_auc']:.3f} "
            f"| rot1={agg['rot1_med']:4.2f} rot10={agg['rot10_med']:5.2f} yaw_r={agg['yaw_r']:.3f} fp_p={agg['fp_pitch_r']:.3f} t5_cos={agg['trans5_cos']:+.3f}",
            flush=True,
        )
        runner.unload()

    (out_dir / "shootout.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved full results + visual sheets to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
