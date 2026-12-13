"""Pure-pixel (H1/H6) cross-launch visual outcome bank & blind causal judge.

Game-agnostic frozen perception (DINOv3-ViT-B/16 3x4 spatial grid + Depth-Anything-V2-Small 3x4 depth):
- Mean-centered & L2-normalized spatial DINOv3 cells (eliminates ViT mean-cone anisotropy so unrelated views
  score ~0.0 while same-place views score ~0.55-0.85 across any game).
- Trimmed spatial-cell cosine (top-9 of 12 cells) + normalized depth geometry -> HUD/overlay tolerant without
  any game-specific crop or telemetry.
- Multi-exemplar cross-launch prototypes (top-2 mean across distinct training launches) -> viewpoint tolerant
  while rejecting 1-launch outliers.
- Strictly causal multi-frame persistence (hold=3 frames [t-2, t-1, t], zero future peeking, zero fade matches).
- Blind scoring takes ONLY rgb.npy + first mask (never reads action, mu, pad, ready, or telemetry).
"""

from __future__ import annotations

import json
from pathlib import Path
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForDepthEstimation

DINO_NAME = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DEPTH_NAME = "depth-anything/Depth-Anything-V2-Small-hf"
GRID_H, GRID_W = 15, 20
CELL_H, CELL_W = 3, 4  # 12 spatial cells (each pools 5x5 patches)
DEPTH_HW = (210, 280)

_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def infer_controls_from_manual(
    game_name: str,
    buttons: list[str],
    qwen_url: str = "http://127.0.0.1:8792",
) -> dict[str, list[str]]:
    """H6 game-agnostic control classification inferred strictly from the game manual + adapter button list."""
    from couch.configs import load as load_cfg

    brief = load_cfg(game_name)["brief"]
    prompt = (
        f"Game manual:\n{brief}\n\n"
        f"Adapter buttons (in exact order): {list(buttons)}\n"
        "Which buttons ONLY affect camera/view (do not move/jump/attack/pause), and which buttons are non-camera gameplay/meta actions? "
        "Answer ONLY JSON: {\"view_buttons\": [...], \"action_meta_buttons\": [...]}"
    )
    payload = json.dumps(
        {
            "model": "Qwen/Qwen4-35B-A3B-FP8",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 120,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(f"{qwen_url}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        txt = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()
    i0, i1 = txt.find("{"), txt.rfind("}")
    parsed = json.loads(txt[i0 : i1 + 1])
    bset = set(buttons)
    view = [b for b in parsed.get("view_buttons", []) if b in bset]
    act = [b for b in parsed.get("action_meta_buttons", []) if b in bset]
    # Any button not explicitly listed as view defaults to action_meta for conservative camera-challenge filtering
    for b in buttons:
        if b not in view and b not in act:
            act.append(b)
    return {"view_buttons": view, "action_meta_buttons": act}


def is_fade_frames(frames: np.ndarray) -> np.ndarray:
    """Pure-pixel fade/black/white/blank frame detector (shape [..., H, W, 3] -> [...] bool)."""
    lum = frames.mean(axis=(-3, -2, -1))
    std = frames.std(axis=(-3, -2, -1))
    return (lum < 14.0) | (lum > 232.0) | (std < 18.0)


def is_occluded_frames(frames: np.ndarray, dark_thresh: float = 20.0, frac_thresh: float = 0.42) -> np.ndarray:
    """Pure-pixel camera-clipped-in-object/dark-occlusion detector (H6 general)."""
    pix_lum = frames.mean(axis=-1)
    dark_frac = (pix_lum < dark_thresh).mean(axis=(-2, -1))
    return dark_frac > frac_thresh


def center_normalize_grid(grid: torch.Tensor, cell_mean: torch.Tensor | None) -> torch.Tensor:
    """Mean-center and L2-normalize [..., 12, D] spatial grid cells."""
    g = grid.float()
    if cell_mean is not None:
        g = g - cell_mean.to(g.device, dtype=torch.float32)
    return F.normalize(g, dim=-1)


class BlindVisualEncoder:
    """Frozen H2-clean general visual encoder (independent of any learner projection/weights)."""

    def __init__(self, device: str | torch.device = "cuda:0"):
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.mean = _MEAN.to(self.device)
        self.std = _STD.to(self.device)
        self.dino = AutoModel.from_pretrained(DINO_NAME, dtype=self.dtype).to(self.device).eval().requires_grad_(False)
        self.depth = (
            AutoModelForDepthEstimation.from_pretrained(DEPTH_NAME, dtype=self.dtype)
            .to(self.device)
            .eval()
            .requires_grad_(False)
        )

    @torch.inference_mode()
    def encode_batch(self, frames: np.ndarray) -> dict[str, torch.Tensor]:
        """Encode [B, H, W, 3] uint8 frames -> grid [B, 12, 768] f16, depth_grid [B, 12] f32, depth_stats [B, 4] f32."""
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device, non_blocking=True)
        if x.ndim == 3:
            x = x[None]
        x_f = x.float()
        lum = x_f.mean(dim=(1, 2, 3))
        lum_std = x_f.std(dim=(1, 2, 3))
        is_fade = (lum < 14.0) | (lum > 232.0) | (lum_std < 18.0)

        x = x_f.permute(0, 3, 1, 2).div_(255.0)
        if tuple(x.shape[-2:]) != (240, 320):
            x = F.interpolate(x, (240, 320), mode="bilinear", align_corners=False)
        x_norm = (x - self.mean) / self.std

        x_dino = x_norm.to(self.dtype)
        d_all = self.dino(pixel_values=x_dino).last_hidden_state
        n_patches = GRID_H * GRID_W
        patches = d_all[:, -n_patches:, :].float()  # [B, 300, 768]
        cls_tok = F.normalize(d_all[:, 0, :].float(), dim=-1)
        p_map = patches.view(-1, GRID_H, GRID_W, patches.shape[-1]).permute(0, 3, 1, 2)  # [B, 768, 15, 20]
        g_map = F.adaptive_avg_pool2d(p_map, (CELL_H, CELL_W)).flatten(2).transpose(1, 2)  # [B, 12, 768]
        g_map = F.normalize(g_map, dim=-1)

        x_dep = F.interpolate(x_norm, DEPTH_HW, mode="bilinear", align_corners=False).to(self.dtype)
        dep_raw = self.depth(pixel_values=x_dep).predicted_depth.float()
        dep_15x20 = F.interpolate(dep_raw.unsqueeze(1), (GRID_H, GRID_W), mode="bilinear", align_corners=False).squeeze(1)
        flat_d = dep_15x20.flatten(1)
        d_mean = flat_d.mean(dim=-1, keepdim=True)
        d_std = flat_d.std(dim=-1, keepdim=True).clamp(min=1e-4)
        d_norm = ((dep_15x20 - d_mean.view(-1, 1, 1)) / d_std.view(-1, 1, 1)).unsqueeze(1)
        d_grid = F.adaptive_avg_pool2d(d_norm, (CELL_H, CELL_W)).flatten(1)  # [B, 12]
        d_grid = F.normalize(d_grid, dim=-1)

        center_disp = dep_15x20[:, 3:11, 5:15].mean(dim=(1, 2))
        upper_disp = dep_15x20[:, 1:6, 3:17].mean(dim=(1, 2))
        lower_disp = dep_15x20[:, 10:15, 3:17].mean(dim=(1, 2))
        openness = (lower_disp - upper_disp) / (d_std.squeeze(-1) + 1e-4)
        d_stats = torch.stack([d_mean.squeeze(-1), center_disp, upper_disp, openness], dim=-1)

        return {
            "grid": g_map.to(torch.float16),
            "cls": cls_tok.to(torch.float16),
            "depth_grid": d_grid.to(torch.float32),
            "depth_stats": d_stats.to(torch.float32),
            "fade": is_fade,
        }

    @torch.inference_mode()
    def encode_frames(self, frames: np.ndarray, batch_size: int = 128) -> dict[str, torch.Tensor]:
        m = len(frames)
        grids, clss, dgrids, dstats = [], [], [], []
        for i in range(0, m, batch_size):
            out = self.encode_batch(frames[i : i + batch_size])
            grids.append(out["grid"].cpu())
            clss.append(out["cls"].cpu())
            dgrids.append(out["depth_grid"].cpu())
            dstats.append(out["depth_stats"].cpu())
        return {
            "grid": torch.cat(grids, dim=0),
            "cls": torch.cat(clss, dim=0),
            "depth_grid": torch.cat(dgrids, dim=0),
            "depth_stats": torch.cat(dstats, dim=0),
        }


@torch.inference_mode()
def trimmed_spatial_depth_sim(
    q_grid_norm: torch.Tensor,  # [B, 12, D] already centered & L2-normalized!
    q_depth: torch.Tensor,      # [B, 12] L2-normalized
    p_grid_norm: torch.Tensor,  # [P, 12, D] already centered & L2-normalized!
    p_depth: torch.Tensor,      # [P, 12] L2-normalized
    trim_k: int = 9,
    depth_w: float = 0.15,
) -> torch.Tensor:
    """Compute [B, P] similarity using trimmed top-k spatial cells + depth geometry."""
    cell_cos = torch.einsum("bcd,pcd->bpc", q_grid_norm.float(), p_grid_norm.float())
    top_cos = torch.topk(cell_cos, k=min(trim_k, cell_cos.shape[-1]), dim=-1).values.mean(dim=-1)
    dep_cos = q_depth.float() @ p_depth.float().T
    return (1.0 - depth_w) * top_cos + depth_w * dep_cos


class OutcomeBank:
    """Frozen multi-exemplar cross-launch visual outcome bank + blind causal scorer."""

    def __init__(
        self,
        keys: list[str],
        proto_grid: torch.Tensor,      # [G, M, 12, 768] float16 (already centered & L2-normalized!)
        proto_depth: torch.Tensor,     # [G, M, 12] float32
        proto_valid: torch.Tensor,     # [G, M] bool
        thresholds: torch.Tensor,      # [G] float32
        cell_mean: torch.Tensor | None = None,  # [12, 768] float32 training cell mean
        hold_frames: int = 3,
        trim_k: int = 9,
        depth_w: float = 0.15,
        top_m: int = 2,
        meta: dict | None = None,
    ):
        self.keys = list(keys)
        self.proto_grid = proto_grid
        self.proto_depth = proto_depth
        self.proto_valid = proto_valid
        self.thresholds = thresholds.float()
        self.cell_mean = cell_mean.float() if cell_mean is not None else None
        self.hold_frames = int(hold_frames)
        self.trim_k = int(trim_k)
        self.depth_w = float(depth_w)
        self.top_m = int(top_m)
        self.meta = meta or {}

    @property
    def num_outcomes(self) -> int:
        return len(self.keys)

    def save(self, bank_dir: Path, outcomes_json: dict):
        bank_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "keys": self.keys,
                "proto_grid": self.proto_grid.cpu(),
                "proto_depth": self.proto_depth.cpu(),
                "proto_valid": self.proto_valid.cpu(),
                "thresholds": self.thresholds.cpu(),
                "cell_mean": self.cell_mean.cpu() if self.cell_mean is not None else None,
                "hold_frames": self.hold_frames,
                "trim_k": self.trim_k,
                "depth_w": self.depth_w,
                "top_m": self.top_m,
            },
            bank_dir / "bank.pt",
        )
        (bank_dir / "outcomes.json").write_text(json.dumps(outcomes_json, indent=2) + "\n")

    @classmethod
    def load(cls, bank_dir: Path) -> "OutcomeBank":
        ckpt = torch.load(bank_dir / "bank.pt", map_location="cpu", weights_only=False)
        meta = json.loads((bank_dir / "outcomes.json").read_text()) if (bank_dir / "outcomes.json").exists() else {}
        return cls(
            keys=ckpt["keys"],
            proto_grid=ckpt["proto_grid"],
            proto_depth=ckpt["proto_depth"],
            proto_valid=ckpt["proto_valid"],
            thresholds=ckpt["thresholds"],
            cell_mean=ckpt.get("cell_mean"),
            hold_frames=ckpt["hold_frames"],
            trim_k=ckpt["trim_k"],
            depth_w=ckpt["depth_w"],
            top_m=ckpt["top_m"],
            meta=meta,
        )

    def apply_causal_persistence(
        self,
        scores: np.ndarray,   # [T+1, N, G] float32
        fade: np.ndarray,     # [T+1, N] bool
        first: np.ndarray,    # [T+1, N] bool
    ) -> np.ndarray:
        """Strictly causal multi-frame persistence (hold_frames consecutive matches, zero future peeking)."""
        t_plus, n, g = scores.shape
        tau = self.thresholds.cpu().numpy().reshape(1, 1, g)
        raw = (scores >= tau) & (~fade[:, :, None])
        if self.hold_frames <= 1:
            return raw

        hits = np.zeros((t_plus, n, g), dtype=bool)
        run = np.zeros((n, g), dtype=np.int16)
        for t in range(t_plus):
            f_t = first[t]
            if f_t.any():
                run[f_t] = 0
            r_t = raw[t]
            run = np.where(r_t, np.minimum(run + 1, self.hold_frames), 0)
            hits[t] = run >= self.hold_frames
        return hits

    @torch.inference_mode()
    def score_rollout(
        self,
        rgb: np.ndarray,          # [T+1, N, H, W, 3] uint8 (may be disk mmap!)
        first: np.ndarray,        # [T+1, N] bool
        encoder: BlindVisualEncoder,
        batch_size: int = 128,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Blindly score an entire [T+1, N, H, W, 3] rollout in O(batch_size) RAM -> (hits, scores)."""
        t_plus, n, h, w, c = rgb.shape
        g_cnt, m_cnt = self.proto_grid.shape[:2]
        p_grid = self.proto_grid.view(g_cnt * m_cnt, CELL_H * CELL_W, -1).to(encoder.device)
        p_depth = self.proto_depth.view(g_cnt * m_cnt, -1).to(encoder.device)
        p_valid = self.proto_valid.to(encoder.device)
        c_mean = self.cell_mean.to(encoder.device) if self.cell_mean is not None else None
        k_use = min(self.top_m, m_cnt)
        valid_cnt = p_valid.sum(dim=-1).clamp(min=1, max=k_use).float()
        top_mask = torch.arange(k_use, device=encoder.device).view(1, 1, k_use) < valid_cnt.view(1, g_cnt, 1)

        scores = np.empty((t_plus, n, g_cnt), dtype=np.float32)
        fade = np.empty((t_plus, n), dtype=bool)
        # Stream time chunks so an 11 GB mmap NEVER materializes in CPU RAM!
        t_step = max(1, batch_size // max(1, n))
        for t0 in range(0, t_plus, t_step):
            t1 = min(t_plus, t0 + t_step)
            chunk = np.array(rgb[t0:t1], copy=True).reshape((t1 - t0) * n, h, w, c)
            # Sub-batch if n > batch_size
            sc_parts, fd_parts = [], []
            for j in range(0, len(chunk), batch_size):
                enc = encoder.encode_batch(chunk[j : j + batch_size])
                qg = center_normalize_grid(enc["grid"], c_mean)
                sim = trimmed_spatial_depth_sim(
                    qg, enc["depth_grid"], p_grid, p_depth, self.trim_k, self.depth_w
                ).view(-1, g_cnt, m_cnt)
                sim = sim.masked_fill(~p_valid.unsqueeze(0), -2.0)
                top_vals = torch.topk(sim, k=k_use, dim=-1).values
                sc = (top_vals * top_mask).sum(dim=-1) / valid_cnt.view(1, g_cnt)
                sc_parts.append(sc.cpu().numpy())
                fd_parts.append(enc["fade"].cpu().numpy())
            scores[t0:t1] = np.concatenate(sc_parts, axis=0).reshape(t1 - t0, n, g_cnt)
            fade[t0:t1] = np.concatenate(fd_parts, axis=0).reshape(t1 - t0, n)

        hits = self.apply_causal_persistence(scores, fade, first)
        return hits, scores
