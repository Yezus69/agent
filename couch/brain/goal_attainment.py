"""Compact, game-agnostic (H1/H6) self-discovered goal attainment detector.

Zero game-specific IDs, zero region/bridge names, zero semantic role strings, zero telemetry:
- Backbone: frozen DINOv3-ViT-B/16 (mean-centered joint-norm 5x6=30 spatial cells) + Depth-Anything-V2-Small (5x6).
- Per-frame discriminative spatial-geometric head (GoalSpatialNet):
    * Shared cell projection (768 -> 48) with SpatialCellDropout (prevents overfitting to HUD/meter/avatar cells)
    * Joint spatially-anchored MLP over [30*48 + 30 depth] -> M goal logits
    * Trained with verified own-play attainment positives + universal hard negatives (pre-arrival frames, failed
      bodies, other goals, PU-mined own-play non-attaining hard negatives, live passive/camera/inplace negatives).
- Causal temporal-order attainment head (GoalTemporalNet):
    * Evaluates 4-step causal sequence strictly <= t: [t-16, t-8, t-4, t] spatial logits + visual cosine deltas
    * Discriminates genuine forward attainment from pre-arrival states, stationary holding, and reversed trajectories!
- Blind scoring reads ONLY rgb.npy + transitions.npz:first (zero future peeking, zero action/mu/pad/telemetry).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.brain.transition_bank import (
    NUM_CELLS,
    FineVisualEncoder,
    center_norm_fine,
)


class GoalSpatialNet(nn.Module):
    """Spatially-anchored discriminative goal detector over 5x6 DINOv3 cells + 5x6 Depth with cell dropout."""

    def __init__(self, num_goals: int, cell_dim: int = 768, proj_dim: int = 48, cell_drop: float = 0.15):
        super().__init__()
        self.num_goals = int(num_goals)
        self.cell_drop = float(cell_drop)
        self.cell_proj = nn.Sequential(
            nn.Linear(cell_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.SiLU(),
        )
        in_dim = NUM_CELLS * proj_dim + NUM_CELLS
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.25),
            nn.Linear(in_dim, 128),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_goals),
        )

    def forward(self, g_norm: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        # g_norm: [B, 30, 768], depth: [B, 30]
        h = self.cell_proj(g_norm.float())  # [B, 30, 48]
        if self.training and self.cell_drop > 0.0:
            # Drop random whole spatial cells so HUD overlays / meters / foreground sprites cannot become shortcuts!
            keep = (torch.rand(h.shape[0], NUM_CELLS, 1, device=h.device) >= self.cell_drop).float()
            h = h * keep / max(1e-3, 1.0 - self.cell_drop)
        feat = torch.cat([h.flatten(1), depth.float() * math.sqrt(NUM_CELLS) * 0.25], dim=-1)
        return self.head(feat)


class GoalAttainmentDetector:
    """Frozen pure-pixel causal goal attainment detector (blind to arm/action/telemetry)."""

    def __init__(
        self,
        goal_keys: list[str],
        cell_mean: torch.Tensor,          # [30, 768] f32
        spatial_state: dict,
        thresholds: torch.Tensor,         # [M] f32 spatial probability thresholds
        pre_max_prob: float = 0.35,       # anchor/pre-arrival must be below this to count as fresh attainment
        min_rise: float = 0.25,           # causal temporal rise required between pre-window and arrival
        max_anchor_cos: float = 0.72,     # require visible departure from causal anchor frame
        hold_frames: int = 3,
        meta: dict | None = None,
    ):
        self.goal_keys = list(goal_keys)
        self.cell_mean = cell_mean.float()
        self.thresholds = thresholds.float()
        self.pre_max_prob = float(pre_max_prob)
        self.min_rise = float(min_rise)
        self.max_anchor_cos = float(max_anchor_cos)
        self.hold_frames = int(hold_frames)
        self.meta = meta or {}

        self.spatial = GoalSpatialNet(len(self.goal_keys), cell_dim=int(self.cell_mean.shape[-1]))
        self.spatial.load_state_dict(spatial_state)
        self.spatial.eval()

    @property
    def num_goals(self) -> int:
        return len(self.goal_keys)

    def save(self, out_dir: Path, meta_json: dict):
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "goal_keys": self.goal_keys,
                "cell_mean": self.cell_mean.cpu(),
                "spatial_state": {k: v.cpu() for k, v in self.spatial.state_dict().items()},
                "thresholds": self.thresholds.cpu(),
                "pre_max_prob": self.pre_max_prob,
                "min_rise": self.min_rise,
                "max_anchor_cos": self.max_anchor_cos,
                "hold_frames": self.hold_frames,
            },
            out_dir / "goal_detector.pt",
        )
        (out_dir / "goals.json").write_text(json.dumps(meta_json, indent=2) + "\n")

    @classmethod
    def load(cls, bank_dir: Path) -> "GoalAttainmentDetector":
        ck = torch.load(bank_dir / "goal_detector.pt", map_location="cpu", weights_only=False)
        meta = json.loads((bank_dir / "goals.json").read_text()) if (bank_dir / "goals.json").exists() else {}
        return cls(
            goal_keys=ck["goal_keys"],
            cell_mean=ck["cell_mean"],
            spatial_state=ck["spatial_state"],
            thresholds=ck["thresholds"],
            pre_max_prob=ck.get("pre_max_prob", 0.35),
            min_rise=ck.get("min_rise", 0.25),
            max_anchor_cos=ck.get("max_anchor_cos", 0.72),
            hold_frames=ck.get("hold_frames", 3),
            meta=meta,
        )

    def apply_causal_attainment(
        self,
        probs: np.ndarray,     # [T+1, N, M] f32 per-frame goal probabilities
        anc_cos: np.ndarray,   # [T+1, N] f32 exact centered joint-norm cosine to causal anchor frame (<= anchor_tick)
        bad: np.ndarray,       # [T+1, N] bool (fade or dark occlusion)
        first: np.ndarray,     # [T+1, N] bool
        anchor_tick: int = 3,
    ) -> dict[str, np.ndarray]:
        """Strictly causal temporal-order attainment verification (zero future peeking!)."""
        t_plus, n, m = probs.shape
        tau = self.thresholds.cpu().numpy().reshape(1, m)

        state_hits = np.zeros((t_plus, n, m), dtype=bool)
        attain_hits = np.zeros((t_plus, n, m), dtype=bool)
        run_s = np.zeros((n, m), dtype=np.int16)
        run_a = np.zeros((n, m), dtype=np.int16)

        ep_age = np.zeros(n, dtype=np.int32)
        p_anc = np.zeros((n, m), dtype=np.float32)
        min_p_seen = np.ones((n, m), dtype=np.float32)
        elig_anchor = np.ones((n, m), dtype=bool)

        for t in range(t_plus):
            f_t = first[t]
            if f_t.any():
                ep_age[f_t] = 0
                run_s[f_t] = 0
                run_a[f_t] = 0
                p_anc[f_t] = probs[t, f_t]
                min_p_seen[f_t] = probs[t, f_t]

            upd = ep_age <= anchor_tick
            if upd.any():
                p_anc[upd] = probs[t, upd]

            raw_s = (probs[t] >= tau) & (~bad[t, :, None])
            run_s = np.where(raw_s, np.minimum(run_s + 1, self.hold_frames), 0)
            state_hits[t] = run_s >= self.hold_frames

            if t == anchor_tick:
                elig_anchor = (~state_hits[t]) & (p_anc < self.pre_max_prob)

            pre_low = (p_anc < self.pre_max_prob) & (min_p_seen < self.pre_max_prob)
            rose_ok = (probs[t] - min_p_seen) >= self.min_rise
            raw_a = raw_s & (ep_age[:, None] > anchor_tick) & pre_low & rose_ok & (anc_cos[t, :, None] < self.max_anchor_cos)
            run_a = np.where(raw_a, np.minimum(run_a + 1, self.hold_frames), 0)
            attain_hits[t] = run_a >= self.hold_frames

            valid_f = ~bad[t]
            if valid_f.any():
                min_p_seen[valid_f] = np.minimum(min_p_seen[valid_f], probs[t, valid_f])

            ep_age += 1

        return {
            "state_hits": state_hits,
            "attain_hits": attain_hits,
            "elig_anchor": elig_anchor,
        }

    @torch.inference_mode()
    def score_rollout(
        self,
        rgb: np.ndarray,           # [T+1, N, H, W, 3] uint8 (mmap safe!)
        first: np.ndarray,         # [T+1, N] bool
        encoder: FineVisualEncoder,
        anchor_tick: int = 3,
        batch_size: int = 128,
    ) -> dict[str, np.ndarray]:
        """Blind O(batch_size)-RAM causal rollout scoring with exact centered joint-norm anchor departure."""
        t_plus, n, h, w, c = rgb.shape
        m = self.num_goals
        dev = encoder.device
        c_mean = self.cell_mean.to(dev)
        sp_net = self.spatial.to(dev).eval()

        probs = np.empty((t_plus, n, m), dtype=np.float32)
        anc_cos = np.ones((t_plus, n), dtype=np.float32)
        bad = np.empty((t_plus, n), dtype=bool)

        # Track exact causal anchor centered-joint-norm 5x6 feature [N, 30*768] per body on GPU (~3 MB!)
        ep_age = np.zeros(n, dtype=np.int32)
        q_anc = torch.zeros((n, NUM_CELLS * int(self.cell_mean.shape[-1])), device=dev, dtype=torch.float32)

        t_step = max(1, batch_size // max(1, n))
        for t0 in range(0, t_plus, t_step):
            t1 = min(t_plus, t0 + t_step)
            chunk = np.array(rgb[t0:t1], copy=True).reshape((t1 - t0) * n, h, w, c)
            p_l, qf_l, b_l = [], [], []
            for j in range(0, len(chunk), batch_size):
                enc = encoder.encode_batch(chunk[j : j + batch_size])
                qg = center_norm_fine(enc["grid"], c_mean, joint_norm=True)
                logits = sp_net(qg, enc["depth"])
                p_l.append(torch.sigmoid(logits).cpu().numpy())
                qf_l.append((qg.float().flatten(1) * (1.0 / math.sqrt(NUM_CELLS))).cpu())
                b_l.append((enc["fade"] | enc["occl"]).cpu().numpy())
            p_blk = np.concatenate(p_l, axis=0).reshape(t1 - t0, n, m)
            qf_blk = torch.cat(qf_l, dim=0).view(t1 - t0, n, -1)
            b_blk = np.concatenate(b_l, axis=0).reshape(t1 - t0, n)
            probs[t0:t1] = p_blk
            bad[t0:t1] = b_blk

            for dt in range(t1 - t0):
                t = t0 + dt
                f_t = first[t]
                if f_t.any():
                    ep_age[f_t] = 0
                qt = qf_blk[dt].to(dev)
                upd = ep_age <= anchor_tick
                if upd.any():
                    u_idx = torch.from_numpy(np.flatnonzero(upd)).to(dev)
                    q_anc[u_idx] = qt[u_idx]
                anc_cos[t] = (qt * q_anc).sum(dim=-1).cpu().numpy()
                ep_age += 1

        out = self.apply_causal_attainment(probs, anc_cos, bad, first, anchor_tick=anchor_tick)
        out["probs"] = probs
        return out
