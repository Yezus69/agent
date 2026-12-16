from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.brain.nitrogen_s1 import ACTION_DIM, ACTION_HORIZON


class VJEPA2PhysicsTeacher:
    """Frozen pretrained facebook/vjepa2-vitl-fpc64-256 video-physics encoder (H2 developmental prior).

    Used offline during world-model distillation to align the fast <1 ms action-conditioned latent
    dynamics predictor with pretrained 3D video-physics motion representations (zero test-time overhead).
    """

    def __init__(
        self,
        model_name: str = "facebook/vjepa2-vitl-fpc64-256",
        device: str | torch.device = "cuda:0",
    ) -> None:
        from transformers import AutoModel

        self.model_name = model_name
        self.device = torch.device(device)
        try:
            self.model = AutoModel.from_pretrained(model_name, local_files_only=True, dtype=torch.bfloat16)
        except Exception:
            self.model = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16)
        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32).view(1, 1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32).view(1, 1, 3, 1, 1)

    @torch.inference_mode()
    def encode_clips(self, clips_rgb: np.ndarray) -> torch.Tensor:
        """Encode (B, T_clip, H, W, 3) uint8 RGB clips (T_clip >= 2, even) -> (B, 1024) normalized physics latents."""
        x = torch.from_numpy(np.ascontiguousarray(clips_rgb)).to(self.device, dtype=torch.float32) / 255.0
        # (B, T, H, W, 3) -> (B, T, 3, H, W)
        x = x.permute(0, 1, 4, 2, 3)
        b, t, c, h, w = x.shape
        if h != 256 or w != 256:
            x = F.interpolate(x.reshape(b * t, c, h, w), size=(256, 256), mode="bilinear", align_corners=False).reshape(b, t, c, 256, 256)
        x = (x - self.mean) / self.std
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            out = self.model(pixel_values_videos=x.to(torch.bfloat16))
        lat = out.last_hidden_state.float().mean(dim=1)  # (B, 1024)
        return F.normalize(lat, dim=-1)


class LatentWorldModel(nn.Module):
    """Fast (<1 ms) Action-Conditioned Latent World Model aligned with V-JEPA 2 video physics.

    Predicts future SigLIP2 state z_{t+horizon}, V-JEPA 2 physics embedding e_{t+horizon},
    and direct action-conditioned value delta dV(h_t, a_t, g) for real-time best-of-M latent MPC
    over ConditionedNitroGenS1 candidate action chunks.
    """

    def __init__(
        self,
        vis_dim: int = 1024,
        goal_dim: int = 1024,
        action_dim: int = ACTION_DIM,
        action_horizon: int = ACTION_HORIZON,
        hist_len: int = 4,
        d_model: int = 512,
        horizon_ticks: int = 4,
    ) -> None:
        super().__init__()
        self.vis_dim = int(vis_dim)
        self.goal_dim = int(goal_dim)
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.hist_len = int(hist_len)
        self.d_model = int(d_model)
        self.horizon_ticks = int(horizon_ticks)

        self.vis_enc = nn.Sequential(
            nn.LayerNorm(vis_dim * 2),
            nn.Linear(vis_dim * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.act_enc = nn.Sequential(
            nn.LayerNorm(action_dim * 3),
            nn.Linear(action_dim * 3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.goal_enc = nn.Sequential(
            nn.LayerNorm(goal_dim),
            nn.Linear(goal_dim, d_model),
            nn.SiLU(),
        )
        self.trunk = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Residual future SigLIP2 latent predictor z_{t+k} = z_t + delta_z
        self.next_vis_head = nn.Linear(d_model, vis_dim)
        # Auxiliary V-JEPA 2 physics latent alignment head (distills video-physics dynamics into trunk!)
        self.vjepa_head = nn.Linear(d_model, vis_dim)
        # Goal-conditioned imagined advantage / return-gain head
        self.val_delta_head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        nn.init.zeros_(self.next_vis_head.weight)
        nn.init.zeros_(self.next_vis_head.bias)

    def _summarize_action(self, action_chunk: torch.Tensor) -> torch.Tensor:
        """Summarize (B, H, A) chunk into early/mid/late action stats (B, 3*A)."""
        h = action_chunk.shape[1]
        a1 = action_chunk[:, : max(1, h // 3)].mean(dim=1)
        a2 = action_chunk[:, max(1, h // 3) : max(2, (2 * h) // 3)].mean(dim=1)
        a3 = action_chunk[:, max(2, (2 * h) // 3) :].mean(dim=1)
        return torch.cat([a1, a2, a3], dim=-1)

    def forward(
        self,
        vis_hist: torch.Tensor,
        action_chunk: torch.Tensor,
        goal_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        vis_hist: (B, 4, 1024)
        action_chunk: (B, 18, 25)
        goal_emb: (B, 1024)
        returns: (pred_next_vis (B, 1024), pred_vjepa (B, 1024), pred_adv (B,))
        """
        z_cur = vis_hist[:, -1].float()
        dz = (vis_hist[:, -1] - vis_hist[:, 0]).float() if vis_hist.shape[1] > 1 else torch.zeros_like(z_cur)
        v_feat = self.vis_enc(torch.cat([z_cur, dz], dim=-1))
        a_feat = self.act_enc(self._summarize_action(action_chunk.float()))
        h = self.trunk(torch.cat([v_feat, a_feat], dim=-1))
        pred_next_vis = z_cur + self.next_vis_head(h)
        pred_vjepa = F.normalize(self.vjepa_head(h), dim=-1)
        g_feat = self.goal_enc(goal_emb.float())
        pred_adv = self.val_delta_head(torch.cat([h, g_feat], dim=-1)).squeeze(-1)
        return pred_next_vis, pred_vjepa, pred_adv

    @torch.inference_mode()
    def score_candidates(
        self,
        vis_hist: torch.Tensor,
        action_chunks: torch.Tensor,
        goal_emb: torch.Tensor,
        vnet: nn.Module | None = None,
        adv_weight: float = 0.65,
    ) -> torch.Tensor:
        """Score M candidate action chunks (M, 18, 25) in <1 ms via imagined next state + DistributionalValueNet."""
        m = action_chunks.shape[0]
        vh = vis_hist.expand(m, -1, -1) if vis_hist.shape[0] == 1 else vis_hist
        ge = goal_emb.expand(m, -1) if goal_emb.shape[0] == 1 else goal_emb
        pred_next_vis, _, pred_adv = self.forward(vh, action_chunks, ge)
        if vnet is None:
            return pred_adv
        next_hist = torch.cat([vh[:, 1:], pred_next_vis.unsqueeze(1)], dim=1)
        v_next = vnet.expected_value(next_hist, ge)
        return (1.0 - adv_weight) * v_next + adv_weight * pred_adv

    def save(self, path: str | Path, meta: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "config": {
                    "vis_dim": self.vis_dim,
                    "goal_dim": self.goal_dim,
                    "action_dim": self.action_dim,
                    "action_horizon": self.action_horizon,
                    "hist_len": self.hist_len,
                    "d_model": self.d_model,
                    "horizon_ticks": self.horizon_ticks,
                },
                "meta": meta or {},
            },
            p,
        )
        return p

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cuda:0") -> "LatentWorldModel":
        ckpt = torch.load(Path(path), map_location=device, weights_only=False)
        model = cls(**ckpt["config"]).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model


@dataclass
class WorldModelTrainConfig:
    steps: int = 1200
    batch_size: int = 64
    lr: float = 3e-4
    horizon_ticks: int = 4
    vjepa_samples: int = 512
    vjepa_weight: float = 0.35
    adv_weight: float = 0.50
    grad_clip: float = 1.0


def _decode_jpg(buf: bytes) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def train_vjepa_world_model(
    bank: Any,
    wm: LatentWorldModel,
    *,
    cfg: WorldModelTrainConfig | None = None,
    use_vjepa_teacher: bool = True,
    device: str | torch.device = "cuda:0",
) -> dict[str, float]:
    """Train LatentWorldModel on own-experience bank with frozen V-JEPA 2 video-physics distillation."""
    from couch.brain.recap_trainer import build_action_chunks

    cfg = cfg or WorldModelTrainConfig()
    dev = torch.device(device)
    wm.to(dev)
    k = int(cfg.horizon_ticks)

    # Pre-cache chunks & optionally extract frozen V-JEPA 2 temporal-physics latents for sampled clips
    chunks_map = {ep.ep_id: build_action_chunks(ep.actions_ng) for ep in bank.episodes if ep.num_ticks > k + 2}
    valid_eps = [ep for ep in bank.episodes if ep.ep_id in chunks_map and ep.returns is not None]
    if not valid_eps:
        return {"wm_loss": 0.0, "vis_cos": 0.0, "vjepa_cos": 0.0, "adv_mse": 0.0}

    rng = np.random.default_rng(42)
    vjepa_targets: dict[tuple[int, int], np.ndarray] = {}
    if use_vjepa_teacher and cfg.vjepa_samples > 0:
        jpg_eps = [ep for ep in valid_eps if ep.frames_jpg and len(ep.frames_jpg) >= ep.num_ticks]
        if jpg_eps:
            teacher = VJEPA2PhysicsTeacher(device=dev)
            pairs: list[tuple[Any, int]] = []
            for _ in range(int(cfg.vjepa_samples)):
                ep = jpg_eps[int(rng.integers(0, len(jpg_eps)))]
                t = int(rng.integers(0, ep.num_ticks - k - 1))
                pairs.append((ep, t))
            bs = 16
            for i in range(0, len(pairs), bs):
                batch_p = pairs[i : i + bs]
                clips = []
                for ep, t in batch_p:
                    # 4-frame tubelet starting at t+k to capture future physical motion
                    t0 = min(ep.num_ticks - 1, t + k)
                    idxs = [min(ep.num_ticks - 1, max(0, t0 - 2 + d)) for d in range(4)]
                    clips.append(np.stack([_decode_jpg(ep.frames_jpg[idx]) for idx in idxs], axis=0))
                lat = teacher.encode_clips(np.stack(clips, axis=0)).cpu().numpy().astype(np.float16)
                for j, (ep, t) in enumerate(batch_p):
                    vjepa_targets[(ep.ep_id, t)] = lat[j]
            del teacher
            torch.cuda.empty_cache()

    vjepa_keys = list(vjepa_targets.keys())
    ep_by_id = {ep.ep_id: ep for ep in valid_eps}
    opt = torch.optim.AdamW(wm.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.steps), eta_min=cfg.lr * 0.1)

    wm.train()
    tot_losses, vis_coss, vj_coss, adv_mses = [], [], [], []
    h_len = wm.hist_len

    for _ in range(int(cfg.steps)):
        vh_b, act_b, goal_b, next_v_b, adv_b, vj_b, vj_mask_b = [], [], [], [], [], [], []
        n_vj = min(cfg.batch_size // 3, len(vjepa_keys)) if vjepa_keys else 0
        n_rand = cfg.batch_size - n_vj

        chosen: list[tuple[Any, int, bool]] = []
        if n_vj > 0:
            for idx in rng.integers(0, len(vjepa_keys), size=n_vj):
                eid, t = vjepa_keys[int(idx)]
                chosen.append((ep_by_id[eid], t, True))
        for _ in range(n_rand):
            ep = valid_eps[int(rng.integers(0, len(valid_eps)))]
            t = int(rng.integers(0, ep.num_ticks - k))
            chosen.append((ep, t, (ep.ep_id, t) in vjepa_targets))

        for ep, t, has_vj in chosen:
            h_idxs = [max(0, t - h_len + 1 + d) for d in range(h_len)]
            vh_b.append(ep.vis_pooled[h_idxs].astype(np.float32))
            act_b.append(chunks_map[ep.ep_id][t])
            goal_b.append(ep.goal_emb.astype(np.float32))
            next_v_b.append(ep.vis_pooled[min(ep.num_ticks - 1, t + k)].astype(np.float32))
            # Direct target: advantage when available, else return gain
            if ep.advantages is not None:
                adv_b.append(float(ep.advantages[t]))
            else:
                adv_b.append(float(ep.returns[min(ep.num_ticks - 1, t + k)] - ep.returns[t]))
            if has_vj:
                vj_b.append(vjepa_targets[(ep.ep_id, t)].astype(np.float32))
                vj_mask_b.append(1.0)
            else:
                vj_b.append(np.zeros(wm.vis_dim, dtype=np.float32))
                vj_mask_b.append(0.0)

        vh_t = torch.from_numpy(np.stack(vh_b)).to(dev)
        act_t = torch.from_numpy(np.stack(act_b)).to(dev)
        goal_t = torch.from_numpy(np.stack(goal_b)).to(dev)
        next_v_t = torch.from_numpy(np.stack(next_v_b)).to(dev)
        adv_t = torch.tensor(adv_b, device=dev, dtype=torch.float32)
        vj_t = torch.from_numpy(np.stack(vj_b)).to(dev)
        vj_m = torch.tensor(vj_mask_b, device=dev, dtype=torch.float32)

        pred_nv, pred_vj, pred_adv = wm(vh_t, act_t, goal_t)
        vis_mse = F.smooth_l1_loss(pred_nv, next_v_t)
        vis_cos = F.cosine_similarity(pred_nv, next_v_t, dim=-1).mean()
        adv_loss = F.smooth_l1_loss(pred_adv, adv_t)
        loss = vis_mse + (1.0 - vis_cos) + cfg.adv_weight * adv_loss
        if float(vj_m.sum().item()) > 0.5:
            vj_cos_vec = F.cosine_similarity(pred_vj, vj_t, dim=-1)
            vj_loss = ((1.0 - vj_cos_vec) * vj_m).sum() / vj_m.sum().clamp(min=1.0)
            loss = loss + cfg.vjepa_weight * vj_loss
            vj_coss.append(float(((vj_cos_vec * vj_m).sum() / vj_m.sum().clamp(min=1.0)).item()))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()

        tot_losses.append(float(loss.item()))
        vis_coss.append(float(vis_cos.item()))
        adv_mses.append(float(adv_loss.item()))

    wm.eval()
    return {
        "wm_loss": float(np.mean(tot_losses)) if tot_losses else 0.0,
        "vis_cos": float(np.mean(vis_coss)) if vis_coss else 0.0,
        "vjepa_cos": float(np.mean(vj_coss)) if vj_coss else 0.0,
        "adv_mse": float(np.mean(adv_mses)) if adv_mses else 0.0,
        "vjepa_clips": float(len(vjepa_targets)),
    }


class EnsembleLatentWorldModel(nn.Module):
    """K-member V-JEPA 2 aligned LatentWorldModel ensemble with exact epistemic uncertainty for offline LCB imagination."""

    def __init__(self, k_members: int = 3, **wm_kwargs: Any) -> None:
        super().__init__()
        self.k_members = max(2, int(k_members))
        self.wm_kwargs = dict(wm_kwargs)
        self.members = nn.ModuleList([LatentWorldModel(**wm_kwargs) for _ in range(self.k_members)])

    def predict_with_uncertainty(
        self,
        vis_hist: torch.Tensor,
        action_chunk: torch.Tensor,
        goal_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (mean_next_vis (B, 1024), epistemic_std (B,), mean_pred_adv (B,))."""
        nvs, advs = [], []
        for m in self.members:
            nv, _, pa = m(vis_hist, action_chunk, goal_emb)
            nvs.append(nv)
            advs.append(pa)
        nv_stack = torch.stack(nvs, dim=0)  # (K, B, 1024)
        adv_stack = torch.stack(advs, dim=0)  # (K, B)
        mean_nv = nv_stack.mean(dim=0)
        # RMS disagreement across ensemble members in latent space + advantage disagreement
        vis_std = nv_stack.std(dim=0, unbiased=False).pow(2).mean(dim=-1).sqrt()
        adv_std = adv_stack.std(dim=0, unbiased=False)
        ep_std = vis_std + adv_std
        return mean_nv, ep_std, adv_stack.mean(dim=0)

    def save(self, path: str | Path, meta: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "k_members": self.k_members,
                "wm_kwargs": self.wm_kwargs,
                "state_dict": self.state_dict(),
                "meta": meta or {},
            },
            p,
        )
        return p

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cuda:0") -> "EnsembleLatentWorldModel":
        ckpt = torch.load(Path(path), map_location=device, weights_only=False)
        ens = cls(k_members=ckpt["k_members"], **ckpt["wm_kwargs"]).to(device)
        ens.load_state_dict(ckpt["state_dict"])
        ens.eval()
        return ens


def train_vjepa_ensemble(
    bank: Any,
    ens: EnsembleLatentWorldModel,
    *,
    cfg: WorldModelTrainConfig | None = None,
    use_vjepa_teacher: bool = True,
    device: str | torch.device = "cuda:0",
) -> dict[str, float]:
    """Train K=3 bootstrap LatentWorldModel members sharing one frozen V-JEPA 2 physics teacher pass."""
    cfg = cfg or WorldModelTrainConfig()
    stats_list: list[dict[str, float]] = []
    for k_i, member in enumerate(ens.members):
        sub_cfg = WorldModelTrainConfig(
            steps=max(200, cfg.steps // 2) if k_i > 0 else cfg.steps,
            batch_size=cfg.batch_size,
            lr=cfg.lr,
            horizon_ticks=cfg.horizon_ticks,
            vjepa_samples=cfg.vjepa_samples if k_i == 0 else min(256, cfg.vjepa_samples),
            vjepa_weight=cfg.vjepa_weight,
            adv_weight=cfg.adv_weight,
            grad_clip=cfg.grad_clip,
        )
        st = train_vjepa_world_model(
            bank,
            member,
            cfg=sub_cfg,
            use_vjepa_teacher=use_vjepa_teacher and (k_i == 0),
            device=device,
        )
        stats_list.append(st)
    ens.eval()
    return {
        "wm_loss": float(np.mean([s["wm_loss"] for s in stats_list])),
        "vis_cos": float(np.mean([s["vis_cos"] for s in stats_list])),
        "vjepa_cos": float(stats_list[0].get("vjepa_cos", 0.0)),
        "adv_mse": float(np.mean([s["adv_mse"] for s in stats_list])),
        "k_members": float(ens.k_members),
    }
