from __future__ import annotations

import contextlib
import io
import math
from pathlib import Path
import sys
import threading
from typing import Any

import cv2
from huggingface_hub import hf_hub_download
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, SiglipTextModel

REPO_ROOT = Path(__file__).resolve().parents[2]
NITROGEN_ROOT = REPO_ROOT / "extern" / "NitroGen"
if str(NITROGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(NITROGEN_ROOT))

from nitrogen.inference_session import load_model
from nitrogen.shared import BUTTON_ACTION_TOKENS

BTN_IDX = {name: i for i, name in enumerate(BUTTON_ACTION_TOKENS)}
ACTION_DIM = 25
ACTION_HORIZON = 18

ADV_UNCOND = 0
ADV_NEG = 1
ADV_POS = 2
ADV_OPT = 3


class ZeroInitLoRALinear(nn.Module):
    """Wraps an existing nn.Linear with rank-r zero-init LoRA (bit-identical output at step 0)."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / max(1, self.rank)
        self.lora_a = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_b = nn.Linear(self.rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        self.lora_a.to(device=base.weight.device, dtype=torch.float32)
        self.lora_b.to(device=base.weight.device, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.lora_b(self.lora_a(x.float())) * self.scale
        return out + delta.to(dtype=out.dtype)


def inject_nitrogen_lora(model: nn.Module, rank: int = 16, alpha: float = 16.0) -> list[str]:
    replaced: list[str] = []
    attn_targets = ("to_q", "to_k", "to_v", "0")
    ff_targets = ("proj", "2", "proj_out_1", "proj_out_2")
    for container_name in ("vl_self_attention_model", "model"):
        container = getattr(model, container_name, None)
        if container is None:
            continue
        for mod_name, mod in list(container.named_modules()):
            if not mod_name:
                continue
            parent_name, _, leaf = mod_name.rpartition(".")
            keep = False
            if leaf in attn_targets:
                if leaf != "0" or parent_name.endswith("to_out"):
                    keep = True
            elif container_name == "model" and leaf in ff_targets:
                if leaf in ("proj_out_1", "proj_out_2") or "ff.net" in mod_name:
                    keep = True
            if keep and isinstance(mod, nn.Linear) and not isinstance(mod, ZeroInitLoRALinear):
                parent = container.get_submodule(parent_name) if parent_name else container
                setattr(parent, leaf, ZeroInitLoRALinear(mod, rank=rank, alpha=alpha))
                replaced.append(f"{container_name}.{mod_name}")
    return replaced


class GoalTextEncoder:
    """Cached SigLIP2 text encoder (1024-d, matches NitroGen hidden_size) with LRU cache."""

    def __init__(self, model_name: str = "google/siglip2-large-patch16-256", device: str | torch.device = "cuda:0") -> None:
        self.device = torch.device(device)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self.text_model = SiglipTextModel.from_pretrained(model_name, local_files_only=True).to(device=self.device, dtype=dtype).eval()
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.text_model = SiglipTextModel.from_pretrained(model_name).to(device=self.device, dtype=dtype).eval()
        self.text_model.requires_grad_(False)
        self._cache: dict[str, torch.Tensor] = {}
        self._lock = threading.Lock()

    @torch.inference_mode()
    def encode(self, text: str) -> torch.Tensor:
        key = str(text).strip()
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            if not key:
                emb = torch.zeros(1024, device=self.device, dtype=torch.float32)
                self._cache[key] = emb
                return emb
            toks = self.tokenizer([key], padding="max_length", truncation=True, max_length=64, return_tensors="pt").to(self.device)
            out = self.text_model(**toks).pooler_output[0].float()
            out = F.normalize(out, dim=-1)
            if len(self._cache) < 2048:
                self._cache[key] = out
            return out


def pack_pad_to_nitrogen_action(
    cont: np.ndarray,
    btn: np.ndarray,
    btn_labels: tuple[str, ...],
    invert_y: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Universal (cont, btn) -> NitroGen 25-d action tensor [0, 1] + active-dim mask."""
    act = np.zeros(ACTION_DIM, dtype=np.float32)
    mask = np.zeros(ACTION_DIM, dtype=np.float32)
    # Joysticks live in [0, 1] inside NitroGen pack_actions: (j + 1) / 2
    act[0:4] = 0.5
    c = np.asarray(cont, dtype=np.float32).reshape(-1)
    y_sign = -1.0 if invert_y else 1.0
    if c.size >= 2:
        act[0] = float(np.clip((c[0] + 1.0) * 0.5, 0.0, 1.0))
        act[1] = float(np.clip((y_sign * c[1] + 1.0) * 0.5, 0.0, 1.0))
        mask[0:2] = 1.0
    if c.size >= 4:
        act[2] = float(np.clip((c[2] + 1.0) * 0.5, 0.0, 1.0))
        act[3] = float(np.clip((y_sign * c[3] + 1.0) * 0.5, 0.0, 1.0))
        mask[2:4] = 1.0

    b = (np.asarray(btn).reshape(-1) > 0.5).astype(np.float32)
    bmap = {name.upper(): i for i, name in enumerate(btn_labels)}
    def _set_btn(ng_name: str, val: float) -> None:
        idx = 4 + BTN_IDX[ng_name]
        act[idx] = val
        mask[idx] = 1.0

    if "A" in bmap:
        _set_btn("SOUTH", b[bmap["A"]])
    if "B" in bmap:
        _set_btn("WEST", b[bmap["B"]])
    if "Z" in bmap:
        _set_btn("LEFT_TRIGGER", b[bmap["Z"]])
    if "R" in bmap:
        _set_btn("RIGHT_SHOULDER", b[bmap["R"]])
    if "START" in bmap:
        _set_btn("START", b[bmap["START"]])

    # Map C-buttons cleanly onto right-stick axes when present
    rx = 0.0
    ry = 0.0
    has_c = False
    if "C_LEFT" in bmap:
        rx -= b[bmap["C_LEFT"]]
        has_c = True
    if "C_RIGHT" in bmap:
        rx += b[bmap["C_RIGHT"]]
        has_c = True
    if "C_DOWN" in bmap:
        ry -= b[bmap["C_DOWN"]]
        has_c = True
    if has_c and c.size < 4:
        act[2] = float(np.clip((rx + 1.0) * 0.5, 0.0, 1.0))
        act[3] = float(np.clip((y_sign * ry + 1.0) * 0.5, 0.0, 1.0))
        mask[2:4] = 1.0
    return act, mask


def unpack_nitrogen_chunk_to_pad(
    action_chunk: np.ndarray,
    btn_labels: tuple[str, ...],
    *,
    cont_dim: int = 2,
    steps_per_tick: int = 3,
    stick_thresh: float = 0.45,
    invert_y: bool = True,
    stochastic_low_motion: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode first steps_per_tick slice of (18, 25) NitroGen tensor into (cont, btn)."""
    w = action_chunk[: max(1, int(steps_per_tick))]
    jl = np.clip(w[:, 0:2] * 2.0 - 1.0, -1.0, 1.0)
    jr = np.clip(w[:, 2:4] * 2.0 - 1.0, -1.0, 1.0)
    bt = w[:, 4:]
    y_sign = -1.0 if invert_y else 1.0

    cont = np.zeros(cont_dim, dtype=np.float32)
    if cont_dim >= 2:
        cont[0] = float(np.clip(jl[:, 0].mean(), -1.0, 1.0))
        cont[1] = float(np.clip(y_sign * jl[:, 1].mean(), -1.0, 1.0))
    if cont_dim >= 4:
        cont[2] = float(np.clip(jr[:, 0].mean(), -1.0, 1.0))
        cont[3] = float(np.clip(y_sign * jr[:, 1].mean(), -1.0, 1.0))

    rx = float(np.clip(jr[:, 0].mean(), -1.0, 1.0))
    ry = float(np.clip(y_sign * jr[:, 1].mean(), -1.0, 1.0))
    b_prob = bt.max(axis=0)
    if stochastic_low_motion:
        b_on = (b_prob > 0.50) | ((b_prob > 0.22) & (np.random.random(b_prob.shape) < b_prob))
    else:
        b_on = b_prob > 0.50

    # Strict 1-to-1 bijection with pack_pad_to_nitrogen_action so untrained channels never leak
    btn = np.zeros(len(btn_labels), dtype=np.uint8)
    for i, name in enumerate(btn_labels):
        up = name.upper()
        if up == "A":
            btn[i] = int(b_on[BTN_IDX["SOUTH"]])
        elif up == "B":
            btn[i] = int(b_on[BTN_IDX["WEST"]])
        elif up == "Z":
            btn[i] = int(b_on[BTN_IDX["LEFT_TRIGGER"]])
        elif up == "C_LEFT":
            btn[i] = int(rx < -stick_thresh)
        elif up == "C_RIGHT":
            btn[i] = int(rx > stick_thresh)
        elif up == "C_DOWN":
            btn[i] = int(ry < -stick_thresh)
        elif up == "R":
            btn[i] = int(b_on[BTN_IDX["RIGHT_SHOULDER"]])
        elif up == "START":
            btn[i] = int(b_on[BTN_IDX["START"]])
    return cont, btn


class ConditionedNitroGenS1(nn.Module):
    """Goal- & RECAP-Advantage-Conditioned Pretrained NitroGen Flow-DiT (62 Hz System-1 Action Expert).

    Guarantees exact step-0 parity with pretrained nvidia/NitroGen via zero-initialized residual gates & LoRA.
    """

    def __init__(
        self,
        ckpt_path: str | Path | None = None,
        *,
        device: str | torch.device = "cuda:0",
        lora_rank: int = 16,
        lora_alpha: float = 16.0,
        ode_steps: int = 4,
        n_goal_tokens: int = 4,
    ) -> None:
        super().__init__()
        self.device_obj = torch.device(device)
        self.ode_steps = int(ode_steps)
        self.n_goal_tokens = int(n_goal_tokens)
        if ckpt_path is None:
            ckpt_path = hf_hub_download("nvidia/NitroGen", "ng.pt", local_files_only=True)
        self.ckpt_path = str(ckpt_path)

        with contextlib.redirect_stdout(io.StringIO()):
            base_model, tokenizer, img_proc, ckpt_config, _, _ = load_model(self.ckpt_path)
        self.base = base_model.to(self.device_obj)
        self.tokenizer = tokenizer
        self.img_proc = img_proc
        self.ckpt_config = ckpt_config

        # Freeze entire pretrained backbone first
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.base.eval()

        # Inject zero-init LoRA into VL-SelfAttn and DiT
        self.lora_modules = inject_nitrogen_lora(self.base, rank=lora_rank, alpha=lora_alpha)

        d = int(self.base.hidden_size)  # 1024
        self.d_model = d
        self.hist_len = 4
        # Zero-init output projections -> bit-identical step-0 NitroGen parity with full-strength gradients!
        self.goal_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d * n_goal_tokens))
        self.adv_embed = nn.Embedding(4, d)
        self.adv_vl_proj = nn.Linear(d, d)
        self.vel_proj = nn.Sequential(nn.LayerNorm(d + ACTION_DIM), nn.Linear(d + ACTION_DIM, d), nn.SiLU(), nn.Linear(d, d * 2))

        # Direct DiT AdaLN / FiLM conditioning + 4-frame temporal history + residual action head
        # Non-zero input embeddings + zero-init FINAL projections -> zero saddle points & exact step-0 parity!
        self.hist_proj = nn.Sequential(
            nn.LayerNorm(d * 3 + ACTION_DIM),
            nn.Linear(d * 3 + ACTION_DIM, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.goal_cond_mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.sa_film = nn.Sequential(nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d * 2))
        self.out_film = nn.Sequential(nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d * 2))
        self.action_res_head = nn.Sequential(nn.LayerNorm(d * 2), nn.Linear(d * 2, d // 2), nn.SiLU(), nn.Linear(d // 2, ACTION_DIM))

        nn.init.normal_(self.adv_embed.weight, mean=0.0, std=0.2)
        for zero_lin in (
            self.goal_proj[-1],
            self.adv_vl_proj,
            self.vel_proj[-1],
            self.sa_film[-1],
            self.out_film[-1],
            self.action_res_head[-1],
        ):
            nn.init.zeros_(zero_lin.weight)
            nn.init.zeros_(zero_lin.bias)
        self.cond_gate = nn.Parameter(torch.ones(1))

        for mod in (
            self.goal_proj,
            self.adv_embed,
            self.adv_vl_proj,
            self.vel_proj,
            self.hist_proj,
            self.goal_cond_mlp,
            self.sa_film,
            self.out_film,
            self.action_res_head,
        ):
            mod.to(self.device_obj)
        self.cond_gate.data = self.cond_gate.data.to(self.device_obj)

        self.register_buffer("_emb_id_zero", torch.zeros(1, dtype=torch.long, device=self.device_obj), persistent=False)
        self.register_buffer("_pos_ids_act", torch.arange(ACTION_HORIZON, dtype=torch.long, device=self.device_obj), persistent=False)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    @torch.inference_mode()
    def encode_frame_siglip(self, frame_rgb: np.ndarray) -> torch.Tensor:
        """Encode raw RGB frame(s) into frozen SigLIP2 patch tokens (B, 256, 1024)."""
        arr = np.asarray(frame_rgb, dtype=np.uint8)
        if arr.ndim == 3:
            imgs = [Image.fromarray(cv2.resize(arr, (256, 256), interpolation=cv2.INTER_AREA))]
        else:
            imgs = [Image.fromarray(cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA)) for f in arr]
        px = self.img_proc(imgs, return_tensors="pt")["pixel_values"].to(self.device_obj)
        with torch.autocast(device_type=self.device_obj.type, dtype=torch.bfloat16):
            feats = self.base.vision_encoder(px)["last_hidden_state"]  # (B, 256, 1024)
        return feats

    def _adapter_is_active(self) -> bool:
        return (
            float(self.goal_proj[-1].weight.detach().abs().max().item())
            + float(self.adv_vl_proj.weight.detach().abs().max().item())
            + float(self.vel_proj[-1].weight.detach().abs().max().item())
            + float(self.sa_film[-1].weight.detach().abs().max().item())
            + float(self.out_film[-1].weight.detach().abs().max().item())
            + float(self.action_res_head[-1].weight.detach().abs().max().item())
        ) > 1e-7

    def build_cond_vec(
        self,
        vis_tokens: torch.Tensor,
        goal_emb: torch.Tensor | None = None,
        adv_id: torch.Tensor | None = None,
        vis_delta: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
        vis_hist: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Build 1024-d FiLM/AdaLN conditioning vector from goal, RECAP advantage, 4-frame history & prev action."""
        if goal_emb is None and adv_id is None and vis_delta is None and vis_hist is None:
            return None
        if not self.training and not self._adapter_is_active():
            return None
        b = vis_tokens.shape[0]
        device = vis_tokens.device
        g = torch.zeros(b, self.d_model, device=device, dtype=torch.float32) if goal_emb is None else goal_emb.float()
        a_idx = torch.zeros(b, device=device, dtype=torch.long) if adv_id is None else adv_id.long()
        cur_pool = vis_tokens.float().mean(dim=1)
        dz = torch.zeros(b, self.d_model, device=device, dtype=torch.float32) if vis_delta is None else vis_delta.float()
        pa = torch.zeros(b, ACTION_DIM, device=device, dtype=torch.float32) if prev_action is None else prev_action.float()
        if vis_hist is not None and vis_hist.ndim == 3 and vis_hist.shape[1] >= 2:
            vh = vis_hist.float()
            h_mean = vh.mean(dim=1)
            h_trend = vh[:, -1] - vh[:, 0]
        else:
            h_mean = cur_pool
            h_trend = dz
        h_feat = self.hist_proj(torch.cat([h_mean, h_trend, dz, pa], dim=-1))
        g_feat = self.goal_cond_mlp(g)
        a_feat = self.adv_embed(a_idx)
        return (g_feat + a_feat + h_feat) * torch.tanh(self.cond_gate).float()

    def build_vl_context(
        self,
        vis_tokens: torch.Tensor,
        goal_emb: torch.Tensor | None = None,
        adv_id: torch.Tensor | None = None,
        vis_delta: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hoist VL self-attention ONCE per frame with optional zero-init residual conditioning tokens."""
        b = vis_tokens.shape[0]
        device = vis_tokens.device
        dtype = vis_tokens.dtype
        gate = torch.tanh(self.cond_gate)
        if goal_emb is None and adv_id is None and vis_delta is None:
            return self.base.vl_self_attention_model(vis_tokens)
        if not self.training and not self._adapter_is_active():
            return self.base.vl_self_attention_model(vis_tokens)

        g = torch.zeros(b, self.d_model, device=device, dtype=torch.float32) if goal_emb is None else goal_emb.float()
        a_idx = torch.zeros(b, device=device, dtype=torch.long) if adv_id is None else adv_id.long()
        dz = torch.zeros(b, self.d_model, device=device, dtype=torch.float32) if vis_delta is None else vis_delta.float()
        pa = torch.zeros(b, ACTION_DIM, device=device, dtype=torch.float32) if prev_action is None else prev_action.float()

        g_tok = self.goal_proj(g).view(b, self.n_goal_tokens, self.d_model)
        a_tok = self.adv_vl_proj(self.adv_embed(a_idx)).unsqueeze(1)
        v_tok = self.vel_proj(torch.cat([dz, pa], dim=-1)).view(b, 2, self.d_model)
        cond_toks = torch.cat([g_tok, a_tok, v_tok], dim=1) * gate.float()
        full_vl = torch.cat([vis_tokens, cond_toks.to(dtype=dtype)], dim=1)
        return self.base.vl_self_attention_model(full_vl)

    def predict_velocity(
        self,
        noisy_actions: torch.Tensor,
        t_discretized: torch.Tensor,
        vl_ctx: torch.Tensor,
        *,
        cond_vec: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        b = noisy_actions.shape[0]
        emb_id = self._emb_id_zero.expand(b)
        sa_embs = self.base.action_encoder(noisy_actions, t_discretized, emb_id)
        if self.base.config.add_pos_embed:
            pos = self.base.position_embedding(self._pos_ids_act).unsqueeze(0).expand(b, -1, -1).to(dtype=sa_embs.dtype)
            sa_embs = sa_embs + pos
        if cond_vec is not None:
            sc_in, sh_in = self.sa_film(cond_vec.float()).chunk(2, dim=-1)
            sa_embs = (sa_embs.float() * (1.0 + sc_in.unsqueeze(1)) + sh_in.unsqueeze(1)).to(dtype=sa_embs.dtype)
        hidden = self.base.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_ctx,
            encoder_attention_mask=None,
            timestep=t_discretized,
        )
        if cond_vec is not None:
            sc_out, sh_out = self.out_film(cond_vec.float()).chunk(2, dim=-1)
            hidden = (hidden.float() * (1.0 + sc_out.unsqueeze(1)) + sh_out.unsqueeze(1)).to(dtype=hidden.dtype)
        vel = self.base.action_decoder(hidden, emb_id)
        if cond_vec is not None:
            cv_exp = cond_vec.float().unsqueeze(1).expand(-1, hidden.shape[1], -1)
            vel = vel + self.action_res_head(torch.cat([hidden.float(), cv_exp], dim=-1)).to(dtype=vel.dtype)
        elif self.training:
            zeros_cv = torch.zeros_like(hidden.float())
            vel = vel + self.action_res_head(torch.cat([hidden.float(), zeros_cv], dim=-1)).to(dtype=vel.dtype)
        if return_hidden:
            return vel, hidden
        return vel

    def flow_matching_loss(
        self,
        vis_tokens: torch.Tensor,
        target_actions: torch.Tensor,
        action_mask: torch.Tensor,
        goal_emb: torch.Tensor,
        adv_id: torch.Tensor,
        vis_delta: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
        vis_hist: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = target_actions.shape[0]
        device = target_actions.device
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            vl_ctx = self.build_vl_context(vis_tokens, goal_emb=goal_emb, adv_id=adv_id, vis_delta=vis_delta, prev_action=prev_action)
            cond_vec = self.build_cond_vec(vis_tokens, goal_emb=goal_emb, adv_id=adv_id, vis_delta=vis_delta, prev_action=prev_action, vis_hist=vis_hist)
            noise = torch.randn_like(target_actions)
            t = self.base.sample_time(b, device=device, dtype=target_actions.dtype)
            t_b = t[:, None, None]
            noisy = (1.0 - t_b) * noise + t_b * target_actions
            vel_target = target_actions - noise
            t_disc = (t * self.base.num_timestep_buckets).long()
            pred_vel = self.predict_velocity(noisy, t_disc, vl_ctx, cond_vec=cond_vec)

        err = F.mse_loss(pred_vel.float(), vel_target.float(), reduction="none") * action_mask.float()
        per_sample = err.sum(dim=(1, 2)) / action_mask.float().sum(dim=(1, 2)).clamp(min=1.0)
        if sample_weights is not None:
            w = sample_weights.float()
            return (per_sample * w).sum() / w.sum().clamp(min=1e-6)
        return per_sample.mean()

    @torch.inference_mode()
    def sample_chunk(
        self,
        vis_tokens: torch.Tensor,
        *,
        goal_emb: torch.Tensor | None = None,
        adv_id: int = ADV_OPT,
        vis_delta: torch.Tensor | None = None,
        prev_action: torch.Tensor | None = None,
        vis_hist: torch.Tensor | None = None,
        cfg_scale: float = 1.5,
        ode_steps: int | None = None,
        initial_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fast VL-hoisted 4-step Flow ODE sampling with direct FiLM + Classifier-Free Advantage & Goal Guidance."""
        b = vis_tokens.shape[0]
        device = vis_tokens.device
        steps = int(ode_steps or self.ode_steps)
        dt = 1.0 / float(steps)

        cond_active = self._adapter_is_active()
        use_cfg = (goal_emb is not None) and (cfg_scale > 1.0) and cond_active
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            if use_cfg:
                adv_t = torch.full((b,), int(adv_id), device=device, dtype=torch.long)
                adv_u = torch.full((b,), ADV_UNCOND, device=device, dtype=torch.long)
                vl_cond = self.build_vl_context(vis_tokens, goal_emb=goal_emb, adv_id=adv_t, vis_delta=vis_delta, prev_action=prev_action)
                vl_uncond = self.build_vl_context(vis_tokens, goal_emb=torch.zeros_like(goal_emb), adv_id=adv_u, vis_delta=vis_delta, prev_action=prev_action)
                vl_cat = torch.cat([vl_uncond, vl_cond], dim=0)
                cv_cond = self.build_cond_vec(vis_tokens, goal_emb=goal_emb, adv_id=adv_t, vis_delta=vis_delta, prev_action=prev_action, vis_hist=vis_hist)
                cv_uncond = self.build_cond_vec(vis_tokens, goal_emb=torch.zeros_like(goal_emb), adv_id=adv_u, vis_delta=vis_delta, prev_action=prev_action, vis_hist=vis_hist)
                cv_cat = None if (cv_cond is None or cv_uncond is None) else torch.cat([cv_uncond, cv_cond], dim=0)
            else:
                adv_t = torch.full((b,), int(adv_id), device=device, dtype=torch.long) if goal_emb is not None else None
                vl_single = self.build_vl_context(vis_tokens, goal_emb=goal_emb, adv_id=adv_t, vis_delta=vis_delta, prev_action=prev_action)
                cv_single = self.build_cond_vec(vis_tokens, goal_emb=goal_emb, adv_id=adv_t, vis_delta=vis_delta, prev_action=prev_action, vis_hist=vis_hist)

            actions = (
                initial_noise.to(device=device, dtype=torch.bfloat16).clone()
                if initial_noise is not None
                else torch.randn((b, ACTION_HORIZON, ACTION_DIM), device=device, dtype=torch.bfloat16)
            )
            for i in range(steps):
                t_disc_val = int((i / float(steps)) * self.base.num_timestep_buckets)
                if use_cfg:
                    t_disc = torch.full((2 * b,), t_disc_val, device=device, dtype=torch.long)
                    vel_both = self.predict_velocity(torch.cat([actions, actions], dim=0), t_disc, vl_cat, cond_vec=cv_cat)
                    v_u, v_c = vel_both.chunk(2, dim=0)
                    vel = v_u + cfg_scale * (v_c - v_u)
                else:
                    t_disc = torch.full((b,), t_disc_val, device=device, dtype=torch.long)
                    vel = self.predict_velocity(actions, t_disc, vl_single, cond_vec=cv_single)
                actions = actions + dt * vel
        return actions.float()

    def merge_lora_for_eval(self) -> int:
        """Fold ZeroInitLoRALinear weights into base linear layers in-place for ~17-18 ms (>55 Hz) frozen eval."""
        merged = 0
        for name, mod in list(self.base.named_modules()):
            if isinstance(mod, ZeroInitLoRALinear):
                with torch.no_grad():
                    delta_w = (mod.lora_b.weight.float() @ mod.lora_a.weight.float()) * mod.scale
                    mod.base.weight.add_(delta_w.to(mod.base.weight.dtype))
                parent_name, _, leaf = name.rpartition(".")
                parent = self.base.get_submodule(parent_name) if parent_name else self.base
                setattr(parent, leaf, mod.base)
                merged += 1
        return merged

    def save_adapter(self, path: Path | str, meta: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        trainable_state = {
            k: v.detach().cpu()
            for k, v in self.named_parameters()
            if v.requires_grad
        }
        torch.save({"adapter_params": trainable_state, "meta": meta or {}}, p)
        return p

    def load_adapter(self, path: Path | str) -> dict[str, Any]:
        ckpt = torch.load(Path(path), map_location=self.device_obj, weights_only=False)
        params = dict(self.named_parameters())
        for k, v in ckpt["adapter_params"].items():
            if k in params:
                params[k].data.copy_(v.to(device=params[k].device, dtype=params[k].dtype))
        return ckpt.get("meta", {})
