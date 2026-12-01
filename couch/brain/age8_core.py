import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS
from couch.brain.world_model import RMSNorm, build_stick_table, encode_pad


class CausalBlock(nn.Module):
    def __init__(self, d=384, heads=6, dropout=0.1):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.n1 = RMSNorm(d)
        self.n2 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.qn = RMSNorm(self.dh)
        self.kn = RMSNorm(self.dh)
        self.drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q), self.kn(k)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.drop(self.proj(attn))
        x = x + self.drop(self.mlp(self.n2(x)))
        return x


class Age8Core(nn.Module):
    """Universal Day-1 -> Age-8 In-Context Visual-Motor Brain (Hazards 3–5).

    Operates directly on raw frozen V-JEPA 2 (last_4x4, delta_4x4) with NO game-specific PCA,
    so the exact same frozen weights transfer zero-shot to any 3D game from Frame 0.
    Uses a causal working-memory Transformer over the last `ctx` ticks (4.8 s at 10 Hz) to perform
    in-context control identification (2-5 s, zero gradient steps), blockage detection, alcove escape,
    3D navigation, and entity tracking.
    """

    def __init__(self, d=384, layers=6, heads=6, ctx=48, stick_n=CELLS, n_buttons=9, dropout=0.1):
        super().__init__()
        self.d = d
        self.ctx = ctx
        self.stick_n = stick_n
        self.n_buttons = n_buttons
        self.act_dim = 3 + n_buttons

        # Universal domain-invariant V-JEPA 2 spatial-temporal tokenizer (2x2 quadrants + global)
        # Takes last_4 (16, 1024) and delta_4 (16, 1024) -> L2-normalized 10x1024 spatial summary -> d
        self.vis_proj = nn.Sequential(
            nn.Linear(10 * 1024, d),
            RMSNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.act_in = nn.Sequential(nn.Linear(self.act_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.pos_emb = nn.Parameter(torch.randn(1, ctx, d) * 0.02)
        self.blocks = nn.ModuleList([CausalBlock(d=d, heads=heads, dropout=dropout) for _ in range(layers)])
        self.norm = RMSNorm(d)

        # Policy heads (universal controller pad)
        self.stick_head = nn.Linear(d, stick_n)
        self.btn_head = nn.Linear(d, n_buttons)

        # Physical & In-Context Control-ID auxiliary heads
        self.block_head = nn.Linear(d, 1)    # P(solidly blocked right now)
        self.ego_head = nn.Linear(d, 4)      # (actual_fwd, actual_lat, actual_dy, actual_dyaw)
        # In-context forward control-ID: given working memory h_t + ANY candidate action a -> predicted (v_fwd, v_lat, dyaw)
        self.ctrl_id_head = nn.Sequential(
            nn.Linear(d + self.act_dim, d),
            nn.SiLU(),
            nn.Linear(d, 3),
        )

    @staticmethod
    def summarize_vjepa(last_4, delta_4):
        """Convert V-JEPA 2 (..., 16, 1024) last & delta into L2-normalized domain-invariant (..., 10240).

        L2 normalization per spatial chunk removes game-specific scale/contrast drift so
        Proc3D, SM64, and ViZDoom sit in the exact same feature geometry zero-shot!
        """
        B_shape = last_4.shape[:-2]
        l_g = last_4.float().view(*B_shape, 4, 4, 1024)
        d_g = delta_4.float().view(*B_shape, 4, 4, 1024)
        parts = [
            F.normalize(l_g.mean(dim=(-3, -2)), dim=-1),
            F.normalize(l_g[..., :2, :2, :].mean(dim=(-3, -2)), dim=-1),
            F.normalize(l_g[..., :2, 2:, :].mean(dim=(-3, -2)), dim=-1),
            F.normalize(l_g[..., 2:, :2, :].mean(dim=(-3, -2)), dim=-1),
            F.normalize(l_g[..., 2:, 2:, :].mean(dim=(-3, -2)), dim=-1),
            F.normalize(d_g.mean(dim=(-3, -2)), dim=-1),
            F.normalize(d_g[..., :2, :2, :].mean(dim=(-3, -2)), dim=-1),
            F.normalize(d_g[..., :2, 2:, :].mean(dim=(-3, -2)), dim=-1),
            F.normalize(d_g[..., 2:, :2, :].mean(dim=(-3, -2)), dim=-1),
            F.normalize(d_g[..., 2:, 2:, :].mean(dim=(-3, -2)), dim=-1),
        ]
        return torch.cat(parts, dim=-1)

    def encode_seq(self, vis_seq, prev_act_seq):
        """vis_seq: (B, T, 10240), prev_act_seq: (B, T, act_dim) -> h: (B, T, D)."""
        T = vis_seq.shape[1]
        x = self.vis_proj(vis_seq) + self.act_in(prev_act_seq) + self.pos_emb[:, :T]
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def forward(self, vis_seq, prev_act_seq, query_act_seq=None):
        h = self.encode_seq(vis_seq, prev_act_seq)
        out = {
            "h": h,
            "stick": self.stick_head(h),
            "btn": self.btn_head(h),
            "blocked": self.block_head(h).squeeze(-1),
            "ego": self.ego_head(h),
        }
        if query_act_seq is not None:
            out["pred_effect"] = self.ctrl_id_head(torch.cat([h, query_act_seq], dim=-1))
        return out

    def predict_effect(self, h_last, act_vec):
        return self.ctrl_id_head(torch.cat([h_last, act_vec], dim=-1))


class Age8StreamState:
    """Sliding 4.8s causal working memory buffer for zero-shot real-time inference (H5)."""

    def __init__(self, n_envs, ctx=48, act_dim=12, device="cuda:0"):
        self.n = n_envs
        self.ctx = ctx
        self.device = torch.device(device)
        self.vis = torch.zeros(n_envs, ctx, 10 * 1024, device=self.device, dtype=torch.bfloat16)
        self.act = torch.zeros(n_envs, ctx, act_dim, device=self.device, dtype=torch.bfloat16)
        self.length = torch.zeros(n_envs, dtype=torch.long, device=self.device)
        self.stick_tab = build_stick_table(self.device)

    def reset(self, mask=None):
        if mask is None:
            self.vis.zero_()
            self.act.zero_()
            self.length.zero_()
        else:
            m = torch.as_tensor(mask, device=self.device, dtype=torch.bool)
            self.vis[m] = 0
            self.act[m] = 0
            self.length[m] = 0

    @torch.inference_mode()
    def step(self, model, last_4, delta_4, prev_pad, first=None, greedy=False, temp=0.6):
        if first is not None:
            self.reset(first)
        v_now = Age8Core.summarize_vjepa(last_4, delta_4).to(torch.bfloat16)
        # Pad action vector to model.act_dim if target game has fewer buttons (e.g., Doom 8 vs SM64 9!)
        a_raw = encode_pad(prev_pad.to(self.device), self.stick_tab)
        if a_raw.shape[-1] < model.act_dim:
            pad_z = torch.zeros(a_raw.shape[0], model.act_dim - a_raw.shape[-1], device=self.device)
            a_raw = torch.cat([a_raw, pad_z], dim=-1)
        elif a_raw.shape[-1] > model.act_dim:
            a_raw = a_raw[:, :model.act_dim]
        a_now = a_raw.to(torch.bfloat16)

        # Append to causal window (shift if full)
        full = self.length >= self.ctx
        if full.any():
            self.vis[full, :-1] = self.vis[full, 1:].clone()
            self.act[full, :-1] = self.act[full, 1:].clone()
            self.vis[full, -1] = v_now[full]
            self.act[full, -1] = a_now[full]
        if (~full).any():
            not_f = ~full
            idx_e = torch.nonzero(not_f, as_tuple=False).squeeze(-1)
            pos = self.length[idx_e]
            self.vis[idx_e, pos] = v_now[idx_e]
            self.act[idx_e, pos] = a_now[idx_e]
            self.length[idx_e] += 1

        max_l = int(self.length.max().item())
        with torch.autocast(self.device.type, torch.bfloat16):
            out = model(self.vis[:, :max_l], self.act[:, :max_l])
        last_idx = (self.length - 1).clamp(min=0)
        b_arange = torch.arange(self.n, device=self.device)
        h_last = out["h"][b_arange, last_idx].float()
        s_lg = out["stick"][b_arange, last_idx].float()
        b_lg = out["btn"][b_arange, last_idx].float()
        blk_p = torch.sigmoid(out["blocked"][b_arange, last_idx].float())
        ego = out["ego"][b_arange, last_idx].float()

        if greedy:
            s_pick = s_lg.argmax(-1)
            b_pick = (torch.sigmoid(b_lg) > 0.5).long()
        else:
            probs_s = (s_lg / max(0.1, temp)).softmax(-1)
            s_pick = torch.multinomial(probs_s, 1).squeeze(-1)
            b_pick = (torch.rand_like(b_lg) < torch.sigmoid(b_lg)).long()

        pad_out = torch.cat([s_pick[:, None], b_pick], dim=-1).to(torch.uint8)
        return pad_out, {"h": h_last, "blocked_prob": blk_p, "ego": ego, "stick_logits": s_lg, "btn_logits": b_lg}
