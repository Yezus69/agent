import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS
from couch.brain.vge.motor import RING, STILL, UNIT
from couch.brain.vge.field import GRID_H, GRID_W, dense_visual_goal_field

N_BINS = 65
BIN_MIN, BIN_MAX = -8.0, 8.0


def _make_xy_grid() -> torch.Tensor:
    xs = torch.linspace(0.5 / GRID_W, 1.0 - 0.5 / GRID_W, GRID_W)
    ys = torch.linspace(0.5 / GRID_H, 1.0 - 0.5 / GRID_H, GRID_H)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=0)


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(x.abs().clamp_max(12.0))


def two_hot_encode(y: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    y_c = y.clamp(float(bins[0]), float(bins[-1]))
    step = float(bins[1] - bins[0])
    pos = (y_c - bins[0]) / step
    lo = pos.floor().long().clamp(0, len(bins) - 2)
    hi = lo + 1
    w_hi = (pos - lo.float()).clamp(0.0, 1.0)
    w_lo = 1.0 - w_hi
    out = torch.zeros(*y.shape, len(bins), device=y.device, dtype=torch.float32)
    out.scatter_add_(-1, lo.unsqueeze(-1), w_lo.unsqueeze(-1))
    out.scatter_add_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1))
    return out


def two_hot_decode(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits.float(), dim=-1)
    return symexp((probs * bins.view(*([1] * (logits.ndim - 1)), -1)).sum(dim=-1))


def two_hot_loss(logits: torch.Tensor, target_raw: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    tgt = two_hot_encode(symlog(target_raw.float()), bins)
    return -(tgt * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)


class ReturnNet(nn.Module):
    """Room-Invariant 3D Visual Homing Controller (has_goal=1).

    Reads ONLY texture/room-invariant geometry:
      - Mean-centered DenseVisualGoalField (6ch: conf, dcol, drow, d_depth, goal_hm, diag_res)
      - Depth-Anything-V2 spatial map (4ch: d_n, gx, gy, dd)
      - Coordinate grid (2ch) + 8-d optical goal summary (incl. hm_x, hm_y, mean_dcol, mean_ddep)
    ZERO raw DINOv3 appearance and ZERO prev_act -> structurally immune to room OOD and prev_act
    copying; generalizes zero-shot from Courtyard sand to stone bridges, Castle Lobby, BoB & Bosses!
    """

    def __init__(self, n_buttons: int, ch: int = 48, h_dim: int = 192):
        super().__init__()
        self.n_buttons = int(n_buttons)
        self.h_dim = int(h_dim)
        self.register_buffer("xy_grid", _make_xy_grid())
        self.register_buffer("stick_unit", torch.from_numpy(UNIT.astype(np.float32)))

        # Input: goal_field(7) + depth(4) + xy(2) = 13 channels
        self.conv = nn.Sequential(
            nn.Conv2d(13, ch, 3, padding=1),
            nn.GroupNorm(6, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, stride=2, padding=1),  # 8x10
            nn.GroupNorm(6, ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(6, ch),
            nn.GELU(),
            nn.Conv2d(ch, 24, 1),
            nn.GELU(),
        )
        # Adaptive 3x4 spatial pool preserves crisp left/center/right & near/far geometry (12 * 24 = 288)
        self.in_gru = nn.Sequential(nn.Linear(24 * 12 + 10, h_dim), nn.LayerNorm(h_dim), nn.GELU())
        self.gru = nn.GRUCell(h_dim, h_dim)
        self.h_ln = nn.LayerNorm(h_dim)
        self.head_mlp = nn.Sequential(nn.Linear(h_dim + 10, 160), nn.LayerNorm(160), nn.GELU())
        self.stick_head = nn.Linear(160, CELLS)
        self.hold_head = nn.Linear(160, 1)
        self.btn_head = nn.Linear(160, self.n_buttons)

        nn.init.orthogonal_(self.stick_head.weight, gain=0.05)
        nn.init.zeros_(self.stick_head.bias)
        nn.init.zeros_(self.hold_head.weight)
        nn.init.constant_(self.hold_head.bias, 0.0)
        nn.init.orthogonal_(self.btn_head.weight, gain=0.05)
        nn.init.constant_(self.btn_head.bias, -3.5)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(int(batch_size), self.h_dim, device=device, dtype=torch.float32)

    def forward(
        self,
        goal_field: torch.Tensor,
        goal_summary: torch.Tensor,
        depth_map: torch.Tensor,
        h_prev: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b = goal_field.shape[0]
        xy = self.xy_grid.unsqueeze(0).expand(b, -1, -1, -1)
        dep = depth_map.float()
        if self.training:
            dep = dep * (torch.rand(b, 1, 1, 1, device=dep.device) > 0.55).float()
        x = torch.cat([goal_field.float(), dep, xy], dim=1)
        sp = F.adaptive_avg_pool2d(self.conv(x), (3, 4)).flatten(1)
        gs = goal_summary.float()
        g_in = self.in_gru(torch.cat([sp, gs], dim=-1))
        h_next = self.h_ln(self.gru(g_in, h_prev.float()) + g_in)
        feat = self.head_mlp(torch.cat([h_next, gs], dim=-1))
        return {
            "stick_logits": self.stick_head(feat),
            "hold_logit": self.hold_head(feat).squeeze(-1).clamp(-3.0, 1.35),
            "btn_logits": self.btn_head(feat),
            "h_next": h_next,
        }


class VgeNet(nn.Module):
    """Unified Visual Go-Explore Architecture:
      1. self.ret  (ReturnNet): Room-invariant 3D visual homing (has_goal=1) -> Return-to-Frontier.
      2. Main trunk (Autonomous Policy + Dual Two-Hot Critics, has_goal=0): Full 15x20 DINOv3 + dp +
         Depth + 384-d Residual LayerNorm GRU -> runs standalone at frozen RT test time (zero chains, zero VLM!).
    """

    def __init__(self, n_buttons: int, d_dino: int = 768, ch: int = 96, h_dim: int = 384, mem_dim: int = 8):
        super().__init__()
        self.n_buttons = int(n_buttons)
        self.d_dino = int(d_dino)
        self.ch = int(ch)
        self.h_dim = int(h_dim)
        self.mem_dim = int(mem_dim)

        self.ret = ReturnNet(n_buttons=n_buttons, ch=48, h_dim=192)

        self.register_buffer("xy_grid", _make_xy_grid())
        self.register_buffer("bins", torch.linspace(BIN_MIN, BIN_MAX, N_BINS, dtype=torch.float32))
        self.register_buffer("stick_unit", torch.from_numpy(UNIT.astype(np.float32)))
        self.register_buffer("stick_ring", torch.from_numpy(RING.astype(np.int64)))

        self.proj_p = nn.Sequential(nn.LayerNorm(d_dino), nn.Linear(d_dino, ch))
        self.proj_d = nn.Sequential(nn.LayerNorm(d_dino), nn.Linear(d_dino, 32))
        self.proj_c = nn.Sequential(nn.LayerNorm(d_dino), nn.Linear(d_dino, 64))

        in_ch = ch + 32 + 4 + 2
        self.conv1 = nn.Sequential(nn.Conv2d(in_ch, ch, 3, padding=1), nn.GroupNorm(8, ch), nn.GELU())
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch),
            nn.Conv2d(ch, ch, 1),
            nn.GroupNorm(8, ch),
            nn.GELU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch),
            nn.Conv2d(ch, ch, 1),
            nn.GroupNorm(8, ch),
            nn.GELU(),
        )
        self.spatial_red = nn.Sequential(nn.Conv2d(ch, 32, 1), nn.GELU())
        self.attn_head = nn.Conv2d(ch, 1, 1)

        feat_dim = 32 * 12 + ch + 64 + self.mem_dim + (2 + self.n_buttons) + 1
        self.in_gru = nn.Sequential(nn.Linear(feat_dim, h_dim), nn.LayerNorm(h_dim), nn.GELU())
        self.gru = nn.GRUCell(h_dim, h_dim)
        self.h_ln = nn.LayerNorm(h_dim)

        self.actor_mlp = nn.Sequential(nn.Linear(h_dim, 192), nn.LayerNorm(192), nn.GELU())
        self.stick_head = nn.Linear(192, CELLS)
        self.hold_head = nn.Linear(192, 1)
        self.btn_head = nn.Linear(192, self.n_buttons)

        self.v_ext_head = nn.Sequential(nn.Linear(h_dim, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, N_BINS))
        self.v_int_head = nn.Sequential(nn.Linear(h_dim, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, N_BINS))

        nn.init.orthogonal_(self.stick_head.weight, gain=0.05)
        nn.init.zeros_(self.stick_head.bias)
        nn.init.zeros_(self.hold_head.weight)
        nn.init.constant_(self.hold_head.bias, 0.35)
        nn.init.orthogonal_(self.btn_head.weight, gain=0.05)
        nn.init.constant_(self.btn_head.bias, -3.5)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(int(batch_size), self.h_dim, device=device, dtype=torch.float32)

    def forward_auto(
        self,
        p: torch.Tensor,
        dp: torch.Tensor,
        cls: torch.Tensor,
        depth_map: torch.Tensor,
        h_prev: torch.Tensor,
        prev_act: torch.Tensor | None = None,
        mem_vec: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b = p.shape[0]
        dev = p.device
        if prev_act is None:
            prev_act = torch.zeros(b, 2 + self.n_buttons, device=dev, dtype=torch.float32)
        if mem_vec is None:
            mem_vec = torch.zeros(b, self.mem_dim, device=dev, dtype=torch.float32)
        if beta is None:
            beta = torch.zeros(b, device=dev, dtype=torch.float32)

        fp = self.proj_p(p.float()).view(b, GRID_H, GRID_W, self.ch).permute(0, 3, 1, 2)
        fd = self.proj_d(dp.float()).view(b, GRID_H, GRID_W, 32).permute(0, 3, 1, 2)
        f_cls = self.proj_c(cls.float())
        xy = self.xy_grid.unsqueeze(0).expand(b, -1, -1, -1)

        x = self.conv1(torch.cat([fp, fd, depth_map.float(), xy], dim=1))
        x = x + self.conv2(x)
        x = x + self.conv3(x)

        sp_grid = F.adaptive_avg_pool2d(self.spatial_red(x), (3, 4)).flatten(1)
        w_auto = F.softmax(self.attn_head(x).flatten(1), dim=-1)
        f_att = torch.bmm(x.flatten(2), w_auto.unsqueeze(-1)).squeeze(-1)

        gru_in = self.in_gru(
            torch.cat([sp_grid, f_att, f_cls, mem_vec.float(), prev_act.float(), beta.float().view(b, 1)], dim=-1)
        )
        h_next = self.h_ln(self.gru(gru_in, h_prev.float()) + gru_in)

        a_feat = self.actor_mlp(h_next)
        v_ext_logits = self.v_ext_head(h_next)
        v_int_logits = self.v_int_head(h_next)
        return {
            "stick_logits": self.stick_head(a_feat),
            "hold_logit": self.hold_head(a_feat).squeeze(-1).clamp(-3.0, 1.35),
            "btn_logits": self.btn_head(a_feat),
            "v_ext_logits": v_ext_logits,
            "v_int_logits": v_int_logits,
            "v_ext": two_hot_decode(v_ext_logits, self.bins),
            "v_int": two_hot_decode(v_int_logits, self.bins),
            "h_next": h_next,
        }


def make_ema_copy(net: VgeNet) -> VgeNet:
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema: VgeNet, net: VgeNet, tau: float = 0.015):
    for pe, p in zip(ema.parameters(), net.parameters()):
        pe.data.mul_(1.0 - tau).add_(p.data, alpha=tau)
    for be, b in zip(ema.buffers(), net.buffers()):
        be.data.copy_(b.data)


def compute_her_loss(
    ret: ReturnNet,
    p_seq: torch.Tensor,
    dep_seq: torch.Tensor,
    d_now_seq: torch.Tensor,
    p_goal: torch.Tensor,
    d_goal: torch.Tensor,
    cell_seq: torch.Tensor,
    held_seq: torch.Tensor,
    can_hold_seq: torch.Tensor,
    btn_seq: torch.Tensor,
    done_seq: torch.Tensor,
    allowed_mask: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    patch_mean: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Room-invariant multi-step BPTT Hindsight Experience Replay loss for ReturnNet."""
    b, t_len = cell_seq.shape
    dev = p_seq.device
    h = ret.init_hidden(b, dev)
    mask = allowed_mask.bool()
    sw = torch.ones(b, device=dev, dtype=torch.float32) if sample_weight is None else sample_weight.float()

    p_flat = p_seq.reshape(b * t_len, GRID_H * GRID_W, -1)
    pg_exp = p_goal.unsqueeze(1).expand(b, t_len, GRID_H * GRID_W, -1).reshape(b * t_len, GRID_H * GRID_W, -1)
    dn_flat = d_now_seq.reshape(b * t_len, GRID_H, GRID_W)
    dg_exp = d_goal.unsqueeze(1).expand(b, t_len, GRID_H, GRID_W).reshape(b * t_len, GRID_H, GRID_W)
    gf_all, gsum_all, _, _ = dense_visual_goal_field(
        p_flat, pg_exp, patch_mean=patch_mean, d_now=dn_flat, d_goal=dg_exp
    )
    gf_seq = gf_all.view(b, t_len, 7, GRID_H, GRID_W)
    gsum_seq = gsum_all.view(b, t_len, 10)

    l_stk_s = l_hld_s = l_btn_s = acc_s = cos_s = 0.0
    totals = []

    for t in range(t_len):
        if t > 0:
            h = torch.where(done_seq[:, t - 1].bool().unsqueeze(-1), torch.zeros_like(h), h)
        out = ret(gf_seq[:, t], gsum_seq[:, t], dep_seq[:, t], h)
        h = out["h_next"]

        cell_t = cell_seq[:, t].long().clamp(0, CELLS - 1)
        held_t = held_seq[:, t].float()
        can_h_t = can_hold_seq[:, t].float()

        ce_s = F.cross_entropy(out["stick_logits"].float(), cell_t, reduction="none")
        probs_s = F.softmax(out["stick_logits"].float(), dim=-1)
        pred_u = probs_s @ ret.stick_unit
        tgt_u = ret.stick_unit[cell_t]
        l_dir = F.smooth_l1_loss(pred_u, tgt_u, reduction="none", beta=0.25).sum(dim=-1)
        l_stk = ((ce_s + 2.0 * l_dir) * sw).sum() / sw.sum().clamp_min(1e-4)

        bce_h = F.binary_cross_entropy_with_logits(out["hold_logit"].float(), held_t, reduction="none")
        w_h = sw * can_h_t
        l_hld = (bce_h * w_h).sum() / w_h.sum().clamp_min(1e-4)

        if mask.any():
            bce_b = F.binary_cross_entropy_with_logits(
                out["btn_logits"][:, mask].float(), btn_seq[:, t][:, mask].float(), reduction="none"
            ).mean(dim=-1)
            l_btn = (bce_b * sw).sum() / sw.sum().clamp_min(1e-4)
        else:
            l_btn = out["btn_logits"].sum() * 0.0

        step_tot = 1.0 * l_stk + 0.25 * l_hld + 1.0 * l_btn
        totals.append(step_tot)
        l_stk_s += float(l_stk.detach())
        l_hld_s += float(l_hld.detach())
        l_btn_s += float(l_btn.detach())
        acc_s += float((out["stick_logits"].argmax(dim=-1) == cell_t).float().mean().detach())
        cos_s += float((F.normalize(pred_u.detach(), dim=-1) * F.normalize(tgt_u, dim=-1)).sum(dim=-1).mean())

    loss = torch.stack(totals).mean()
    return loss, {
        "tot": float(loss.detach()),
        "stk": l_stk_s / t_len,
        "hld": l_hld_s / t_len,
        "btn": l_btn_s / t_len,
        "acc": acc_s / t_len,
        "cos": cos_s / t_len,
    }
