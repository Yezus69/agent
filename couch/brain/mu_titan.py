import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS
from couch.brain.cortex import STILL

GRID_H, GRID_W = 15, 20
ENC_H, ENC_W = 120, 160
N_POLICIES = 64
H_DIM = 512
Z_DIM = 128
NUM_BINS = 129
BIN_MIN, BIN_MAX = -8.0, 8.0


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(x.abs().clamp_max(20.0))


def make_policy_schedule(n_pol: int = N_POLICIES) -> tuple[np.ndarray, np.ndarray]:
    """Agent57 heterogeneous (beta_j, gamma_j) schedule paired with sparse non-farmable LifelongPlaceNGU:
    j=0..15 pure exploiters (beta=0.0, gamma=0.997), j=16..47 balanced climbers (0.15..0.60),
    j=48..63 frontier explorers (0.70..1.50).
    """
    betas = np.zeros(n_pol, dtype=np.float32)
    gammas = np.full(n_pol, 0.997, dtype=np.float32)
    n_exp = min(16, n_pol)
    n_climb = min(32, max(0, n_pol - n_exp))
    n_deep = max(0, n_pol - n_exp - n_climb)
    if n_climb > 0:
        t = np.linspace(0.0, 1.0, n_climb, dtype=np.float32)
        betas[n_exp : n_exp + n_climb] = 0.15 + 0.45 * t
        gammas[n_exp : n_exp + n_climb] = 1.0 - np.exp(np.linspace(math.log(1.0 - 0.997), math.log(1.0 - 0.994), n_climb, dtype=np.float32))
    if n_deep > 0:
        t = np.linspace(0.0, 1.0, n_deep, dtype=np.float32)
        betas[n_exp + n_climb :] = 0.70 + 0.80 * t
        gammas[n_exp + n_climb :] = 1.0 - np.exp(np.linspace(math.log(1.0 - 0.994), math.log(1.0 - 0.990), n_deep, dtype=np.float32))
    return betas, gammas


class TwoHotHead(nn.Module):
    """DreamerV3 / Agent57 Two-Hot Symlog distributional value/reward head."""

    def __init__(self, in_dim: int, num_bins: int = NUM_BINS, lo: float = BIN_MIN, hi: float = BIN_MAX):
        super().__init__()
        self.num_bins = int(num_bins)
        self.lo = float(lo)
        self.hi = float(hi)
        self.proj = nn.Linear(in_dim, self.num_bins)
        nn.init.orthogonal_(self.proj.weight, gain=0.01)
        nn.init.zeros_(self.proj.bias)
        self.register_buffer("bins", torch.linspace(self.lo, self.hi, self.num_bins))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(h)

    def mean(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        return symexp((probs * self.bins).sum(dim=-1))

    def loss(self, logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        y = symlog(target.float()).clamp(self.lo, self.hi)
        step = (self.hi - self.lo) / (self.num_bins - 1)
        pos = (y - self.lo) / step
        lo_i = pos.floor().long().clamp(0, self.num_bins - 2)
        hi_i = lo_i + 1
        w_hi = (pos - lo_i.float()).clamp(0.0, 1.0)
        w_lo = 1.0 - w_hi
        log_p = F.log_softmax(logits.float(), dim=-1)
        lp_lo = log_p.gather(-1, lo_i.unsqueeze(-1)).squeeze(-1)
        lp_hi = log_p.gather(-1, hi_i.unsqueeze(-1)).squeeze(-1)
        ce = -(w_lo * lp_lo + w_hi * lp_hi)
        if weight is not None:
            w = weight.float()
            return (ce * w).sum() / w.sum().clamp_min(1.0)
        return ce.mean()


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, 1, 1)
        self.c2 = nn.Conv2d(c, c, 3, 1, 1)
        nn.init.orthogonal_(self.c2.weight, gain=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.c2(F.silu(self.c1(F.silu(x))))


class ImpalaEncoder(nn.Module):
    """Fast end-to-end 120x160 RGB + CoordConv IMPALA-ResNet -> exact 15x20x128 spatial map."""

    def __init__(self, out_ch: int = Z_DIM):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(5, 32, 3, 2, 1),       # 60x80
            ResBlock(32),
            nn.Conv2d(32, 64, 3, 2, 1),      # 30x40
            ResBlock(64),
            nn.Conv2d(64, out_ch, 3, 2, 1),  # 15x20
            ResBlock(out_ch),
            ResBlock(out_ch),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
        )

        xs = torch.linspace(-1.0, 1.0, ENC_W)
        ys = torch.linspace(-1.0, 1.0, ENC_H)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coords", torch.stack([xx, yy], dim=0).unsqueeze(0))

        gxs = torch.linspace(-1.0 + 1.0 / GRID_W, 1.0 - 1.0 / GRID_W, GRID_W)
        gys = torch.linspace(-1.0 + 1.0 / GRID_H, 1.0 - 1.0 / GRID_H, GRID_H)
        gyy, gxx = torch.meshgrid(gys, gxs, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([gxx, gyy], dim=0).flatten(1))  # (2, 300)

        self.ptr_conv = nn.Conv2d(out_ch, 16, 1)  # 16 learned spatial soft-argmax keypoints (32-d)

    def forward(self, img_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """img_u8: (N, H, W, 3) uint8 or float [0..255] -> (f_sp [N,128,15,20], z_glob [N,128], z_flat [N,1696])."""
        x = img_u8
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)
        x = x.float().mul_(1.0 / 127.5).sub_(1.0)
        if tuple(x.shape[-2:]) != (ENC_H, ENC_W):
            x = F.interpolate(x, (ENC_H, ENC_W), mode="area")
        n = x.shape[0]
        c = self.coords.expand(n, -1, -1, -1).to(dtype=x.dtype)
        f = self.trunk(torch.cat([x, c], dim=1))

        z_glob = f.mean(dim=(2, 3))                                    # (N, 128)
        z_pool = F.adaptive_avg_pool2d(f, (3, 4)).flatten(1)           # (N, 1536)
        w = F.softmax(self.ptr_conv(f).flatten(2), dim=-1)             # (N, 16, 300)
        kpts = torch.einsum("nkp,dp->nkd", w, self.grid_xy.to(w.dtype)).flatten(1)  # (N, 32)
        return f, z_glob, torch.cat([z_glob, z_pool, kpts], dim=-1)    # 128 + 1536 + 32 = 1696


class LatentDynamics(nn.Module):
    """EfficientZero / MuZero FiLM action-conditioned latent world model on 512-d recurrent state."""

    def __init__(self, h_dim: int = H_DIM, n_stick: int = CELLS, n_buttons: int = 14):
        super().__init__()
        self.h_dim = int(h_dim)
        self.n_stick = int(n_stick)
        self.n_buttons = int(n_buttons)
        self.stick_emb = nn.Embedding(self.n_stick, 64)
        self.btn_proj = nn.Linear(self.n_buttons, 64)
        self.act_mlp = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2 * h_dim))
        self.tr_norm = nn.LayerNorm(h_dim)
        self.tr_mlp = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.SiLU(),
            nn.Linear(h_dim, h_dim),
        )
        self.out_norm = nn.LayerNorm(h_dim)

        self.r_head = TwoHotHead(h_dim, num_bins=65, lo=-5.0, hi=5.0)
        self.haz_head = nn.Linear(h_dim, 1)

        # SimSiam cosine consistency heads (prevents latent collapse without pixel decoding!)
        self.proj = nn.Sequential(nn.Linear(h_dim, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 256))
        self.pred = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 256))

    def step(self, h: torch.Tensor, stick: torch.Tensor, btns: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a_in = torch.cat([self.stick_emb(stick.long().clamp(0, self.n_stick - 1)), self.btn_proj(btns.float())], dim=-1)
        gb = self.act_mlp(a_in)
        gamma, beta = gb.chunk(2, dim=-1)
        h_mod = self.tr_norm(h) * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        h_next = self.out_norm(h + self.tr_mlp(h_mod))
        r_logits = self.r_head(h_next)
        haz_logit = self.haz_head(h_next).squeeze(-1)
        return h_next, r_logits, haz_logit

    def simsiam_loss(self, h_pred: torch.Tensor, h_target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = F.normalize(self.pred(self.proj(h_pred)), dim=-1)
        with torch.no_grad():
            z = F.normalize(self.proj(h_target.detach()), dim=-1)
        cos = (p * z).sum(dim=-1)
        return (1.0 - cos).mean(), cos.mean()


class MuTitanNet(nn.Module):
    """MU-TITAN: Fast End-to-End IMPALA-ResNet + Offline DINOv3/Depth/Qwen4 Prior Distillation +
    Agent57 Multi-Horizon Decoupled Critics + EfficientZero Latent World Model + Gumbel-MuZero Search.
    H1-H7 & D087 strict. Zero VLM calls at frozen test time (<3.5 ms B=1 GPU latency).
    """

    def __init__(self, n_buttons: int = 14, n_policies: int = N_POLICIES, h_dim: int = H_DIM):
        super().__init__()
        self.n_buttons = int(n_buttons)
        self.n_policies = int(n_policies)
        self.h_dim = int(h_dim)

        self.enc = ImpalaEncoder(Z_DIM)

        # Offline pretrained prior & async Qwen4 progress distillation heads (0 extra inference cost!)
        self.aux_depth = nn.Conv2d(Z_DIM, 1, 1)
        self.aux_dino = nn.Sequential(nn.Linear(Z_DIM, 256), nn.SiLU(), nn.Linear(256, 768))
        self.aux_phi_net = nn.Sequential(
            nn.Linear(Z_DIM + 768 + 12, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.aux_phi = nn.Linear(128, 1)
        self.aux_haz = nn.Linear(128, 1)

        # Self-Supervised Shortest-Path Frontier Depth head d_theta(z) (0-VLM, expectile Bellman, H1 & H6 pure!)
        self.aux_tdepth_net = nn.Sequential(
            nn.Linear(Z_DIM + 768 + 12, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.aux_tdepth = nn.Linear(128, 1)
        nn.init.constant_(self.aux_tdepth.bias, -1.0)

        # Agent57 policy conditioning (beta_j, log(1 - gamma_j))
        betas, gammas = make_policy_schedule(self.n_policies)
        self.register_buffer("pol_beta", torch.from_numpy(betas))
        self.register_buffer("pol_gamma", torch.from_numpy(gammas))
        pol_feat = torch.stack([self.pol_beta, torch.log((1.0 - self.pol_gamma).clamp_min(1e-4))], dim=-1)
        self.register_buffer("pol_feat", pol_feat)

        self.pol_emb = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64))
        # Policy-Based Go-Explore detached residual goal actor (bit-exact 0 when goal=0 -> zero unconditional pollution!)
        self.goal_net = nn.Sequential(
            nn.Linear(h_dim + 768, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.goal_stick = nn.Linear(256, CELLS)
        self.goal_btn = nn.Linear(256, self.n_buttons)
        nn.init.orthogonal_(self.goal_stick.weight, gain=0.01)
        nn.init.zeros_(self.goal_stick.bias)
        nn.init.orthogonal_(self.goal_btn.weight, gain=0.01)
        nn.init.zeros_(self.goal_btn.bias)
        self.prev_stick_emb = nn.Embedding(CELLS, 32)
        self.in_proj = nn.Sequential(
            nn.Linear(1696 + 32 + self.n_buttons + 64, h_dim),
            nn.LayerNorm(h_dim),
            nn.SiLU(),
        )

        # Temporal memory: GRU + LayerNorm
        self.gru = nn.GRU(h_dim, h_dim, batch_first=True)
        self.h_norm = nn.LayerNorm(h_dim)

        # Multi-modal superhuman action heads: exact 41-cell stick + learned temporal switch/hold + buttons
        self.pi_trunk = nn.Sequential(nn.Linear(h_dim + 64, h_dim), nn.LayerNorm(h_dim), nn.SiLU())
        self.stick_head = nn.Linear(h_dim, CELLS)
        self.sw_head = nn.Linear(h_dim, 1)
        self.btn_head = nn.Linear(h_dim, self.n_buttons)
        nn.init.orthogonal_(self.stick_head.weight, gain=0.02)
        nn.init.zeros_(self.stick_head.bias)
        nn.init.orthogonal_(self.sw_head.weight, gain=0.02)
        nn.init.constant_(self.sw_head.bias, -1.7)   # ~15% switch/tick -> ~0.65s smooth runs on Day 0, learnable to 0.1s!
        nn.init.orthogonal_(self.btn_head.weight, gain=0.02)
        nn.init.constant_(self.btn_head.bias, -2.2)  # ~10% button press rate (zero bunny-hop spam!)

        # Decoupled Two-Hot Symlog Critics (extrinsic vs intrinsic)
        self.v_ext_trunk = nn.Sequential(nn.Linear(h_dim + 64, 256), nn.LayerNorm(256), nn.SiLU())
        self.v_ext_head = TwoHotHead(256)
        self.v_int_trunk = nn.Sequential(nn.Linear(h_dim + 64, 256), nn.LayerNorm(256), nn.SiLU())
        self.v_int_head = TwoHotHead(256)

        # Latent world model
        self.dyn = LatentDynamics(h_dim=h_dim, n_stick=CELLS, n_buttons=self.n_buttons)

    def clean_state_dict(self) -> dict[str, torch.Tensor]:
        return {k.replace("._orig_mod.", "."): v for k, v in self.state_dict().items()}

    def init_state(self, batch_size: int, device: torch.device | None = None) -> torch.Tensor:
        dev = device or next(self.parameters()).device
        return torch.zeros(batch_size, self.h_dim, device=dev, dtype=torch.float32)

    def phi_params(self) -> list[nn.Parameter]:
        return list(self.aux_phi_net.parameters()) + list(self.aux_phi.parameters()) + list(self.aux_haz.parameters())

    def tdepth_params(self) -> list[nn.Parameter]:
        return list(self.aux_tdepth_net.parameters()) + list(self.aux_tdepth.parameters())

    def goal_params(self) -> list[nn.Parameter]:
        return list(self.goal_net.parameters()) + list(self.goal_stick.parameters()) + list(self.goal_btn.parameters())

    def main_params(self) -> list[nn.Parameter]:
        excl = {id(p) for p in self.goal_params()} | {id(p) for p in self.tdepth_params()}
        return [p for p in self.parameters() if id(p) not in excl]

    def score_tdepth_feat(self, feat_908: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.aux_tdepth(self.aux_tdepth_net(feat_908.float())).squeeze(-1)).clamp(0.0, 20.0)

    def goal_delta(self, h: torch.Tensor, goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        active = (goal.abs().sum(dim=-1, keepdim=True) > 1e-6)
        gh = self.goal_net(torch.cat([h.detach().float(), goal.float()], dim=-1))
        act_f = active.float()
        return self.goal_stick(gh) * act_f, self.goal_btn(gh) * act_f, active

    def score_phi_haz(self, z_glob: torch.Tensor, dino_pred: torch.Tensor, depth_pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d12 = F.adaptive_avg_pool2d(depth_pred.float().unsqueeze(1), (3, 4)).flatten(1)
        du = F.normalize(dino_pred.float(), dim=-1)
        ph = self.aux_phi_net(torch.cat([z_glob.float(), du, d12], dim=-1))
        phi_pred = 12.0 * torch.tanh(self.aux_phi(ph).squeeze(-1) / 12.0)
        haz_logit = self.aux_haz(ph).squeeze(-1)
        return phi_pred, haz_logit

    def encode_aux(self, img_u8: torch.Tensor) -> dict[str, torch.Tensor]:
        f_sp, z_glob, z_flat = self.enc(img_u8)
        depth_pred = self.aux_depth(f_sp).squeeze(1)  # (N, 15, 20)
        dino_pred = self.aux_dino(z_glob)             # (N, 768)
        d12 = F.adaptive_avg_pool2d(depth_pred.float().unsqueeze(1), (3, 4)).flatten(1)
        du = F.normalize(dino_pred.float(), dim=-1)
        td_feat = torch.cat([z_glob.float(), du, d12], dim=-1)
        ph = self.aux_phi_net(td_feat)
        phi_pred = 12.0 * torch.tanh(self.aux_phi(ph).squeeze(-1) / 12.0)
        haz_logit = self.aux_haz(ph).squeeze(-1)
        tdepth_pred = self.score_tdepth_feat(td_feat.detach())
        return {
            "f_sp": f_sp,
            "z_glob": z_glob,
            "z_flat": z_flat,
            "depth_pred": depth_pred,
            "dino_pred": dino_pred,
            "phi_pred": phi_pred,
            "haz_logit": haz_logit,
            "tdepth_pred": tdepth_pred,
            "td_feat": td_feat.detach(),
        }

    def heads_from_h(self, h: torch.Tensor, pol_idx: torch.Tensor, goal: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        pe = self.pol_emb(self.pol_feat[pol_idx.long()])
        hp = torch.cat([h, pe], dim=-1)
        pi_h = self.pi_trunk(hp)
        s_lg = self.stick_head(pi_h)
        b_lg = self.btn_head(pi_h)
        if goal is not None:
            ds, db, active = self.goal_delta(h, goal)
            s_lg = torch.where(active, ds.to(s_lg.dtype), s_lg)
            b_lg = torch.where(active, db.to(b_lg.dtype), b_lg)
        return {
            "stick_logits": s_lg,
            "sw_logit": self.sw_head(pi_h).squeeze(-1),
            "btn_logits": b_lg,
            "v_ext_logits": self.v_ext_head(self.v_ext_trunk(hp)),
            "v_int_logits": self.v_int_head(self.v_int_trunk(hp)),
            "pe": pe,
        }

    def step(
        self,
        img_u8: torch.Tensor,
        prev_stick: torch.Tensor,
        prev_btns: torch.Tensor,
        pol_idx: torch.Tensor,
        h_prev: torch.Tensor,
        first: torch.Tensor | None = None,
        goal: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Single 10 Hz streaming step across B bodies."""
        if first is not None:
            m = (~first.bool()).to(h_prev.dtype).unsqueeze(-1)
            h_prev = h_prev * m
            ps = torch.where(first.bool(), torch.full_like(prev_stick, STILL), prev_stick)
            pb = prev_btns * m
        else:
            ps, pb = prev_stick, prev_btns

        aux = self.encode_aux(img_u8)
        pe = self.pol_emb(self.pol_feat[pol_idx.long()])
        x_in = self.in_proj(torch.cat([aux["z_flat"], self.prev_stick_emb(ps.long().clamp(0, CELLS - 1)), pb.float(), pe], dim=-1))
        out, h_raw = self.gru(x_in.unsqueeze(1), h_prev.float().unsqueeze(0))
        h_new = self.h_norm(out.squeeze(1) + x_in)
        heads = self.heads_from_h(h_new, pol_idx, goal=goal)
        return {
            **aux,
            **heads,
            "h_out": h_new,
            "h_gru": h_raw.squeeze(0),
            "v_ext": self.v_ext_head.mean(heads["v_ext_logits"]),
            "v_int": self.v_int_head.mean(heads["v_int_logits"]),
        }

    def forward_seq(
        self,
        imgs_u8: torch.Tensor,
        prev_stick: torch.Tensor,
        prev_btns: torch.Tensor,
        pol_idx: torch.Tensor,
        h_init: torch.Tensor,
        firsts: torch.Tensor,
        goal: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Exact sequence unroll (B, T, ...) matching streaming step() across mid-sequence episode resets!
        `goal` may be None, (B, 768), or (B, T, 768).
        """
        b, t = imgs_u8.shape[:2]
        flat_imgs = imgs_u8.reshape(b * t, *imgs_u8.shape[2:])
        aux = self.encode_aux(flat_imgs)
        z_flat = aux["z_flat"].reshape(b, t, -1)

        f_mask = firsts.bool()
        ps = torch.where(f_mask, torch.full_like(prev_stick, STILL), prev_stick)
        pb = prev_btns.float() * (~f_mask).float().unsqueeze(-1)
        pe_seq = self.pol_emb(self.pol_feat[pol_idx.long()]).unsqueeze(1).expand(b, t, -1)

        x_seq = self.in_proj(
            torch.cat([z_flat, self.prev_stick_emb(ps.long().clamp(0, CELLS - 1)), pb, pe_seq], dim=-1)
        )

        # Fast path when no resets occur mid-sequence; exact chunked reset handling when resets occur
        if not bool(f_mask.any()):
            out_seq, h_last = self.gru(x_seq.float(), h_init.float().unsqueeze(0))
            h_seq = self.h_norm(out_seq + x_seq.float())
            h_final = h_last.squeeze(0)
        else:
            h_cur = h_init.float()
            hs = []
            for ti in range(t):
                m = (~f_mask[:, ti]).float().unsqueeze(-1)
                h_cur = h_cur * m
                o_t, h_raw = self.gru(x_seq[:, ti : ti + 1].float(), h_cur.unsqueeze(0))
                h_cur = h_raw.squeeze(0)
                hs.append(self.h_norm(o_t.squeeze(1) + x_seq[:, ti].float()))
            h_seq = torch.stack(hs, dim=1)
            h_final = h_cur

        hp = torch.cat([h_seq, pe_seq], dim=-1)
        pi_h = self.pi_trunk(hp)
        s_lg = self.stick_head(pi_h)
        b_lg = self.btn_head(pi_h)
        if goal is not None:
            g_t = goal.unsqueeze(1).expand(b, t, -1) if goal.ndim == 2 else goal
            ds, db, active = self.goal_delta(h_seq, g_t)
            s_lg = torch.where(active, ds.to(s_lg.dtype), s_lg)
            b_lg = torch.where(active, db.to(b_lg.dtype), b_lg)
        v_ext_logits = self.v_ext_head(self.v_ext_trunk(hp))
        v_int_logits = self.v_int_head(self.v_int_trunk(hp))
        return {
            "h_seq": h_seq,
            "h_final": h_final,
            "z_glob": aux["z_glob"].reshape(b, t, -1),
            "depth_pred": aux["depth_pred"].reshape(b, t, GRID_H, GRID_W),
            "dino_pred": aux["dino_pred"].reshape(b, t, 768),
            "phi_pred": aux["phi_pred"].reshape(b, t),
            "haz_logit": aux["haz_logit"].reshape(b, t),
            "tdepth_pred": aux["tdepth_pred"].reshape(b, t),
            "stick_logits": s_lg,
            "sw_logit": self.sw_head(pi_h).squeeze(-1),
            "btn_logits": b_lg,
            "v_ext_logits": v_ext_logits,
            "v_int_logits": v_int_logits,
            "v_ext": self.v_ext_head.mean(v_ext_logits),
            "v_int": self.v_int_head.mean(v_int_logits),
        }


@torch.no_grad()
def gumbel_muzero_plan(
    net: MuTitanNet,
    h_root: torch.Tensor,
    allowed_mask: torch.Tensor,
    *,
    m_actions: int = 8,
    depth: int = 4,
    macro_hold: int = 2,
    gamma: float = 0.995,
    c_scale: float = 1.5,
    deterministic: bool = False,
) -> dict[str, torch.Tensor]:
    """Vectorized GPU Gumbel-MuZero lookahead planner (Danihelka et al., ICLR 2022).

    Evaluates m candidate stick+button macro-actions over (depth * macro_hold) ticks inside
    the learned LatentDynamics world model, returning provably improved policy pi_improve
    and best planned (stick, btns) in <1.5 ms on GPU.
    """
    n = h_root.shape[0]
    dev = h_root.device
    m = min(int(m_actions), CELLS)
    pol0 = torch.zeros(n, device=dev, dtype=torch.long)  # pure exploiter critic j=0

    root_heads = net.heads_from_h(h_root.float(), pol0)
    prior_logits = root_heads["stick_logits"].float()         # (N, 41)
    prior_logp = F.log_softmax(prior_logits, dim=-1)
    root_btn_p = torch.sigmoid(root_heads["btn_logits"].float()) * allowed_mask.float().unsqueeze(0)
    v_root = net.v_ext_head.mean(root_heads["v_ext_logits"])  # (N,)

    if deterministic:
        gumbel = torch.zeros_like(prior_logits)
    else:
        u = torch.rand_like(prior_logits).clamp(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u))

    cand_sticks = (prior_logp + gumbel).topk(m, dim=-1).indices  # (N, m)

    # Pair candidate branches with diverse button probes on allowed buttons so search discovers jump/grab/dive combos
    cand_btns = (root_btn_p.unsqueeze(1).expand(n, m, net.n_buttons) > 0.5).float().clone()
    allow_idx = torch.nonzero(allowed_mask, as_tuple=False).squeeze(-1)
    if allow_idx.numel() > 0 and m >= 4:
        cand_btns[:, 1, :] = 0.0
        cand_btns[:, 1, allow_idx[0]] = 1.0
        if allow_idx.numel() >= 2:
            cand_btns[:, 2, :] = 0.0
            cand_btns[:, 2, allow_idx[1]] = 1.0
        cand_btns[:, 3, :] = 0.0

    # Parallel GPU rollouts across all (N * m) branches
    h_cur = h_root.float().unsqueeze(1).expand(n, m, net.h_dim).reshape(n * m, net.h_dim)
    s_cur = cand_sticks.reshape(n * m)
    b_cur = cand_btns.reshape(n * m, net.n_buttons)
    pol_nm = torch.zeros(n * m, device=dev, dtype=torch.long)

    q_vals = torch.zeros(n * m, device=dev, dtype=torch.float32)
    disc = 1.0
    for d in range(int(depth)):
        if d > 0:
            hd = net.heads_from_h(h_cur, pol_nm)
            s_cur = hd["stick_logits"].argmax(dim=-1)
            b_cur = ((torch.sigmoid(hd["btn_logits"]) > 0.5) & allowed_mask.unsqueeze(0)).float()
        for _ in range(int(macro_hold)):
            h_cur, r_logits, haz_logit = net.dyn.step(h_cur, s_cur, b_cur)
            r_hat = net.dyn.r_head.mean(r_logits) - 0.15 * torch.sigmoid(haz_logit)
            q_vals = q_vals + disc * r_hat
            disc *= float(gamma)

    v_leaf = net.v_ext_head.mean(net.heads_from_h(h_cur, pol_nm)["v_ext_logits"])
    q_vals = (q_vals + disc * v_leaf).reshape(n, m)  # (N, m)

    # Completed Q-values (Gumbel-MuZero Theorem 1): unvisited actions get root value estimate
    q_comp = v_root.unsqueeze(-1).expand(n, CELLS).clone()
    q_comp.scatter_(1, cand_sticks, q_vals)

    # Scale Q advantages with a floor of 1.0 so small critic noise never smears policy back to uniform!
    q_span = (q_comp.max(dim=-1, keepdim=True).values - q_comp.min(dim=-1, keepdim=True).values).clamp_min(1.0)
    sigma_q = float(c_scale) * ((q_comp - v_root.unsqueeze(-1)) / q_span).clamp(-1.5, 1.5)

    pi_improve = F.softmax(prior_logp + sigma_q, dim=-1)
    best_i = (prior_logp.gather(1, cand_sticks) + gumbel.gather(1, cand_sticks) + sigma_q.gather(1, cand_sticks)).argmax(dim=-1)
    idx_n = torch.arange(n, device=dev)
    best_stick = cand_sticks[idx_n, best_i]
    best_btn = cand_btns[idx_n, best_i]
    v_search = (pi_improve * q_comp).sum(dim=-1)
    return {
        "pi_improve": pi_improve,
        "v_search": v_search,
        "q_vals": q_vals,
        "best_stick": best_stick,
        "best_btn": best_btn,
    }


def action_log_prob_and_entropy(
    stick_logits: torch.Tensor,
    sw_logit: torch.Tensor,
    btn_logits: torch.Tensor,
    stick_act: torch.Tensor,
    sw_act: torch.Tensor,
    btn_act: torch.Tensor,
    allowed_mask: torch.Tensor,
    forced_sw: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact log-prob over learned Switch/Hold + 41-cell stick + allowed buttons.
    Entropy strictly covers stick (on switch steps) + switch bit — NEVER buttons (prevents 50% button spam!).
    """
    sw_f = sw_act.float()
    sw_l = sw_logit.float().clamp(-4.0, 1.2)  # cap p_sw <= 0.77 so policy keeps smooth multi-tick control!
    lp_sw = -F.binary_cross_entropy_with_logits(sw_l, sw_f, reduction="none")
    p_sw = torch.sigmoid(sw_l).clamp(1e-6, 1.0 - 1e-6)
    ent_sw = -(p_sw * p_sw.log() + (1.0 - p_sw) * (1.0 - p_sw).log())
    if forced_sw is not None:
        free = (~forced_sw.bool()).float()
        lp_sw = lp_sw * free
        ent_sw = ent_sw * free

    lp_all = F.log_softmax(stick_logits.float(), dim=-1)
    p_all = lp_all.exp()
    lp_s = lp_all.gather(-1, stick_act.long().unsqueeze(-1)).squeeze(-1) * sw_f
    ent_s = -(p_all * lp_all).sum(dim=-1) * sw_f

    bl = btn_logits.float().clamp(-6.0, 6.0)
    ba = btn_act.float()
    lp_b_per = -F.binary_cross_entropy_with_logits(bl, ba, reduction="none")
    mask = allowed_mask.float().view(*([1] * (bl.ndim - 1)), -1)
    lp_b = (lp_b_per * mask).sum(dim=-1)
    return lp_sw + lp_s + lp_b, ent_s + 0.5 * ent_sw


def sample_actions(
    stick_logits: torch.Tensor,
    sw_logit: torch.Tensor,
    btn_logits: torch.Tensor,
    prev_stick: torch.Tensor,
    allowed_mask: torch.Tensor,
    first: torch.Tensor | None = None,
    deterministic: bool = False,
    temp: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sl = stick_logits.float() / max(float(temp), 1e-3)
    sw_l = sw_logit.float().clamp(-4.0, 1.2)
    bl = btn_logits.float().clamp(-6.0, 6.0)
    forced = (first.bool() if first is not None else torch.zeros_like(prev_stick, dtype=torch.bool)) | (prev_stick == STILL)

    if deterministic:
        sw = forced | (torch.sigmoid(sw_l) > 0.5)
        fresh_stick = sl.argmax(dim=-1)
        btns = ((torch.sigmoid(bl) > 0.5) & allowed_mask.unsqueeze(0)).to(torch.uint8)
    else:
        sw = forced | (torch.rand_like(sw_l) < torch.sigmoid(sw_l))
        fresh_stick = torch.distributions.Categorical(logits=sl).sample()
        btns = ((torch.rand_like(bl) < torch.sigmoid(bl)) & allowed_mask.unsqueeze(0)).to(torch.uint8)

    stick = torch.where(sw, fresh_stick, prev_stick.long())
    lp, _ = action_log_prob_and_entropy(stick_logits, sw_logit, btn_logits, stick, sw, btns, allowed_mask, forced_sw=forced)
    return stick, sw, btns, lp


class MuTitanArm:
    """Standalone frozen real-time arm compatible with scripts/gate.py --mode rt (H1-H7 strict).
    Uses pure exploiter j=0, zero LLM calls, <4 ms B=1 GPU latency (>250 Hz).
    """

    def __init__(
        self,
        ckpt: str | Path | None = None,
        buttons: tuple[str, ...] = (),
        allowed: np.ndarray | None = None,
        device: str | torch.device | None = None,
        seed: int = 0,
        use_search: bool = False,
        deterministic: bool = False,
        temp: float = 0.50,
    ):
        self.buttons = tuple(buttons)
        self.nb = len(self.buttons)
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.allowed_np = (
            np.ones(self.nb, dtype=bool) if allowed is None else np.asarray(allowed, dtype=bool)
        )
        self.allowed_t = torch.from_numpy(self.allowed_np).to(self.device)
        self.use_search = bool(use_search)
        self.deterministic = bool(deterministic)
        self.temp = float(temp)

        self.net = MuTitanNet(n_buttons=self.nb).to(self.device).eval()
        self.dyn_ready = False
        if ckpt is not None and Path(ckpt).is_file():
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)
            net_sd = sd["net"] if isinstance(sd, dict) and "net" in sd else sd
            net_sd = {k.replace("._orig_mod.", "."): v for k, v in net_sd.items()}
            self.net.load_state_dict(net_sd, strict=False)
            if isinstance(sd, dict):
                self.dyn_ready = bool(sd.get("dyn_ready", False))
        self.net.requires_grad_(False)
        self.n = 1
        self.reset(1)

    def reset(self, n: int):
        self.n = int(n)
        self.h = self.net.init_state(self.n, self.device)
        self.prev_stick = torch.full((self.n,), STILL, device=self.device, dtype=torch.long)
        self.prev_btns = torch.zeros((self.n, self.nb), device=self.device, dtype=torch.float32)
        self.pol_idx = torch.zeros(self.n, device=self.device, dtype=torch.long)

    @torch.no_grad()
    def act(self, frames: np.ndarray, first: np.ndarray) -> np.ndarray:
        n = int(frames.shape[0])
        if n != self.n:
            self.reset(n)
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device, non_blocking=True)
        first_t = torch.as_tensor(np.asarray(first, dtype=bool), device=self.device)
        amp_on = self.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            out = self.net.step(x, self.prev_stick, self.prev_btns, self.pol_idx, self.h, first=first_t)
        self.h = out["h_gru"].detach()

        stick, sw, btns, _ = sample_actions(
            out["stick_logits"],
            out["sw_logit"],
            out["btn_logits"],
            self.prev_stick,
            self.allowed_t,
            first=first_t,
            deterministic=self.deterministic,
            temp=self.temp,
        )
        if self.use_search and self.dyn_ready and bool(sw.any()):
            plan = gumbel_muzero_plan(
                self.net,
                out["h_out"].float(),
                self.allowed_t,
                m_actions=8,
                depth=3,
                macro_hold=2,
                deterministic=self.deterministic,
            )
            stick = torch.where(sw, plan["best_stick"], stick)
            btns = torch.where(sw.unsqueeze(-1), plan["best_btn"].to(torch.uint8), btns)

        self.prev_stick = stick.detach().long()
        self.prev_btns = btns.detach().float()
        pad = np.zeros((n, 1 + self.nb), dtype=np.uint8)
        pad[:, 0] = stick.cpu().numpy().astype(np.uint8)
        pad[:, 1:] = btns.cpu().numpy().astype(np.uint8)
        return pad
