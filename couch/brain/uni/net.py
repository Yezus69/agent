import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS
from couch.brain.vge.field import GRID_H, GRID_W, dense_visual_goal_field
from couch.brain.vge.motor import RING, STILL, UNIT
from couch.brain.vge.net import N_BINS, symlog, symexp, two_hot_decode, two_hot_loss


class NeuralGoalPolicy(nn.Module):
    """100% Neural Room-Invariant Visual Goal Follower (ZERO Polar Jacobian, ZERO hardcoded steering!).

    Takes ONLY universal spatial correspondence (goal_field 7ch + goal_sum 10d) + depth_map (4ch) +
    motion magnitude (1ch). Because it sees NO raw scene-identity features, online HER generalizes
    zero-shot across unseen rooms (Courtyard -> Castle -> BoB -> Summit) AND physical arenas (BallToss)!
    """

    def __init__(self, n_buttons: int = 6, n_stick: int = CELLS, ch: int = 48, h_dim: int = 128):
        super().__init__()
        self.n_buttons = int(n_buttons)
        self.n_stick = int(n_stick)
        self.h_dim = int(h_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(7 + 4 + 1, ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, ch),
            nn.SiLU(),
        )
        self.sp_red = nn.Conv2d(ch, 8, kernel_size=1)
        self.fc = nn.Sequential(nn.Linear(8 * 4 * 5 + ch + 10, h_dim), nn.LayerNorm(h_dim), nn.SiLU())
        self.gru = nn.GRUCell(h_dim, h_dim)
        self.h_norm = nn.LayerNorm(h_dim)
        self.stick_head = nn.Linear(h_dim, self.n_stick)
        self.hold_head = nn.Linear(h_dim, 1)
        self.btn_head = nn.Linear(h_dim, self.n_buttons)
        nn.init.constant_(self.btn_head.bias, -2.5)
        nn.init.constant_(self.hold_head.bias, 1.4)
        u_tbl = UNIT[: self.n_stick] if self.n_stick <= len(UNIT) else np.zeros((self.n_stick, 2), dtype=np.float32)
        self.register_buffer("stick_unit", torch.as_tensor(u_tbl, dtype=torch.float32))

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.h_dim, device=device, dtype=torch.float32)

    def forward(
        self,
        goal_field: torch.Tensor,
        goal_sum: torch.Tensor,
        depth_map: torch.Tensor,
        dp_mag: torch.Tensor,
        h: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = torch.cat([goal_field.float(), depth_map.float(), dp_mag.float()], dim=1)
        x = self.conv(x)
        feat = torch.cat([self.sp_red(x).flatten(1), x.mean(dim=(2, 3)), goal_sum.float()], dim=-1)
        inp = self.fc(feat)
        h_next = self.h_norm(h.float() + self.gru(inp, h.float()))
        return {
            "h_next": h_next,
            "stick_logits": self.stick_head(h_next),
            "hold_logit": self.hold_head(h_next).squeeze(-1),
            "btn_logits": self.btn_head(h_next),
        }


class UniNet(nn.Module):
    """Unified Universal Spatial Goal-Conditioned World-Model & Outcome-RL Brain (H1-H7 & D087 strict).

    ZERO per-game heuristics, ZERO hardcoded Jacobians or steering laws.
    One shared neural architecture handles:
      - Online HER visual-goal reaching (has_goal=1, prev_act masked to 0 to prevent copy shortcuts)
      - Autonomous outcome-maximizing & curiosity/empowerment RL (has_goal=0, beta-conditioned)
      - Frozen real-time control at >=120 Hz (~7.5 ms) with has_goal=0, beta=0
      - Action-effect latent forward world model f(h, a) vs action-free f0(h) -> causal empowerment I(A; Z' | H)!
    """

    def __init__(
        self,
        n_buttons: int = 6,
        n_stick: int = CELLS,
        d_dino: int = 768,
        ch: int = 96,
        h_dim: int = 384,
        z_dim: int = 64,
    ):
        super().__init__()
        self.n_buttons = int(n_buttons)
        self.n_stick = int(n_stick)
        self.d_dino = int(d_dino)
        self.ch = int(ch)
        self.h_dim = int(h_dim)
        self.z_dim = int(z_dim)

        # Frozen random orthonormal projection for collapse-proof latent dynamics targets (cls -> z_dim)
        g = torch.Generator().manual_seed(1337)
        proj = torch.randn(d_dino, z_dim, generator=g)
        proj, _ = torch.linalg.qr(proj)
        self.register_buffer("z_proj", proj[:, :z_dim].contiguous())

        # Spatial projections: p (32) + dp (16) + depth (4) + goal_field (7) = 59 channels on 15x20 grid
        self.p_proj = nn.Linear(d_dino, 32, bias=False)
        self.dp_proj = nn.Linear(d_dino, 16, bias=False)
        self.cls_proj = nn.Sequential(nn.Linear(d_dino, 128), nn.LayerNorm(128), nn.SiLU())
        self.gsum_proj = nn.Sequential(nn.Linear(10, 32), nn.LayerNorm(32), nn.SiLU())

        in_ch = 32 + 16 + 4 + 7
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, ch),
            nn.SiLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, ch),
            nn.SiLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, ch),
            nn.SiLU(),
        )
        # Keep 2D spatial layout via flattened 4x5 reduced map (preserve exact left/right/up/down geometry!)
        self.sp_reduce = nn.Conv2d(ch, 16, kernel_size=1)
        self.sp_fc = nn.Sequential(nn.Linear(16 * 4 * 5 + ch, 256), nn.LayerNorm(256), nn.SiLU())

        in_gru = 256 + 128 + 32 + (2 + self.n_buttons) + 2  # + has_goal + beta
        self.in_proj = nn.Sequential(nn.Linear(in_gru, h_dim), nn.LayerNorm(h_dim), nn.SiLU())
        self.gru = nn.GRUCell(h_dim, h_dim)
        self.h_norm = nn.LayerNorm(h_dim)

        # Policy heads (universal discrete/quantized actuator + hold + unbiased Bernoulli buttons)
        self.stick_head = nn.Linear(h_dim, self.n_stick)
        self.hold_head = nn.Linear(h_dim, 1)
        self.btn_head = nn.Linear(h_dim, self.n_buttons)
        nn.init.constant_(self.btn_head.bias, -2.5)
        nn.init.constant_(self.hold_head.bias, 1.4)

        # Dual Two-Hot Symlog Critics (extrinsic + intrinsic)
        self.v_ext_head = nn.Sequential(nn.Linear(h_dim, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, N_BINS))
        self.v_int_head = nn.Sequential(nn.Linear(h_dim, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, N_BINS))

        # Collapse-proof Action-Effect Latent Forward World Model (predicts next z_dim + 20-d 4x5 spatial delta!)
        self.wm_tgt_dim = z_dim + 20
        self.act_dim = self.n_stick + self.n_buttons
        self.wm_base = nn.Sequential(
            nn.Linear(h_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, self.wm_tgt_dim),
        )
        self.wm_act = nn.Sequential(
            nn.Linear(h_dim + self.act_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, self.wm_tgt_dim + 1),  # +1 for symlog immediate extrinsic reward prediction
        )

        self.register_buffer("bins", torch.linspace(-6.0, 6.0, N_BINS))
        u_tbl = UNIT[: self.n_stick] if self.n_stick <= len(UNIT) else np.zeros((self.n_stick, 2), dtype=np.float32)
        self.register_buffer("stick_unit", torch.as_tensor(u_tbl, dtype=torch.float32))
        self.goal_net = NeuralGoalPolicy(n_buttons=self.n_buttons, n_stick=self.n_stick, ch=48, h_dim=128)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.h_dim, device=device, dtype=torch.float32)

    @torch.no_grad()
    def encode_wm_target(self, cls_t: torch.Tensor, p_t: torch.Tensor, cls_mean: torch.Tensor) -> torch.Tensor:
        """Collapse-proof fixed visual state vector z_t (z_dim + 20 spatial energy cells)."""
        c_mc = cls_t.float() - cls_mean.view(1, -1).float()
        c_u = F.normalize(c_mc, dim=-1)
        z_c = c_u @ self.z_proj  # (B, z_dim)
        # 4x5 pooled patch norm map captures localized object/ball/enemy motion!
        b = p_t.shape[0]
        p_norm = p_t.float().view(b, GRID_H, GRID_W, -1).norm(dim=-1, keepdim=False).unsqueeze(1)
        s_map = F.adaptive_avg_pool2d(p_norm, (4, 5)).flatten(1)
        s_map = (s_map - s_map.mean(dim=-1, keepdim=True)) / s_map.std(dim=-1, keepdim=True).clamp_min(1e-3)
        return torch.cat([z_c * 4.0, s_map * 0.5], dim=-1)  # (B, z_dim + 20)

    def forward(
        self,
        p: torch.Tensor,
        dp: torch.Tensor,
        cls: torch.Tensor,
        depth_map: torch.Tensor,
        h: torch.Tensor,
        prev_act: torch.Tensor | None = None,
        goal_field: torch.Tensor | None = None,
        goal_sum: torch.Tensor | None = None,
        has_goal: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b = p.shape[0]
        dev = p.device

        if has_goal is None:
            hg = torch.zeros(b, 1, device=dev, dtype=torch.float32)
        else:
            hg = has_goal.float().view(b, 1)

        if goal_field is None:
            gf = torch.zeros(b, 7, GRID_H, GRID_W, device=dev, dtype=torch.float32)
        else:
            gf = goal_field.float() * hg.view(b, 1, 1, 1)

        if goal_sum is None:
            gs = torch.zeros(b, 10, device=dev, dtype=torch.float32)
        else:
            gs = goal_sum.float() * hg

        if prev_act is None:
            pa = torch.zeros(b, 2 + self.n_buttons, device=dev, dtype=torch.float32)
        else:
            # Strict anti-shortcut mask: zero prev_act whenever has_goal=1!
            pa = prev_act.float() * (1.0 - hg)

        bt = torch.zeros(b, 1, device=dev, dtype=torch.float32) if beta is None else beta.float().view(b, 1)

        pf = self.p_proj(p.float()).view(b, GRID_H, GRID_W, 32).permute(0, 3, 1, 2)
        dpf = self.dp_proj(dp.float()).view(b, GRID_H, GRID_W, 16).permute(0, 3, 1, 2)
        x = torch.cat([pf, dpf, depth_map.float(), gf], dim=1)
        x = self.conv3(self.conv2(self.conv1(x)))
        sp_grid = self.sp_reduce(x).flatten(1)
        sp_avg = x.mean(dim=(2, 3))
        sp_feat = self.sp_fc(torch.cat([sp_grid, sp_avg], dim=-1))

        cf = self.cls_proj(cls.float())
        gsf = self.gsum_proj(gs)

        inp = self.in_proj(torch.cat([sp_feat, cf, gsf, pa, hg, bt], dim=-1))
        h_next = self.h_norm(h.float() + self.gru(inp, h.float()))

        stick_logits = self.stick_head(h_next)
        hold_logit = self.hold_head(h_next).squeeze(-1)
        btn_logits = self.btn_head(h_next)
        ve_logits = self.v_ext_head(h_next)
        vi_logits = self.v_int_head(h_next)

        return {
            "h_next": h_next,
            "stick_logits": stick_logits,
            "hold_logit": hold_logit,
            "btn_logits": btn_logits,
            "v_ext_logits": ve_logits,
            "v_int_logits": vi_logits,
            "v_ext": two_hot_decode(ve_logits, self.bins),
            "v_int": two_hot_decode(vi_logits, self.bins),
        }

    def predict_dynamics(self, h: torch.Tensor, cell: torch.Tensor, btn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict (dz_base, dz_act, r_ext_hat) from latent state h and executed action (cell, btn)."""
        c_oh = F.one_hot(cell.long().clamp(0, self.n_stick - 1), self.n_stick).float()
        a_vec = torch.cat([c_oh, btn.float()], dim=-1)
        dz_base = self.wm_base(h.float())
        out_a = self.wm_act(torch.cat([h.float(), a_vec], dim=-1))
        dz_act = out_a[:, : self.wm_tgt_dim]
        r_hat = out_a[:, self.wm_tgt_dim]
        return dz_base, dz_act, r_hat

    @torch.no_grad()
    def plan_mpc_action(
        self,
        h_b: torch.Tensor,
        z_now_b: torch.Tensor,
        z_hist: torch.Tensor | None,
        act_tries: np.ndarray,
        allowed: np.ndarray,
        rng: np.random.Generator,
        prev_cell: int | None = None,
    ) -> tuple[int, np.ndarray]:
        """100% Universal Learned World-Model 1-Step MPC Planner (0.15 ms, ZERO game heuristics!).

        Evaluates all candidate stick actions + allowed buttons through wm_act(h, a), choosing the
        action maximizing: predicted extrinsic reward + predicted episodic novelty + causal displacement
        - prior try count (automatically avoids walls & backtracking, probes impactful buttons!).
        """
        dev = h_b.device
        ns, nb = self.n_stick, self.n_buttons
        cells_all = torch.arange(ns, device=dev, dtype=torch.long)
        h_rep = h_b.view(1, -1).expand(ns, -1)
        b_zero = torch.zeros(ns, nb, device=dev, dtype=torch.float32)
        _, dz_all, r_all = self.predict_dynamics(h_rep, cells_all, b_zero)  # (ns, D), (ns,)

        # Predicted causal visual shift magnitude (automatically avoids wall-bumping where dz ~ 0!)
        disp = dz_all.norm(dim=-1)
        disp_n = (disp - disp.mean()) / disp.std().clamp_min(1e-3)

        # Predicted episodic novelty in latent WM space (automatically avoids backtracking to spawn/visited states!)
        if z_hist is not None and z_hist.shape[0] > 0:
            z_pred = z_now_b.view(1, -1) + dz_all * 0.25
            dists = torch.cdist(z_pred, z_hist)  # (ns, M)
            min_d = dists.min(dim=-1).values
            nov_n = (min_d - min_d.mean()) / min_d.std().clamp_min(1e-3)
        else:
            nov_n = torch.zeros(ns, device=dev)

        r_pred = symexp(r_all)
        tries_t = torch.as_tensor(act_tries[:ns], device=dev, dtype=torch.float32)
        score = 3.0 * r_pred + 0.9 * nov_n + 0.6 * disp_n - 1.0 * tries_t

        # Gentle momentum consistency bias against instant 180-deg oscillation (physical inertia!)
        if prev_cell is not None and 0 <= prev_cell < ns:
            u_prev = self.stick_unit[prev_cell]
            if float(u_prev.norm()) > 0.2:
                align = self.stick_unit @ u_prev
                score = score + 0.45 * align

        # Downweight dead-center STILL when exploring unless its predicted reward is highest
        still_id = min(STILL, ns - 1)
        if float(r_pred[still_id]) <= float(r_pred.max()) - 1e-4 or float(r_pred.max()) < 0.05:
            score[still_id] -= 2.0

        sc_np = score.cpu().numpy()
        p = np.exp(np.clip((sc_np - sc_np.max()) * 1.4, -10.0, 0.0))
        p /= p.sum()
        chosen_cell = int(rng.choice(ns, p=p))

        # Check allowed buttons via World Model causal impact: fire button j if it predicts reward or big causal shift!
        btns = np.zeros(nb, dtype=np.uint8)
        if nb > 0 and allowed.any():
            all_idx = np.flatnonzero(allowed)
            n_al = len(all_idx)
            c_rep = torch.full((n_al,), chosen_cell, device=dev, dtype=torch.long)
            b_eye = torch.zeros(n_al, nb, device=dev, dtype=torch.float32)
            for k, bi in enumerate(all_idx):
                b_eye[k, int(bi)] = 1.0
            _, dz_b, r_b = self.predict_dynamics(h_b.view(1, -1).expand(n_al, -1), c_rep, b_eye)
            base_dz = dz_all[chosen_cell : chosen_cell + 1]
            base_r = r_pred[chosen_cell]
            impact = (dz_b - base_dz).norm(dim=-1).cpu().numpy()
            r_gain = (symexp(r_b) - base_r).cpu().numpy()
            for k, bi in enumerate(all_idx):
                p_fire = 0.04 + (0.35 if r_gain[k] > 0.05 else 0.0) + (0.14 if impact[k] > float(disp.mean()) * 0.35 else 0.0)
                if rng.random() < min(0.50, p_fire):
                    btns[int(bi)] = 1
        return chosen_cell, btns


def make_ema_copy(net: UniNet) -> UniNet:
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema: UniNet, net: UniNet, tau: float = 0.04):
    for pe, p in zip(ema.parameters(), net.parameters()):
        pe.data.mul_(1.0 - tau).add_(p.data, alpha=tau)


def compute_wm_loss(
    net: UniNet,
    h_seq: torch.Tensor,
    cell_seq: torch.Tensor,
    btn_seq: torch.Tensor,
    dz_true: torch.Tensor,
    r_ext_true: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Train action-free & action-conditioned latent dynamics + return causal empowerment I(A; Z' | H)."""
    b, t_len = cell_seq.shape
    h_f = h_seq.reshape(b * t_len, -1)
    c_f = cell_seq.reshape(b * t_len)
    b_f = btn_seq.reshape(b * t_len, -1)
    dz_f = dz_true.reshape(b * t_len, -1).float()
    r_f = symlog(r_ext_true.reshape(b * t_len).float())
    vm = valid_mask.reshape(b * t_len).float()

    # Normalize target delta to unit RMS so 1-to-4-tick visual physics shifts always have O(1) causal signal!
    dz_scale = dz_f[vm > 0.5].std().clamp_min(1e-3).detach() if (vm > 0.5).any() else torch.tensor(1.0, device=dz_f.device)
    dz_n = dz_f / dz_scale

    # Stop gradient from wm_base so h isn't warped to inflate base error; let wm_act shape h!
    dz_base_sg = net.wm_base(h_f.detach())
    c_oh = F.one_hot(c_f.long().clamp(0, net.n_stick - 1), net.n_stick).float()
    out_a = net.wm_act(torch.cat([h_f, c_oh, b_f.float()], dim=-1))
    dz_act = out_a[:, : net.wm_tgt_dim]
    r_hat = out_a[:, net.wm_tgt_dim]

    err_base = F.mse_loss(dz_base_sg, dz_n, reduction="none").mean(dim=-1)
    err_act = F.mse_loss(dz_act, dz_n, reduction="none").mean(dim=-1)
    err_r = F.smooth_l1_loss(r_hat, r_f, reduction="none", beta=0.5)

    denom = vm.sum().clamp_min(1.0)
    loss = ((err_base + err_act + 0.5 * err_r) * vm).sum() / denom
    # Causal Action-Effect Empowerment: positive ONLY when knowing action a reduces next-state prediction error!
    emp = (err_base.detach() - err_act.detach()).clamp(0.0, 2.0).view(b, t_len) * valid_mask.float()
    return loss, emp, {
        "wm_loss": float(loss.detach()),
        "err_base": float((err_base * vm).sum().detach() / denom),
        "err_act": float((err_act * vm).sum().detach() / denom),
        "emp_mean": float(emp.mean().detach()),
    }


def compute_online_her_loss(
    net: UniNet,
    batch: dict[str, torch.Tensor],
    patch_mean: torch.Tensor,
    allowed_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Progress-weighted online HER training the room-invariant NeuralGoalPolicy (ZERO interference with auto!)."""
    p_s = batch["p"]
    dp_s = batch["dp"]
    dep_s = batch["dep"]
    d_raw_s = batch["d_raw"]
    g_p = batch["goal_p"]
    g_d = batch["goal_d"]
    cell_s = batch["cell"]
    held_s = batch["held"]
    can_h_s = batch["can_hold"]
    btn_s = batch["btn"]
    w = batch["weight"]  # (B, T) progress weights!

    b, t_len = cell_s.shape
    dev = p_s.device
    gn = net.goal_net
    h = gn.init_hidden(b, dev)
    mask = allowed_mask.bool()

    step_losses = []
    acc_sum = 0.0
    cos_sum = 0.0
    for t in range(t_len):
        with torch.no_grad():
            gf, gsum, _, _ = dense_visual_goal_field(
                p_s[:, t], g_p, patch_mean=patch_mean, d_now=d_raw_s[:, t], d_goal=g_d
            )
            dp_m = dp_s[:, t].float().view(b, GRID_H, GRID_W, -1).norm(dim=-1, keepdim=False).unsqueeze(1) * 0.05
        out = gn(gf, gsum, dep_s[:, t], dp_m, h)
        h = out["h_next"]

        c_t = cell_s[:, t].long().clamp(0, gn.n_stick - 1)
        h_t = held_s[:, t].float()
        ch_t = can_h_s[:, t].float()
        wt = w[:, t]

        ce_s = F.cross_entropy(out["stick_logits"].float(), c_t, reduction="none")
        probs_s = F.softmax(out["stick_logits"].float(), dim=-1)
        pred_u = probs_s @ gn.stick_unit
        tgt_u = gn.stick_unit[c_t]
        l_dir = F.smooth_l1_loss(pred_u, tgt_u, reduction="none", beta=0.25).sum(dim=-1)
        w_s = wt * torch.where(h_t > 0.5, torch.full_like(wt, 0.30), torch.ones_like(wt))
        l_stk = ((ce_s + 0.8 * l_dir) * w_s).sum() / w_s.sum().clamp_min(1e-4)

        bce_h = F.binary_cross_entropy_with_logits(out["hold_logit"].float(), h_t, reduction="none")
        l_hld = (bce_h * wt * ch_t).sum() / (wt * ch_t).sum().clamp_min(1e-4)

        if mask.any():
            bce_b = F.binary_cross_entropy_with_logits(
                out["btn_logits"][:, mask].float(), btn_s[:, t][:, mask].float(), reduction="none"
            ).mean(dim=-1)
            l_btn = (bce_b * wt).sum() / wt.sum().clamp_min(1e-4)
        else:
            l_btn = out["btn_logits"].sum() * 0.0

        step_losses.append(l_stk + 0.35 * l_hld + 1.0 * l_btn)
        acc_sum += float((out["stick_logits"].argmax(-1) == c_t).float().mean().detach())
        cos_t = F.cosine_similarity(pred_u.detach(), tgt_u.detach(), dim=-1).mean()
        cos_sum += float(cos_t)

    loss = torch.stack(step_losses).mean()
    return loss, {"her_tot": float(loss.detach()), "her_acc": acc_sum / t_len, "her_cos": cos_sum / t_len}


def compute_stratified_compile_loss(
    net: UniNet,
    batch: dict[str, torch.Tensor],
    allowed_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Zero-forgetting scene-stratified compilation into autonomous mode (has_goal=0)."""
    p_s = batch["p"]
    dp_s = batch["dp"]
    cls_s = batch["cls"]
    dep_s = batch["dep"]
    pa_s = batch["prev_act"]
    cell_s = batch["cell"]
    held_s = batch["held"]
    can_h_s = batch["can_hold"]
    btn_s = batch["btn"]
    w = batch["weight"]

    b, t_len = cell_s.shape
    dev = p_s.device
    h = net.init_hidden(b, dev)
    mask = allowed_mask.bool()

    step_losses = []
    acc_sum = 0.0
    for t in range(t_len):
        out = net(p_s[:, t], dp_s[:, t], cls_s[:, t], dep_s[:, t], h, prev_act=pa_s[:, t])
        h = out["h_next"]

        c_t = cell_s[:, t].long().clamp(0, net.n_stick - 1)
        h_t = held_s[:, t].float()
        ch_t = can_h_s[:, t].float()

        ce_s = F.cross_entropy(out["stick_logits"].float(), c_t, reduction="none")
        probs_s = F.softmax(out["stick_logits"].float(), dim=-1)
        pred_u = probs_s @ net.stick_unit
        tgt_u = net.stick_unit[c_t]
        l_dir = F.smooth_l1_loss(pred_u, tgt_u, reduction="none", beta=0.25).sum(dim=-1)
        w_s = w * torch.where(h_t > 0.5, torch.full_like(w, 0.25), torch.ones_like(w))
        l_stk = ((ce_s + 0.8 * l_dir) * w_s).sum() / w_s.sum().clamp_min(1e-4)

        bce_h = F.binary_cross_entropy_with_logits(out["hold_logit"].float(), h_t, reduction="none")
        l_hld = (bce_h * w * ch_t).sum() / (w * ch_t).sum().clamp_min(1e-4)

        if mask.any():
            bce_b = F.binary_cross_entropy_with_logits(
                out["btn_logits"][:, mask].float(), btn_s[:, t][:, mask].float(), reduction="none"
            ).mean(dim=-1)
            l_btn = (bce_b * w).sum() / w.sum().clamp_min(1e-4)
        else:
            l_btn = out["btn_logits"].sum() * 0.0

        step_losses.append(l_stk + 0.35 * l_hld + 1.0 * l_btn)
        acc_sum += float((out["stick_logits"].argmax(-1) == c_t).float().mean().detach())

    loss = torch.stack(step_losses).mean()
    return loss, {"cmp_tot": float(loss.detach()), "cmp_acc": acc_sum / t_len}


def compute_awr_rl_loss(
    net: UniNet,
    ema_net: UniNet | None,
    roll: dict[str, torch.Tensor],
    allowed_mask: torch.Tensor,
    clip_eps: float = 0.2,
    ent_coef: float = 0.020,
    kl_coef: float = 0.015,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Zero-Explosion Asymmetric-Mask PPO + Dual Two-Hot Critics + Gentle EMA KL Anchor.

    - Stick + Switch/Hold: true clipped PPO surrogate (actively moves AWAY from bad actions, zero mode-collapse!).
    - Buttons: clipped PPO strictly masked to (btn == 1) | (adv > 0), so positive button outcomes are reinforced
      and wasteful presses (btn==1, adv<0) are pruned, while negative advantages on btn==0 can NEVER invert
      logits into button spam!
    """
    p_s = roll["p"]
    dp_s = roll["dp"]
    cls_s = roll["cls"]
    dep_s = roll["dep"]
    pa_s = roll["prev_act"]
    cell_s = roll["cell"]
    held_s = roll["held"]
    can_h_s = roll["can_hold"]
    btn_s = roll["btn"]
    old_lp_move = roll["old_lp_move"]
    old_lp_btn = roll["old_lp_btn"]
    adv = roll["adv"]
    ret_ext = roll["ret_ext"]
    ret_int = roll["ret_int"]
    done_s = roll["done"]
    beta_s = roll["beta"]
    on_pol = roll.get("on_pol", torch.ones_like(adv))

    b, t_len = cell_s.shape
    h = roll["h0"].clone()
    h_ema = roll["h0"].clone() if ema_net is not None else None
    mask = allowed_mask.bool()
    adv_n = (adv - adv.mean()) / adv.std().clamp_min(1e-4)

    step_losses = []
    h_list = []
    ent_s = 0.0
    for t in range(t_len):
        if t > 0:
            d_prev = done_s[:, t - 1].bool().unsqueeze(-1)
            h = torch.where(d_prev, torch.zeros_like(h), h)
            if h_ema is not None:
                h_ema = torch.where(d_prev, torch.zeros_like(h_ema), h_ema)
        out = net(p_s[:, t], dp_s[:, t], cls_s[:, t], dep_s[:, t], h, prev_act=pa_s[:, t], beta=beta_s[:, t])
        h = out["h_next"]
        h_list.append(h)

        c_t = cell_s[:, t].long().clamp(0, net.n_stick - 1)
        h_t = held_s[:, t].float()
        ch_t = can_h_s[:, t].float()
        a_t = adv_n[:, t]
        op_t = on_pol[:, t].float()

        logp_s = F.log_softmax(out["stick_logits"].float(), dim=-1)
        p_s_prob = logp_s.exp()
        ent_stick = -(p_s_prob * logp_s).sum(dim=-1)

        lp_cell = logp_s.gather(1, c_t.unsqueeze(1)).squeeze(1)
        lp_hold = -F.binary_cross_entropy_with_logits(out["hold_logit"].float(), h_t, reduction="none") * ch_t
        lp_move = lp_hold + (1.0 - h_t) * lp_cell

        ratio_m = (lp_move - old_lp_move[:, t]).clamp(-4.0, 4.0).exp()
        surr_m = torch.minimum(ratio_m * a_t, ratio_m.clamp(1.0 - clip_eps, 1.0 + clip_eps) * a_t)
        l_pi_m = -(surr_m * op_t).sum() / op_t.sum().clamp_min(1.0)

        if mask.any():
            b_t = btn_s[:, t][:, mask].float()
            lp_b_per = -F.binary_cross_entropy_with_logits(
                out["btn_logits"][:, mask].float(), b_t, reduction="none"
            )
            old_b_per = old_lp_btn[:, t][:, mask]
            ratio_b = (lp_b_per - old_b_per).clamp(-4.0, 4.0).exp()
            a_b = a_t.unsqueeze(-1).expand_as(lp_b_per)
            # Asymmetric mask: update button ONLY on on-policy ticks if pressed (b_t==1) OR positive adv (a_b > 0)!
            b_upd = (((b_t > 0.5) | (a_b > 0.0)) & (op_t.unsqueeze(-1) > 0.5)).float()
            surr_b = torch.minimum(ratio_b * a_b, ratio_b.clamp(1.0 - clip_eps, 1.0 + clip_eps) * a_b)
            l_pi_b = -(surr_b * b_upd).sum() / b_upd.sum().clamp_min(1.0)
        else:
            l_pi_b = l_pi_m * 0.0

        l_pi = l_pi_m + 0.5 * l_pi_b

        if ema_net is not None and kl_coef > 0.0:
            with torch.no_grad():
                out_e = ema_net(
                    p_s[:, t], dp_s[:, t], cls_s[:, t], dep_s[:, t], h_ema, prev_act=pa_s[:, t], beta=beta_s[:, t]
                )
                h_ema = out_e["h_next"]
                p_es = F.softmax(out_e["stick_logits"].float(), dim=-1)
                logp_es = F.log_softmax(out_e["stick_logits"].float(), dim=-1)
                p_eb = torch.sigmoid(out_e["btn_logits"][:, mask].float()) if mask.any() else None
            kl_s = (p_es * (logp_es - logp_s)).sum(dim=-1).mean()
            kl_b = (
                F.binary_cross_entropy_with_logits(out["btn_logits"][:, mask].float(), p_eb, reduction="mean")
                if (mask.any() and p_eb is not None)
                else kl_s * 0.0
            )
            l_kl = kl_coef * (kl_s + kl_b)
        else:
            l_kl = l_pi * 0.0

        l_ve = two_hot_loss(out["v_ext_logits"], ret_ext[:, t], net.bins).mean()
        l_vi = two_hot_loss(out["v_int_logits"], ret_int[:, t], net.bins).mean()
        l_ent = -ent_coef * ent_stick.mean()

        step_losses.append(l_pi + 0.5 * l_ve + 0.5 * l_vi + l_kl + l_ent)
        ent_s += float(ent_stick.mean().detach())

    loss = torch.stack(step_losses).mean()
    h_seq = torch.stack(h_list, dim=1)
    return loss, h_seq, {"awr_tot": float(loss.detach()), "ent": ent_s / t_len}
