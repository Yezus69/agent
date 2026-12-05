import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.brain.triad.motor import (
    DIR_BUTTONS,
    OPPOSITE_BUTTONS,
    OUTER32,
    OUTER_UNIT,
    STILL,
    UNIT,
    apply_button_hygiene,
    loss_jacobian,
    measure_visual_flow,
    steer_to_cells,
)
from couch.brain.triad.memory import GRID_H, GRID_W, MODES, _patch_3x3_descriptors

N_MODES = len(MODES)


def _make_xy_grid() -> torch.Tensor:
    xs = torch.linspace(0.5 / GRID_W, 1.0 - 0.5 / GRID_W, GRID_W)
    ys = torch.linspace(0.5 / GRID_H, 1.0 - 0.5 / GRID_H, GRID_H)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=0)  # (2, H, W) in [0, 1]


def mode_directional_prior(
    tx: np.ndarray,
    ty: np.ndarray,
    mode_idx: np.ndarray,
    has_goal: np.ndarray,
    escape_sign: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Universal 3D/1P screen-plane directional prior from tracked visual target (tx, ty) in [0, 1].

    Maps screen position relative to center-lower avatar/reticle (0.5, 0.72) into (vx, vy)
    in camera-plane coordinates:
      - x > 0.5 -> right (+vx), x < 0.5 -> left (-vx)
      - y < 0.75 -> ahead/away from camera (+vy), y > 0.80 -> back toward camera (-vy)
    """
    n = len(tx)
    dx = (np.asarray(tx, dtype=np.float32) - 0.5) * 2.0  # [-1, 1]
    ty_a = np.asarray(ty, dtype=np.float32)
    # Forward component: positive when target is above lower-edge feet (0.76), negative when in lower foreground (toward camera)
    dy_raw = (0.76 - ty_a) / 0.52
    vy_pos = np.where(np.abs(dx) > 0.55, np.clip(dy_raw, 0.15, 0.55), np.clip(dy_raw, 0.25, 1.0))
    vy_neg = np.clip((0.76 - ty_a) / 0.20, -0.95, -0.15)
    vy_app = np.where(ty_a > 0.76, vy_neg, vy_pos)

    vx = np.zeros(n, dtype=np.float32)
    vy = np.zeros(n, dtype=np.float32)
    for i in range(n):
        m = MODES[int(mode_idx[i])] if bool(has_goal[i]) else "APPROACH"
        if m in ("APPROACH", "JUMP_TO", "INTERACT"):
            vx[i] = np.clip(dx[i] * 1.35, -1.0, 1.0)
            vy[i] = float(vy_app[i])
        elif m == "CONFIRM":
            vx[i] = 0.0
            vy[i] = 0.0
        elif m == "SCAN_LEFT":
            # Smoothly arc left so 3rd-person/1st-person camera orbits left cleanly without wall-grinding
            vx[i] = -1.0
            vy[i] = 0.22
        elif m == "SCAN_RIGHT":
            vx[i] = 1.0
            vy[i] = 0.22
        elif m == "RETREAT":
            # Walk cleanly toward camera / away from entrance door or dead end so 3P camera orbits around
            if abs(float(dx[i])) > 0.12:
                vx[i] = float(np.sign(dx[i])) * 0.65
            else:
                vx[i] = float(escape_sign[i]) * 0.55
            vy[i] = -0.85
        else:
            vx[i] = float(dx[i])
            vy[i] = float(vy_app[i])
    return vx, vy


class TriadNet(nn.Module):
    """Unified System-1 Grounded Goal-Conditioned Visuomotor Network (10-60 Hz, <5 ms on top of Eye).

    Takes frozen DINOv3 patches + Depth-Anything-V2 + EpisodicWorkingMemory spatial maps
    + optional System-2 tracked goal heatmap, preserving full 15x20 spatial geometry.
    Outputs:
      - ptr_auto:  (B, 300) autonomous spatial target logits (compiles winning System-2 & frontier goals)
      - q_patch:   (B, 300) predicted real-outcome value of targeting each patch
      - res_stick: (B, 2)   learned residual (d_vx, d_vy) refining calibrated Jacobian steering
      - btn_logits:(B, nb)  learned button probabilities (jump/interact/attack/confirm/crouch)
      - value:     (B,)     state-goal scalar critic V(s, g) for advantage-weighted outcome RL
    """

    def __init__(self, n_buttons: int, d_dino: int = 768, ch: int = 96, h_dim: int = 256):
        super().__init__()
        self.n_buttons = int(n_buttons)
        self.d_dino = int(d_dino)
        self.ch = int(ch)
        self.h_dim = int(h_dim)

        # Self-supervised 2x2 visuomotor Jacobian (calibrated in ~12s on Day 0, zero LLM)
        self.J = nn.Parameter(torch.eye(2, dtype=torch.float32))
        self.register_buffer("flow_scale", torch.ones(2, dtype=torch.float32))
        self.register_buffer("stall_thr", torch.tensor(0.962, dtype=torch.float32))
        self.register_buffer("xy_grid", _make_xy_grid())  # (2, 15, 20)

        # Spatial input projections
        self.proj_p = nn.Sequential(nn.LayerNorm(d_dino), nn.Linear(d_dino, ch))
        self.proj_d = nn.Sequential(nn.LayerNorm(d_dino), nn.Linear(d_dino, 32))
        self.proj_c = nn.Sequential(nn.LayerNorm(d_dino), nn.Linear(d_dino, 64))

        # Channels: proj_p(ch) + proj_d(32) + depth(4) + mem_maps(3) + goal_hm(1) + xy(2) = ch + 42
        in_ch = ch + 32 + 4 + 3 + 1 + 2
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
            nn.GELU(),
        )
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

        # Autonomous spatial goal pointer & patch outcome value heads
        self.ptr_auto = nn.Conv2d(ch, 1, 1)
        self.q_patch = nn.Conv2d(ch, 1, 1)

        # Recurrent temporal motor core (handles smooth momentum, jumps, camera arcs, boss timing)
        # Pooled features: f_goal(ch) + f_avg(ch) + f_max(ch) + f_cls(64) + m_scene(12) + mode(6) + has_goal(1) + xy_g(2)
        feat_dim = ch * 3 + 64 + 12 + N_MODES + 1 + 2
        self.in_gru = nn.Sequential(nn.Linear(feat_dim, h_dim), nn.LayerNorm(h_dim), nn.GELU())
        self.gru = nn.GRUCell(h_dim, h_dim)
        self.h_ln = nn.LayerNorm(h_dim)

        # Residual motor head initialized near zero so Day-0 calibrated Jacobian works cleanly immediately
        self.motor_mlp = nn.Sequential(nn.Linear(h_dim, 128), nn.GELU())
        self.stick_res = nn.Linear(128, 2)
        self.stick_logstd = nn.Parameter(torch.full((2,), -1.2))
        self.btn_head = nn.Linear(128, self.n_buttons)
        self.value_head = nn.Sequential(nn.Linear(h_dim, 128), nn.GELU(), nn.Linear(128, 1))

        nn.init.zeros_(self.stick_res.weight)
        nn.init.zeros_(self.stick_res.bias)
        nn.init.constant_(self.btn_head.bias, -2.0)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(int(batch_size), self.h_dim, device=device, dtype=torch.float32)

    def polar_R(self) -> torch.Tensor:
        u, _, vt = torch.linalg.svd(self.J.float())
        return u @ vt

    def forward(
        self,
        p: torch.Tensor,
        dp: torch.Tensor,
        cls: torch.Tensor,
        depth_map: torch.Tensor,
        mem_maps: torch.Tensor,
        m_scene: torch.Tensor,
        goal_hm: torch.Tensor,
        has_goal: torch.Tensor,
        mode_idx: torch.Tensor,
        h_prev: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b = p.shape[0]
        fp = self.proj_p(p.float()).view(b, GRID_H, GRID_W, self.ch).permute(0, 3, 1, 2)
        fd = self.proj_d(dp.float()).view(b, GRID_H, GRID_W, 32).permute(0, 3, 1, 2)
        dep = depth_map.float()
        mm = mem_maps.float()
        ghm = (goal_hm.float() * has_goal.float().view(b, 1, 1)).unsqueeze(1)
        xy = self.xy_grid.unsqueeze(0).expand(b, -1, -1, -1)

        x = self.conv1(torch.cat([fp, fd, dep, mm, ghm, xy], dim=1))
        x = x + self.conv2(x)
        x = x + self.conv3(x)

        ptr_logits = self.ptr_auto(x).flatten(1)  # (B, 300)
        q_vals = self.q_patch(x).flatten(1)  # (B, 300)

        # Suppress known dead-end and recently-exited patches in autonomous target selection
        bad_flat = mm[:, 0].flatten(1)
        rev_flat = mm[:, 1].flatten(1)
        auto_score = ptr_logits + 0.5 * q_vals - 2.5 * bad_flat - 1.2 * rev_flat
        w_auto = F.softmax(auto_score, dim=-1)

        # Blend external System-2 heatmap (when active) vs autonomous spatial goal
        hg = has_goal.float().view(b, 1)
        w_ext = goal_hm.float().flatten(1)
        w_ext = w_ext / w_ext.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        w_act = hg * w_ext + (1.0 - hg) * w_auto  # (B, 300)

        xy_flat = self.xy_grid.flatten(1).T  # (300, 2)
        xy_act = w_act @ xy_flat  # (B, 2) in [0, 1]

        x_flat = x.flatten(2)  # (B, ch, 300)
        f_goal = torch.bmm(x_flat, w_act.unsqueeze(-1)).squeeze(-1)
        f_avg = x_flat.mean(dim=-1)
        f_max = x_flat.amax(dim=-1)
        f_cls = self.proj_c(cls.float())
        m_oh = F.one_hot(mode_idx.long().clamp(0, N_MODES - 1), N_MODES).float()

        gru_in = self.in_gru(torch.cat([f_goal, f_avg, f_max, f_cls, m_scene.float(), m_oh, hg, xy_act], dim=-1))
        h_next = self.h_ln(self.gru(gru_in, h_prev.float()) + gru_in)

        m_feat = self.motor_mlp(h_next)
        res_stick = torch.tanh(self.stick_res(m_feat))
        btn_logits = self.btn_head(m_feat)
        val = self.value_head(h_next).squeeze(-1)

        return {
            "ptr_logits": ptr_logits,
            "q_patch": q_vals,
            "w_auto": w_auto,
            "xy_act": xy_act,
            "res_stick": res_stick,
            "btn_logits": btn_logits,
            "value": val,
            "h_next": h_next,
        }


@torch.no_grad()
def calibrate_jacobian(
    env,
    eye,
    net: TriadNet,
    buttons: tuple[str, ...],
    steps: int = 160,
    warmup: int = 15,
    seed: int = 0,
) -> dict:
    """Self-supervised Phase-0 visuomotor calibration (~12s, 0 LLM, 0 telemetry, H1-H6 strict).

    Runs 4-tick smooth random outer-ring stick bursts and measures 2-tick DINOv3+Depth
    egomotion flow (exact R1085 protocol) to fit the 2x2 camera-plane Jacobian J and
    auto-calibrate the background-patch stall threshold.
    """
    rng = np.random.default_rng(int(seed))
    n = env.n
    nb = len(buttons)
    frames = env.initial_frames().copy()
    still = np.zeros((n, 1 + nb), dtype=np.uint8)
    still[:, 0] = STILL
    for _ in range(int(warmup)):
        frames = env.step(still).copy()

    eye.reset(n)
    obs0 = eye.step(frames, first=np.ones(n, dtype=bool))
    p_hist = [obs0["p"].clone()]
    d_hist = [obs0["depth_raw"].clone()]

    cells = rng.choice(OUTER32, size=n).astype(np.uint8)
    burst = np.zeros(n, dtype=np.int32)
    U_list, F_list, sim4_list = [], [], []

    for t in range(int(steps)):
        re = (burst >= 4) | env.dones()
        if re.any():
            cells[re] = rng.choice(OUTER32, size=int(re.sum())).astype(np.uint8)
            burst[re] = 0
        pad = np.zeros((n, 1 + nb), dtype=np.uint8)
        pad[:, 0] = cells
        frames = env.step(pad).copy()
        dones = env.dones().copy()
        obs = eye.step(frames, first=dones)

        if t >= 4 and (~dones).any():
            sim4_list.append(obs["sim4"][~dones])

        p_hist.append(obs["p"].clone())
        d_hist.append(obs["depth_raw"].clone())
        burst += 1
        if len(p_hist) >= 3:
            keep_m = (burst >= 3) & (~dones)
            if keep_m.any():
                flow, valid = measure_visual_flow(p_hist[-3], p_hist[-1], d_hist[-3], d_hist[-1])
                ok = valid.cpu().numpy() & keep_m
                if ok.any():
                    U_list.append(torch.from_numpy(UNIT[cells[ok]]).to(net.J.device))
                    F_list.append(flow[ok].to(net.J.device))
        if len(p_hist) > 3:
            p_hist.pop(0)
            d_hist.pop(0)

    if sim4_list:
        s4_all = np.concatenate(sim4_list)
        thr = float(np.clip(np.percentile(s4_all, 95), 0.92, 0.985))
        net.stall_thr.fill_(thr)

    n_pairs = 0
    if U_list:
        U = torch.cat(U_list, dim=0)
        FL = torch.cat(F_list, dim=0)
        n_pairs = int(len(U))
        scale = FL.std(dim=0).clamp_min(1e-4)
        net.flow_scale.copy_(scale)
        with torch.enable_grad():
            opt = torch.optim.Adam([net.J], lr=5e-2)
            for _ in range(250):
                opt.zero_grad()
                loss = loss_jacobian(net, U, FL)
                loss.backward()
                opt.step()

    R = net.polar_R().detach().cpu().numpy()
    ang = math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0])))
    return {
        "n_flow": n_pairs,
        "angle_deg": round(ang, 2),
        "det_R": round(float(np.linalg.det(R)), 3),
        "stall_thr": round(float(net.stall_thr.item()), 4),
    }


def compute_triad_losses(
    net: TriadNet,
    batch: dict[str, torch.Tensor],
    allowed_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unified 3-loss System-1 training objective (Zero VLM scalar reward; pure real outcomes!).

    1. Goal Distillation (ptr_auto): compile winning System-2 targets & breakthrough paths.
    2. Patch Outcome Value (q_patch): predict real positive/negative outcome per targeted patch.
    3. Advantage-Weighted Outcome RL + HER Motor Policy (res_stick, btn_logits, value):
       optimize real physical outcomes & hindsight goal reaching to surpass System 2 & humans.
    """
    out = net(
        batch["p"],
        batch["dp"],
        batch["cls"],
        batch["depth_map"],
        batch["mem_maps"],
        batch["m_scene"],
        batch["goal_hm"],
        batch["has_goal"],
        batch["mode_idx"],
        batch["h_prev"],
    )

    # 1. Autonomous pointer compilation (STRICTLY masked by 1 - has_goal so conv1 cannot shortcut-copy ghm!)
    ptr_w = batch["ptr_weight"] * (1.0 - batch["has_goal"].float()).clamp(0.0, 1.0)  # (B,) >= 0
    if float(ptr_w.sum()) > 1e-4:
        tgt_xy = batch["tgt_xy"]  # (B, 2) in [0, 1]
        xy_flat = net.xy_grid.flatten(1).T.unsqueeze(0)  # (1, 300, 2)
        d2 = ((xy_flat - tgt_xy.unsqueeze(1)) ** 2).sum(dim=-1)
        q_tgt = F.softmax(-d2 / (2.0 * 0.11 * 0.11), dim=-1)
        log_q = torch.log(q_tgt.clamp_min(1e-8))
        kl = (q_tgt * (log_q - F.log_softmax(out["ptr_logits"], dim=-1))).sum(dim=-1)
        l_ptr = (kl * ptr_w).sum() / ptr_w.sum().clamp_min(1e-4)
    else:
        l_ptr = out["ptr_logits"].sum() * 0.0

    # 2. Patch outcome value prediction at the targeted patch cell
    q_w = batch["q_weight"]
    if float(q_w.sum()) > 1e-4:
        idx = batch["tgt_patch_idx"].long().clamp(0, GRID_H * GRID_W - 1)
        q_pred = out["q_patch"].gather(1, idx.unsqueeze(1)).squeeze(1)
        l_q = (F.smooth_l1_loss(q_pred, batch["q_target"], reduction="none", beta=0.5) * q_w).sum() / q_w.sum().clamp_min(1e-4)
    else:
        l_q = out["q_patch"].sum() * 0.0

    # 3. Critic + Advantage-Weighted Outcome RL & HER motor policy
    ret = batch["ret"]
    val_w = batch.get("val_weight")
    if val_w is None:
        l_val = F.smooth_l1_loss(out["value"], ret, beta=1.0)
        adv = ret - out["value"].detach()
        adv_norm = (adv - adv.mean()) / adv.std().clamp_min(0.25)
        awr_w = torch.exp((adv_norm * 0.7).clamp(-2.5, 2.5))
    else:
        vw = val_w.float()
        if float(vw.sum()) > 1e-4:
            l_val = (F.smooth_l1_loss(out["value"], ret, reduction="none", beta=1.0) * vw).sum() / vw.sum().clamp_min(1e-4)
            adv = ret - out["value"].detach()
            adv_m = (adv * vw).sum() / vw.sum().clamp_min(1e-4)
            adv_sd = (((adv - adv_m) ** 2) * vw).sum().div(vw.sum().clamp_min(1e-4)).sqrt().clamp_min(0.25)
            awr_real = torch.exp(((adv - adv_m) / adv_sd * 0.7).clamp(-2.5, 2.5))
            awr_w = torch.where(vw > 0.5, awr_real, torch.ones_like(awr_real))
        else:
            l_val = out["value"].sum() * 0.0
            awr_w = torch.ones_like(ret)
    # Combine AWR outcome weight with clean-HER mask
    motor_w = awr_w * batch["motor_weight"]
    w_sum = motor_w.sum().clamp_min(1e-4)

    # Target residual stick = actual executed camera-plane vector - Jacobian prior vector
    tgt_res = (batch["exec_v"] - batch["prior_v"]).clamp(-1.0, 1.0)
    l_stick = (F.smooth_l1_loss(out["res_stick"], tgt_res, reduction="none", beta=0.25).mean(dim=-1) * motor_w).sum() / w_sum

    mask = allowed_mask.bool()
    if mask.any():
        # Unbiased BCE (pos_weight=1.0) prevents autocatalytic dry-land A-jump spam under online self-imitation
        bce = F.binary_cross_entropy_with_logits(
            out["btn_logits"][:, mask], batch["exec_btn"][:, mask], reduction="none"
        ).mean(dim=-1)
        l_btn = (bce * motor_w).sum() / w_sum
    else:
        l_btn = out["btn_logits"].sum() * 0.0

    # Mild regularization on residual magnitude so calibrated prior stays stable unless outcomes justify overriding
    l_reg = 0.02 * (out["res_stick"] ** 2).mean()
    total = 1.0 * l_ptr + 0.5 * l_q + 0.5 * l_val + 1.5 * l_stick + 1.0 * l_btn + l_reg
    stats = {
        "tot": float(total.detach()),
        "ptr": float(l_ptr.detach()),
        "q": float(l_q.detach()),
        "val": float(l_val.detach()),
        "stk": float(l_stick.detach()),
        "btn": float(l_btn.detach()),
    }
    return total, stats


def compute_triad_sequence_loss(
    net: TriadNet,
    seq: dict[str, torch.Tensor],
    allowed_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-step BPTT loss over (B, T, ...) chunks so GRU recurrent dynamics get exact temporal grads."""
    b, t_len = seq["has_goal"].shape
    h = seq["h_init"].float()
    dones = seq["done"].bool()
    totals = []
    acc = {"tot": 0.0, "ptr": 0.0, "q": 0.0, "val": 0.0, "stk": 0.0, "btn": 0.0}

    for t in range(t_len):
        if t > 0:
            rst = dones[:, t - 1].unsqueeze(-1)
            h = torch.where(rst, torch.zeros_like(h), h)
        step_b = {
            "p": seq["p"][:, t],
            "dp": seq["dp"][:, t],
            "cls": seq["cls"][:, t],
            "depth_map": seq["depth_map"][:, t],
            "mem_maps": seq["mem_maps"][:, t],
            "m_scene": seq["m_scene"][:, t],
            "goal_hm": seq["goal_hm"][:, t],
            "has_goal": seq["has_goal"][:, t],
            "mode_idx": seq["mode_idx"][:, t],
            "h_prev": h,
            "ptr_weight": seq["ptr_weight"][:, t],
            "tgt_xy": seq["tgt_xy"][:, t],
            "q_weight": seq["q_weight"][:, t],
            "tgt_patch_idx": seq["tgt_patch_idx"][:, t],
            "q_target": seq["q_target"][:, t],
            "ret": seq["ret"][:, t],
            "motor_weight": seq["motor_weight"][:, t],
            "exec_v": seq["exec_v"][:, t],
            "prior_v": seq["prior_v"][:, t],
            "exec_btn": seq["exec_btn"][:, t],
        }
        out = net(
            step_b["p"],
            step_b["dp"],
            step_b["cls"],
            step_b["depth_map"],
            step_b["mem_maps"],
            step_b["m_scene"],
            step_b["goal_hm"],
            step_b["has_goal"],
            step_b["mode_idx"],
            h,
        )
        h = out["h_next"]

        ptr_w = step_b["ptr_weight"] * (1.0 - step_b["has_goal"].float()).clamp(0.0, 1.0)
        if float(ptr_w.sum()) > 1e-4:
            xy_flat = net.xy_grid.flatten(1).T.unsqueeze(0)
            d2 = ((xy_flat - step_b["tgt_xy"].unsqueeze(1)) ** 2).sum(dim=-1)
            q_tgt = F.softmax(-d2 / (2.0 * 0.11 * 0.11), dim=-1)
            log_q = torch.log(q_tgt.clamp_min(1e-8))
            kl = (q_tgt * (log_q - F.log_softmax(out["ptr_logits"], dim=-1))).sum(dim=-1)
            l_ptr = (kl * ptr_w).sum() / ptr_w.sum().clamp_min(1e-4)
        else:
            l_ptr = out["ptr_logits"].sum() * 0.0

        q_w = step_b["q_weight"]
        if float(q_w.sum()) > 1e-4:
            idx = step_b["tgt_patch_idx"].long().clamp(0, GRID_H * GRID_W - 1)
            q_pred = out["q_patch"].gather(1, idx.unsqueeze(1)).squeeze(1)
            l_q = (F.smooth_l1_loss(q_pred, step_b["q_target"], reduction="none", beta=0.5) * q_w).sum() / q_w.sum().clamp_min(1e-4)
        else:
            l_q = out["q_patch"].sum() * 0.0

        ret = step_b["ret"]
        val_w = seq.get("val_weight")
        if val_w is None:
            l_val = F.smooth_l1_loss(out["value"], ret, beta=1.0)
            adv = ret - out["value"].detach()
            adv_norm = (adv - adv.mean()) / adv.std().clamp_min(0.25)
            awr_w = torch.exp((adv_norm * 0.7).clamp(-2.5, 2.5))
        else:
            vw = val_w[:, t].float()
            if float(vw.sum()) > 1e-4:
                l_val = (F.smooth_l1_loss(out["value"], ret, reduction="none", beta=1.0) * vw).sum() / vw.sum().clamp_min(1e-4)
                adv = ret - out["value"].detach()
                adv_m = (adv * vw).sum() / vw.sum().clamp_min(1e-4)
                adv_sd = (((adv - adv_m) ** 2) * vw).sum().div(vw.sum().clamp_min(1e-4)).sqrt().clamp_min(0.25)
                awr_real = torch.exp(((adv - adv_m) / adv_sd * 0.7).clamp(-2.5, 2.5))
                awr_w = torch.where(vw > 0.5, awr_real, torch.ones_like(awr_real))
            else:
                l_val = out["value"].sum() * 0.0
                awr_w = torch.ones_like(ret)
        motor_w = awr_w * step_b["motor_weight"]
        w_sum = motor_w.sum().clamp_min(1e-4)

        tgt_res = (step_b["exec_v"] - step_b["prior_v"]).clamp(-1.0, 1.0)
        l_stick = (F.smooth_l1_loss(out["res_stick"], tgt_res, reduction="none", beta=0.25).mean(dim=-1) * motor_w).sum() / w_sum

        mask = allowed_mask.bool()
        if mask.any():
            bce = F.binary_cross_entropy_with_logits(
                out["btn_logits"][:, mask], step_b["exec_btn"][:, mask], reduction="none"
            ).mean(dim=-1)
            l_btn = (bce * motor_w).sum() / w_sum
        else:
            l_btn = out["btn_logits"].sum() * 0.0

        l_reg = 0.02 * (out["res_stick"] ** 2).mean()
        step_tot = 1.0 * l_ptr + 0.5 * l_q + 0.5 * l_val + 1.5 * l_stick + 1.0 * l_btn + l_reg
        totals.append(step_tot)
        acc["tot"] += float(step_tot.detach())
        acc["ptr"] += float(l_ptr.detach())
        acc["q"] += float(l_q.detach())
        acc["val"] += float(l_val.detach())
        acc["stk"] += float(l_stick.detach())
        acc["btn"] += float(l_btn.detach())

    mean_loss = torch.stack(totals).mean()
    return mean_loss, {k: v / float(t_len) for k, v in acc.items()}


def apply_goal_dropout(
    seq: dict[str, torch.Tensor],
    drop_prob: float = 0.60,
    rng: np.random.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Randomly drop external S2 goals on Scout chunks so ptr_auto & solo motor compile purely from pixels."""
    if drop_prob <= 0.0:
        return seq
    b, t_len = seq["has_goal"].shape
    has_any = (seq["has_goal"].mean(dim=1) > 0.1).cpu().numpy()
    # Keep routine JUMP_TO chunks goal-conditioned unless they achieved a breakthrough (ptr_weight >= 1.5),
    # so shoreline/hill JUMP_TO A-taps never leak into solo dry-land APPROACH!
    is_jump = (seq["mode_idx"] == 1).any(dim=1).cpu().numpy()
    is_breakthrough = (seq["ptr_weight"].amax(dim=1) >= 1.5).cpu().numpy()
    eligible = has_any & ((~is_jump) | is_breakthrough)
    if not eligible.any():
        return seq
    r = np.random.default_rng() if rng is None else rng
    drop = eligible & (r.random(b) < float(drop_prob))
    if not drop.any():
        return seq

    out = dict(seq)
    has_goal = seq["has_goal"].clone()
    goal_hm = seq["goal_hm"].clone()
    mode_idx = seq["mode_idx"].clone()
    prior_v = seq["prior_v"].clone()
    tgt_xy_np = seq["tgt_xy"].detach().cpu().numpy()
    zeros_m = np.zeros(t_len, dtype=np.int64)
    zeros_hg = np.zeros(t_len, dtype=bool)
    ones_esc = np.ones(t_len, dtype=np.float32)

    for i in np.flatnonzero(drop):
        has_goal[i].zero_()
        goal_hm[i].zero_()
        mode_idx[i].zero_()
        vx_p, vy_p = mode_directional_prior(tgt_xy_np[i, :, 0], tgt_xy_np[i, :, 1], zeros_m, zeros_hg, ones_esc)
        pv = np.stack([vx_p, vy_p], axis=-1).astype(np.float32)
        prior_v[i] = torch.from_numpy(pv).to(prior_v.device, non_blocking=True)

    out["has_goal"] = has_goal
    out["goal_hm"] = goal_hm
    out["mode_idx"] = mode_idx
    out["prior_v"] = prior_v
    return out


@torch.no_grad()
def build_visual_patch_her_batch(
    seq: dict[str, torch.Tensor],
    xy_grid: torch.Tensor,
    idx_a: int = 0,
    max_k: int = 8,
) -> dict[str, torch.Tensor] | None:
    """Short-horizon (~1.5s) chunk-consistent visual-patch HER on clean moving dry-land chunks (H1 & H6 strict).

    Picks the visible landmark at t=0 that physically arrived in the lower-center foreground at t=T-1 (~1.5s later),
    tracks its 3x3 DINOv3 patch descriptor cleanly across t=0..T-1, and trains goal-conditioned motor execution
    (has_goal=1, ptr_weight=0, q_weight=0, val_weight=0) without polluting ptr_auto or the outcome critic.
    """
    b, t_len = seq["has_goal"].shape
    if t_len < 6:
        return None
    dev = seq["p"].device
    clean = (seq["motor_weight"].mean(dim=1) >= 0.80) & (~seq["done"].bool().any(dim=1))
    c0 = F.normalize(seq["cls"][:, 0].float(), dim=-1)
    cg = F.normalize(seq["cls"][:, -1].float(), dim=-1)
    moved = (c0 * cg).sum(dim=-1) < 0.945
    cand = torch.nonzero(clean & moved, as_tuple=False).flatten()
    if cand.numel() == 0:
        return None
    if cand.numel() > max_k:
        cand = cand[:max_k]

    k_n = int(cand.numel())
    p_sub = seq["p"][cand]  # (K, T, 300, 768)
    desc = _patch_3x3_descriptors(p_sub.view(k_n * t_len, GRID_H, GRID_W, -1)).view(k_n, t_len, GRID_H, GRID_W, -1)
    xy_flat = xy_grid.to(dev).flatten(1).T  # (300, 2)

    kept_idx = []
    her_hms = []
    her_modes = []
    her_priors = []
    ones_hg = np.ones(t_len, dtype=bool)
    ones_esc = np.ones(t_len, dtype=np.float32)

    for ki in range(k_n):
        # Foreground arrival candidates at t=T-1 (rows 8..13, cols 5..15) matched against visible upper/mid scene at t=0
        arr = desc[ki, -1, 8:14, 5:15].reshape(-1, desc.shape[-1])  # (60, D)
        src0 = desc[ki, 0, 1:12, 1:19].reshape(-1, desc.shape[-1])  # (198, D)
        sim0 = arr @ src0.T  # (60, 198)
        best_per_arr, best_src_idx = sim0.max(dim=-1)
        # Prefer landmarks that actually moved downward (closer to avatar) from t=0 to t=T-1
        r0 = (best_src_idx // 18 + 1).float()
        rg = (torch.arange(60, device=dev) // 10 + 8).float()
        score = best_per_arr + 0.04 * (rg - r0).clamp(-2.0, 6.0)
        pick = int(score.argmax())
        if float(best_per_arr[pick]) < 0.62:
            continue

        g_desc = arr[pick]  # (D,)
        sim_t = torch.einsum("thwd,d->thw", desc[ki], g_desc)  # (T, 15, 20)
        hm = F.softmax(sim_t.reshape(t_len, -1) * 14.0, dim=-1).view(t_len, GRID_H, GRID_W)
        xy_h = (hm.view(t_len, -1) @ xy_flat).cpu().numpy()  # (T, 2)

        bi = int(cand[ki])
        jumped = (idx_a >= 0) and (float(seq["exec_btn"][bi, :, idx_a].sum()) > 0.5)
        m_id = 1 if jumped else 0  # JUMP_TO if A pressed in chunk else APPROACH
        m_arr = np.full(t_len, m_id, dtype=np.int64)
        vx_p, vy_p = mode_directional_prior(xy_h[:, 0], xy_h[:, 1], m_arr, ones_hg, ones_esc)
        pv = torch.from_numpy(np.stack([vx_p, vy_p], axis=-1).astype(np.float32)).to(dev)

        kept_idx.append(bi)
        her_hms.append(hm)
        her_modes.append(torch.full((t_len,), m_id, device=dev, dtype=torch.long))
        her_priors.append(pv)

    if not kept_idx:
        return None

    idx_t = torch.tensor(kept_idx, device=dev, dtype=torch.long)
    m_k = len(kept_idx)
    return {
        "p": seq["p"][idx_t],
        "dp": seq["dp"][idx_t],
        "cls": seq["cls"][idx_t],
        "depth_map": seq["depth_map"][idx_t],
        "mem_maps": seq["mem_maps"][idx_t],
        "m_scene": seq["m_scene"][idx_t],
        "goal_hm": torch.stack(her_hms, dim=0),
        "has_goal": torch.ones(m_k, t_len, device=dev, dtype=torch.float32),
        "mode_idx": torch.stack(her_modes, dim=0),
        "h_init": seq["h_init"][idx_t],
        "done": seq["done"][idx_t],
        "exec_v": seq["exec_v"][idx_t],
        "prior_v": torch.stack(her_priors, dim=0),
        "exec_btn": seq["exec_btn"][idx_t],
        "ret": torch.ones(m_k, t_len, device=dev, dtype=torch.float32),
        "tgt_xy": seq["tgt_xy"][idx_t],
        "tgt_patch_idx": seq["tgt_patch_idx"][idx_t],
        "ptr_weight": torch.zeros(m_k, t_len, device=dev, dtype=torch.float32),
        "q_weight": torch.zeros(m_k, t_len, device=dev, dtype=torch.float32),
        "q_target": torch.zeros(m_k, t_len, device=dev, dtype=torch.float32),
        "motor_weight": seq["motor_weight"][idx_t],
        "val_weight": torch.zeros(m_k, t_len, device=dev, dtype=torch.float32),
    }
