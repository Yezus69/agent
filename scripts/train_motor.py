"""Train unified 10 Hz Embodied MotorBrain (Subproblem A) strictly from own play (H1-H7, D087).

Phase 1: Universal motor babble -> PCA fit -> save start.pt -> pure-pixel multi-intent hindsight compilation.
Phase 2: Closed-loop online self-practice with pure-pixel rewards + Asymmetric-Mask PPO + Stratified Hindsight Replay.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import CELLS, STICK, stick_dir
from couch.adapter.fleet import make as make_sharded_fleet
from couch.adapter.sm64_senses import BUTTONS, META_MASK
from couch.brain.motor.net import MotorNet
from couch.brain.motor.perception import MotorEye, sample_pixel_targets
from couch.brain.motor.replay import BUCKETS, StratifiedSeqReplay, extract_hindsight_from_rollout
from couch.brain.motor.tracker import MODE_ID, MODES, VisualTargetTracker
from couch.brain.tri_eye import GRID_H, GRID_W
from scripts.gate import allowed_buttons

STILL = STICK["center"]
OUTER_RING = np.array(
    [c for _, c in sorted((np.arctan2(stick_dir(i)[1], stick_dir(i)[0]), i) for i in range(CELLS) if stick_dir(i)[2] == 2)],
    dtype=np.int64,
)
INNER_RING = np.array([i for i in range(25) if stick_dir(i)[2] == 1], dtype=np.int64)


class UniversalBabbleExplorer:
    """100% game-agnostic 5-regime motor babble (H6 strict: zero game-specific button names or coordinates).
    Explores smooth directional arcs + uniform allowed buttons, neutral-stick single-button bursts (camera discovery),
    smooth circling arcs, out-and-back return loops, and wall-contact escapes.
    """

    def __init__(self, n: int, nb: int, allowed: np.ndarray, seed: int = 0):
        self.n = int(n)
        self.nb = int(nb)
        self.allowed_idx = np.flatnonzero(allowed)
        self.rng = np.random.default_rng(seed)
        # Assign persistent varied babble roles across bodies (reshuffled every chunk)
        self.roles = np.zeros(n, dtype=np.int64)
        self.ring_idx = np.zeros(n, dtype=np.int64)
        self.ring_step = np.ones(n, dtype=np.int64)
        self.btn_cur = np.full(n, -1, dtype=np.int64)
        self.btn_left = np.zeros(n, dtype=np.int64)
        self.seg_left = np.zeros(n, dtype=np.int64)
        self.stick_cur = np.full(n, STILL, dtype=np.int64)
        self.loop_phase = np.zeros(n, dtype=np.int64)
        self.loop_dir = np.zeros(n, dtype=np.int64)
        self.reset_roles()

    def reset_roles(self):
        # Deterministic stratified roles every chunk so every intent bucket gets guaranteed coverage!
        # 0: run+jump arcs (~40%), 1: neutral single-btn camera (~20%), 2: circling arcs (~16%),
        # 3: out-and-back return loops (~14%), 4: stall-contact & escape (~10%)
        pattern = [0, 0, 1, 2, 3, 0, 1, 4, 0, 2, 3, 0]
        roles = np.array([pattern[i % len(pattern)] for i in range(self.n)], dtype=np.int64)
        self.rng.shuffle(roles)
        self.roles = roles
        self.seg_left[:] = 0
        self.btn_left[:] = 0
        self.loop_phase[:] = 0

    def act(self, sim4: np.ndarray, bg_mot: np.ndarray) -> np.ndarray:
        pad = np.zeros((self.n, 1 + self.nb), dtype=np.uint8)
        pad[:, 0] = STILL
        n_ring = len(OUTER_RING)

        for b in range(self.n):
            role = int(self.roles[b])
            stalled = (sim4[b] > 0.978) and (bg_mot[b] < 0.009)

            if role == 1:
                # Neutral-stick single-button bursts: lets pure-pixel hindsight discover camera pan buttons cleanly!
                if self.seg_left[b] <= 0:
                    if self.rng.random() < 0.72 and len(self.allowed_idx):
                        self.stick_cur[b] = STILL
                        self.btn_cur[b] = int(self.rng.choice(self.allowed_idx))
                        self.seg_left[b] = int(self.rng.integers(10, 26))
                    else:
                        # Reposition briefly so camera views stay diverse
                        self.stick_cur[b] = int(self.rng.choice(OUTER_RING))
                        self.btn_cur[b] = -1
                        self.seg_left[b] = int(self.rng.integers(10, 20))
                pad[b, 0] = self.stick_cur[b]
                if self.btn_cur[b] >= 0 and (self.seg_left[b] % 3 != 0):
                    pad[b, 1 + self.btn_cur[b]] = 1
                self.seg_left[b] -= 1

            elif role == 2:
                # Smooth circling / orbiting arcs (continuously turning stick + occasional single allowed button)
                if self.seg_left[b] <= 0:
                    self.ring_idx[b] = int(self.rng.integers(n_ring))
                    self.ring_step[b] = 1 if self.rng.random() < 0.5 else -1
                    self.btn_cur[b] = int(self.rng.choice(self.allowed_idx)) if (len(self.allowed_idx) and self.rng.random() < 0.45) else -1
                    self.seg_left[b] = int(self.rng.integers(24, 50))
                if self.seg_left[b] % 4 == 0:
                    self.ring_idx[b] = (self.ring_idx[b] + self.ring_step[b]) % n_ring
                pad[b, 0] = OUTER_RING[self.ring_idx[b]]
                if self.btn_cur[b] >= 0 and (self.seg_left[b] % 7 in (1, 2)):
                    pad[b, 1 + self.btn_cur[b]] = 1
                self.seg_left[b] -= 1

            elif role == 3:
                # Out-and-back return loops (generates 180-deg behind-you HOME hindsight!)
                if self.seg_left[b] <= 0:
                    if self.loop_phase[b] == 0:
                        self.loop_dir[b] = int(self.rng.integers(n_ring))
                        self.stick_cur[b] = OUTER_RING[self.loop_dir[b]]
                        self.seg_left[b] = int(self.rng.integers(18, 36))
                        self.loop_phase[b] = 1
                    else:
                        # Reverse heading by ~180 deg (+ small noise) to walk back
                        rev = (self.loop_dir[b] + n_ring // 2 + int(self.rng.integers(-2, 3))) % n_ring
                        self.stick_cur[b] = OUTER_RING[rev]
                        self.seg_left[b] = int(self.rng.integers(22, 42))
                        self.loop_phase[b] = 0
                pad[b, 0] = self.stick_cur[b]
                if len(self.allowed_idx) and self.seg_left[b] % 11 in (2, 3) and self.rng.random() < 0.35:
                    pad[b, 1 + int(self.rng.choice(self.allowed_idx))] = 1
                self.seg_left[b] -= 1

            elif role == 4:
                # Deliberate obstacle contact followed by active recovery maneuver
                if self.seg_left[b] <= 0 or (stalled and self.loop_phase[b] == 0 and self.seg_left[b] < 20):
                    if self.loop_phase[b] == 0 and stalled:
                        # Trigger escape: reverse/sidestep + random allowed button!
                        self.ring_idx[b] = (self.ring_idx[b] + int(self.rng.choice([n_ring // 2, n_ring // 3, -n_ring // 3]))) % n_ring
                        self.stick_cur[b] = OUTER_RING[self.ring_idx[b]]
                        self.btn_cur[b] = int(self.rng.choice(self.allowed_idx)) if len(self.allowed_idx) else -1
                        self.seg_left[b] = int(self.rng.integers(16, 28))
                        self.loop_phase[b] = 1
                    else:
                        self.ring_idx[b] = int(self.rng.integers(n_ring))
                        self.stick_cur[b] = OUTER_RING[self.ring_idx[b]]
                        self.btn_cur[b] = -1
                        self.seg_left[b] = int(self.rng.integers(24, 40))
                        self.loop_phase[b] = 0
                pad[b, 0] = self.stick_cur[b]
                if self.loop_phase[b] == 1 and self.btn_cur[b] >= 0 and self.seg_left[b] % 6 in (1, 2, 3):
                    pad[b, 1 + self.btn_cur[b]] = 1
                self.seg_left[b] -= 1

            else:
                # Role 0: Smooth directional arcs + jumps/buttons + occasional braking pauses
                if self.seg_left[b] <= 0:
                    r = self.rng.random()
                    if r < 0.08:
                        self.stick_cur[b] = STILL
                        self.seg_left[b] = int(self.rng.integers(4, 9))
                    elif r < 0.22:
                        self.stick_cur[b] = int(self.rng.choice(INNER_RING))
                        self.seg_left[b] = int(self.rng.integers(10, 20))
                    else:
                        self.ring_idx[b] = int(self.rng.integers(n_ring))
                        self.stick_cur[b] = OUTER_RING[self.ring_idx[b]]
                        self.seg_left[b] = int(self.rng.integers(12, 28))
                    # Single-button exploration burst (uniform over allowed buttons!)
                    if len(self.allowed_idx) and self.rng.random() < 0.45:
                        self.btn_cur[b] = int(self.rng.choice(self.allowed_idx))
                    else:
                        self.btn_cur[b] = -1
                else:
                    # Gentle curvature
                    if self.stick_cur[b] != STILL and self.seg_left[b] % 6 == 0 and self.rng.random() < 0.4:
                        self.ring_idx[b] = (self.ring_idx[b] + int(self.rng.choice([-1, 1]))) % n_ring
                        self.stick_cur[b] = OUTER_RING[self.ring_idx[b]]
                pad[b, 0] = self.stick_cur[b]
                if self.btn_cur[b] >= 0 and (self.seg_left[b] % 8 in (1, 2, 3)):
                    pad[b, 1 + self.btn_cur[b]] = 1
                self.seg_left[b] -= 1

        return pad


@torch.no_grad()
def collect_babble_chunk(env, eye: MotorEye, net: MotorNet, explorer: UniversalBabbleExplorer, T: int, keep: np.ndarray,
                         update_mean: bool = False) -> dict:
    """Collect a T-tick own-play chunk across B bodies, recording compact MotorEye features for fast hindsight."""
    B = env.n
    nb = len(BUTTONS)
    frames = env.initial_frames().copy()
    roll = {
        "z_dino": np.empty((T, B, net.dino_dim, GRID_H, GRID_W), dtype=np.float16),
        "depth_map": torch.empty((T, B, 4, GRID_H, GRID_W), dtype=torch.float16),
        "depth_raw": torch.empty((T, B, GRID_H, GRID_W), dtype=torch.float16),
        "depth_hi": torch.empty((T, B, 30, 40), dtype=torch.float16),
        "pn": torch.empty((T, B, GRID_H * GRID_W, 768), dtype=torch.float16),
        "cls": torch.empty((T, B, 768), dtype=torch.float16),
        "u_av": torch.empty((T, B), dtype=torch.float32),
        "v_av": torch.empty((T, B), dtype=torch.float32),
        "av_conf": torch.empty((T, B), dtype=torch.float32),
        "av_mask": torch.empty((T, B, GRID_H * GRID_W), dtype=torch.bool),
        "cam_du": torch.empty((T, B), dtype=torch.float32),
        "cam_dv": torch.empty((T, B), dtype=torch.float32),
        "bg_mot": torch.empty((T, B), dtype=torch.float32),
        "sim4": np.empty((T, B), dtype=np.float32),
        "cos16": np.empty((T, B), dtype=np.float32),
        "loop_sim": np.empty((T, B), dtype=np.float32),
        "depth_mot": np.empty((T, B), dtype=np.float32),
        "is_fade": np.empty((T, B), dtype=bool),
        "first": np.empty((T, B), dtype=bool),
        "pads": np.empty((T, B, 1 + nb), dtype=np.uint8),
        "corr": [None] * T,
    }
    for t in range(T):
        first = env.dones() | (t == 0)
        eo = eye.step(frames, first=first, update_mean=update_mean)
        z = net.project_dino(eo["p"]).cpu().numpy().astype(np.float16)
        roll["z_dino"][t] = z
        roll["depth_map"][t] = eo["depth_map"].cpu()
        roll["depth_raw"][t] = eo["depth_raw"].half().cpu()
        roll["depth_hi"][t] = F.interpolate(eo["depth_hi"][:, None].float(), (30, 40), mode="bilinear", align_corners=False)[:, 0].half().cpu()
        roll["pn"][t] = eo["pn"].half().cpu()
        roll["cls"][t] = eo["cls"].cpu()
        roll["u_av"][t] = eo["u_av"].cpu()
        roll["v_av"][t] = eo["v_av"].cpu()
        roll["av_conf"][t] = eo["av_conf"].cpu()
        roll["av_mask"][t] = eo["av_mask"].cpu()
        roll["cam_du"][t] = eo["cam_du"].cpu()
        roll["cam_dv"][t] = eo["cam_dv"].cpu()
        roll["bg_mot"][t] = eo["bg_mot"].cpu()
        roll["sim4"][t] = eo["sim4"]
        roll["cos16"][t] = eo["cos16"]
        roll["loop_sim"][t] = eo["loop_sim"]
        roll["depth_mot"][t] = eo["depth_mot"]
        roll["is_fade"][t] = eo["is_fade"]
        roll["first"][t] = first
        if eo["corr"] is not None:
            roll["corr"][t] = {k: v.to(eye.device) for k, v in eo["corr"].items()}

        pad = explorer.act(eo["sim4"], eo["bg_mot"].cpu().numpy())
        pad[:, 1:] *= keep
        roll["pads"][t] = pad
        frames = env.step(pad).copy()
    return roll


def _make_stick_soft_table(device: torch.device, kappa: float = 14.0) -> torch.Tensor:
    """41x41 angular soft-target matrix: preserves multi-modal categorical CE while sharing signal across adjacent 11.25-deg stick cells."""
    tbl = torch.zeros((CELLS, CELLS), dtype=torch.float32)
    dirs = [stick_dir(c) for c in range(CELLS)]
    for i in range(CELLS):
        ux, uy, r = dirs[i]
        if r == 0:
            tbl[i, i] = 1.0
            continue
        scores = torch.full((CELLS,), -1e9)
        for j in range(CELLS):
            vx, vy, rj = dirs[j]
            if rj == r:
                scores[j] = kappa * (ux * vx + uy * vy)
        tbl[i] = F.softmax(scores, dim=-1)
    return tbl.to(device)


def supervised_update(
    net: MotorNet,
    opt: torch.optim.Optimizer,
    batch: dict,
    allowed_t: torch.Tensor,
    stick_soft: torch.Tensor,
    btn_pos_weight: float = 1.5,
    train: bool = True,
) -> dict:
    """Train (or validate) MotorNet on intent-stratified hindsight batch with prev_stick dropout & 4x switch upweighting."""
    net.train(train)
    s_vec = batch["s_vec"].clone()
    B, T = s_vec.shape[:2]
    pad_ch = 3 + net.nb
    if train:
        st_drop = torch.rand(B, T, 1, device=s_vec.device) < 0.75
        st_drop[:, 0, :] = True
        bt_drop = torch.rand(B, T, 1, device=s_vec.device) < 0.25
        bt_drop[:, 0, :] = True
        s_vec[..., -pad_ch : -net.nb] = torch.where(st_drop, torch.zeros_like(s_vec[..., -pad_ch : -net.nb]), s_vec[..., -pad_ch : -net.nb])
        s_vec[..., -net.nb :] = torch.where(bt_drop, torch.zeros_like(s_vec[..., -net.nb :]), s_vec[..., -net.nb :])
    else:
        # Honest validation: drop prev_stick completely at t==0 and 100% elsewhere to test pure visual-target steering!
        s_vec[..., -pad_ch : -net.nb] = 0.0

    pads = batch["pads"]
    sw = torch.zeros(B, T, device=s_vec.device, dtype=torch.bool)
    sw[:, 0] = True
    sw[:, 1:] = (pads[:, 1:, 0] != pads[:, :-1, 0]) | (pads[:, 1:, 1:] != pads[:, :-1, 1:]).any(dim=-1)
    sw_w = torch.where(sw, 4.0, 1.0)

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = net.forward_seq(
            batch["z_dino"],
            batch["depth_map"],
            batch["t_map"],
            s_vec,
            stick_cond=pads[:, :, 0],
        )
        m = batch["mask"] * batch["weight"][:, None] * sw_w
        denom = m.sum().clamp_min(1.0)

        tgt_prob = stick_soft[pads[:, :, 0]]  # (B, T, 41)
        log_p = F.log_softmax(out["stick_logits"].float(), dim=-1)
        st_loss = -(tgt_prob * log_p).sum(dim=-1)
        l_stick = (st_loss * m).sum() / denom

        btn_gt = pads[:, :, 1:].float()
        pw = torch.full((net.nb,), float(btn_pos_weight), device=s_vec.device)
        btn_bce = F.binary_cross_entropy_with_logits(out["btn_logits"].float(), btn_gt, pos_weight=pw, reduction="none")
        btn_bce = btn_bce * allowed_t[None, None, :].float()
        l_btn = (btn_bce.sum(dim=-1) * m).sum() / (denom * allowed_t.float().sum().clamp_min(1.0))

        arr_bce = F.binary_cross_entropy_with_logits(out["arrive_logit"].float(), batch["arrive"], reduction="none")
        l_arr = (arr_bce * batch["mask"]).sum() / batch["mask"].sum().clamp_min(1.0)

        loss = l_stick + 2.5 * l_btn + 0.25 * l_arr

    if train:
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()

    with torch.no_grad():
        pred_st = out["stick_logits"].argmax(-1)
        # Measure directional cosine agreement on moving ticks (much more honest for 32-direction ring!)
        dirs_t = torch.tensor([stick_dir(c)[:2] for c in range(CELLS)], device=s_vec.device, dtype=torch.float32)
        cos_dir = (dirs_t[pred_st] * dirs_t[pads[:, :, 0]]).sum(dim=-1)
        moving = (pads[:, :, 0] != STILL).float() * batch["mask"]
        dir_cos = (cos_dir * moving).sum() / moving.sum().clamp_min(1.0)
        sw_m = sw.float() * batch["mask"]
        sw_acc = ((pred_st == pads[:, :, 0]).float() * sw_m).sum() / sw_m.sum().clamp_min(1.0)
        btn_p = torch.sigmoid(out["btn_logits"]).masked_fill(~allowed_t[None, None], 0.0)
        b_rate = float(btn_p.mean())
    return {
        "loss": float(loss.detach()),
        "l_stick": float(l_stick.detach()),
        "l_btn": float(l_btn.detach()),
        "dir_cos": float(dir_cos.detach()),
        "sw_acc": float(sw_acc.detach()),
        "b_rate": b_rate,
    }


def save_ckpt(path: Path, net: MotorNet, eye: MotorEye, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "net": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "dino_mean": eye.dino_mean.detach().cpu() if eye.dino_mean is not None else None,
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


@torch.no_grad()
def collect_online_practice(
    env,
    eye: MotorEye,
    net: MotorNet,
    tracker: VisualTargetTracker,
    keep: np.ndarray,
    allowed_t: torch.Tensor,
    rng: np.random.Generator,
    T_trial: int = 56,
    temp: float = 0.95,
) -> tuple[dict, dict, dict]:
    """Phase 2: Live closed-loop self-practice across all 5 intents with 100% pure-pixel rewards (ZERO telemetry!)."""
    B = env.n
    nb = len(BUTTONS)
    dev = eye.device
    net.eval()

    # Step 1: Diverse short Phase-A displacement (18..26 ticks) to randomize views AND provide HOME start frames!
    frames = env.initial_frames().copy()
    home_goal_pn = None
    home_goal_dn = None
    # Capture initial frames as potential HOME targets before random walk!
    eo0 = eye.step(frames, first=np.zeros(B, dtype=bool), update_mean=False)
    home_goal_pn = eo0["pn"].clone()
    home_goal_dn = eo0["depth_map"][:, 0].float().clone()

    # Walk randomly 24 ticks (smooth outer stick + occasional button) so HOME bodies displace & RECOVER bodies hit walls!
    walk_dirs = rng.choice(OUTER_RING, size=B)
    allowed_idx = np.flatnonzero(keep)
    # Balanced 6-way assignment (at B=48: exactly 8 bodies per intent bucket every round!)
    bucket_cycle = ["goto_ground", "goto_jump", "orbit", "home", "look", "recover"]
    body_buckets = [bucket_cycle[b % len(bucket_cycle)] for b in range(B)]
    for wt in range(28):
        if wt == 14:
            for b in range(B):
                if body_buckets[b] != "recover":
                    walk_dirs[b] = int(rng.choice(OUTER_RING))
        wp = np.zeros((B, 1 + nb), dtype=np.uint8)
        wp[:, 0] = walk_dirs
        if wt in (5, 6, 18, 19) and len(allowed_idx):
            for b in range(B):
                if body_buckets[b] != "recover" and rng.random() < 0.35:
                    wp[b, 1 + int(rng.choice(allowed_idx))] = 1
        wp[:, 1:] *= keep
        frames = env.step(wp).copy()
        eye.step(frames, first=env.dones(), update_mean=False)

    # Step 2: Assign balanced pure-pixel intents across the B bodies!
    eo_start = eye.step(frames, first=np.zeros(B, dtype=bool), update_mean=False)
    uv_g, _ = sample_pixel_targets(eo_start["depth_raw"], eo_start["depth_hi"], "goto", rng)
    uv_l, _ = sample_pixel_targets(eo_start["depth_raw"], eo_start["depth_hi"], "ledge", rng)
    uv_o, _ = sample_pixel_targets(eo_start["depth_raw"], eo_start["depth_hi"], "orbit", rng)

    modes_arr = np.zeros(B, dtype=np.int64)
    uvs_arr = np.full((B, 2), 0.5, dtype=np.float32)
    params_arr = np.zeros(B, dtype=np.float32)
    for b, bk in enumerate(body_buckets):
        if bk == "goto_ground":
            modes_arr[b] = MODE_ID["goto"]
            uvs_arr[b] = uv_g[b]
        elif bk == "goto_jump":
            modes_arr[b] = MODE_ID["goto"]
            uvs_arr[b] = uv_l[b]
        elif bk == "look":
            modes_arr[b] = MODE_ID["look"]
            params_arr[b] = 1.0 if (b % 2 == 0) else -1.0
        elif bk == "orbit":
            modes_arr[b] = MODE_ID["orbit"]
            uvs_arr[b] = uv_o[b]
            params_arr[b] = 1.0 if (rng.random() < 0.5) else -1.0
        elif bk == "home":
            modes_arr[b] = MODE_ID["home"]
        else:
            modes_arr[b] = MODE_ID["recover"]

    tracker.reset(B)
    tracker.set_intent(mode=modes_arr, uv=uvs_arr, param=params_arr, goal_pn=home_goal_pn, goal_dn=home_goal_dn)
    h = torch.zeros(1, B, net.hidden, device=dev)

    # Buffers for on-policy PPO AND hindsight relabeling
    z_buf = torch.empty((T_trial, B, net.dino_dim, GRID_H, GRID_W), dtype=torch.float16)
    d_buf = torch.empty((T_trial, B, 4, GRID_H, GRID_W), dtype=torch.float16)
    tm_buf = torch.empty((T_trial, B, 6, GRID_H, GRID_W), dtype=torch.float16)
    sv_buf = torch.empty((T_trial, B, net.s_dim), dtype=torch.float32)
    st_buf = torch.empty((T_trial, B), dtype=torch.long)
    bt_buf = torch.empty((T_trial, B, nb), dtype=torch.float32)
    old_lp_st = torch.empty((T_trial, B), dtype=torch.float32)
    old_lp_bt = torch.empty((T_trial, B, nb), dtype=torch.float32)
    val_buf = torch.empty((T_trial, B), dtype=torch.float32)
    rew_buf = torch.zeros((T_trial, B), dtype=torch.float32)
    arr_buf = torch.zeros((T_trial, B), dtype=torch.float32)

    # Also keep compact roll dict for hindsight relabeling
    roll = {
        "z_dino": np.empty((T_trial, B, net.dino_dim, GRID_H, GRID_W), dtype=np.float16),
        "depth_map": torch.empty((T_trial, B, 4, GRID_H, GRID_W), dtype=torch.float16),
        "depth_raw": torch.empty((T_trial, B, GRID_H, GRID_W), dtype=torch.float16),
        "depth_hi": torch.empty((T_trial, B, 30, 40), dtype=torch.float16),
        "pn": torch.empty((T_trial, B, GRID_H * GRID_W, 768), dtype=torch.float16),
        "cls": torch.empty((T_trial, B, 768), dtype=torch.float16),
        "u_av": torch.empty((T_trial, B), dtype=torch.float32),
        "v_av": torch.empty((T_trial, B), dtype=torch.float32),
        "av_conf": torch.empty((T_trial, B), dtype=torch.float32),
        "av_mask": torch.empty((T_trial, B, GRID_H * GRID_W), dtype=torch.bool),
        "cam_du": torch.empty((T_trial, B), dtype=torch.float32),
        "cam_dv": torch.empty((T_trial, B), dtype=torch.float32),
        "bg_mot": torch.empty((T_trial, B), dtype=torch.float32),
        "sim4": np.empty((T_trial, B), dtype=np.float32),
        "cos16": np.empty((T_trial, B), dtype=np.float32),
        "loop_sim": np.empty((T_trial, B), dtype=np.float32),
        "depth_mot": np.empty((T_trial, B), dtype=np.float32),
        "is_fade": np.empty((T_trial, B), dtype=bool),
        "first": np.empty((T_trial, B), dtype=bool),
        "pads": np.empty((T_trial, B, 1 + nb), dtype=np.uint8),
        "corr": [None] * T_trial,
    }

    prev_dist = None
    prev_dd = None
    prev_hsim = None
    prev_off = None
    arrived_once = torch.zeros(B, device=dev, dtype=torch.bool)
    exp_btn_id = np.full(B, -1, dtype=np.int64)
    exp_btn_left = np.zeros(B, dtype=np.int64)
    modes_t = torch.as_tensor(modes_arr, device=dev, dtype=torch.long)
    params_t = torch.as_tensor(params_arr, device=dev, dtype=torch.float32)
    is_ledge_b = torch.as_tensor([bk == "goto_jump" for bk in body_buckets], device=dev, dtype=torch.bool)
    is_look_b = modes_t == MODE_ID["look"]

    for t in range(T_trial):
        first = env.dones() | (t == 0)
        eo = eye.step(frames, first=first, update_mean=False)
        trk = tracker.step(eo, first=first)
        z_dino = net.project_dino(eo["p"])

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = net.step(z_dino, eo["depth_map"], trk["t_map"], trk["s_vec"], h=h, deterministic=False, temp=temp, allowed_btn=allowed_t)
        h = out["hn"].detach()

        st_act = out["stick"]
        bt_act = out["btn"].float()
        # Multi-tick (2-3t) exploratory button bursts on elevated ledges, camera look, and stalls (lets RL discover jump holds & camera taps!)
        stalled_t = trk["stall_age"] >= 3.0
        if len(allowed_idx):
            for b in range(B):
                if exp_btn_left[b] > 0:
                    bt_act[b, exp_btn_id[b]] = 1.0
                    exp_btn_left[b] -= 1
                elif (bool(is_ledge_b[b]) or bool(stalled_t[b])) and rng.random() < 0.08:
                    exp_btn_id[b] = int(rng.choice(allowed_idx))
                    exp_btn_left[b] = int(rng.integers(2, 4))
                    bt_act[b, exp_btn_id[b]] = 1.0
                elif bool(is_look_b[b]) and (bt_act[b].sum() < 0.5) and rng.random() < 0.16:
                    exp_btn_id[b] = int(rng.choice(allowed_idx))
                    exp_btn_left[b] = 1
                    bt_act[b, exp_btn_id[b]] = 1.0

        logp_st = F.log_softmax(out["stick_logits"].float() / max(temp, 0.1), dim=-1).gather(1, st_act[:, None]).squeeze(1)
        logp_bt = -F.binary_cross_entropy_with_logits(out["btn_logits"].float(), bt_act, reduction="none")

        # Pure-pixel intrinsic motor rewards (ZERO telemetry!)
        cur_dist = trk["cur_dist"]
        cur_dd = (trk["d_tgt"] - trk["d_av"]).abs()
        in_view = trk["in_view"].float()
        cur_off = (trk["u_tgt"] - 0.5).abs()
        hsim = trk["home_sim"]
        cam_du = eo["cam_du"]
        bg_mot = eo["bg_mot"]
        depth_mot = torch.as_tensor(eo["depth_mot"], device=dev)
        cos16 = torch.as_tensor(eo["cos16"], device=dev)
        stalled_now = (trk["stall_age"] >= 2.0).float()
        btn_cnt = bt_act.sum(dim=-1)

        if t > 0:
            r = torch.zeros(B, device=dev)
            # GOTO (both ground & elevated ledges)
            m_goto = modes_t == MODE_ID["goto"]
            if m_goto.any():
                d_prog = (prev_dist - cur_dist).clamp(-0.25, 0.25) * in_view
                dd_prog = (prev_dd - cur_dd).clamp(-0.6, 0.6) * in_view
                off_prog = (prev_off - cur_off).clamp(-0.25, 0.25) * (1.0 - in_view)
                near_arr = (cur_dist < 0.16) & (cur_dd < 1.0) & (trk["in_view"]) & (stalled_now < 0.5)
                first_arr = near_arr & (~arrived_once)
                arrived_once = arrived_once | (first_arr & m_goto)
                prox_bonus = 0.15 * torch.exp(-((cur_dist / 0.16).pow(2))) * in_view * (1.0 - stalled_now)
                r_goto = (
                    6.0 * d_prog
                    + 1.0 * dd_prog
                    + 2.5 * off_prog
                    + 3.0 * first_arr.float()
                    + prox_bonus
                    - 0.45 * stalled_now
                    - 0.018 * btn_cnt
                    - 0.10 * (1.0 - in_view)
                )
                r = torch.where(m_goto, r_goto, r)

            # LOOK(dir): pan camera in exact commanded direction up to ~95 deg (1.7 screen widths) with minimal walking drift!
            m_look = modes_t == MODE_ID["look"]
            if m_look.any():
                signed_pan = (-cam_du * params_t).clamp(-0.35, 0.35)
                cum_signed = (-trk["cum_cam_du"] * params_t)
                still_need = (cum_signed < 1.8).float()
                unwanted_walk = (st_act != STILL).float()
                r_look = 8.0 * signed_pan * still_need - 0.12 * unwanted_walk - 0.01 * btn_cnt
                r = torch.where(m_look, r_look, r)

            # ORBIT(u0, v0, side): maximize signed differential parallax while keeping object framed & not stalling!
            m_orb = modes_t == MODE_ID["orbit"]
            if m_orb.any():
                par_prog = (params_t * trk["parallax_step"]).clamp(-0.25, 0.25) * in_view
                frame_bonus = (0.5 - (trk["u_tgt"] - 0.5).abs()).clamp(0.0, 0.5) * in_view
                reacq_prog = (prev_off - cur_off).clamp(-0.25, 0.25) * (1.0 - in_view)
                r_orb = 10.0 * par_prog + 0.18 * frame_bonus + 3.0 * reacq_prog - 0.08 * (1.0 - in_view) - 0.35 * stalled_now - 0.015 * btn_cnt
                r = torch.where(m_orb, r_orb, r)

            # HOME(I_goal): maximize visual similarity to goal frame!
            m_home = modes_t == MODE_ID["home"]
            if m_home.any():
                dh = (hsim - prev_hsim).clamp(-0.20, 0.20)
                arr_h = (hsim > 0.76) & (~arrived_once)
                arrived_once = arrived_once | (arr_h & m_home)
                r_home = 7.0 * dh + 2.5 * arr_h.float() + 0.15 * (hsim > 0.76).float() - 0.35 * stalled_now - 0.015 * btn_cnt
                r = torch.where(m_home, r_home, r)

            # RECOVER: break stalls and achieve sustained open visual motion (scaled to match other buckets!)
            m_rec = modes_t == MODE_ID["recover"]
            if m_rec.any():
                r_rec = 0.25 * (3.0 * bg_mot.clamp(0.0, 0.20) + 1.0 * depth_mot.clamp(0.0, 0.30) + 0.6 * (1.0 - cos16) - 1.20 * stalled_now - 0.02 * btn_cnt)
                r = torch.where(m_rec, r_rec, r)

            rew_buf[t - 1] = r.cpu()
            arr_buf[t] = arrived_once.float().cpu()

        prev_dist = cur_dist.clone()
        prev_dd = cur_dd.clone()
        prev_hsim = hsim.clone()
        prev_off = cur_off.clone()

        # Store step data
        z_np = z_dino.cpu().numpy().astype(np.float16)
        z_buf[t] = torch.from_numpy(z_np)
        d_buf[t] = eo["depth_map"].cpu()
        tm_buf[t] = trk["t_map"].half().cpu()
        sv_buf[t] = trk["s_vec"].cpu()
        st_buf[t] = st_act.cpu()
        bt_buf[t] = bt_act.cpu()
        old_lp_st[t] = logp_st.cpu()
        old_lp_bt[t] = logp_bt.cpu()
        val_buf[t] = out["value"].float().cpu()

        pad = np.zeros((B, 1 + nb), dtype=np.uint8)
        pad[:, 0] = st_act.cpu().numpy().astype(np.uint8)
        pad[:, 1:] = bt_act.cpu().numpy().astype(np.uint8)
        pad[:, 1:] *= keep
        tracker.observe_pad(pad)

        roll["z_dino"][t] = z_np
        roll["depth_map"][t] = eo["depth_map"].cpu()
        roll["depth_raw"][t] = eo["depth_raw"].half().cpu()
        roll["depth_hi"][t] = F.interpolate(eo["depth_hi"][:, None].float(), (30, 40), mode="bilinear", align_corners=False)[:, 0].half().cpu()
        roll["pn"][t] = eo["pn"].half().cpu()
        roll["cls"][t] = eo["cls"].cpu()
        roll["u_av"][t] = eo["u_av"].cpu()
        roll["v_av"][t] = eo["v_av"].cpu()
        roll["av_conf"][t] = eo["av_conf"].cpu()
        roll["av_mask"][t] = eo["av_mask"].cpu()
        roll["cam_du"][t] = eo["cam_du"].cpu()
        roll["cam_dv"][t] = eo["cam_dv"].cpu()
        roll["bg_mot"][t] = eo["bg_mot"].cpu()
        roll["sim4"][t] = eo["sim4"]
        roll["cos16"][t] = eo["cos16"]
        roll["loop_sim"][t] = eo["loop_sim"]
        roll["depth_mot"][t] = eo["depth_mot"]
        roll["is_fade"][t] = eo["is_fade"]
        roll["first"][t] = first
        roll["pads"][t] = pad
        if eo["corr"] is not None:
            roll["corr"][t] = {k: v.to(dev) for k, v in eo["corr"].items()}

        frames = env.step(pad).copy()

    # Compute GAE advantages
    gamma, lam = 0.96, 0.92
    adv = torch.zeros_like(rew_buf)
    ret = torch.zeros_like(rew_buf)
    gae = torch.zeros(B)
    for t in reversed(range(T_trial - 1)):
        delta = rew_buf[t] + gamma * val_buf[t + 1] - val_buf[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
        ret[t] = gae + val_buf[t]

    ppo_data = {
        "z_dino": z_buf[:-1].transpose(0, 1).contiguous(),     # (B, T-1, ...)
        "depth_map": d_buf[:-1].transpose(0, 1).contiguous(),
        "t_map": tm_buf[:-1].transpose(0, 1).contiguous(),
        "s_vec": sv_buf[:-1].transpose(0, 1).contiguous(),
        "stick": st_buf[:-1].transpose(0, 1).contiguous(),
        "btn": bt_buf[:-1].transpose(0, 1).contiguous(),
        "old_lp_st": old_lp_st[:-1].transpose(0, 1).contiguous(),
        "old_lp_bt": old_lp_bt[:-1].transpose(0, 1).contiguous(),
        "adv": adv[:-1].transpose(0, 1).contiguous(),
        "ret": ret[:-1].transpose(0, 1).contiguous(),
        "arrive": arr_buf[:-1].transpose(0, 1).contiguous(),
        "body_buckets": body_buckets,
        "ep_ret": rew_buf.sum(dim=0).numpy(),
    }
    a_i = BUTTONS.index("A")
    cl_i = BUTTONS.index("C_LEFT")
    cr_i = BUTTONS.index("C_RIGHT")
    stats = {
        "mean_ret": round(float(ppo_data["ep_ret"].mean()), 3),
        "arr_frac": round(float(arrived_once.float().mean()), 3),
        "by_bucket": {
            bk: round(float(np.mean([ppo_data["ep_ret"][b] for b, x in enumerate(body_buckets) if x == bk])), 2)
            for bk in sorted(set(body_buckets))
        },
        "btn_diag": {
            "jump_A": round(float(bt_buf[:, [b for b, x in enumerate(body_buckets) if x == "goto_jump"], a_i].mean()), 3),
            "gnd_A": round(float(bt_buf[:, [b for b, x in enumerate(body_buckets) if x == "goto_ground"], a_i].mean()), 3),
            "look_C": round(float(bt_buf[:, [b for b, x in enumerate(body_buckets) if x == "look"]][:, :, [cl_i, cr_i]].mean()), 3),
            "look_still": round(float((st_buf[:, [b for b, x in enumerate(body_buckets) if x == "look"]] == STILL).float().mean()), 3),
        },
    }
    return ppo_data, roll, stats


def ppo_update(net: MotorNet, opt: torch.optim.Optimizer, ppo_data: dict, allowed_t: torch.Tensor, epochs: int = 4) -> dict:
    """Per-bucket normalized Asymmetric-Mask PPO update in exact eval() mode (zero stochastic dropout/noise -> ratio == 1.000 at epoch 0!)."""
    net.train()
    for mod in net.modules():
        if isinstance(mod, (torch.nn.Dropout, torch.nn.Dropout2d)):
            mod.eval()
    dev = allowed_t.device
    B, T = ppo_data["stick"].shape
    adv = ppo_data["adv"].to(dev)
    adv_n = torch.empty_like(adv)
    bks = ppo_data["body_buckets"]
    for bk in set(bks):
        idx = [i for i, x in enumerate(bks) if x == bk]
        sub = adv[idx]
        adv_n[idx] = (sub - sub.mean()) / (sub.std() + 1e-5)
    adv_n = adv_n.clamp(-4.0, 4.0)
    ret = ppo_data["ret"].to(dev)
    z = ppo_data["z_dino"].to(dev)
    d = ppo_data["depth_map"].to(dev)
    tm = ppo_data["t_map"].to(dev)
    sv = ppo_data["s_vec"].to(dev)
    st = ppo_data["stick"].to(dev)
    bt = ppo_data["btn"].to(dev)
    olp_st = ppo_data["old_lp_st"].to(dev)
    olp_bt = ppo_data["old_lp_bt"].to(dev)
    arr = ppo_data["arrive"].to(dev)

    clip_eps = 0.2
    last_l = 0.0
    approx_kl = 0.0
    r0_err = 0.0
    ep_done = 0
    for ep in range(epochs):
        with torch.enable_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = net.forward_seq(z, d, tm, sv, stick_cond=st, use_reg=False)
            st_lg = out["stick_logits"].float()
            bt_lg = out["btn_logits"].float()
            val = out["value"].float()

            lp_st = F.log_softmax(st_lg, dim=-1).gather(-1, st.unsqueeze(-1)).squeeze(-1)
            log_ratio_st = (lp_st - olp_st).clamp(-4.0, 4.0)
            ratio_st = torch.exp(log_ratio_st)
            if ep == 0:
                r0_err = float((ratio_st - 1.0).abs().max().detach())
            approx_kl = float(((ratio_st - 1.0) - log_ratio_st).mean().detach())
            if ep > 0 and approx_kl > 0.025:
                break

            surr_st = torch.minimum(ratio_st * adv_n, ratio_st.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_n)
            l_pi_st = -surr_st.mean()

            # Asymmetric-Mask clipped PPO on Bernoulli buttons: mask strictly to (btn == 1) | (adv > 0)!
            lp_bt = -F.binary_cross_entropy_with_logits(bt_lg, bt, reduction="none")
            ratio_bt = torch.exp((lp_bt - olp_bt).clamp(-4.0, 4.0))
            adv_b = adv_n.unsqueeze(-1)
            surr_bt = torch.minimum(ratio_bt * adv_b, ratio_bt.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_b)
            asym_mask = ((bt > 0.5) | (adv_b > 0.0)).float() * allowed_t[None, None, :].float()
            l_pi_bt = -(surr_bt * asym_mask).sum() / asym_mask.sum().clamp_min(1.0)

            p_st = F.softmax(st_lg, dim=-1)
            ent_st = -(p_st * F.log_softmax(st_lg, dim=-1)).sum(dim=-1).mean()

            l_val = F.smooth_l1_loss(val, ret)
            l_arr = F.binary_cross_entropy_with_logits(out["arrive_logit"].float(), arr)
            loss = l_pi_st + 0.65 * l_pi_bt + 0.5 * l_val + 0.15 * l_arr - 0.006 * ent_st

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.2)
        opt.step()
        last_l = float(loss.detach())
        ep_done += 1
    return {"ppo_loss": round(last_l, 4), "ent_st": round(float(ent_st.detach()), 3), "kl": round(approx_kl, 4), "r0_err": round(r0_err, 4), "ep": ep_done}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--bodies", type=int, default=32)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=4201)
    p.add_argument("--babble-chunks", type=int, default=10)
    p.add_argument("--chunk-ticks", type=int, default=200)
    p.add_argument("--phase1-steps", type=int, default=2000)
    p.add_argument("--online-rounds", type=int, default=0)
    p.add_argument("--resume", default=None)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=24)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    keep = allowed_buttons("sm64", BUTTONS, "yaml", []) & (~META_MASK)
    allowed_t = torch.as_tensor(keep, device=dev, dtype=torch.bool)
    nb = len(BUTTONS)

    net = MotorNet(nb=nb).to(dev)
    eye = MotorEye(device=str(dev), batch_size=args.bodies, use_cudagraph=True)
    replay = StratifiedSeqReplay()
    val_replay = StratifiedSeqReplay({k: 120 for k in BUCKETS})
    stick_soft = _make_stick_soft_table(dev, kappa=14.0)

    if args.resume:
        ck = torch.load(Path(args.resume), map_location="cpu", weights_only=False)
        net.load_state_dict(ck["net"], strict=True)
        if ck.get("dino_mean") is not None:
            eye.set_dino_mean(ck["dino_mean"])
        print(f"Resumed weights from {args.resume}", flush=True)

    gpus = tuple(int(g) for g in args.gpus.split(","))
    env = make_sharded_fleet(
        args.bodies, out / "sims", args.seed, shards=min(8, args.bodies),
        buttons=BUTTONS, prefix=(15, 25), gpus=gpus, restart_every=900,
    )
    t_start = time.perf_counter()
    total_ticks = 0
    log_f = open(out / "train.jsonl", "a", encoding="utf-8")

    try:
        explorer = UniversalBabbleExplorer(args.bodies, nb, keep, seed=args.seed + 11)

        # Phase 0: Fit PCA & dino_mean strictly from agent's own warmup play, then save start.pt!
        if not bool(net.pca_ready):
            print("Phase 0: Collecting own-play warmup for PCA basis & start.pt...", flush=True)
            frames = env.initial_frames().copy()
            pca_samples = []
            for t in range(50):
                eo = eye.step(frames, first=env.dones() | (t == 0), update_mean=True)
                p_flat = eo["p"].reshape(-1, 768)
                idx = torch.randperm(len(p_flat), device=dev)[:1024]
                pca_samples.append(p_flat[idx].cpu())
                pad = explorer.act(eo["sim4"], eo["bg_mot"].cpu().numpy())
                pad[:, 1:] *= keep
                frames = env.step(pad).copy()
            total_ticks += 50 * args.bodies
            net.fit_pca(torch.cat(pca_samples, dim=0).to(dev))
            save_ckpt(out / "start.pt", net, eye, {"phase": "start", "seed": args.seed, "ticks": total_ticks})
            print(f"Saved untrained start.pt (PCA fitted on {len(pca_samples)*1024} own patches)", flush=True)

        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=5e-3)

        # Phase 1: Universal Motor Babble + Pure-Pixel Multi-Intent Hindsight Compilation
        if args.babble_chunks > 0:
            print(f"Phase 1: Collecting {args.babble_chunks} own-play babble chunks ({args.babble_chunks * args.chunk_ticks * args.bodies / 36000:.2f} bh)...", flush=True)
            for ci in range(args.babble_chunks):
                explorer.reset_roles()
                t_c = time.perf_counter()
                roll = collect_babble_chunk(env, eye, net, explorer, args.chunk_ticks, keep, update_mean=False)
                total_ticks += args.chunk_ticks * args.bodies
                # Hold out last 1 chunk (or chunk 0's tail) strictly for honest unseen-episode validation!
                target_buf = val_replay if (ci == args.babble_chunks - 1 and args.babble_chunks >= 4) else replay
                added = extract_hindsight_from_rollout(roll, target_buf, nb, dev, rng, max_per_bucket=95)
                del roll
                metrics = {}
                if replay.total() >= 64:
                    for _ in range(80):
                        batch = replay.sample_batch(args.batch, args.seq_len, dev, rng)
                        metrics = supervised_update(net, opt, batch, allowed_t, stick_soft, btn_pos_weight=1.5, train=True)
                row = {
                    "phase": 1,
                    "chunk": ci + 1,
                    "bh": round(total_ticks / 36000.0, 3),
                    "wall_s": round(time.perf_counter() - t_start, 1),
                    "chunk_s": round(time.perf_counter() - t_c, 1),
                    "added": added,
                    "sizes": replay.sizes(),
                    **{k: round(v, 4) for k, v in metrics.items()},
                }
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
                print(f"[P1 chunk {ci+1:2d}/{args.babble_chunks}] bh={row['bh']:.2f} {row['chunk_s']:.1f}s added={added} sizes={row['sizes']} cos={metrics.get('dir_cos',0):.3f} l_st={metrics.get('l_stick',0):.3f} l_bt={metrics.get('l_btn',0):.4f}", flush=True)

        if args.phase1_steps > 0 and replay.total() >= 32:
            print(f"Phase 1 Consolidation: {args.phase1_steps} supervised hindsight updates (with unseen-chunk val)...", flush=True)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.phase1_steps, eta_min=args.lr * 0.15)
            best_val = float("inf")
            for step in range(1, args.phase1_steps + 1):
                batch = replay.sample_batch(args.batch, args.seq_len, dev, rng)
                m = supervised_update(net, opt, batch, allowed_t, stick_soft, btn_pos_weight=1.5, train=True)
                sched.step()
                if step % 150 == 0 or step == args.phase1_steps:
                    val_str = ""
                    if val_replay.total() >= 32:
                        vb = val_replay.sample_batch(args.batch, args.seq_len, dev, rng)
                        vm = supervised_update(net, opt, vb, allowed_t, stick_soft, btn_pos_weight=1.5, train=False)
                        val_str = f" | VAL loss={vm['loss']:.3f} cos={vm['dir_cos']:.3f} l_bt={vm['l_btn']:.4f}"
                        if vm["loss"] < best_val:
                            best_val = vm["loss"]
                            save_ckpt(out / "phase1_bestval.pt", net, eye, {"phase": "phase1_bestval", "step": step, "val_loss": best_val})
                    print(f"[P1 step {step:4d}/{args.phase1_steps}] loss={m['loss']:.3f} cos={m['dir_cos']:.3f} l_st={m['l_stick']:.3f} l_bt={m['l_btn']:.4f} b={m['b_rate']:.3f}{val_str}", flush=True)
            save_ckpt(out / "phase1.pt", net, eye, {"phase": "phase1", "bh": round(total_ticks / 36000.0, 3), "sizes": replay.sizes()})
            save_ckpt(out / "latest.pt", net, eye, {"phase": "phase1", "bh": round(total_ticks / 36000.0, 3), "sizes": replay.sizes()})
            print(f"Saved {out / 'phase1.pt'} ({time.perf_counter()-t_start:.1f}s total)", flush=True)

        # Phase 2: Closed-Loop Online Self-Practice RL + Advantage-Weighted Hindsight Refinement
        if args.online_rounds > 0:
            print(f"Phase 2: Starting {args.online_rounds} closed-loop online self-practice rounds...", flush=True)
            opt_p2 = torch.optim.AdamW(net.parameters(), lr=args.lr * 0.50, weight_decay=1e-4)
            stick_soft_p2 = _make_stick_soft_table(dev, kappa=30.0)
            tracker = VisualTargetTracker(n=args.bodies, nb=nb, device=dev)
            running_ret = {bk: 0.0 for bk in BUCKETS}
            for r_idx in range(1, args.online_rounds + 1):
                t_r = time.perf_counter()
                # Exact temp=1.0 for exact on-policy PPO importance ratio == 1.000!
                ppo_data, roll, r_stats = collect_online_practice(env, eye, net, tracker, keep, allowed_t, rng, T_trial=56, temp=1.0)
                total_ticks += (28 + 56) * args.bodies

                # 1. On-policy Per-Bucket Asymmetric-Mask PPO update (4 epochs with KL early-stop!)
                pm = ppo_update(net, opt_p2, ppo_data, allowed_t, epochs=4)

                # 2. Self-imitate strictly above-baseline successful online trials directly into StratifiedSeqReplay!
                compiled_live = 0
                for b, bk in enumerate(ppo_data["body_buckets"]):
                    ep_r = float(ppo_data["ep_ret"][b])
                    running_ret[bk] = 0.85 * running_ret[bk] + 0.15 * ep_r if r_idx > 1 else ep_r
                    if ep_r > max(running_ret[bk] + 0.40, 1.5):
                        ep = {
                            "z_dino": ppo_data["z_dino"][b].numpy().copy(),
                            "depth_map": ppo_data["depth_map"][b].numpy().copy(),
                            "t_map": ppo_data["t_map"][b].numpy().copy(),
                            "s_vec": ppo_data["s_vec"][b].numpy().copy(),
                            "pads": roll["pads"][:-1, b].copy(),
                            "arrive": ppo_data["arrive"][b].numpy().copy(),
                            "weight": 1.5,
                        }
                        replay.add(bk, ep)
                        compiled_live += 1

                # 3. Periodic hindsight relabeling (every 8th round -> keeps rounds blazing fast at ~8.5s!)
                added_h = {}
                if r_idx % 8 == 0:
                    added_h = extract_hindsight_from_rollout(roll, replay, nb, dev, rng, max_per_bucket=30)
                del roll, ppo_data

                # 4. Light sharp elite anchor updates (2 steps so PPO dominates cleanly without drift!)
                sm = {}
                if replay.total() >= 64:
                    for _ in range(2):
                        batch = replay.sample_batch(args.batch, args.seq_len, dev, rng)
                        sm = supervised_update(net, opt_p2, batch, allowed_t, stick_soft_p2, btn_pos_weight=1.0, train=True)

                row = {
                    "phase": 2,
                    "round": r_idx,
                    "bh": round(total_ticks / 36000.0, 3),
                    "wall_s": round(time.perf_counter() - t_start, 1),
                    "round_s": round(time.perf_counter() - t_r, 1),
                    "compiled_live": compiled_live,
                    "added_h": added_h,
                    **r_stats,
                    **pm,
                    **{k: round(v, 4) for k, v in sm.items()},
                }
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
                if r_idx % 5 == 0 or r_idx == 1 or r_idx == args.online_rounds:
                    print(
                        f"[P2 r={r_idx:3d}/{args.online_rounds}] bh={row['bh']:.2f} {row['round_s']:.1f}s "
                        f"ret={r_stats['mean_ret']:+.2f} arr={r_stats['arr_frac']:.2f} live+={compiled_live} "
                        f"ent={pm['ent_st']:.2f} kl={pm['kl']:.4f} r0={pm['r0_err']:.4f} btn={r_stats['btn_diag']} by={r_stats['by_bucket']}",
                        flush=True,
                    )
                if r_idx % 20 == 0 or r_idx == args.online_rounds:
                    save_ckpt(out / f"p2_r{r_idx:03d}.pt", net, eye, {"phase": "phase2", "round": r_idx, "bh": row["bh"]})
                    save_ckpt(out / "latest.pt", net, eye, {"phase": "phase2", "round": r_idx, "bh": row["bh"]})

    finally:
        log_f.close()
        env.close()
    print(f"Training complete in {time.perf_counter()-t_start:.1f}s, total bh={total_ticks/36000:.2f}", flush=True)


if __name__ == "__main__":
    main()
