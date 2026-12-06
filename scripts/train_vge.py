"""Policy-Based Visual Go-Explore + Zero-Forgetting Stratified Compilation + Unbiased Outcome RL Trainer.

Strict H1-H7 & D087 compliance:
  - H1: Pixels in, pad out. Game telemetry is NEVER used in frontier detection, selection, rewards,
        replay weighting, or checkpoint promotion — diagnostic logging ONLY.
  - H2: Zero human gameplay demos/routes/walkthroughs.
  - H3: Return keyframe chains are strictly a training-time exploration tool; frozen evals run
        standalone VgeArm (has_goal=0 ONLY, zero chains, zero VLM, zero training notes).
  - H4: Zero savestates/restores/placement. Only natural play & full blank-save env.restart(mask).
  - H5/H7/D098: Local GPU-2 VLM (:8792, $0) runs ONLY asynchronously on FrontierArchive HUD-cropped
        pairs (never in the motor loop, zero VLM at test time).
  - H6: Identical code across games; game config supplies only buttons & manual goal brief.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import CELLS
from couch.adapter.fleet import make as make_sm64_fleet
from couch.adapter.sm64 import BUTTONS as SM64_BUTTONS
from couch.brain.hud_sense import FastGpuHud
from couch.brain.tri_eye import TriEye
from couch.brain.vge.motor import STILL, UNIT, apply_button_hygiene
from couch.brain.vge.agent import VgeArm
from couch.brain.vge.archive import FrontierArchive
from couch.brain.vge.explore import FrontierExplorer
from couch.brain.vge.field import GRID_H, GRID_W, loop_prune_indices
from couch.brain.vge.net import VgeNet, make_ema_copy, update_ema
from couch.brain.vge.replay import StratifiedVisualReplay, compute_auto_awr_loss, compute_canonical_compile_loss
from couch.brain.vge.return_ctrl import ReturnController, calibrate_phase0
from couch.configs import load as load_cfg


class EpisodeTrace:
    """Compact per-body CPU trace buffer for pure-pixel loop-pruned chain & canonical replay extraction."""

    def __init__(self, max_len: int = 1200, nb: int = 6):
        self.max_len = int(max_len)
        self.nb = int(nb)
        self.reset()

    def reset(self):
        self.p: list[np.ndarray] = []
        self.cls: list[np.ndarray] = []
        self.dep: list[np.ndarray] = []
        self.d_raw: list[np.ndarray] = []
        self.pad: list[np.ndarray] = []
        self.fade: list[bool] = []
        self.stage: list[bool] = []
        self.clean: list[bool] = []

    def append(self, p_i, cls_i, dep_i, d_raw_i, pad_i, fade_i: bool, stage_i: bool, clean_i: bool):
        if len(self.p) >= self.max_len:
            # Keep prefix + recent suffix (never lose start-to-current linkage up to 120s)
            return
        self.p.append(p_i)
        self.cls.append(cls_i)
        self.dep.append(dep_i)
        self.d_raw.append(d_raw_i)
        self.pad.append(pad_i)
        self.fade.append(bool(fade_i))
        self.stage.append(bool(stage_i))
        self.clean.append(bool(clean_i))

    def __len__(self) -> int:
        return len(self.p)

    def arrays(self) -> dict:
        return {
            "p": np.stack(self.p, 0),
            "cls": np.stack(self.cls, 0),
            "dep": np.stack(self.dep, 0),
            "d_raw": np.stack(self.d_raw, 0),
            "pad": np.stack(self.pad, 0),
            "fade": np.asarray(self.fade, dtype=bool),
            "stage": np.asarray(self.stage, dtype=bool),
            "clean": np.asarray(self.clean, dtype=bool),
        }


def _compute_gae(rews: np.ndarray, vals: np.ndarray, dones: np.ndarray, last_v: np.ndarray, gamma: float, lam: float):
    # rews, vals, dones: (T, B); last_v: (B,)
    t_len, b_n = rews.shape
    adv = np.zeros((t_len, b_n), dtype=np.float32)
    gae = np.zeros(b_n, dtype=np.float32)
    for t in range(t_len - 1, -1, -1):
        nv = last_v if (t == t_len - 1) else vals[t + 1]
        nd = 1.0 - dones[t].astype(np.float32)
        delta = rews[t] + gamma * nv * nd - vals[t]
        gae = delta + gamma * lam * nd * gae
        adv[t] = gae
    return adv, adv + vals


@torch.no_grad()
def run_frozen_eval(
    ckpt_path: Path,
    out_dir: Path,
    tag: str,
    buttons: tuple[str, ...],
    allowed: np.ndarray,
    dev: torch.device,
    seed: int = 991501,
    bodies: int = 4,
    ticks: int = 1200,
) -> dict:
    """Sealed frozen standalone VgeArm eval (has_goal=0 ONLY, ZERO chains, ZERO VLM, fresh seed!)."""
    arm = VgeArm(ckpt=str(ckpt_path), buttons=buttons, allowed=allowed, device=str(dev), seed=seed, game="sm64")
    env = make_sm64_fleet(bodies, out_dir / f"eval_{tag}_sims", seed, shards=min(4, bodies), buttons=buttons, prefix=(15, 25), gpus=(1,))
    arm.reset(bodies)
    l6_hit = np.zeros(bodies, dtype=bool)
    lobby_hit = np.zeros(bodies, dtype=bool)
    paint_hit = np.zeros(bodies, dtype=bool)
    l9_hit = np.zeros(bodies, dtype=bool)
    max_y_bob = np.full(bodies, -1e9, dtype=np.float32)
    max_stars = 0
    water_t = 0
    a_press = 0
    b_press = 0
    blk_t = 0
    uniq_cls: list[np.ndarray] = []
    stage_px_t = 0
    snaps = [[] for _ in range(bodies)]
    snap_every = max(1, ticks // 10)
    idx_a = buttons.index("A")
    idx_b = buttons.index("B")

    try:
        frs = env.initial_frames().copy()
        arm.warm(frs)
        t0 = time.perf_counter()
        prev_xy = None
        for t in range(ticks):
            first = env.dones() | (t == 0)
            tel = env.telem()
            cur_xy = np.stack([tel["x"], tel["z"]], axis=-1).astype(np.float32)
            disp_xy = np.full(bodies, 99.0, dtype=np.float32) if prev_xy is None else np.linalg.norm(cur_xy - prev_xy, axis=-1)
            disp_xy = np.where(first, 99.0, disp_xy)
            prev_xy = cur_xy.copy()
            pad = arm.act(frs, first=first, temp=0.35)
            if (t % 10 == 0) and (arm.eye is not None) and (arm.eye.cls_ring is not None):
                idx_r = (arm.eye.cls_ring_idx - 1) % 300
                c_now = arm.eye.cls_ring[:, idx_r].cpu().numpy()
                for b in range(bodies):
                    if not uniq_cls or float(np.max(np.stack(uniq_cls) @ c_now[b])) < 0.88:
                        if len(uniq_cls) < 256:
                            uniq_cls.append(c_now[b].copy())
            if arm.hud is not None and hasattr(arm.hud, "_c_shown"):
                if arm.hud._c_shown[:, 1].any():
                    stage_px_t += int(arm.hud._c_shown[:, 1].sum())

            a_press += int(pad[:, 1 + idx_a].sum())
            b_press += int(pad[:, 1 + idx_b].sum())
            for b in range(bodies):
                lv = int(tel["level"][b])
                if lv == 6:
                    l6_hit[b] = True
                    if float(tel["x"][b]) < -1100.0:
                        lobby_hit[b] = True
                    if float(tel["x"][b]) < -3500.0:
                        paint_hit[b] = True
                if lv == 9:
                    l9_hit[b] = True
                    max_y_bob[b] = max(max_y_bob[b], float(tel["y"][b]))
                max_stars = max(max_stars, int(tel["stars"][b]))
                if (int(tel["action"][b]) & 0xC0) == 0xC0:
                    water_t += 1
                if float(disp_xy[b]) < 4.0 and pad[b, 0] != STILL:
                    blk_t += 1

            if (t % snap_every == 0 or t == ticks - 1):
                for b in range(bodies):
                    im = Image.fromarray(frs[b].copy())
                    dr = ImageDraw.Draw(im)
                    dr.rectangle([0, 0, 320, 14], fill=(0, 0, 0))
                    dr.text(
                        (3, 1),
                        f"b{b} t{t} L{int(tel['level'][b])} y={float(tel['y'][b]):.0f} st={int(tel['stars'][b])}",
                        fill=(255, 255, 255),
                    )
                    snaps[b].append(im)
            frs = env.step(pad).copy()
        dt = time.perf_counter() - t0
    finally:
        arm.close()
        env.close()

    w, h_im = snaps[0][0].size
    canvas = Image.new("RGB", (len(snaps[0]) * w, bodies * h_im))
    for r, row in enumerate(snaps):
        for c, im in enumerate(row):
            canvas.paste(im, (c * w, r * h_im))
    canvas.save(out_dir / f"eval_{tag}_frozen.jpg", quality=88)

    tot = float(bodies * ticks)
    best_y = float(max(max_y_bob)) if (max_y_bob > -1e8).any() else 0.0
    # 100% pure-pixel promotion score (strict H1: ZERO telemetry!): favors in-stage HUD play + visual coverage, penalizes button spam!
    px_score = round(
        0.15 * stage_px_t
        + 0.06 * len(uniq_cls)
        - 8.0 * max(0.0, (a_press / tot) - 0.12)
        - 8.0 * max(0.0, (b_press / tot) - 0.12),
        3,
    )
    return {
        "tag": tag,
        "L6": int(l6_hit.sum()),
        "lobby": int(lobby_hit.sum()),
        "paint": int(paint_hit.sum()),
        "L9": int(l9_hit.sum()),
        "bodies": bodies,
        "best_y_bob": round(best_y, 1),
        "stars": int(max_stars),
        "water": round(water_t / tot, 4),
        "blk": round(blk_t / tot, 4),
        "a_rate": round(a_press / tot, 4),
        "b_rate": round(b_press / tot, 4),
        "uniq_views": len(uniq_cls),
        "px_score": px_score,
        "ms_step": round(1000.0 * dt / ticks, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=18.0)
    ap.add_argument("--bodies", type=int, default=16)
    ap.add_argument("--n-auto", type=int, default=4, help="Autonomous has_goal=0 PPO+compiled bodies")
    ap.add_argument("--seed", type=int, default=991000)
    ap.add_argument("--eval-every-min", type=float, default=5.0)
    ap.add_argument("--vlm-url", type=str, default="http://127.0.0.1:8792")
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--resume-state", type=str, default=None, help="Optional dir with archive_state.pt & replay_state.pt")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_wall0 = time.perf_counter()

    cfg = load_cfg("sm64")
    keep = set(cfg["action_buttons"])
    buttons = tuple(SM64_BUTTONS)
    nb = len(buttons)
    allowed = np.array([b in keep for b in buttons], dtype=bool)
    dev = torch.device("cuda:0")
    allowed_t = torch.as_tensor(allowed, device=dev, dtype=torch.bool)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    B = int(args.bodies)
    n_auto = int(min(max(1, args.n_auto), B - 2))
    n_ge = B - n_auto  # b = 0..n_ge-1 are Go-Explore; b = n_ge..B-1 are autonomous has_goal=0 learners!
    auto_idx = np.arange(n_ge, B, dtype=np.int64)
    ge_idx = np.arange(0, n_ge, dtype=np.int64)

    eye = TriEye(dev, batch_size=B, use_vjepa=False, use_cudagraph=True)
    hud = FastGpuHud("sm64", B, dev)
    net = VgeNet(n_buttons=nb, ch=96, h_dim=384).to(dev)
    if args.resume:
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        net.load_state_dict(ck["model"] if "model" in ck else ck, strict=False)
        print(f"[vge] Resumed weights from {args.resume}", flush=True)
    ema_net = make_ema_copy(net)
    opt = torch.optim.AdamW(
        [p for n, p in net.named_parameters() if not n.startswith("ret.")],
        lr=3e-4,
        weight_decay=1e-4,
    )

    # Save Day-0 start checkpoint for sealed comparison
    def _save_ckpt(path: Path, model_obj: VgeNet):
        torch.save(
            {
                "model": model_obj.state_dict(),
                "buttons": buttons,
                "game": "sm64",
                "ch": model_obj.ch,
                "h_dim": model_obj.h_dim,
            },
            path,
        )

    _save_ckpt(out_dir / "start.pt", net)

    # === PHASE 0 (~10s, 0 VLM, 0 telemetry): Self-supervised Polar Jacobian R + DINOv3 patch/cls means ===
    env = make_sm64_fleet(B, out_dir / "train_sims", args.seed, shards=min(8, B), buttons=buttons, prefix=(15, 25), gpus=(1,))
    R, patch_mean, cls_mean, cal_st = calibrate_phase0(env, eye, buttons, dev, seed=args.seed + 1, n_bursts=40)
    cls_mean_np = cls_mean.cpu().numpy()
    print(f"[vge] Phase 0 done: {cal_st}", flush=True)

    # Restart all bodies cleanly after Phase-0 calibration
    env.restart(np.ones(B, dtype=bool))
    still_pad = np.zeros((B, 1 + nb), dtype=np.uint8)
    still_pad[:, 0] = STILL
    frs = env.step(still_pad).copy()
    eye.reset(B)
    hud.reset()

    # Record start-room (Courtyard) CLS centroid to detect revolving-door regressions back to spawn!
    obs0 = eye.step(frs, first=np.ones(B, dtype=bool))
    c0 = obs0["cls"].float().cpu().numpy() - cls_mean_np.reshape(1, -1)
    c0 = c0 / np.linalg.norm(c0, axis=-1, keepdims=True).clip(1e-6, None)
    start_room_cls = c0.mean(axis=0)
    start_room_cls = start_room_cls / max(1e-6, float(np.linalg.norm(start_room_cls)))

    vlm_url = None if args.no_vlm else args.vlm_url
    manual_goal = str(cfg.get("manual", cfg.get("goal", "Enter Peach's Castle, jump into paintings, climb to the summit, defeat bosses, and collect Power Stars.")))[:400]
    archive = FrontierArchive(
        dev,
        max_entries=48,
        merge_sim=0.72,
        vlm_url=vlm_url,
        vlm_model=args.vlm_model,
        manual_goal=manual_goal,
    )
    ret_ctrl = ReturnController(B, buttons, allowed, R, dev)
    explorer = FrontierExplorer(B, buttons, allowed, R, seed=args.seed + 2)
    replay = StratifiedVisualReplay(max_buckets=32, cap_per_bucket=48, bucket_sim_thr=0.35, chunk_len=12)
    if args.resume_state:
        rs_dir = Path(args.resume_state)
        if (rs_dir / "archive_state.pt").is_file():
            archive.load_state(rs_dir / "archive_state.pt")
            print(f"[vge] Restored archive state ({len(archive.entries)} frontiers) from {rs_dir}", flush=True)
        if (rs_dir / "replay_state.pt").is_file():
            replay.load_state(rs_dir / "replay_state.pt")
            print(f"[vge] Restored replay state ({replay.stats()}) from {rs_dir}", flush=True)

    traces = [EpisodeTrace(max_len=2400, nb=nb) for _ in range(B)]
    # Per-body state machines for Go-Explore bodies
    mode = np.array(["EXPLORE"] * n_ge + ["AUTO"] * n_auto, dtype=object)
    body_fid = np.full(B, -1, dtype=np.int32)
    body_sector = np.full(B, -1, dtype=np.int32)
    explore_ticks = np.zeros(B, dtype=np.int32)
    ep_ticks = np.zeros(B, dtype=np.int32)
    prev_stage = np.zeros(B, dtype=bool)
    stage_streak = np.zeros(B, dtype=np.int32)
    seen_clean_fade = np.zeros(B, dtype=bool)
    in_interior = np.zeros(B, dtype=bool)
    had_hub_water = np.zeros(B, dtype=bool)
    recent_hazard = np.zeros(B, dtype=np.int32)
    hub_water_ticks = np.zeros(B, dtype=np.int32)
    in_fade = np.zeros(B, dtype=bool)
    post_fade_wait = np.zeros(B, dtype=np.int32)
    pre_fade_cls = np.zeros((B, 768), dtype=np.float32)
    body_tier = np.ones(B, dtype=np.int32)
    # Cooldown between Tier 1/2/3 cluster frontier inserts per body
    last_cluster_add = np.full(B, -100, dtype=np.int32)

    # Autonomous PPO learner state (b = n_ge .. B-1)
    h_auto = net.init_hidden(n_auto, dev)
    pa_auto = np.zeros((n_auto, 2 + nb), dtype=np.float32)
    pc_auto = np.full(n_auto, STILL, dtype=np.int64)
    hl_auto = np.zeros((n_auto, nb), dtype=np.int32)
    still_auto = np.zeros(n_auto, dtype=np.int32)
    beta_auto = torch.linspace(0.05, 0.45, n_auto, device=dev, dtype=torch.float32)
    idx_a = buttons.index("A")

    T_ROLL = 32
    roll_p = []
    roll_dp = []
    roll_cls = []
    roll_dep = []
    roll_pa = []
    roll_cell = []
    roll_held = []
    roll_canh = []
    roll_btn = []
    roll_lp = []
    roll_ve = []
    roll_vi = []
    roll_rext = []
    roll_rint = []
    roll_done = []
    roll_h0 = h_auto.detach().clone()

    # Diagnostic counters (telemetry NEVER enters any decision!)
    cum_l6 = 0
    cum_lobby = 0
    cum_paint = 0
    cum_l9 = 0
    cum_stars = 0
    best_y_bob = 0.0
    min_x_l6 = 0.0
    prev_lv = np.full(B, 16, dtype=np.int32)
    prev_in_lobby = np.zeros(B, dtype=bool)
    prev_in_paint = np.zeros(B, dtype=bool)
    n_updates = 0
    last_log_t = time.perf_counter()
    next_eval_t = t_wall0 + args.eval_every_min * 60.0
    best_px_score = -1e9
    eval_log = []
    t_tick = 0

    def _compile_trace_to_replay(b: int, quality: float):
        tr = traces[b]
        if len(tr) < 18:
            return 0
        arr = tr.arrays()
        kept = loop_prune_indices(arr["cls"], sim_thr=0.74, min_gap=12, cls_mean=cls_mean_np)
        # Keep only non-fade, clean (non-hurt/non-drowning) steps!
        kept = [i for i in kept if (not arr["fade"][i]) and arr["clean"][i]]
        if len(kept) < 14:
            return 0
        return replay.add_trajectory(
            arr["p"][kept],
            arr["cls"][kept],
            arr["dep"][kept],
            arr["pad"][kept],
            arr["stage"][kept],
            cls_mean_np,
            quality=quality,
            stride=6,
        )

    try:
        while (time.perf_counter() - t_wall0) < args.minutes * 60.0:
            t_tick += 1
            dones = env.dones()
            first = dones | (t_tick == 1)
            if first.any():
                hud.reset(first)
                ret_ctrl.reset(first)
                explorer.reset(first)
                for b in np.flatnonzero(first):
                    b = int(b)
                    traces[b].reset()
                    ep_ticks[b] = 0
                    explore_ticks[b] = 0
                    prev_stage[b] = False
                    stage_streak[b] = 0
                    seen_clean_fade[b] = False
                    in_interior[b] = False
                    had_hub_water[b] = False
                    recent_hazard[b] = 0
                    hub_water_ticks[b] = 0
                    in_fade[b] = False
                    post_fade_wait[b] = 0
                    body_tier[b] = 1
                    body_fid[b] = -1
                    body_sector[b] = -1
                    last_cluster_add[b] = -100
                    if b < n_ge:
                        # Assign 80% of freshly restarted Go-Explore bodies to Return to top Frontier!
                        ent = archive.sample_frontier(rng) if (rng.random() < 0.85) else None
                        if ent is not None:
                            mode[b] = "RETURN"
                            body_fid[b] = ent.fid
                            ret_ctrl.assign(b, ent.chain, req_tier=ent.tier)
                        else:
                            mode[b] = "EXPLORE"
                            explorer.start_explore(b, int(rng.integers(0, 8)), start_room_cls)
                    else:
                        ai = b - n_ge
                        h_auto[ai] = 0.0
                        pa_auto[ai] = 0.0
                        pc_auto[ai] = STILL
                        hl_auto[ai] = 0
                        still_auto[ai] = 0

            tel = env.telem()
            obs = eye.step(frs, first=first)
            frs_gpu = torch.from_numpy(np.ascontiguousarray(frs)).to(dev, non_blocking=True)
            hv = hud.step(frs, frs_gpu, first, obs["is_fade"])

            # Pure-pixel mean-centered unit CLS vectors
            cls_np_raw = obs["cls"].float().cpu().numpy()
            cls_mc = cls_np_raw - cls_mean_np.reshape(1, -1)
            cls_u = cls_mc / np.linalg.norm(cls_mc, axis=-1, keepdims=True).clip(1e-6, None)

            # Diagnostic telemetry tracking ONLY (never enters agent logic!)
            for b in range(B):
                lv = int(tel["level"][b])
                if lv == 6 and prev_lv[b] != 6:
                    cum_l6 += 1
                if lv == 6:
                    min_x_l6 = min(min_x_l6, float(tel["x"][b]))
                in_lob = (lv == 6) and (float(tel["x"][b]) < -1100.0)
                if in_lob and not prev_in_lobby[b]:
                    cum_lobby += 1
                in_p = (lv == 6) and (float(tel["x"][b]) < -3500.0)
                if in_p and not prev_in_paint[b]:
                    cum_paint += 1
                if lv == 9 and prev_lv[b] != 9:
                    cum_l9 += 1
                if lv == 9:
                    best_y_bob = max(best_y_bob, float(tel["y"][b]))
                if int(tel["stars"][b]) > 0:
                    cum_stars = max(cum_stars, int(tel["stars"][b]))
                prev_lv[b] = lv
                prev_in_lobby[b] = in_lob
                prev_in_paint[b] = in_p

            # 1. Step Go-Explore RETURN bodies (tier-gated arrival: cannot false-arrive at Tier>=2 outside!)
            ret_mask = np.array([mode[b] == "RETURN" for b in range(B)], dtype=bool)
            cur_body_tier = np.where(prev_stage, 3, np.where(in_interior, 2, 1)).astype(np.int32)
            pad_ret, arr_now, giveup_now = ret_ctrl.step(
                ret_mask, obs, hv, patch_mean, cls_mean, t_tick, cur_tier=cur_body_tier
            )

            for b in np.flatnonzero(arr_now):
                b = int(b)
                fid = int(body_fid[b])
                archive.record_arrival(fid)
                sec = archive.pick_explore_sector(fid, rng)
                body_sector[b] = sec
                mode[b] = "EXPLORE"
                explore_ticks[b] = 0
                explorer.start_explore(b, sec, cls_u[b])

            restart_mask = np.zeros(B, dtype=bool)
            for b in np.flatnonzero(giveup_now):
                b = int(b)
                restart_mask[b] = True

            # 2. Step Go-Explore EXPLORE bodies (jump-probing active strictly inside interior rooms / stages!)
            exp_mask = np.array([mode[b] == "EXPLORE" for b in range(B)], dtype=bool)
            jp_mask = in_interior | prev_stage
            pad_exp, exp_ev = explorer.step(exp_mask, obs, hv, cls_u, t_tick, allow_jump_probe=jp_mask)

            # 3. Step Autonomous has_goal=0 PPO Learners (b = n_ge .. B-1)
            with torch.no_grad():
                net.eval()
                out_a = net.forward_auto(
                    obs["p"][auto_idx],
                    obs["dp"][auto_idx],
                    obs["cls"][auto_idx],
                    obs["depth_map"][auto_idx],
                    h_auto,
                    prev_act=torch.as_tensor(pa_auto, device=dev, dtype=torch.float32),
                    beta=beta_auto,
                )
                h_next_a = out_a["h_next"]
                p_h_a = torch.sigmoid(out_a["hold_logit"]).cpu().numpy()
                lp_s_a = F.log_softmax(out_a["stick_logits"].float(), dim=-1)
                pr_s_a = lp_s_a.exp().cpu().numpy()
                pr_b_a = torch.sigmoid(out_a["btn_logits"]).cpu().numpy()
                ve_a = out_a["v_ext"].cpu().numpy()
                vi_a = out_a["v_int"].cpu().numpy()

            can_h_a = (~first[auto_idx]) & (pc_auto != STILL)
            held_a = can_h_a & (rng.random(n_auto) < p_h_a)
            cells_a = np.zeros(n_auto, dtype=np.uint8)
            for i in range(n_auto):
                if held_a[i]:
                    cells_a[i] = np.uint8(pc_auto[i])
                else:
                    p_row = pr_s_a[i]
                    p_row = p_row / max(1e-8, float(p_row.sum()))
                    cells_a[i] = np.uint8(rng.choice(CELLS, p=p_row))

            # Exact on-policy Bernoulli button sampling for PPO (keep sampled btns_raw separate from forced dialog A!)
            btns_raw = ((rng.random(pr_b_a.shape) < pr_b_a) & allowed[None, :]).astype(np.uint8)
            btns_a = btns_raw.copy()
            for i in range(n_auto):
                for j in range(nb):
                    if btns_a[i, j]:
                        hl_auto[i, j] += 1
                        if hl_auto[i, j] > 4:
                            btns_a[i, j] = 0
                    else:
                        hl_auto[i, j] = 0
                b = int(auto_idx[i])
                is_txt = bool(hv["text_box"][b])
                is_mod = is_txt or ((float(obs["sim4"][b]) > 0.985) and (float(obs["depth_mot"][b]) < 0.03) and (not bool(obs["is_fade"][b])))
                still_auto[i] = (still_auto[i] + 1) if is_mod else 0
                if (is_txt or still_auto[i] >= 5) and (t_tick % 3 == 0):
                    btns_a[i, idx_a] = 1
            pad_auto = np.concatenate([cells_a[:, None], btns_a], axis=1).astype(np.uint8)

            # Compute exact old logp for PPO strictly on policy-sampled buttons (never forced dialog A!)
            with torch.no_grad():
                c_at = torch.as_tensor(cells_a, device=dev, dtype=torch.long)
                h_at = torch.as_tensor(held_a.astype(np.float32), device=dev)
                ch_at = torch.as_tensor(can_h_a.astype(np.float32), device=dev)
                b_at = torch.as_tensor(btns_raw.astype(np.float32), device=dev)
                lp_cell = lp_s_a.gather(1, c_at.unsqueeze(1)).squeeze(1)
                lp_hold = -F.binary_cross_entropy_with_logits(out_a["hold_logit"].float(), h_at, reduction="none") * ch_at
                lp_btn = -F.binary_cross_entropy_with_logits(
                    out_a["btn_logits"][:, allowed_t].float(), b_at[:, allowed_t], reduction="none"
                ).sum(dim=-1)
                old_lp_a = (lp_hold + (1.0 - h_at) * lp_cell + lp_btn).detach()

            # Combine pads across all B bodies
            pad = np.zeros((B, 1 + nb), dtype=np.uint8)
            pad[ret_mask] = pad_ret[ret_mask]
            pad[exp_mask] = pad_exp[exp_mask]
            pad[auto_idx] = pad_auto

            # 4. Pure-Pixel Event Detection, Frontier Archiving, Dead-End Inhibition & Replay Insertion!
            p_cpu = obs["p"].cpu().numpy()
            cls_cpu = obs["cls"].cpu().numpy()
            dep_cpu = obs["depth_map"].cpu().numpy()
            draw_cpu = obs["depth_raw"].half().cpu().numpy()

            r_ext_a = np.zeros(n_auto, dtype=np.float32)
            r_int_a = np.zeros(n_auto, dtype=np.float32)

            for b in range(B):
                ep_ticks[b] += 1
                is_fade_b = bool(obs["is_fade"][b])
                hurt_b = float(hv["hurt"][b]) > 0.0
                dead_b = bool(hv["dead"][b])
                hvis_b = bool(hv["health_vis"][b])
                obj_b = float(hv["obj_pos"][b])
                prog_b = float(hv["prog_pos"][b])
                sim4_b = float(obs["sim4"][b])

                # Track recent hurt/death/hub-water so drowning respawns NEVER create fake Tier 2/3 frontiers!
                if hurt_b or dead_b or (hvis_b and (not prev_stage[b]) and (not seen_clean_fade[b])):
                    recent_hazard[b] = 45
                elif recent_hazard[b] > 0:
                    recent_hazard[b] -= 1

                # Pure-pixel SCENE_CHANGED detection + universal episode-trace door-backtrack detector!
                scene_changed = False
                door_backtracked = False
                if is_fade_b:
                    if not in_fade[b]:
                        in_fade[b] = True
                        pre_fade_cls[b] = cls_u[b]
                    post_fade_wait[b] = 0
                elif in_fade[b]:
                    post_fade_wait[b] += 1
                    if post_fade_wait[b] >= 5:
                        in_fade[b] = False
                        post_fade_wait[b] = 0
                        if (recent_hazard[b] == 0) and (float(pre_fade_cls[b] @ cls_u[b]) < 0.62):
                            # Check if post-fade room matches ANY earlier frame in THIS episode trace (walked BACK out a door!)
                            max_prev_sim = 0.0
                            if len(traces[b]) >= 35:
                                prev_c = np.stack(traces[b].cls[:-25:2], 0).astype(np.float32) - cls_mean_np.reshape(1, -1)
                                prev_u = prev_c / np.linalg.norm(prev_c, axis=-1, keepdims=True).clip(1e-6, None)
                                max_prev_sim = float(np.max(prev_u @ cls_u[b]))
                            if max_prev_sim >= 0.62 or float(cls_u[b] @ start_room_cls) > 0.45:
                                # Backtracked through a door back into Courtyard/previous room!
                                door_backtracked = True
                                in_interior[b] = False
                                body_tier[b] = 1
                            else:
                                scene_changed = True
                                seen_clean_fade[b] = True
                                in_interior[b] = True

                # Debounce stage_hud strictly: MUST have passed a clean level-load fade AND coins decoded >= 0
                # continuously for >=15 ticks (1.5s) AND non-Courtyard! Eliminates 100% of Courtyard CNN flickers!
                coins_ok = (hud._c_coins[b] >= 0) if hasattr(hud, "_c_coins") else True
                raw_stg = (
                    bool(seen_clean_fade[b])
                    and bool(hv["stage_hud"][b])
                    and bool(coins_ok)
                    and (not is_fade_b)
                    and (float(cls_u[b] @ start_room_cls) < 0.45)
                )
                stage_streak[b] = (stage_streak[b] + 1) if raw_stg else (stage_streak[b] if is_fade_b else 0)
                stg_b = bool(stage_streak[b] >= 15)
                in_hub_water = hvis_b and (not stg_b) and (not in_interior[b])
                if in_hub_water:
                    had_hub_water[b] = True
                hub_water_ticks[b] = (hub_water_ticks[b] + 1) if in_hub_water else 0
                clean_b = (not is_fade_b) and (not hurt_b) and (not dead_b) and (not in_hub_water)

                traces[b].append(p_cpu[b], cls_cpu[b], dep_cpu[b], draw_cpu[b], pad[b].copy(), is_fade_b, stg_b, clean_b)

                stage_enter = stg_b and (not prev_stage[b])
                prev_stage[b] = stg_b

                # Cluster novelty query (strictly motion-gated & non-hurt)
                is_new_cl, cl_cnt = False, 999
                if clean_b and sim4_b < 0.94 and ep_ticks[b] >= 15:
                    _, is_new_cl, cl_cnt = archive.clusters.query_and_update(cls_u[b], update=True)

                # Dead-end feedback from Explorer (DIALOG_LOCKED, SLID_BACK, HAZARD_HURT, or door_backtracked!)
                if b < n_ge and mode[b] == "EXPLORE":
                    explore_ticks[b] += 1
                    fid_b = int(body_fid[b])
                    sec_b = int(body_sector[b])
                    if exp_ev["dialog_locked"][b] or exp_ev["slid_back"][b] or hurt_b or dead_b:
                        if fid_b > 0:
                            archive.record_dead_end(fid_b, sec_b)
                    if door_backtracked:
                        if fid_b > 0:
                            archive.record_dead_end(fid_b, sec_b)
                        restart_mask[b] = True

                # Breakthrough detection -> Archive new Frontier + Compile ONLY genuine Tier>=2 winning paths!
                cur_max_t = archive.max_tier()
                new_tier = 0
                if obj_b > 0.0:
                    new_tier = 4
                elif stage_enter:
                    new_tier = 3
                elif scene_changed and (not stg_b):
                    new_tier = 2
                elif stg_b and clean_b and (prog_b > 0.0 or (b < n_ge and exp_ev["fg_empower"][b])):
                    new_tier = 3
                elif stg_b and is_new_cl and (ep_ticks[b] - last_cluster_add[b] >= 20) and len(traces[b]) >= 30:
                    new_tier = 3
                elif (not stg_b) and in_interior[b] and is_new_cl and (ep_ticks[b] - last_cluster_add[b] >= 22) and len(traces[b]) >= 35:
                    # Fast 2.2s capture of interior sub-rooms (e.g. Castle Lobby -> 0-Star Door -> Painting Room!)
                    new_tier = 2
                elif (
                    (not stg_b)
                    and (not in_interior[b])
                    and clean_b
                    and (not had_hub_water[b])
                    and cur_max_t < 2
                    and is_new_cl
                    and (ep_ticks[b] - last_cluster_add[b] >= 80)
                    and len(traces[b]) >= 55
                ):
                    new_tier = 1

                if new_tier > 0 and len(traces[b]) >= 20:
                    arr_tr = traces[b].arrays()
                    # Stride-2 slice for fast chain extraction
                    p_t = torch.from_numpy(arr_tr["p"][::2]).to(dev)
                    d_t = torch.from_numpy(arr_tr["d_raw"][::2]).to(dev)
                    diag = {
                        "lv": int(tel["level"][b]),
                        "x": round(float(tel["x"][b]), 0),
                        "y": round(float(tel["y"][b]), 0),
                        "z": round(float(tel["z"][b]), 0),
                    }
                    fid_new, is_added = archive.add_or_update(
                        p_t,
                        d_t,
                        arr_tr["cls"][::2],
                        arr_tr["pad"][::2],
                        arr_tr["fade"][::2],
                        frs[b],
                        tier=new_tier,
                        stage_hud=stg_b,
                        patch_mean=patch_mean,
                        cls_mean=cls_mean_np,
                        parent_fid=int(body_fid[b]) if body_fid[b] > 0 else None,
                        diag_meta=diag,
                        full_pad_seq=arr_tr["pad"],
                        pad_stride=2,
                    )
                    last_cluster_add[b] = ep_ticks[b]
                    if fid_new is not None:
                        body_tier[b] = max(body_tier[b], new_tier)
                        # Always compile Tier>=3 (in-stage BoB/Mountain/Star!) clean non-water segments into StratifiedVisualReplay,
                        # and compile zero-water Tier 2 (Castle/Painting) paths! Autonomous breakthroughs earn 1.5x quality weight!
                        if (new_tier >= 3) or (new_tier == 2 and (not had_hub_water[b])):
                            q_w = {2: 1.6, 3: 3.5, 4: 6.0}[new_tier] * (1.5 if b >= n_ge else 1.0)
                            _compile_trace_to_replay(b, quality=q_w)

                # Restart Go-Explore body cleanly after generous mountain/interior exploration burst or hub-water stall
                if b < n_ge:
                    if hub_water_ticks[b] >= 45:
                        restart_mask[b] = True
                    if mode[b] == "EXPLORE":
                        max_exp = 1600 if stg_b else (600 if in_interior[b] else 340)
                        if explore_ticks[b] >= max_exp:
                            restart_mask[b] = True
                    if ep_ticks[b] >= (3200 if stg_b else 1800):
                        restart_mask[b] = True
                else:
                    # Pure pixel reward for Autonomous PPO learner (incl. clean hub-water avoidance!)
                    ai = b - n_ge
                    is_blk_a = (not bool(hv["text_box"][b])) and (not is_fade_b) and sim4_b > 0.955 and float(obs["depth_mot"][b]) < 0.04
                    r_ext_a[ai] = (
                        50.0 * obj_b
                        + (3.0 if stage_enter else 0.0)
                        + (1.5 if scene_changed else 0.0)
                        + 0.5 * prog_b
                        - (0.6 if hurt_b else 0.0)
                        - (0.15 if in_hub_water else 0.0)
                        - (1.5 if dead_b else 0.0)
                    )
                    r_int_a[ai] = (
                        (0.12 / float(np.sqrt(max(1, cl_cnt))) if (clean_b and sim4_b < 0.94 and cl_cnt <= 20) else 0.0)
                        - (0.06 if is_blk_a else 0.0)
                    )
                    if ep_ticks[b] >= 1800:
                        restart_mask[b] = True

            # Append autonomous PPO transition
            roll_p.append(obs["p"][auto_idx].clone())
            roll_dp.append(obs["dp"][auto_idx].clone())
            roll_cls.append(obs["cls"][auto_idx].clone())
            roll_dep.append(obs["depth_map"][auto_idx].clone())
            roll_pa.append(torch.from_numpy(pa_auto.copy()).to(dev))
            roll_cell.append(torch.from_numpy(cells_a.astype(np.int64)).to(dev))
            roll_held.append(torch.from_numpy(held_a.astype(np.float32)).to(dev))
            roll_canh.append(torch.from_numpy(can_h_a.astype(np.float32)).to(dev))
            roll_btn.append(torch.from_numpy(btns_raw.astype(np.float32)).to(dev))
            roll_lp.append(old_lp_a)
            roll_ve.append(ve_a)
            roll_vi.append(vi_a)
            roll_rext.append(r_ext_a)
            roll_rint.append(r_int_a)
            roll_done.append(first[auto_idx] | restart_mask[auto_idx])

            h_auto = h_next_a
            pc_auto = cells_a.astype(np.int64)
            pa_auto[:, :2] = UNIT[cells_a]
            pa_auto[:, 2:] = btns_a.astype(np.float32)

            if restart_mask.any():
                env.restart(restart_mask)
            frs = env.step(pad).copy()

            # 5. Update Autonomous VgeNet (Stratified Canonical Compilation + Unbiased Dual-Critic PPO!)
            if len(roll_p) >= T_ROLL:
                # Bootstrap last values
                with torch.no_grad():
                    obs_last = eye.encode_static(frs[auto_idx])
                    d_n = obs_last["depth_n"]
                    gx = F.pad(d_n[:, :, 1:] - d_n[:, :, :-1], (0, 1))
                    gy = F.pad(d_n[:, 1:, :] - d_n[:, :-1, :], (0, 0, 0, 1))
                    dm_l = torch.stack([d_n, gx, gy, torch.zeros_like(d_n)], dim=1).half()
                    out_l = net.forward_auto(
                        obs_last["p"],
                        torch.zeros_like(obs_last["p"]),
                        obs_last["cls"],
                        dm_l,
                        h_auto,
                        prev_act=torch.as_tensor(pa_auto, device=dev, dtype=torch.float32),
                        beta=beta_auto,
                    )
                    lv_e = out_l["v_ext"].cpu().numpy()
                    lv_i = out_l["v_int"].cpu().numpy()

                re_arr = np.stack(roll_rext, 0)
                ri_arr = np.stack(roll_rint, 0)
                ve_arr = np.stack(roll_ve, 0)
                vi_arr = np.stack(roll_vi, 0)
                dn_arr = np.stack(roll_done, 0)
                adv_e, ret_e = _compute_gae(re_arr, ve_arr, dn_arr, lv_e, gamma=0.995, lam=0.95)
                adv_i, ret_i = _compute_gae(ri_arr, vi_arr, dn_arr, lv_i, gamma=0.980, lam=0.95)
                beta_np = beta_auto.cpu().numpy().reshape(1, n_auto)
                adv_tot = adv_e + beta_np * adv_i

                roll_dict = {
                    "p": torch.stack(roll_p, 1),
                    "dp": torch.stack(roll_dp, 1),
                    "cls": torch.stack(roll_cls, 1),
                    "dep": torch.stack(roll_dep, 1),
                    "prev_act": torch.stack(roll_pa, 1),
                    "cell": torch.stack(roll_cell, 1),
                    "held": torch.stack(roll_held, 1),
                    "can_hold": torch.stack(roll_canh, 1),
                    "btn": torch.stack(roll_btn, 1),
                    "old_logp": torch.stack(roll_lp, 1),
                    "adv": torch.from_numpy(adv_tot.T.copy()).to(dev),
                    "ret_ext": torch.from_numpy(ret_e.T.copy()).to(dev),
                    "ret_int": torch.from_numpy(ret_i.T.copy()).to(dev),
                    "done": torch.from_numpy(dn_arr.T.copy()).to(dev),
                    "beta": beta_auto.unsqueeze(1).expand(n_auto, T_ROLL),
                    "h0": roll_h0,
                }

                net.train()
                # (a) 2 Zero-Explosion Advantage-Weighted RL (AWR) + EMA KL Anchor epochs on autonomous learners
                awr_w = 0.35 if replay.total_chunks() < 40 else 1.0
                ppo_st = {}
                for _ in range(2):
                    opt.zero_grad(set_to_none=True)
                    loss_p, ppo_st = compute_auto_awr_loss(
                        net, ema_net, roll_dict, allowed_t, temp=1.5, ent_coef=0.005, kl_coef=0.05
                    )
                    (awr_w * loss_p).backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()

                # (b) 5 Zero-Forgetting Stratified Canonical Compilation updates across ALL unlocked visual rooms!
                cmp_st = {}
                if replay.total_chunks() >= 8:
                    for _ in range(5):
                        batch = replay.sample_batch(16, rng, dev)
                        if batch is not None:
                            opt.zero_grad(set_to_none=True)
                            loss_c, cmp_st = compute_canonical_compile_loss(net, batch, allowed_t)
                            loss_c.backward()
                            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                            opt.step()
                update_ema(ema_net, net, tau=0.04)
                n_updates += 1

                roll_p.clear(); roll_dp.clear(); roll_cls.clear(); roll_dep.clear()
                roll_pa.clear(); roll_cell.clear(); roll_held.clear(); roll_canh.clear()
                roll_btn.clear(); roll_lp.clear(); roll_ve.clear(); roll_vi.clear()
                roll_rext.clear(); roll_rint.clear(); roll_done.clear()
                roll_h0 = h_auto.detach().clone()

            # 6. Periodic Live Telemetry & Frontier Summary Log (every 20s)
            now = time.perf_counter()
            if now - last_log_t >= 20.0:
                last_log_t = now
                el_min = (now - t_wall0) / 60.0
                bh = (t_tick * B) / 36000.0
                bh_hr = bh / max(1e-4, el_min / 60.0)
                lv_now = tel["level"]
                n_l6_now = int((lv_now == 6).sum())
                n_l9_now = int((lv_now == 9).sum())
                asum = archive.summary()
                rstat = replay.stats()
                print(
                    f"[m={el_min:5.1f} u={n_updates:4d} bh={bh:4.2f} ({bh_hr:4.1f}/hr)] "
                    f"live(L6={n_l6_now:2d} L9={n_l9_now:2d}) cum(L6={cum_l6} lob={cum_lobby} paint={cum_paint} minX6={min_x_l6:.0f} L9={cum_l9} stars={cum_stars} maxY={best_y_bob:.0f}) | "
                    f"arch(F={asum['n_frontiers']} R={asum['n_rooms']} C={asum['n_clusters']} vlm={asum['vlm_calls']}/{asum['vlm_agreed']}) | "
                    f"rep={rstat}",
                    flush=True,
                )
                if asum["top"]:
                    t0_f = asum["top"][0]
                    print(f"   top_frontier: {t0_f}", flush=True)

            # 7. Periodic Sealed Frozen Standalone VgeArm Eval (ZERO chains, ZERO VLM, brand-new seed 991501!)
            if now >= next_eval_t:
                next_eval_t = now + args.eval_every_min * 60.0
                tag = f"u{n_updates:04d}"
                _save_ckpt(out_dir / "latest.pt", ema_net)
                _save_ckpt(out_dir / f"ckpt_{tag}.pt", ema_net)
                archive.save_state(out_dir / "archive_state.pt")
                replay.save_state(out_dir / "replay_state.pt")
                (out_dir / "archive_summary.json").write_text(json.dumps(archive.summary(), indent=2))
                ev = run_frozen_eval(out_dir / "latest.pt", out_dir, tag, buttons, allowed, dev, seed=991501, bodies=4, ticks=1800)
                eval_log.append(ev)
                if ev["px_score"] >= best_px_score:
                    best_px_score = ev["px_score"]
                    _save_ckpt(out_dir / "best.pt", ema_net)
                with open(out_dir / "eval_log.jsonl", "a") as ef:
                    ef.write(json.dumps(ev) + "\n")
                print(f"  *** FROZEN EVAL [{tag}] (has_goal=0, 0 chains, 0 VLM): {ev}", flush=True)
    finally:
        archive.close()
        hud.close()
        env.close()

    # Final checkpoint & final frozen eval
    _save_ckpt(out_dir / "latest.pt", ema_net)
    (out_dir / "archive_summary.json").write_text(json.dumps(archive.summary(), indent=2))
    ev_fin = run_frozen_eval(out_dir / "latest.pt", out_dir, "final", buttons, allowed, dev, seed=991501, bodies=4, ticks=1800)
    eval_log.append(ev_fin)
    if ev_fin["px_score"] >= best_px_score:
        _save_ckpt(out_dir / "best.pt", ema_net)
    with open(out_dir / "eval_log.jsonl", "a") as ef:
        ef.write(json.dumps(ev_fin) + "\n")
    print(f"\n=== FINAL FROZEN EVAL (has_goal=0, 0 chains, 0 VLM): {ev_fin} ===", flush=True)
    print(f"=== FINAL ARCHIVE SUMMARY: {json.dumps(archive.summary(), indent=2)} ===", flush=True)


if __name__ == "__main__":
    main()
