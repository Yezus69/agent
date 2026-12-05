import argparse
import gc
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

from couch.adapter.fleet import make as make_sm64_fleet
from couch.adapter.sm64 import BUTTONS as SM64_BUTTONS
from couch.brain.triad.agent import TriadArm
from couch.brain.triad.memory import GRID_H, GRID_W, MODES
from couch.brain.triad.system1 import (
    TriadNet,
    apply_goal_dropout,
    build_visual_patch_her_batch,
    calibrate_jacobian,
    compute_triad_sequence_loss,
)
from couch.configs import load as load_cfg

HEAVY_SM64 = (0x08000208, 0x00000447, 0x80000589)
CHUNK_T = 16


class SequenceReplayPool:
    """Leak-proof CPU sequence replay split into Recent + Elite Breakthrough chunks (H1 strict).

    All arrays are explicitly copied on insertion to prevent NumPy view pinning.
    Elite priority uses ONLY pure pixel outcomes (HUD gains, novel scene transitions, returns).
    """

    def __init__(self, cap_recent: int = 256, cap_elite: int = 256):
        self.cap_recent = int(cap_recent)
        self.cap_elite = int(cap_elite)
        self.recent: list[dict[str, np.ndarray]] = []
        self.recent_ptr = 0
        self.elite: list[tuple[float, bool, dict[str, np.ndarray]]] = []  # (score, immortal, chunk)

    def __len__(self) -> int:
        return len(self.recent) + len(self.elite)

    def add(self, chunk: dict[str, np.ndarray], elite_score: float, immortal: bool = False):
        copied = {k: np.asarray(v).copy() for k, v in chunk.items()}
        if len(self.recent) < self.cap_recent:
            self.recent.append(copied)
        else:
            self.recent[self.recent_ptr] = copied
            self.recent_ptr = (self.recent_ptr + 1) % self.cap_recent

        if immortal or elite_score > 0.35:
            if len(self.elite) < self.cap_elite:
                self.elite.append((float(elite_score), bool(immortal), copied))
            else:
                # Replace lowest-scoring non-immortal elite entry
                worst_i = -1
                worst_s = 1e18
                for i, (sc, imm, _) in enumerate(self.elite):
                    if not imm and sc < worst_s:
                        worst_s = sc
                        worst_i = i
                if worst_i >= 0 and (immortal or elite_score > worst_s):
                    self.elite[worst_i] = (float(elite_score), bool(immortal), copied)

    def sample(self, batch_size: int, device: torch.device, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        n_el = min(len(self.elite), batch_size // 2) if self.elite else 0
        n_rc = batch_size - n_el
        picks = []
        if n_el > 0:
            idx = rng.integers(0, len(self.elite), size=n_el)
            picks.extend(self.elite[int(i)][2] for i in idx)
        if n_rc > 0:
            idx = rng.integers(0, len(self.recent), size=n_rc)
            picks.extend(self.recent[int(i)] for i in idx)

        out = {}
        for k in picks[0].keys():
            arr = np.stack([p[k] for p in picks], axis=0)
            out[k] = torch.from_numpy(arr).to(device, non_blocking=True)
        return out


def compute_pixel_reward(
    events: list[str],
    out_info: dict,
    m_scene_np: np.ndarray,
    stage_entered: np.ndarray | None = None,
) -> np.ndarray:
    """100% pure-pixel outcome reward (ZERO VLM scalar phi, ZERO telemetry, H1 & H6 strict)."""
    n = len(events)
    r = np.zeros(n, dtype=np.float32)
    hud = out_info["hud"]
    for b in range(n):
        r[b] += 20.0 * float(hud["obj_pos"][b])
        r[b] += 0.8 * float(hud["prog_pos"][b])
        if stage_entered is not None and bool(stage_entered[b]):
            # One-shot transition reward for entering an active stage/course (zero per-tick farming!)
            r[b] += 4.0
        if bool(hud["dead"][b]):
            r[b] -= 3.0
        if float(hud["hurt"][b]) > 0.0:
            r[b] -= 0.8 * min(float(hud["hurt"][b]), 3.0)

        ev = events[b]
        if ev == "SCENE_CHANGED":
            # Only reward genuinely novel rooms (familiarity < 0.86 kills revolving-door farming!)
            if float(m_scene_np[b, 0]) < 0.86:
                r[b] += 2.5
        elif ev == "REACHED":
            r[b] += 0.5
        elif ev in ("BLOCKED", "SLID_BACK", "DIALOG_LOCKED"):
            r[b] -= 0.5
        elif ev == "HAZARD_HURT":
            r[b] -= 1.5
    return r


def save_eval_sheet(snaps: list[list[Image.Image]], path: Path):
    if not snaps or not snaps[0]:
        return
    cols = max(len(r) for r in snaps)
    rows = len(snaps)
    w, h = snaps[0][0].size
    canvas = Image.new("RGB", (cols * w, rows * h))
    for r, row in enumerate(snaps):
        for c, im in enumerate(row):
            canvas.paste(im, (c * w, r * h))
    canvas.save(path, quality=88)


@torch.no_grad()
def run_frozen_eval(
    net: TriadNet,
    buttons: tuple[str, ...],
    allowed: np.ndarray,
    out_dir: Path,
    tag: str,
    seed: int,
    use_s2: bool = False,
    bodies: int = 4,
    ticks: int = 1200,
    pace_hz: float = 0.0,
    ptr_ent_thr: float = 0.855,
    fam_thr: float = 0.72,
) -> dict:
    """Held-out frozen evaluation (use_s2=False tests pure compiled System-1 weights!)."""
    net.eval()
    arm = TriadArm(
        net=net,
        buttons=buttons,
        allowed=allowed,
        device="cuda:0",
        seed=seed,
        game="sm64",
        use_s2=use_s2,
        enable_thinking=False,
        s2_cadence_ticks=35,
        ptr_ent_thr=ptr_ent_thr,
        fam_thr=fam_thr,
    )
    arm.reset(bodies)
    env = make_sm64_fleet(bodies, out_dir / f"eval_{tag}_sims", seed, shards=min(4, bodies), buttons=buttons, prefix=(15, 25), gpus=(1,))

    l6 = np.zeros(bodies, dtype=bool)
    paint = np.zeros(bodies, dtype=bool)
    l9 = np.zeros(bodies, dtype=bool)
    max_y = np.full(bodies, -1e9, dtype=np.float32)
    water_t = 0
    tot_t = 0
    stars = 0
    coins_px = 0.0
    stars_px = 0.0
    stage_px_t = 0
    water_px_t = 0
    hurt_px = 0.0
    hazard_cnt = 0
    dead_px = 0
    novel_sc = 0
    blocked_cnt = 0
    uniq_banks: list[list[np.ndarray]] = [[] for _ in range(bodies)]
    ptr_ents = []
    f2p = []
    snaps = [[] for _ in range(bodies)]
    snap_every = max(1, ticks // 10)
    t_start = time.perf_counter()

    try:
        frames = env.initial_frames().copy()
        prev_st = np.zeros(bodies, dtype=np.int32)
        for t in range(ticks):
            first = env.dones() | (t == 0)
            tel = env.telem()
            t0 = time.perf_counter()
            pad, info = arm.step_full(frames, first)
            if t >= 2:
                f2p.append((time.perf_counter() - t0) * 1000.0)
            ptr_ents.append(float(np.median(info["ptr_ent"])))

            hud = info["out_info"]["hud"]
            coins_px += float(hud["prog_pos"].sum())
            stars_px += float(hud["obj_pos"].sum())
            m_sc = info["m_scene"].cpu().numpy()
            cls_np = F.normalize(info["cls"].float(), dim=-1).cpu().numpy()
            for b in range(bodies):
                in_w_px = bool(hud["health_vis"][b]) and (not bool(hud["stage_hud"][b]))
                if bool(hud["stage_hud"][b]):
                    stage_px_t += 1
                if in_w_px:
                    water_px_t += 1
                if bool(hud["dead"][b]):
                    dead_px += 1
                hurt_px += float(hud["hurt"][b])
                if info["events"][b] == "HAZARD_HURT":
                    hazard_cnt += 1
                if info["events"][b] == "SCENE_CHANGED" and float(m_sc[b, 0]) < 0.86:
                    novel_sc += 1
                if info["events"][b] == "BLOCKED":
                    blocked_cnt += 1
                # Count unique dry-land visual viewpoints purely from DINOv3 pixels (every 4 ticks)
                if (t % 4 == 0) and (not bool(info["out_info"]["is_fade"][b])) and (not in_w_px):
                    bank = uniq_banks[b]
                    v = cls_np[b]
                    if (not bank) or max(float(np.dot(v, u)) for u in bank) < 0.85:
                        bank.append(v)

                lvi = int(tel["level"][b])
                if lvi == 6:
                    l6[b] = True
                    if float(tel["x"][b]) < -1400 and float(tel["z"][b]) > -600:
                        paint[b] = True
                if lvi == 9:
                    l9[b] = True
                    act_i = int(tel["action"][b])
                    if (act_i & 0x800) == 0 and act_i != 0:
                        max_y[b] = max(float(max_y[b]), float(tel["y"][b]))
                if (int(tel["action"][b]) & 0xC0) == 0xC0:
                    water_t += 1
                tot_t += 1
                st_i = int(tel["stars"][b])
                if st_i > prev_st[b]:
                    stars += st_i - prev_st[b]
                prev_st[b] = st_i

            if (t % snap_every) == 0 or t == ticks - 1:
                for b in range(bodies):
                    im = Image.fromarray(frames[b].copy())
                    dr = ImageDraw.Draw(im)
                    px = int(np.clip(info["xy_act"][b, 0], 0, 1) * 320)
                    py = int(np.clip(info["xy_act"][b, 1], 0, 1) * 240)
                    col = (60, 255, 80) if arm.tracker.active[b] else (255, 220, 60)
                    dr.ellipse([px - 6, py - 6, px + 6, py + 6], outline=col, width=2)
                    dr.rectangle([0, 0, 320, 14], fill=(0, 0, 0))
                    dr.text((3, 1), f"b{b} t{t} L{int(tel['level'][b])} y{int(tel['y'][b])}", fill=(255, 255, 255))
                    snaps[b].append(im)

            frames = env.step(pad).copy()
            if pace_hz > 0.0:
                rem = (t_start + (t + 1) / pace_hz) - time.perf_counter()
                if rem > 0.0:
                    time.sleep(rem)
    finally:
        env.close()
        arm.close()
        arm.eye = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    save_eval_sheet(snaps, out_dir / f"eval_{tag}.jpg")
    # Pure pixel water/novelty-aware promotion score (H1 & H6 strict: zero telemetry!)
    water_px_frac = water_px_t / max(1, tot_t)
    stage_px_frac = stage_px_t / max(1, tot_t)
    uniq_dry_views = sum(len(bk) for bk in uniq_banks)
    px_score = (
        30.0 * stars_px
        + 1.5 * coins_px
        + 8.0 * stage_px_frac * bodies
        + 3.0 * novel_sc
        + 0.10 * uniq_dry_views
        - 2.0 * water_px_frac * bodies
        - 1.5 * hurt_px
        - 0.8 * hazard_cnt
        - 0.05 * blocked_cnt
        - 1.0 * dead_px
    )
    return {
        "tag": tag,
        "use_s2": use_s2,
        "l6": int(l6.sum()),
        "paint": int(paint.sum()),
        "l9": int(l9.sum()),
        "best_y_bob": round(float(max_y.max()), 1) if (max_y > -1e8).any() else None,
        "stars": int(stars),
        "water": round(water_t / max(1, tot_t), 4),
        "water_px": round(water_px_frac, 4),
        "stage_px": round(stage_px_frac, 4),
        "uniq_views": int(uniq_dry_views),
        "novel_sc": int(novel_sc),
        "ptr_ent_p50": round(float(np.median(ptr_ents)), 3) if ptr_ents else 0.0,
        "f2p_p50_ms": round(float(np.median(f2p)), 2) if f2p else 0.0,
        "px_score": round(px_score, 3),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", default=None, help="Optional Day-0 calibrated or resumed checkpoint")
    p.add_argument("--scouts", type=int, default=4, help="System-2 guided scout bodies")
    p.add_argument("--autos", type=int, default=8, help="Autonomous solo System-1 bodies (0 LLM)")
    p.add_argument("--updates", type=int, default=400)
    p.add_argument("--minutes", type=float, default=20.0)
    p.add_argument("--pace-hz", type=float, default=14.0, help="Fleet step cap so S2 lag stays inside 36-tick PatchTracker ring")
    p.add_argument("--batch-chunks", type=int, default=16)
    p.add_argument("--sgd-per-chunk", type=int, default=4)
    p.add_argument("--cap-recent", type=int, default=768)
    p.add_argument("--cap-elite", type=int, default=768)
    p.add_argument("--her-weight", type=float, default=0.35)
    p.add_argument("--goal-drop", type=float, default=0.60)
    p.add_argument("--ptr-ent-thr", type=float, default=0.855)
    p.add_argument("--fam-thr", type=float, default=0.72)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--restart-every", type=int, default=12000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=661001)
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))

    cfg = load_cfg("sm64")
    keep = set(cfg["action_buttons"])
    buttons = tuple(SM64_BUTTONS)
    idx_a = buttons.index("A") if "A" in buttons else -1
    allowed = np.array([b in keep for b in buttons], dtype=bool)
    allowed_t = torch.as_tensor(allowed, device="cuda:0", dtype=torch.bool)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)

    net = TriadNet(n_buttons=len(buttons)).to("cuda:0")
    if a.ckpt is not None:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        miss, unexp = net.load_state_dict(ck["model"], strict=True)
        assert not miss and not unexp
        print(f"[triad] Loaded checkpoint {a.ckpt}", flush=True)

    # Dual arms sharing the EXACT SAME live TriadNet weights:
    # 1) Scout arm (GPU 0 + confidence-gated on-demand GPU 2 Qwen4 System 2)
    # 2) Auto arm  (GPU 0 SOLO, zero LLM — tests compilation & runs pure outcome RL!)
    scout_arm = TriadArm(
        net=net,
        buttons=buttons,
        allowed=allowed,
        device="cuda:0",
        seed=a.seed,
        game="sm64",
        use_s2=(a.scouts > 0),
        enable_thinking=False,
        s2_cadence_ticks=35,
        ptr_ent_thr=a.ptr_ent_thr,
        fam_thr=a.fam_thr,
        explore_noise=0.05,
    )
    auto_arm = TriadArm(
        net=net,
        buttons=buttons,
        allowed=allowed,
        device="cuda:0",
        seed=a.seed + 1000,
        game="sm64",
        use_s2=False,
        ptr_ent_thr=a.ptr_ent_thr,
        fam_thr=a.fam_thr,
        explore_noise=0.14,
    )

    if a.ckpt is None:
        scout_arm.reset(max(1, a.scouts))
        cal_env = make_sm64_fleet(max(1, a.scouts), out / "cal_sims", a.seed + 77, shards=min(4, max(1, a.scouts)), buttons=buttons, prefix=(15, 25), gpus=(1,))
        try:
            cal = calibrate_jacobian(cal_env, scout_arm.eye, net, buttons, steps=160, seed=a.seed)
            scout_arm.sync_calibration()
            auto_arm.sync_calibration()
            print(f"[triad] Phase-0 calibration: {cal}", flush=True)
        finally:
            cal_env.close()

    n_sc, n_au = int(a.scouts), int(a.autos)
    n_tot = n_sc + n_au
    if n_sc > 0:
        scout_arm.reset(n_sc)
    if n_au > 0:
        auto_arm.reset(n_au)

    env = make_sm64_fleet(n_tot, out / "sims", a.seed, shards=min(6, n_tot), buttons=buttons, prefix=(15, 25), gpus=(1,), restart_every=a.restart_every)
    opt = torch.optim.AdamW([p for n, p in net.named_parameters() if n != "J"], lr=a.lr, weight_decay=1e-4)
    pool = SequenceReplayPool(cap_recent=a.cap_recent, cap_elite=a.cap_elite)

    # Per-body rolling trajectory buffers for clean 16-step BPTT chunk construction + outcome back-labeling
    roll: list[list[dict]] = [[] for _ in range(n_tot)]
    prev_stage_hud = np.zeros(n_tot, dtype=bool)
    best_px_score = -1e9
    t_wall0 = time.perf_counter()
    bh_tot = 0.0
    upd = 0
    diag_l6_t = 0
    diag_l9_t = 0
    diag_w_t = 0
    diag_tot_t = 0
    diag_best_y = -1e9
    diag_stars = 0
    prev_lv = np.zeros(n_tot, dtype=np.int32)
    diag_l6_entries = 0
    diag_l9_entries = 0
    last_her_loss = 0.0
    last_her_k = 0
    last_ptr_ent = 0.0

    def save_ckpt(name: str):
        torch.save(
            {
                "model": net.state_dict(),
                "buttons": buttons,
                "ch": net.ch,
                "h_dim": net.h_dim,
                "res_scale": 1.0,
                "upd": upd,
                "bh": round(bh_tot, 4),
            },
            out / name,
        )

    save_ckpt("start.pt")

    try:
        frames = env.initial_frames().copy()
        step_idx = 0
        while upd < a.updates and (time.perf_counter() - t_wall0) < a.minutes * 60.0:
            t_step0 = time.perf_counter()
            first = env.dones() | (step_idx == 0)
            tel = env.telem()
            net.eval()

            pads = []
            infos = []
            h_inits = []
            if n_sc > 0:
                h_inits.append(scout_arm.h.detach().cpu().numpy().copy())
                pad_s, info_s = scout_arm.step_full(frames[:n_sc], first[:n_sc])
                pads.append(pad_s)
                infos.append((0, n_sc, info_s, True))
            if n_au > 0:
                h_inits.append(auto_arm.h.detach().cpu().numpy().copy())
                pad_a, info_a = auto_arm.step_full(frames[n_sc:], first[n_sc:])
                pads.append(pad_a)
                infos.append((n_sc, n_tot, info_a, False))

            pad = np.concatenate(pads, axis=0)
            h_init_all = np.concatenate(h_inits, axis=0)

            # Record pure-pixel transitions (zero telemetry!)
            prev_stage_hud[first] = False
            for lo, hi, inf, is_scout in infos:
                m_sc_np = inf["m_scene"].cpu().numpy()
                st_now = np.asarray(inf["out_info"]["hud"]["stage_hud"], dtype=bool)
                st_ent = st_now & (~prev_stage_hud[lo:hi])
                prev_stage_hud[lo:hi] = st_now
                last_ptr_ent = float(np.median(inf["ptr_ent"]))
                r_vec = compute_pixel_reward(inf["events"], inf["out_info"], m_sc_np, stage_entered=st_ent)
                p_np = inf["p"].cpu().numpy()
                dp_np = inf["dp"].cpu().numpy()
                cls_np = inf["cls"].cpu().numpy()
                dep_np = inf["depth_map"].cpu().numpy()
                mm_np = inf["mem_maps"].half().cpu().numpy()
                ghm_np = inf["goal_hm"].half().cpu().numpy()
                hg_np = inf["has_goal"].cpu().numpy()
                mi_np = inf["mode_idx"].cpu().numpy()
                wait_s2_np = inf["scene_wait_s2"]
                dlg_np = inf["dialog_any"]

                for j in range(hi - lo):
                    b = lo + j
                    ev = inf["events"][j]
                    done_b = bool(inf["out_info"]["hud"]["dead"][j]) or bool(first[b] and step_idx > 0)
                    tx_b, ty_b = float(inf["xy_act"][j, 0]), float(inf["xy_act"][j, 1])
                    ri = int(np.clip(round(ty_b * GRID_H - 0.5), 0, GRID_H - 1))
                    ci = int(np.clip(round(tx_b * GRID_W - 0.5), 0, GRID_W - 1))
                    is_hurt = (ev == "HAZARD_HURT") or (float(inf["out_info"]["hud"]["hurt"][j]) > 0.0) or bool(inf["out_info"]["hud"]["dead"][j])
                    was_esc = bool(inf["escaped"][j])
                    was_wait = bool(wait_s2_np[j])
                    was_dlg = bool(dlg_np[j]) or (float(hg_np[j]) > 0.5 and MODES[int(mi_np[j])] == "CONFIRM")
                    clean_move = (
                        (not bool(inf["out_info"]["is_fade"][j]))
                        and (ev not in ("BLOCKED", "SLID_BACK", "HAZARD_HURT"))
                        and (not is_hurt)
                        and (not was_esc)
                        and (not was_wait)
                        and (not was_dlg)
                    )
                    # Clean active Scout subgoal ticks (including RETREAT/SCAN turns!) compile into ptr_auto (zeroed on failure!)
                    is_guided_nav = bool(is_scout) and (float(hg_np[j]) > 0.5) and (MODES[int(mi_np[j])] != "CONFIRM")
                    base_pw = 0.45 if (is_guided_nav and clean_move) else 0.0
                    # Zero motor imitation weight during forced dialog/escape/scene-wait/hazard overrides
                    m_w = 1.0 if clean_move else 0.0
                    q_w0 = 1.0 if is_hurt else 0.0
                    q_t0 = -2.0 if is_hurt else 0.0

                    rec = {
                        "p": p_np[j],
                        "dp": dp_np[j],
                        "cls": cls_np[j],
                        "depth_map": dep_np[j],
                        "mem_maps": mm_np[j],
                        "m_scene": m_sc_np[j],
                        "goal_hm": ghm_np[j],
                        "has_goal": np.float32(hg_np[j]),
                        "mode_idx": np.int64(mi_np[j]),
                        "h_init": h_init_all[b],
                        "exec_v": inf["exec_v"][j].astype(np.float32),
                        "prior_v": inf["prior_v"][j].astype(np.float32),
                        "exec_btn": inf["exec_btn"][j].astype(np.float32),
                        "rew": np.float32(r_vec[j]),
                        "done": np.bool_(done_b),
                        "tgt_xy": np.array([tx_b, ty_b], dtype=np.float32),
                        "tgt_patch_idx": np.int64(ri * GRID_W + ci),
                        "ptr_weight": np.float32(base_pw),
                        "q_weight": np.float32(q_w0),
                        "q_target": np.float32(q_t0),
                        "motor_weight": np.float32(m_w),
                        "obj_pos": float(inf["out_info"]["hud"]["obj_pos"][j]),
                        "prog_pos": float(inf["out_info"]["hud"]["prog_pos"][j]),
                        "stage_hud": float(st_now[j]),
                        "stage_ent": float(st_ent[j]),
                        "novel_sc": float(ev == "SCENE_CHANGED" and float(m_sc_np[j, 0]) < 0.86),
                        "ev": ev,
                        "is_scout": is_scout,
                    }
                    roll[b].append(rec)

                    # Back-label recent ticks of current subgoal upon factual outcome termination!
                    if bool(st_ent[j]) or is_hurt or ev in ("SCENE_CHANGED", "HUD_GAIN", "REACHED", "BLOCKED", "SLID_BACK", "HAZARD_HURT", "DIALOG_LOCKED"):
                        win_k = min(len(roll[b]), 16)
                        if (bool(st_ent[j]) or ev in ("SCENE_CHANGED", "HUD_GAIN", "REACHED")) and (not is_hurt):
                            is_novel_win = bool(st_ent[j]) or (ev != "SCENE_CHANGED") or (float(m_sc_np[j, 0]) < 0.86)
                            if is_novel_win:
                                pw = 3.5 if (bool(st_ent[j]) or ev in ("SCENE_CHANGED", "HUD_GAIN")) else 1.5
                                qt = 1.8 if (bool(st_ent[j]) or ev in ("SCENE_CHANGED", "HUD_GAIN")) else 0.7
                                for k in range(1, win_k + 1):
                                    roll[b][-k]["ptr_weight"] = max(float(roll[b][-k]["ptr_weight"]), pw)
                                    roll[b][-k]["q_weight"] = 1.0
                                    roll[b][-k]["q_target"] = np.float32(qt)
                        else:
                            # Negative outcome: NEVER distill into ptr_auto; train q_patch DOWN!
                            bad_win = min(len(roll[b]), 16 if is_hurt else 12)
                            qt_bad = -2.0 if is_hurt else -1.5
                            for k in range(1, bad_win + 1):
                                roll[b][-k]["ptr_weight"] = np.float32(0.0)
                                roll[b][-k]["q_weight"] = 1.0
                                roll[b][-k]["q_target"] = np.float32(qt_bad)
                                if is_hurt:
                                    roll[b][-k]["motor_weight"] = np.float32(0.0)

            frames = env.step(pad).copy()
            step_idx += 1
            bh_tot += n_tot / 36000.0

            # Eval-only cumulative diagnostics (NEVER fed to agent or replay!)
            lv_now = tel["level"].astype(np.int32)
            act_now = tel["action"].astype(np.int64)
            diag_l6_t += int((lv_now == 6).sum())
            diag_l9_t += int((lv_now == 9).sum())
            diag_w_t += int(((act_now & 0xC0) == 0xC0).sum())
            diag_tot_t += n_tot
            diag_l6_entries += int(((lv_now == 6) & (prev_lv != 6)).sum())
            diag_l9_entries += int(((lv_now == 9) & (prev_lv != 9)).sum())
            if (lv_now == 9).any():
                m9 = (lv_now == 9) & ((act_now & 0x800) == 0) & (act_now != 0)
                if m9.any():
                    diag_best_y = max(diag_best_y, float(tel["y"][m9].max()))
            diag_stars = max(diag_stars, int(tel["stars"].max()))
            prev_lv = lv_now

            # Flush completed 16-step chunks into ReplayPool (with 16-step lookahead return tail!)
            if step_idx % CHUNK_T == 0 and step_idx >= CHUNK_T * 2:
                for b in range(n_tot):
                    if len(roll[b]) >= CHUNK_T * 2:
                        seg = roll[b][:CHUNK_T]
                        tail = roll[b][CHUNK_T : CHUNK_T * 2]
                        # Compute exact discounted return over chunk + 16-step tail bootstrap
                        g_run = 0.0
                        for tr in reversed(tail):
                            g_run = float(tr["rew"]) + (0.0 if tr["done"] else 0.985 * g_run)
                        rets = np.zeros(CHUNK_T, dtype=np.float32)
                        for k in range(CHUNK_T - 1, -1, -1):
                            g_run = float(seg[k]["rew"]) + (0.0 if seg[k]["done"] else 0.985 * g_run)
                            rets[k] = g_run

                        # Mild autonomous pointer self-imitation on high-return clean chunks
                        chunk_ret = float(rets[0])
                        if chunk_ret > 0.6:
                            for tr in seg:
                                if tr["ev"] not in ("BLOCKED", "SLID_BACK", "HAZARD_HURT") and float(tr["ptr_weight"]) == 0.0:
                                    tr["ptr_weight"] = np.float32(0.4)

                        immortal = any(tr["obj_pos"] > 0.0 for tr in seg)
                        in_st_clean = (sum(tr["stage_hud"] for tr in seg) >= 8.0) and (sum(float(tr["motor_weight"]) for tr in seg) >= 12.0)
                        elite_sc = (
                            chunk_ret
                            + 3.0 * sum(tr["novel_sc"] for tr in seg)
                            + 8.0 * sum(tr["stage_ent"] for tr in seg)
                            + 2.0 * sum(tr["prog_pos"] for tr in seg)
                            + (0.8 if (in_st_clean and chunk_ret >= 0.0) else 0.0)
                        )
                        chunk_dict = {
                            "p": np.stack([tr["p"] for tr in seg], axis=0),
                            "dp": np.stack([tr["dp"] for tr in seg], axis=0),
                            "cls": np.stack([tr["cls"] for tr in seg], axis=0),
                            "depth_map": np.stack([tr["depth_map"] for tr in seg], axis=0),
                            "mem_maps": np.stack([tr["mem_maps"] for tr in seg], axis=0),
                            "m_scene": np.stack([tr["m_scene"] for tr in seg], axis=0),
                            "goal_hm": np.stack([tr["goal_hm"] for tr in seg], axis=0),
                            "has_goal": np.array([tr["has_goal"] for tr in seg], dtype=np.float32),
                            "mode_idx": np.array([tr["mode_idx"] for tr in seg], dtype=np.int64),
                            "h_init": seg[0]["h_init"],
                            "exec_v": np.stack([tr["exec_v"] for tr in seg], axis=0),
                            "prior_v": np.stack([tr["prior_v"] for tr in seg], axis=0),
                            "exec_btn": np.stack([tr["exec_btn"] for tr in seg], axis=0),
                            "ret": rets,
                            "done": np.array([tr["done"] for tr in seg], dtype=bool),
                            "tgt_xy": np.stack([tr["tgt_xy"] for tr in seg], axis=0),
                            "tgt_patch_idx": np.array([tr["tgt_patch_idx"] for tr in seg], dtype=np.int64),
                            "ptr_weight": np.array([tr["ptr_weight"] for tr in seg], dtype=np.float32),
                            "q_weight": np.array([tr["q_weight"] for tr in seg], dtype=np.float32),
                            "q_target": np.array([tr["q_target"] for tr in seg], dtype=np.float32),
                            "motor_weight": np.array([tr["motor_weight"] for tr in seg], dtype=np.float32),
                        }
                        pool.add(chunk_dict, elite_score=elite_sc, immortal=immortal)
                        roll[b] = roll[b][CHUNK_T:]

                # Run 16-step BPTT updates on GPU 0 once replay has enough diversity
                if len(pool.recent) >= max(16, a.batch_chunks):
                    net.train()
                    last_st = {}
                    for _ in range(a.sgd_per_chunk):
                        batch = pool.sample(a.batch_chunks, torch.device("cuda:0"), rng)
                        # 1) Goal-dropout prevents conv1 ghm shortcut & compiles winning Scout paths into solo System 1
                        batch_train = apply_goal_dropout(batch, drop_prob=a.goal_drop, rng=rng)
                        opt.zero_grad(set_to_none=True)
                        loss, last_st = compute_triad_sequence_loss(net, batch_train, allowed_t)
                        # 2) Short-horizon (~1.5s) visual-patch HER sharpens goal-conditioned visuomotor execution
                        if a.her_weight > 0.0:
                            her_b = build_visual_patch_her_batch(batch, net.xy_grid, idx_a=idx_a, max_k=max(4, a.batch_chunks // 2))
                            if her_b is not None:
                                loss_her, st_her = compute_triad_sequence_loss(net, her_b, allowed_t)
                                loss = loss + float(a.her_weight) * loss_her
                                last_her_loss = float(st_her["tot"])
                                last_her_k = int(her_b["has_goal"].shape[0])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                        opt.step()
                        upd += 1

                    if upd % 20 == 0 or upd <= 8:
                        # Eval-only telemetry snapshot for monitoring (NEVER used in learning!)
                        lv = tel["level"]
                        l6_sc = int((lv[:n_sc] == 6).sum())
                        l9_sc = int((lv[:n_sc] == 9).sum())
                        l6_au = int((lv[n_sc:] == 6).sum())
                        l9_au = int((lv[n_sc:] == 9).sum())
                        s2_calls = scout_arm.s2.calls if scout_arm.s2 else 0
                        s2_lat = float(np.mean(scout_arm.s2.latencies[-20:])) if (scout_arm.s2 and scout_arm.s2.latencies) else 0.0
                        s2_tr = dict(scout_arm.s2_triggers) if n_sc > 0 else {}
                        s2_rate = round(100.0 * s2_calls / max(1, s2_tr.get("ticks", 1)), 2) if n_sc > 0 else 0.0
                        log_row = {
                            "u": upd,
                            "min": round((time.perf_counter() - t_wall0) / 60.0, 2),
                            "bh": round(bh_tot, 3),
                            "pool": [len(pool.recent), len(pool.elite)],
                            "s2_calls": s2_calls,
                            "s2_rate_100t": s2_rate,
                            "s2_lat": round(s2_lat, 2),
                            "s2_trig": {k: v for k, v in s2_tr.items() if k != "ticks"},
                            "ptr_ent": round(last_ptr_ent, 3),
                            "her_k": last_her_k,
                            "her_l": round(last_her_loss, 4),
                            "live_sc_L6_L9": [l6_sc, l9_sc],
                            "live_au_L6_L9": [l6_au, l9_au],
                            "cum_L6_L9": [diag_l6_entries, diag_l9_entries],
                            "best_y_bob": round(diag_best_y, 1) if diag_best_y > -1e8 else None,
                            "water": round(diag_w_t / max(1, diag_tot_t), 4),
                            "stars": diag_stars,
                            "loss": {k: round(v, 4) for k, v in last_st.items()},
                        }
                        print(f"[u{upd:04d}] {json.dumps(log_row)}", flush=True)
                        with open(out / "train_log.jsonl", "a", encoding="utf-8") as fp:
                            fp.write(json.dumps(log_row) + "\n")

                    if upd % a.eval_every == 0:
                        save_ckpt(f"ckpt_u{upd:04d}.pt")
                        save_ckpt("latest.pt")
                        ev_solo = run_frozen_eval(
                            net,
                            buttons,
                            allowed,
                            out,
                            f"u{upd:04d}_solo",
                            seed=a.seed + 50000,
                            use_s2=False,
                            bodies=4,
                            ticks=1200,
                            ptr_ent_thr=a.ptr_ent_thr,
                            fam_thr=a.fam_thr,
                        )
                        print(f"[EVAL SOLO u{upd:04d}] {json.dumps(ev_solo)}", flush=True)
                        with open(out / "eval_log.jsonl", "a", encoding="utf-8") as fp:
                            fp.write(json.dumps({"u": upd, **ev_solo}) + "\n")
                        if ev_solo["px_score"] >= best_px_score:
                            best_px_score = ev_solo["px_score"]
                            save_ckpt("best.pt")

            if a.pace_hz > 0.0:
                rem = (1.0 / a.pace_hz) - (time.perf_counter() - t_step0)
                if rem > 0.0:
                    time.sleep(rem)
    finally:
        save_ckpt("latest.pt")
        env.close()
        scout_arm.close()
        auto_arm.close()
        print(f"[triad] Finished at u={upd}, bh={bh_tot:.3f}, best_px={best_px_score:.2f}", flush=True)


if __name__ == "__main__":
    main()
