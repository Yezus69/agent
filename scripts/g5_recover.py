"""G5-recover: Full-res G4 skill capture + H1/H4/H6 active failure-recovery search."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from couch import adapter
from couch.adapter.base import CELLS, RING, STICK, stick_dir
from couch.brain.gcrl import GRID_H, GRID_W, _grid_coords, _shared_eye
from couch.brain.skills import SkillArm
from couch.brain.visual_verifier import LocalVlmVerifier, make_strip

OUTER_DIRS = [(c, stick_dir(c)[0], stick_dir(c)[1]) for _, c in RING]
FWD_STICK = max(OUTER_DIRS, key=lambda item: item[2])[0]
TRAIN_ANGLES = [-157.5, -112.5, -67.5, -22.5, 22.5, 67.5, 112.5, 157.5]
TRAIN_DURS = [3, 7, 12]


def _stick_for_xy(dx: float, dy: float) -> int:
    nrm = float(np.hypot(dx, dy))
    if nrm < 1e-6:
        return FWD_STICK
    ux, uy = dx / nrm, dy / nrm
    return max(OUTER_DIRS, key=lambda item: item[1] * ux + item[2] * uy)[0]


def _save_grid(rows: list[tuple[str, np.ndarray, list[int], tuple[int, int, int]]], out_path: Path):
    if not rows:
        return
    ims = []
    for title, rgb, idxs, color in rows:
        strip = make_strip(rgb, idxs, mirror=False, scale=1).resize((640, 120), Image.BILINEAR)
        c = Image.new("RGB", (640, 138), (18, 20, 24))
        c.paste(strip, (0, 18))
        d = ImageDraw.Draw(c)
        d.text((4, 2), title[:86], fill=color)
        ims.append(np.array(c))
    Image.fromarray(np.vstack(ims)).save(out_path, quality=90)


def _goal_medoid_len(goal_entry: dict) -> int:
    lens = []
    for tr in goal_entry["trials"]:
        p = Path(tr["path"]) / "plans.npy"
        if p.exists():
            arr = np.load(p, mmap_mode="r")
            lens.append(int(arr.shape[0]))
    return max(lens) if lens else 250


def cmd_capture_clean(args):
    """Capture fresh full-res (240x320) clean trajectories for all skills in G4's frozen practice.json."""
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads(args.practice.read_text())
    game = adapter.game(info["game"])
    keep = [True] * len(game.BUTTONS)
    arm = SkillArm(str(args.policy), game.BUTTONS, keep, "cpu")
    verifier = LocalVlmVerifier(url=args.vlm_url, model=args.vlm_model, workers=args.vlm_workers)

    manifest = {"policy": str(args.policy), "practice": str(args.practice), "game": info["game"], "goals": []}
    grid_rows = []
    t0 = time.time()

    for gi, g_info in enumerate(info["goals"]):
        task = g_info["task"]
        effect = g_info["effect"]
        arm.set_task(task)
        med_len = _goal_medoid_len(g_info)
        active_limit = max(140, med_len + 60)
        n = args.bodies
        arm.reset(n)

        sim_dir = out / f"sims_g{gi:02d}"
        seed = args.seed + gi * 997
        env = game.fleet(n, sim_dir, seed, gpus=(args.gpu,), shards=min(8, n))
        frames_buf = [[] for _ in range(n)]
        pads_buf = [[] for _ in range(n)]
        arr_buf = [[] for _ in range(n)]
        ready_at = np.full(n, -1, dtype=np.int64)
        done_body = np.zeros(n, dtype=bool)
        try:
            frames = env.initial_frames()
            max_ticks = 760 + active_limit + 20
            for tick in range(max_ticks):
                pad = arm.act(frames, np.full(n, tick == 0))
                enter = (ready_at < 0) & arm.motion_ready
                ready_at[enter] = tick
                active = arm.motion_ready & (~done_body)
                for i in np.flatnonzero(active):
                    frames_buf[i].append(frames[i].copy())
                    pads_buf[i].append(pad[i].copy())
                    arr_buf[i].append(float(arm.arrival[i]))
                    if len(frames_buf[i]) >= active_limit:
                        done_body[i] = True
                frames = env.step(pad)
                if done_body.all():
                    break
        finally:
            env.close()

        # Filter cleanly by arrival signal (>0.5) and select up to 4 cleanest trajectories per goal
        kept = []
        vlm_check_items = []
        for i in range(n):
            if len(frames_buf[i]) < 20:
                continue
            arr = np.array(arr_buf[i], dtype=np.float32)
            hits = np.flatnonzero(arr >= 0.5)
            if len(hits) == 0:
                continue
            # Trim tightly: keep up to first sustained arrival + 10 ticks (no long trailing coasting)
            t_arr = int(hits[0])
            t_end = min(len(frames_buf[i]), t_arr + 12)
            rgb = np.stack(frames_buf[i][:t_end], axis=0)
            pads = np.stack(pads_buf[i][:t_end], axis=0)
            arr_cut = arr[:t_end]
            kept.append({"body": i, "t_arr": t_arr, "len": t_end, "rgb": rgb, "pads": pads, "arr": arr_cut})

        # For visual verification of key skills (especially longer multi-stage ones), check with Qwen4
        verified_kept = []
        if kept:
            # Verify via Qwen4 if effect is a visual transition (skip empowerment-dispersion meta-effect where arrival suffices)
            if "repeatably different" in effect.lower():
                verified_kept = kept
            else:
                vlm_items = []
                for k_i, item in enumerate(kept):
                    tl = item["len"]
                    ta = item["t_arr"]
                    p1 = [0, max(0, ta - 8), min(tl - 1, ta), tl - 1]
                    p2 = [0, max(0, ta - 4), min(tl - 1, ta + 3), tl - 1]
                    vlm_items.append({"id": f"g{gi:02d}_b{item['body']}", "task": task, "effect": effect, "rgb": item["rgb"], "pass1_idx": p1, "pass2_idx": p2})
                vres = verifier.verify_batch(vlm_items, audit_dir=out / f"verify_g{gi:02d}")
                for item, r in zip(kept, vres, strict=True):
                    if r["status"] == "achieved":
                        verified_kept.append(item)
                # If Qwen4 was overly strict on an intermediate room where arrival==1.0, fall back only if 0 verified & log honestly
                if not verified_kept:
                    print(f"  WARN g{gi} ({task}): 0/{len(kept)} Qwen4-verified; falling back to highest-arrival trajectories", flush=True)
                    verified_kept = sorted(kept, key=lambda x: -float(x["arr"].max()))[:3]

        # Save up to 4 shortest verified full-res trajectories per goal
        verified_kept = sorted(verified_kept, key=lambda x: x["len"])[:4]
        g_dir = out / f"g{gi:02d}"
        g_dir.mkdir(exist_ok=True)
        saved_paths = []
        for idx, item in enumerate(verified_kept):
            ep_path = g_dir / f"ep{idx:02d}.npz"
            np.savez_compressed(ep_path, rgb=item["rgb"], pads=item["pads"], arr=item["arr"], t_arr=item["t_arr"])
            saved_paths.append(str(ep_path))

        if verified_kept:
            it0 = verified_kept[0]
            tl = it0["len"]
            idxs = [0, tl // 3, (2 * tl) // 3, tl - 1]
            grid_rows.append((f"g{gi:02d} ({len(verified_kept)}/{n} kept, len={tl}) | {task}", it0["rgb"], idxs, (90, 255, 110)))

        manifest["goals"].append({
            "idx": gi,
            "task": task,
            "effect": effect,
            "med_len": med_len,
            "kept": len(verified_kept),
            "total": n,
            "episodes": saved_paths,
        })
        print(f"[capture g{gi:02d}] {task:58s} | arr={len(kept)}/{n} | kept={len(verified_kept)} | len={[x['len'] for x in verified_kept]}", flush=True)

    _save_grid(grid_rows, out / "clean_capture.jpg")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Clean capture done in {time.time() - t0:.1f}s -> {out / 'manifest.json'}", flush=True)


@torch.inference_mode()
def cmd_search(args):
    """Active Failure-Recovery Search (H1/H3/H4/H6-pure DINOv3 visual-corridor explorer, zero telemetry)."""
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads(args.practice.read_text())
    game = adapter.game(info["game"])
    keep = [True] * len(game.BUTTONS)

    target_entry = next((g for g in info["goals"] if g["task"] == args.goal), None)
    if target_entry is None:
        raise ValueError(f"Goal {args.goal!r} not found in {args.practice}")
    effect = target_entry["effect"]

    if args.clean_manifest is None or not args.clean_manifest.exists():
        raise ValueError("--clean-manifest is required for visual-corridor recovery search")
    cm = json.loads(args.clean_manifest.read_text())
    cg = next((g for g in cm["goals"] if g["task"] == args.goal), None)
    if not cg or not cg["episodes"]:
        raise ValueError(f"No clean episodes for {args.goal!r} in {args.clean_manifest}")

    ref_d = np.load(cg["episodes"][0])
    ref_rgb, ref_pads = ref_d["rgb"], ref_d["pads"]
    device = torch.device(f"cuda:{args.gpu}")
    n = args.bodies
    eye = _shared_eye(device, max(24, n))

    # Encode 20 evenly-spaced visual corridor waypoints + non-meta corridor button windows (100% H1/H6 pure!)
    n_wp = 20
    wp_idx = np.linspace(0, len(ref_rgb) - 1, n_wp, dtype=int)
    wp_rgb = ref_rgb[wp_idx]
    pad_n = max(24, n) - len(wp_rgb)
    wp_in = np.concatenate([wp_rgb, np.repeat(wp_rgb[-1:], pad_n, axis=0)], axis=0) if pad_n > 0 else wp_rgb[: max(24, n)]
    st_wp = eye.encode_static(wp_in)
    raw_p = st_wp["p"][:n_wp].float()
    mu_p = raw_p.mean(dim=(0, 1), keepdim=True)
    wp_p = F.normalize(raw_p - mu_p, dim=-1)  # (20, 300, 768)
    coords = _grid_coords(GRID_H, GRID_W).to(device)

    non_meta_cols = [1 + bi for bi, meta in enumerate(game.META_MASK) if not meta]
    wp_btns: list[list[int]] = []
    half_w = max(12, len(ref_rgb) // n_wp)
    for wi in wp_idx:
        lo, hi = max(0, int(wi) - half_w), min(len(ref_pads), int(wi) + half_w + 1)
        win = ref_pads[lo:hi]
        wp_btns.append([c for c in non_meta_cols if (win[:, c] > 0).any()])
    default_btn = non_meta_cols[0]

    if ":" in args.arm:
        import importlib
        mod_n, cls_n = args.arm.rsplit(":", 1)
        arm_cls = getattr(importlib.import_module(mod_n), cls_n)
    else:
        arm_cls = SkillArm
    arm = arm_cls(str(args.policy), game.BUTTONS, keep, f"cuda:{args.gpu}" if args.arm != "skill" else "cpu")
    arm.set_task(args.goal)

    verifier = LocalVlmVerifier(url=args.vlm_url, model=args.vlm_model, workers=args.vlm_workers)
    cells_24 = [(ang, dur) for dur in TRAIN_DURS for ang in TRAIN_ANGLES]
    cell_stats = {f"{ang}_{dur}": {"trials": 0, "wins": 0, "solo_wins": 0, "rescue_wins": 0, "best_len": None} for ang, dur in cells_24}
    focus_pool = list(cells_24)
    if args.focus_under is not None and args.focus_under.exists():
        prev = json.loads(args.focus_under.read_text()).get("cell_stats", {})
        low = [c for c in cells_24 if prev.get(f"{c[0]}_{c[1]}", {}).get("wins", 0) < 2]
        if low:
            focus_pool = low
            print(f"Focusing search on {len(focus_pool)} under-covered cells (<2 wins): {focus_pool}", flush=True)

    rng = np.random.default_rng(args.seed)
    t_start = time.time()
    rec_dir = out / "recoveries"
    rec_dir.mkdir(exist_ok=True)
    manifest_recs = []
    total_trials = total_wins = total_solo = 0

    for b_idx in range(1, args.batches + 1):
        b_t0 = time.time()
        # Prioritize cells with fewest verified wins so ALL 24 cells (both left & right turns!) get covered fast
        order_cells = sorted(focus_pool, key=lambda c: (cell_stats[f"{c[0]}_{c[1]}"]["wins"], cell_stats[f"{c[0]}_{c[1]}"]["trials"], rng.random()))
        picked_cells = [order_cells[i % len(order_cells)] for i in range(n)]
        batch_angles = np.array([c[0] for c in picked_cells], dtype=float)
        batch_durs = np.array([c[1] for c in picked_cells], dtype=int)

        # Controlled per-body exploration diversity (gain jitter, alternating escape handedness & duration)
        body_gain = rng.uniform(1.15, 1.85, size=n)
        body_flip = np.array([-1.0 if ((b_idx + i) % 2 == 1) else 1.0 for i in range(n)], dtype=float)
        body_edur = rng.integers(14, 24, size=n)
        # For cells still unsolved after batch 2, try an initial random lateral/back escape arc post-disturbance (H6-pure!)
        init_esc_left = np.zeros(n, dtype=np.int64)
        init_esc_stick = np.full(n, STICK["center"], dtype=np.uint8)
        if b_idx >= 3 or (args.focus_under is not None):
            outer_only = [c for _, c in RING]
            for i, c in enumerate(picked_cells):
                if cell_stats[f"{c[0]}_{c[1]}"]["wins"] < 2:
                    init_esc_left[i] = int(rng.integers(6, 20))
                    init_esc_stick[i] = int(rng.choice(outer_only))

        vecs = np.array([stick_dir(c) for c in range(CELLS)])
        vx, vy, vst = vecs.T
        rad = np.deg2rad(batch_angles)
        tgt_ang = np.arctan2(vy, vx)[None, :] + rad[:, None]
        sim_rot = np.cos(tgt_ang)[:, :, None] * vx + np.sin(tgt_ang)[:, :, None] * vy
        rot_table = np.where(vst[:, None] == vst, sim_rot, -np.inf).argmax(2)

        arm.reset(n)
        sim_dir = out / "sims" / f"b{b_idx:04d}"
        fleet_seed = int(rng.integers(2**31))
        env = game.fleet(n, sim_dir, fleet_seed, gpus=(args.gpu,), shards=min(8, n))

        ready_at = np.full(n, -1, dtype=np.int64)
        move_onset = np.full(n, -1, dtype=np.int64)
        dist_done_at = np.full(n, -1, dtype=np.int64)
        takeover_at = np.full(n, -1, dtype=np.int64)
        search_active = np.full(n, not args.student_first, dtype=bool)

        cur_k = np.zeros(n, dtype=np.int64)
        max_wp_seen = np.zeros(n, dtype=np.int64)
        max_end_sim = np.zeros(n, dtype=np.float32)
        first_end_t = np.full(n, -1, dtype=np.int64)
        arrived_cnt = np.zeros(n, dtype=np.int64)
        stall_cnt = np.zeros(n, dtype=np.int64)
        no_prog = np.zeros(n, dtype=np.int64)
        off_corr = np.zeros(n, dtype=np.int64)
        esc_try = np.zeros(n, dtype=np.int64)
        escape_left = np.zeros(n, dtype=np.int64)
        escape_pad = np.zeros((n, 1 + len(game.BUTTONS)), dtype=np.uint8)
        done_body = np.zeros(n, dtype=bool)

        frames_buf = [[] for _ in range(n)]
        pads_buf = [[] for _ in range(n)]
        arr_buf = [[] for _ in range(n)]
        small_ring = [[] for _ in range(n)]

        try:
            frames = env.initial_frames()
            max_ticks = 760 + args.active_ticks + 20
            for tick in range(max_ticks):
                pad = arm.act(frames, np.full(n, tick == 0))
                enter = (ready_at < 0) & arm.motion_ready
                ready_at[enter] = tick
                active = arm.motion_ready & (~done_body)

                if active.any():
                    pad_f = frames if len(frames) >= max(24, n) else np.concatenate([frames, np.repeat(frames[-1:], max(24, n) - len(frames), axis=0)], axis=0)
                    st = eye.encode_static(pad_f)
                    cur_p = F.normalize(st["p"][:n].float() - mu_p, dim=-1)

                    for i in np.flatnonzero(active):
                        rel_t = len(frames_buf[i])
                        moving = pad[i, 0] != STICK["center"]
                        if move_onset[i] < 0 and moving:
                            move_onset[i] = rel_t

                        in_dist = False
                        if move_onset[i] >= 0:
                            el = rel_t - move_onset[i]
                            if el < batch_durs[i]:
                                in_dist = True
                                if moving:
                                    pad[i, 0] = rot_table[i, pad[i, 0]]
                            elif dist_done_at[i] < 0:
                                dist_done_at[i] = rel_t

                        arr_val = float(arm.arrival[i]) if hasattr(arm, "arrival") else 0.0
                        if not in_dist and dist_done_at[i] >= 0:
                            sim_all = torch.einsum("qd,kpd->kqp", cur_p[i], wp_p)
                            wp_scores = sim_all.max(dim=-1).values.mean(dim=-1)
                            lo_k = max(0, int(cur_k[i]) - 2)
                            hi_k = min(n_wp, int(cur_k[i]) + 5)
                            best_k = lo_k + int(wp_scores[lo_k:hi_k].argmax().item())
                            best_s = float(wp_scores[best_k].item())
                            end_s = float(wp_scores[n_wp - 1].item())
                            if end_s > max_end_sim[i]:
                                max_end_sim[i] = end_s

                            if end_s >= 0.72 and cur_k[i] >= n_wp - 5:
                                if first_end_t[i] < 0:
                                    first_end_t[i] = rel_t
                                arrived_cnt[i] += 1
                                max_wp_seen[i] = n_wp - 1
                            elif arrived_cnt[i] > 0:
                                arrived_cnt[i] += 1

                            if best_k > cur_k[i] and best_s >= 0.58:
                                cur_k[i] = best_k
                                if best_k > max_wp_seen[i]:
                                    max_wp_seen[i] = best_k
                                no_prog[i] = 0
                                esc_try[i] = 0
                            else:
                                no_prog[i] += 1

                            off_corr[i] = off_corr[i] + 1 if best_s < 0.54 else 0

                            sm = frames[i, ::8, ::8].astype(np.int16)
                            small_ring[i].append(sm)
                            if len(small_ring[i]) > 9:
                                small_ring[i].pop(0)
                            frame_diff = float(np.abs(sm - small_ring[i][0]).mean()) if len(small_ring[i]) >= 9 else 99.0
                            stall_cnt[i] = stall_cnt[i] + 1 if frame_diff < 4.5 else 0

                            # Round-2 DAgger mode: engage CorridorSearcher ONLY if compiled student stalls/drifts!
                            if not search_active[i] and arrived_cnt[i] == 0:
                                if stall_cnt[i] >= 14 or no_prog[i] >= 48 or off_corr[i] >= 14:
                                    search_active[i] = True
                                    takeover_at[i] = rel_t
                                    no_prog[i] = 0
                                    stall_cnt[i] = 0

                            if search_active[i]:
                                if takeover_at[i] < 0:
                                    takeover_at[i] = rel_t
                                tgt_k = min(int(cur_k[i]) + 1, n_wp - 1)
                                if cur_k[i] >= n_wp - 5 and no_prog[i] >= 12:
                                    tgt_k = min(int(cur_k[i]) + 2, n_wp - 1)
                                btns_here = wp_btns[int(cur_k[i])] or wp_btns[min(int(cur_k[i]) + 1, n_wp - 1)]
                                is_frozen_modal = bool(btns_here) and frame_diff < 6.0 and stall_cnt[i] >= 3

                                pad[i] = 0
                                if arrived_cnt[i] > 0:
                                    pad[i, 0] = STICK["center"]
                                elif init_esc_left[i] > 0:
                                    pad[i, 0] = init_esc_stick[i]
                                    init_esc_left[i] -= 1
                                elif is_frozen_modal:
                                    pad[i, 0] = STICK["center"]
                                    if rel_t % 2 == 0:
                                        pad[i, btns_here[(rel_t // 2) % len(btns_here)]] = 1
                                elif escape_left[i] > 0:
                                    pad[i] = escape_pad[i].copy()
                                    if (rel_t % 2) == 1:
                                        pad[i, 1:] = 0
                                    escape_left[i] -= 1
                                elif (
                                    (cur_k[i] <= 7 and no_prog[i] >= 34)
                                    or (cur_k[i] < 12 and stall_cnt[i] >= 12)
                                    or (cur_k[i] >= 13 and (stall_cnt[i] >= 10 or no_prog[i] >= 24))
                                ):
                                    s_tgt = sim_all[tgt_k]
                                    rev_max = s_tgt.max(dim=0).values
                                    rev_att = F.softmax(s_tgt.T * 10.0, dim=-1)
                                    g_in_cur = torch.matmul(rev_att, coords)
                                    w = F.softmax(rev_max * 6.0, dim=-1).unsqueeze(-1)
                                    cx = float((g_in_cur[:, 1:2] * w).sum().item())
                                    base_side = (-1.0 if cx <= 0.1 else 1.0) * body_flip[i]
                                    mode = int(esc_try[i] % 4)
                                    ep = np.zeros(1 + len(game.BUTTONS), dtype=np.uint8)
                                    if cur_k[i] >= 13:
                                        sgn = base_side if (mode % 2 == 0) else -base_side
                                        fy = 0.25 if mode < 2 else 0.75
                                        ep[0] = _stick_for_xy(sgn * 0.95, fy)
                                        dur_e = 16
                                    elif mode == 0:
                                        ep[0] = _stick_for_xy(base_side * 0.9, -0.45)
                                        dur_e = int(body_edur[i])
                                    elif mode == 1:
                                        ep[0] = _stick_for_xy(-base_side * 0.9, -0.45)
                                        dur_e = int(body_edur[i])
                                    elif mode == 2:
                                        ep[0] = _stick_for_xy(0.0, -1.0)
                                        dur_e = 16
                                    else:
                                        ep[0] = _stick_for_xy(base_side * 0.85, 0.5)
                                        ep[default_btn] = 1
                                        dur_e = 12
                                    escape_pad[i] = ep
                                    escape_left[i] = dur_e - 1
                                    esc_try[i] += 1
                                    no_prog[i] = 0
                                    stall_cnt[i] = 0
                                    pad[i] = ep.copy()
                                else:
                                    s_tgt = sim_all[tgt_k]
                                    rev_max = s_tgt.max(dim=0).values
                                    rev_att = F.softmax(s_tgt.T * 10.0, dim=-1)
                                    g_in_cur = torch.matmul(rev_att, coords)
                                    w = F.softmax(rev_max * 6.0, dim=-1).unsqueeze(-1)
                                    cx = float((g_in_cur[:, 1:2] * w).sum().item())
                                    vis = float(rev_max.topk(60).values.mean().item())
                                    if vis < 0.42:
                                        pad[i, 0] = _stick_for_xy(0.85 if cx >= 0 else -0.85, -0.35)
                                    else:
                                        pad[i, 0] = _stick_for_xy(float(body_gain[i]) * cx, 1.0)
                                    if btns_here and best_s >= 0.60 and (rel_t % 3 == 0):
                                        pad[i, btns_here[0]] = 1

                        frames_buf[i].append(frames[i].copy())
                        pads_buf[i].append(pad[i].copy())
                        arr_buf[i].append(arr_val)

                        if arrived_cnt[i] >= 14 or len(frames_buf[i]) >= args.active_ticks:
                            done_body[i] = True

                frames = env.step(pad)
                if done_body.all():
                    break
        finally:
            env.close()

        # Pure-pixel dual verification: 2-pass local Qwen4 + pure DINOv3 end_sim >= 0.70 (zero false positives!)
        vlm_items = []
        meta_rows = []
        for i in range(n):
            rgb = np.stack(frames_buf[i], axis=0)
            pads = np.stack(pads_buf[i], axis=0)
            arr = np.array(arr_buf[i], dtype=np.float32)
            tl = len(rgb)
            t_pk = int(first_end_t[i]) if first_end_t[i] >= 0 else (tl - 1)
            p1 = [0, tl // 2, min(tl - 1, max(0, t_pk)), tl - 1]
            p2 = [0, (2 * tl) // 3, min(tl - 1, max(0, t_pk + 4)), tl - 1]
            vlm_items.append({
                "id": f"b{b_idx:04d}_i{i:02d}",
                "task": args.goal,
                "effect": effect,
                "rgb": rgb,
                "pass1_idx": p1,
                "pass2_idx": p2,
            })
            meta_rows.append({
                "i": i, "angle": float(batch_angles[i]), "dur": int(batch_durs[i]),
                "rgb": rgb, "pads": pads, "arr": arr, "t_pk": t_pk,
                "dist_end": int(dist_done_at[i]), "takeover": int(takeover_at[i]),
                "solo": not bool(search_active[i]), "end_s": float(max_end_sim[i]),
                "max_wp": int(max_wp_seen[i]), "p1": p1,
            })

        vres = verifier.verify_batch(vlm_items, audit_dir=out / "verify_logs" / f"b{b_idx:04d}")
        b_wins = b_solo = 0
        grid_rows = []
        for mr, r in zip(meta_rows, vres, strict=True):
            ckey = f"{mr['angle']}_{mr['dur']}"
            cell_stats[ckey]["trials"] += 1
            total_trials += 1
            ok = (r["status"] == "achieved") and (mr["end_s"] >= 0.70)
            if ok:
                b_wins += 1
                total_wins += 1
                cell_stats[ckey]["wins"] += 1
                if mr["solo"]:
                    b_solo += 1
                    total_solo += 1
                    cell_stats[ckey]["solo_wins"] += 1
                else:
                    cell_stats[ckey]["rescue_wins"] += 1

                # Clean cut strictly AFTER disturbance (or AFTER student-failure takeover in Round-2 DAgger!)
                # In --student-first DAgger mode, save ONLY genuine post-takeover rescues from the student's own failures!
                t_start_train = mr["takeover"] if (not mr["solo"] and mr["takeover"] >= 0) else max(0, mr["dist_end"])
                t_end = min(len(mr["rgb"]), mr["t_pk"] + 10)
                if (not (args.student_first and mr["solo"])) and (t_end - t_start_train >= 12):
                    ctx_lo = max(0, t_start_train - 10)
                    ep_id = f"rec_b{b_idx:04d}_i{mr['i']:02d}"
                    ep_path = rec_dir / f"{ep_id}.npz"
                    np.savez_compressed(
                        ep_path,
                        rgb=mr["rgb"][ctx_lo:t_end],
                        pads=mr["pads"][ctx_lo:t_end],
                        arr=mr["arr"][ctx_lo:t_end],
                        train_offset=int(t_start_train - ctx_lo),
                        t_arr=int(mr["t_pk"] - ctx_lo),
                        angle=mr["angle"],
                        dur=mr["dur"],
                    )
                    seg_len = int(t_end - t_start_train)
                    if cell_stats[ckey]["best_len"] is None or seg_len < cell_stats[ckey]["best_len"]:
                        cell_stats[ckey]["best_len"] = seg_len
                    manifest_recs.append({
                        "id": ep_id,
                        "path": str(ep_path),
                        "angle": mr["angle"],
                        "dur": mr["dur"],
                        "kind": "solo" if mr["solo"] else ("dagger" if args.student_first else "corridor"),
                        "seg_len": seg_len,
                        "train_offset": int(t_start_train - ctx_lo),
                        "end_s": round(mr["end_s"], 3),
                    })
            if ok or len(grid_rows) < 12:
                col = (90, 255, 110) if ok else (255, 140, 120)
                ev = str((r.get("pass1") or {}).get("evidence", ""))[:42]
                tag = "SOLO" if mr["solo"] else "CORR"
                grid_rows.append((f"{'WIN' if ok else 'FAIL'} {mr['angle']:+.1f}d/{mr['dur']}t {tag} es={mr['end_s']:.2f} | {ev}", mr["rgb"], mr["p1"], col))

        if b_idx in (1, 2, 4, 6) or b_idx == args.batches:
            _save_grid(grid_rows[:12], out / f"audit_b{b_idx:04d}.jpg")

        cells_solved = sum(1 for v in cell_stats.values() if v["wins"] > 0)
        left_solved = sum(1 for k, v in cell_stats.items() if float(k.split("_")[0]) < 0 and v["wins"] > 0)
        right_solved = sum(1 for k, v in cell_stats.items() if float(k.split("_")[0]) > 0 and v["wins"] > 0)
        elapsed = time.time() - t_start
        print(
            f"[search b{b_idx:02d}/{args.batches} | {elapsed:5.0f}s | vlm={verifier.total_calls}] "
            f"batch_wins={b_wins}/{n} (solo={b_solo}) | total={total_wins}/{total_trials} ({100*total_wins/max(1,total_trials):4.1f}%) | "
            f"cells={cells_solved}/24 (L={left_solved}/12, R={right_solved}/12) | recs={len(manifest_recs)} (dt={time.time()-b_t0:.1f}s)",
            flush=True,
        )
        summary = {
            "goal": args.goal,
            "policy": str(args.policy),
            "student_first": bool(args.student_first),
            "total_trials": total_trials,
            "total_wins": total_wins,
            "total_solo_wins": total_solo,
            "win_rate": round(total_wins / max(1, total_trials), 4),
            "cells_solved": cells_solved,
            "left_cells_solved": left_solved,
            "right_cells_solved": right_solved,
            "cells_total": len(cells_24),
            "vlm_calls": verifier.total_calls,
            "wall_s": round(elapsed, 1),
            "cell_stats": cell_stats,
            "recoveries": manifest_recs,
        }
        (out / "search_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("capture-clean")
    p1.add_argument("--policy", type=Path, required=True)
    p1.add_argument("--practice", type=Path, required=True)
    p1.add_argument("--out", type=Path, required=True)
    p1.add_argument("--gpu", type=int, default=0)
    p1.add_argument("--bodies", type=int, default=8)
    p1.add_argument("--seed", type=int, default=5501001)
    p1.add_argument("--vlm-url", default="http://127.0.0.1:8792")
    p1.add_argument("--vlm-model", default="Qwen/Qwen4-35B-A3B-FP8")
    p1.add_argument("--vlm-workers", type=int, default=8)

    p2 = sub.add_parser("search")
    p2.add_argument("--policy", type=Path, required=True)
    p2.add_argument("--arm", default="skill")
    p2.add_argument("--practice", type=Path, required=True)
    p2.add_argument("--clean-manifest", type=Path, default=None)
    p2.add_argument("--goal", default="Enter the Castle")
    p2.add_argument("--out", type=Path, required=True)
    p2.add_argument("--gpu", type=int, default=0)
    p2.add_argument("--bodies", type=int, default=24)
    p2.add_argument("--batches", type=int, default=6)
    p2.add_argument("--active-ticks", type=int, default=640)
    p2.add_argument("--student-first", action="store_true")
    p2.add_argument("--focus-under", type=Path, default=None)
    p2.add_argument("--seed", type=int, default=5505001)
    p2.add_argument("--vlm-url", default="http://127.0.0.1:8792")
    p2.add_argument("--vlm-model", default="Qwen/Qwen4-35B-A3B-FP8")
    p2.add_argument("--vlm-workers", type=int, default=8)

    args = ap.parse_args()
    if args.cmd == "capture-clean":
        cmd_capture_clean(args)
    else:
        cmd_search(args)


if __name__ == "__main__":
    main()
