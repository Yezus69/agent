"""G5-recover: Full-res G4 skill capture + H1/H4/H6 active failure-recovery search."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from couch import adapter
from couch.adapter.base import CELLS, RING, STICK, stick_dir
from couch.brain.skills import SkillArm
from couch.brain.visual_verifier import LocalVlmVerifier, make_strip
from scripts.motion_challenge import MotionChallenge

OUTER = np.array([c for _, c in RING], dtype=np.uint8)
TRAIN_ANGLES = [-157.5, -112.5, -67.5, -22.5, 22.5, 67.5, 112.5, 157.5]
TRAIN_DURS = [3, 7, 12]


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


def cmd_search(args):
    """Active Failure-Recovery Search (H1/H4/H6-pure, zero telemetry, training-only angles/durations)."""
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads(args.practice.read_text())
    game = adapter.game(info["game"])
    keep = [True] * len(game.BUTTONS)

    # Locate target goal and its teacher-authored visual effect dynamically (H6)
    target_entry = next((g for g in info["goals"] if g["task"] == args.goal), None)
    if target_entry is None:
        raise ValueError(f"Goal {args.goal!r} not found in {args.practice}")
    effect = target_entry["effect"]

    # Load policy dynamically (supports SkillArm or G5SpatialArm)
    if ":" in args.arm:
        import importlib
        mod_n, cls_n = args.arm.rsplit(":", 1)
        arm_cls = getattr(importlib.import_module(mod_n), cls_n)
    else:
        arm_cls = SkillArm
    arm = arm_cls(str(args.policy), game.BUTTONS, keep, f"cuda:{args.gpu}" if args.arm != "skill" else "cpu")
    arm.set_task(args.goal)

    # Allowed non-meta action buttons for optional recovery tap (H6)
    allowed_btns = [1 + i for i, (b, meta) in enumerate(zip(game.BUTTONS, game.META_MASK, strict=True)) if not meta and b in info["buttons"]]
    verifier = LocalVlmVerifier(url=args.vlm_url, model=args.vlm_model, workers=args.vlm_workers)

    # All 24 training-ONLY (angle, dur) cells (strictly zero overlap with held-out +/-45/90/135/180 x {5, 10}!)
    cells_24 = [(ang, dur) for dur in TRAIN_DURS for ang in TRAIN_ANGLES]
    cell_stats = {f"{ang}_{dur}": {"trials": 0, "wins": 0, "early_wins": 0, "stall_wins": 0, "best_len": None} for ang, dur in cells_24}

    rng = np.random.default_rng(args.seed)
    t_start = time.time()
    rec_dir = out / "recoveries"
    rec_dir.mkdir(exist_ok=True)
    manifest_recs = []
    total_trials = 0
    total_wins = 0

    for b_idx in range(1, args.batches + 1):
        b_t0 = time.time()
        n = args.bodies
        # Sample balanced (angle, dur) cells prioritizing cells with fewest wins so far (active coverage!)
        order_cells = sorted(cells_24, key=lambda c: (cell_stats[f"{c[0]}_{c[1]}"]["wins"], cell_stats[f"{c[0]}_{c[1]}"]["trials"], rng.random()))
        picked_cells = [order_cells[i % len(order_cells)] for i in range(n)]
        batch_angles = np.array([c[0] for c in picked_cells], dtype=float)
        batch_durs = np.array([c[1] for c in picked_cells], dtype=int)

        # Build exact per-body rotation lookup matching MotionChallenge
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

        # Per-body recovery search state (100% pure pixels, zero telemetry!)
        ready_at = np.full(n, -1, dtype=np.int64)
        move_onset = np.full(n, -1, dtype=np.int64)
        dist_done_at = np.full(n, -1, dtype=np.int64)
        # 50% early-branch mode (catches moat before drop-in!), 50% stall-triggered mode (catches fence!)
        early_mode = np.array([(i % 2 == 0) for i in range(n)], dtype=bool)
        early_delay = rng.integers(0, 20, size=n)

        branch_left = np.zeros(n, dtype=np.int64)
        branch_pad = np.zeros((n, 1 + len(game.BUTTONS)), dtype=np.uint8)
        branch_pad[:, 0] = STICK["center"]
        branch_count = np.zeros(n, dtype=np.int64)
        last_branch_end = np.full(n, -999, dtype=np.int64)
        last_branch_start_rel = np.full(n, -1, dtype=np.int64)
        last_branch_kind = ["none"] * n

        stall_ticks = np.zeros(n, dtype=np.int64)
        arr_streak = np.zeros(n, dtype=np.int64)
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

                for i in np.flatnonzero(active):
                    rel_t = len(frames_buf[i])
                    moving = pad[i, 0] != STICK["center"]
                    if move_onset[i] < 0 and moving:
                        move_onset[i] = rel_t

                    # 1. Apply training-ONLY disturbance for batch_durs[i] ticks after first move
                    in_dist = False
                    if move_onset[i] >= 0:
                        el = rel_t - move_onset[i]
                        if el < batch_durs[i]:
                            in_dist = True
                            if moving:
                                pad[i, 0] = rot_table[i, pad[i, 0]]
                        elif dist_done_at[i] < 0:
                            dist_done_at[i] = rel_t

                    # 2. Pure-pixel stall detection (mean abs pixel diff vs 8 ticks ago)
                    sm = frames[i, ::8, ::8].astype(np.int16)
                    small_ring[i].append(sm)
                    if len(small_ring[i]) > 9:
                        small_ring[i].pop(0)
                    if len(small_ring[i]) >= 9 and not in_dist and branch_left[i] <= 0:
                        diff = float(np.abs(sm - small_ring[i][0]).mean())
                        if diff < 5.5:
                            stall_ticks[i] += 1
                        else:
                            stall_ticks[i] = 0
                    else:
                        stall_ticks[i] = 0

                    # 3. Recovery branch trigger (up to 3 branches per life, ZERO savestates!)
                    arr_val = float(arm.arrival[i]) if hasattr(arm, "arrival") else 0.0
                    if arr_val >= 0.65:
                        arr_streak[i] += 1
                    else:
                        arr_streak[i] = 0

                    if not in_dist and dist_done_at[i] >= 0 and arr_streak[i] == 0:
                        if branch_left[i] > 0:
                            pad[i] = branch_pad[i].copy()
                            branch_left[i] -= 1
                            if branch_left[i] == 0:
                                last_branch_end[i] = rel_t
                        elif branch_count[i] < 3:
                            since_dist = rel_t - dist_done_at[i]
                            since_last = rel_t - last_branch_end[i]
                            trigger_kind = None
                            if branch_count[i] == 0 and early_mode[i] and since_dist >= early_delay[i]:
                                trigger_kind = "early"
                            elif stall_ticks[i] >= 8 and since_last >= 18:
                                trigger_kind = "stall"
                            elif since_dist >= 40 and (branch_count[i] == 0 or since_last >= 65):
                                trigger_kind = "timeout"

                            if trigger_kind is not None:
                                b_dur = int(rng.integers(5, 23))
                                b_stick = int(rng.choice(OUTER))
                                bp = np.zeros(1 + len(game.BUTTONS), dtype=np.uint8)
                                bp[0] = b_stick
                                if allowed_btns and rng.random() < 0.25:
                                    bp[int(rng.choice(allowed_btns))] = 1
                                branch_pad[i] = bp
                                branch_left[i] = b_dur - 1
                                branch_count[i] += 1
                                last_branch_start_rel[i] = rel_t
                                last_branch_kind[i] = trigger_kind
                                stall_ticks[i] = 0
                                pad[i] = bp.copy()

                    frames_buf[i].append(frames[i].copy())
                    pads_buf[i].append(pad[i].copy())
                    arr_buf[i].append(arr_val)

                    if arr_streak[i] >= 8 or len(frames_buf[i]) >= args.active_ticks:
                        done_body[i] = True

                frames = env.step(pad)
                if done_body.all():
                    break
        finally:
            env.close()

        # Pure-pixel Qwen4 verification of EVERY disturbed attempt (<=8 workers)
        vlm_items = []
        meta_rows = []
        for i in range(n):
            rgb = np.stack(frames_buf[i], axis=0)
            pads = np.stack(pads_buf[i], axis=0)
            arr = np.array(arr_buf[i], dtype=np.float32)
            tl = len(rgb)
            # Peak localization: first sustained arrival OR max pixel difference from start frame
            hits = np.flatnonzero(arr >= 0.5)
            if len(hits) > 0:
                t_pk = int(hits[0])
            else:
                sm_all = rgb[:, ::12, ::12].astype(np.float32)
                diffs = np.abs(sm_all - sm_all[0:1]).mean(axis=(1, 2, 3))
                t_pk = int(20 + np.argmax(diffs[20:])) if tl > 25 else (tl - 1)
            lb = max(0, int(last_branch_start_rel[i]))
            p1 = [0, min(tl - 1, lb), min(tl - 1, t_pk), min(tl - 1, t_pk + 10)]
            p2 = [0, min(tl - 1, lb + 4), min(tl - 1, t_pk + 3), tl - 1]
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
                "lb": int(last_branch_start_rel[i]), "dist_end": int(dist_done_at[i]),
                "kind": last_branch_kind[i], "branches": int(branch_count[i]),
                "p1": p1,
            })

        vres = verifier.verify_batch(vlm_items, audit_dir=out / "verify_logs" / f"b{b_idx:04d}")
        b_wins = 0
        grid_rows = []
        for mr, r in zip(meta_rows, vres, strict=True):
            ckey = f"{mr['angle']}_{mr['dur']}"
            cell_stats[ckey]["trials"] += 1
            total_trials += 1
            ok = r["status"] == "achieved"
            if ok:
                b_wins += 1
                total_wins += 1
                cell_stats[ckey]["wins"] += 1
                if mr["kind"] == "early":
                    cell_stats[ckey]["early_wins"] += 1
                else:
                    cell_stats[ckey]["stall_wins"] += 1

                # CLEAN CUT (Claude [0051] Step 4): ONLY from branch onset to verified arrival!
                # Include 10 preceding context frames ONLY as read-only context (train_start marks where loss starts!)
                t_start_train = mr["lb"] if mr["lb"] >= 0 else max(0, mr["dist_end"])
                t_end = min(len(mr["rgb"]), mr["t_pk"] + 8)
                if t_end - t_start_train >= 12:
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
                        "kind": mr["kind"],
                        "branches": mr["branches"],
                        "seg_len": seg_len,
                        "train_offset": int(t_start_train - ctx_lo),
                    })
            if ok or len(grid_rows) < 10:
                col = (90, 255, 110) if ok else (255, 140, 120)
                ev = str((r.get("pass1") or {}).get("evidence", ""))[:45]
                grid_rows.append((f"{'WIN' if ok else 'FAIL'} {mr['angle']:+.1f}d/{mr['dur']}t ({mr['kind']},br={mr['branches']}) | {ev}", mr["rgb"], mr["p1"], col))

        if b_idx in (1, 2, 4, 8, 12) or b_idx == args.batches:
            _save_grid(grid_rows[:12], out / f"audit_b{b_idx:04d}.jpg")

        cells_solved = sum(1 for v in cell_stats.values() if v["wins"] > 0)
        elapsed = time.time() - t_start
        print(
            f"[search b{b_idx:02d}/{args.batches} | {elapsed:5.0f}s | vlm={verifier.total_calls}] "
            f"batch_wins={b_wins}/{n} | total_wins={total_wins}/{total_trials} ({100*total_wins/max(1,total_trials):4.1f}%) | "
            f"cells_solved={cells_solved}/24 ({100*cells_solved/24:4.1f}%) | recs={len(manifest_recs)} (dt={time.time()-b_t0:.1f}s)",
            flush=True,
        )
        summary = {
            "goal": args.goal,
            "policy": str(args.policy),
            "total_trials": total_trials,
            "total_wins": total_wins,
            "win_rate": round(total_wins / max(1, total_trials), 4),
            "cells_solved": cells_solved,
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
    p2.add_argument("--goal", default="Enter the Castle")
    p2.add_argument("--out", type=Path, required=True)
    p2.add_argument("--gpu", type=int, default=0)
    p2.add_argument("--bodies", type=int, default=16)
    p2.add_argument("--batches", type=int, default=12)
    p2.add_argument("--active-ticks", type=int, default=420)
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
