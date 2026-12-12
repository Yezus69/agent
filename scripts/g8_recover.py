"""G8-compose-recover: Frozen G5 + G6 handoff check, unchanged CorridorSearcher generalization test on BoB bridge, and separate continuation compiler."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from couch import adapter
from couch.adapter.base import CELLS, RING, STICK, stick_dir
from couch.brain.continuation import ContinuationArm
from couch.brain.gcrl import GRID_H, GRID_W, _grid_coords, _shared_eye
from couch.brain.g5_spatial import G5SpatialNet, select_corridor_waypoint
from couch.brain.g8_compose import G8SpatialComposeArm
from couch.brain.skills import SkillNet, observe
from couch.brain.visual_verifier import LocalVlmVerifier, make_strip

OUTER_DIRS = [(c, stick_dir(c)[0], stick_dir(c)[1]) for _, c in RING]
OUTER_STICKS = [c for _, c in RING]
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
        ImageDraw.Draw(c).text((4, 2), title[:86], fill=color)
        ims.append(np.array(c))
    Image.fromarray(np.vstack(ims)).save(out_path, quality=90)


def _load_g6_effect(after_ckpt: Path) -> tuple[str, str]:
    raw_p = after_ckpt.parent / "name" / "raw.json"
    if raw_p.exists():
        content = json.loads(raw_p.read_text())["choices"][0]["message"]["content"]
        s = content.strip()
        if s.startswith("```"):
            s = s.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        obj = json.loads(s)
        return str(obj["task"]), str(obj["effect"])
    d = torch.load(after_ckpt, map_location="cpu", weights_only=True)
    task = d["after"]["names"][-1]
    return task, "The character is standing on the green grass terrain at the end of the wooden bridge structure"


def cmd_pack(args):
    """Stitch frozen G5 parent + G6 'after' continuation without touching a single parent weight."""
    parent = torch.load(args.parent, map_location="cpu", weights_only=True)
    child = torch.load(args.after, map_location="cpu", weights_only=True)
    if "after" not in child:
        raise ValueError(f"{args.after} has no 'after' continuation")
    out_pack = {k: parent[k] for k in parent if k not in ("after", "after_spatial")}
    out_pack["after"] = child["after"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_pack, args.out)
    p_key = "g5_spatial" if "g5_spatial" in parent else "skills"
    # Verify bit-exact parent weight identity
    reloaded = torch.load(args.out, map_location="cpu", weights_only=True)
    for k, v in parent[p_key]["weights"].items():
        assert torch.equal(v, reloaded[p_key]["weights"][k]), f"Parent weight mismatch on {k}"
    print(f"Packed bit-exact {p_key} parent + {child['after']['names']} -> {args.out} (sha256={hashlib.sha256(args.out.read_bytes()).hexdigest()[:12]})", flush=True)


def _make_arm(arm_kind: str, ckpt: Path, buttons, keep, gpu: int):
    if arm_kind == "spatial":
        return G8SpatialComposeArm(str(ckpt), buttons, keep, f"cuda:{gpu}")
    return ContinuationArm(str(ckpt), buttons, keep, f"cuda:{gpu}")


@torch.inference_mode()
def cmd_check_handoff(args):
    """Claude G8 Step 1: 24 clean training launches checking >=80% course-arrival handoff & capturing full-res bridge corridor."""
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    game = adapter.game("sm64")
    keep = [True] * len(game.BUTTONS)
    task, effect = _load_g6_effect(args.g6_ref)
    arm = _make_arm(args.arm_kind, args.ckpt, game.BUTTONS, keep, args.gpu)
    arm.set_task(task)
    verifier = LocalVlmVerifier(url=args.vlm_url, model=args.vlm_model, workers=args.vlm_workers)

    n = args.bodies
    arm.reset(n)
    env = game.fleet(n, out / "sims", args.seed, gpus=(args.gpu,), shards=min(8, n))
    handoff_at = np.full(n, -1, dtype=np.int64)
    done_b = np.zeros(n, dtype=bool)
    frames_buf = [[] for _ in range(n)]
    pads_buf = [[] for _ in range(n)]
    arr_buf = [[] for _ in range(n)]
    t0 = time.time()
    try:
        frames = env.initial_frames()
        for tick in range(args.max_ticks):
            pad = arm.act(frames, np.full(n, tick == 0))
            newly = (handoff_at < 0) & arm.arrived
            handoff_at[newly] = tick
            active = arm.arrived & (~done_b)
            for i in np.flatnonzero(active):
                frames_buf[i].append(frames[i].copy())
                pads_buf[i].append(pad[i].copy())
                arr_buf[i].append(float(arm.arrival[i]))
                if len(frames_buf[i]) >= args.child_ticks:
                    done_b[i] = True
            frames = env.step(pad)
            if done_b.all():
                break
    finally:
        env.close()

    handed = [i for i in range(n) if handoff_at[i] >= 0 and len(frames_buf[i]) >= 20]
    vlm_items = []
    eps_meta = []
    for i in handed:
        rgb = np.stack(frames_buf[i], axis=0)
        pads = np.stack(pads_buf[i], axis=0)
        arr = np.array(arr_buf[i], dtype=np.float32)
        tl = len(rgb)
        hits = np.flatnonzero(arr >= 0.5)
        t_pk = int(hits[0]) if len(hits) else (tl - 1)
        p1 = [0, max(0, t_pk // 2), t_pk, min(tl - 1, t_pk + 10)]
        p2 = [0, max(0, (2 * t_pk) // 3), min(tl - 1, t_pk + 3), min(tl - 1, t_pk + 14)]
        vlm_items.append({"id": f"h{i:02d}", "task": task, "effect": effect, "rgb": rgb, "pass1_idx": p1, "pass2_idx": p2})
        eps_meta.append({"body": i, "handoff_t": int(handoff_at[i]), "t_pk": t_pk, "rgb": rgb, "pads": pads, "arr": arr, "p1": p1})

    vres = verifier.verify_batch(vlm_items, audit_dir=out / "vlm")
    wins = []
    grid_rows = []
    for em, r in zip(eps_meta, vres, strict=True):
        ok = r["status"] == "achieved"
        ev = str((r.get("pass1") or {}).get("evidence", ""))[:46]
        if ok:
            t_end = min(len(em["rgb"]), em["t_pk"] + 12)
            wins.append({**em, "len": t_end})
        if len(grid_rows) < 12:
            grid_rows.append((f"{'WIN' if ok else 'FAIL'} b{em['body']:02d} ho={em['handoff_t']} pk={em['t_pk']} | {ev}", em["rgb"], em["p1"], (90, 255, 110) if ok else (255, 140, 120)))
    _save_grid(grid_rows, out / "handoff_audit.jpg")

    ep_dir = out / "clean_episodes"
    ep_dir.mkdir(exist_ok=True)
    wins_sorted = sorted(wins, key=lambda x: x["len"])
    saved = []
    for idx, w in enumerate(wins_sorted[:6]):
        ep_p = ep_dir / f"ep{idx:02d}.npz"
        tl = w["len"]
        np.savez_compressed(ep_p, rgb=w["rgb"][:tl], pads=w["pads"][:tl], arr=w["arr"][:tl], t_arr=w["t_pk"], handoff_t=w["handoff_t"])
        saved.append(str(ep_p))

    res = {
        "ckpt": str(args.ckpt),
        "arm_kind": args.arm_kind,
        "task": task,
        "effect": effect,
        "bodies": n,
        "handed_off": len(handed),
        "handoff_rate": round(len(handed) / max(1, n), 4),
        "verified_crossings": len(wins),
        "crossing_rate": round(len(wins) / max(1, n), 4),
        "vlm_calls": verifier.total_calls,
        "wall_s": round(time.time() - t0, 1),
        "clean_episodes": saved,
    }
    (out / "handoff_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[HANDOFF {args.arm_kind}] handed={len(handed)}/{n} ({100*len(handed)/n:.1f}%) | "
        f"verified_crossings={len(wins)}/{n} ({100*len(wins)/n:.1f}%) | saved={len(saved)} ({res['wall_s']}s)",
        flush=True,
    )


@torch.inference_mode()
def cmd_search_bob(args):
    """In-course BoB bridge failure-recovery search: frozen_corridor (EXACT eb09ab83 logic) vs general_corridor vs random_branch."""
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    game = adapter.game("sm64")
    keep = [True] * len(game.BUTTONS)

    hsum = json.loads(args.clean_handoff.read_text())
    task, effect = hsum["task"], hsum["effect"]
    if not hsum["clean_episodes"]:
        raise ValueError(f"No clean episodes in {args.clean_handoff}")
    ref_d = np.load(hsum["clean_episodes"][0])
    ref_rgb, ref_pads = ref_d["rgb"], ref_d["pads"]

    g5_sha = hashlib.sha256((Path(__file__).parent / "g5_recover.py").read_bytes()).hexdigest()
    g8_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(f"G8 search mode={args.mode} | frozen g5_recover.py sha256={g5_sha[:12]} | g8_recover.py sha256={g8_sha[:12]} | ref_len={len(ref_rgb)}", flush=True)

    device = torch.device(f"cuda:{args.gpu}")
    n = args.bodies
    eye = _shared_eye(device, max(24, n))

    # Encode 20 evenly-spaced visual corridor waypoints from clean BoB bridge continuation (EXACT G5 formula!)
    n_wp = 20
    wp_idx = np.linspace(0, len(ref_rgb) - 1, n_wp, dtype=int)
    wp_rgb = ref_rgb[wp_idx]
    pad_n = max(24, n) - len(wp_rgb)
    wp_in = np.concatenate([wp_rgb, np.repeat(wp_rgb[-1:], pad_n, axis=0)], axis=0) if pad_n > 0 else wp_rgb[: max(24, n)]
    st_wp = eye.encode_static(wp_in)
    raw_p = st_wp["p"][:n_wp].float()
    mu_p = raw_p.mean(dim=(0, 1), keepdim=True)
    wp_p = F.normalize(raw_p - mu_p, dim=-1)
    coords = _grid_coords(GRID_H, GRID_W).to(device)

    non_meta_cols = [1 + bi for bi, meta in enumerate(game.META_MASK) if not meta]
    wp_btns: list[list[int]] = []
    half_w = max(12, len(ref_rgb) // n_wp)
    for wi in wp_idx:
        lo, hi = max(0, int(wi) - half_w), min(len(ref_pads), int(wi) + half_w + 1)
        win = ref_pads[lo:hi]
        wp_btns.append([c for c in non_meta_cols if (win[:, c] > 0).any()])
    default_btn = non_meta_cols[0]

    arm = _make_arm(args.arm_kind, args.ckpt, game.BUTTONS, keep, args.gpu)
    arm.set_task(task)
    verifier = LocalVlmVerifier(url=args.vlm_url, model=args.vlm_model, workers=args.vlm_workers)

    cells_24 = [(ang, dur) for dur in TRAIN_DURS for ang in TRAIN_ANGLES]
    cell_stats = {f"{ang}_{dur}": {"trials": 0, "reached_handoff": 0, "wins": 0, "best_len": None} for ang, dur in cells_24}
    rng = np.random.default_rng(args.seed)
    t_start = time.time()
    rec_dir = out / "recoveries"
    rec_dir.mkdir(exist_ok=True)
    manifest_recs = []
    total_trials = total_handoffs = total_wins = 0

    for b_idx in range(1, args.batches + 1):
        b_t0 = time.time()
        order_cells = sorted(cells_24, key=lambda c: (cell_stats[f"{c[0]}_{c[1]}"]["wins"], cell_stats[f"{c[0]}_{c[1]}"]["trials"], rng.random()))
        picked_cells = [order_cells[i % len(order_cells)] for i in range(n)]
        batch_angles = np.array([c[0] for c in picked_cells], dtype=float)
        batch_durs = np.array([c[1] for c in picked_cells], dtype=int)

        body_gain = rng.uniform(1.15, 1.85, size=n)
        body_flip = np.array([-1.0 if ((b_idx + i) % 2 == 1) else 1.0 for i in range(n)], dtype=float)
        body_edur = rng.integers(14, 24, size=n)
        init_esc_left = np.zeros(n, dtype=np.int64)
        init_esc_stick = np.full(n, STICK["center"], dtype=np.uint8)
        if b_idx >= 3 and args.mode != "random_branch":
            for i, c in enumerate(picked_cells):
                if cell_stats[f"{c[0]}_{c[1]}"]["wins"] < 2:
                    init_esc_left[i] = int(rng.integers(8, 22))
                    init_esc_stick[i] = int(rng.choice(OUTER_STICKS))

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

        handoff_at = np.full(n, -1, dtype=np.int64)
        move_onset = np.full(n, -1, dtype=np.int64)
        dist_done_at = np.full(n, -1, dtype=np.int64)
        cur_k = np.zeros(n, dtype=np.int64)
        max_wp_seen = np.zeros(n, dtype=np.int64)
        max_end_sim = np.zeros(n, dtype=np.float32)
        first_end_t = np.full(n, -1, dtype=np.int64)
        arrived_cnt = np.zeros(n, dtype=np.int64)
        stall_cnt = np.zeros(n, dtype=np.int64)
        no_prog = np.zeros(n, dtype=np.int64)
        esc_try = np.zeros(n, dtype=np.int64)
        escape_left = np.zeros(n, dtype=np.int64)
        escape_pad = np.zeros((n, 1 + len(game.BUTTONS)), dtype=np.uint8)
        rand_br_count = np.zeros(n, dtype=np.int64)
        rand_br_start = np.full(n, -1, dtype=np.int64)
        done_body = np.zeros(n, dtype=bool)

        frames_buf = [[] for _ in range(n)]
        pads_buf = [[] for _ in range(n)]
        arr_buf = [[] for _ in range(n)]
        small_ring = [[] for _ in range(n)]

        try:
            frames = env.initial_frames()
            for tick in range(args.max_ticks):
                pad = arm.act(frames, np.full(n, tick == 0))
                newly = (handoff_at < 0) & arm.arrived
                handoff_at[newly] = tick
                active = arm.arrived & (~done_body)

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

                        arr_val = float(arm.arrival[i])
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

                            sm = frames[i, ::8, ::8].astype(np.int16)
                            small_ring[i].append(sm)
                            if len(small_ring[i]) > 9:
                                small_ring[i].pop(0)
                            frame_diff = float(np.abs(sm - small_ring[i][0]).mean()) if len(small_ring[i]) >= 9 else 99.0
                            stall_cnt[i] = stall_cnt[i] + 1 if frame_diff < 4.5 else 0

                            if args.mode == "random_branch":
                                # Claude 64-trial random-search baseline: up to 2 random outer-ring branches + G6 continuation
                                if arrived_cnt[i] > 0:
                                    pad[i] = 0
                                    pad[i, 0] = STICK["center"]
                                elif escape_left[i] > 0:
                                    pad[i] = escape_pad[i].copy()
                                    escape_left[i] -= 1
                                elif rand_br_count[i] < 2 and (rand_br_count[i] == 0 or stall_cnt[i] >= 12 or no_prog[i] >= 35):
                                    ep = np.zeros(1 + len(game.BUTTONS), dtype=np.uint8)
                                    ep[0] = int(rng.choice(OUTER_STICKS))
                                    if rng.random() < 0.2:
                                        ep[default_btn] = 1
                                    escape_pad[i] = ep
                                    escape_left[i] = int(rng.integers(5, 25)) - 1
                                    rand_br_count[i] += 1
                                    if rand_br_start[i] < 0:
                                        rand_br_start[i] = rel_t
                                    no_prog[i] = 0
                                    stall_cnt[i] = 0
                                    pad[i] = ep.copy()
                            else:
                                tgt_k = min(int(cur_k[i]) + 1, n_wp - 1)
                                if args.mode == "frozen_corridor" and cur_k[i] >= n_wp - 5 and no_prog[i] >= 12:
                                    tgt_k = min(int(cur_k[i]) + 2, n_wp - 1)
                                btns_here = wp_btns[int(cur_k[i])] or wp_btns[min(int(cur_k[i]) + 1, n_wp - 1)]
                                is_frozen_modal = bool(btns_here) and frame_diff < 6.0 and stall_cnt[i] >= 3

                                if args.mode == "frozen_corridor":
                                    # 100% UNCHANGED cutoffs from commit eb09ab83 (ZERO bridge tuning!)
                                    need_escape = (
                                        (cur_k[i] <= 7 and no_prog[i] >= 34)
                                        or (cur_k[i] < 12 and stall_cnt[i] >= 12)
                                        or (cur_k[i] >= 13 and (stall_cnt[i] >= 10 or no_prog[i] >= 24))
                                    )
                                else:
                                    # Astra [0063] task-independent ablation: ZERO waypoint-index branches!
                                    need_escape = (stall_cnt[i] >= 12) or (no_prog[i] >= 34)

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
                                elif need_escape:
                                    s_tgt = sim_all[tgt_k]
                                    rev_max = s_tgt.max(dim=0).values
                                    rev_att = F.softmax(s_tgt.T * 10.0, dim=-1)
                                    g_in_cur = torch.matmul(rev_att, coords)
                                    w = F.softmax(rev_max * 6.0, dim=-1).unsqueeze(-1)
                                    cx = float((g_in_cur[:, 1:2] * w).sum().item())
                                    base_side = (-1.0 if cx <= 0.1 else 1.0) * body_flip[i]
                                    mode_i = int(esc_try[i] % 4)
                                    ep = np.zeros(1 + len(game.BUTTONS), dtype=np.uint8)
                                    if args.mode == "frozen_corridor" and cur_k[i] >= 13:
                                        sgn = base_side if (mode_i % 2 == 0) else -base_side
                                        fy = 0.25 if mode_i < 2 else 0.75
                                        ep[0] = _stick_for_xy(sgn * 0.95, fy)
                                        dur_e = 16
                                    elif mode_i == 0:
                                        ep[0] = _stick_for_xy(base_side * 0.9, -0.45)
                                        dur_e = int(body_edur[i])
                                    elif mode_i == 1:
                                        ep[0] = _stick_for_xy(-base_side * 0.9, -0.45)
                                        dur_e = int(body_edur[i])
                                    elif mode_i == 2:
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
                        if arrived_cnt[i] >= 14 or len(frames_buf[i]) >= args.child_ticks:
                            done_body[i] = True

                frames = env.step(pad)
                if done_body.all():
                    break
        finally:
            env.close()

        vlm_items = []
        meta_rows = []
        for i in range(n):
            ckey = f"{float(batch_angles[i])}_{int(batch_durs[i])}"
            cell_stats[ckey]["trials"] += 1
            total_trials += 1
            if handoff_at[i] < 0 or len(frames_buf[i]) < 20:
                continue
            cell_stats[ckey]["reached_handoff"] += 1
            total_handoffs += 1
            rgb = np.stack(frames_buf[i], axis=0)
            pads = np.stack(pads_buf[i], axis=0)
            arr = np.array(arr_buf[i], dtype=np.float32)
            tl = len(rgb)
            t_pk = int(first_end_t[i]) if first_end_t[i] >= 0 else (tl - 1)
            p1 = [0, tl // 2, min(tl - 1, max(0, t_pk)), tl - 1]
            p2 = [0, (2 * tl) // 3, min(tl - 1, max(0, t_pk + 4)), tl - 1]
            vlm_items.append({"id": f"b{b_idx:04d}_i{i:02d}", "task": task, "effect": effect, "rgb": rgb, "pass1_idx": p1, "pass2_idx": p2})
            meta_rows.append({
                "i": i, "angle": float(batch_angles[i]), "dur": int(batch_durs[i]),
                "rgb": rgb, "pads": pads, "arr": arr, "t_pk": t_pk,
                "dist_end": int(dist_done_at[i]), "end_s": float(max_end_sim[i]), "max_wp": int(max_wp_seen[i]), "p1": p1,
            })

        vres = verifier.verify_batch(vlm_items, audit_dir=out / "verify_logs" / f"b{b_idx:04d}") if vlm_items else []
        b_wins = 0
        grid_rows = []
        for mr, r in zip(meta_rows, vres, strict=True):
            ckey = f"{mr['angle']}_{mr['dur']}"
            ok = (r["status"] == "achieved") and (mr["end_s"] >= 0.70)
            if ok:
                b_wins += 1
                total_wins += 1
                cell_stats[ckey]["wins"] += 1
                t_start_train = max(0, mr["dist_end"])
                t_end = min(len(mr["rgb"]), mr["t_pk"] + 10)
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
                        "id": ep_id, "path": str(ep_path), "angle": mr["angle"], "dur": mr["dur"],
                        "kind": args.mode, "seg_len": seg_len, "train_offset": int(t_start_train - ctx_lo), "end_s": round(mr["end_s"], 3),
                    })
            if ok or len(grid_rows) < 12:
                col = (90, 255, 110) if ok else (255, 140, 120)
                ev = str((r.get("pass1") or {}).get("evidence", ""))[:42]
                grid_rows.append((f"{'WIN' if ok else 'FAIL'} {mr['angle']:+.1f}d/{mr['dur']}t wp={mr['max_wp']} es={mr['end_s']:.2f} | {ev}", mr["rgb"], mr["p1"], col))

        if b_idx in (1, 2, 4, 8) or b_idx == args.batches:
            _save_grid(grid_rows[:12], out / f"audit_b{b_idx:04d}.jpg")

        cells_solved = sum(1 for v in cell_stats.values() if v["wins"] > 0)
        elapsed = time.time() - t_start
        print(
            f"[g8-search {args.mode} b{b_idx:02d}/{args.batches} | {elapsed:5.0f}s | vlm={verifier.total_calls}] "
            f"ho={len(meta_rows)}/{n} | b_wins={b_wins}/{n} | total={total_wins}/{total_trials} ({100*total_wins/max(1,total_trials):4.1f}%) | "
            f"cells={cells_solved}/24 (dt={time.time()-b_t0:.1f}s)",
            flush=True,
        )
        summary = {
            "mode": args.mode, "task": task, "effect": effect,
            "g5_recover_sha256": g5_sha, "g8_recover_sha256": g8_sha,
            "total_trials": total_trials, "total_handoffs": total_handoffs,
            "total_wins": total_wins, "win_rate": round(total_wins / max(1, total_trials), 4),
            "cells_solved": cells_solved, "cells_total": len(cells_24),
            "passed_12_of_24_kill_rule": cells_solved >= 12,
            "vlm_calls": verifier.total_calls, "wall_s": round(elapsed, 1),
            "cell_stats": cell_stats, "recoveries": manifest_recs,
        }
        (out / "search_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def cmd_compile_after(args):
    """Compile verified in-course BoB recoveries into NEW separate continuation weights (frozen G5 parent 100% UNTOUCHED!)."""
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}")
    parent_pack = torch.load(args.parent, map_location="cpu", weights_only=True)
    if "g5_spatial" not in parent_pack:
        raise ValueError("Expected frozen G5SpatialNet parent checkpoint")

    game = adapter.game("sm64")
    buttons = parent_pack["buttons"]
    cols = [0, *(1 + game.BUTTONS.index(b) for b in buttons)]
    hsum = json.loads(args.clean_handoff.read_text())
    task, effect = hsum["task"], hsum["effect"]
    parent_goals = list(parent_pack["g5_spatial"]["goals"])
    parent_id = parent_goals.index(args.parent_goal)

    clean_eps = []
    for ep_p in hsum["clean_episodes"]:
        d = np.load(ep_p)
        clean_eps.append({"rgb": d["rgb"], "pads": d["pads"][:, cols], "t_arr": int(d["t_arr"]), "train_offset": 0, "is_rec": False})

    all_recs = []
    for sp in args.search_summaries:
        all_recs.extend(json.loads(sp.read_text()).get("recoveries", []))
    grouped = {}
    for r in all_recs:
        grouped.setdefault((r["angle"], r["dur"]), []).append(r)
    picked = []
    for _, items in sorted(grouped.items()):
        items_s = sorted(items, key=lambda x: x["seg_len"])
        short = [x for x in items_s if x["seg_len"] <= 360]
        picked.extend(short[: args.max_per_cell] if short else items_s[:1])

    rec_eps = []
    for r in picked:
        d = np.load(r["path"])
        rec_eps.append({"rgb": d["rgb"], "pads": d["pads"][:, cols], "t_arr": int(d["t_arr"]), "train_offset": int(d["train_offset"]), "is_rec": True})

    all_eps = clean_eps + rec_eps
    print(f"G8 compile-after: {len(clean_eps)} clean + {len(rec_eps)} shortest verified BoB bridge recoveries (from {len(all_recs)} total).", flush=True)

    cat = torch.cat([torch.from_numpy(ep["pads"][ep["train_offset"] :]) for ep in all_eps], dim=0)
    vocab, inv = torch.unique(cat, return_inverse=True, dim=0)
    labels = []
    off = 0
    for ep in all_eps:
        ln = len(ep["pads"]) - ep["train_offset"]
        labels.append(inv[off : off + ln])
        off += ln

    # 1. Matched SkillNet continuation ('after') on IDENTICAL data (parent weights 100% untouched!)
    t0 = time.time()
    stride = 8
    xs, prs, ys, ends, is_recs = [], [], [], [], []
    for ep, lbl in zip(all_eps, labels, strict=True):
        v = observe(ep["rgb"], stride)
        idx = np.arange(ep["train_offset"], len(v))
        xs.append(v[idx])
        prs.append(v[np.maximum(0, idx - 1)])
        ys.append(lbl)
        ends.append(torch.from_numpy(idx >= ep["t_arr"]))
        is_recs.append(torch.full((len(idx),), ep["is_rec"], dtype=torch.bool))
    X = torch.cat(xs).to(device)
    PR = torch.cat(prs).to(device)
    Y = torch.cat(ys).to(device)
    END = torch.cat(ends).float().to(device)
    IS_REC = torch.cat(is_recs).to(device)
    w_pix = torch.where(IS_REC, 0.50 / max(1, int(IS_REC.sum())), 0.50 / max(1, int((~IS_REC).sum())))
    w_pix = w_pix / w_pix.sum()

    target_frame = observe(clean_eps[0]["rgb"][-1:], stride).to(device)
    torch.manual_seed(args.seed)
    pnet = SkillNet(X.size(1), len(vocab), width=256).to(device)
    opt = torch.optim.AdamW(pnet.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.pixel_steps, eta_min=1e-4)
    t_zero = torch.zeros(512, dtype=torch.long, device=device)
    for step in range(1, args.pixel_steps + 1):
        pnet.train()
        idx = torch.multinomial(w_pix, 512, replacement=True)
        lg, dn = pnet(X[idx], PR[idx], target_frame, t_zero)
        loss = F.cross_entropy(lg, Y[idx]) + F.binary_cross_entropy_with_logits(dn, END[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    pnet.eval()
    with torch.inference_mode():
        key_emb = pnet.view(target_frame).cpu()
    p_path = out / "g8_pixel_after.pt"
    base_clean = {k: parent_pack[k] for k in parent_pack if k not in ("after", "after_spatial")}
    torch.save({
        **base_clean,
        "after": {
            "names": [task], "ids": [parent_id], "shape": (X.size(1), len(vocab), 256),
            "weights": {k: v.cpu() for k, v in pnet.state_dict().items()},
            "commands": vocab.cpu(), "keys": key_emb, "stride": stride,
        },
    }, p_path)
    print(f"Saved G8 pixel continuation ({time.time()-t0:.1f}s) -> {p_path}", flush=True)

    # 2. Matched G5SpatialNet continuation ('after_spatial') on IDENTICAL data (parent weights 100% untouched!)
    t1 = time.time()
    from scripts.train_g5 import _encode_trieye_all, _extract_corridor_waypoints
    enc_eps, mu_p, u_p, mu_cls = _encode_trieye_all(all_eps, device, patch_dim=96)
    wp_p, wp_d = _extract_corridor_waypoints(enc_eps[0]["p"], enc_eps[0]["d"], max_wp=16, sim_thr=0.75)
    wp_p_gpu, wp_d_gpu = wp_p.to(device), wp_d.to(device)

    samples = []
    with torch.no_grad():
        for ei, (ep, lbl) in enumerate(zip(all_eps, labels, strict=True)):
            p_ep = torch.from_numpy(enc_eps[ei]["p"]).to(device).float()
            tks = [select_corridor_waypoint(p_ep[s0 : s0 + 64], wp_p_gpu, 0.60).cpu().numpy() for s0 in range(0, len(p_ep), 64)]
            tk_arr = np.concatenate(tks, axis=0)
            for loc_t, t in enumerate(range(ep["train_offset"], len(ep["pads"]))):
                samples.append((ei, t, int(lbl[loc_t].item()), 1.0 if t >= ep["t_arr"] else 0.0, ep["is_rec"], int(tk_arr[t])))

    isrec_np = np.array([s[4] for s in samples], dtype=bool)
    probs = np.where(isrec_np, 0.50 / max(1, int(isrec_np.sum())), 0.50 / max(1, int((~isrec_np).sum())))
    probs /= probs.sum()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    seq_len = 8
    snet = G5SpatialNet(96, len(vocab), 1, hidden=256).to(device)
    snet.mu_p.copy_(mu_p.to(device))
    snet.u_p.copy_(u_p.to(device))
    snet.mu_cls.copy_(mu_cls.to(device))
    opt2 = torch.optim.AdamW(snet.parameters(), lr=4e-4, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.spatial_steps, eta_min=4e-5)

    mb = 96
    tid_zero = torch.zeros(mb, dtype=torch.long, device=device)
    for step in range(1, args.spatial_steps + 1):
        snet.train()
        picks = rng.choice(len(samples), size=mb, p=probs)
        p_l, d_l, dd_l, c_l, y_l, dn_l, gp_l, gd_l = [], [], [], [], [], [], [], []
        for idx in picks:
            ei, t, y_v, dn_v, _, tk_v = samples[int(idx)]
            ee = enc_eps[ei]
            t_ext = np.clip(t - np.arange(seq_len, -1, -1), 0, len(ee["p"]) - 1)
            d_ext = ee["d"][t_ext].astype(np.float32)
            p_l.append(ee["p"][t_ext[1:]].astype(np.float32))
            d_l.append(d_ext[1:])
            dd_l.append(d_ext[1:, :1] - d_ext[:-1, :1])
            c_l.append(ee["cls"][t_ext[1:]].astype(np.float32))
            y_l.append(y_v)
            dn_l.append(dn_v)
            gp_l.append(wp_p_gpu[tk_v])
            gd_l.append(wp_d_gpu[tk_v])
        p_seq = torch.from_numpy(np.stack(p_l)).to(device, non_blocking=True)
        d_seq = torch.from_numpy(np.stack(d_l)).to(device, non_blocking=True)
        dd_seq = torch.from_numpy(np.stack(dd_l)).to(device, non_blocking=True)
        c_seq = torch.from_numpy(np.stack(c_l)).to(device, non_blocking=True)
        y_t = torch.tensor(y_l, dtype=torch.long, device=device)
        dn_t = torch.tensor(dn_l, dtype=torch.float32, device=device)
        z = snet.encode_seq(p_seq, d_seq, dd_seq, c_seq)[:, -1]
        lg, dn = snet.forward_head(z, p_seq[:, -1], d_seq[:, -1], dd_seq[:, -1], torch.stack(gp_l), torch.stack(gd_l), tid_zero)
        loss = F.cross_entropy(lg, y_t) + F.binary_cross_entropy_with_logits(dn, dn_t)
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(snet.parameters(), 1.0)
        opt2.step()
        sched2.step()
        if step % 300 == 0 or step == args.spatial_steps:
            print(f"[g8-spatial step {step:4d}/{args.spatial_steps} | {time.time()-t1:4.0f}s] loss={loss.item():.4f} mb_acc={(lg.argmax(1)==y_t).float().mean().item():.3f}", flush=True)

    s_path = out / "g8_spatial_after.pt"
    torch.save({
        **base_clean,
        "after_spatial": {
            "names": [task], "ids": [parent_id], "patch_dim": 96, "hidden": 256, "seq_len": seq_len, "rejoin_thr": 0.60,
            "commands": vocab.cpu(), "waypoints": {task: {"p": wp_p.half(), "d": wp_d.half()}},
            "weights": {k: v.detach().cpu() for k, v in snet.state_dict().items()},
        },
    }, s_path)
    print(f"Saved G8 spatial continuation -> {s_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("pack")
    p0.add_argument("--parent", type=Path, required=True)
    p0.add_argument("--after", type=Path, required=True)
    p0.add_argument("--out", type=Path, required=True)

    p1 = sub.add_parser("check-handoff")
    p1.add_argument("--ckpt", type=Path, required=True)
    p1.add_argument("--arm-kind", choices=["spatial", "skill"], default="spatial")
    p1.add_argument("--g6-ref", type=Path, required=True)
    p1.add_argument("--out", type=Path, required=True)
    p1.add_argument("--gpu", type=int, default=0)
    p1.add_argument("--bodies", type=int, default=24)
    p1.add_argument("--max-ticks", type=int, default=1900)
    p1.add_argument("--child-ticks", type=int, default=280)
    p1.add_argument("--seed", type=int, default=5801001)
    p1.add_argument("--vlm-url", default="http://127.0.0.1:8792")
    p1.add_argument("--vlm-model", default="Qwen/Qwen4-35B-A3B-FP8")
    p1.add_argument("--vlm-workers", type=int, default=8)

    p2 = sub.add_parser("search-bob")
    p2.add_argument("--ckpt", type=Path, required=True)
    p2.add_argument("--arm-kind", choices=["spatial", "skill"], default="spatial")
    p2.add_argument("--clean-handoff", type=Path, required=True)
    p2.add_argument("--mode", choices=["frozen_corridor", "general_corridor", "random_branch"], required=True)
    p2.add_argument("--out", type=Path, required=True)
    p2.add_argument("--gpu", type=int, default=0)
    p2.add_argument("--bodies", type=int, default=24)
    p2.add_argument("--batches", type=int, default=8)
    p2.add_argument("--max-ticks", type=int, default=2050)
    p2.add_argument("--child-ticks", type=int, default=380)
    p2.add_argument("--seed", type=int, default=5805001)
    p2.add_argument("--vlm-url", default="http://127.0.0.1:8792")
    p2.add_argument("--vlm-model", default="Qwen/Qwen4-35B-A3B-FP8")
    p2.add_argument("--vlm-workers", type=int, default=8)

    p3 = sub.add_parser("compile-after")
    p3.add_argument("--parent", type=Path, required=True)
    p3.add_argument("--parent-goal", default="Regain control after Start the Bob-omb Battlefield course")
    p3.add_argument("--clean-handoff", type=Path, required=True)
    p3.add_argument("--search-summaries", type=Path, nargs="+", required=True)
    p3.add_argument("--out", type=Path, required=True)
    p3.add_argument("--gpu", type=int, default=0)
    p3.add_argument("--seed", type=int, default=5810001)
    p3.add_argument("--max-per-cell", type=int, default=3)
    p3.add_argument("--pixel-steps", type=int, default=3000)
    p3.add_argument("--spatial-steps", type=int, default=1800)

    args = ap.parse_args()
    {"pack": cmd_pack, "check-handoff": cmd_check_handoff, "search-bob": cmd_search_bob, "compile-after": cmd_compile_after}[args.cmd](args)


if __name__ == "__main__":
    main()
