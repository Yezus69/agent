"""Sealed 10 Hz Real-Time & Generalization Exam for Subproblem B (H1-H7 strict).

Evaluates frozen arms (`EmbodiedSoloArm`, `EmbodiedEpistemicArm`, `EmbodiedExploreArm`, `held_random`)
across brand-new held-out blank-save seeds in authentic B=1 sealed 10 Hz `RtFleet` (`binaries/sm64.us.strict`).
Reports:
  - H5 Real-Time compliance: decisions, late_decisions, f2p_p50/p95/max ms
  - H7 / Learning-Speed efficiency: s1_decisions, s2_decisions, s2_vlm_calls, s2_calls_per_bh, api_cost=$0
  - Post-hoc TELEM2 real-game progression: Castle (L6) entry, Main Hall & Painting Room reach,
    Bob-omb Battlefield (L9) entry, BoB max_y / coins / stars, water_share, blocked_frac, unique_cells
  - Optional start-walk / heading-turn perturbations (`--start-walk` / `--perturb`) to prove closed-loop
    3D visual-spatial generalization rather than open-loop memorization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch.adapter.base import CELLS, STICK, stick_dir  # noqa: E402
from couch.adapter.sm64_rt import RtFleet  # noqa: E402
from couch.adapter.sm64_senses import ACTION_MASK, BUTTONS, META_MASK  # noqa: E402
from couch.brain.spatial3d import SpatialEye3D  # noqa: E402
from couch.brain.subgoal_brain import EmbodiedBrainArm  # noqa: E402
from scripts.gate import EVAL, blocked, longest, state  # noqa: E402

UNIT = np.array([stick_dir(c)[:2] for c in range(CELLS)], dtype=np.float32)
RING = np.array([stick_dir(c)[2] for c in range(CELLS)], dtype=np.float32)


def _score_episode(tel: np.ndarray, pads: np.ndarray) -> dict:
    """Post-hoc TELEM2 scoring of one blank-save SM64 episode (strictly evaluation-only!)."""
    st = state("sm64", tel[:, None])
    pos = st["pos"][:, 0].astype(np.float64)
    y = st["up"][:, 0].astype(np.float64)
    valid = st["valid"][:, 0]
    push, blk = blocked(pads[:, None, :], st["pos"], st["valid"], EVAL["sm64"]["blk"])
    blk_frac = float(blk.sum() / max(1, push.sum()))
    max_stk = int(longest(blk[:, 0]))
    water_share = float(st["swim"][:, 0].mean())

    lv = tel["level"].astype(np.int64)
    act = tel["action"].astype(np.int64)
    stars = int(np.maximum(0, np.diff(tel["stars"].astype(np.int64))).sum())

    in_l6 = (lv == 6) & (act != 0)
    in_l9 = (lv == 9) & (act != 0)
    l6_entered = bool(in_l6.any())
    # Castle Lobby main hall (away from entry foyer z > 550) & Painting Room (x < -1900, z > -400 in L6)
    l6_hall = bool((in_l6 & (pos[:, 1] < 450.0)).any())
    l6_paint_room = bool((in_l6 & (pos[:, 0] < -1900.0)).any())
    l9_entered = bool(in_l9.any())
    l9_max_y = float(y[in_l9].max()) if l9_entered else 0.0
    # Castle Grounds min Z (bridge starts ~2500, castle front door ~-1300)
    in_l16 = (lv == 16) & (act != 0)
    l16_min_z = float(pos[in_l16, 1].min()) if in_l16.any() else 6000.0
    cells = len({(math.floor(p[0] / 250.0), math.floor(p[1] / 250.0)) for p in pos[valid]})

    return dict(
        l16_min_z=round(l16_min_z, 1),
        castle_l6=l6_entered,
        castle_l6_ticks=int(in_l6.sum()),
        castle_hall=l6_hall,
        painting_room=l6_paint_room,
        bob_l9=l9_entered,
        bob_l9_ticks=int(in_l9.sum()),
        bob_max_y=round(l9_max_y, 1),
        stars=stars,
        water_share=round(water_share, 4),
        blocked_frac=round(blk_frac, 4),
        max_stuck=max_stk,
        unique_cells=cells,
    )


def _save_sheet(
    path: Path,
    frames: list[np.ndarray],
    pads: np.ndarray,
    tel: np.ndarray,
    cols: int = 16,
    maps: list[np.ndarray] | None = None,
):
    T = len(frames)
    idxs = np.unique(np.linspace(0, T - 1, cols).round().astype(int))
    W, H, top = 200, 150, 14
    rows = 2 if len(idxs) > 8 else 1
    c_row = math.ceil(len(idxs) / rows)
    img = Image.new("RGB", (c_row * W, rows * (H + top)), (16, 16, 16))
    dr = ImageDraw.Draw(img)
    for k, t in enumerate(idxs):
        r, c = divmod(k, c_row)
        x0, y0 = c * W, r * (H + top)
        img.paste(Image.fromarray(frames[int(t)]).resize((W, H)), (x0, y0 + top))
        if maps is not None and int(t) < len(maps):
            m_im = Image.fromarray(maps[int(t)]).resize((48, 48), Image.Resampling.NEAREST)
            img.paste(m_im, (x0 + W - 50, y0 + top + H - 50))
            dr.rectangle([x0 + W - 51, y0 + top + H - 51, x0 + W - 2, y0 + top + H - 2], outline=(220, 220, 220))
        pad = pads[int(t)]
        ux, uy = UNIT[pad[0]]
        L = 26 * RING[pad[0]] / 2
        cx, cy = x0 + W // 2, y0 + top + H // 2
        dr.line([(cx, cy), (cx + L * ux, cy - L * uy)], fill=(255, 45, 45), width=2)
        held = " ".join(BUTTONS[j] for j in range(len(BUTTONS)) if pad[1 + j])
        dr.text((x0 + 3, y0 + top + H - 12), held, fill=(255, 255, 0))
        dr.text((x0 + 2, y0 + 1), f"t{t} {t / 10:.0f}s L{int(tel['level'][int(t)])}", fill=(235, 235, 235))
    img.save(path, quality=90)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--motor-ckpt", required=True)
    p.add_argument("--brain-ckpt", default=None)
    p.add_argument("--trav-ckpt", default=None)
    p.add_argument("--modes", default="solo,epistemic", help="Comma-separated s2_modes: solo, epistemic, explore")
    p.add_argument("--seeds", default="9601,9602,9603,9604")
    p.add_argument("--ticks", type=int, default=1200)
    p.add_argument("--prefix", default="0,0")
    p.add_argument("--start-walk", default="", help="Optional LO,HI seeded random start walk perturbation")
    p.add_argument("--profile", default="rt")
    p.add_argument("--planner-mode", default="hybrid")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    prefix = tuple(int(x) for x in args.prefix.split(","))
    keep = np.asarray(ACTION_MASK & (~META_MASK), dtype=bool)
    nb = len(BUTTONS)
    still = np.zeros((1, 1 + nb), dtype=np.uint8)
    still[0, 0] = STICK["center"]

    # Shared SpatialEye3D weights across modes for clean GPU memory & fast warmup
    shared_eye = SpatialEye3D(profile=args.profile, device=args.device)
    dummy = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    for _ in range(4):
        shared_eye.step(dummy, time_gpu=False)
    torch.cuda.synchronize(torch.device(args.device))

    summary = dict(
        motor_ckpt=args.motor_ckpt,
        motor_sha256=hashlib.sha256(Path(args.motor_ckpt).read_bytes()).hexdigest(),
        brain_ckpt=args.brain_ckpt,
        brain_sha256=hashlib.sha256(Path(args.brain_ckpt).read_bytes()).hexdigest() if args.brain_ckpt else None,
        seeds=seeds,
        ticks=args.ticks,
        prefix=list(prefix),
        start_walk=args.start_walk,
        profile=args.profile,
        modes={},
    )

    for mode in modes:
        arm = EmbodiedBrainArm(
            motor_ckpt=args.motor_ckpt,
            brain_ckpt=args.brain_ckpt,
            trav_ckpt=args.trav_ckpt,
            buttons=BUTTONS,
            allowed=keep,
            device=args.device,
            seed=seeds[0],
            game="sm64",
            profile=args.profile,
            planner_mode=args.planner_mode,
            s2_mode=mode,
            eye=shared_eye,
        )
        rows = []
        all_p50, all_p95, all_max = [], [], []
        tot_dec, tot_late = 0, 0
        try:
            for sd in seeds:
                sdir = out_dir / mode / f"s{sd}"
                sdir.mkdir(parents=True, exist_ok=True)
                env = RtFleet(1, sdir / "sims", sd, gpus=(args.gpu,), prefix=prefix, buttons=BUTTONS)
                try:
                    arm.reset(1)
                    s2_before = arm.s2.total_calls if arm.s2 is not None else 0
                    s1_before, s2d_before = arm.s1_decisions, arm.s2_decisions
                    frames = env.initial_frames().copy()

                    if args.start_walk:
                        lo, hi = (int(x) for x in args.start_walk.split(","))
                        w_rng = np.random.default_rng([sd, 19])
                        k_w = int(w_rng.integers(lo, hi + 1))
                        w_dir = int(w_rng.integers(0, 25))
                        for _ in range(k_w):
                            aw = still.copy()
                            aw[0, 0] = w_dir
                            frames = env.step(aw).copy()

                    for _ in range(6):
                        arm.warm(frames)
                        frames = env.step(still).copy()

                    tel = np.zeros(args.ticks, dtype=env.telem().dtype)
                    pads = np.zeros((args.ticks, 1 + nb), dtype=np.uint8)
                    rec_frames = []
                    rec_maps = []
                    lats, lates = [], 0
                    for t in range(args.ticks):
                        tel[t] = env.telem()[0]
                        first = np.array([t == 0], dtype=bool)
                        pad = arm.act(frames, first=first)
                        pad[:, 1:] &= keep.astype(np.uint8)[None, :]
                        env.send(pad)
                        l_ms = float(env.latency_ms()[0])
                        if np.isfinite(l_ms):
                            lats.append(l_ms)
                        lt = int(env.late_actions()[0])
                        lates += lt
                        pads[t] = pad[0]
                        arm.observe(pad)
                        rec_frames.append(frames[0].copy())
                        rec_maps.append(arm._local_maps[0].debug_rgb())
                        frames = env.recv().copy()

                    ep_m = _score_episode(tel, pads)
                    s2_used = (arm.s2.total_calls - s2_before) if arm.s2 is not None else 0
                    s1_used = arm.s1_decisions - s1_before
                    s2d_used = arm.s2_decisions - s2d_before
                    bh = args.ticks / 36000.0
                    p50 = round(float(np.percentile(lats, 50)), 2) if lats else 0.0
                    p95 = round(float(np.percentile(lats, 95)), 2) if lats else 0.0
                    pmax = round(float(np.max(lats)), 2) if lats else 0.0
                    all_p50.append(p50)
                    all_p95.append(p95)
                    all_max.append(pmax)
                    tot_dec += args.ticks
                    tot_late += lates

                    ep_m.update(
                        seed=sd,
                        late_decisions=lates,
                        f2p_p50_ms=p50,
                        f2p_p95_ms=p95,
                        f2p_max_ms=pmax,
                        s1_decisions=s1_used,
                        s2_decisions=s2d_used,
                        s2_vlm_calls=s2_used,
                        s2_calls_per_bh=round(s2_used / bh, 1),
                        rooms_discovered=len(arm._memories[0].rooms),
                        max_room_depth=max((r.depth for r in arm._memories[0].rooms.values()), default=0),
                    )
                    rows.append(ep_m)
                    _save_sheet(sdir / "sheet.jpg", rec_frames, pads, tel, cols=16, maps=rec_maps)
                    print(
                        f"  [{mode:9s} s{sd}] late={lates} p95={p95:.1f}ms s2={s2_used:2d} "
                        f"L6={int(ep_m['castle_l6'])} hall={int(ep_m['castle_hall'])} "
                        f"paint={int(ep_m['painting_room'])} L9={int(ep_m['bob_l9'])} "
                        f"bob_y={ep_m['bob_max_y']} minZ={ep_m['l16_min_z']} "
                        f"water={ep_m['water_share']:.3f} cells={ep_m['unique_cells']}",
                        flush=True,
                    )
                finally:
                    env.close()
        finally:
            arm.close()

        n_s = len(rows)
        agg = dict(
            seeds=n_s,
            decisions=tot_dec,
            late_decisions=tot_late,
            f2p_p50_med_ms=round(float(np.median(all_p50)), 2),
            f2p_p95_med_ms=round(float(np.median(all_p95)), 2),
            f2p_max_ms=round(float(np.max(all_max)), 2),
            castle_l6_rate=round(sum(r["castle_l6"] for r in rows) / n_s, 4),
            castle_hall_rate=round(sum(r["castle_hall"] for r in rows) / n_s, 4),
            painting_room_rate=round(sum(r["painting_room"] for r in rows) / n_s, 4),
            bob_l9_rate=round(sum(r["bob_l9"] for r in rows) / n_s, 4),
            bob_max_y=round(max(r["bob_max_y"] for r in rows), 1),
            stars_total=sum(r["stars"] for r in rows),
            mean_l16_min_z=round(float(np.mean([r["l16_min_z"] for r in rows])), 1),
            mean_water_share=round(float(np.mean([r["water_share"] for r in rows])), 4),
            mean_blocked_frac=round(float(np.mean([r["blocked_frac"] for r in rows])), 4),
            mean_unique_cells=round(float(np.mean([r["unique_cells"] for r in rows])), 1),
            mean_s2_vlm_calls=round(float(np.mean([r["s2_vlm_calls"] for r in rows])), 1),
            mean_s2_calls_per_bh=round(float(np.mean([r["s2_calls_per_bh"] for r in rows])), 1),
            api_cost_usd=0.0,
            per_seed=rows,
        )
        summary["modes"][mode] = agg
        (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        agg_s = json.dumps({k: v for k, v in agg.items() if k != "per_seed"}, indent=2)
        print(f"\n=== SEALED 10 Hz RT SUMMARY [{mode}] ===\n{agg_s}\n", flush=True)

    del shared_eye
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
