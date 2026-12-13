"""Live SM64 falsification suite for frozen goal_attainment_v4 + LifeLatchedGoalTracker.

Zero weight/threshold changes to v4, zero savestates (H4), zero telemetry (H1), fresh mod-65536-disjoint seeds.
Runs 36 independent power-on launches (4 arms x 9 bodies, ~280 ticks post-onset) online with ZERO 2 GB RGB files:
  - Arm 0 (normal_r0):        Unmodified R0 baseline + stride=1 vs stride=2 vs stride=3 exact agreement check
  - Arm 1 (return_oscillate): After first durable crossing + 25t, forces real walk-back & back-and-forth oscillation;
                              measures unlatched re-entry rate vs life-long latch (must be 0 repeats & 0 post-latch elig)
  - Arm 2 (slow_stutter):     Periodic neutral-stick pauses (8t/20t) during approach to test slow-crossing recall
  - Arm 3 (edge_fall_disturb):Randomized lateral stick pushes to provoke real bridge-edge falls & recoveries;
                              compares raw hold=3 vs durable 1.8s latch on the exact same live falls.
Saves full 8-frame contact sheets for ALL 36 launches (every hit AND every miss) for visual audit.
"""

from __future__ import annotations

import argparse
import json
import importlib
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from couch import adapter
from couch.adapter.base import STICK
from couch.brain.goal_attainment import GoalAttainmentDetector
from couch.brain.goal_latch import LifeLatchedGoalTracker
from couch.brain.transition_bank import FineVisualEncoder
from scripts.collect_fresh_cal import _collect_all_used_mod65536_seeds, _draw_disjoint_seeds

ROOT = Path("/home/yezus/agent")
ARM_NAMES = ("normal_r0", "return_oscillate", "slow_stutter", "edge_fall_disturb")


def _render_arm_sheet(
    arm_name: str,
    bodies: list[int],
    strips: dict[int, list[tuple[int, np.ndarray]]],
    meta_by_b: dict[int, str],
    out_path: Path,
):
    cw, ch = 128, 96
    cols = 8
    rows = len(bodies)
    im = Image.new("RGB", (cw * cols, (ch + 16) * rows), (16, 16, 16))
    dr = ImageDraw.Draw(im)
    for ri, b in enumerate(bodies):
        y0 = ri * (ch + 16)
        dr.text((4, y0 + 2), f"b{b:02d} {meta_by_b[b]}", fill=(210, 240, 255))
        frames = strips[b]
        if not frames:
            continue
        idxs = np.linspace(0, len(frames) - 1, min(cols, len(frames))).round().astype(int)
        for ci, fi in enumerate(idxs):
            tk, fr = frames[fi]
            im.paste(Image.fromarray(fr).resize((cw, ch)), (ci * cw, y0 + 16))
            dr.text((ci * cw + 2, y0 + 18), f"t={tk}", fill=(255, 255, 100))
    im.save(out_path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", type=Path, default=ROOT / "runs/lab/C1-effects/20261212/goal_attainment_v4")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "runs/lab/G7-practice/20261212/guarded/latest.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/lab/C1-effects/20261212/falsify_latch_v4")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--post-onset-ticks", type=int, default=280)
    ap.add_argument("--max-ticks", type=int, default=1900)
    ap.add_argument("--shards", type=int, default=3)
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    seen = _collect_all_used_mod65536_seeds([ROOT / "runs/lab/C1-effects", ROOT / "runs/lab/G7-practice", ROOT / "runs/lab/G6-traverse"])
    seed = _draw_disjoint_seeds(seen, count=1, n_bodies=36, rng_seed=20261277)[0]
    print(f"[falsify_latch] drew brand-new mod-65536 disjoint seed={seed} (prior={len(seen)})", flush=True)

    det = GoalAttainmentDetector.load(args.bank)
    enc = FineVisualEncoder(device=device)
    n = 36
    # Three simultaneous online trackers sharing ONE encode_batch per tick (ZERO handwritten duration threshold!)
    tr1 = LifeLatchedGoalTracker(det, enc, num_bodies=n, stride=1)
    tr2 = LifeLatchedGoalTracker(det, enc, num_bodies=n, stride=2)
    tr3 = LifeLatchedGoalTracker(det, enc, num_bodies=n, stride=3)

    # Also track raw hold=3 hits AND unlatched re-entry after dipping below 0.35 (for quantitative contrast!)
    raw3_ever = np.zeros(n, dtype=bool)
    raw3_first_t = np.full(n, -1, dtype=np.int32)
    latched_events_cnt = np.zeros(n, dtype=np.int32)
    post_latch_dec_elig = np.full(n, -1, dtype=np.int32)  # -1=not tested, 0=blocked(good), 1=leaked(bad)
    unlatched_reentries = np.zeros(n, dtype=np.int32)
    dipped_after_latch = np.zeros(n, dtype=bool)
    in_reentry_run = np.zeros(n, dtype=np.int32)
    reentry_counted_cur = np.zeros(n, dtype=bool)

    arm_of = np.array([b // 9 for b in range(n)], dtype=np.int32)  # 0..3
    rng = np.random.default_rng(seed)
    dist_start = rng.integers(45, 130, size=n)
    dist_dur = rng.integers(6, 13, size=n)
    dist_cells = rng.choice([STICK["right"], STICK["left"], STICK["forward_right"], STICK["back_right"]], size=n)

    game = adapter.game("sm64")
    mod = importlib.import_module("couch.brain.continuation")
    player = mod.ContinuationArm(ckpt=str(args.ckpt), buttons=game.BUTTONS, allowed=game.ACTION_MASK, device="cpu", seed=seed)
    player.reset(n)

    onset = np.full(n, -1, dtype=np.int32)
    pre_onset_latches = np.zeros(n, dtype=bool)
    return_start = np.full(n, -1, dtype=np.int32)
    done = np.zeros(n, dtype=bool)
    strips: dict[int, list[tuple[int, np.ndarray]]] = {b: [] for b in range(n)}
    f_acc2 = np.zeros(n, dtype=bool)
    f_acc3 = np.zeros(n, dtype=bool)

    env = game.fleet(n, args.out / "sims", seed, rt=False, gpus=(args.gpu,), shards=args.shards)
    try:
        frame = env.initial_frames()
        first_cur = np.ones(n, dtype=bool)
        for t in range(args.max_ticks):
            # Shared single GPU visual encode per tick -> feed stride=1, 2, 3 trackers bit-identically!
            probs, q_cpu, bad = tr1._encode_flat(frame, batch_size=64)
            q_dev = q_cpu.to(device)
            o1 = tr1._apply_step(probs, q_dev, bad, first_cur, dt=1)
            f_acc2 |= first_cur
            f_acc3 |= first_cur
            if t % 2 == 0:
                tr2._apply_step(probs, q_dev, bad, f_acc2, dt=2)
                f_acc2[:] = False
            if t % 3 == 0:
                tr3._apply_step(probs, q_dev, bad, f_acc3, dt=3)
                f_acc3[:] = False

            # Track raw hold=3 vs durable latch + post-latch unlatched re-entries (goal_00 = idx 0)
            p0 = probs[:, 0]
            st0 = o1["state_hit"][:, 0]
            fresh0 = o1["fresh_latch"][:, 0]
            lat0 = o1["latched_life"][:, 0]
            latched_events_cnt += fresh0.astype(np.int32)
            pre_onset_latches |= fresh0 & (onset < 0)

            new_raw = st0 & (~raw3_ever) & (tr1.min_p_seen[:, 0] < det.pre_max_prob) & (o1["anc_cos"] < det.max_anchor_cos)
            raw3_first_t = np.where(new_raw, t, raw3_first_t)
            raw3_ever |= new_raw

            # For Arm 1 (return_oscillate): trigger return-trip + mark_decision() 25t after first latch!
            for b in range(n):
                if lat0[b]:
                    if p0[b] < det.pre_max_prob and (not bad[b]):
                        dipped_after_latch[b] = True
                        reentry_counted_cur[b] = False
                        in_reentry_run[b] = 0
                    elif dipped_after_latch[b] and (p0[b] >= tr1.tau[0, 0]) and (not bad[b]):
                        in_reentry_run[b] += 1
                        if in_reentry_run[b] >= 3 and not reentry_counted_cur[b]:
                            unlatched_reentries[b] += 1
                            reentry_counted_cur[b] = True
                    else:
                        in_reentry_run[b] = 0

                if arm_of[b] == 1 and lat0[b] and return_start[b] < 0:
                    lt = int(tr1.first_latch_tick[b, 0])
                    if t >= lt + 25:
                        return_start[b] = t
                        m_b = np.zeros(n, dtype=bool); m_b[b] = True
                        el_b = tr1.mark_decision(m_b)
                        post_latch_dec_elig[b] = int(bool(el_b[b, 0]))

            request = player.act(frame, first_cur.copy())
            request[:, 1:] *= game.ACTION_MASK
            onset[(onset < 0) & getattr(player, "arrived")] = t

            exec_pad = request.copy()
            for b in range(n):
                if onset[b] < 0 or done[b]:
                    if done[b]:
                        exec_pad[b] = 0; exec_pad[b, 0] = STICK["center"]
                    continue
                age = t - onset[b]
                # Save compact thumbnail every 14 ticks post-onset for visual audit of EVERY launch!
                if age >= 0 and age % 14 == 0:
                    strips[b].append((int(t), frame[b].copy()))

                if arm_of[b] == 1 and return_start[b] >= 0:
                    # Force real walk-back (24t back) then oscillate forward (24t forward) repeatedly!
                    cyc = (t - return_start[b]) % 48
                    exec_pad[b] = 0
                    exec_pad[b, 0] = STICK["back"] if cyc < 24 else STICK["forward"]
                elif arm_of[b] == 2:
                    # Half (b=18..22): slow stutter crossing (neutral 8t/20t); Half (b=23..26): fast sprint/jump crossing!
                    if b <= 22:
                        if 30 <= age <= 260 and (age % 20) < 8:
                            exec_pad[b] = 0; exec_pad[b, 0] = STICK["center"]
                    else:
                        if 60 <= age <= 160 and (age % 12) < 3:
                            # Inject A-jump while keeping R0's stick direction to test fast crossing run lengths!
                            exec_pad[b, 1 + game.BUTTONS.index("A")] = 1
                elif arm_of[b] == 3:
                    # Lateral push during approach to trigger real bridge-edge falls & recoveries
                    if dist_start[b] <= age < dist_start[b] + dist_dur[b]:
                        exec_pad[b] = 0; exec_pad[b, 0] = int(dist_cells[b])

                # Extend Arm 1 if return-trip is still in progress so Mario actually completes walk-back/oscillation!
                limit = args.post_onset_ticks + (120 if (arm_of[b] == 1 and return_start[b] >= 0) else 0)
                if age >= limit:
                    done[b] = True
                    strips[b].append((int(t), frame[b].copy()))

            if done.all():
                break
            frame = env.step(exec_pad)
            first_cur = env.dones()
            if hasattr(player, "observe"):
                player.observe(exec_pad.copy())
    finally:
        env.close()

    # Build summary + render contact sheets for ALL 4 arms (all 36 launches!)
    lat1 = tr1.latched_life[:, 0]
    lat2 = tr2.latched_life[:, 0]
    lat3 = tr3.latched_life[:, 0]
    summary = {
        "seed": int(seed),
        "pre_onset_false_latches": int(pre_onset_latches.sum()),
        "stride_agreement_all36": {
            "s1_vs_s2_exact": int((lat1 == lat2).sum()),
            "s1_vs_s3_exact": int((lat1 == lat3).sum()),
            "s1_latched": int(lat1.sum()),
            "s2_latched": int(lat2.sum()),
            "s3_latched": int(lat3.sum()),
        },
        "arms": {},
        "wall_s": round(time.time() - t0, 2),
    }

    print("\n=== LIVE SM64 FALSIFICATION RESULTS (v4 goal_00 + LifeLatchedGoalTracker) ===", flush=True)
    for ai, aname in enumerate(ARM_NAMES):
        bs = [b for b in range(n) if arm_of[b] == ai]
        raw_k = int(raw3_ever[bs].sum())
        lat1_k = int(lat1[bs].sum())
        lat2_k = int(lat2[bs].sum())
        lat3_k = int(lat3[bs].sum())
        max_ev = int(latched_events_cnt[bs].max())
        re_sum = int(unlatched_reentries[bs].sum())
        tested_dec = [int(post_latch_dec_elig[b]) for b in bs if post_latch_dec_elig[b] >= 0]
        leaked_dec = sum(tested_dec)
        summary["arms"][aname] = {
            "n": len(bs),
            "raw_hold3_hits": raw_k,
            "latched_s1": lat1_k,
            "latched_s2": lat2_k,
            "latched_s3": lat3_k,
            "max_latch_events_per_life": max_ev,
            "post_latch_mark_decision_leaked": f"{leaked_dec}/{len(tested_dec)}",
            "unlatched_reentries_after_dip": re_sum,
            "per_body": [
                {
                    "b": b,
                    "raw3_t": int(raw3_first_t[b]),
                    "latch_s1_t": int(tr1.first_latch_tick[b, 0]),
                    "latch_s2_t": int(tr2.first_latch_tick[b, 0]),
                    "latch_s3_t": int(tr3.first_latch_tick[b, 0]),
                    "run_ticks_s1": int(tr1.latch_run_ticks[b, 0]),
                    "censored_s1": bool(tr1.latch_run_open[b, 0]),
                    "events": int(latched_events_cnt[b]),
                    "unlatched_reentries": int(unlatched_reentries[b]),
                    "post_latch_elig": int(post_latch_dec_elig[b]),
                }
                for b in bs
            ],
        }
        print(
            f"  {aname:18s}: raw3={raw_k}/9 | latch(s1/s2/s3)={lat1_k}/{lat2_k}/{lat3_k} | "
            f"max_ev/life={max_ev} | post_latch_elig_leak={leaked_dec}/{len(tested_dec)} | unlatched_reentries={re_sum}",
            flush=True,
        )
        meta_b = {
            b: (
                f"{aname} s1={tr1.first_latch_tick[b,0]} run={tr1.latch_run_ticks[b,0]}{'*' if tr1.latch_run_open[b,0] else ''} "
                f"s2={tr2.first_latch_tick[b,0]} s3={tr3.first_latch_tick[b,0]} "
                f"ev={latched_events_cnt[b]} re={unlatched_reentries[b]}"
            )
            for b in bs
        }
        _render_arm_sheet(aname, bs, strips, meta_b, args.out / f"arm{ai}_{aname}.jpg")

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Stride exact agreement (36 bodies): s1==s2 {summary['stride_agreement_all36']['s1_vs_s2_exact']}/36, s1==s3 {summary['stride_agreement_all36']['s1_vs_s3_exact']}/36 ({summary['wall_s']}s)")


if __name__ == "__main__":
    main()
