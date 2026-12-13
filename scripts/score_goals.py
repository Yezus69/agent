"""Blind pure-pixel (H1/H6) causal goal attainment scorer CLI (goal_attainment_v1).

Reads ONLY:
  FOLDER/rgb.npy          uint8 [T+1, N, H, W, 3]
  FOLDER/transitions.npz  ONLY first [T+1, N] bool
Writes:
  FOLDER/goal_hits.npy    bool [T+1, N, M] (fresh causal attainment hits with temporal-order verification)
  FOLDER/goal_state.npy   bool [T+1, N, M] (causal held state hits)
  FOLDER/goal_elig3.npy   bool [N, M]      (causal index-3 eligibility mask)
  FOLDER/goal_meta.json   detector sha256, keys, summary counts, wall time
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from couch.brain.goal_attainment import GoalAttainmentDetector
from couch.brain.goal_latch import LifeLatchedGoalTracker
from couch.brain.transition_bank import FineVisualEncoder


def _expand(paths: list[Path], skip_existing: bool = False, marker: str = "goal_hits.npy", require_tr: bool = True) -> list[Path]:
    out = []
    for p in paths:
        if (p / "rgb.npy").exists() and ((not require_tr) or (p / "transitions.npz").exists()):
            if not (skip_existing and (p / marker).exists()):
                out.append(p)
        else:
            for d in sorted(p.glob("batch*")):
                if (d / "rgb.npy").exists() and ((not require_tr) or (d / "transitions.npz").exists()):
                    if not (skip_existing and (d / marker).exists()):
                        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, nargs="+", required=True)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--anchor-tick", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--life-latch", action="store_true", help="Streaming O(batch)-RAM full-life latch mode (frozen v4 hold_frames)")
    ap.add_argument("--stride", type=int, default=1, help="Frame sampling stride in --life-latch mode (e.g. 1, 2, 3)")
    ap.add_argument("--decision-tick", type=int, default=-1, help="Optional decision tick >=0 to snapshot anchor/elig")
    ap.add_argument("--watch-total", type=int, default=0, help="If >0, keep watching --input dirs until N total folders are scored")
    ap.add_argument("--poll-seconds", type=float, default=3.0, help="Poll interval when --watch-total > 0")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    det = GoalAttainmentDetector.load(args.bank)
    enc = FineVisualEncoder(device=device)
    marker = "goal_latched.npz" if args.life_latch else "goal_hits.npy"

    def _count_done() -> int:
        cnt = 0
        for p in args.input:
            if (p / marker).exists():
                cnt += 1
            elif p.exists():
                cnt += sum(1 for d in p.glob("batch*") if (d / marker).exists())
        return cnt

    while True:
        folders = _expand(args.input, skip_existing=args.skip_existing, marker=marker, require_tr=(not args.life_latch))
        if not folders:
            done_n = _count_done()
            if args.watch_total > 0 and done_n < args.watch_total:
                time.sleep(args.poll_seconds)
                continue
            if args.watch_total == 0:
                print("[score_goals] nothing new to score.", flush=True)
            else:
                print(f"[score_goals] watch complete: {done_n}/{args.watch_total} folders scored.", flush=True)
            return

        for fld in folders:
            t0 = time.time()
            tr_path = fld / "transitions.npz"
            try:
                if tr_path.exists():
                    with np.load(tr_path) as tr:
                        first = np.asarray(tr["first"], dtype=bool)
                else:
                    if not args.life_latch:
                        continue
                    rgb_tmp = np.load(fld / "rgb.npy", mmap_mode="r")
                    first = np.zeros(rgb_tmp.shape[:2], dtype=bool)
                    first[0] = True
                rgb = np.load(fld / "rgb.npy", mmap_mode="r")
            except Exception as e:
                if args.watch_total > 0:
                    print(f"[score_goals] waiting on {fld.name} ({e})", flush=True)
                    time.sleep(args.poll_seconds)
                    continue
                raise

            if args.life_latch:
                tracker = LifeLatchedGoalTracker(det, enc, num_bodies=rgb.shape[1], stride=args.stride)
                dtick = args.decision_tick if args.decision_tick >= 0 else None
                res = tracker.score_sequence(rgb, first, decision_tick=dtick, batch_size=args.batch_size)
                tmp_npz = fld / "goal_latched.tmp.npz"
                np.savez_compressed(
                    tmp_npz,
                    sample_ticks=res["sample_ticks"],
                    fresh_events=res["fresh_events"],
                    state_events=res["state_events"],
                    latched_life=res["latched_life"],
                    first_latch_tick=res["first_latch_tick"],
                    latch_run_ticks=res["latch_run_ticks"],
                    latch_run_censored=res["latch_run_censored"],
                    ever_seen_state=res["ever_seen_state"],
                    elig_decision=res["elig_decision"],
                )
                tmp_npz.replace(fld / "goal_latched.npz")
                meta = {
                    "mode": "life_latch",
                    "detector_dir": str(args.bank),
                    "detector_sha256": det.meta.get("detector_sha256", ""),
                    "goal_keys": det.goal_keys,
                    "rgb_shape": list(rgb.shape),
                    "stride": args.stride,
                    "hold_steps": tracker.hold_steps,
                    "decision_tick": dtick,
                    "latched_total": {k: int(res["latched_life"][:, i].sum()) for i, k in enumerate(det.goal_keys)},
                    "wall_s": round(time.time() - t0, 2),
                }
                (fld / "goal_latched_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
                print(
                    f"[score_goals:life_latch s={args.stride}] {fld.parent.name}/{fld.name} latched={meta['latched_total']} ({meta['wall_s']}s)",
                    flush=True,
                )
                continue

            res = det.score_rollout(rgb, first, enc, anchor_tick=args.anchor_tick, batch_size=args.batch_size)
            gh = res["attain_hits"]
            gs = res["state_hits"]
            el = res["elig_anchor"]
            assert gh.shape == (rgb.shape[0], rgb.shape[1], det.num_goals) and gh.dtype == np.bool_
            # Atomic write order: state & elig first, then goal_hits.npy last so readers never see partial outputs!
            for fn, arr in (("goal_state.npy", gs), ("goal_elig3.npy", el), ("goal_hits.npy", gh)):
                tmp_p = fld / f".{fn}.tmp.npy"
                np.save(tmp_p, arr)
                tmp_p.replace(fld / fn)
            meta = {
                "detector_dir": str(args.bank),
                "detector_sha256": det.meta.get("detector_sha256", ""),
                "goal_keys": det.goal_keys,
                "shape": list(gh.shape),
                "anchor_tick": args.anchor_tick,
                "blind_inputs_only": ["rgb.npy", "transitions.npz:first"],
                "elig_at_anchor": {k: int(el[:, i].sum()) for i, k in enumerate(det.goal_keys)},
                "launches_attained": {k: int(gh[args.anchor_tick + 1 :, :, i].any(axis=0).sum()) for i, k in enumerate(det.goal_keys)},
                "wall_s": round(time.time() - t0, 2),
            }
            tmp_m = fld / ".goal_meta.tmp.json"
            tmp_m.write_text(json.dumps(meta, indent=2) + "\n")
            tmp_m.replace(fld / "goal_meta.json")
            print(
                f"[score_goals] {fld.parent.name}/{fld.name} attained={meta['launches_attained']} ({meta['wall_s']}s)",
                flush=True,
            )
        if args.watch_total <= 0:
            break


if __name__ == "__main__":
    main()
