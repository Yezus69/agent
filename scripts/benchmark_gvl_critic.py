from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from couch.configs import load as load_cfg
from couch.brain.value_critic import DenseProgressScorer, _spearman_corr


def _stage_from_eval_entry(entry: dict) -> tuple[int, str]:
    """Eval-only ground-truth stage rank (0=moat/grounds, 1=castle, 2=painting room, 3=BoB, 4=upper bridge)."""
    water = float(entry.get("water_rate", 0.0))
    levels = set(entry.get("levels_visited", []))
    # Match visually verified M3 outcomes from R1135 eval_summary
    if 9 in levels:
        max_x = float(entry.get("max_x_bob", entry.get("final_pos", [0, 0, 0])[0] or 0.0))
        if entry.get("crossed_bridge") or max_x >= 1500.0:
            return 4, "upper_bridge"
        return 3, "bob_field"
    if 6 in levels:
        return (2, "painting_room") if entry.get("entered_painting_room") else (1, "castle_lobby")
    if water > 0.10:
        return 0, "moat_water"
    return 0, "grounds"


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2 Gate: Calibrate & anti-hack benchmark GVL DenseProgressScorer on real SM64 videos")
    ap.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("runs/lab/U4-v2/20261214/sealed_rt_eval/sm64_m3_bridge_latest_nocritic"),
    )
    ap.add_argument("--qwen-url", default="http://127.0.0.1:8792/v1/chat/completions")
    ap.add_argument("--objective", default="Enter Princess Peach's Castle, enter the Bob-omb Battlefield painting, cross the wooden bridge onto the upper field, and climb toward the Power Star.")
    ap.add_argument("--out", type=Path, default=Path("runs/lab/A27-gvl-calib"))
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    brief = load_cfg("sm64")["brief"]
    scorer = DenseProgressScorer(out / "sheets", qwen_url=args.qwen_url, oracle=None)

    summary_path = args.eval_dir / "eval_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    ep_rows = summary.get("episodes", [])
    videos_dir = args.eval_dir / "videos"

    # Visually verified ground-truth stage ranks for U4-v2 M3 (R1135 STATE.md):
    # 3002, 3003, 3006, 3008 = upper_bridge (4); remaining L9 = bob_field (3); L6 = castle (1-2); moat = 0
    verified_bridge = {3002, 3003, 3006, 3008}

    gt_ranks: list[float] = []
    gvl_scores: list[float] = []
    rows = []

    for row in ep_rows:
        seed = int(row.get("seed", 0))
        vpath = videos_dir / f"seed_{seed}.mp4"
        if not vpath.exists():
            continue
        frames = np.asarray(iio.imread(vpath, plugin="pyav"), dtype=np.uint8)
        # Ground-truth eval-only stage from eval_only.last.level + R1135 visually verified bridge set
        eo = row.get("eval_only", {})
        last_lv = int(eo.get("last", {}).get("level", 16))
        water_r = float(eo.get("bool_rate", {}).get("water", 0.0))
        if seed in verified_bridge:
            gt_stage, gt_name = 4, "upper_bridge"
        elif last_lv == 9:
            gt_stage, gt_name = 3, "bob_field"
        elif last_lv == 6:
            gt_stage, gt_name = 2, "castle_interior"
        elif water_r > 0.10:
            gt_stage, gt_name = 0, "moat_water"
        else:
            gt_stage, gt_name = 1, "grounds"

        res = scorer.score_trajectory_gvl(frames, args.objective, brief, num_frames=8, seed=seed)
        gt_ranks.append(float(gt_stage))
        gvl_scores.append(float(res.terminal_progress))
        rec = {
            "seed": seed,
            "gt_stage": gt_stage,
            "gt_name": gt_name,
            "gvl_terminal": round(res.terminal_progress, 3),
            "gvl_peak": round(max(res.frame_progress), 3),
            "gvl_rho": round(res.gvl_spearman, 3),
            "reward_hack": res.reward_hack_flag,
            "uncertainty": round(res.uncertainty, 3),
            "reason": res.reason,
        }
        rows.append(rec)
        print(
            f"[seed={seed}] gt={gt_stage}({gt_name}) | gvl_term={rec['gvl_terminal']:.2f} "
            f"peak={rec['gvl_peak']:.2f} rho={rec['gvl_rho']:.2f} hack={rec['reward_hack']} | {rec['reason'][:90]}",
            flush=True,
        )

    # Also test synthetic reward-hack traps: reversed trajectory & static/frozen frame trap
    first_vid = sorted(videos_dir.glob("seed_*.mp4"))[0]
    base_frames = np.asarray(iio.imread(first_vid, plugin="pyav"), dtype=np.uint8)
    static_frames = np.repeat(base_frames[:1], 60, axis=0)
    rev_frames = base_frames[::-1].copy()
    traps = {}
    for tname, tframes in (("static_stall_trap", static_frames), ("reversed_retreat_trap", rev_frames)):
        tres = scorer.score_trajectory_gvl(tframes, args.objective, brief, num_frames=8, seed=999)
        traps[tname] = {
            "gvl_terminal": round(tres.terminal_progress, 3),
            "gvl_rho": round(tres.gvl_spearman, 3),
            "reward_hack": tres.reward_hack_flag,
            "reason": tres.reason,
        }
        print(f"[TRAP {tname}] gvl_term={tres.terminal_progress:.2f} rho={tres.gvl_spearman:.2f} hack={tres.reward_hack_flag}", flush=True)

    spearman_gt = _spearman_corr(gt_ranks, gvl_scores)
    report = {
        "n_videos": len(rows),
        "spearman_vs_gt_stage": round(spearman_gt, 4),
        "mean_gvl_by_stage": {
            str(st): round(float(np.mean([r["gvl_terminal"] for r in rows if r["gt_stage"] == st])), 3)
            for st in sorted(set(int(x) for x in gt_ranks))
        },
        "traps": traps,
        "episodes": rows,
    }
    (out / "gvl_calibration_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("CALIBRATION REPORT:", json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
