from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import imageio.v3 as iio
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from couch.adapter.env_proto import run_realtime_episode
from couch.adapter.sm64_unified import Sm64RealtimeEnv, Sm64UnifiedEnv
from couch.brain.coach import make_contact_sheet, sample_episode_indices
from couch.brain.lumine_online import parse_sash_mtp_metrics
from couch.brain.lumine_s2 import EpisodicReflector, LumineS2Client, LumineStreamingActor
from couch.brain.value_critic import PixelOutcomeSense
from scripts.gate_a_nitrogen_audit import parse_seeds, summarize_sm64_eval


def _write_mp4(path: Path, frames: np.ndarray, hz: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(
        path,
        np.ascontiguousarray(frames, dtype=np.uint8),
        fps=max(1, int(round(hz))),
        plugin="pyav",
        codec="libx264",
        out_pixel_format="yuv420p",
    )
    return path


def _parse_fb(spec: str) -> tuple[int, int]:
    w_s, h_s = str(spec).lower().split("x", 1)
    return int(w_s.strip()), int(h_s.strip())


def _extended_sm64_reach(infos: list[dict[str, Any]], hz: float) -> dict[str, Any]:
    telem = summarize_sm64_eval(infos, hz=hz)
    levels = [int(d["level"]) for d in infos]
    xs = [float(d["x"]) for d in infos]
    ys = [float(d["y"]) for d in infos]
    zs = [float(d["z"]) for d in infos]
    king_x, king_z = 1636.0, -5567.0

    castle_xs = [x for lv, x in zip(levels, xs) if lv == 6]
    bob_pts = [(x, y, z) for lv, x, y, z in zip(levels, xs, ys, zs) if lv == 9]
    painting_room = bool((9 in levels) or any(x < -1900.0 for x in castle_xs))
    crossed_bridge = bool(any(x >= 1500.0 for x, _, _ in bob_pts))
    reached_mountain = bool(any(y >= 1600.0 for _, y, _ in bob_pts))
    reached_summit = bool(
        any(((x - king_x) ** 2 + (z - king_z) ** 2) ** 0.5 < 1500.0 and y > 4000.0 for x, y, z in bob_pts)
    )
    nearest_king = (
        round(min(((x - king_x) ** 2 + (z - king_z) ** 2) ** 0.5 for x, _, z in bob_pts), 1)
        if bob_pts
        else None
    )
    telem.update(
        {
            "entered_painting_room": painting_room,
            "crossed_bridge": crossed_bridge,
            "reached_mountain": reached_mountain,
            "reached_summit": reached_summit,
            "bob_max_x": round(max(x for x, _, _ in bob_pts), 1) if bob_pts else None,
            "bob_max_y": round(max(y for _, y, _ in bob_pts), 1) if bob_pts else None,
            "bob_min_z": round(min(z for _, _, z in bob_pts), 1) if bob_pts else None,
            "nearest_king": nearest_king,
        }
    )
    return telem


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate 0: Uncrippled Lumine 2 SASH streaming real-time SM64 evaluation")
    ap.add_argument("--seeds", default="3001..3008")
    ap.add_argument("--max-ticks", type=int, default=1200)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--ticks-per-query", type=int, default=2)
    ap.add_argument("--framebuffer", default="640x360", help="SM64 framebuffer WxH (default 640x360 16:9)")
    ap.add_argument("--mouse-dx-thresh", type=int, default=120)
    ap.add_argument("--mouse-dy-thresh", type=int, default=90)
    ap.add_argument("--lumine-url", default="http://127.0.0.1:8793")
    ap.add_argument("--sash-log", type=Path, default=None, help="Optional SASH jsonl log path for MTP acceptance reporting")
    ap.add_argument("--qwen-url", default="http://127.0.0.1:8792/v1/chat/completions")
    ap.add_argument(
        "--objective",
        default="Enter Princess Peach's Castle, enter the Bob-omb Battlefield painting, climb to the summit, and collect a Power Star.",
    )
    ap.add_argument("--reflect-lives", type=int, default=0, help="0 = strict sealed zero-shot test; >0 = cross-life SASH episodic reflection")
    ap.add_argument("--lockstep", action="store_true", help="Use lockstep env for reflection training runs; default is sealed RT")
    ap.add_argument("--sync", action="store_true", help="Force synchronous blocking Lumine calls (default: non-blocking async in RT)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    fb_w, fb_h = _parse_fb(args.framebuffer)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sheets_dir = out / "sheets"
    videos_dir = out / "videos"
    thoughts_dir = out / "thoughts"
    sheets_dir.mkdir(exist_ok=True)
    videos_dir.mkdir(exist_ok=True)
    thoughts_dir.mkdir(exist_ok=True)

    client = LumineS2Client(base_url=args.lumine_url, target_hw=(fb_h, fb_w))
    health = client.health()
    print("Lumine 2 health:", json.dumps(health), flush=True)

    hud_sense = PixelOutcomeSense("sm64", device=f"cuda:{args.gpu}")
    reflector = EpisodicReflector(qwen_url=args.qwen_url, test_mode=(args.reflect_lives <= 0)) if args.reflect_lives > 0 else None

    seeds = parse_seeds(args.seeds)
    results: list[dict[str, Any]] = []
    async_mode = (not args.sync) and (not args.lockstep)
    sash_log_start = len(args.sash_log.read_text(encoding="utf-8").splitlines()) if (args.sash_log and args.sash_log.exists()) else 0

    try:
        env = (
            Sm64UnifiedEnv(gpu=args.gpu, max_ticks=args.max_ticks, framebuffer=(fb_w, fb_h))
            if args.lockstep
            else Sm64RealtimeEnv(gpu=args.gpu, max_ticks=args.max_ticks, framebuffer=(fb_w, fb_h))
        )
        actor = LumineStreamingActor(
            client,
            env.spec,
            args.objective,
            ticks_per_query=args.ticks_per_query,
            async_mode=async_mode,
            mouse_dx_thresh=args.mouse_dx_thresh,
            mouse_dy_thresh=args.mouse_dy_thresh,
        )
        with env, actor:
            for idx, seed in enumerate(seeds):
                t0 = time.perf_counter()
                notes = list(reflector.notes) if reflector is not None else []
                actor.reset_episode(episodic_notes=notes)
                if args.reflect_lives <= 0 and "**Lessons from recent attempts**" in actor.system_prompt:
                    raise RuntimeError("H7 violation: sealed eval prompt must not contain Lessons block")
                ep = run_realtime_episode(env, actor, seed=seed, max_ticks=args.max_ticks, hz=args.hz)
                actor.stop_episode()
                wall_s = time.perf_counter() - t0
                frames = ep["frames"]
                infos = ep["eval_info"]

                telem = _extended_sm64_reach(infos, hz=args.hz)
                hud_det = hud_sense.score_episode_detailed(frames)
                hud = {
                    "objective_up": hud_det["objective_up"],
                    "progress_up": hud_det["progress_up"],
                    "hurt": hud_det["hurt"],
                    "deaths": hud_det["deaths"],
                    "text_box_frac": hud_det["text_box_frac"],
                }
                prog_arr = hud_det["progress_series"]
                obj_arr = hud_det["objective_series"]
                hud_diag = {
                    "stage_hud_frac": round(float(np.mean(hud_det["stage_hud_mask"])), 4) if len(frames) else 0.0,
                    "max_hud_progress_read": int(np.max(prog_arr)) if len(prog_arr) else -1,
                    "max_hud_obj_read": int(np.max(obj_arr)) if len(obj_arr) else -1,
                    "n_hud_prog_events": len(hud_det["prog_pos_ticks"]),
                    "n_hud_obj_events": len(hud_det["obj_pos_ticks"]),
                }
                astats = actor.stats()

                sheet_path = sheets_dir / f"seed_{seed}.png"
                s_idxs = sample_episode_indices(len(frames), num_frames=16)
                make_contact_sheet(
                    [frames[i] for i in s_idxs],
                    [f"#{k+1} t={i}" for k, i in enumerate(s_idxs)],
                    sheet_path,
                    cols=4,
                    scale=1.0,
                )
                video_path = videos_dir / f"seed_{seed}.mp4"
                _write_mp4(video_path, frames, hz=args.hz)

                thoughts_path = thoughts_dir / f"seed_{seed}.json"
                thoughts_path.write_text(
                    json.dumps(
                        {
                            "seed": seed,
                            "thoughts": [{"tick": t, "s": round(t / args.hz, 1), "thought": txt} for t, txt in actor.thoughts],
                            "stats": astats,
                            "sample_raw_outputs": actor.raw_outputs[:40],
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )

                lesson = ""
                if reflector is not None and (idx + 1) < len(seeds) and idx < args.reflect_lives:
                    hud_str = f"stars+={hud['objective_up']:.0f}, coins+={hud['progress_up']:.0f}, hurt={hud['hurt']:.0f}, deaths={hud['deaths']:.0f}"
                    lesson = reflector.reflect_on_sheet(
                        str(sheet_path),
                        args.objective,
                        env.spec.brief,
                        recent_thoughts=[t for _, t in actor.thoughts],
                        hud_summary=hud_str,
                    )

                rec = {
                    "seed": seed,
                    "wall_s": round(wall_s, 2),
                    "total_ticks": ep["total_ticks"],
                    "late_ticks": ep["late_ticks"],
                    "frame_to_action_ms": ep["frame_to_action_ms"],
                    **astats,
                    "sample_thoughts": actor.thoughts[:15],
                    "hud": hud,
                    "hud_diag": hud_diag,
                    "eval_only_telem": telem,
                    "lesson_after": lesson,
                    "sheet": str(sheet_path),
                    "video": str(video_path),
                    "thoughts_file": str(thoughts_path),
                }
                results.append(rec)
                print(
                    f"[seed={seed}] levels={telem['level_names']} castle={telem['entered_castle']} "
                    f"paint_rm={telem['entered_painting_room']} bob={telem['entered_bob']} "
                    f"bridge={telem['crossed_bridge']} mtn={telem['reached_mountain']} "
                    f"summit={telem['reached_summit']} stars={telem['max_stars']} "
                    f"water={telem['water_rate']:.3f} f2p_p50={ep['frame_to_action_ms']['median']:.1f}ms "
                    f"late={ep['late_ticks']}/{ep['total_ticks']} infer_p50={astats['lumine_infer_ms_p50']}ms "
                    f"thoughts={astats['n_thoughts']} unmap={astats['unmapped_key_rate']:.3f} "
                    f"cam={astats['cam_pulse_rate']:.3f} errs={astats['n_errors']}",
                    flush=True,
                )
    finally:
        hud_sense.close()
        client.close()

    mtp_summary: dict[str, Any] = {}
    if args.sash_log and args.sash_log.exists():
        parsed = parse_sash_mtp_metrics(args.sash_log, start_line=sash_log_start)
        if parsed.get("n_requests", 0) > 0:
            mtp_summary = {k: v for k, v in parsed.items() if k != "next_line"}

    total_ticks = sum(r["total_ticks"] for r in results)
    late_ticks = sum(r["late_ticks"] for r in results)
    n_s = max(1, len(results))
    summary = {
        "framebuffer": f"{fb_w}x{fb_h}",
        "async_mode": async_mode,
        "mouse_dx_thresh": args.mouse_dx_thresh,
        "mouse_dy_thresh": args.mouse_dy_thresh,
        "server_health": health,
        "sash_mtp_summary": mtp_summary,
        "n_seeds": len(results),
        "castle_rate": sum(1 for r in results if r["eval_only_telem"]["entered_castle"]) / n_s,
        "painting_room_rate": sum(1 for r in results if r["eval_only_telem"]["entered_painting_room"]) / n_s,
        "bob_rate": sum(1 for r in results if r["eval_only_telem"]["entered_bob"]) / n_s,
        "bridge_rate": sum(1 for r in results if r["eval_only_telem"]["crossed_bridge"]) / n_s,
        "mountain_rate": sum(1 for r in results if r["eval_only_telem"]["reached_mountain"]) / n_s,
        "summit_rate": sum(1 for r in results if r["eval_only_telem"]["reached_summit"]) / n_s,
        "star_rate": sum(1 for r in results if r["eval_only_telem"]["max_stars"] > 0) / n_s,
        "mean_water": round(float(np.mean([r["eval_only_telem"]["water_rate"] for r in results])), 4) if results else 0.0,
        "total_ticks": total_ticks,
        "late_ticks": late_ticks,
        "f2p_median_ms": round(float(np.median([r["frame_to_action_ms"]["median"] for r in results])), 2) if results else 0.0,
        "f2p_p95_ms": round(float(np.max([r["frame_to_action_ms"]["p95"] for r in results])), 2) if results else 0.0,
        "f2p_max_ms": round(float(np.max([r["frame_to_action_ms"]["max"] for r in results])), 2) if results else 0.0,
        "mean_unmapped_key_rate": round(float(np.mean([r["unmapped_key_rate"] for r in results])), 4) if results else 0.0,
        "mean_cam_pulse_rate": round(float(np.mean([r["cam_pulse_rate"] for r in results])), 4) if results else 0.0,
        "test_cost_usd": 0.0,
        "episodes": results,
    }
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
