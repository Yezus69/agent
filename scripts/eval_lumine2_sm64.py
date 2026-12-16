from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import imageio.v3 as iio
import numpy as np

from couch.adapter.env_proto import run_realtime_episode
from couch.adapter.sm64_unified import Sm64RealtimeEnv, Sm64UnifiedEnv
from couch.brain.coach import make_contact_sheet, sample_episode_indices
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1: Lumine 2 SASH streaming real-time SM64 evaluation")
    ap.add_argument("--seeds", default="3001..3006")
    ap.add_argument("--max-ticks", type=int, default=600)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--ticks-per-query", type=int, default=2)
    ap.add_argument("--lumine-url", default="http://127.0.0.1:8793")
    ap.add_argument("--qwen-url", default="http://127.0.0.1:8792/v1/chat/completions")
    ap.add_argument("--objective", default="Explore Princess Peach's Castle, enter a course painting, and collect a Power Star.")
    ap.add_argument("--reflect-lives", type=int, default=0, help="0 = strict sealed zero-shot test; >0 = cross-life SASH episodic reflection")
    ap.add_argument("--lockstep", action="store_true", help="Use lockstep env for reflection training runs; default is sealed RT")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sheets_dir = out / "sheets"
    videos_dir = out / "videos"
    sheets_dir.mkdir(exist_ok=True)
    videos_dir.mkdir(exist_ok=True)

    client = LumineS2Client(base_url=args.lumine_url)
    health = client.health()
    print("Lumine 2 health:", json.dumps(health), flush=True)

    hud_sense = PixelOutcomeSense("sm64", device=f"cuda:{args.gpu}")
    reflector = EpisodicReflector(qwen_url=args.qwen_url, test_mode=(args.reflect_lives <= 0)) if args.reflect_lives > 0 else None

    seeds = parse_seeds(args.seeds)
    results: list[dict[str, Any]] = []

    try:
        env = (
            Sm64UnifiedEnv(gpu=args.gpu, max_ticks=args.max_ticks)
            if args.lockstep
            else Sm64RealtimeEnv(gpu=args.gpu, max_ticks=args.max_ticks)
        )
        actor = LumineStreamingActor(
            client,
            env.spec,
            args.objective,
            ticks_per_query=args.ticks_per_query,
        )
        with env:
            for idx, seed in enumerate(seeds):
                t0 = time.perf_counter()
                notes = list(reflector.notes) if reflector is not None else []
                actor.reset_episode(episodic_notes=notes)
                ep = run_realtime_episode(env, actor, seed=seed, max_ticks=args.max_ticks, hz=args.hz)
                wall_s = time.perf_counter() - t0
                frames = ep["frames"]
                infos = ep["eval_info"]

                telem = summarize_sm64_eval(infos, hz=args.hz)
                hud = hud_sense.score_episode(frames)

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

                lesson = ""
                if reflector is not None and (idx + 1) < len(seeds):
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
                    "lumine_infer_ms_p50": round(float(np.median(actor.latencies_ms)), 2) if actor.latencies_ms else 0.0,
                    "lumine_infer_ms_p95": round(float(np.percentile(actor.latencies_ms, 95)), 2) if actor.latencies_ms else 0.0,
                    "n_queries": len(actor.latencies_ms),
                    "n_thoughts": len(actor.thoughts),
                    "n_errors": len(actor.errors),
                    "sample_thoughts": actor.thoughts[:10],
                    "hud": {k: v for k, v in hud.items() if k != "rewards"},
                    "eval_only_telem": telem,
                    "lesson_after": lesson,
                    "sheet": str(sheet_path),
                    "video": str(video_path),
                }
                results.append(rec)
                print(
                    f"[seed={seed}] levels={telem['level_names']} castle={telem['entered_castle']} "
                    f"bob={telem['entered_bob']} stars={telem['max_stars']} water={telem['water_rate']:.3f} "
                    f"p50={rec['lumine_infer_ms_p50']}ms thoughts={rec['n_thoughts']} errs={rec['n_errors']}",
                    flush=True,
                )
    finally:
        hud_sense.close()
        client.close()

    summary = {
        "n_seeds": len(results),
        "castle_rate": sum(1 for r in results if r["eval_only_telem"]["entered_castle"]) / max(1, len(results)),
        "bob_rate": sum(1 for r in results if r["eval_only_telem"]["entered_bob"]) / max(1, len(results)),
        "star_rate": sum(1 for r in results if r["eval_only_telem"]["max_stars"] > 0) / max(1, len(results)),
        "mean_water": float(np.mean([r["eval_only_telem"]["water_rate"] for r in results])) if results else 0.0,
        "test_cost_usd": 0.0,
        "episodes": results,
    }
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
