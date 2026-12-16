from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import imageio.v3 as iio
import numpy as np

from couch.adapter.env_proto import run_realtime_episode
from couch.adapter.sm64_unified import Sm64RealtimeEnv
from couch.brain.coach import make_contact_sheet, sample_episode_indices
from couch.brain.dual_agent import DualRateAgent, FamiliarityGate
from couch.brain.lumine_s2 import LumineS2Client, LumineStreamingActor, TacticalDirector
from couch.brain.nitrogen_s1 import ConditionedNitroGenS1, GoalTextEncoder
from couch.brain.value_critic import PixelOutcomeSense
from scripts.gate_a_nitrogen_audit import parse_seeds, summarize_sm64_eval


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    ap = argparse.ArgumentParser(description="Sealed Real-Time Evaluator for 2027 Dual-Rate Embodied Agent (H1-H7 strict)")
    ap.add_argument("--mode", choices=("s1_only", "dual_async", "dual_gated", "dual_fused", "s2_only"), default="dual_async")
    ap.add_argument("--adapter-ckpt", type=Path, default=None, help="Trained NitroGen-S1 RECAP/ReinFlow adapter checkpoint")
    ap.add_argument("--seeds", default="3001..3012")
    ap.add_argument("--max-ticks", type=int, default=740)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cfg-scale", type=float, default=1.5)
    ap.add_argument("--exec-steps", type=int, default=1)
    ap.add_argument("--steps-per-tick", type=int, default=3)
    ap.add_argument("--lumine-url", default="http://127.0.0.1:8793")
    ap.add_argument("--qwen-url", default="http://127.0.0.1:8792/v1/chat/completions")
    ap.add_argument("--no-director", action="store_true", help="Disable local GPU-2 Qwen4-35B TacticalDirector")
    ap.add_argument("--fam-thresh", type=float, default=None, help="Optional override for dual_gated familiarity threshold (default: auto-calibrated from checkpoint)")
    ap.add_argument("--objective", default="Enter Princess Peach's Castle, enter Bob-omb Battlefield painting, climb to the summit, and collect a Power Star.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sheets_dir = out / "sheets"
    videos_dir = out / "videos"
    sheets_dir.mkdir(exist_ok=True)
    videos_dir.mkdir(exist_ok=True)

    seeds = parse_seeds(args.seeds)
    ckpt_sha = _sha256(args.adapter_ckpt) if args.adapter_ckpt and args.adapter_ckpt.exists() else "pretrained_zero_shot"

    s2_client = LumineS2Client(base_url=args.lumine_url) if args.mode in ("dual_async", "dual_gated", "dual_fused", "s2_only") else None
    if s2_client is not None:
        s2_client.health()

    s1_model = None
    goal_enc = None
    adapter_meta: dict[str, Any] = {}
    if args.mode in ("s1_only", "dual_async", "dual_gated", "dual_fused"):
        s1_model = ConditionedNitroGenS1(device=f"cuda:{args.gpu}")
        if args.adapter_ckpt is not None:
            adapter_meta = s1_model.load_adapter(args.adapter_ckpt)
            s1_model.merge_lora_for_eval()
        s1_model.eval()
        # Keep GoalTextEncoder on CPU when background async threads run so GPU 0 is 100% uncontended for fast S1
        goal_enc = GoalTextEncoder(device="cpu" if args.mode in ("dual_async", "dual_gated", "dual_fused") else f"cuda:{args.gpu}")

    hud_sense = PixelOutcomeSense("sm64", device=f"cuda:{args.gpu}")
    episodes: list[dict[str, Any]] = []

    try:
        with Sm64RealtimeEnv(gpu=args.gpu, max_ticks=args.max_ticks) as env:
            if args.mode == "s2_only":
                assert s2_client is not None
                actor = LumineStreamingActor(s2_client, env.spec, args.objective, ticks_per_query=2)
                for seed in seeds:
                    actor.reset_episode()
                    ep = run_realtime_episode(env, actor, seed=seed, max_ticks=args.max_ticks, hz=args.hz)
                    frames = ep["frames"]
                    telem = summarize_sm64_eval(ep["eval_info"], hz=args.hz)
                    hud = hud_sense.score_episode(frames)
                    sheet = sheets_dir / f"seed_{seed}.png"
                    s_idxs = sample_episode_indices(len(frames), num_frames=16)
                    make_contact_sheet([frames[i] for i in s_idxs], [f"#{k+1} t={i}" for k, i in enumerate(s_idxs)], sheet, cols=4)
                    vid = _write_mp4(videos_dir / f"seed_{seed}.mp4", frames, hz=args.hz)
                    episodes.append({
                        "seed": seed,
                        "total_ticks": ep["total_ticks"],
                        "late_ticks": ep["late_ticks"],
                        "frame_to_action_ms": ep["frame_to_action_ms"],
                        "hud": {k: v for k, v in hud.items() if k != "rewards"},
                        "eval_only_telem": telem,
                        "sheet": str(sheet),
                        "video": str(vid),
                    })
            else:
                assert s1_model is not None and goal_enc is not None
                director = None if (args.no_director or args.mode == "s1_only") else TacticalDirector(qwen_url=args.qwen_url)
                fam_gate = None
                if args.mode == "dual_gated":
                    fam_pack = adapter_meta.get("familiarity_pack")
                    if isinstance(fam_pack, dict):
                        fam_gate = FamiliarityGate(
                            fam_pack.get("protos"),
                            mu=fam_pack.get("mu"),
                            thresh=fam_pack.get("thresh") if args.fam_thresh is None else args.fam_thresh,
                            device=f"cuda:{args.gpu}",
                        )
                    else:
                        fam_gate = FamiliarityGate(
                            adapter_meta.get("familiarity_protos"),
                            thresh=args.fam_thresh,
                            device=f"cuda:{args.gpu}",
                        )
                agent = DualRateAgent(
                    env.spec,
                    s1_model,
                    goal_enc,
                    objective=args.objective,
                    s2_client=s2_client,
                    director=director,
                    mode=args.mode,
                    cfg_scale=args.cfg_scale,
                    steps_per_tick=args.steps_per_tick,
                    exec_steps=args.exec_steps,
                    familiarity_gate=fam_gate,
                )
                # Warmup GPU kernels before sealed timing
                dummy = np.zeros((240, 320, 3), dtype=np.uint8)
                agent.start_episode()
                for _ in range(3):
                    agent(dummy)
                agent.stop_episode()

                for seed in seeds:
                    agent.start_episode()
                    try:
                        ep = run_realtime_episode(env, agent, seed=seed, max_ticks=args.max_ticks, hz=args.hz)
                    finally:
                        s2_updates = agent.s2_updates
                        dir_updates = agent.dir_updates
                        s2_pad_hits = agent.s2_pad_hits
                        s1_fallback_ticks = agent.s1_fallback_ticks
                        agent.stop_episode()
                    frames = ep["frames"]
                    telem = summarize_sm64_eval(ep["eval_info"], hz=args.hz)
                    hud = hud_sense.score_episode(frames)
                    sheet = sheets_dir / f"seed_{seed}.png"
                    s_idxs = sample_episode_indices(len(frames), num_frames=16)
                    make_contact_sheet([frames[i] for i in s_idxs], [f"#{k+1} t={i}" for k, i in enumerate(s_idxs)], sheet, cols=4)
                    vid = _write_mp4(videos_dir / f"seed_{seed}.mp4", frames, hz=args.hz)
                    episodes.append({
                        "seed": seed,
                        "total_ticks": ep["total_ticks"],
                        "late_ticks": ep["late_ticks"],
                        "frame_to_action_ms": ep["frame_to_action_ms"],
                        "s2_updates": s2_updates,
                        "dir_updates": dir_updates,
                        "s2_pad_hits": s2_pad_hits,
                        "s1_fallback_ticks": s1_fallback_ticks,
                        "hud": {k: v for k, v in hud.items() if k != "rewards"},
                        "eval_only_telem": telem,
                        "sheet": str(sheet),
                        "video": str(vid),
                    })
                    print(
                        f"[{args.mode} seed={seed}] levels={telem['level_names']} castle={telem['entered_castle']} "
                        f"bob={telem['entered_bob']} stars={telem['max_stars']} water={telem['water_rate']:.3f} "
                        f"f2p_p50={ep['frame_to_action_ms']['median']:.2f}ms late={ep['late_ticks']}/{ep['total_ticks']} "
                        f"dir={dir_updates} s2={s2_updates} hits={s2_pad_hits} s1_fb={s1_fallback_ticks}",
                        flush=True,
                    )
    finally:
        hud_sense.close()
        if s2_client is not None:
            s2_client.close()

    total_ticks = sum(e["total_ticks"] for e in episodes)
    late_ticks = sum(e["late_ticks"] for e in episodes)
    summary = {
        "mode": args.mode,
        "adapter_ckpt": str(args.adapter_ckpt) if args.adapter_ckpt else None,
        "adapter_sha256": ckpt_sha,
        "test_cost_usd": 0.0,
        "n_seeds": len(episodes),
        "castle_rate": sum(1 for e in episodes if e["eval_only_telem"]["entered_castle"]) / max(1, len(episodes)),
        "bob_rate": sum(1 for e in episodes if e["eval_only_telem"]["entered_bob"]) / max(1, len(episodes)),
        "star_rate": sum(1 for e in episodes if e["eval_only_telem"]["max_stars"] > 0) / max(1, len(episodes)),
        "mean_water": float(np.mean([e["eval_only_telem"]["water_rate"] for e in episodes])) if episodes else 0.0,
        "total_ticks": total_ticks,
        "late_ticks": late_ticks,
        "f2p_median_ms": float(np.median([e["frame_to_action_ms"]["median"] for e in episodes])) if episodes else 0.0,
        "f2p_p95_ms": float(np.max([e["frame_to_action_ms"]["p95"] for e in episodes])) if episodes else 0.0,
        "f2p_max_ms": float(np.max([e["frame_to_action_ms"]["max"] for e in episodes])) if episodes else 0.0,
        "episodes": episodes,
    }
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SEALED RT SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
