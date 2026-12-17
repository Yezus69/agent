from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import sys
import threading
import time
from typing import Any

import imageio.v3 as iio
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from couch.adapter.env_proto import run_realtime_episode
from couch.adapter.sm64_unified import Sm64RealtimeEnv, Sm64UnifiedEnv
from couch.brain.lumine_online import (
    CoachHypothesis,
    FrontierCoach,
    FrontierReplayBank,
    LumineLoRATrainerClient,
    SashServerManager,
    analyze_pixel_trace,
    extract_windows_from_episode,
    save_episode_trace,
)
from couch.brain.lumine_s2 import (
    LumineS2Client,
    LumineStreamingActor,
    _adapt_brief_to_kbm,
    build_lumine_system_prompt,
    default_kbm_bindings_for_spec,
    format_keybind_guide,
)
from couch.brain.value_critic import PixelOutcomeSense
from scripts.eval_lumine2_sm64 import _extended_sm64_reach


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def _parse_fb(spec: str) -> tuple[int, int]:
    w_s, h_s = str(spec).lower().split("x", 1)
    return int(w_s.strip()), int(h_s.strip())


def _write_mp4(path: Path, frames: np.ndarray, hz: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(
        path,
        np.ascontiguousarray(frames, dtype=np.uint8),
        fps=max(1, int(round(hz))),
        plugin="pyav",
        codec="libx264",
        out_pixel_format="yuv420p",
    )


def _run_lockstep_episode(env: Sm64UnifiedEnv, actor: LumineStreamingActor, seed: int, max_ticks: int) -> dict[str, Any]:
    frame = env.reset(int(seed))
    frames = [frame.copy()]
    actions: list[tuple[np.ndarray, np.ndarray]] = []
    eval_infos: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    for _ in range(int(max_ticks)):
        t0 = time.perf_counter()
        cont, btn = actor(frame)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        frame, done, info = env.step(cont, btn)
        actions.append((cont.copy(), btn.copy()))
        eval_infos.append(info)
        frames.append(frame.copy())
        if done:
            break
    lat = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "frame_to_action_ms": {
            "median": float(np.median(lat)) if len(lat) else 0.0,
            "p95": float(np.percentile(lat, 95)) if len(lat) else 0.0,
            "max": float(np.max(lat)) if len(lat) else 0.0,
        },
        "late_ticks": 0,
        "total_ticks": len(actions),
        "frames": np.stack(frames, axis=0),
        "actions": actions,
        "eval_info": eval_infos,
    }


def _assign_round_hypotheses(
    round_idx: int,
    n_eps: int,
    coach_hyps: list[CoachHypothesis],
    *,
    clean_probe_from_round: int,
) -> list[CoachHypothesis]:
    slots: list[CoachHypothesis] = []
    if round_idx == 1 or not coach_hyps:
        return [CoachHypothesis(name=f"base_explore_{i}", notes=[]) for i in range(n_eps)]

    start_idx = 0
    if round_idx >= clean_probe_from_round and n_eps >= 2:
        slots.append(CoachHypothesis(name="clean_probe_no_lessons", notes=[]))
        start_idx = 1

    for i in range(start_idx, n_eps):
        h = coach_hyps[(i - start_idx) % len(coach_hyps)]
        slots.append(h)
    return slots


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate 1: Unified Online Self-Experience Lumine 2-EN LoRA Learner (H1-H7 strict)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--episodes-per-round", type=int, default=4)
    ap.add_argument("--max-ticks", type=int, default=1800, help="Continuous natural life length @ 10 Hz (default 180s)")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--framebuffer", default="640x360")
    ap.add_argument("--seed-base", type=int, default=4001)
    ap.add_argument("--rollout-mode", choices=("rt", "lockstep"), default="rt")
    ap.add_argument("--sash-gpus", default="0,1", help="Comma-separated GPU IDs for parallel SASH actors (e.g. 0,1 or 1)")
    ap.add_argument("--sash-ports", default="8793,8794")
    ap.add_argument("--sash-max-len", type=int, default=32768)
    ap.add_argument("--env-gpu", type=int, default=0)
    ap.add_argument("--hud-gpu", type=int, default=2)
    ap.add_argument("--train-gpu", type=int, default=2)
    ap.add_argument("--coach-provider", default="claude")
    ap.add_argument("--coach-model", default="sonnet")
    ap.add_argument("--coach-fallback", default="codex")
    ap.add_argument("--coach-max-usd", type=float, default=1.90)
    ap.add_argument("--coach-max-calls", type=int, default=10)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-lr", type=float, default=4.5e-5)
    ap.add_argument("--kl-coef", type=float, default=0.05)
    ap.add_argument("--neg-coef", type=float, default=0.0)
    ap.add_argument("--npo-beta", type=float, default=0.25)
    ap.add_argument("--train-steps", type=int, default=20)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--window-frames", type=int, default=16)
    ap.add_argument("--lead-in-frames", type=int, default=4)
    ap.add_argument("--max-prior-thoughts", type=int, default=3)
    ap.add_argument("--new-frac", type=float, default=0.60)
    ap.add_argument("--clean-probe-from-round", type=int, default=3)
    ap.add_argument("--save-videos", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume-lora", type=Path, default=None)
    ap.add_argument("--resume-bank", type=Path, default=None, help="Optional saved replay_bank.json to warm-start replay")
    ap.add_argument(
        "--objective",
        default="Enter Princess Peach's Castle, enter the Bob-omb Battlefield painting, climb to the summit, and collect a Power Star.",
    )
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out / "checkpoints"
    traces_dir = out / "traces"
    logs_dir = out / "logs"
    ckpt_dir.mkdir(exist_ok=True)
    traces_dir.mkdir(exist_ok=True)
    logs_dir.mkdir(exist_ok=True)

    fb_w, fb_h = _parse_fb(args.framebuffer)
    sash_gpus = _parse_int_list(args.sash_gpus)
    sash_ports = _parse_int_list(args.sash_ports)
    if len(sash_ports) < len(sash_gpus):
        base_p = sash_ports[0] if sash_ports else 8793
        sash_ports = [base_p + i for i in range(len(sash_gpus))]
    sash_ports = sash_ports[: len(sash_gpus)]

    run_id = f"{out.name}_{int(time.time())}"
    tmpfs_root = Path("/dev/shm") / f"lumine2_online_{run_id}"
    tmpfs_root.mkdir(parents=True, exist_ok=True)

    # Probe spec cleanly without touching RAM telemetry
    probe_env = Sm64UnifiedEnv(gpu=args.env_gpu, max_ticks=args.max_ticks, framebuffer=(fb_w, fb_h))
    spec = probe_env.spec
    probe_env.close()

    bindings = default_kbm_bindings_for_spec(spec)
    kbm_guide = format_keybind_guide(spec, bindings)
    kbm_brief = _adapt_brief_to_kbm(spec.brief, spec, bindings)
    clean_base_prompt = build_lumine_system_prompt(
        spec,
        args.objective,
        reasoning_rounds=15,
        episodic_notes=(),
        bindings=bindings,
    )

    coach = FrontierCoach(
        out / "coach",
        provider=args.coach_provider,
        model=args.coach_model,
        fallback_provider=args.coach_fallback or None,
        test_mode=False,
        max_calls=args.coach_max_calls,
        max_usd=args.coach_max_usd,
    )
    if args.resume_bank and args.resume_bank.exists():
        bank = FrontierReplayBank.load(args.resume_bank)
        bank.rebase_as_prior()
        print(f"[Gate 1] Loaded replay bank from {args.resume_bank}: buckets={bank.bucket_counts()}", flush=True)
    else:
        bank = FrontierReplayBank(max_per_bucket=24, max_neg=24)
    hud_sense = PixelOutcomeSense("sm64", device=f"cuda:{args.hud_gpu}")
    hud_lock = threading.Lock()

    trainer = LumineLoRATrainerClient(
        train_gpu=args.train_gpu,
        log_file=logs_dir / "lora_worker.stderr.log",
    )
    sash_managers: list[SashServerManager] = []
    round_records: list[dict[str, Any]] = []
    prior_diagnoses: list[str] = []
    coach_hyps: list[CoachHypothesis] = []
    current_lr = float(args.lora_lr)
    prev_tmpfs_dir: Path | None = None
    last_warmup_frame: np.ndarray | None = None
    latest_lora_ckpt: Path | None = args.resume_lora
    seed_cursor = int(args.seed_base)

    try:
        print(f"[Gate 1] Initializing GPU-{args.train_gpu} BF16 Qwen3.5-9B LoRA worker...", flush=True)
        init_res = trainer.init_model(
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            lr=current_lr,
            include_mlp=False,
            resume_lora=args.resume_lora,
        )
        print("[Gate 1] Trainer ready:", json.dumps(init_res), flush=True)

        initial_model_path = init_res["base_snapshot"]
        if args.resume_lora and args.resume_lora.exists():
            init_tmpfs = tmpfs_root / "round_0"
            exp0 = trainer.export_checkpoint(init_tmpfs)
            initial_model_path = str(init_tmpfs)
            prev_tmpfs_dir = init_tmpfs
            print("[Gate 1] Resumed LoRA exported to tmpfs:", json.dumps(exp0), flush=True)

        # Start SASH inference server(s)
        for idx, (gpu_id, port) in enumerate(zip(sash_gpus, sash_ports)):
            mgr = SashServerManager(
                gpu_id=gpu_id,
                port=port,
                log_file=logs_dir / f"sash_gpu{gpu_id}_p{port}.jsonl",
                model_path=initial_model_path,
                max_len=args.sash_max_len,
            )
            s_info = mgr.start()
            sash_managers.append(mgr)
            print(f"[Gate 1] SASH[{idx}] ready on GPU {gpu_id} port {port} in {s_info['ready_s']}s", flush=True)

        for r_idx in range(1, args.rounds + 1):
            t_round0 = time.perf_counter()
            slots = _assign_round_hypotheses(
                r_idx,
                args.episodes_per_round,
                coach_hyps,
                clean_probe_from_round=args.clean_probe_from_round,
            )
            ep_jobs: list[tuple[int, int, CoachHypothesis]] = []
            for e_i, hyp in enumerate(slots):
                ep_jobs.append((e_i, seed_cursor, hyp))
                seed_cursor += 1

            print(
                f"\n=== ROUND {r_idx}/{args.rounds} | {len(ep_jobs)} lives x {args.max_ticks/args.hz:.0f}s "
                f"| hyps={[h.name for _, _, h in ep_jobs]} ===",
                flush=True,
            )

            # Reset SASH log cursors right before round rollouts
            for mgr in sash_managers:
                mgr.consume_mtp_metrics()

            worker_locks = [threading.Lock() for _ in sash_managers]

            def _run_one_episode(job: tuple[int, int, CoachHypothesis]) -> tuple[dict[str, Any], Any, dict[str, Any], np.ndarray]:
                e_i, seed, hyp = job
                slot_i = e_i % len(sash_managers)
                mgr = sash_managers[slot_i]
                ep_id = f"r{r_idx}_e{e_i}_s{seed}"
                ep_dir = traces_dir / f"round_{r_idx:02d}" / ep_id
                with worker_locks[slot_i]:
                    client = LumineS2Client(base_url=mgr.base_url, target_hw=(fb_h, fb_w))
                    client.health()
                    env_gpu = args.env_gpu if len(sash_managers) == 1 else mgr.gpu_id
                    use_rt = args.rollout_mode == "rt"
                    env = (
                        Sm64RealtimeEnv(gpu=env_gpu, max_ticks=args.max_ticks, framebuffer=(fb_w, fb_h))
                        if use_rt
                        else Sm64UnifiedEnv(gpu=env_gpu, max_ticks=args.max_ticks, framebuffer=(fb_w, fb_h))
                    )
                    actor = LumineStreamingActor(
                        client,
                        env.spec,
                        args.objective,
                        ticks_per_query=2,
                        episodic_notes=hyp.notes,
                        async_mode=use_rt,
                    )
                    t_ep0 = time.perf_counter()
                    try:
                        with env, actor:
                            actor.reset_episode(episodic_notes=hyp.notes)
                            ep = (
                                run_realtime_episode(env, actor, seed=seed, max_ticks=args.max_ticks, hz=args.hz)
                                if use_rt
                                else _run_lockstep_episode(env, actor, seed=seed, max_ticks=args.max_ticks)
                            )
                            actor.stop_episode()
                            turns = list(actor.trace_turns)
                            astats = actor.stats()
                    finally:
                        client.close()
                    wall_s = time.perf_counter() - t_ep0

                frames = ep["frames"]
                with hud_lock:
                    hud_det = hud_sense.score_episode_detailed(frames)
                events = analyze_pixel_trace(frames, hud_det, hz=args.hz)
                meta = save_episode_trace(
                    ep_dir,
                    frames,
                    turns,
                    events,
                    ep_id=ep_id,
                    round_idx=r_idx,
                    seed=seed,
                    hypothesis_name=hyp.name,
                    training_notes=hyp.notes,
                    actor_stats=astats,
                    hz=args.hz,
                )
                if args.save_videos:
                    _write_mp4(ep_dir / "video.mp4", frames, hz=args.hz)

                # RAM telemetry strictly isolated under eval_only_telem (NEVER sent to Coach/Bank/Trainer!)
                telem = _extended_sm64_reach(ep["eval_info"], hz=args.hz)
                prog_arr = hud_det["progress_series"]
                hud_diag = {
                    "stage_hud_frac": round(float(np.mean(hud_det["stage_hud_mask"])), 4) if len(frames) else 0.0,
                    "max_hud_progress_read": int(np.max(prog_arr)) if len(prog_arr) else -1,
                    "n_hud_prog_events": len(hud_det["prog_pos_ticks"]),
                    "n_hud_obj_events": len(hud_det["obj_pos_ticks"]),
                }
                eval_rec = {
                    "ep_id": ep_id,
                    "seed": seed,
                    "hypothesis_name": hyp.name,
                    "wall_s": round(wall_s, 2),
                    "late_ticks": ep["late_ticks"],
                    "f2p_median_ms": round(ep["frame_to_action_ms"]["median"], 2),
                    "infer_ms_p50": astats["lumine_infer_ms_p50"],
                    "infer_ms_p95": astats["lumine_infer_ms_p95"],
                    "n_turns": len(turns),
                    "n_thoughts": astats["n_thoughts"],
                    "n_errors": astats["n_errors"],
                    "text_box_frac": round(events.text_box_frac, 4),
                    "n_scene_cuts": len(events.scene_cut_ticks),
                    "n_novel_cuts": len(events.novel_scene_cut_ticks),
                    "n_backtrack_cuts": len(events.backtrack_cut_ticks),
                    "hud_diag": hud_diag,
                    "eval_only_telem": telem,
                }
                (ep_dir / "eval_only_metrics.json").write_text(
                    json.dumps(eval_rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                print(
                    f"  [{ep_id}] hyp={hyp.name} | levels={telem['level_names']} castle={telem['entered_castle']} "
                    f"paint={telem['entered_painting_room']} bob={telem['entered_bob']} "
                    f"mtn={telem['reached_mountain']} summit={telem['reached_summit']} stars={telem['max_stars']} "
                    f"| tb={events.text_box_frac:.2f} cuts={len(events.novel_scene_cut_ticks)}new/{len(events.backtrack_cut_ticks)}back "
                    f"late={ep['late_ticks']} infer_p50={astats['lumine_infer_ms_p50']}ms",
                    flush=True,
                )
                return meta, events, eval_rec, frames[0].copy()

            if len(sash_managers) > 1:
                with ThreadPoolExecutor(max_workers=len(sash_managers)) as pool:
                    ep_outputs = list(pool.map(_run_one_episode, ep_jobs))
            else:
                ep_outputs = [_run_one_episode(j) for j in ep_jobs]

            round_metas = [x[0] for x in ep_outputs]
            round_events = {x[0]["ep_id"]: x[1] for x in ep_outputs}
            round_eval_recs = [x[2] for x in ep_outputs]
            last_warmup_frame = ep_outputs[0][3]

            # Collect rollout MTP acceptance metrics per SASH server
            rollout_mtp = [mgr.consume_mtp_metrics() for mgr in sash_managers]
            print(f"[Round {r_idx}] Rollout SASH MTP:", json.dumps(rollout_mtp), flush=True)

            # 2. Training-only Paid Frontier Coach review (pure pixels + own thoughts + KBM manual ONLY!)
            try:
                verdict = coach.review_round(
                    r_idx,
                    round_metas,
                    objective=args.objective,
                    kbm_guide=kbm_guide,
                    kbm_brief=kbm_brief,
                    reference_ep=bank.best_reference_ep,
                    num_hypotheses=max(3, args.episodes_per_round),
                    prior_round_diagnoses=prior_diagnoses,
                )
            except Exception as coach_exc:
                print(f"[Round {r_idx}] [COACH_ERROR] {coach_exc}; saving partial summary and stopping cleanly.", flush=True)
                round_records.append(
                    {
                        "round_idx": r_idx,
                        "wall_s": round(time.perf_counter() - t_round0, 2),
                        "coach": {
                            "error": str(coach_exc),
                            "cumulative_usd": round(coach.total_cost_usd, 6),
                            "calls_used": coach.calls_used,
                        },
                        "rollout_mtp": rollout_mtp,
                        "episodes_eval_only": round_eval_recs,
                    }
                )
                summary = {
                    "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    "trainer_init": init_res,
                    "total_coach_calls": coach.calls_used,
                    "total_coach_usd": round(coach.total_cost_usd, 6),
                    "latest_lora_ckpt": str(latest_lora_ckpt) if latest_lora_ckpt else None,
                    "rounds": round_records,
                }
                (out / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                break
            prior_diagnoses.append(verdict.round_diagnosis)
            if verdict.next_hypotheses:
                coach_hyps = verdict.next_hypotheses
            print(
                f"[Round {r_idx}] Coach ({verdict.provider}/{verdict.model}, {verdict.latency_s}s, "
                f"${verdict.cost_usd:.4f}, cum=${coach.total_cost_usd:.4f}): {verdict.round_diagnosis}",
                flush=True,
            )

            # 3. Extract verified good/bad windows -> Stratified FrontierReplayBank
            round_pos_added = 0
            round_neg_added = 0
            round_breakthrough_added = 0
            max_round_prog = 0.0
            for meta in round_metas:
                eid = meta["ep_id"]
                ev = verdict.episodes[eid]
                max_round_prog = max(max_round_prog, float(ev.progress_score))
                bank.maybe_update_reference(meta, ev)
                pos_w, neg_w = extract_windows_from_episode(
                    Path(meta["trace_dir"]),
                    ev,
                    round_events[eid],
                    round_idx=r_idx,
                    window_frames=args.window_frames,
                    lead_in_frames=args.lead_in_frames,
                    max_prior_thoughts=args.max_prior_thoughts,
                )
                bank.add_windows(pos_w, neg_w)
                round_pos_added += len(pos_w)
                round_neg_added += len(neg_w)
                round_breakthrough_added += sum(1 for w in pos_w if w.event_tag != "navigate")
                print(
                    f"  [Coach {eid}] rank={ev.rank} prog={ev.progress_score:.2f} ms={ev.milestone_reached} "
                    f"good_w={len(ev.good_windows)}->chunks={len(pos_w)} (brk={sum(1 for w in pos_w if w.event_tag != 'navigate')}) "
                    f"bad_w={len(ev.bad_windows)}",
                    flush=True,
                )

            bank.save(out / "replay_bank.json")
            print(
                f"[Round {r_idx}] ReplayBank: +{round_pos_added} pos (brk={round_breakthrough_added}) / +{round_neg_added} neg | "
                f"buckets={bank.bucket_counts()} | best_ref={bank.best_reference_ep}",
                flush=True,
            )

            # 4. GPU-2 Online Context-Distillation LoRA update (ZERO Lessons in system prompt!)
            train_res: dict[str, Any] = {"skipped": True, "reason": "no_new_positive_windows"}
            export_res: dict[str, Any] = {}
            reload_res: list[dict[str, Any]] = []

            if bank.total_positive() > 0 and round_pos_added > 0:
                if max_round_prog < 0.12 and round_breakthrough_added == 0:
                    eff_steps = min(6, args.train_steps)
                    round_lr = current_lr * 0.5
                else:
                    eff_steps = min(args.train_steps, max(8, bank.total_positive() * 2))
                    round_lr = current_lr
                n_needed = eff_steps * args.grad_accum
                batch_wins = bank.sample_round_batch(
                    r_idx,
                    n_needed,
                    new_frac=args.new_frac,
                    rng=random.Random(r_idx * 1009 + 7),
                )
                neg_sample = bank.neg_windows[-min(len(bank.neg_windows), eff_steps) :] if args.neg_coef > 0 else []
                print(
                    f"[Round {r_idx}] Training Qwen3.5-9B LoRA on GPU {args.train_gpu}: "
                    f"steps={eff_steps}x{args.grad_accum} lr={round_lr:.1e} kl={args.kl_coef} neg={args.neg_coef} "
                    f"samples={len(batch_wins)} (neg_pool={len(neg_sample)})...",
                    flush=True,
                )
                train_res = trainer.train_round(
                    clean_base_prompt,
                    batch_wins,
                    neg_windows=neg_sample,
                    steps=eff_steps,
                    grad_accum=args.grad_accum,
                    lr=round_lr,
                    kl_coef=args.kl_coef,
                    neg_coef=args.neg_coef,
                    npo_beta=args.npo_beta,
                )
                print(f"[Round {r_idx}] LoRA train result:", json.dumps(train_res), flush=True)

                # Save lightweight ~30 MB LoRA checkpoint + export merged tmpfs checkpoint
                lora_path = ckpt_dir / f"lora_r{r_idx:02d}.safetensors"
                new_tmpfs = tmpfs_root / f"round_{r_idx:02d}"
                export_res = trainer.export_checkpoint(
                    new_tmpfs,
                    save_lora_path=lora_path,
                    meta={
                        "round": r_idx,
                        "total_steps": train_res.get("total_steps", 0),
                        "ce_last": train_res.get("ce_last", 0.0),
                        "kl_last": train_res.get("kl_last", 0.0),
                    },
                )
                latest_lora_ckpt = lora_path
                print(f"[Round {r_idx}] Exported LoRA ({lora_path.name}) + tmpfs:", json.dumps(export_res), flush=True)

                # 5. Rolling SASH server reload & MTP verification (parallel across servers)
                def _reload_mgr(m: SashServerManager) -> dict[str, Any]:
                    return m.reload(new_tmpfs, warmup_frame_rgb=last_warmup_frame, system_prompt=clean_base_prompt)

                if len(sash_managers) > 1:
                    with ThreadPoolExecutor(max_workers=len(sash_managers)) as rpool:
                        reload_res = list(rpool.map(_reload_mgr, sash_managers))
                else:
                    reload_res = [_reload_mgr(m) for m in sash_managers]
                compact_reload = [
                    {k: v for k, v in r.items() if k != "health"}
                    for r in reload_res
                ]
                print(f"[Round {r_idx}] SASH reload + warmup:", json.dumps(compact_reload), flush=True)

                if prev_tmpfs_dir is not None and prev_tmpfs_dir.exists() and prev_tmpfs_dir != new_tmpfs:
                    shutil.rmtree(prev_tmpfs_dir, ignore_errors=True)
                prev_tmpfs_dir = new_tmpfs

                # Automatic MTP safety guard (checks both real rollout MTP and reload warmup smoke)
                smokes = [r.get("warmup_smoke", {}) for r in reload_res]
                min_smoke_mtp = min((s["mtp_accept_mean"] for s in smokes if s.get("mtp_accept_mean") is not None), default=1.0)
                max_smoke_ret = max((int(s.get("decode_retries_total", 0)) for s in smokes), default=0)
                min_roll_mtp = min((m["mtp_accept_mean"] for m in rollout_mtp if m.get("mtp_accept_mean") is not None), default=1.0)
                max_roll_ret = max((int(m.get("decode_retries_total", 0)) for m in rollout_mtp), default=0)
                if min_smoke_mtp < 0.35 or max_smoke_ret >= 2 or min_roll_mtp < 0.55 or max_roll_ret >= 4:
                    current_lr = max(1e-5, current_lr * 0.5)
                    print(
                        f"[Round {r_idx}] [MTP_WARNING] smoke_mtp={min_smoke_mtp:.3f} (ret={max_smoke_ret}), "
                        f"rollout_mtp={min_roll_mtp:.3f} (ret={max_roll_ret}); halving lr -> {current_lr:.1e}",
                        flush=True,
                    )

            round_rec = {
                "round_idx": r_idx,
                "wall_s": round(time.perf_counter() - t_round0, 2),
                "coach": {
                    "provider": verdict.provider,
                    "model": verdict.model,
                    "latency_s": verdict.latency_s,
                    "cost_usd": verdict.cost_usd,
                    "cumulative_usd": round(coach.total_cost_usd, 6),
                    "calls_used": coach.calls_used,
                    "diagnosis": verdict.round_diagnosis,
                    "next_hypotheses": [{"name": h.name, "notes": h.notes} for h in coach_hyps],
                },
                "rollout_mtp": rollout_mtp,
                "replay_bank": {
                    "added_pos": round_pos_added,
                    "added_neg": round_neg_added,
                    "total_pos": bank.total_positive(),
                    "buckets": bank.bucket_counts(),
                    "best_reference_ep": bank.best_reference_ep,
                },
                "train": train_res,
                "export": export_res,
                "sash_reload": reload_res,
                "episodes_eval_only": round_eval_recs,
            }
            round_records.append(round_rec)
            summary = {
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "trainer_init": init_res,
                "total_coach_calls": coach.calls_used,
                "total_coach_usd": round(coach.total_cost_usd, 6),
                "latest_lora_ckpt": str(latest_lora_ckpt) if latest_lora_ckpt else None,
                "rounds": round_records,
            }
            (out / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            avg_call_usd = coach.total_cost_usd / max(1, coach.calls_used)
            if r_idx < args.rounds and (
                coach.calls_used >= args.coach_max_calls
                or coach.total_cost_usd + avg_call_usd * 0.8 >= args.coach_max_usd
            ):
                print(
                    f"[Gate 1] Stopping early before budget cap "
                    f"(calls={coach.calls_used}/{args.coach_max_calls}, ${coach.total_cost_usd:.3f}/${args.coach_max_usd:.2f})",
                    flush=True,
                )
                break
    finally:
        for mgr in sash_managers:
            mgr.stop()
        trainer.close()
        hud_sense.close()
        if tmpfs_root.exists():
            shutil.rmtree(tmpfs_root, ignore_errors=True)
    print(f"[Gate 1] Complete. Summary written to {out / 'train_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
