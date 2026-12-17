from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from couch.adapter.env_proto import DomainFleet, make_env, run_realtime_episode
from couch.brain.coach import make_contact_sheet, sample_episode_indices
from couch.brain.dual_agent import DualRateAgent
from couch.brain.episodic_memory import VisualEpisodicMemory, extract_frontier_failure_clip
from couch.brain.frontier_oracle import FrontierOracle, OracleBudget
from couch.brain.lumine_s2 import EpisodicReflector, LumineS2Client, LumineStreamingActor, TacticalDirector
from couch.brain.nitrogen_s1 import (
    ACTION_DIM,
    ConditionedNitroGenS1,
    GoalTextEncoder,
    pack_pad_to_nitrogen_action,
    unpack_nitrogen_chunk_to_pad,
)
from couch.brain.recap_trainer import ExperienceBank, RecapConfig, RecapTrainer, label_bank_hindsight_subgoals
from couch.brain.reinflow_rl import ReinFlowConfig, ReinFlowPolicyOptimizer
from couch.brain.value_critic import DenseProgressScorer, DistributionalValueNet, PixelOutcomeSense
from couch.brain.vjepa_wm import EnsembleLatentWorldModel, WorldModelTrainConfig, train_vjepa_ensemble
from scripts.gate_a_nitrogen_audit import summarize_sm64_eval


def _collect_s2_episode(
    env,
    actor: LumineStreamingActor,
    seed: int,
    max_ticks: int,
    notes: list[str],
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    actor.reset_episode(episodic_notes=notes)
    frame = env.reset(seed)
    frames = [frame.copy()]
    actions: list[tuple[np.ndarray, np.ndarray]] = []
    infos: list[dict[str, Any]] = []
    for _ in range(max_ticks):
        cont, btn = actor(frame)
        frame, done, info = env.step(cont, btn)
        actions.append((cont.copy(), btn.copy()))
        infos.append(info)
        frames.append(frame.copy())
        if done:
            break
    return np.stack(frames, axis=0), actions, infos


def _collect_reinflow_batch(
    fleet: DomainFleet,
    s1: ConditionedNitroGenS1,
    reinflow: ReinFlowPolicyOptimizer,
    vnet: DistributionalValueNet,
    goal_emb: torch.Tensor,
    seeds: list[int],
    max_ticks: int,
    steps_per_tick: int = 3,
) -> tuple[list[np.ndarray], list[list[tuple[np.ndarray, np.ndarray]]], list[list[dict[str, Any]]], dict[str, torch.Tensor]]:
    n = fleet.n
    btn_labels = tuple(fleet.spec.action_labels[fleet.spec.cont_dim :])
    _, mask_np = pack_pad_to_nitrogen_action(
        np.zeros(fleet.spec.cont_dim, dtype=np.float32),
        np.zeros(fleet.spec.btn_dim, dtype=np.uint8),
        btn_labels,
    )
    mask_t = torch.from_numpy(mask_np).to(s1.device_obj).unsqueeze(0).expand(n, -1)
    goal_b = goal_emb.unsqueeze(0).expand(n, -1)

    obs = fleet.reset(seeds)
    ep_frames = [[obs[i].copy()] for i in range(n)]
    ep_actions: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(n)]
    ep_infos: list[list[dict[str, Any]]] = [[] for _ in range(n)]

    chains_list, logp_list, vis_list, vh_list, dz_list, pa_list, v_pred_list = [], [], [], [], [], [], []
    prev_pooled = None
    prev_act_t = torch.zeros((n, ACTION_DIM), device=s1.device_obj, dtype=torch.float32)
    hist_buf: list[torch.Tensor] = []

    for _ in range(max_ticks):
        vis = s1.encode_frame_siglip(obs)  # (N, 256, 1024)
        pooled = vis.float().mean(dim=1)  # (N, 1024)
        dz = torch.zeros_like(pooled) if prev_pooled is None else (pooled - prev_pooled)
        prev_pooled = pooled

        hist_buf.append(pooled)
        if len(hist_buf) > vnet.hist_len:
            hist_buf.pop(0)
        pad_hist = [hist_buf[0]] * (vnet.hist_len - len(hist_buf)) + hist_buf
        vh_t = torch.stack(pad_hist, dim=1)  # (N, H, 1024)
        with torch.inference_mode():
            v_cur = vnet.expected_value(vh_t, goal_b)  # (N,)

        sample = reinflow.sample_sde(vis, goal_b, mask_t, vis_delta=dz, prev_action=prev_act_t, vis_hist=vh_t)
        final_chunks = sample.chain[:, -1].cpu().numpy()  # (N, 18, 25)

        cont_b = np.zeros((n, fleet.spec.cont_dim), dtype=np.float32)
        btn_b = np.zeros((n, fleet.spec.btn_dim), dtype=np.uint8)
        next_pa = np.zeros((n, ACTION_DIM), dtype=np.float32)
        for i in range(n):
            low_m = float(dz[i].norm().item()) < 0.25
            c, b = unpack_nitrogen_chunk_to_pad(
                final_chunks[i], btn_labels, cont_dim=fleet.spec.cont_dim, steps_per_tick=steps_per_tick, stochastic_low_motion=low_m
            )
            cont_b[i] = c
            btn_b[i] = b
            ep_actions[i].append((c.copy(), b.copy()))
            next_pa[i], _ = pack_pad_to_nitrogen_action(c, b, btn_labels)

        chains_list.append(sample.chain.cpu())
        logp_list.append(sample.log_prob.cpu())
        vis_list.append(vis.to(torch.float16).cpu())
        vh_list.append(vh_t.to(torch.float16).cpu())
        dz_list.append(dz.cpu())
        pa_list.append(prev_act_t.cpu())
        v_pred_list.append(v_cur.cpu())

        prev_act_t = torch.from_numpy(next_pa).to(s1.device_obj)
        obs, dones, infos = fleet.step(cont_b, btn_b)
        for i in range(n):
            ep_frames[i].append(obs[i].copy())
            ep_infos[i].append(infos[i])
        if bool(np.all(dones)):
            break

    batch_data = {
        "chains": torch.stack(chains_list, dim=0),  # (T, N, K+1, 18, 25)
        "logprobs": torch.stack(logp_list, dim=0),  # (T, N)
        "vis_tokens": torch.stack(vis_list, dim=0),  # (T, N, 256, 1024)
        "vis_hists": torch.stack(vh_list, dim=0),  # (T, N, 4, 1024)
        "vis_deltas": torch.stack(dz_list, dim=0),  # (T, N, 1024)
        "prev_actions": torch.stack(pa_list, dim=0),  # (T, N, 25)
        "v_preds": torch.stack(v_pred_list, dim=0),  # (T, N)
        "mask": mask_t[0].cpu(),  # (25,)
    }
    return [np.stack(f, axis=0) for f in ep_frames], ep_actions, ep_infos, batch_data


def main() -> None:
    ap = argparse.ArgumentParser(description="2027 Continual Dual-Rate Self-Improvement Runner (S2 -> GVL/V_phi -> RECAP -> ReinFlow)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--objective", default="Enter Princess Peach's Castle, enter Bob-omb Battlefield painting, climb to the summit, and collect a Power Star.")
    ap.add_argument("--s2-episodes", type=int, default=8)
    ap.add_argument("--max-ticks", type=int, default=600)
    ap.add_argument("--s2-max-ticks", type=int, default=0, help="Optional override for Stage A S2 ticks (0 = use --max-ticks)")
    ap.add_argument("--recap-value-steps", type=int, default=300)
    ap.add_argument("--recap-policy-steps", type=int, default=1800)
    ap.add_argument("--reinflow-rounds", type=int, default=4)
    ap.add_argument("--fleet-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--lumine-url", default="http://127.0.0.1:8793")
    ap.add_argument("--qwen-url", default="http://127.0.0.1:8792/v1/chat/completions")
    ap.add_argument("--oracle-provider", choices=("none", "claude", "codex"), default="claude")
    ap.add_argument("--oracle-model", default="sonnet")
    ap.add_argument("--max-audits", type=int, default=20)
    ap.add_argument("--max-debriefs", type=int, default=4)
    ap.add_argument("--resume-adapter", type=Path, default=None)
    ap.add_argument("--load-bank", type=str, default="", help="Comma-separated prior bank.pt paths to continue accumulating")
    ap.add_argument("--rescore-loaded", action="store_true", help="Re-score loaded bank episodes with current GVL scorer")
    ap.add_argument("--no-freeze-unstick", action="store_true", help="Disable Stage-A universal frozen-screen confirm probe")
    ap.add_argument("--no-director", action="store_true", help="Disable local GPU-2 Qwen4-35B TacticalDirector")
    ap.add_argument("--explore-mode", choices=("s2_only", "dual_fused", "dual_async"), default="dual_fused", help="Stage-A continuous explorer (no brittle cosine hard-switches)")
    ap.add_argument("--hindsight-max-eps", type=int, default=40, help="Max episodes to auto-label with 2s hindsight subgoals ($0 local Qwen4)")
    ap.add_argument("--force-relabel-her", action="store_true", help="Re-label existing bank episodes with fresh 2s HER subgoals")
    ap.add_argument("--imagination-batch", type=int, default=12, help="Offline V-JEPA 2 ensemble G=4 GRPO frontier states per ReinFlow round (0=disabled)")
    ap.add_argument("--episodic-mem", type=Path, default=None, help="Optional prior episodic_memory.json to resume Timescale-1 memory")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sheets_dir = out / "sheets"
    sheets_dir.mkdir(exist_ok=True)
    log_path = out / "train_log.jsonl"

    oracle = (
        FrontierOracle(
            out / "oracle",
            provider=args.oracle_provider,
            model=args.oracle_model,
            test_mode=False,
            budget=OracleBudget(max_audit_calls=args.max_audits, max_debrief_calls=args.max_debriefs),
        )
        if args.oracle_provider != "none"
        else None
    )
    scorer = DenseProgressScorer(out / "gvl", qwen_url=args.qwen_url, oracle=oracle)
    hud_sense = PixelOutcomeSense("sm64", device=f"cuda:{args.gpu}")
    reflector = EpisodicReflector(qwen_url=args.qwen_url, test_mode=False)

    s1 = ConditionedNitroGenS1(device=f"cuda:{args.gpu}")
    resume_meta: dict[str, Any] = {}
    if args.resume_adapter and args.resume_adapter.exists():
        resume_meta = s1.load_adapter(args.resume_adapter)
    ep_mem = VisualEpisodicMemory(test_mode=False)
    if args.episodic_mem and args.episodic_mem.exists():
        n_mem = ep_mem.load(args.episodic_mem)
        print(f"[MEM] Loaded {n_mem} visual episodic frontier entries from {args.episodic_mem}", flush=True)
    goal_enc = GoalTextEncoder(device=f"cuda:{args.gpu}")
    vnet = DistributionalValueNet().to(s1.device_obj)
    best_ref_sheet: Path | None = None
    best_prog = -1.0
    failed_sheets_streak: list[Path] = []
    bank = ExperienceBank(max_episodes=80)
    if args.load_bank:
        import cv2
        with make_env("sm64", gpu=args.gpu, max_ticks=10) as _tmp_env:
            _brief_rescore = _tmp_env.spec.brief
        for bp in [x.strip() for x in args.load_bank.split(",") if x.strip()]:
            p = Path(bp)
            if p.exists():
                n_l = bank.load(p)
                print(f"[BANK] Loaded {n_l} prior episodes from {p}", flush=True)
        if args.rescore_loaded and bank.episodes:
            from couch.brain.recap_trainer import compute_episode_returns
            for ep in bank.episodes:
                if ep.frames_jpg:
                    frms = np.stack(
                        [cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for b in ep.frames_jpg],
                        axis=0,
                    )
                    gvl = scorer.score_trajectory_gvl(frms, ep.goal_text, _brief_rescore, seed=ep.seed, reference_sheet=best_ref_sheet)
                    ep.dense_progress = scorer.interpolate_per_tick_progress(ep.num_ticks, gvl.frame_indices, gvl.frame_progress)
                    ep.terminal_progress = float(gvl.terminal_progress)
                    ep.gvl_spearman = float(gvl.gvl_spearman)
                    ep.success = max(ep.success, int(gvl.success))
                    ep.returns = compute_episode_returns(ep.hud_rewards, ep.dense_progress, ep.success, terminal_progress=ep.terminal_progress)
                    if (not gvl.reward_hack_flag) and gvl.terminal_progress > best_prog:
                        best_prog = gvl.terminal_progress
                        rsheet = sheets_dir / f"rescore_ep{ep.ep_id:03d}_s{ep.seed}.png"
                        s_idxs = sample_episode_indices(len(frms), num_frames=16)
                        make_contact_sheet([frms[k] for k in s_idxs], [f"#{j+1} t={k}" for j, k in enumerate(s_idxs)], rsheet, cols=4)
                        best_ref_sheet = rsheet
                    print(f"[RESCORE ep={ep.ep_id} s={ep.seed}] gvl={ep.terminal_progress:.2f} rho={ep.gvl_spearman:.2f}", flush=True)
        elif bank.episodes:
            top_ep = max(bank.episodes, key=lambda e: (e.success, e.terminal_progress))
            if top_ep.terminal_progress > best_prog and top_ep.frames_jpg:
                best_prog = float(top_ep.terminal_progress)
                frms = np.stack(
                    [cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for b in top_ep.frames_jpg],
                    axis=0,
                )
                rsheet = sheets_dir / f"loaded_best_ep{top_ep.ep_id:03d}_s{top_ep.seed}.png"
                s_idxs = sample_episode_indices(len(frms), num_frames=16)
                make_contact_sheet([frms[k] for k in s_idxs], [f"#{j+1} t={k}" for j, k in enumerate(s_idxs)], rsheet, cols=4)
                best_ref_sheet = rsheet
                print(f"[BANK] Initialized best_ref_sheet={rsheet.name} (best_prog={best_prog:.2f})", flush=True)
    recap = RecapTrainer(
        s1,
        vnet,
        RecapConfig(
            value_steps=args.recap_value_steps,
            policy_steps=args.recap_policy_steps,
            batch_size=24,
            policy_lr=3e-4,
            opt_sample_frac=0.75,
        ),
    )

    goal_emb_t = goal_enc.encode(args.objective)
    goal_emb_np = goal_emb_t.cpu().numpy()

    def _log(rec: dict[str, Any]) -> None:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    try:
        # ---- Stage A: Streaming System-2 / Dual-Rate Exploration + Timescale-1 Visual Episodic Memory ----
        if args.s2_episodes > 0:
            s2_ticks = int(args.s2_max_ticks) if int(args.s2_max_ticks) > 0 else int(args.max_ticks)
            s2_client = LumineS2Client(base_url=args.lumine_url)
            s2_client.health()
            try:
                use_dual = args.explore_mode in ("dual_fused", "dual_async")
                with make_env("sm64", gpu=args.gpu, max_ticks=s2_ticks, realtime=use_dual) as env:
                    director = None if args.no_director else TacticalDirector(qwen_url=args.qwen_url)
                    if ep_mem.ref_mu is None and bank.episodes:
                        mu_pool = [e.vis_pooled[::20].astype(np.float32) for e in bank.episodes if e.num_ticks >= 2]
                        if mu_pool:
                            ep_mem.set_ref_mu(np.concatenate(mu_pool, axis=0).mean(axis=0))
                    if use_dual:
                        alt_dev = f"cuda:{1 if args.gpu != 1 else 0}" if torch.cuda.device_count() > 1 else "cpu"
                        goal_enc_async = GoalTextEncoder(device=alt_dev)
                        s1.eval()
                        dual_actor = DualRateAgent(
                            env.spec,
                            s1,
                            goal_enc_async,
                            objective=args.objective,
                            s2_client=s2_client,
                            director=director,
                            mode=args.explore_mode,
                            explore_freeze_unstick=not args.no_freeze_unstick,
                            episodic_memory=ep_mem,
                        )
                        actor: Any = dual_actor
                    else:
                        actor = LumineStreamingActor(
                            s2_client,
                            env.spec,
                            args.objective,
                            ticks_per_query=2,
                            explore_freeze_unstick=not args.no_freeze_unstick,
                            director=director,
                            director_interval_ticks=30,
                            async_mode=False,
                        )
                    btn_labels = tuple(env.spec.action_labels[env.spec.cont_dim :])
                    for i in range(args.s2_episodes):
                        seed = args.seed + i
                        if use_dual:
                            actor.start_episode(episodic_notes=list(reflector.notes))
                            try:
                                ep_rt = run_realtime_episode(env, actor, seed=seed, max_ticks=s2_ticks, hz=10.0)
                            finally:
                                actor.stop_episode()
                            frames, actions, infos = ep_rt["frames"], ep_rt["actions"], ep_rt["eval_info"]
                        else:
                            frames, actions, infos = _collect_s2_episode(env, actor, seed, s2_ticks, list(reflector.notes))
                        hud = hud_sense.score_episode(frames)
                        gvl = scorer.score_trajectory_gvl(
                            frames, args.objective, env.spec.brief, seed=seed, reference_sheet=best_ref_sheet
                        )
                        prog_curve = scorer.interpolate_per_tick_progress(len(actions), gvl.frame_indices, gvl.frame_progress)
                        sheet = sheets_dir / f"s2_ep{i:03d}_s{seed}.png"
                        s_idxs = sample_episode_indices(len(frames), num_frames=16)
                        make_contact_sheet([frames[k] for k in s_idxs], [f"#{j+1} t={k}" for j, k in enumerate(s_idxs)], sheet, cols=4)

                        sub_embs = np.stack(
                            [goal_enc.encode(txt).cpu().numpy() for txt in actor.tick_intents[: len(actions)]],
                            axis=0,
                        ).astype(np.float16) if actor.tick_intents else None

                        # Guard against any unverified false-positive success=1 without pixel HUD objective increase
                        verified_success = int(hud["objective_up"] > 0) or (int(gvl.success) if gvl.audited_by_oracle else 0)
                        rec = bank.make_record_from_rollout(
                            source=args.explore_mode if use_dual else "s2_explore",
                            seed=seed,
                            goal_text=args.objective,
                            goal_emb=goal_emb_np,
                            frames_rgb=frames,
                            actions=actions,
                            btn_labels=btn_labels,
                            hud_rewards=hud["rewards"],
                            dense_progress=prog_curve,
                            success=verified_success,
                            terminal_progress=gvl.terminal_progress,
                            gvl_spearman=gvl.gvl_spearman,
                            s1_model=s1,
                            subgoal_embs=sub_embs,
                        )
                        bank.add(rec)

                        if (not gvl.reward_hack_flag) and gvl.terminal_progress > best_prog:
                            best_prog = gvl.terminal_progress
                            best_ref_sheet = sheet
                            failed_sheets_streak.clear()
                        else:
                            failed_sheets_streak.append(sheet)

                        hud_str = f"stars+={hud['objective_up']:.0f}, coins+={hud['progress_up']:.0f}, hurt={hud['hurt']:.0f}, deaths={hud['deaths']:.0f}"
                        lesson = reflector.reflect_on_sheet(
                            str(sheet), args.objective, env.spec.brief, [t for _, t in actor.thoughts], hud_str
                        )
                        # Timescale-1 Frontier Failure-Clip Diagnosis -> VisualEpisodicMemory (H7: training only!)
                        frontier_diag = None
                        peak_p = float(prog_curve.max()) if len(prog_curve) else 0.0
                        if (
                            oracle is not None
                            and rec.success == 0
                            and peak_p >= 0.22
                            and oracle.budget.debrief_calls < oracle.budget.max_debrief_calls
                        ):
                            try:
                                clip_sheet, key_emb, t_pk, _ = extract_frontier_failure_clip(
                                    frames,
                                    rec.vis_pooled,
                                    prog_curve,
                                    sheets_dir / f"frontier_ep{i:03d}_s{seed}.png",
                                )
                                prior_f = ep_mem.all_prior_failures(key_emb)
                                frontier_diag = oracle.diagnose_frontier_clip(
                                    clip_sheet,
                                    args.objective,
                                    env.spec.brief,
                                    prior_failures=prior_f,
                                    hud_summary=hud_str,
                                )
                                ep_mem.record(
                                    key_emb,
                                    scene_summary=frontier_diag["scene_summary"],
                                    what_failed=frontier_diag["what_failed"],
                                    next_tactic=frontier_diag["next_tactic"],
                                    subgoals=frontier_diag["subgoals"],
                                    peak_progress=peak_p,
                                )
                                ep_mem.save(out / "episodic_memory.json")
                                print(f"[T1-MEM ep={i} t_pk={t_pk}] {frontier_diag['scene_summary']} -> {frontier_diag['next_tactic']}", flush=True)
                            except Exception:
                                pass

                        debrief_res = None
                        if oracle is not None and len(failed_sheets_streak) >= 4 and oracle.budget.debrief_calls < oracle.budget.max_debrief_calls:
                            try:
                                debrief_res = oracle.macro_debrief(failed_sheets_streak[-3:], args.objective, env.spec.brief, reflector.notes)
                                if debrief_res.get("hypothesis"):
                                    reflector.replace_with_strategist(
                                        str(debrief_res.get("hypothesis", "")),
                                        str(debrief_res.get("next_subgoal", "")),
                                    )
                                failed_sheets_streak.clear()
                            except Exception:
                                pass

                        telem = summarize_sm64_eval(infos, hz=10.0)
                        row = {
                            "stage": args.explore_mode if use_dual else "s2_explore",
                            "ep": i,
                            "seed": seed,
                            "gvl_prog": round(gvl.terminal_progress, 3),
                            "gvl_rho": round(gvl.gvl_spearman, 3),
                            "audited": gvl.audited_by_oracle,
                            "hud_obj": hud["objective_up"],
                            "lesson": lesson,
                            "frontier_diag": frontier_diag,
                            "debrief": debrief_res,
                            "eval_only_telem": telem,
                        }
                        _log(row)
                        print(f"[{args.explore_mode.upper()} ep={i} s={seed}] gvl={gvl.terminal_progress:.2f} rho={gvl.gvl_spearman:.2f} levels={telem['level_names']} stars={telem['max_stars']} max_y={telem['max_y']:.0f}", flush=True)
            finally:
                s2_client.close()

        # ---- Stage B: Hindsight Subgoal Labeling ($0 local Qwen4) + pi*0.6 RECAP Compilation ----
        if args.hindsight_max_eps > 0 and bank.episodes:
            her_stats = label_bank_hindsight_subgoals(
                bank,
                goal_enc,
                qwen_url=args.qwen_url,
                max_episodes=args.hindsight_max_eps,
                force_relabel=args.force_relabel_her,
            )
            print(f"[HER] Labeled {her_stats['segments_labeled']} 2s subgoal segments across {her_stats['episodes_labeled']} episodes ($0)", flush=True)
        bank.save(out / "bank.pt")
        if args.recap_policy_steps > 0:
            v_stats = recap.train_value_critic(bank)
            adv_stats = recap.relabel_advantages(bank)
            p_stats = recap.train_policy_recap(bank)
            recap_ckpt = s1.save_adapter(
                out / "recap_s1.pt",
                meta={"objective": args.objective, "v_stats": v_stats, "adv_stats": adv_stats, "p_stats": p_stats},
            )
            torch.save(vnet.state_dict(), out / "vnet.pt")
            _log({"stage": "recap_compile", "v_stats": v_stats, "adv_stats": adv_stats, "p_stats": p_stats, "ckpt": str(recap_ckpt)})
            print(f"[RECAP] v_loss={v_stats['value_loss']:.4f} fm_loss={p_stats['recap_loss']:.4f} gate={p_stats['cond_gate']:.3f} opt_frac={adv_stats.get('frac_opt',0):.2f}", flush=True)
        else:
            v_stats = recap.train_value_critic(bank, steps=max(100, args.recap_value_steps))
            recap.relabel_advantages(bank)
            torch.save(vnet.state_dict(), out / "vnet.pt")
            s1.save_adapter(out / "recap_s1.pt", meta={"objective": args.objective, "v_stats": v_stats, "skipped_policy": True})

        # ---- Stage C: ReinFlow Online Flow-SDE PPO/GRPO + Offline V-JEPA 2 Frontier Imagination ----
        if args.reinflow_rounds > 0:
            ens_wm: EnsembleLatentWorldModel | None = None
            if args.imagination_batch > 0 and len(bank.episodes) >= 6:
                ens_wm = EnsembleLatentWorldModel(k_members=3, horizon_ticks=4).to(s1.device_obj)
                wm_st = train_vjepa_ensemble(
                    bank,
                    ens_wm,
                    cfg=WorldModelTrainConfig(steps=900, vjepa_samples=512, horizon_ticks=4),
                    use_vjepa_teacher=True,
                    device=s1.device_obj,
                )
                ens_wm.save(out / "vjepa_ens_wm.pt", meta=wm_st)
                print(f"[WM-ENS] V-JEPA2 K=3 ensemble trained: vis_cos={wm_st['vis_cos']:.3f} vjepa_cos={wm_st['vjepa_cos']:.3f} adv_mse={wm_st['adv_mse']:.4f}", flush=True)

            reinflow = ReinFlowPolicyOptimizer(s1, ReinFlowConfig())
            best_rf_metric = -1.0
            degrade_streak = 0
            with DomainFleet("sm64", args.fleet_size, gpus=(args.gpu,), max_ticks=args.max_ticks) as fleet:
                btn_labels = tuple(fleet.spec.action_labels[fleet.spec.cont_dim :])
                for r in range(args.reinflow_rounds):
                    r_seeds = [args.seed + 500 + r * args.fleet_size + j for j in range(args.fleet_size)]
                    ep_frames, ep_actions, ep_infos, batch = _collect_reinflow_batch(
                        fleet, s1, reinflow, vnet, goal_emb_t, r_seeds, args.max_ticks
                    )
                    t_len = batch["chains"].shape[0]
                    n = args.fleet_size
                    adv_mat = np.zeros((t_len, n), dtype=np.float32)
                    round_progs, round_speed_scores, round_stars, round_castle, round_bob = [], [], [], 0, 0

                    for j in range(n):
                        hud = hud_sense.score_episode(ep_frames[j])
                        gvl = scorer.score_trajectory_gvl(
                            ep_frames[j], args.objective, fleet.spec.brief, seed=r_seeds[j], reference_sheet=best_ref_sheet
                        )
                        prog_curve = scorer.interpolate_per_tick_progress(len(ep_actions[j]), gvl.frame_indices, gvl.frame_progress)
                        rec = bank.make_record_from_rollout(
                            source="s1_reinflow",
                            seed=r_seeds[j],
                            goal_text=args.objective,
                            goal_emb=goal_emb_np,
                            frames_rgb=ep_frames[j],
                            actions=ep_actions[j],
                            btn_labels=btn_labels,
                            hud_rewards=hud["rewards"],
                            dense_progress=prog_curve,
                            success=int(hud["objective_up"] > 0) or (int(gvl.success) if gvl.audited_by_oracle else 0),
                            terminal_progress=gvl.terminal_progress,
                            gvl_spearman=gvl.gvl_spearman,
                            s1_model=s1,
                        )
                        bank.add(rec)
                        assert rec.returns is not None
                        v_j = batch["v_preds"][:, j].numpy()
                        adv_mat[:, j] = rec.returns[:t_len] - v_j[:t_len]
                        round_progs.append(gvl.terminal_progress)
                        # Pure-pixel speed-aware score: attaining visual milestones earlier yields higher mean(prog_curve)
                        speed_score = 0.70 * float(gvl.terminal_progress) + 0.30 * float(np.mean(prog_curve)) if len(prog_curve) else float(gvl.terminal_progress)
                        round_speed_scores.append(speed_score)
                        telem = summarize_sm64_eval(ep_infos[j], hz=10.0)
                        round_stars.append(telem["max_stars"])
                        round_castle += int(bool(telem["entered_castle"]))
                        round_bob += int(bool(telem["entered_bob"]))

                        if (not gvl.reward_hack_flag) and gvl.terminal_progress > best_prog:
                            best_prog = gvl.terminal_progress
                            sheet = sheets_dir / f"rf_r{r:02d}_b{j}_s{r_seeds[j]}.png"
                            s_idxs = sample_episode_indices(len(ep_frames[j]), num_frames=16)
                            make_contact_sheet([ep_frames[j][k] for k in s_idxs], [f"#{m+1} t={k}" for m, k in enumerate(s_idxs)], sheet, cols=4)
                            best_ref_sheet = sheet

                    # Always save the top-scoring body's contact sheet each ReinFlow round for visual inspection
                    if round_speed_scores:
                        best_j = int(np.argmax(round_speed_scores))
                        r_sheet = sheets_dir / f"rf_r{r:02d}_top_b{best_j}_s{r_seeds[best_j]}.png"
                        if not r_sheet.exists():
                            s_idxs = sample_episode_indices(len(ep_frames[best_j]), num_frames=16)
                            make_contact_sheet([ep_frames[best_j][k] for k in s_idxs], [f"#{m+1} t={k}" for m, k in enumerate(s_idxs)], r_sheet, cols=4)

                    # Snapshot exact evaluated pre-step weights BEFORE updating so best_rf_s1.pt ALWAYS saves the proven policy!
                    pre_step_adapter = {
                        k: v.detach().cpu().clone()
                        for k, v in s1.named_parameters()
                        if v.requires_grad
                    }
                    # Gate ReinFlow PPO/GRPO strictly on real progress differentiation (pure pixel GVL)
                    ep_scores = np.asarray(round_speed_scores, dtype=np.float32)
                    ep_raw = np.asarray(round_progs, dtype=np.float32)
                    ep_max = float(ep_raw.max()) if ep_raw.size else 0.0
                    ep_std = float(ep_scores.std()) if ep_scores.size else 0.0
                    if ep_max >= 0.20 and ep_std >= 0.03:
                        grpo_ep = (ep_scores - float(ep_scores.mean())) / ep_std
                        for j in range(n):
                            adv_mat[:, j] = 0.45 * adv_mat[:, j] + 0.55 * grpo_ep[j]

                        # Stratified tick selection: top 50% highest-|adv| transitions + 50% uniform ticks
                        flat_n = t_len * n
                        keep_n = min(flat_n, 768)
                        flat_adv = adv_mat.reshape(flat_n)
                        n_top = keep_n // 2
                        top_idx = np.argsort(np.abs(flat_adv))[-n_top:]
                        rest_mask = np.ones(flat_n, dtype=bool)
                        rest_mask[top_idx] = False
                        rest_pool = np.flatnonzero(rest_mask)
                        n_rand = min(keep_n - len(top_idx), len(rest_pool))
                        rand_idx = np.random.choice(rest_pool, size=n_rand, replace=False) if n_rand > 0 else np.empty(0, dtype=np.int64)
                        sel = torch.from_numpy(np.concatenate([top_idx, rand_idx])).long()

                        chains_f = batch["chains"].reshape(flat_n, *batch["chains"].shape[2:])[sel].to(s1.device_obj)
                        lp_f = batch["logprobs"].reshape(flat_n)[sel].to(s1.device_obj)
                        vis_f = batch["vis_tokens"].reshape(flat_n, 256, 1024)[sel].to(device=s1.device_obj, dtype=torch.bfloat16)
                        vh_f = batch["vis_hists"].reshape(flat_n, 4, 1024)[sel].to(device=s1.device_obj, dtype=torch.float32)
                        dz_f = batch["vis_deltas"].reshape(flat_n, 1024)[sel].to(s1.device_obj)
                        pa_f = batch["prev_actions"].reshape(flat_n, ACTION_DIM)[sel].to(s1.device_obj)
                        adv_f = torch.from_numpy(flat_adv)[sel].to(s1.device_obj)
                        g_f = goal_emb_t.unsqueeze(0).expand(len(sel), -1)
                        m_f = batch["mask"].unsqueeze(0).expand(len(sel), -1).to(s1.device_obj)

                        rf_stats = reinflow.update(
                            chains_f, lp_f, adv_f, vis_f, g_f, m_f, vis_deltas=dz_f, prev_actions=pa_f, vis_hists=vh_f
                        )
                    else:
                        rf_stats = {"pg_loss": 0.0, "kl_anchor": 0.0, "entropy": 0.0, "clip_frac": 0.0, "skipped_low_signal": 1.0}

                    # Timescale-3 Within-State G=4 GRPO Offline V-JEPA 2 Frontier Imagination (H3/H4 strict!)
                    imag_stats: dict[str, float] = {}
                    if ens_wm is not None and args.imagination_batch > 0:
                        import cv2
                        f_pool = [
                            (ep, t)
                            for ep in bank.episodes
                            if ep.frames_jpg and ep.num_ticks > 8 and ep.terminal_progress >= 0.25
                            for t in range(4, ep.num_ticks - 4, 25)
                            if float(ep.dense_progress[t]) >= 0.20
                        ]
                        if len(f_pool) >= 4:
                            rng_im = np.random.default_rng(args.seed + r * 31)
                            b_im = min(args.imagination_batch, len(f_pool))
                            idxs_im = rng_im.choice(len(f_pool), size=b_im, replace=False)
                            jpg_im, vh_im, dz_im, pa_im = [], [], [], []
                            for k_i in idxs_im:
                                ep_i, t_i = f_pool[int(k_i)]
                                bgr = cv2.imdecode(np.frombuffer(ep_i.frames_jpg[t_i], dtype=np.uint8), cv2.IMREAD_COLOR)
                                jpg_im.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                                h_idx = [max(0, t_i - 3 + d) for d in range(4)]
                                vh_im.append(ep_i.vis_pooled[h_idx].astype(np.float32))
                                dz_im.append(ep_i.vis_pooled[t_i].astype(np.float32) - ep_i.vis_pooled[t_i - 1].astype(np.float32))
                                pa_im.append(ep_i.actions_ng[t_i - 1])
                            vis_im = s1.encode_frame_siglip(np.stack(jpg_im, axis=0)).to(dtype=torch.bfloat16)
                            vh_im_t = torch.from_numpy(np.stack(vh_im)).to(s1.device_obj)
                            dz_im_t = torch.from_numpy(np.stack(dz_im)).to(s1.device_obj)
                            pa_im_t = torch.from_numpy(np.stack(pa_im)).to(s1.device_obj)
                            g_im_t = goal_emb_t.unsqueeze(0).expand(b_im, -1)
                            m_im_t = batch["mask"].unsqueeze(0).expand(b_im, -1).to(s1.device_obj)
                            imag_stats = reinflow.imagine_frontier_update(
                                ens_wm, vnet, vis_im, vh_im_t, g_im_t, m_im_t, vis_deltas=dz_im_t, prev_actions=pa_im_t, group_size=4
                            )

                    # Keep critic fresh; NEVER overwrite ReinFlow with high-LR RECAP — only gentle 3e-5 replay on breakthroughs!
                    v_r = recap.train_value_critic(bank, steps=40)
                    recap.relabel_advantages(bank)
                    if ep_max >= 0.25:
                        p_r = recap.train_policy_recap(bank, steps=40, lr=3e-5)
                    else:
                        p_r = {"recap_loss": 0.0}

                    round_metric = float(ep_scores.mean()) if ep_scores.size else 0.0
                    s1.save_adapter(out / "latest_s1.pt", meta={"round": r, "rf_stats": rf_stats, "imag_stats": imag_stats, "mean_prog": float(np.mean(round_progs)), "speed_metric": round_metric})
                    if round_metric > best_rf_metric and ep_max >= 0.20:
                        best_rf_metric = round_metric
                        degrade_streak = 0
                        torch.save(
                            {
                                "adapter_params": pre_step_adapter,
                                "meta": {
                                    "round": r,
                                    "evaluated_pre_step": True,
                                    "rf_stats": rf_stats,
                                    "imag_stats": imag_stats,
                                    "mean_prog": float(np.mean(round_progs)),
                                    "speed_metric": round_metric,
                                },
                            },
                            out / "best_rf_s1.pt",
                        )
                        reinflow.refresh_kl_anchor()
                    elif best_rf_metric > 0.08 and round_metric < 0.45 * best_rf_metric:
                        degrade_streak += 1
                        if degrade_streak >= 2 and (out / "best_rf_s1.pt").exists():
                            s1.load_adapter(out / "best_rf_s1.pt")
                            reinflow.refresh_kl_anchor()
                            degrade_streak = 0
                            print(f"[ReinFlow r={r}] Trust-region rollback to best_rf_s1.pt (metric={round_metric:.3f} < 0.45*{best_rf_metric:.3f})", flush=True)
                    else:
                        degrade_streak = 0
                    torch.save(vnet.state_dict(), out / "vnet.pt")
                    _log({
                        "stage": "reinflow",
                        "round": r,
                        "mean_prog": float(np.mean(round_progs)),
                        "speed_metric": round_metric,
                        "max_stars": int(max(round_stars)) if round_stars else 0,
                        "eval_only_castle": f"{round_castle}/{n}",
                        "eval_only_bob": f"{round_bob}/{n}",
                        "rf_stats": rf_stats,
                        "imag_stats": imag_stats,
                        "v_loss": v_r["value_loss"],
                        "recap_loss": p_r["recap_loss"],
                    })
                    print(
                        f"[ReinFlow r={r}] prog={np.mean(round_progs):.3f} spd={round_metric:.3f} castle={round_castle}/{n} bob={round_bob}/{n} "
                        f"max_stars={max(round_stars)} pg={rf_stats['pg_loss']:.4f} kl={rf_stats['kl_anchor']:.4f} clip={rf_stats['clip_frac']:.2f} "
                        f"im_pg={imag_stats.get('imag_pg_loss',0.0):.4f} im_std={imag_stats.get('imag_ep_std',0.0):.3f}",
                        flush=True,
                    )
            # Persist Stage-C online breakthroughs back to bank.pt for continual accumulation!
            bank.save(out / "bank.pt")
    finally:
        hud_sense.close()


if __name__ == "__main__":
    main()
