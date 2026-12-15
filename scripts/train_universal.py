from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from couch.brain.coach import FrontierCoach, VALID_MODELS
from couch.brain.trainer import TrainConfig, UniversalTrainer


def _gpu_index(device: str) -> int:
    if device.startswith("cuda:"):
        return int(device.split(":", 1)[1])
    return 0


def _adapter_kwargs(domain: str, out_dir: Path, device: str, max_ticks: int | None) -> tuple[dict, dict]:
    env_kw: dict = {}
    fleet_kw: dict = {}
    if max_ticks is not None:
        env_kw["max_ticks"] = int(max_ticks)
        fleet_kw["max_ticks"] = int(max_ticks)
    if domain == "sm64":
        gpu_idx = _gpu_index(device)
        env_kw["gpu"] = gpu_idx
        env_kw["run_dir"] = out_dir / "env_runtime"
        fleet_kw["gpus"] = (gpu_idx,)
        fleet_kw["run_dir"] = out_dir / "fleet_runtime"
    return env_kw, fleet_kw


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Universal domain-agnostic 3-phase visuomotor trainer")
    p.add_argument("--domain", required=True, choices=("arm3d", "panda_dyn", "sm64"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--phase",
        default="all",
        choices=("all", "phase01", "compile_only", "phase2", "curriculum", "milestone_stage"),
    )
    p.add_argument("--resume-from", default=None, type=Path)
    p.add_argument("--coach-model", default="sonnet", choices=VALID_MODELS)
    p.add_argument("--judge-model", default="haiku", choices=VALID_MODELS)
    p.add_argument("--coach-effort", default="low")
    p.add_argument("--max-coach-steps", type=int, default=40)
    p.add_argument("--n-coach-eps", type=int, default=12)
    p.add_argument("--n-babble-eps", type=int, default=2)
    p.add_argument("--phase2-rounds", type=int, default=8)
    p.add_argument("--eps-per-round", type=int, default=16)
    p.add_argument("--fleet-size", type=int, default=8)
    p.add_argument("--max-audits-per-round", type=int, default=4)
    p.add_argument("--active-coach-max", type=int, default=0)
    p.add_argument("--active-coach-rounds", type=int, default=3)
    p.add_argument("--active-coach-target-wr", type=float, default=0.90)
    p.add_argument("--use-imagination", dest="use_imagination", action="store_true", default=True)
    p.add_argument("--no-imagination", "--no-use-imagination", dest="use_imagination", action="store_false")
    p.add_argument("--use-vjepa", dest="use_vjepa", action="store_true", default=False)
    p.add_argument("--no-vjepa", "--no-use-vjepa", dest="use_vjepa", action="store_false")
    p.add_argument("--use-rgb-stem", dest="use_rgb_stem", action="store_true", default=True)
    p.add_argument("--no-rgb-stem", "--no-use-rgb-stem", dest="use_rgb_stem", action="store_false")
    p.add_argument("--use-vel-delta", dest="use_vel_delta", action="store_true", default=True)
    p.add_argument("--no-vel-delta", dest="use_vel_delta", action="store_false")
    p.add_argument("--exec-steps", type=int, default=1)
    p.add_argument("--use-critic-explore", dest="use_critic_explore", action="store_true", default=False)
    p.add_argument("--save-ownplay-frames", dest="save_ownplay_frames", action="store_true", default=False)
    p.add_argument("--judge-focal-gamma", type=float, default=2.0)
    p.add_argument("--judge-pos-weight", type=float, default=1.5)
    p.add_argument("--ref-anchor-w", type=float, default=0.15)
    p.add_argument("--critic-ens", type=int, default=4)
    p.add_argument("--critic-lcb-beta", type=float, default=1.0)
    p.add_argument("--spatial-judge", dest="spatial_judge", action="store_true", default=True)
    p.add_argument("--no-spatial-judge", dest="spatial_judge", action="store_false")
    p.add_argument("--n-milestones", type=int, default=1)
    p.add_argument("--milestone-idx", type=int, default=0)
    p.add_argument("--max-milestones", type=int, default=2)
    p.add_argument("--milestone-brief-json", default=None, type=Path)
    p.add_argument("--frontier-max-ticks", type=int, default=None)
    p.add_argument("--prefix-max-ticks", type=int, default=None)
    p.add_argument("--max-ticks", type=int, default=None)
    p.add_argument("--phase1-judge-steps", type=int, default=250)
    p.add_argument("--phase1-wm-steps", type=int, default=150)
    p.add_argument("--phase1-compile-steps", type=int, default=1800)
    p.add_argument("--phase2-rl-steps", type=int, default=250)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    need_coach = (
        args.phase in ("all", "phase01", "curriculum", "milestone_stage")
        or args.max_audits_per_round > 0
        or args.active_coach_max > 0
    )
    coach = (
        FrontierCoach(
            work_dir=out_dir,
            model=args.coach_model,
            judge_model=args.judge_model,
            domain=args.domain,
            effort=args.coach_effort,
        )
        if need_coach
        else None
    )

    cfg = TrainConfig(
        seed=int(args.seed),
        n_babble_eps=int(args.n_babble_eps),
        n_coach_eps=int(args.n_coach_eps),
        max_coach_steps=int(args.max_coach_steps),
        phase2_rounds=int(args.phase2_rounds),
        eps_per_round=int(args.eps_per_round),
        fleet_size=int(args.fleet_size),
        use_imagination=bool(args.use_imagination),
        use_vjepa=bool(args.use_vjepa),
        use_rgb_stem=bool(args.use_rgb_stem),
        use_vel_delta=bool(args.use_vel_delta),
        exec_steps=int(args.exec_steps),
        use_critic_explore=bool(args.use_critic_explore),
        save_ownplay_frames=bool(args.save_ownplay_frames),
        judge_focal_gamma=float(args.judge_focal_gamma),
        judge_pos_weight=float(args.judge_pos_weight),
        ref_anchor_w=float(args.ref_anchor_w),
        critic_ens=int(args.critic_ens),
        critic_lcb_beta=float(args.critic_lcb_beta),
        spatial_judge=bool(args.spatial_judge),
        n_milestones=max(1, int(args.n_milestones), int(args.milestone_idx) + 1 if args.phase == "milestone_stage" else 1),
        max_audits_per_round=int(args.max_audits_per_round),
        active_coach_max_per_round=int(args.active_coach_max),
        active_coach_max_rounds=int(args.active_coach_rounds),
        active_coach_target_wr=float(args.active_coach_target_wr),
        prefix_max_ticks=int(args.prefix_max_ticks or 0),
        frontier_max_ticks=int(args.frontier_max_ticks or 0),
        phase1_judge_steps=int(args.phase1_judge_steps),
        phase1_wm_steps=int(args.phase1_wm_steps),
        phase1_compile_steps=int(args.phase1_compile_steps),
        phase2_rl_steps=int(args.phase2_rl_steps),
    )

    env_kw, fleet_kw = _adapter_kwargs(args.domain, out_dir, args.device, args.max_ticks)
    trainer = UniversalTrainer(
        domain=args.domain,
        out_dir=out_dir,
        cfg=cfg,
        device=args.device,
        coach=coach,
        env_kwargs=env_kw,
        fleet_kwargs=fleet_kw,
    )

    resumed_eps = 0
    if args.phase == "compile_only":
        if args.resume_from is None:
            raise SystemExit("--phase compile_only requires --resume-from <dir>")
        ep_root = args.resume_from.resolve()
        if (ep_root / "episodes").is_dir():
            ep_root = ep_root / "episodes"
        resumed_eps = trainer.replay.load_episodes_from_dir(ep_root, trainer.eye)
        trainer.save_config()
        losses = trainer._compile_phase1_models()
        ckpt = out_dir / "phase1_compiled.pt"
        trainer.brain.save(ckpt)
        trainer.brain.save(out_dir / "latest.pt")
        trainer.brain.save(out_dir / "best.pt")
        trainer._log({"phase": "compile_only", "resumed_episodes": resumed_eps, "losses": losses})
    else:
        if args.resume_from is not None:
            resumed_eps = trainer.resume_from(args.resume_from)
        elif args.phase == "phase2":
            raise SystemExit("--phase phase2 requires --resume-from <dir_or_ckpt>")

        trainer.save_config()

        if args.phase == "phase01":
            trainer.run_phase0_motor_probes()
            ckpt = trainer.run_phase1_coach_compile()
        elif args.phase == "phase2":
            ckpt = trainer.run_phase2_ownplay_rl()
        elif args.phase == "curriculum":
            ckpt = trainer.run_curriculum(
                max_milestones=int(args.max_milestones),
                n_coach_eps=int(args.n_coach_eps),
                phase2_rounds=int(args.phase2_rounds),
                frontier_max_ticks=args.frontier_max_ticks,
            )
        elif args.phase == "milestone_stage":
            milestone_obj = (
                json.loads(args.milestone_brief_json.resolve().read_text(encoding="utf-8"))
                if args.milestone_brief_json is not None
                else None
            )
            ckpt = trainer.run_milestone_stage(
                int(args.milestone_idx),
                milestone=milestone_obj,
                n_coach_eps=int(args.n_coach_eps),
                phase2_rounds=int(args.phase2_rounds),
                frontier_max_ticks=args.frontier_max_ticks,
            )
        else:
            ckpt = trainer.run_all()

    summary = {
        "domain": args.domain,
        "phase": args.phase,
        "out_dir": str(out_dir),
        "resumed_episodes": resumed_eps,
        "replay_episodes": len(trainer.replay),
        "checkpoint": str(ckpt),
        "use_imagination": bool(args.use_imagination),
        "active_milestone": int(trainer.active_milestone),
        "n_milestones": int(trainer.brain.judge.n_milestones),
        "coach_stats": trainer._coach_stats(),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
