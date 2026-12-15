from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

import imageio.v3 as iio
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from couch.adapter.env_proto import DomainEnv, EnvSpec, make_env, run_realtime_episode
from couch.brain.coach import VALID_MODELS, make_contact_sheet, sample_episode_indices
from couch.brain.trainer import _aggregate_eval_only_batch, summarize_eval_only_infos
from couch.brain.visuomotor import BrainConfig, VisuoMotorArm, VisuoMotorBrain


def parse_seeds(spec: str) -> list[int]:
    seeds: list[int] = []
    for part in str(spec).split(","):
        tok = part.strip()
        if not tok:
            continue
        if ".." in tok:
            lo_s, hi_s = tok.split("..", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"invalid seed range: {tok}")
            seeds.extend(range(lo, hi + 1))
        else:
            seeds.append(int(tok))
    if not seeds:
        raise ValueError(f"no seeds parsed from {spec!r}")
    return seeds


def _gpu_index(device: str) -> int:
    if device.startswith("cuda:"):
        return int(device.split(":", 1)[1])
    return 0


def _make_eval_env(domain: str, out_dir: Path, device: str, max_ticks: int | None) -> DomainEnv:
    kw: dict[str, Any] = {}
    if max_ticks is not None:
        kw["max_ticks"] = int(max_ticks)
    if domain in ("sm64", "panda_dyn"):
        kw["realtime"] = True
    if domain == "sm64":
        kw["gpu"] = _gpu_index(device)
        kw["run_dir"] = out_dir / "sm64_rt"
    return make_env(domain, **kw)


def _write_mp4(path: Path, frames: np.ndarray, hz: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(frames, dtype=np.uint8)
    iio.imwrite(
        path,
        arr,
        fps=max(1, int(round(hz))),
        plugin="pyav",
        codec="libx264",
        out_pixel_format="yuv420p",
    )
    return path


class _CoachEvalActor:
    def __init__(self, coach: Any, spec: EnvSpec, seed: int, motor_sheet_path: Path | None = None) -> None:
        self.coach = coach
        self.spec = spec
        self.seed = int(seed)
        self.motor_sheet_path = motor_sheet_path
        self.queue: list[tuple[np.ndarray, np.ndarray]] = []
        self.recent: list[np.ndarray] = []
        self.session_id: str | None = None
        self.step_idx = 0
        self.tick = 0
        self.done_claimed = False
        self.hold_act: tuple[np.ndarray, np.ndarray] | None = None
        self.prev_action_str = "none (start of episode)"

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.recent.append(frame.copy())
        if self.done_claimed and self.hold_act is not None:
            self.tick += 1
            return self.hold_act[0].copy(), self.hold_act[1].copy()
        if not self.queue:
            try:
                directive, self.session_id = self.coach.plan_step(
                    frames_recent=self.recent,
                    prev_action_str=self.prev_action_str,
                    brief=self.spec.brief,
                    cont_dim=self.spec.cont_dim,
                    btn_dim=self.spec.btn_dim,
                    action_labels=self.spec.action_labels,
                    motor_sheet_path=self.motor_sheet_path,
                    step_idx=self.step_idx,
                    max_ticks=self.spec.max_ticks,
                    tick=self.tick,
                    strategy_note="",
                    session_id=self.session_id,
                    episode_id=f"eval_s{self.seed}",
                    domain=self.spec.name,
                    hz=self.spec.hz,
                )
            except Exception:
                directive = {
                    "cont": [0.0] * self.spec.cont_dim,
                    "btn": [0] * self.spec.btn_dim,
                    "ticks": 4,
                    "done_claim": False,
                }
            c_arr = np.asarray(directive["cont"], dtype=np.float32).reshape(self.spec.cont_dim)
            b_arr = (
                np.asarray(directive["btn"], dtype=np.uint8).reshape(self.spec.btn_dim)
                if self.spec.btn_dim > 0
                else np.zeros(0, dtype=np.uint8)
            )
            n_hold = max(1, int(directive["ticks"]))
            for _ in range(n_hold):
                self.queue.append((c_arr.copy(), b_arr.copy()))
            if bool(directive.get("done_claim", False)) and self.tick >= min(8, self.spec.max_ticks):
                self.done_claimed = True
                self.hold_act = (c_arr.copy(), b_arr.copy())
            self.prev_action_str = (
                f"cont={[round(float(x), 2) for x in c_arr]} btn={b_arr.tolist()} for {n_hold} ticks"
            )
            self.recent = [frame.copy()]
            self.step_idx += 1
        act = self.queue.pop(0)
        self.tick += 1
        return act


def run_eval(
    *,
    domain: str,
    arm: str,
    seeds: Sequence[int],
    out_dir: str | Path,
    ckpt: str | Path | None = None,
    device: str = "cuda:0",
    use_critic: bool = True,
    use_wm_lookahead: bool = False,
    save_videos: bool = False,
    max_ticks: int | None = None,
    exec_steps: int | None = None,
    hz: float = 10.0,
    coach_model: str = "sonnet",
    coach_effort: str = "low",
    motor_sheet: str | Path | None = None,
    init_seed: int = 0,
    tri_eye: Any | None = None,
    coach: Any | None = None,
    env_factory: Callable[[], DomainEnv] | None = None,
) -> dict[str, Any]:
    if arm not in ("scratch", "coach", "neural"):
        raise ValueError(f"unsupported arm: {arm}")
    if arm == "neural" and not ckpt:
        raise ValueError("--ckpt is required when --arm neural")
    if arm in ("scratch", "neural") and coach is not None:
        raise ValueError("H7 violation: paid coach must NEVER be provided for scratch or neural arms")

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sheets_dir = out / "sheets"
    videos_dir = out / "videos"

    env = env_factory() if env_factory is not None else _make_eval_env(domain, out, device, max_ticks)
    try:
        spec = env.spec
        eval_max_ticks = spec.max_ticks if max_ticks is None else int(max_ticks)

        vm_arm: VisuoMotorArm | None = None
        coach_inst: Any | None = None

        if arm == "scratch":
            torch.manual_seed(int(init_seed))
            brain = VisuoMotorBrain(
                BrainConfig(cont_dim=spec.cont_dim, btn_dim=spec.btn_dim, use_vjepa=False)
            ).to(device).eval()
            vm_arm = VisuoMotorArm(
                brain,
                device=device,
                batch_size=1,
                tri_eye=tri_eye,
                use_cudagraph=torch.device(device).type == "cuda",
                exec_steps=exec_steps,
            )
        elif arm == "neural":
            assert ckpt is not None
            brain = VisuoMotorBrain.load(ckpt, device=device).eval()
            vm_arm = VisuoMotorArm(
                brain,
                device=device,
                batch_size=1,
                tri_eye=tri_eye,
                use_cudagraph=torch.device(device).type == "cuda",
                exec_steps=exec_steps,
            )
        else:
            if coach is not None:
                coach_inst = coach
            else:
                from couch.brain.coach import FrontierCoach

                coach_inst = FrontierCoach(
                    work_dir=out / "coach_eval",
                    model=coach_model,
                    domain=domain,
                    effort=coach_effort,
                )

        if vm_arm is not None:
            dummy = np.zeros((240, 320, 3), dtype=np.uint8)
            vm_arm.reset(1)
            for w_i in range(5):
                vm_arm.act(
                    dummy,
                    first=(w_i == 0),
                    mode="eval",
                    use_critic=use_critic,
                    use_wm_lookahead=use_wm_lookahead,
                )
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)

        ep_rows: list[dict[str, Any]] = []
        eval_only_list: list[dict[str, Any]] = []
        ep_medians: list[float] = []
        ep_p95s: list[float] = []
        ep_maxs: list[float] = []
        total_late = 0
        total_ticks = 0

        for s in seeds:
            seed_i = int(s)
            if vm_arm is not None:
                vm_arm.reset(1)
                state = {"t": 0}

                def _neural_actor(frame: np.ndarray, _st=state, _arm=vm_arm) -> tuple[np.ndarray, np.ndarray]:
                    first = _st["t"] == 0
                    _st["t"] += 1
                    cont, btn = _arm.act(
                        frame,
                        first=first,
                        mode="eval",
                        use_critic=use_critic,
                        use_wm_lookahead=use_wm_lookahead,
                    )
                    return cont, (btn > 0.5).astype(np.uint8)

                actor_fn: Callable[[np.ndarray], object] = _neural_actor
            else:
                ms = Path(motor_sheet).resolve() if motor_sheet is not None else None
                actor_fn = _CoachEvalActor(coach_inst, spec, seed_i, motor_sheet_path=ms)

            res = run_realtime_episode(env, actor_fn, seed=seed_i, max_ticks=eval_max_ticks, hz=hz)
            frames = res["frames"]
            ev_sum = summarize_eval_only_infos(res["eval_info"], hz=hz)
            eval_only_list.append(ev_sum)

            idxs = sample_episode_indices(len(frames), num_frames=8)
            sheet_path = make_contact_sheet(
                [frames[i] for i in idxs],
                [f"#{j + 1} t={i}" for j, i in enumerate(idxs)],
                sheets_dir / f"seed_{seed_i}.png",
                cols=min(4, len(idxs)),
                scale=1,
            )
            video_path: Path | None = None
            if save_videos:
                video_path = _write_mp4(videos_dir / f"seed_{seed_i}.mp4", frames, hz=hz)

            lat = res["frame_to_action_ms"]
            ep_medians.append(float(lat["median"]))
            ep_p95s.append(float(lat["p95"]))
            ep_maxs.append(float(lat["max"]))
            total_late += int(res["late_ticks"])
            total_ticks += int(res["total_ticks"])

            ep_rows.append(
                {
                    "seed": seed_i,
                    "success": bool(ev_sum["success"]),
                    "final_success": bool(ev_sum["final_success"]),
                    "first_success_tick": ev_sum["first_success_tick"],
                    "success_time_s": ev_sum["success_time_s"],
                    "max_stage": int(ev_sum["max_stage"]),
                    "final_stage": int(ev_sum["final_stage"]),
                    "total_ticks": int(res["total_ticks"]),
                    "late_ticks": int(res["late_ticks"]),
                    "frame_to_action_ms": {k: round(float(v), 3) for k, v in lat.items()},
                    "sheet_path": str(sheet_path),
                    "video_path": str(video_path) if video_path is not None else None,
                    "eval_only": ev_sum,
                }
            )
    finally:
        env.close()

    n_eps = len(ep_rows)
    wins = sum(1 for r in ep_rows if r["success"])
    succ_times = [float(r["success_time_s"]) for r in ep_rows if r["success_time_s"] is not None]
    stages = [int(r["max_stage"]) for r in ep_rows]

    if arm == "coach" and coach_inst is not None:
        cstats = coach_inst.stats()
        paid_calls = int(cstats["total_calls"])
        paid_usd = float(cstats["total_usd"])
    else:
        paid_calls = 0
        paid_usd = 0.0

    summary = {
        "domain": domain,
        "arm": arm,
        "ckpt": str(Path(ckpt).resolve()) if ckpt else None,
        "seeds": [int(s) for s in seeds],
        "n_episodes": n_eps,
        "use_critic": bool(use_critic),
        "use_wm_lookahead": bool(use_wm_lookahead),
        "hz": float(hz),
        "success_rate": round(wins / n_eps, 4) if n_eps else 0.0,
        "wins": wins,
        "wins/N": f"{wins}/{n_eps}",
        "median_success_time_s": round(float(np.median(succ_times)), 3) if succ_times else None,
        "mean_stage": round(float(np.mean(stages)), 4) if stages else 0.0,
        "f2p_p50_ms": round(float(np.median(ep_medians)), 3) if ep_medians else 0.0,
        "f2p_p95_ms": round(float(np.max(ep_p95s)), 3) if ep_p95s else 0.0,
        "f2p_max_ms": round(float(np.max(ep_maxs)), 3) if ep_maxs else 0.0,
        "late_ticks": int(total_late),
        "total_ticks": int(total_ticks),
        "paid_calls": paid_calls,
        "paid_usd": paid_usd,
        "eval_only_aggregates": _aggregate_eval_only_batch(eval_only_list),
        "episodes": ep_rows,
    }
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sealed 10 Hz real-time universal evaluator")
    p.add_argument("--domain", required=True, choices=("arm3d", "panda_dyn", "sm64"))
    p.add_argument("--arm", required=True, choices=("scratch", "coach", "neural"))
    p.add_argument("--ckpt", default=None, type=Path)
    p.add_argument("--seeds", required=True, help="e.g. 2001..2016 or 2001,2002")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--use-critic", dest="use_critic", action="store_true", default=True)
    p.add_argument("--no-critic", "--no-use-critic", dest="use_critic", action="store_false")
    p.add_argument("--use-wm-lookahead", dest="use_wm_lookahead", action="store_true", default=False)
    p.add_argument("--no-wm-lookahead", "--no-use-wm-lookahead", dest="use_wm_lookahead", action="store_false")
    p.add_argument("--save-videos", action="store_true", default=False)
    p.add_argument("--max-ticks", type=int, default=None)
    p.add_argument("--exec-steps", type=int, default=None)
    p.add_argument("--hz", type=float, default=10.0)
    p.add_argument("--coach-model", default="sonnet", choices=VALID_MODELS)
    p.add_argument("--coach-effort", default="low")
    p.add_argument("--motor-sheet", default=None, type=Path)
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    seeds = parse_seeds(args.seeds)
    summary = run_eval(
        domain=args.domain,
        arm=args.arm,
        seeds=seeds,
        out_dir=args.out,
        ckpt=args.ckpt,
        device=args.device,
        use_critic=bool(args.use_critic),
        use_wm_lookahead=bool(args.use_wm_lookahead),
        save_videos=bool(args.save_videos),
        max_ticks=args.max_ticks,
        exec_steps=args.exec_steps,
        hz=float(args.hz),
        coach_model=args.coach_model,
        coach_effort=args.coach_effort,
        motor_sheet=args.motor_sheet,
        init_seed=int(args.seed),
    )
    compact = {k: v for k, v in summary.items() if k != "episodes"}
    print(json.dumps(compact, indent=2))
    return summary


if __name__ == "__main__":
    main()
