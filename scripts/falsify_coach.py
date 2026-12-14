from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from couch.adapter.env_proto import DomainEnv, make_env
from couch.brain.coach import (
    FrontierCoach,
    build_motor_effect_sheet,
    make_contact_sheet,
    sample_episode_indices,
)

DEFAULT_OUT_DIR = Path("runs/lab/U2-universal/20261214/falsify_coach")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _step_neutral(env: DomainEnv, ticks: int) -> np.ndarray | None:
    zero_c = np.zeros(env.spec.cont_dim, dtype=np.float32)
    zero_b = np.zeros(env.spec.btn_dim, dtype=np.uint8)
    frame = None
    for _ in range(ticks):
        frame, _, _ = env.step(zero_c, zero_b)
    return frame


def collect_motor_probes(
    env: DomainEnv,
    seed: int = 0,
    cont_ticks: int = 6,
    btn_ticks: int = 4,
    settle_ticks: int = 15,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    spec = env.spec
    probes: list[tuple[str, np.ndarray, np.ndarray]] = []
    zero_c = np.zeros(spec.cont_dim, dtype=np.float32)
    zero_b = np.zeros(spec.btn_dim, dtype=np.uint8)

    for i in range(spec.cont_dim):
        label = spec.action_labels[i] if i < len(spec.action_labels) else f"cont_{i}"
        for sign_val, sign_txt in ((1.0, "+1"), (-1.0, "-1")):
            frame = env.reset(seed)
            settled = _step_neutral(env, settle_ticks)
            before = frame if settled is None else settled
            act = zero_c.copy()
            act[i] = sign_val
            after = before
            for _ in range(cont_ticks):
                after, _, _ = env.step(act, zero_b)
            probes.append((f"{label} {sign_txt}", before.copy(), after.copy()))

    for j in range(spec.btn_dim):
        idx = spec.cont_dim + j
        label = spec.action_labels[idx] if idx < len(spec.action_labels) else f"btn_{j}"
        frame = env.reset(seed)
        settled = _step_neutral(env, settle_ticks)
        before = frame if settled is None else settled
        btn = zero_b.copy()
        btn[j] = 1
        after = before
        for _ in range(btn_ticks):
            after, _, _ = env.step(zero_c, btn)
        probes.append((f"{label}=1", before.copy(), after.copy()))

    return probes


def _format_action(cont: Sequence[float], btn: Sequence[int], action_labels: Sequence[str], ticks: int) -> str:
    cont_dim = len(cont)
    c_parts = [
        f"{action_labels[i] if i < len(action_labels) else f'c{i}'}={float(cont[i]):+.2f}"
        for i in range(cont_dim)
    ]
    b_parts = [
        f"{action_labels[cont_dim + j] if cont_dim + j < len(action_labels) else f'b{j}'}={int(btn[j])}"
        for j in range(len(btn))
        if int(btn[j]) != 0
    ]
    b_str = ",".join(b_parts) if b_parts else "none"
    return f"cont=[{', '.join(c_parts)}] btn=[{b_str}] held {ticks}t"


def _recent_strip(frames: Sequence[np.ndarray], last_ticks: int) -> list[np.ndarray]:
    n = len(frames)
    if n <= 1:
        return [frames[-1]]
    span = max(6, int(last_ticks))
    i0 = max(0, n - 1 - span)
    i1 = max(0, n - 1 - max(3, span // 2))
    i2 = n - 1
    idxs: list[int] = []
    for idx in (i0, i1, i2):
        if not idxs or idx != idxs[-1]:
            idxs.append(idx)
    return [frames[i] for i in idxs]


def save_episode_sheet(
    frames: Sequence[np.ndarray],
    ticks: Sequence[int],
    out_path: Path,
    num_frames: int = 8,
) -> Path:
    idxs = sample_episode_indices(len(frames), num_frames=num_frames)
    sel = [frames[i] for i in idxs]
    labels = [f"#{j + 1} tick={ticks[i]}" for j, i in enumerate(idxs)]
    return make_contact_sheet(sel, labels, out_path, cols=min(4, len(sel)), scale=1)


# Evaluation-only telemetry summarizer (NEVER passed to Coach; H1)
def summarize_eval_infos(eval_infos: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not eval_infos:
        return {"ticks": 0}
    out: dict[str, Any] = {"ticks": len(eval_infos)}
    keys = list(eval_infos[0].keys())
    for k in keys:
        vals = [info[k] for info in eval_infos if k in info]
        if not vals:
            continue
        v0 = vals[0]
        if isinstance(v0, (bool, np.bool_)):
            bvals = [bool(v) for v in vals]
            first_true = next((i + 1 for i, b in enumerate(bvals) if b), None)
            out[k] = {
                "any": any(bvals),
                "final": bvals[-1],
                "count": sum(bvals),
                "share": round(sum(bvals) / len(bvals), 4),
                "first_tick": first_true,
            }
        elif isinstance(v0, (int, float, np.integer, np.floating)):
            fvals = [float(v) for v in vals]
            entry: dict[str, Any] = {
                "start": round(fvals[0], 4),
                "final": round(fvals[-1], 4),
                "min": round(min(fvals), 4),
                "max": round(max(fvals), 4),
            }
            if k == "level":
                seen: list[int] = []
                for v in vals:
                    iv = int(v)
                    if iv not in seen:
                        seen.append(iv)
                entry["unique"] = seen
            out[k] = entry
        elif k == "first_success_tick":
            non_null = [int(v) for v in vals if v is not None]
            out[k] = non_null[0] if non_null else None

    if all(k in eval_infos[0] for k in ("ee_pos", "cube_pos", "tray_pos")):
        ee_cube = [float(np.linalg.norm(np.asarray(i["ee_pos"]) - np.asarray(i["cube_pos"]))) for i in eval_infos]
        cube_tray_xy = [
            float(np.linalg.norm(np.asarray(i["cube_pos"])[:2] - np.asarray(i["tray_pos"])[:2]))
            for i in eval_infos
        ]
        cube_z = [float(np.asarray(i["cube_pos"])[2]) for i in eval_infos]
        cube_x = [float(np.asarray(i["cube_pos"])[0]) for i in eval_infos]
        out["geom"] = {
            "min_ee_cube_dist": round(min(ee_cube), 4),
            "start_cube_tray_xy": round(cube_tray_xy[0], 4),
            "min_cube_tray_xy": round(min(cube_tray_xy), 4),
            "final_cube_tray_xy": round(cube_tray_xy[-1], 4),
            "max_cube_z": round(max(cube_z), 4),
            "max_cube_x": round(max(cube_x), 4),
        }

    if all(k in eval_infos[0] for k in ("x", "y", "z")):
        p0 = np.array([eval_infos[0]["x"], eval_infos[0]["y"], eval_infos[0]["z"]], dtype=np.float64)
        pts = np.array([[i["x"], i["y"], i["z"]] for i in eval_infos], dtype=np.float64)
        disp3 = np.linalg.norm(pts - p0[None, :], axis=1)
        dispxz = np.linalg.norm(pts[:, [0, 2]] - p0[[0, 2]][None, :], axis=1)
        out["motion"] = {
            "max_disp_3d": round(float(disp3.max()), 2),
            "max_disp_xz": round(float(dispxz.max()), 2),
            "final_disp_xz": round(float(dispxz[-1]), 2),
        }
    return out


def run_servo_episode(
    env: DomainEnv,
    coach: FrontierCoach,
    seed: int,
    motor_sheet_path: Path,
    out_sheet_path: Path,
    *,
    max_ticks: int | None = None,
    max_calls: int = 40,
    strategy_note: str = "",
    episode_label: str | None = None,
    neutral_confirm_ticks: int = 4,
) -> dict[str, Any]:
    spec = env.spec
    tick_limit = spec.max_ticks if max_ticks is None else int(max_ticks)
    ep_id = episode_label or f"{spec.name}_ep{seed}"

    t_start = time.perf_counter()
    frame = env.reset(seed)
    frames: list[np.ndarray] = [frame.copy()]
    ticks: list[int] = [0]
    eval_infos: list[dict[str, Any]] = []
    directives: list[dict[str, Any]] = []

    zero_c = np.zeros(spec.cont_dim, dtype=np.float32)
    zero_b = np.zeros(spec.btn_dim, dtype=np.uint8)

    prev_action_str = "none (episode start)"
    last_ticks = 0
    session_id: str | None = None
    step_idx = 0
    tick = 0
    stop_reason = "max_ticks"

    stats_before = coach.stats()

    while tick < tick_limit and step_idx < max_calls:
        recent = _recent_strip(frames, last_ticks)
        directive, session_id = coach.plan_step(
            frames_recent=recent,
            prev_action_str=prev_action_str,
            brief=spec.brief,
            cont_dim=spec.cont_dim,
            btn_dim=spec.btn_dim,
            action_labels=spec.action_labels,
            motor_sheet_path=motor_sheet_path,
            step_idx=step_idx,
            max_ticks=tick_limit,
            tick=tick,
            strategy_note=strategy_note,
            session_id=session_id,
            episode_id=ep_id,
            domain=spec.name,
            hz=spec.hz,
        )
        directives.append({"step_idx": step_idx, "tick": tick, **directive})

        cont = np.asarray(directive["cont"], dtype=np.float32)
        btn = np.asarray(directive["btn"], dtype=np.uint8)
        hold_n = min(int(directive["ticks"]), tick_limit - tick)
        for _ in range(hold_n):
            frame, _, info = env.step(cont, btn)
            tick += 1
            frames.append(frame.copy())
            ticks.append(tick)
            eval_infos.append(info)

        prev_action_str = _format_action(directive["cont"], directive["btn"], spec.action_labels, hold_n)
        last_ticks = hold_n
        step_idx += 1

        if directive["done_claim"]:
            confirm_n = min(neutral_confirm_ticks, tick_limit - tick)
            for _ in range(confirm_n):
                frame, _, info = env.step(zero_c, zero_b)
                tick += 1
                frames.append(frame.copy())
                ticks.append(tick)
                eval_infos.append(info)
            stop_reason = f"done_claim_plus_{confirm_n}_neutral"
            break
    else:
        if tick < tick_limit and step_idx >= max_calls:
            stop_reason = "max_calls"

    save_episode_sheet(frames, ticks, out_sheet_path, num_frames=8)

    stats_after_servo = coach.stats()
    judgment = coach.judge_episode(
        frames,
        ticks,
        spec.brief,
        num_frames=8,
        episode_id=f"{ep_id}_judge",
        domain=spec.name,
    )
    stats_after_judge = coach.stats()

    elapsed_s = round(time.perf_counter() - t_start, 2)
    servo_calls = stats_after_servo["total_calls"] - stats_before["total_calls"]
    servo_usd = round(stats_after_servo["total_usd"] - stats_before["total_usd"], 6)
    judge_usd = round(stats_after_judge["total_usd"] - stats_after_servo["total_usd"], 6)

    return {
        "episode_id": ep_id,
        "domain": spec.name,
        "seed": seed,
        "ticks": tick,
        "max_ticks": tick_limit,
        "stop_reason": stop_reason,
        "elapsed_s": elapsed_s,
        "servo_calls": servo_calls,
        "servo_usd": servo_usd,
        "judge_usd": judge_usd,
        "total_usd": round(servo_usd + judge_usd, 6),
        "strategy_note": strategy_note,
        "sheet_path": str(out_sheet_path),
        "judge": judgment,
        "eval_only": summarize_eval_infos(eval_infos),
        "directives": directives,
    }


# ---------------------------------------------------------------------------
# Offline test-clip generators ONLY for Falsifier A (Judge & R1091 check).
# NEVER used by the Coach or servo loop (H1/H2).
# ---------------------------------------------------------------------------
def _collect_arm3d_offline_judge_clips(seed: int = 101) -> dict[str, Any]:
    with make_env("arm3d") as env:
        f0 = env.reset(seed)
        info = env._eval_info(env.data.qpos[env._ee_qpos_adr].copy())
        frames_ok = [f0.copy()]
        ticks_ok = [0]
        infos_ok: list[dict[str, Any]] = []
        phase = 0
        hold = 0
        post_success = 0
        empty_btn = np.zeros(0, dtype=np.uint8)
        for t in range(1, env.spec.max_ticks + 1):
            ee, cube, tray = info["ee_pos"], info["cube_pos"], info["tray_pos"]
            if phase == 0:
                tgt, grip = np.array([cube[0], cube[1], 0.13]), 1.0
                if np.linalg.norm(ee[:2] - cube[:2]) < 0.008 and abs(ee[2] - 0.13) < 0.015:
                    phase = 1
            elif phase == 1:
                tgt, grip = np.array([cube[0], cube[1], 0.024]), 1.0
                if np.linalg.norm(ee - tgt) < 0.010:
                    phase, hold = 2, 0
            elif phase == 2:
                tgt, grip = np.array([cube[0], cube[1], 0.024]), -1.0
                hold += 1
                if hold >= 6:
                    phase = 3
            elif phase == 3:
                tgt, grip = np.array([cube[0], cube[1], 0.145]), -1.0
                if ee[2] > 0.13:
                    phase = 4
            elif phase == 4:
                tgt, grip = np.array([tray[0], tray[1], 0.145]), -1.0
                if np.linalg.norm(ee[:2] - tray[:2]) < 0.010:
                    phase = 5
            elif phase == 5:
                tgt, grip = np.array([tray[0], tray[1], 0.042]), -1.0
                if ee[2] < 0.050:
                    phase, hold = 6, 0
            else:
                tgt, grip = np.array([tray[0], tray[1], 0.11]), 1.0
            err = tgt - ee
            cont = np.array(
                [
                    np.clip(err[0] / 0.022, -1.0, 1.0),
                    np.clip(err[1] / 0.022, -1.0, 1.0),
                    np.clip(err[2] / 0.018, -1.0, 1.0),
                    grip,
                ],
                dtype=np.float32,
            )
            rgb, _, info = env.step(cont, empty_btn)
            frames_ok.append(rgb.copy())
            ticks_ok.append(t)
            infos_ok.append(info)
            if info["success"]:
                post_success += 1
                if post_success >= 8:
                    break

        rng = np.random.default_rng(seed + 999)
        f0_fail = env.reset(seed)
        frames_fail = [f0_fail.copy()]
        ticks_fail = [0]
        infos_fail: list[dict[str, Any]] = []
        for t in range(1, env.spec.max_ticks + 1):
            cont = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
            rgb, _, info = env.step(cont, empty_btn)
            frames_fail.append(rgb.copy())
            ticks_fail.append(t)
            infos_fail.append(info)

        brief = env.spec.brief

    return {
        "brief": brief,
        "success": {"frames": frames_ok, "ticks": ticks_ok, "eval_only": summarize_eval_infos(infos_ok)},
        "fail": {"frames": frames_fail, "ticks": ticks_fail, "eval_only": summarize_eval_infos(infos_fail)},
    }


def _collect_sm64_offline_judge_clip(seed: int = 0, ticks_n: int = 60, gpu: int = 0) -> dict[str, Any]:
    with make_env("sm64", max_ticks=ticks_n, gpu=gpu, prefix=(0, 0)) as env:
        f0 = env.reset(seed)
        frames = [f0.copy()]
        ticks = [0]
        infos: list[dict[str, Any]] = []
        cont = np.array([0.0, 1.0], dtype=np.float32)
        btn = np.zeros(env.spec.btn_dim, dtype=np.uint8)
        for t in range(1, ticks_n + 1):
            rgb, _, info = env.step(cont, btn)
            frames.append(rgb.copy())
            ticks.append(t)
            infos.append(info)
        brief = env.spec.brief
    return {"brief": brief, "frames": frames, "ticks": ticks, "eval_only": summarize_eval_infos(infos)}


def run_phase_motor(domains: Sequence[str], out_dir: Path, gpu: int) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for domain in domains:
        kwargs: dict[str, Any] = {}
        if domain == "sm64":
            kwargs["gpu"] = gpu
        with make_env(domain, **kwargs) as env:
            t0 = time.perf_counter()
            probes = collect_motor_probes(env, seed=0)
            sheet_path = out_dir / f"{domain}_motor_sheet.png"
            build_motor_effect_sheet(probes, sheet_path)
            elapsed = round(time.perf_counter() - t0, 2)
            probe_stats = []
            for label, b, a in probes:
                delta = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=-1)
                probe_stats.append(
                    {
                        "label": label,
                        "mad": round(float(delta.mean()), 2),
                        "pct_gt12": round(float((delta > 12.0).mean() * 100.0), 1),
                    }
                )
            results[domain] = {
                "sheet_path": str(sheet_path),
                "num_probes": len(probes),
                "elapsed_s": elapsed,
                "action_labels": list(env.spec.action_labels),
                "probes": probe_stats,
            }
            print(f"[motor] {domain}: {len(probes)} probes in {elapsed}s -> {sheet_path}")
    return results


def run_phase_judge(domains: Sequence[str], out_dir: Path, gpu: int) -> dict[str, Any]:
    results: dict[str, Any] = {}
    coach = FrontierCoach(work_dir=out_dir, model="sonnet", judge_model="haiku", domain="falsify_judge")

    if "arm3d" in domains:
        clips = _collect_arm3d_offline_judge_clips(seed=101)
        assert clips["success"]["eval_only"]["success"]["any"], "offline arm3d success clip failed"
        assert not clips["fail"]["eval_only"]["success"]["any"], "offline arm3d fail clip succeeded"
        ok_sheet = save_episode_sheet(
            clips["success"]["frames"], clips["success"]["ticks"], out_dir / "arm3d_judge_success.png"
        )
        fail_sheet = save_episode_sheet(
            clips["fail"]["frames"], clips["fail"]["ticks"], out_dir / "arm3d_judge_fail.png"
        )
        arm_res: dict[str, Any] = {
            "success_clip_sheet": str(ok_sheet),
            "fail_clip_sheet": str(fail_sheet),
            "success_clip_eval": clips["success"]["eval_only"],
            "fail_clip_eval": clips["fail"]["eval_only"],
            "models": {},
        }
        for model in ("haiku", "sonnet"):
            s0 = coach.stats()
            rev = coach.reversal_sanity_check(
                clips["success"]["frames"],
                clips["brief"],
                ticks=clips["success"]["ticks"],
                episode_id=f"arm3d_rev_{model}",
                domain="arm3d",
                model=model,
            )
            fail_j = coach.judge_episode(
                clips["fail"]["frames"],
                clips["fail"]["ticks"],
                clips["brief"],
                episode_id=f"arm3d_fail_{model}",
                domain="arm3d",
                model=model,
            )
            s1 = coach.stats()
            ok_correct = rev["forward"]["success"] == 1
            fail_correct = fail_j["success"] == 0
            rev_correct = bool(rev["passed"]) and rev["reversed"]["success"] == 0 and rev["progress_margin"] > 0.2
            arm_res["models"][model] = {
                "success_judge": rev["forward"],
                "fail_judge": fail_j,
                "reversal": rev,
                "accuracy_2clip": (int(ok_correct) + int(fail_correct)) / 2.0,
                "all_passed": bool(ok_correct and fail_correct and rev_correct),
                "calls": s1["total_calls"] - s0["total_calls"],
                "usd": round(s1["total_usd"] - s0["total_usd"], 6),
            }
            print(
                f"[judge arm3d {model}] ok={rev['forward']['success']} (p={rev['forward']['progress']:.2f}) "
                f"rev={rev['reversed']['success']} (p={rev['reversed']['progress']:.2f}) "
                f"fail={fail_j['success']} (p={fail_j['progress']:.2f}) "
                f"pass={arm_res['models'][model]['all_passed']} usd=${arm_res['models'][model]['usd']:.4f}"
            )
        results["arm3d"] = arm_res

    if "sm64" in domains:
        clip = _collect_sm64_offline_judge_clip(seed=0, ticks_n=60, gpu=gpu)
        fwd_sheet = save_episode_sheet(clip["frames"], clip["ticks"], out_dir / "sm64_judge_fwd.png")
        sm_res: dict[str, Any] = {
            "fwd_clip_sheet": str(fwd_sheet),
            "fwd_clip_eval": clip["eval_only"],
            "models": {},
        }
        for model in ("haiku", "sonnet"):
            s0 = coach.stats()
            rev = coach.reversal_sanity_check(
                clip["frames"],
                clip["brief"],
                ticks=clip["ticks"],
                episode_id=f"sm64_rev_{model}",
                domain="sm64",
                model=model,
            )
            s1 = coach.stats()
            strict_dir = bool(rev["passed"]) and rev["progress_margin"] > 0.0
            sm_res["models"][model] = {
                "reversal": rev,
                "passed_gate": bool(rev["passed"]),
                "strict_positive_margin": strict_dir,
                "calls": s1["total_calls"] - s0["total_calls"],
                "usd": round(s1["total_usd"] - s0["total_usd"], 6),
            }
            print(
                f"[judge sm64 {model}] fwd={rev['forward']['success']} (p={rev['forward']['progress']:.2f}) "
                f"rev={rev['reversed']['success']} (p={rev['reversed']['progress']:.2f}) "
                f"margin={rev['progress_margin']:+.2f} gate={rev['passed']} usd=${sm_res['models'][model]['usd']:.4f}"
            )
        results["sm64"] = sm_res

    haiku_arm = results.get("arm3d", {}).get("models", {}).get("haiku", {}).get("all_passed", False)
    haiku_sm = results.get("sm64", {}).get("models", {}).get("haiku", {}).get("strict_positive_margin", False)
    if "arm3d" in results and "sm64" in results:
        best = "haiku" if (haiku_arm and haiku_sm) else "sonnet"
    elif "arm3d" in results:
        best = "haiku" if haiku_arm else "sonnet"
    else:
        best = "haiku" if haiku_sm else "sonnet"
    results["recommended_judge_model"] = best
    print(f"[judge] recommended_judge_model={best}")
    return results


def run_phase_servo(
    domain: str,
    seeds: Sequence[int],
    out_dir: Path,
    *,
    model: str,
    judge_model: str,
    max_ticks: int | None,
    max_calls: int,
    diagnose_on_fail: bool,
    gpu: int,
    initial_strategy: str = "",
) -> dict[str, Any]:
    motor_sheet = out_dir / f"{domain}_motor_sheet.png"
    if not motor_sheet.is_file():
        run_phase_motor([domain], out_dir, gpu)

    coach = FrontierCoach(work_dir=out_dir, model=model, judge_model=judge_model, domain=domain)
    env_kwargs: dict[str, Any] = {}
    if max_ticks is not None:
        env_kwargs["max_ticks"] = int(max_ticks)
    if domain == "sm64":
        env_kwargs["gpu"] = gpu

    episodes: list[dict[str, Any]] = []
    diagnoses: list[dict[str, Any]] = []
    strategy_note = initial_strategy.strip()
    failed_attempts: list[dict[str, str]] = []

    with make_env(domain, **env_kwargs) as env:
        for idx, seed in enumerate(seeds):
            out_sheet = out_dir / f"{domain}_ep{seed}.png"
            ep = run_servo_episode(
                env,
                coach,
                seed=seed,
                motor_sheet_path=motor_sheet,
                out_sheet_path=out_sheet,
                max_ticks=max_ticks,
                max_calls=max_calls,
                strategy_note=strategy_note,
                episode_label=f"{domain}_ep{seed}",
            )
            episodes.append(ep)
            print(
                f"[servo {domain} ep{seed}] ticks={ep['ticks']}/{ep['max_ticks']} "
                f"stop={ep['stop_reason']} calls={ep['servo_calls']} usd=${ep['total_usd']:.4f} "
                f"judge=(succ={ep['judge']['success']}, p={ep['judge']['progress']:.2f}, ms={ep['judge']['milestone']!r})"
            )

            if diagnose_on_fail and ep["judge"]["success"] == 0 and idx + 1 < len(seeds):
                failed_attempts.append(
                    {
                        "sheet_path": ep["sheet_path"],
                        "summary": (
                            f"seed={seed} ticks={ep['ticks']} judge_progress={ep['judge']['progress']:.2f} "
                            f"milestone={ep['judge']['milestone']} reason={ep['judge']['reason']}"
                        ),
                    }
                )
                s0 = coach.stats()
                new_strategy = coach.diagnose_attempts(
                    failed_attempts[-2:],
                    env.spec.brief,
                    prev_strategy=strategy_note,
                    episode_id=f"{domain}_diag_after_ep{seed}",
                    domain=domain,
                )
                s1 = coach.stats()
                diagnoses.append(
                    {
                        "after_seed": seed,
                        "strategy": new_strategy,
                        "usd": round(s1["total_usd"] - s0["total_usd"], 6),
                    }
                )
                strategy_note = new_strategy
                print(f"[diagnose {domain} after ep{seed}] strategy={strategy_note!r}")

    return {
        "domain": domain,
        "model": model,
        "judge_model": judge_model,
        "episodes": episodes,
        "diagnoses": diagnoses,
        "coach_stats_run": coach.stats(),
    }


def _aggregate_ledger(ledger_path: Path) -> dict[str, Any]:
    if not ledger_path.is_file():
        return {"total_calls": 0, "total_usd": 0.0}
    recs = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_model: dict[str, dict[str, Any]] = {}
    by_kind: dict[str, dict[str, Any]] = {}
    latencies = [float(r["latency_s"]) for r in recs]
    for r in recs:
        m = str(r.get("model", "unknown"))
        k = str(r.get("kind", "unknown"))
        for bucket, key in ((by_model, m), (by_kind, k)):
            entry = bucket.setdefault(key, {"calls": 0, "usd": 0.0, "latencies": []})
            entry["calls"] += 1
            entry["usd"] += float(r.get("cost_usd", 0.0))
            entry["latencies"].append(float(r.get("latency_s", 0.0)))
    for bucket in (by_model, by_kind):
        for entry in bucket.values():
            lats = entry.pop("latencies")
            entry["usd"] = round(entry["usd"], 6)
            entry["mean_latency_s"] = round(sum(lats) / len(lats), 3) if lats else 0.0
    return {
        "total_calls": len(recs),
        "total_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in recs), 6),
        "mean_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "ok_calls": sum(1 for r in recs if r.get("ok")),
        "by_model": by_model,
        "by_kind": by_kind,
    }


def _load_summary(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_summary(path: Path, data: dict[str, Any]) -> None:
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    data["ledger_totals"] = _aggregate_ledger(path.parent / "coach_calls.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(data), indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Frontier Coach cheap falsifier (domain-agnostic).")
    parser.add_argument("--phase", choices=("motor", "judge", "servo", "all"), default="all")
    parser.add_argument("--domain", choices=("arm3d", "sm64", "both"), default="both")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model", choices=("sonnet", "haiku"), default="sonnet")
    parser.add_argument("--judge-model", choices=("sonnet", "haiku", "auto"), default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--max-ticks", type=int, default=None)
    parser.add_argument("--max-calls", type=int, default=40)
    parser.add_argument("--diagnose-on-fail", action="store_true")
    parser.add_argument("--strategy-note", type=str, default="")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary = _load_summary(summary_path)

    domains = ["arm3d", "sm64"] if args.domain == "both" else [args.domain]

    if args.phase in ("motor", "all"):
        motor_res = run_phase_motor(domains, out_dir, args.gpu)
        summary.setdefault("motor", {}).update(motor_res)
        _save_summary(summary_path, summary)

    if args.phase in ("judge", "all"):
        judge_res = run_phase_judge(domains, out_dir, args.gpu)
        summary.setdefault("judge", {}).update(judge_res)
        _save_summary(summary_path, summary)

    if args.phase in ("servo", "all"):
        resolved_judge = args.judge_model
        if resolved_judge == "auto":
            resolved_judge = summary.get("judge", {}).get("recommended_judge_model", "haiku")
        for dom in domains:
            if args.seeds is not None:
                seeds = list(args.seeds)
            else:
                seeds = [101, 102, 103] if dom == "arm3d" else [501, 502]
            mt = args.max_ticks if args.max_ticks is not None else (180 if dom == "arm3d" else 300)
            servo_res = run_phase_servo(
                dom,
                seeds,
                out_dir,
                model=args.model,
                judge_model=resolved_judge,
                max_ticks=mt,
                max_calls=args.max_calls,
                diagnose_on_fail=args.diagnose_on_fail,
                gpu=args.gpu,
                initial_strategy=args.strategy_note,
            )
            servo_bucket = summary.setdefault("servo", {})
            if dom in servo_bucket and args.seeds is not None:
                prev_eps = [e for e in servo_bucket[dom].get("episodes", []) if e["seed"] not in set(seeds)]
                servo_res["episodes"] = prev_eps + servo_res["episodes"]
                servo_res["diagnoses"] = servo_bucket[dom].get("diagnoses", []) + servo_res["diagnoses"]
            servo_bucket[dom] = servo_res
            _save_summary(summary_path, summary)

    print(f"Summary saved -> {summary_path}")
    print("Ledger totals:", json.dumps(summary.get("ledger_totals", {}), indent=2))


if __name__ == "__main__":
    main()
