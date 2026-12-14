from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.env_proto import DomainEnv, DomainFleet, EnvSpec, make_env
from couch.brain.coach import (
    FrontierCoach,
    build_motor_effect_sheet,
    make_contact_sheet,
    sample_episode_indices,
)
from couch.brain.visuomotor import BrainConfig, VisuoMotorArm, VisuoMotorBrain


@dataclass
class TrainConfig:
    seed: int = 0
    n_babble_eps: int = 2
    probe_ticks: int = 6
    n_coach_eps: int = 12
    max_coach_steps: int = 45
    judge_num_frames: int = 8
    phase2_rounds: int = 8
    eps_per_round: int = 16
    fleet_size: int = 8
    max_episodes: int = 250
    protected_frac: float = 0.45
    use_imagination: bool = True
    use_vjepa: bool = False
    use_wm_lookahead_explore: bool = False
    batch_size: int = 64
    img_batch_size: int = 32
    img_samples: int = 8
    img_act_noise: float = 0.08
    img_margin: float = 0.03
    img_unc_lambda: float = 0.5
    img_unc_cap: float = 0.35
    img_loss_weight: float = 0.25
    phase1_judge_steps: int = 250
    phase1_wm_steps: int = 150
    phase1_compile_steps: int = 1800
    phase2_rl_steps: int = 250
    judge_audit_steps: int = 40
    step_cost: float = 0.002
    judge_succ_thresh: float = 0.65
    judge_sustain: int = 2
    anchor_w: float = 0.20
    max_audits_per_round: int = 4
    audit_std_thresh: float = 0.15
    spot_check_start: float = 0.35
    temp_start: float = 0.35
    temp_end: float = 0.05
    noise_start: float = 1.15
    noise_end: float = 0.85
    explore_eps_start: float = 0.05
    explore_eps_end: float = 0.01
    enc_lr: float = 5e-4
    policy_lr: float = 5e-4
    critic_lr: float = 4e-4
    wm_lr: float = 4e-4
    judge_lr: float = 1e-3
    tau_ema: float = 0.005
    grad_clip: float = 2.0


@dataclass
class EpisodeRecord:
    ep_id: int
    source: str
    seed: int
    cont: np.ndarray
    btn: np.ndarray
    dino_p: np.ndarray
    depth_map: np.ndarray
    vj_grid: np.ndarray | None = None
    judge_verdict: dict[str, Any] | None = None
    judge_net_score: dict[str, Any] | None = None
    rewards: np.ndarray | None = None
    done_eff: np.ndarray | None = None
    returns: np.ndarray | None = None
    active_len: int = 0
    eval_only: dict[str, Any] | None = None

    @property
    def num_ticks(self) -> int:
        return int(self.cont.shape[0])

    @property
    def is_coach_win(self) -> bool:
        return self.judge_verdict is not None and int(self.judge_verdict.get("success", 0)) == 1

    @property
    def is_coach_judged(self) -> bool:
        return self.judge_verdict is not None

    @property
    def coach_progress(self) -> float:
        if self.judge_verdict is None:
            return 0.0
        return float(np.clip(self.judge_verdict.get("progress", 0.0), 0.0, 1.0))

    @property
    def pixel_win(self) -> bool:
        if self.judge_verdict is not None:
            return int(self.judge_verdict.get("success", 0)) == 1
        if self.judge_net_score is not None:
            return self.judge_net_score.get("sustained_win_tick") is not None
        return False

    @property
    def pixel_win_tick(self) -> int | None:
        if self.done_eff is not None and len(self.done_eff) > 0:
            hits = np.flatnonzero(self.done_eff > 0.5)
            if len(hits) > 0:
                return int(hits[0])
        return None

    @property
    def pixel_progress(self) -> float:
        if self.judge_verdict is not None:
            return self.coach_progress
        if self.judge_net_score is not None:
            return float(np.clip(self.judge_net_score.get("max_prog", 0.0), 0.0, 1.0))
        return 0.0

    @property
    def protection_tier(self) -> int:
        if self.is_coach_win:
            return 2
        if self.pixel_win or self.coach_progress >= 0.5 or (
            self.judge_verdict is None and self.pixel_progress >= 0.5
        ):
            return 1
        return 0


def _json_scalar(val: Any) -> Any:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, np.ndarray):
        return [round(float(x), 5) for x in val.reshape(-1)]
    if isinstance(val, (str, type(None))):
        return val
    return str(val)


def summarize_eval_only_infos(infos: Sequence[dict[str, Any]], hz: float = 10.0) -> dict[str, Any]:
    if not infos:
        return {"ticks": 0, "success": False, "first_success_tick": None, "success_time_s": None, "max_stage": 0}
    n = len(infos)
    bool_any: dict[str, bool] = {}
    bool_rate: dict[str, float] = {}
    num_min: dict[str, float] = {}
    num_max: dict[str, float] = {}
    num_last: dict[str, float] = {}
    int_unique: dict[str, int] = {}

    keys = sorted({k for d in infos for k in d.keys()})
    for k in keys:
        vals = [d[k] for d in infos if k in d and d[k] is not None]
        if not vals:
            continue
        first = vals[0]
        if isinstance(first, (bool, np.bool_)):
            bvals = [bool(v) for v in vals]
            bool_any[k] = any(bvals)
            bool_rate[k] = round(sum(bvals) / n, 4)
        elif isinstance(first, (int, np.integer)):
            ivals = [int(v) for v in vals]
            num_min[k] = float(min(ivals))
            num_max[k] = float(max(ivals))
            num_last[k] = float(ivals[-1])
            int_unique[k] = len(set(ivals))
        elif isinstance(first, (float, np.floating)):
            fvals = [float(v) for v in vals if math.isfinite(float(v))]
            if fvals:
                num_min[k] = round(min(fvals), 4)
                num_max[k] = round(max(fvals), 4)
                num_last[k] = round(fvals[-1], 4)

    first_success_tick: int | None = None
    last_fst = infos[-1].get("first_success_tick")
    if last_fst is not None:
        first_success_tick = int(last_fst)
    else:
        for idx, d in enumerate(infos):
            if bool(d.get("success", False)):
                first_success_tick = idx + 1
                break

    success = bool(first_success_tick is not None or bool_any.get("success", False))
    max_stage = int(num_max.get("stage", 0))
    final_stage = int(num_last.get("stage", 0))
    return {
        "ticks": n,
        "success": success,
        "final_success": bool(infos[-1].get("success", False)),
        "first_success_tick": first_success_tick,
        "success_time_s": round(first_success_tick / max(hz, 1e-6), 3) if first_success_tick is not None else None,
        "max_stage": max_stage,
        "final_stage": final_stage,
        "bool_any": bool_any,
        "bool_rate": bool_rate,
        "num_min": num_min,
        "num_max": num_max,
        "num_last": num_last,
        "int_unique": int_unique,
        "last": {k: _json_scalar(v) for k, v in infos[-1].items()},
    }


def _aggregate_eval_only_batch(summaries: Sequence[dict[str, Any] | None]) -> dict[str, Any]:
    valid = [s for s in summaries if s]
    if not valid:
        return {"n": 0}
    n = len(valid)
    wins = sum(1 for s in valid if s.get("success"))
    times = [float(s["success_time_s"]) for s in valid if s.get("success_time_s") is not None]
    stages = [int(s.get("max_stage", 0)) for s in valid]
    bool_keys = sorted({k for s in valid for k in s.get("bool_any", {}).keys()})
    num_keys = sorted({k for s in valid for k in s.get("num_max", {}).keys()})
    return {
        "n": n,
        "wins": wins,
        "success_rate": round(wins / n, 4),
        "median_success_time_s": round(float(np.median(times)), 3) if times else None,
        "mean_stage": round(float(np.mean(stages)), 4),
        "bool_any_rate": {
            k: round(sum(1 for s in valid if s.get("bool_any", {}).get(k, False)) / n, 4) for k in bool_keys
        },
        "bool_tick_rate_mean": {
            k: round(float(np.mean([s.get("bool_rate", {}).get(k, 0.0) for s in valid])), 4) for k in bool_keys
        },
        "num_max_mean": {
            k: round(float(np.mean([s.get("num_max", {}).get(k, 0.0) for s in valid])), 4) for k in num_keys
        },
    }


@torch.no_grad()
def encode_episode_frames(
    eye: Any,
    frames: np.ndarray,
    use_vjepa: bool = False,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    n = int(frames.shape[0])
    if (not use_vjepa) and hasattr(eye, "encode_static"):
        p_parts: list[np.ndarray] = []
        dn_parts: list[torch.Tensor] = []
        for i in range(0, n, batch_size):
            st = eye.encode_static(frames[i : i + batch_size])
            p_parts.append(st["p"].detach().cpu().numpy().astype(np.float16, copy=True))
            dn_parts.append(st["depth_n"].detach().float().cpu())
        dino_p = np.concatenate(p_parts, axis=0).copy()
        d_n = torch.cat(dn_parts, dim=0)
        gx = F.pad(d_n[:, :, 1:] - d_n[:, :, :-1], (0, 1))
        gy = F.pad(d_n[:, 1:, :] - d_n[:, :-1, :], (0, 0, 0, 1))
        dd = torch.zeros_like(d_n)
        if n > 1:
            dd[1:] = (d_n[1:] - d_n[:-1]).clamp(-3.0, 3.0)
        depth_map = torch.stack([d_n, gx, gy, dd], dim=1).half().numpy().copy()
        return dino_p, depth_map, None

    eye.reset(1)
    p_list: list[np.ndarray] = []
    d_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    for t in range(n):
        out = eye.step(frames[t : t + 1], first=np.array([t == 0], dtype=bool))
        p_list.append(out["p"][0].detach().cpu().numpy().astype(np.float16, copy=True))
        d_list.append(out["depth_map"][0].detach().cpu().numpy().astype(np.float16, copy=True))
        if use_vjepa:
            v_list.append(out["vj_grid"][0].detach().cpu().numpy().astype(np.float16, copy=True))
    dino_p = np.stack(p_list, axis=0).copy()
    depth_map = np.stack(d_list, axis=0).copy()
    vj_grid = np.stack(v_list, axis=0).copy() if use_vjepa else None
    return dino_p, depth_map, vj_grid


@torch.no_grad()
def score_episode_with_judge(
    brain: VisuoMotorBrain,
    ep: EpisodeRecord,
    device: torch.device | str,
    batch_size: int = 128,
    succ_thresh: float = 0.65,
    sustain: int = 2,
) -> dict[str, Any]:
    dev = torch.device(device)
    was_training = brain.judge.training
    brain.judge.eval()
    n = int(ep.dino_p.shape[0])
    p0 = torch.from_numpy(ep.dino_p[0:1]).to(dev)
    d0 = torch.from_numpy(ep.depth_map[0:1]).to(dev)
    ps_m_parts, ps_s_parts, pr_m_parts, pr_s_parts = [], [], [], []
    for i in range(0, n, batch_size):
        p_b = torch.from_numpy(ep.dino_p[i : i + batch_size]).to(dev)
        d_b = torch.from_numpy(ep.depth_map[i : i + batch_size]).to(dev)
        bs = p_b.shape[0]
        pm, ps, progm, progs = brain.judge(p_b, d_b, p0.expand(bs, -1, -1), d0.expand(bs, -1, -1, -1))
        ps_m_parts.append(pm.float().cpu().numpy())
        ps_s_parts.append(ps.float().cpu().numpy())
        pr_m_parts.append(progm.float().cpu().numpy())
        pr_s_parts.append(progs.float().cpu().numpy())
    if was_training:
        brain.judge.train()

    p_succ_mean = np.concatenate(ps_m_parts, axis=0).astype(np.float32)
    p_succ_std = np.concatenate(ps_s_parts, axis=0).astype(np.float32)
    prog_mean = np.concatenate(pr_m_parts, axis=0).astype(np.float32)
    prog_std = np.concatenate(pr_s_parts, axis=0).astype(np.float32)

    sustained_win_tick: int | None = None
    streak = 0
    need = max(1, int(sustain))
    for f_idx in range(1, n):
        if float(p_succ_mean[f_idx]) > float(succ_thresh):
            streak += 1
            if streak >= need:
                sustained_win_tick = f_idx - 1
                break
        else:
            streak = 0

    post_ps = p_succ_mean[1:] if n > 1 else p_succ_mean
    post_std = p_succ_std[1:] if n > 1 else p_succ_std
    post_prog = prog_mean[1:] if n > 1 else prog_mean
    score = {
        "max_p_succ": float(np.max(post_ps)),
        "max_p_std": float(np.max(post_std)),
        "max_prog": float(np.clip(np.max(post_prog), 0.0, 1.0)),
        "end_p_succ": float(p_succ_mean[-1]),
        "end_p_std": float(p_succ_std[-1]),
        "end_prog": float(np.clip(prog_mean[-1], 0.0, 1.0)),
        "sustained_win_tick": sustained_win_tick,
        "p_succ_curve": [round(float(x), 4) for x in p_succ_mean],
        "prog_curve": [round(float(np.clip(x, 0.0, 1.0)), 4) for x in prog_mean],
    }
    ep.judge_net_score = score
    return score


def _map_coach_win_tick(verdict: dict[str, Any], num_ticks: int) -> int:
    if num_ticks <= 1:
        return 0
    sf = verdict.get("success_frame")
    if sf is None:
        return num_ticks - 1
    num_panels = int(verdict.get("num_panels", 8))
    idxs = sample_episode_indices(num_ticks + 1, num_frames=num_panels)
    panel_i = max(0, min(len(idxs) - 1, int(sf) - 1))
    f_win = max(1, min(num_ticks, int(idxs[panel_i])))
    return f_win - 1


def _apply_monotone_progress_rewards(
    rewards: np.ndarray,
    prog_curve: Sequence[float] | None,
    cap_prog: float,
    scale: float = 0.3,
    min_prog: float = 0.15,
) -> None:
    t_len = len(rewards)
    cap = float(np.clip(cap_prog, 0.0, 1.0))
    if t_len == 0 or cap < min_prog:
        return
    if prog_curve is not None and len(prog_curve) > 1:
        raw = np.clip(np.asarray(prog_curve[1 : t_len + 1], dtype=np.float32), 0.0, 1.0)
        peak_raw = float(raw.max()) if raw.size else 0.0
        if peak_raw > 1e-4:
            scaled = np.minimum(cap, raw * (cap / peak_raw))
            rmax = np.maximum.accumulate(scaled)
            deltas = np.diff(rmax, prepend=0.0)
            total_bonus = min(0.29, scale * cap)
            s_del = float(deltas.sum())
            if s_del > 1e-6:
                rewards[: len(deltas)] += (deltas * (total_bonus / s_del)).astype(np.float32)
                return
    rewards[t_len - 1] += float(min(0.29, scale * cap))


def build_episode_rewards(
    ep: EpisodeRecord,
    step_cost: float = 0.002,
    judge_succ_thresh: float = 0.65,
    judge_sustain: int = 2,
    gamma: float = 0.988,
) -> tuple[np.ndarray, np.ndarray, int]:
    t_len = ep.num_ticks
    rewards = np.zeros(t_len, dtype=np.float32)
    done_eff = np.zeros(t_len, dtype=np.float32)
    if t_len == 0:
        ep.rewards, ep.done_eff, ep.active_len = rewards, done_eff, 0
        return rewards, done_eff, 0

    prog_curve = ep.judge_net_score.get("prog_curve") if ep.judge_net_score is not None else None
    if ep.judge_verdict is not None:
        verdict = ep.judge_verdict
        if int(verdict.get("success", 0)) == 1:
            t_win = _map_coach_win_tick(verdict, t_len)
            rewards[: t_win + 1] = -float(step_cost)
            rewards[t_win] += 1.0
            done_eff[t_win] = 1.0
            active_len = t_win + 1
        else:
            rewards[:] = -float(step_cost)
            prog = float(np.clip(verdict.get("progress", 0.0), 0.0, 1.0))
            _apply_monotone_progress_rewards(rewards, prog_curve, prog, scale=0.3, min_prog=0.15)
            active_len = t_len
    elif ep.source == "ownplay" and ep.judge_net_score is not None:
        score = ep.judge_net_score
        curve = score.get("p_succ_curve")
        t_win = score.get("sustained_win_tick")
        if t_win is None and curve is not None and len(curve) > 1:
            streak = 0
            need = max(1, int(judge_sustain))
            for f_idx in range(1, len(curve)):
                if float(curve[f_idx]) > float(judge_succ_thresh):
                    streak += 1
                    if streak >= need:
                        t_win = f_idx - 1
                        break
                else:
                    streak = 0
        if t_win is not None and 0 <= int(t_win) < t_len:
            tw = int(t_win)
            p_at = (
                float(curve[tw + 1])
                if (curve is not None and tw + 1 < len(curve))
                else float(score.get("max_p_succ", 1.0))
            )
            rewards[: tw + 1] = -float(step_cost)
            rewards[tw] += float(np.clip(p_at, 0.0, 1.0))
            done_eff[tw] = 1.0
            active_len = tw + 1
        else:
            rewards[:] = -float(step_cost)
            max_prog = float(np.clip(score.get("max_prog", 0.0), 0.0, 1.0))
            _apply_monotone_progress_rewards(rewards, prog_curve, max_prog, scale=0.25, min_prog=0.15)
            active_len = t_len
    else:
        rewards[:] = -float(step_cost)
        active_len = t_len

    ep.rewards = rewards
    ep.done_eff = done_eff
    ep.active_len = int(active_len)
    ret = np.zeros(t_len, dtype=np.float32)
    g_acc = 0.0
    for ti in range(int(active_len) - 1, -1, -1):
        if done_eff[ti] > 0.5:
            g_acc = float(rewards[ti])
        else:
            g_acc = float(rewards[ti]) + float(gamma) * g_acc
        ret[ti] = g_acc
    ep.returns = ret
    return rewards, done_eff, int(active_len)


def save_episode_to_disk(
    episodes_dir: Path,
    ep: EpisodeRecord,
    frames: np.ndarray | None = None,
) -> tuple[Path, Path]:
    episodes_dir.mkdir(parents=True, exist_ok=True)
    stem = f"ep_{ep.ep_id:05d}"
    npz_path = episodes_dir / f"{stem}.npz"
    json_path = episodes_dir / f"{stem}.json"
    if frames is not None:
        np.savez(
            npz_path,
            frames=np.asarray(frames, dtype=np.uint8).copy(),
            cont=np.asarray(ep.cont, dtype=np.float32).copy(),
            btn=np.asarray(ep.btn, dtype=np.uint8).copy(),
        )
    meta = {
        "ep_id": int(ep.ep_id),
        "source": str(ep.source),
        "seed": int(ep.seed),
        "num_ticks": int(ep.num_ticks),
        "judge_verdict": ep.judge_verdict,
        "judge_net_score": (
            {k: v for k, v in ep.judge_net_score.items() if k not in ("p_succ_curve", "prog_curve")}
            if ep.judge_net_score is not None
            else None
        ),
        "eval_only": ep.eval_only,
    }
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npz_path, json_path


def compute_pure_pixel_round_score(
    episodes: Sequence[EpisodeRecord],
    max_ticks: int,
) -> dict[str, Any]:
    n = len(episodes)
    if n == 0:
        return {"px_wins": 0, "px_n": 0, "px_win_rate": 0.0, "px_median_win_tick": None, "px_prog_mean": 0.0, "px_score": 0.0}
    win_ticks: list[int] = []
    progs: list[float] = []
    for ep in episodes:
        progs.append(ep.pixel_progress)
        if ep.pixel_win:
            tw = ep.pixel_win_tick
            win_ticks.append(ep.num_ticks - 1 if tw is None else tw)
    wins = len(win_ticks)
    win_rate = wins / n
    denom = max(1, int(max_ticks))
    speed = float(np.mean([1.0 - min(tw, denom) / denom for tw in win_ticks])) if win_ticks else 0.0
    prog_mean = float(np.mean(progs))
    px_score = 10.0 * win_rate + 2.0 * win_rate * speed + 0.2 * prog_mean
    return {
        "px_wins": wins,
        "px_n": n,
        "px_win_rate": round(win_rate, 4),
        "px_median_win_tick": round(float(np.median(win_ticks)), 2) if win_ticks else None,
        "px_prog_mean": round(prog_mean, 4),
        "px_score": round(px_score, 6),
    }


def select_audit_episodes(
    episodes: Sequence[EpisodeRecord],
    *,
    max_audits: int,
    std_thresh: float,
    spot_check_prob: float,
    rng: np.random.Generator,
) -> list[int]:
    if max_audits <= 0 or not episodes:
        return []
    unc_cands: list[tuple[float, int]] = []
    spot_cands: list[tuple[float, int]] = []
    for idx, ep in enumerate(episodes):
        if ep.is_coach_judged or ep.judge_net_score is None:
            continue
        p_std = float(ep.judge_net_score.get("max_p_std", 0.0))
        p_succ = float(ep.judge_net_score.get("max_p_succ", 0.0))
        if p_std > float(std_thresh):
            unc_cands.append((p_std, idx))
        elif p_succ > 0.50 and float(rng.random()) < float(spot_check_prob):
            spot_cands.append((p_succ, idx))
    unc_cands.sort(key=lambda x: x[0], reverse=True)
    spot_cands.sort(key=lambda x: x[0], reverse=True)
    chosen = [idx for _, idx in unc_cands]
    for _, idx in spot_cands:
        if idx not in chosen:
            chosen.append(idx)
    return chosen[: int(max_audits)]


class UniversalReplay:
    def __init__(
        self,
        cfg: BrainConfig,
        max_episodes: int = 250,
        protected_frac: float = 0.45,
        step_cost: float = 0.005,
        judge_succ_thresh: float = 0.65,
        judge_sustain: int = 2,
    ) -> None:
        self.cfg = cfg
        self.max_episodes = max(2, int(max_episodes))
        self.protected_frac = float(np.clip(protected_frac, 0.05, 0.90))
        self.step_cost = float(step_cost)
        self.judge_succ_thresh = float(judge_succ_thresh)
        self.judge_sustain = int(judge_sustain)
        self.episodes: list[EpisodeRecord] = []
        self.next_ep_id: int = 0

    def __len__(self) -> int:
        return len(self.episodes)

    def protected_count(self) -> int:
        return sum(1 for e in self.episodes if e.protection_tier >= 1)

    def coach_win_count(self) -> int:
        return sum(1 for e in self.episodes if e.is_coach_win)

    def add(self, ep: EpisodeRecord) -> None:
        if ep.num_ticks < 1:
            return
        ep.cont = np.asarray(ep.cont, dtype=np.float32).copy()
        ep.btn = np.asarray(ep.btn, dtype=np.uint8).copy()
        ep.dino_p = np.asarray(ep.dino_p, dtype=np.float16).copy()
        ep.depth_map = np.asarray(ep.depth_map, dtype=np.float16).copy()
        if ep.vj_grid is not None:
            ep.vj_grid = np.asarray(ep.vj_grid, dtype=np.float16).copy()
        if ep.rewards is None or ep.done_eff is None or ep.active_len <= 0:
            build_episode_rewards(ep, self.step_cost, self.judge_succ_thresh, self.judge_sustain)
        self.episodes.append(ep)
        self.next_ep_id = max(self.next_ep_id, int(ep.ep_id) + 1)
        self._evict_if_needed()

    def _evict_if_needed(self) -> None:
        max_prot = max(1, int(math.floor(self.max_episodes * self.protected_frac)))
        while len(self.episodes) > self.max_episodes:
            prot_idxs = [i for i, e in enumerate(self.episodes) if e.protection_tier >= 1]
            reg_idxs = [i for i, e in enumerate(self.episodes) if e.protection_tier == 0]
            if reg_idxs and len(prot_idxs) <= max_prot:
                self.episodes.pop(reg_idxs[0])
            elif prot_idxs:
                def _evict_key(i: int) -> tuple[int, float, int, int]:
                    e = self.episodes[i]
                    tw = e.pixel_win_tick
                    speed_neg = -(tw if tw is not None else e.num_ticks)
                    return (e.protection_tier, e.pixel_progress, speed_neg, e.ep_id)

                victim = min(prot_idxs, key=_evict_key)
                self.episodes.pop(victim)
            else:
                self.episodes.pop(0)

    def rebuild_all_rewards(self) -> None:
        for ep in self.episodes:
            build_episode_rewards(ep, self.step_cost, self.judge_succ_thresh, self.judge_sustain)

    def load_episodes_from_dir(
        self,
        run_dir: str | Path,
        eye: Any,
        batch_size: int = 32,
    ) -> int:
        root = Path(run_dir)
        ep_dir = root / "episodes" if (root / "episodes").is_dir() else root
        if not ep_dir.is_dir():
            return 0
        loaded = 0
        for json_path in sorted(ep_dir.glob("ep_*.json")):
            npz_path = json_path.with_suffix(".npz")
            if not npz_path.is_file():
                continue
            meta = json.loads(json_path.read_text(encoding="utf-8"))
            with np.load(npz_path) as data:
                frames = np.asarray(data["frames"], dtype=np.uint8).copy()
                cont = np.asarray(data["cont"], dtype=np.float32).copy()
                btn = np.asarray(data["btn"], dtype=np.uint8).copy()
            dino_p, depth_map, vj_grid = encode_episode_frames(
                eye, frames, use_vjepa=self.cfg.use_vjepa, batch_size=batch_size
            )
            ep = EpisodeRecord(
                ep_id=int(meta["ep_id"]),
                source=str(meta.get("source", "coach")),
                seed=int(meta.get("seed", 0)),
                cont=cont,
                btn=btn,
                dino_p=dino_p,
                depth_map=depth_map,
                vj_grid=vj_grid,
                judge_verdict=meta.get("judge_verdict"),
                judge_net_score=meta.get("judge_net_score"),
                eval_only=meta.get("eval_only"),
            )
            build_episode_rewards(ep, self.step_cost, self.judge_succ_thresh, self.judge_sustain)
            self.add(ep)
            loaded += 1
        return loaded

    def _window_at(
        self,
        ep: EpisodeRecord,
        t: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        h = self.cfg.hist_len
        taus = [t - (h - 1 - i) for i in range(h)]
        f_idxs = [max(0, min(ep.num_ticks, tau)) for tau in taus]
        dino_seq = ep.dino_p[f_idxs]
        dep_seq = ep.depth_map[f_idxs]
        vj_seq = ep.vj_grid[f_idxs] if ep.vj_grid is not None else None
        prev_act = np.zeros((h, self.cfg.act_dim), dtype=np.float32)
        for i, tau in enumerate(taus):
            if tau > 0:
                a_idx = min(tau - 1, ep.num_ticks - 1)
                prev_act[i, : self.cfg.cont_dim] = ep.cont[a_idx]
                if self.cfg.btn_dim > 0:
                    prev_act[i, self.cfg.cont_dim :] = ep.btn[a_idx].astype(np.float32)
        return dino_seq, dep_seq, prev_act, vj_seq

    def _chunk_at(
        self,
        ep: EpisodeRecord,
        t: int,
    ) -> tuple[np.ndarray, np.ndarray, float, float, int]:
        c = self.cfg.chunk_len
        t_len = ep.num_ticks
        act_len = max(1, ep.active_len)
        tgt_cont = np.zeros((c, self.cfg.cont_dim), dtype=np.float32)
        tgt_btn = np.zeros((c, self.cfg.btn_dim), dtype=np.float32)
        for k in range(c):
            idx = min(t + k, t_len - 1)
            tgt_cont[k] = ep.cont[idx]
            if self.cfg.btn_dim > 0:
                tgt_btn[k] = ep.btn[idx].astype(np.float32)

        r_chunk = 0.0
        d_chunk = 0.0
        g_pow = 1.0
        gamma = float(self.cfg.gamma)
        assert ep.rewards is not None and ep.done_eff is not None
        for k in range(c):
            idx = t + k
            if idx >= act_len:
                break
            r_chunk += g_pow * float(ep.rewards[idx])
            g_pow *= gamma
            if ep.done_eff[idx] > 0.5:
                d_chunk = 1.0
                break
        next_t = min(t + c, act_len)
        return tgt_cont, tgt_btn, r_chunk, d_chunk, next_t

    def _valid_t_range(self, ep: EpisodeRecord, allow_tail: bool) -> int:
        act_len = max(1, ep.active_len)
        if allow_tail or (ep.done_eff is not None and ep.done_eff[act_len - 1] > 0.5):
            return act_len
        return max(1, act_len - self.cfg.chunk_len + 1)

    def sample_transitions(
        self,
        batch_size: int,
        device: torch.device | str,
        rng: np.random.Generator,
        *,
        pool: Sequence[EpisodeRecord] | None = None,
        ep_weights: np.ndarray | None = None,
        allow_tail: bool = False,
        include_next_hist: bool = True,
    ) -> dict[str, torch.Tensor]:
        src = list(self.episodes if pool is None else pool)
        if not src:
            raise ValueError("cannot sample transitions from empty replay pool")
        if ep_weights is not None:
            p = np.asarray(ep_weights, dtype=np.float64)
            p = np.where(p > 0, p, 0.0)
            p = p / p.sum() if p.sum() > 0 else None
        else:
            p = None
        ep_idxs = rng.choice(len(src), size=int(batch_size), replace=True, p=p)

        h, c = self.cfg.hist_len, self.cfg.chunk_len
        b = int(batch_size)
        dino_seq = np.empty((b, h, *src[0].dino_p.shape[1:]), dtype=np.float16)
        dep_seq = np.empty((b, h, *src[0].depth_map.shape[1:]), dtype=np.float16)
        prev_act = np.empty((b, h, self.cfg.act_dim), dtype=np.float32)
        vj_seq = (
            np.empty((b, h, *src[0].vj_grid.shape[1:]), dtype=np.float16)
            if self.cfg.use_vjepa and src[0].vj_grid is not None
            else None
        )
        next_dino_p = np.empty((b, *src[0].dino_p.shape[1:]), dtype=np.float16)
        next_dep = np.empty((b, *src[0].depth_map.shape[1:]), dtype=np.float16)
        next_vj = (
            np.empty((b, *src[0].vj_grid.shape[1:]), dtype=np.float16)
            if self.cfg.use_vjepa and src[0].vj_grid is not None
            else None
        )
        next_dino_seq = np.empty_like(dino_seq) if include_next_hist else None
        next_dep_seq = np.empty_like(dep_seq) if include_next_hist else None
        next_prev_act = np.empty_like(prev_act) if include_next_hist else None
        next_vj_seq = np.empty_like(vj_seq) if (include_next_hist and vj_seq is not None) else None

        tgt_cont = np.empty((b, c, self.cfg.cont_dim), dtype=np.float32)
        tgt_btn = np.empty((b, c, self.cfg.btn_dim), dtype=np.float32)
        reward = np.empty(b, dtype=np.float32)
        done = np.empty(b, dtype=np.float32)
        ret_to_go = np.empty(b, dtype=np.float32)
        is_verified_win = np.empty(b, dtype=np.float32)
        is_pixel_win = np.empty(b, dtype=np.float32)
        sample_w = np.empty(b, dtype=np.float32)

        for i, ei in enumerate(ep_idxs):
            ep = src[int(ei)]
            max_t = self._valid_t_range(ep, allow_tail=allow_tail)
            t = int(rng.integers(0, max_t))
            ds, deps, pa, vjs = self._window_at(ep, t)
            dino_seq[i], dep_seq[i], prev_act[i] = ds, deps, pa
            if vj_seq is not None and vjs is not None:
                vj_seq[i] = vjs

            tc, tb, rc, dc, nt = self._chunk_at(ep, t)
            tgt_cont[i], tgt_btn[i] = tc, tb
            reward[i], done[i] = rc, dc
            next_dino_p[i] = ep.dino_p[nt]
            next_dep[i] = ep.depth_map[nt]
            if next_vj is not None and ep.vj_grid is not None:
                next_vj[i] = ep.vj_grid[nt]

            if include_next_hist:
                nds, ndeps, npa, nvjs = self._window_at(ep, nt)
                assert next_dino_seq is not None and next_dep_seq is not None and next_prev_act is not None
                next_dino_seq[i], next_dep_seq[i], next_prev_act[i] = nds, ndeps, npa
                if next_vj_seq is not None and nvjs is not None:
                    next_vj_seq[i] = nvjs

            is_verified_win[i] = 1.0 if ep.is_coach_win else 0.0
            is_pixel_win[i] = 1.0 if ep.pixel_win else 0.0
            ret_to_go[i] = float(ep.returns[t]) if (ep.returns is not None and t < len(ep.returns)) else float(rc)
            sample_w[i] = 1.0 if ep.is_coach_win else (0.25 * ep.coach_progress if ep.is_coach_judged else 0.2)

        dev = torch.device(device)
        out: dict[str, torch.Tensor] = {
            "dino_seq": torch.from_numpy(dino_seq).to(dev),
            "dep_seq": torch.from_numpy(dep_seq).to(dev),
            "prev_act": torch.from_numpy(prev_act).to(dev),
            "tgt_cont": torch.from_numpy(tgt_cont).to(dev),
            "tgt_btn": torch.from_numpy(tgt_btn).to(dev),
            "chunk_flat": torch.cat(
                [torch.from_numpy(tgt_cont), torch.from_numpy(tgt_btn)], dim=-1
            ).reshape(b, self.cfg.chunk_flat_dim).to(dev),
            "reward": torch.from_numpy(reward).to(dev),
            "done": torch.from_numpy(done).to(dev),
            "ret_to_go": torch.from_numpy(ret_to_go).to(dev),
            "next_dino_p": torch.from_numpy(next_dino_p).to(dev),
            "next_dep": torch.from_numpy(next_dep).to(dev),
            "is_verified_win": torch.from_numpy(is_verified_win).to(dev),
            "is_pixel_win": torch.from_numpy(is_pixel_win).to(dev),
            "sample_w": torch.from_numpy(sample_w).to(dev),
        }
        if vj_seq is not None and next_vj is not None:
            out["vj_seq"] = torch.from_numpy(vj_seq).to(dev)
            out["next_vj"] = torch.from_numpy(next_vj).to(dev)
        if include_next_hist:
            assert next_dino_seq is not None and next_dep_seq is not None and next_prev_act is not None
            out["next_dino_seq"] = torch.from_numpy(next_dino_seq).to(dev)
            out["next_dep_seq"] = torch.from_numpy(next_dep_seq).to(dev)
            out["next_prev_act"] = torch.from_numpy(next_prev_act).to(dev)
            if next_vj_seq is not None:
                out["next_vj_seq"] = torch.from_numpy(next_vj_seq).to(dev)
        return out

    def sample_judge_batch(
        self,
        batch_size: int,
        device: torch.device | str,
        rng: np.random.Generator,
        priority_ep_ids: set[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        wins = [e for e in self.episodes if e.is_coach_win]
        fails = [e for e in self.episodes if e.is_coach_judged and not e.is_coach_win]
        babbles = [e for e in self.episodes if e.source == "babble"]
        neg_pool = fails if fails else babbles
        if not wins and not neg_pool:
            neg_pool = list(self.episodes)

        prio_wins = [e for e in wins if priority_ep_ids and e.ep_id in priority_ep_ids]
        prio_fails = [e for e in fails if priority_ep_ids and e.ep_id in priority_ep_ids]

        b = int(batch_size)
        p_shape = self.episodes[0].dino_p.shape[1:]
        d_shape = self.episodes[0].depth_map.shape[1:]
        dino_p = np.empty((b, *p_shape), dtype=np.float16)
        depth_map = np.empty((b, *d_shape), dtype=np.float16)
        dino_p0 = np.empty((b, *p_shape), dtype=np.float16)
        depth_map0 = np.empty((b, *d_shape), dtype=np.float16)
        t_succ = np.zeros(b, dtype=np.float32)
        t_prog = np.zeros(b, dtype=np.float32)

        for i in range(b):
            u = float(rng.random())
            if wins and u < 0.42:
                pool = prio_wins if (prio_wins and rng.random() < 0.45) else wins
                ep = pool[int(rng.integers(0, len(pool)))]
                t_win = _map_coach_win_tick(ep.judge_verdict or {}, ep.num_ticks)
                f_win = min(ep.num_ticks, t_win + 1)
                f_hi = min(ep.num_ticks, f_win + 8)
                f_idx = int(rng.integers(f_win, f_hi + 1))
                succ, prog = 1.0, 1.0
            elif wins and u < 0.68:
                ep = wins[int(rng.integers(0, len(wins)))]
                t_win = _map_coach_win_tick(ep.judge_verdict or {}, ep.num_ticks)
                f_win = max(1, min(ep.num_ticks, t_win + 1))
                f_idx = int(rng.integers(0, f_win))
                succ = 0.0
                prog = float(0.8 * (f_idx / max(1, f_win)))
            else:
                pool = prio_fails if (prio_fails and rng.random() < 0.5) else (neg_pool if neg_pool else wins)
                ep = pool[int(rng.integers(0, len(pool)))]
                n_f = ep.num_ticks + 1
                if rng.random() < 0.6:
                    f_idx = int(rng.integers(max(1, n_f // 2), n_f)) if n_f > 1 else 0
                else:
                    f_idx = int(rng.integers(0, n_f))
                succ = 0.0
                ep_prog = min(0.85, ep.coach_progress) if ep.is_coach_judged else 0.0
                prog = float(ep_prog * (f_idx / max(1, ep.num_ticks)))

            dino_p[i] = ep.dino_p[f_idx]
            depth_map[i] = ep.depth_map[f_idx]
            dino_p0[i] = ep.dino_p[0]
            depth_map0[i] = ep.depth_map[0]
            t_succ[i] = succ
            t_prog[i] = prog

        dev = torch.device(device)
        boot = (torch.rand(b, self.cfg.judge_ens, device=dev) < 0.8).float()
        empty_rows = boot.sum(dim=1) == 0
        if empty_rows.any():
            boot[empty_rows, 0] = 1.0
        return (
            torch.from_numpy(dino_p).to(dev),
            torch.from_numpy(depth_map).to(dev),
            torch.from_numpy(dino_p0).to(dev),
            torch.from_numpy(depth_map0).to(dev),
            torch.from_numpy(t_succ).to(dev),
            torch.from_numpy(t_prog).to(dev),
            boot,
        )


class _ScheduledVisuoMotorArm(VisuoMotorArm):
    @torch.no_grad()
    def act_scheduled(
        self,
        frames: np.ndarray,
        first: np.ndarray,
        *,
        temp: float = 0.25,
        noise_scale: float = 1.0,
        explore_eps: float = 0.0,
        use_critic: bool = True,
        use_wm_lookahead: bool = False,
        stochastic_btn: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        b = int(frames.shape[0])
        if b != self.bs:
            self.reset(b)
        is_first = np.asarray(first, dtype=bool) | (~self.initialized)
        eye_out = self.eye.step(frames, first=is_first)
        z_t = self.brain.encode_obs(
            eye_out["p"], eye_out["depth_map"], eye_out["vj_grid"] if self.cfg.use_vjepa else None
        )
        self.last_eye, self.last_z = eye_out, z_t

        if not is_first.all():
            self.z_hist = torch.roll(self.z_hist, shifts=-1, dims=1)
            self.z_hist[:, -1] = z_t
            self.act_hist = torch.roll(self.act_hist, shifts=-1, dims=1)
            self.act_hist[:, -1] = self.prev_act
        if is_first.any():
            if is_first.all():
                self.z_hist.copy_(z_t.unsqueeze(1).expand(-1, self.cfg.hist_len, -1))
                self.act_hist.zero_()
                self.prev_act.zero_()
            else:
                rst = torch.as_tensor(is_first, device=self.device, dtype=torch.bool)
                self.z_hist[rst] = z_t[rst].unsqueeze(1).expand(-1, self.cfg.hist_len, -1)
                self.act_hist[rst] = 0.0
                self.prev_act[rst] = 0.0
            self.chunk_step[is_first] = self.exec_steps
            self.initialized[is_first] = True

        need_replan = (self.chunk_step >= self.exec_steps) | is_first
        if need_replan.any():
            kw = dict(
                M=self.cfg.n_samples,
                use_critic=use_critic,
                use_wm_lookahead=use_wm_lookahead,
                temp=float(temp),
                noise_scale=float(noise_scale),
                stochastic_btn=bool(stochastic_btn),
                wm_bonus=0.25 if use_wm_lookahead else 0.0,
            )
            if need_replan.all():
                h_r = self.brain.encode_history(self.z_hist, self.act_hist)
                c_cont, _, c_btn = self.brain.select_best_chunk(h_r, z_t=z_t, **kw)
                self.chunk_cont.copy_(c_cont)
                self.chunk_btn.copy_(c_btn)
            else:
                idx_r = torch.as_tensor(np.nonzero(need_replan)[0], device=self.device, dtype=torch.long)
                h_r = self.brain.encode_history(self.z_hist[idx_r], self.act_hist[idx_r])
                c_cont, _, c_btn = self.brain.select_best_chunk(h_r, z_t=z_t[idx_r], **kw)
                self.chunk_cont[idx_r] = c_cont
                self.chunk_btn[idx_r] = c_btn
            self.chunk_step[need_replan] = 0

        step_t = torch.as_tensor(np.minimum(self.chunk_step, self.cfg.chunk_len - 1), device=self.device, dtype=torch.long)
        b_idx = torch.arange(b, device=self.device)
        act_cont = self.chunk_cont[b_idx, step_t]
        act_btn = self.chunk_btn[b_idx, step_t]

        cont_np = act_cont.float().cpu().numpy().astype(np.float32)
        btn_np = (act_btn.float().cpu().numpy() > 0.5).astype(np.uint8)
        if explore_eps > 0.0:
            gen = rng if rng is not None else np.random.default_rng()
            cont_np = np.clip(
                cont_np + gen.normal(0.0, float(explore_eps), size=cont_np.shape).astype(np.float32),
                -1.0,
                1.0,
            )
        prev_np = np.concatenate([cont_np, btn_np.astype(np.float32)], axis=-1)
        self.prev_act = torch.from_numpy(prev_np).to(device=self.device, dtype=self.z_hist.dtype)
        self.chunk_step += 1
        return cont_np, btn_np, eye_out


class UniversalTrainer:
    def __init__(
        self,
        domain: str,
        out_dir: str | Path,
        cfg: TrainConfig | None = None,
        brain_cfg: BrainConfig | None = None,
        device: str | torch.device = "cuda:0",
        coach: FrontierCoach | None = None,
        tri_eye: Any | None = None,
        env_kwargs: dict[str, Any] | None = None,
        fleet_kwargs: dict[str, Any] | None = None,
        env_factory: Callable[[], DomainEnv] | None = None,
        fleet_factory: Callable[[int], DomainFleet] | None = None,
    ) -> None:
        self.domain = str(domain)
        self.out_dir = Path(out_dir).resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.episodes_dir = self.out_dir / "episodes"
        self.sheets_dir = self.out_dir / "sheets"
        self.log_path = self.out_dir / "train_log.jsonl"
        self.cfg = cfg or TrainConfig()
        self.device = torch.device(device)
        self.coach = coach
        self.env_kwargs = dict(env_kwargs or {})
        self.fleet_kwargs = dict(fleet_kwargs or {})
        self._env_factory = env_factory
        self._fleet_factory = fleet_factory
        self.rng = np.random.default_rng(int(self.cfg.seed))
        torch.manual_seed(int(self.cfg.seed))

        with self._make_env() as probe_env:
            self.spec: EnvSpec = probe_env.spec

        self.brain_cfg = brain_cfg or BrainConfig(
            cont_dim=self.spec.cont_dim,
            btn_dim=self.spec.btn_dim,
            use_vjepa=bool(self.cfg.use_vjepa),
        )
        self.brain = VisuoMotorBrain(self.brain_cfg).to(self.device)
        if tri_eye is None:
            from couch.brain.tri_eye import TriEye

            self.eye = TriEye(
                device=self.device,
                batch_size=1,
                use_vjepa=self.brain_cfg.use_vjepa,
                use_cudagraph=False,
            )
        else:
            self.eye = tri_eye

        self.replay = UniversalReplay(
            self.brain_cfg,
            max_episodes=self.cfg.max_episodes,
            protected_frac=self.cfg.protected_frac,
            step_cost=self.cfg.step_cost,
            judge_succ_thresh=self.cfg.judge_succ_thresh,
            judge_sustain=self.cfg.judge_sustain,
        )
        self._init_optimizers()
        self.motor_sheet_path: Path | None = None
        self.strategy_note: str = ""
        self.audit_history: list[bool] = []
        self.audits_total: int = 0
        self.best_px_score: float = -1e9
        self.t0 = time.perf_counter()

    def _init_optimizers(self) -> None:
        enc_params = list(self.brain.vis_enc.parameters()) + list(self.brain.hist_enc.parameters())
        self.opt_enc = torch.optim.AdamW(enc_params, lr=self.cfg.enc_lr, weight_decay=1e-4)
        self.opt_policy = torch.optim.AdamW(self.brain.policy.parameters(), lr=self.cfg.policy_lr, weight_decay=1e-4)
        self.opt_critic = torch.optim.AdamW(
            [p for p in self.brain.critic.parameters() if p.requires_grad],
            lr=self.cfg.critic_lr,
            weight_decay=1e-4,
        )
        self.opt_wm = torch.optim.AdamW(self.brain.world_model.parameters(), lr=self.cfg.wm_lr, weight_decay=1e-4)
        self.opt_judge = torch.optim.AdamW(self.brain.judge.heads.parameters(), lr=self.cfg.judge_lr, weight_decay=1e-4)

    def _make_env(self) -> DomainEnv:
        if self._env_factory is not None:
            return self._env_factory()
        return make_env(self.domain, **self.env_kwargs)

    def _make_fleet(self, n: int) -> DomainFleet:
        if self._fleet_factory is not None:
            return self._fleet_factory(n)
        return DomainFleet(self.domain, n, **self.fleet_kwargs)

    def _coach_stats(self) -> dict[str, Any]:
        if self.coach is None:
            return {"total_calls": 0, "total_usd": 0.0, "calls_by_kind": {}}
        return self.coach.stats()

    def _log(self, entry: dict[str, Any]) -> None:
        row = dict(entry)
        row["elapsed_s"] = round(time.perf_counter() - self.t0, 2)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")

    def _save_episode_sheet(self, ep_id: int, frames: Sequence[np.ndarray], title_prefix: str = "") -> Path:
        idxs = sample_episode_indices(len(frames), num_frames=self.cfg.judge_num_frames)
        sel = [frames[i] for i in idxs]
        labels = [f"#{j + 1} t={i}" + (f" {title_prefix}" if title_prefix and j == len(idxs) - 1 else "") for j, i in enumerate(idxs)]
        out = self.sheets_dir / f"ep_{ep_id:05d}.png"
        return make_contact_sheet(sel, labels, out, cols=min(4, len(sel)), scale=1)

    def resume_from(self, source: str | Path) -> int:
        src = Path(source).resolve()
        if src.is_dir():
            ckpt = src / "phase1_compiled.pt"
            if not ckpt.is_file():
                ckpt = src / "best.pt" if (src / "best.pt").is_file() else src / "latest.pt"
            ep_root = src
            sheet = src / "motor_effect_sheet.png"
            if sheet.is_file():
                self.motor_sheet_path = sheet
        else:
            ckpt = src
            ep_root = src.parent
        if not ckpt.is_file():
            raise FileNotFoundError(f"checkpoint not found under {src}")
        self.brain = VisuoMotorBrain.load(ckpt, device=self.device)
        self.brain_cfg = self.brain.cfg
        self.replay.cfg = self.brain_cfg
        if hasattr(self.eye, "use_vjepa") and bool(self.eye.use_vjepa) != bool(self.brain_cfg.use_vjepa):
            from couch.brain.tri_eye import TriEye

            self.eye = TriEye(
                device=self.device,
                batch_size=1,
                use_vjepa=self.brain_cfg.use_vjepa,
                use_cudagraph=False,
            )
        self._init_optimizers()
        loaded = self.replay.load_episodes_from_dir(ep_root, self.eye)
        for ep in self.replay.episodes:
            score_episode_with_judge(
                self.brain, ep, self.device, succ_thresh=self.cfg.judge_succ_thresh, sustain=self.cfg.judge_sustain
            )
        self.replay.rebuild_all_rewards()
        return loaded

    def run_phase0_motor_probes(self) -> Path:
        spec = self.spec
        n_actions = 2 * spec.cont_dim + spec.btn_dim
        probe_ticks = min(int(self.cfg.probe_ticks), max(2, spec.max_ticks // max(4, n_actions + 2)))
        probe_pairs: list[tuple[str, np.ndarray, np.ndarray]] = []
        eval_summaries: list[dict[str, Any]] = []

        with self._make_env() as env:
            for b_idx in range(max(1, int(self.cfg.n_babble_eps))):
                seed = int(self.cfg.seed) + 100 + b_idx
                frame = env.reset(seed)
                frames = [frame.copy()]
                conts: list[np.ndarray] = []
                btns: list[np.ndarray] = []
                eval_infos: list[dict[str, Any]] = []
                done = False

                def _exec(c_vec: np.ndarray, b_vec: np.ndarray, ticks: int) -> tuple[np.ndarray, np.ndarray]:
                    nonlocal done
                    before = frames[-1].copy()
                    for _ in range(ticks):
                        if done or len(conts) >= spec.max_ticks:
                            break
                        rgb, done, info = env.step(c_vec, b_vec)
                        frames.append(rgb.copy())
                        conts.append(c_vec.copy())
                        btns.append(b_vec.copy())
                        eval_infos.append(info)
                    return before, frames[-1].copy()

                if b_idx == 0:
                    zero_c = np.zeros(spec.cont_dim, dtype=np.float32)
                    zero_b = np.zeros(spec.btn_dim, dtype=np.uint8)
                    settle_t = 15 if spec.max_ticks >= 90 else 0
                    if settle_t > 0:
                        _exec(zero_c, zero_b, settle_t)
                    for ax in range(spec.cont_dim):
                        lbl = spec.action_labels[ax] if ax < len(spec.action_labels) else f"c{ax}"
                        c_pos = zero_c.copy()
                        c_pos[ax] = 1.0
                        b_pos, a_pos = _exec(c_pos, zero_b, probe_ticks)
                        mad_pos = float(np.abs(a_pos.astype(np.float32) - b_pos.astype(np.float32)).mean())

                        c_neg = zero_c.copy()
                        c_neg[ax] = -1.0
                        b_neg, a_neg = _exec(c_neg, zero_b, probe_ticks)
                        if mad_pos < 0.5 and (not done) and len(conts) + probe_ticks <= spec.max_ticks:
                            b_pos, a_pos = _exec(c_pos, zero_b, probe_ticks)
                        probe_pairs.append((f"{lbl}+", b_pos, a_pos))
                        probe_pairs.append((f"{lbl}-", b_neg, a_neg))

                    for bj in range(spec.btn_dim):
                        idx_lbl = spec.cont_dim + bj
                        lbl = spec.action_labels[idx_lbl] if idx_lbl < len(spec.action_labels) else f"b{bj}"
                        b_on = zero_b.copy()
                        b_on[bj] = 1
                        b_before, b_after = _exec(zero_c, b_on, max(2, probe_ticks // 2))
                        probe_pairs.append((f"{lbl}", b_before, b_after))

                smooth_c = np.zeros(spec.cont_dim, dtype=np.float32)
                target_ticks = min(spec.max_ticks, max(len(conts) + 20, min(spec.max_ticks, 96)))
                while not done and len(conts) < target_ticks:
                    if len(conts) % 6 == 0:
                        smooth_c = self.rng.uniform(-1.0, 1.0, size=spec.cont_dim).astype(np.float32)
                    else:
                        smooth_c = np.clip(
                            0.7 * smooth_c + 0.3 * self.rng.uniform(-1.0, 1.0, size=spec.cont_dim).astype(np.float32),
                            -1.0,
                            1.0,
                        )
                    b_vec = (
                        (self.rng.random(spec.btn_dim) < 0.08).astype(np.uint8)
                        if spec.btn_dim > 0
                        else np.zeros(0, dtype=np.uint8)
                    )
                    rgb, done, info = env.step(smooth_c, b_vec)
                    frames.append(rgb.copy())
                    conts.append(smooth_c.copy())
                    btns.append(b_vec.copy())
                    eval_infos.append(info)

                frames_arr = np.stack(frames, axis=0)
                cont_arr = np.stack(conts, axis=0)
                btn_arr = np.stack(btns, axis=0)
                dino_p, depth_map, vj_grid = encode_episode_frames(
                    self.eye, frames_arr, use_vjepa=self.brain_cfg.use_vjepa
                )
                ep_id = self.replay.next_ep_id
                ev_sum = summarize_eval_only_infos(eval_infos, hz=spec.hz)
                eval_summaries.append(ev_sum)
                ep = EpisodeRecord(
                    ep_id=ep_id,
                    source="babble",
                    seed=seed,
                    cont=cont_arr,
                    btn=btn_arr,
                    dino_p=dino_p,
                    depth_map=depth_map,
                    vj_grid=vj_grid,
                    eval_only=ev_sum,
                )
                build_episode_rewards(ep, self.cfg.step_cost, self.cfg.judge_succ_thresh, self.cfg.judge_sustain)
                save_episode_to_disk(self.episodes_dir, ep, frames=frames_arr)
                self.replay.add(ep)

        sheet_path = self.out_dir / "motor_effect_sheet.png"
        if probe_pairs:
            build_motor_effect_sheet(probe_pairs, sheet_path)
            self.motor_sheet_path = sheet_path
        cstats = self._coach_stats()
        self._log(
            {
                "phase": "phase0",
                "episodes_total": len(self.replay),
                "probe_count": len(probe_pairs),
                "motor_sheet": str(sheet_path),
                "paid_calls_total": cstats["total_calls"],
                "paid_usd_total": cstats["total_usd"],
                "eval_only": _aggregate_eval_only_batch(eval_summaries),
            }
        )
        return sheet_path

    def _train_judge(self, steps: int, priority_ep_ids: set[int] | None = None) -> float:
        if steps <= 0 or len(self.replay) == 0:
            return 0.0
        self.brain.judge.train()
        losses: list[float] = []
        for _ in range(int(steps)):
            p, d, p0, d0, ts, tp, boot = self.replay.sample_judge_batch(
                self.cfg.batch_size, self.device, self.rng, priority_ep_ids=priority_ep_ids
            )
            self.opt_judge.zero_grad(set_to_none=True)
            loss, _ = self.brain.judge.loss(p, d, p0, d0, ts, tp, boot_mask=boot)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.brain.judge.heads.parameters(), self.cfg.grad_clip)
            self.opt_judge.step()
            losses.append(float(loss.detach()))
        return float(np.mean(losses))

    def _train_wm_warmup(self, steps: int) -> float:
        if steps <= 0 or len(self.replay) == 0:
            return 0.0
        self.brain.train()
        enc_and_wm = list(self.brain.vis_enc.parameters()) + list(self.brain.hist_enc.parameters()) + list(self.brain.world_model.parameters())
        losses: list[float] = []
        for _ in range(int(steps)):
            batch = self.replay.sample_transitions(
                self.cfg.batch_size, self.device, self.rng, allow_tail=False, include_next_hist=False
            )
            self.opt_enc.zero_grad(set_to_none=True)
            self.opt_wm.zero_grad(set_to_none=True)
            z_seq, h_t = self.brain.encode_sequence(
                batch["dino_seq"], batch["dep_seq"], batch["prev_act"], batch.get("vj_seq")
            )
            with torch.no_grad():
                z_next = self.brain.encode_obs(batch["next_dino_p"], batch["next_dep"], batch.get("next_vj"))
            l_wm, _ = self.brain.world_model.loss(
                h_t, batch["chunk_flat"], z_seq[:, -1], z_next, batch["reward"], batch["done"], update_rms=True
            )
            l_wm.backward()
            torch.nn.utils.clip_grad_norm_(enc_and_wm, self.cfg.grad_clip)
            self.opt_wm.step()
            self.opt_enc.step()
            losses.append(float(l_wm.detach()))
        return float(np.mean(losses))

    def _phase1_policy_pool(self) -> tuple[list[EpisodeRecord], np.ndarray]:
        wins = [e for e in self.replay.episodes if e.is_coach_win]
        if len(wins) >= 3:
            w = np.array(
                [1.0 + 0.5 * (1.0 - (e.pixel_win_tick or e.num_ticks) / max(1, self.spec.max_ticks)) for e in wins],
                dtype=np.float64,
            )
            return wins, w
        top_prog = [e for e in self.replay.episodes if e.is_coach_judged and (not e.is_coach_win) and e.coach_progress >= 0.15]
        pool = wins + top_prog
        if pool:
            w = np.array([1.0 if e.is_coach_win else 0.25 * e.coach_progress for e in pool], dtype=np.float64)
            return pool, w
        coach_eps = [e for e in self.replay.episodes if e.source == "coach"]
        if coach_eps:
            return coach_eps, np.ones(len(coach_eps), dtype=np.float64)
        return list(self.replay.episodes), np.ones(len(self.replay.episodes), dtype=np.float64)

    def _compile_phase1_models(self) -> dict[str, float]:
        l_judge = self._train_judge(self.cfg.phase1_judge_steps)
        for ep in self.replay.episodes:
            score_episode_with_judge(
                self.brain, ep, self.device, succ_thresh=self.cfg.judge_succ_thresh, sustain=self.cfg.judge_sustain
            )
        self.replay.rebuild_all_rewards()

        l_wm_warm = self._train_wm_warmup(self.cfg.phase1_wm_steps)

        pol_pool, pol_ep_w = self._phase1_policy_pool()
        all_params = (
            list(self.brain.vis_enc.parameters())
            + list(self.brain.hist_enc.parameters())
            + list(self.brain.policy.parameters())
            + [p for p in self.brain.critic.parameters() if p.requires_grad]
            + list(self.brain.world_model.parameters())
        )
        self.brain.train()
        wm_ls, q_ls, v_ls, pol_ls = [], [], [], []
        n_steps = max(1, int(self.cfg.phase1_compile_steps))
        sched_enc = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt_enc, T_max=n_steps, eta_min=5e-5)
        sched_pol = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt_policy, T_max=n_steps, eta_min=5e-5)
        for _ in range(n_steps):
            self.opt_enc.zero_grad(set_to_none=True)
            self.opt_wm.zero_grad(set_to_none=True)
            self.opt_critic.zero_grad(set_to_none=True)
            self.opt_policy.zero_grad(set_to_none=True)

            b_cr = self.replay.sample_transitions(
                self.cfg.batch_size, self.device, self.rng, allow_tail=False, include_next_hist=True
            )
            with torch.no_grad():
                z_seq_c, h_cr = self.brain.encode_sequence(
                    b_cr["dino_seq"], b_cr["dep_seq"], b_cr["prev_act"], b_cr.get("vj_seq")
                )
                _, next_h_cr = self.brain.encode_sequence(
                    b_cr["next_dino_seq"], b_cr["next_dep_seq"], b_cr["next_prev_act"], b_cr.get("next_vj_seq")
                )
                z_next = self.brain.encode_obs(b_cr["next_dino_p"], b_cr["next_dep"], b_cr.get("next_vj"))
            l_wm, _ = self.brain.world_model.loss(
                h_cr, b_cr["chunk_flat"], z_seq_c[:, -1], z_next, b_cr["reward"], b_cr["done"], update_rms=True
            )
            (0.25 * l_wm).backward()
            l_q, l_v = self.brain.critic.iql_losses(h_cr, b_cr["chunk_flat"], b_cr["reward"], next_h_cr, b_cr["done"])
            (0.5 * (l_q + l_v)).backward()

            b_pol = self.replay.sample_transitions(
                self.cfg.batch_size,
                self.device,
                self.rng,
                pool=pol_pool,
                ep_weights=pol_ep_w,
                allow_tail=True,
                include_next_hist=False,
            )
            _, h_pol = self.brain.encode_sequence(
                b_pol["dino_seq"], b_pol["dep_seq"], b_pol["prev_act"], b_pol.get("vj_seq")
            )
            w_p = b_pol["sample_w"]
            w_p = w_p / w_p.mean().clamp_min(1e-3)
            l_pol = self.brain.policy.flow_loss(h_pol, b_pol["tgt_cont"], weights=w_p) + self.brain.policy.btn_loss(
                h_pol, b_pol["tgt_cont"], b_pol["tgt_btn"], weights=w_p
            )
            l_pol.backward()

            torch.nn.utils.clip_grad_norm_(all_params, self.cfg.grad_clip)
            self.opt_wm.step()
            self.opt_critic.step()
            self.opt_policy.step()
            self.opt_enc.step()
            sched_enc.step()
            sched_pol.step()
            self.brain.critic.soft_update(self.cfg.tau_ema)

            wm_ls.append(float(l_wm.detach()))
            q_ls.append(float(l_q.detach()))
            v_ls.append(float(l_v.detach()))
            pol_ls.append(float(l_pol.detach()))

        return {
            "judge": round(l_judge, 5),
            "wm_warmup": round(l_wm_warm, 5),
            "wm": round(float(np.mean(wm_ls)), 5) if wm_ls else 0.0,
            "q": round(float(np.mean(q_ls)), 5) if q_ls else 0.0,
            "v": round(float(np.mean(v_ls)), 5) if v_ls else 0.0,
            "policy": round(float(np.mean(pol_ls)), 5) if pol_ls else 0.0,
        }

    def run_phase1_coach_compile(self) -> Path:
        if self.coach is None:
            raise RuntimeError("Phase 1 requires a FrontierCoach instance")
        spec = self.spec
        coach_eps: list[EpisodeRecord] = []
        coach_sheets: list[tuple[EpisodeRecord, Path]] = []
        eval_summaries: list[dict[str, Any]] = []
        diag_trigger = max(2, int(self.cfg.n_coach_eps) // 4)
        diagnosed = False

        with self._make_env() as env:
            for c_idx in range(int(self.cfg.n_coach_eps)):
                ep_id = self.replay.next_ep_id
                seed = int(self.cfg.seed) + 1000 + c_idx
                frame = env.reset(seed)
                frames = [frame.copy()]
                conts: list[np.ndarray] = []
                btns: list[np.ndarray] = []
                eval_infos: list[dict[str, Any]] = []

                session_id: str | None = None
                prev_action_str = "none (start of episode)"
                recent_frames = [frame.copy()]
                tick = 0
                done = False

                for step_idx in range(int(self.cfg.max_coach_steps)):
                    if done or tick >= spec.max_ticks:
                        break
                    try:
                        directive, session_id = self.coach.plan_step(
                            frames_recent=recent_frames,
                            prev_action_str=prev_action_str,
                            brief=spec.brief,
                            cont_dim=spec.cont_dim,
                            btn_dim=spec.btn_dim,
                            action_labels=spec.action_labels,
                            motor_sheet_path=self.motor_sheet_path,
                            step_idx=step_idx,
                            max_ticks=spec.max_ticks,
                            tick=tick,
                            strategy_note=self.strategy_note,
                            session_id=session_id,
                            episode_id=ep_id,
                            domain=spec.name,
                            hz=spec.hz,
                        )
                    except Exception:
                        if step_idx == 0:
                            raise
                        break

                    c_arr = np.asarray(directive["cont"], dtype=np.float32).reshape(spec.cont_dim)
                    b_arr = (
                        np.asarray(directive["btn"], dtype=np.uint8).reshape(spec.btn_dim)
                        if spec.btn_dim > 0
                        else np.zeros(0, dtype=np.uint8)
                    )
                    n_hold = min(max(1, int(directive["ticks"])), spec.max_ticks - tick)
                    new_recent = [frames[-1]]
                    for _ in range(n_hold):
                        rgb, done, info = env.step(c_arr, b_arr)
                        frames.append(rgb.copy())
                        conts.append(c_arr.copy())
                        btns.append(b_arr.copy())
                        eval_infos.append(info)
                        new_recent.append(rgb.copy())
                        tick += 1
                        if done:
                            break
                    recent_frames = new_recent
                    prev_action_str = (
                        f"cont={[round(float(x), 2) for x in c_arr]} btn={b_arr.tolist()} "
                        f"for {n_hold} ticks (plan: {directive.get('plan', '')[:80]})"
                    )
                    if bool(directive.get("done_claim", False)) and tick >= min(8, spec.max_ticks):
                        extra = min(max(0, 4 - n_hold), spec.max_ticks - tick)
                        for _ in range(extra):
                            rgb, done, info = env.step(c_arr, b_arr)
                            frames.append(rgb.copy())
                            conts.append(c_arr.copy())
                            btns.append(b_arr.copy())
                            eval_infos.append(info)
                            tick += 1
                            if done:
                                break
                        break

                verdict = self.coach.judge_episode(
                    frames,
                    list(range(len(frames))),
                    spec.brief,
                    num_frames=self.cfg.judge_num_frames,
                    episode_id=ep_id,
                    domain=spec.name,
                )
                verdict["num_panels"] = min(int(self.cfg.judge_num_frames), len(frames))

                frames_arr = np.stack(frames, axis=0)
                cont_arr = np.stack(conts, axis=0) if conts else np.zeros((0, spec.cont_dim), dtype=np.float32)
                btn_arr = np.stack(btns, axis=0) if btns else np.zeros((0, spec.btn_dim), dtype=np.uint8)
                dino_p, depth_map, vj_grid = encode_episode_frames(
                    self.eye, frames_arr, use_vjepa=self.brain_cfg.use_vjepa
                )
                ev_sum = summarize_eval_only_infos(eval_infos, hz=spec.hz)
                eval_summaries.append(ev_sum)
                ep = EpisodeRecord(
                    ep_id=ep_id,
                    source="coach",
                    seed=seed,
                    cont=cont_arr,
                    btn=btn_arr,
                    dino_p=dino_p,
                    depth_map=depth_map,
                    vj_grid=vj_grid,
                    judge_verdict=verdict,
                    eval_only=ev_sum,
                )
                build_episode_rewards(ep, self.cfg.step_cost, self.cfg.judge_succ_thresh, self.cfg.judge_sustain)
                save_episode_to_disk(self.episodes_dir, ep, frames=frames_arr)
                sheet = self._save_episode_sheet(ep_id, frames, title_prefix=f"s={verdict['success']}")
                self.replay.add(ep)
                coach_eps.append(ep)
                coach_sheets.append((ep, sheet))

                n_wins = sum(1 for e in coach_eps if e.is_coach_win)
                if (not diagnosed) and (c_idx + 1 >= diag_trigger) and n_wins == 0 and (c_idx + 1 < int(self.cfg.n_coach_eps)):
                    diag_items = [
                        {
                            "sheet_path": str(sh),
                            "summary": (
                                f"progress={e.coach_progress:.2f}, "
                                f"milestone={e.judge_verdict.get('milestone', '') if e.judge_verdict else ''}, "
                                f"reason={e.judge_verdict.get('reason', '') if e.judge_verdict else ''}"
                            ),
                        }
                        for e, sh in coach_sheets[-3:]
                    ]
                    self.strategy_note = self.coach.diagnose_attempts(
                        diag_items,
                        spec.brief,
                        prev_strategy=self.strategy_note,
                        episode_id=f"diag_{c_idx}",
                        domain=spec.name,
                    )
                    (self.out_dir / "train_only_strategy.txt").write_text(self.strategy_note, encoding="utf-8")
                    diagnosed = True

        losses = self._compile_phase1_models()
        ckpt_path = self.out_dir / "phase1_compiled.pt"
        self.brain.save(ckpt_path)
        self.brain.save(self.out_dir / "latest.pt")
        if not (self.out_dir / "best.pt").is_file():
            self.brain.save(self.out_dir / "best.pt")

        px_stats = compute_pure_pixel_round_score(coach_eps, spec.max_ticks)
        cstats = self._coach_stats()
        self._log(
            {
                "phase": "phase1",
                "episodes_total": len(self.replay),
                "replay_protected": self.replay.protected_count(),
                "coach_wins": sum(1 for e in coach_eps if e.is_coach_win),
                "coach_eps": len(coach_eps),
                "diagnosed": diagnosed,
                **px_stats,
                "losses": losses,
                "paid_calls_total": cstats["total_calls"],
                "paid_usd_total": cstats["total_usd"],
                "paid_calls_by_kind": cstats["calls_by_kind"],
                "eval_only": _aggregate_eval_only_batch(eval_summaries),
            }
        )
        return ckpt_path

    def _collect_ownplay_round(
        self,
        round_idx: int,
        *,
        temp: float,
        noise_scale: float,
        explore_eps: float,
    ) -> list[tuple[EpisodeRecord, np.ndarray]]:
        spec = self.spec
        n_total = int(self.cfg.eps_per_round)
        batch_n = max(1, min(int(self.cfg.fleet_size), n_total))
        collected: list[tuple[EpisodeRecord, np.ndarray]] = []
        self.brain.eval()
        arm = _ScheduledVisuoMotorArm(
            self.brain,
            device=self.device,
            batch_size=batch_n,
            tri_eye=self.eye,
            use_cudagraph=False,
        )

        with self._make_fleet(batch_n) as fleet:
            done_eps = 0
            while done_eps < n_total:
                use_n = min(batch_n, n_total - done_eps)
                seeds = [int(self.cfg.seed) + 10000 + round_idx * 1000 + done_eps + i for i in range(batch_n)]
                obs = fleet.reset(seeds)
                arm.reset(batch_n)

                frames_buf = [[] for _ in range(use_n)]
                cont_buf = [[] for _ in range(use_n)]
                btn_buf = [[] for _ in range(use_n)]
                p_buf = [[] for _ in range(use_n)]
                d_buf = [[] for _ in range(use_n)]
                v_buf = [[] for _ in range(use_n)] if self.brain_cfg.use_vjepa else None
                info_buf: list[list[dict[str, Any]]] = [[] for _ in range(use_n)]

                for i in range(use_n):
                    frames_buf[i].append(obs[i].copy())

                alive = np.ones(batch_n, dtype=bool)
                use_cr_all = bool(round_idx >= 2)
                act_gains = np.ones((batch_n, 1), dtype=np.float32)
                if batch_n >= 2 and explore_eps > 0.0:
                    half = batch_n // 2
                    act_gains[half:, 0] = self.rng.uniform(1.06, 1.35, size=batch_n - half).astype(np.float32)
                for t in range(spec.max_ticks):
                    first_mask = np.full(batch_n, t == 0, dtype=bool)
                    cont_np, btn_np, eye_out = arm.act_scheduled(
                        obs,
                        first_mask,
                        temp=temp,
                        noise_scale=noise_scale,
                        explore_eps=explore_eps,
                        use_critic=use_cr_all,
                        use_wm_lookahead=self.cfg.use_wm_lookahead_explore,
                        stochastic_btn=True,
                        rng=self.rng,
                    )
                    cont_np = np.clip(cont_np * act_gains, -1.0, 1.0).astype(np.float32)
                    p_cpu = eye_out["p"].detach().cpu().numpy().astype(np.float16, copy=True)
                    d_cpu = eye_out["depth_map"].detach().cpu().numpy().astype(np.float16, copy=True)
                    v_cpu = (
                        eye_out["vj_grid"].detach().cpu().numpy().astype(np.float16, copy=True)
                        if self.brain_cfg.use_vjepa
                        else None
                    )
                    next_obs, dones, infos = fleet.step(cont_np, btn_np)
                    for i in range(use_n):
                        if alive[i]:
                            p_buf[i].append(p_cpu[i].copy())
                            d_buf[i].append(d_cpu[i].copy())
                            if v_buf is not None and v_cpu is not None:
                                v_buf[i].append(v_cpu[i].copy())
                            cont_buf[i].append(cont_np[i].copy())
                            btn_buf[i].append(btn_np[i].copy())
                            info_buf[i].append(infos[i])
                            frames_buf[i].append(next_obs[i].copy())
                    alive &= ~np.asarray(dones, dtype=bool)
                    obs = next_obs
                    if not alive[:use_n].any():
                        break

                final_eye = self.eye.step(obs, first=np.zeros(batch_n, dtype=bool))
                fp_cpu = final_eye["p"].detach().cpu().numpy().astype(np.float16, copy=True)
                fd_cpu = final_eye["depth_map"].detach().cpu().numpy().astype(np.float16, copy=True)
                fv_cpu = (
                    final_eye["vj_grid"].detach().cpu().numpy().astype(np.float16, copy=True)
                    if self.brain_cfg.use_vjepa
                    else None
                )
                for i in range(use_n):
                    p_buf[i].append(fp_cpu[i].copy())
                    d_buf[i].append(fd_cpu[i].copy())
                    if v_buf is not None and fv_cpu is not None:
                        v_buf[i].append(fv_cpu[i].copy())

                    ep_id = self.replay.next_ep_id + len(collected)
                    ep = EpisodeRecord(
                        ep_id=ep_id,
                        source="ownplay",
                        seed=seeds[i],
                        cont=np.stack(cont_buf[i], axis=0).copy(),
                        btn=np.stack(btn_buf[i], axis=0).copy(),
                        dino_p=np.stack(p_buf[i], axis=0).copy(),
                        depth_map=np.stack(d_buf[i], axis=0).copy(),
                        vj_grid=np.stack(v_buf[i], axis=0).copy() if v_buf is not None else None,
                        eval_only=summarize_eval_only_infos(info_buf[i], hz=spec.hz),
                    )
                    collected.append((ep, np.stack(frames_buf[i], axis=0).copy()))
                done_eps += use_n
        return collected

    def _imagination_policy_loss(self) -> tuple[torch.Tensor, float]:
        pool = list(self.replay.episodes)
        b_img = min(int(self.cfg.img_batch_size), max(4, self.cfg.batch_size))
        batch = self.replay.sample_transitions(
            b_img, self.device, self.rng, pool=pool, allow_tail=True, include_next_hist=False
        )
        z_seq, h_t = self.brain.encode_sequence(
            batch["dino_seq"], batch["dep_seq"], batch["prev_act"], batch.get("vj_seq")
        )
        h_len = self.brain_cfg.hist_len
        d_model = self.brain_cfg.d_model
        m = int(self.cfg.img_samples)
        disc = float(self.brain_cfg.gamma ** self.brain_cfg.chunk_len)

        with torch.no_grad():
            h_det = h_t.detach()
            z_seq_det = z_seq.detach()
            z_t_det = z_seq_det[:, -1]
            cont_m, _, btn_b_m = self.brain.policy.sample_chunks(
                h_det,
                n_samples=m,
                ode_steps=self.brain_cfg.ode_steps,
                noise_scale=1.1,
                stochastic_btn=(self.brain_cfg.btn_dim > 0),
            )
            cont_m = (cont_m + float(self.cfg.img_act_noise) * torch.randn_like(cont_m)).clamp(-1.0, 1.0)
            chunk_flat_m = torch.cat([cont_m, btn_b_m], dim=-1).reshape(b_img, m, self.brain_cfg.chunk_flat_dim)
            h_exp = h_det.unsqueeze(1).expand(b_img, m, d_model)
            z_exp = z_t_det.unsqueeze(1).expand(b_img, m, d_model)
            z_next_m, r_m, r_std_m, p_done_m, dz_std_m = self.brain.world_model.predict(h_exp, chunk_flat_m, z_t=z_exp)

            last_act_m = torch.cat([cont_m[:, :, -1], btn_b_m[:, :, -1]], dim=-1)
            if h_len > 1:
                z_next_seq = torch.cat(
                    [z_seq_det[:, 1:].unsqueeze(1).expand(b_img, m, h_len - 1, d_model), z_next_m.unsqueeze(2)],
                    dim=2,
                )
                act_next_seq = torch.cat(
                    [
                        batch["prev_act"][:, 1:].unsqueeze(1).expand(b_img, m, h_len - 1, self.brain_cfg.act_dim),
                        last_act_m.unsqueeze(2),
                    ],
                    dim=2,
                )
            else:
                z_next_seq = z_next_m.unsqueeze(2)
                act_next_seq = last_act_m.unsqueeze(2)

            h_next_m = self.brain.encode_history(
                z_next_seq.reshape(b_img * m, h_len, d_model),
                act_next_seq.reshape(b_img * m, h_len, self.brain_cfg.act_dim),
            )
            v_next_m = self.brain.critic.value(h_next_m).view(b_img, m)
            unc_m = r_std_m + dz_std_m
            q_img = r_m + (1.0 - p_done_m) * disc * v_next_m - float(self.cfg.img_unc_lambda) * unc_m
            v_cur = self.brain.critic.value(h_det).unsqueeze(1)
            img_adv = q_img - v_cur
            valid = (img_adv > float(self.cfg.img_margin)) & (unc_m < float(self.cfg.img_unc_cap))
            masked_q = torch.where(valid, q_img, torch.full_like(q_img, -1e9))
            best_m = masked_q.argmax(dim=1)
            b_idx = torch.arange(b_img, device=self.device)
            has_valid = valid[b_idx, best_m]
            accept_rate = float(has_valid.float().mean().item())

        if not bool(has_valid.any()):
            return h_t.new_zeros(()), accept_rate

        sel_b = b_idx[has_valid]
        sel_m = best_m[has_valid]
        h_sel = h_t[has_valid]
        cont_sel = cont_m[sel_b, sel_m]
        btn_sel = btn_b_m[sel_b, sel_m]
        adv_sel = img_adv[sel_b, sel_m]
        w_img = torch.exp((adv_sel / float(self.brain_cfg.awr_beta)).clamp(0.0, 2.0))
        w_img = w_img / w_img.mean().clamp_min(1.0)
        l_img = self.brain.policy.flow_loss(h_sel, cont_sel, weights=w_img) + self.brain.policy.btn_loss(
            h_sel, cont_sel, btn_sel, weights=w_img
        )
        return l_img, accept_rate

    def _rl_update_round(self, steps: int) -> dict[str, float]:
        self.brain.train()
        all_params = (
            list(self.brain.vis_enc.parameters())
            + list(self.brain.hist_enc.parameters())
            + list(self.brain.policy.parameters())
            + [p for p in self.brain.critic.parameters() if p.requires_grad]
            + list(self.brain.world_model.parameters())
        )
        wm_ls, q_ls, v_ls, pol_ls, img_ls, acc_rs = [], [], [], [], [], []
        ep_w_rl = np.array(
            [
                (2.0 + 1.5 * (1.0 - (e.pixel_win_tick or e.num_ticks) / max(1, self.spec.max_ticks)))
                if (e.is_coach_win or e.pixel_win)
                else (1.0 + e.pixel_progress if e.source == "ownplay" else 0.5)
                for e in self.replay.episodes
            ],
            dtype=np.float64,
        )
        has_any_win = any(e.pixel_win or e.is_coach_win for e in self.replay.episodes)
        win_pool = [e for e in self.replay.episodes if e.pixel_win or e.is_coach_win]
        win_ep_w = (
            np.array(
                [1.0 + 2.0 * (1.0 - (e.pixel_win_tick or e.num_ticks) / max(1, self.spec.max_ticks)) for e in win_pool],
                dtype=np.float64,
            )
            if win_pool
            else None
        )

        for _ in range(int(steps)):
            self.opt_enc.zero_grad(set_to_none=True)
            self.opt_wm.zero_grad(set_to_none=True)
            self.opt_critic.zero_grad(set_to_none=True)
            self.opt_policy.zero_grad(set_to_none=True)

            b_cr = self.replay.sample_transitions(
                self.cfg.batch_size, self.device, self.rng, ep_weights=ep_w_rl, allow_tail=False, include_next_hist=True
            )
            with torch.no_grad():
                z_seq_c, h_cr = self.brain.encode_sequence(
                    b_cr["dino_seq"], b_cr["dep_seq"], b_cr["prev_act"], b_cr.get("vj_seq")
                )
                _, next_h_cr = self.brain.encode_sequence(
                    b_cr["next_dino_seq"], b_cr["next_dep_seq"], b_cr["next_prev_act"], b_cr.get("next_vj_seq")
                )
                z_next = self.brain.encode_obs(b_cr["next_dino_p"], b_cr["next_dep"], b_cr.get("next_vj"))
            l_wm, _ = self.brain.world_model.loss(
                h_cr, b_cr["chunk_flat"], z_seq_c[:, -1], z_next, b_cr["reward"], b_cr["done"], update_rms=True
            )
            (0.25 * l_wm).backward()

            # Mixed 50% IQL-TD + 50% pure-pixel Monte-Carlo return-to-go target for crisp long-horizon Q calibration
            with torch.no_grad():
                v_next = self.brain.critic.value(next_h_cr)
                td_tgt = b_cr["reward"] + (1.0 - b_cr["done"]) * (float(self.brain_cfg.gamma) ** self.brain_cfg.chunk_len) * v_next
                mixed_tgt = 0.5 * td_tgt + 0.5 * b_cr["ret_to_go"]
                q_t = self.brain.critic.q_target_min(h_cr, b_cr["chunk_flat"])
                v_tgt = 0.5 * q_t + 0.5 * b_cr["ret_to_go"]
            q1, q2 = self.brain.critic.q_values(h_cr, b_cr["chunk_flat"])
            l_q = F.smooth_l1_loss(q1, mixed_tgt) + F.smooth_l1_loss(q2, mixed_tgt)
            v_cur = self.brain.critic.value(h_cr)
            l_v = self.brain.critic.expectile_loss(v_tgt - v_cur, self.brain_cfg.iql_tau)
            (0.5 * (l_q + l_v)).backward()

            if has_any_win and win_pool:
                b_pol = self.replay.sample_transitions(
                    self.cfg.batch_size,
                    self.device,
                    self.rng,
                    pool=win_pool,
                    ep_weights=win_ep_w,
                    allow_tail=True,
                    include_next_hist=False,
                )
            else:
                b_pol = self.replay.sample_transitions(
                    self.cfg.batch_size,
                    self.device,
                    self.rng,
                    ep_weights=ep_w_rl,
                    allow_tail=True,
                    include_next_hist=False,
                )
            _, h_pol = self.brain.encode_sequence(
                b_pol["dino_seq"], b_pol["dep_seq"], b_pol["prev_act"], b_pol.get("vj_seq")
            )
            with torch.no_grad():
                h_det = h_pol.detach()
                adv_real = b_pol["ret_to_go"] - self.brain.critic.value(h_det)
                if has_any_win:
                    w_rl = b_pol["is_pixel_win"] * torch.exp((adv_real / 0.15).clamp(-1.0, 2.5))
                    w_tot = w_rl + float(self.cfg.anchor_w) * b_pol["is_verified_win"]
                else:
                    q60 = torch.quantile(b_pol["ret_to_go"], 0.60)
                    elig = ((b_pol["ret_to_go"] >= q60) & (adv_real > -0.02)).float()
                    w_tot = elig * torch.exp((adv_real / 0.15).clamp(-1.0, 2.0))
                if bool((w_tot > 0).any()):
                    w_tot = w_tot / w_tot.mean().clamp_min(1e-3)

            if bool((w_tot > 0).any()):
                l_pol = self.brain.policy.flow_loss(h_pol, b_pol["tgt_cont"], weights=w_tot) + self.brain.policy.btn_loss(
                    h_pol, b_pol["tgt_cont"], b_pol["tgt_btn"], weights=w_tot
                )
                l_pol.backward()
                pol_ls.append(float(l_pol.detach()))
            else:
                pol_ls.append(0.0)

            if self.cfg.use_imagination:
                l_img, acc_r = self._imagination_policy_loss()
                if l_img.requires_grad:
                    (0.12 * l_img).backward()
                img_ls.append(float(l_img.detach()))
                acc_rs.append(acc_r)

            torch.nn.utils.clip_grad_norm_(all_params, self.cfg.grad_clip)
            self.opt_wm.step()
            self.opt_critic.step()
            self.opt_policy.step()
            self.opt_enc.step()
            self.brain.critic.soft_update(self.cfg.tau_ema)

            wm_ls.append(float(l_wm.detach()))
            q_ls.append(float(l_q.detach()))
            v_ls.append(float(l_v.detach()))

        return {
            "wm": round(float(np.mean(wm_ls)), 5) if wm_ls else 0.0,
            "q": round(float(np.mean(q_ls)), 5) if q_ls else 0.0,
            "v": round(float(np.mean(v_ls)), 5) if v_ls else 0.0,
            "policy_real": round(float(np.mean(pol_ls)), 5) if pol_ls else 0.0,
            "policy_img": round(float(np.mean(img_ls)), 5) if img_ls else 0.0,
            "img_accept_rate": round(float(np.mean(acc_rs)), 4) if acc_rs else 0.0,
        }

    def run_phase2_ownplay_rl(self) -> Path:
        # Gentle fine-tuning LR in Phase 2 so Spatial Softmax never scrambles while refining toward faster wins
        for pg in self.opt_enc.param_groups:
            pg["lr"] = min(pg["lr"], 1.0e-4)
        for pg in self.opt_policy.param_groups:
            pg["lr"] = min(pg["lr"], 1.5e-4)
        n_rounds = int(self.cfg.phase2_rounds)
        for r in range(n_rounds):
            frac = r / max(1, n_rounds - 1) if n_rounds > 1 else 1.0
            temp = self.cfg.temp_start + frac * (self.cfg.temp_end - self.cfg.temp_start)
            noise_scale = self.cfg.noise_start + frac * (self.cfg.noise_end - self.cfg.noise_start)
            explore_eps = self.cfg.explore_eps_start + frac * (self.cfg.explore_eps_end - self.cfg.explore_eps_start)

            pairs = self._collect_ownplay_round(r, temp=temp, noise_scale=noise_scale, explore_eps=explore_eps)
            round_eps = [ep for ep, _ in pairs]
            for ep in round_eps:
                score_episode_with_judge(
                    self.brain, ep, self.device, succ_thresh=self.cfg.judge_succ_thresh, sustain=self.cfg.judge_sustain
                )

            recent_n = min(12, len(self.audit_history))
            recent_agree = float(np.mean(self.audit_history[-12:])) if recent_n > 0 else 0.0
            p_audit = float(self.cfg.spot_check_start) * (0.7 ** r)
            round_cap = (
                max(1, int(round(self.cfg.max_audits_per_round * (0.75 ** r))))
                if (self.coach is not None and self.cfg.max_audits_per_round > 0)
                else 0
            )
            if recent_n >= 12 and recent_agree >= 0.92:
                p_audit = min(p_audit, 0.03)
                round_cap = min(round_cap, 1)

            audit_idxs = select_audit_episodes(
                round_eps,
                max_audits=round_cap,
                std_thresh=self.cfg.audit_std_thresh,
                spot_check_prob=p_audit,
                rng=self.rng,
            )
            audited_ids: set[int] = set()
            if self.coach is not None and audit_idxs:
                for idx in audit_idxs:
                    ep, frames_arr = pairs[idx]
                    pred_win = bool(
                        ep.judge_net_score is not None
                        and (
                            ep.judge_net_score.get("sustained_win_tick") is not None
                            or float(ep.judge_net_score.get("max_p_succ", 0.0)) > 0.50
                        )
                    )
                    verdict = self.coach.judge_episode(
                        frames_arr,
                        list(range(len(frames_arr))),
                        self.spec.brief,
                        num_frames=self.cfg.judge_num_frames,
                        episode_id=ep.ep_id,
                        domain=self.spec.name,
                    )
                    verdict["num_panels"] = min(int(self.cfg.judge_num_frames), len(frames_arr))
                    ep.judge_verdict = verdict
                    audited_ids.add(ep.ep_id)
                    self.audits_total += 1
                    self.audit_history.append(pred_win == (int(verdict["success"]) == 1))

            for ep, frames_arr in pairs:
                build_episode_rewards(ep, self.cfg.step_cost, self.cfg.judge_succ_thresh, self.cfg.judge_sustain)
                save_episode_to_disk(self.episodes_dir, ep, frames=frames_arr)
                self.replay.add(ep)

            if round_eps:
                self._save_episode_sheet(round_eps[0].ep_id, pairs[0][1], title_prefix=f"r{r}")

            l_judge = 0.0
            if audited_ids:
                l_judge = self._train_judge(self.cfg.judge_audit_steps, priority_ep_ids=audited_ids)
                for ep in self.replay.episodes:
                    if not ep.is_coach_judged:
                        score_episode_with_judge(
                            self.brain, ep, self.device, succ_thresh=self.cfg.judge_succ_thresh, sustain=self.cfg.judge_sustain
                        )
                self.replay.rebuild_all_rewards()
                for ep, _ in pairs:
                    if not ep.is_coach_judged:
                        save_episode_to_disk(self.episodes_dir, ep, frames=None)

            px_stats = compute_pure_pixel_round_score(round_eps, self.spec.max_ticks)
            promoted = False
            if px_stats["px_score"] > self.best_px_score or not (self.out_dir / "best.pt").is_file():
                self.best_px_score = float(px_stats["px_score"])
                self.brain.save(self.out_dir / "best.pt")
                promoted = True

            rl_losses = self._rl_update_round(self.cfg.phase2_rl_steps)
            rl_losses["judge"] = round(l_judge, 5)
            self.brain.save(self.out_dir / "latest.pt")

            cstats = self._coach_stats()
            recent_n_post = min(12, len(self.audit_history))
            recent_agree_post = float(np.mean(self.audit_history[-12:])) if recent_n_post > 0 else 0.0
            self._log(
                {
                    "phase": "phase2",
                    "round": r,
                    "use_imagination": bool(self.cfg.use_imagination),
                    "episodes_total": len(self.replay),
                    "replay_protected": self.replay.protected_count(),
                    "coach_wins_in_replay": self.replay.coach_win_count(),
                    **px_stats,
                    "promoted_best": promoted,
                    "audits_this_round": len(audited_ids),
                    "audits_total": self.audits_total,
                    "judge_agreement_recent": round(recent_agree_post, 4),
                    "judge_agreement_n": recent_n_post,
                    "p_audit_effective": round(p_audit, 4),
                    "explore": {
                        "temp": round(temp, 4),
                        "noise_scale": round(noise_scale, 4),
                        "eps": round(explore_eps, 4),
                    },
                    "losses": rl_losses,
                    "paid_calls_total": cstats["total_calls"],
                    "paid_usd_total": cstats["total_usd"],
                    "paid_calls_by_kind": cstats["calls_by_kind"],
                    "eval_only": _aggregate_eval_only_batch([e.eval_only for e in round_eps]),
                }
            )
        return self.out_dir / "best.pt"

    def run_all(self) -> Path:
        self.run_phase0_motor_probes()
        self.run_phase1_coach_compile()
        return self.run_phase2_ownplay_rl()

    def save_config(self) -> Path:
        p = self.out_dir / "train_config.json"
        p.write_text(
            json.dumps(
                {"domain": self.domain, "train_cfg": asdict(self.cfg), "brain_cfg": asdict(self.brain_cfg)},
                indent=2,
            ),
            encoding="utf-8",
        )
        return p
