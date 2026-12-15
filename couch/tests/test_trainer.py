from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Sequence

import numpy as np
import pytest
import torch

from couch.adapter.env_proto import DomainEnv, EnvSpec
from couch.brain.trainer import (
    EpisodeRecord,
    TrainConfig,
    UniversalReplay,
    UniversalTrainer,
    build_episode_rewards,
    compute_pure_pixel_round_score,
    encode_episode_frames,
    frames_to_rgb_small_u8,
    select_audit_episodes,
)
from couch.brain.visuomotor import (
    DEPTH_CH,
    DINO_DIM,
    GRID_H,
    GRID_W,
    RGB_H,
    RGB_W,
    BrainConfig,
    VisuoMotorBrain,
    extract_rgb_small,
)
from scripts.eval_universal import parse_seeds, run_eval

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINER_PATH = REPO_ROOT / "couch" / "brain" / "trainer.py"
TRAIN_CLI_PATH = REPO_ROOT / "scripts" / "train_universal.py"
EVAL_CLI_PATH = REPO_ROOT / "scripts" / "eval_universal.py"


class _StubTriEye:
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.bs = 1

    def reset(self, n: int = 1):
        self.bs = int(n)

    def encode_static(self, frames: np.ndarray) -> dict[str, torch.Tensor]:
        arr = np.asarray(frames)
        if arr.ndim == 3:
            arr = arr[None]
        b = arr.shape[0]
        small = arr[:, :GRID_H, :GRID_W].astype(np.float32) / 255.0
        gray = small.mean(axis=-1)
        p = torch.from_numpy(gray.reshape(b, GRID_H * GRID_W, 1)).to(self.device)
        ch = torch.from_numpy(small.reshape(b, GRID_H * GRID_W, 3)).to(self.device)
        p_full = torch.cat([p.expand(-1, -1, DINO_DIM - 3), ch], dim=-1).half()
        d_n = torch.from_numpy(gray).to(self.device)
        return {"p": p_full, "depth_n": d_n}

    def step(self, frames: np.ndarray, first: np.ndarray | None = None) -> dict[str, torch.Tensor]:
        st = self.encode_static(frames)
        d_n = st["depth_n"]
        gx = torch.nn.functional.pad(d_n[:, :, 1:] - d_n[:, :, :-1], (0, 1))
        gy = torch.nn.functional.pad(d_n[:, 1:, :] - d_n[:, :-1, :], (0, 0, 0, 1))
        dd = torch.zeros_like(d_n)
        depth_map = torch.stack([d_n, gx, gy, dd], dim=1).half()
        b = st["p"].shape[0]
        vj = torch.zeros(b, 1024, 8, 8, device=self.device, dtype=torch.float16)
        return {"p": st["p"], "depth_map": depth_map, "vj_grid": vj}


class _MockCoach:
    def __init__(
        self,
        win_from_call: int = 3,
        milestone_proposals: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        self.win_from_call = int(win_from_call)
        self.milestone_proposals = list(milestone_proposals) if milestone_proposals is not None else []
        self.servo_calls = 0
        self.judge_calls = 0
        self.diagnose_calls = 0
        self.milestone_calls = 0
        self.last_diag_items: list[Any] = []
        self.seen_criteria: list[str] = []
        self.seen_milestone_sheets: list[list[str]] = []

    def plan_step(
        self,
        frames_recent: Sequence[np.ndarray],
        prev_action_str: str,
        brief: str,
        cont_dim: int,
        btn_dim: int,
        action_labels: Sequence[str],
        motor_sheet_path=None,
        step_idx: int = 0,
        max_ticks: int = 180,
        tick: int = 0,
        strategy_note: str = "",
        session_id: str | None = None,
        *,
        episode_id: int | str = 0,
        domain: str | None = None,
        hz: float = 10.0,
        model: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        self.servo_calls += 1
        val = 0.4 if (step_idx % 2 == 0) else -0.3
        cont = [val] * cont_dim
        btn = [1 if (step_idx % 2 == 0 and i == 0) else 0 for i in range(btn_dim)]
        return (
            {
                "obs": "mock observation",
                "plan": "move smoothly",
                "cont": cont,
                "btn": btn,
                "ticks": 6,
                "done_claim": step_idx >= 3,
            },
            session_id or f"mock_sid_{episode_id}",
        )

    def judge_episode(
        self,
        frames: Sequence[np.ndarray],
        ticks: Sequence[int],
        brief: str,
        num_frames: int = 8,
        success_criteria: str = "",
        *,
        episode_id: int | str = 0,
        domain: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        self.judge_calls += 1
        if success_criteria:
            self.seen_criteria.append(success_criteria)
        win = 1 if self.judge_calls >= self.win_from_call else 0
        n_panels = min(int(num_frames), len(frames))
        return {
            "success": win,
            "success_frame": max(1, n_panels - 1) if win else None,
            "progress": 1.0 if win else 0.35,
            "milestone": "completed" if win else "approaching",
            "reason": "mock visual confirmation" if win else "not yet completed",
        }

    def diagnose_attempts(
        self,
        episode_summaries_and_sheets: Sequence[Any],
        brief: str,
        prev_strategy: str = "",
        *,
        episode_id: int | str = 0,
        domain: str | None = None,
        model: str | None = None,
    ) -> str:
        self.diagnose_calls += 1
        self.last_diag_items = list(episode_summaries_and_sheets)
        return "Adjust alignment carefully before final action."

    def propose_milestone(
        self,
        brief: str,
        frontier_sheets: Sequence[Path | str],
        completed_milestones: Sequence[dict[str, Any]] = (),
        *,
        episode_id: int | str = 0,
        domain: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        idx = self.milestone_calls
        self.milestone_calls += 1
        self.seen_milestone_sheets.append([str(p) for p in frontier_sheets])
        if idx < len(self.milestone_proposals):
            return dict(self.milestone_proposals[idx])
        is_final = idx >= 1
        return {
            "name": f"stage_{idx}",
            "objective": f"Complete stage {idx} visual objective.",
            "success_criteria": f"Clear confirmation of stage {idx} completion.",
            "is_final_goal": is_final,
            "reason": f"Mock milestone proposal {idx}.",
        }

    def stats(self) -> dict[str, Any]:
        total = self.servo_calls + self.judge_calls + self.diagnose_calls + self.milestone_calls
        return {
            "total_calls": total,
            "total_usd": 0.0,
            "calls_by_kind": {
                "servo": self.servo_calls,
                "judge": self.judge_calls,
                "diagnose": self.diagnose_calls,
                "milestone": self.milestone_calls,
            },
        }


class _SyntheticMultiBtnEnv(DomainEnv):
    def __init__(self, max_ticks: int = 20) -> None:
        self.spec = EnvSpec(
            name="synth_btn",
            cont_dim=2,
            btn_dim=7,
            action_labels=("ax0", "ax1", "b0", "b1", "b2", "b3", "b4", "b5", "b6"),
            brief="Synthetic universal control test brief.",
            max_ticks=int(max_ticks),
            hz=10.0,
        )
        self._t = 0
        self._pos = np.zeros(2, dtype=np.float32)

    def _render(self) -> np.ndarray:
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        cx = int(np.clip(160 + self._pos[0] * 40, 20, 300))
        cy = int(np.clip(120 + self._pos[1] * 40, 20, 220))
        img[cy - 15 : cy + 15, cx - 15 : cx + 15, 0] = 220
        img[10:30, 10:30, 1] = int(min(255, self._t * 10))
        return img

    def reset(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        self._t = 0
        self._pos = rng.uniform(-0.5, 0.5, size=2).astype(np.float32)
        return self._render()

    def step(self, cont: np.ndarray, btn: np.ndarray) -> tuple[np.ndarray, bool, dict]:
        c = np.clip(np.asarray(cont, dtype=np.float32).reshape(2), -1.0, 1.0)
        b = (np.asarray(btn).reshape(7) > 0.5).astype(np.uint8)
        self._pos = np.clip(self._pos + 0.15 * c + 0.05 * float(b[0]), -2.0, 2.0)
        self._t += 1
        done = self._t >= self.spec.max_ticks
        return self._render(), done, {"success": bool(self._pos[0] > 1.0), "stage": int(self._pos[0] > 0.5)}

    def close(self) -> None:
        pass


class _SyntheticMultiBtnFleet:
    def __init__(self, n: int, max_ticks: int = 20) -> None:
        self.envs = [_SyntheticMultiBtnEnv(max_ticks=max_ticks) for _ in range(n)]
        self.spec = self.envs[0].spec
        self.n = n

    def reset(self, seeds: Sequence[int]) -> np.ndarray:
        return np.stack([e.reset(int(s)) for e, s in zip(self.envs, seeds, strict=True)], axis=0)

    def step(self, cont: np.ndarray, btn: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        frames, dones, infos = [], [], []
        for e, c, b in zip(self.envs, cont, btn, strict=True):
            f, d, inf = e.step(c, b)
            frames.append(f)
            dones.append(d)
            infos.append(inf)
        return np.stack(frames, axis=0), np.asarray(dones, dtype=bool), infos

    def close(self) -> None:
        for e in self.envs:
            e.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def test_trainer_ast_and_source_purity():
    trainer_src = TRAINER_PATH.read_text(encoding="utf-8")
    train_cli_src = TRAIN_CLI_PATH.read_text(encoding="utf-8")
    eval_cli_src = EVAL_CLI_PATH.read_text(encoding="utf-8")

    forbidden_game_tokens = (
        "mario",
        "castle",
        "cube",
        "tray",
        "barrier",
        "bridge",
        "star",
        "water",
        "moat",
        "peach",
        "lakitu",
        "goomba",
        "bowser",
        "gripper",
        "grasp",
        "gantry",
        "coin",
    )
    trainer_only_forbidden = forbidden_game_tokens + ("arm3d", "sm64", "panda", "conveyor", "bin")

    for tok in trainer_only_forbidden:
        pat = re.compile(rf"(?<![a-zA-Z0-9]){re.escape(tok)}(?![a-zA-Z0-9])", re.IGNORECASE)
        assert not pat.search(trainer_src), f"Game/domain-specific token {tok!r} found in trainer.py!"

    for path, src in ((TRAIN_CLI_PATH, train_cli_src), (EVAL_CLI_PATH, eval_cli_src)):
        for tok in forbidden_game_tokens:
            pat = re.compile(rf"(?<![a-zA-Z0-9]){re.escape(tok)}(?![a-zA-Z0-9])", re.IGNORECASE)
            assert not pat.search(src), f"Game-specific token {tok!r} found in {path.name}!"

    # AST H1 isolation audit: training/reward/replay/audit/promotion functions NEVER reference eval_only
    tree = ast.parse(trainer_src)
    strict_h1_funcs = {
        "frames_to_rgb_small_u8",
        "build_episode_rewards",
        "_map_coach_win_tick",
        "_milestone_win_info",
        "compute_pure_pixel_round_score",
        "select_audit_episodes",
        "_select_failure_coach_seeds",
        "score_episode_with_judge",
        "add",
        "_evict_if_needed",
        "rebuild_all_rewards",
        "sample_transitions",
        "sample_judge_batch",
        "_sample_ood_chunks",
        "_train_judge",
        "_train_wm_warmup",
        "_phase1_policy_pool",
        "_stratified_policy_pool",
        "_compile_phase1_models",
        "_imagination_policy_loss",
        "_rl_update_round",
        "set_active_milestone",
        "rejudge_replay_for_milestone",
        "_collect_frontier_sheets",
    }
    found_funcs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in strict_h1_funcs:
            found_funcs.add(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    assert "eval_only" not in sub.id, f"H1 leak: {node.name} references {sub.id}"
                elif isinstance(sub, ast.Attribute):
                    assert "eval_only" not in sub.attr, f"H1 leak: {node.name} accesses .{sub.attr}"
                elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    assert "eval_only" not in sub.value, f"H1 leak: {node.name} uses literal {sub.value!r}"
    assert found_funcs == strict_h1_funcs, f"Missing expected functions in AST audit: {strict_h1_funcs - found_funcs}"

    # AST H7 audit on eval_universal.py: FrontierCoach must NOT be imported at top level
    eval_tree = ast.parse(eval_cli_src)
    for node in eval_tree.body:
        if isinstance(node, ast.ImportFrom):
            names = [a.name for a in node.names]
            assert "FrontierCoach" not in names and "Coach" not in names


def _make_dummy_episode(
    ep_id: int,
    t_len: int = 30,
    cont_dim: int = 4,
    btn_dim: int = 0,
    source: str = "coach",
    verdict: dict | None = None,
    judge_score: dict | None = None,
    eval_only: dict | None = None,
) -> EpisodeRecord:
    return EpisodeRecord(
        ep_id=ep_id,
        source=source,
        seed=ep_id,
        cont=np.zeros((t_len, cont_dim), dtype=np.float32),
        btn=np.zeros((t_len, btn_dim), dtype=np.uint8),
        dino_p=np.zeros((t_len + 1, GRID_H * GRID_W, DINO_DIM), dtype=np.float16),
        depth_map=np.zeros((t_len + 1, DEPTH_CH, GRID_H, GRID_W), dtype=np.float16),
        judge_verdict=verdict,
        judge_net_score=judge_score,
        eval_only=eval_only,
    )


def test_pure_pixel_rewards_h1_invariance_and_protected_replay():
    # Faster Coach-verified win strictly beats slower win in discounted return
    ep_fast = _make_dummy_episode(
        0,
        t_len=40,
        verdict={"success": 1, "success_frame": 3, "progress": 1.0, "num_panels": 8},
        eval_only={"success": False, "max_stage": 0},
    )
    ep_slow = _make_dummy_episode(
        1,
        t_len=40,
        verdict={"success": 1, "success_frame": 7, "progress": 1.0, "num_panels": 8},
        eval_only={"success": True, "max_stage": 4},
    )
    r_fast, d_fast, al_fast = build_episode_rewards(ep_fast)
    r_slow, d_slow, al_slow = build_episode_rewards(ep_slow)
    assert al_fast < al_slow
    assert float(d_fast.sum()) == 1.0 and float(d_slow.sum()) == 1.0
    assert float(r_fast[al_fast:].sum()) == 0.0
    gamma = 0.985
    ret_fast = float(sum((gamma ** t) * r_fast[t] for t in range(al_fast)))
    ret_slow = float(sum((gamma ** t) * r_slow[t] for t in range(al_slow)))
    assert ret_fast > ret_slow > 0.4

    # Coach failure terminal progress credit strictly < 0.3
    ep_fail = _make_dummy_episode(
        2,
        t_len=40,
        verdict={"success": 0, "success_frame": None, "progress": 0.99, "num_panels": 8},
        eval_only={"success": True, "max_stage": 4},
    )
    r_fail, d_fail, al_fail = build_episode_rewards(ep_fail)
    assert float(d_fail.sum()) == 0.0 and al_fail == 40
    assert float(r_fail[-1]) < 0.30

    # H1 invariance: flipping eval_only changes NOTHING in rewards, protection_tier, or px_score
    ep_a = _make_dummy_episode(3, t_len=20, verdict={"success": 1, "success_frame": 5, "progress": 1.0, "num_panels": 8}, eval_only={"success": True, "max_stage": 4})
    ep_b = _make_dummy_episode(3, t_len=20, verdict={"success": 1, "success_frame": 5, "progress": 1.0, "num_panels": 8}, eval_only={"success": False, "max_stage": 0})
    ra, da, ala = build_episode_rewards(ep_a)
    rb, db, alb = build_episode_rewards(ep_b)
    assert np.array_equal(ra, rb) and np.array_equal(da, db) and ala == alb
    assert ep_a.protection_tier == ep_b.protection_tier == 2
    assert compute_pure_pixel_round_score([ep_a], 20) == compute_pure_pixel_round_score([ep_b], 20)

    # Unaudited ownplay: 1-frame flicker rejected, 2-frame sustained win accepted
    flicker_curve = [0.05] * 21
    flicker_curve[10] = 0.92
    ep_flicker = _make_dummy_episode(
        4,
        t_len=20,
        source="ownplay",
        judge_score={"max_p_succ": 0.92, "max_p_std": 0.05, "max_prog": 0.5, "sustained_win_tick": None, "p_succ_curve": flicker_curve},
    )
    _, d_fl, _ = build_episode_rewards(ep_flicker)
    assert float(d_fl.sum()) == 0.0

    sustain_curve = [0.05] * 21
    sustain_curve[10] = 0.78
    sustain_curve[11] = 0.84
    ep_sust = _make_dummy_episode(
        5,
        t_len=20,
        source="ownplay",
        judge_score={"max_p_succ": 0.84, "max_p_std": 0.05, "max_prog": 0.9, "sustained_win_tick": 10, "p_succ_curve": sustain_curve},
    )
    r_su, d_su, al_su = build_episode_rewards(ep_sust)
    assert float(d_su.sum()) == 1.0 and d_su[10] == 1.0 and al_su == 11 and r_su[10] > 0.75

    # Protected stratified replay quota & zero NumPy view leaks
    cfg = BrainConfig(cont_dim=4, btn_dim=0, hist_len=4, chunk_len=4)
    replay = UniversalReplay(cfg, max_episodes=10, protected_frac=0.45)
    raw_p = np.ones((21, GRID_H * GRID_W, DINO_DIM), dtype=np.float16)
    win0 = _make_dummy_episode(0, t_len=20, verdict={"success": 1, "success_frame": 6, "progress": 1.0, "num_panels": 8})
    win0.dino_p = raw_p
    replay.add(win0)
    assert not np.shares_memory(replay.episodes[0].dino_p, raw_p), "NumPy view leak detected!"

    for wid in (1, 2):
        replay.add(_make_dummy_episode(wid, t_len=20, verdict={"success": 1, "success_frame": 6, "progress": 1.0, "num_panels": 8}))
    for fid in range(3, 25):
        replay.add(_make_dummy_episode(fid, t_len=20, source="ownplay", verdict={"success": 0, "success_frame": None, "progress": 0.1, "num_panels": 8}))
    assert len(replay) == 10
    kept_ids = {e.ep_id for e in replay.episodes}
    assert {0, 1, 2}.issubset(kept_ids), f"Protected Coach wins evicted! kept={kept_ids}"


def test_active_audit_budget_and_seed_parser():
    assert parse_seeds("2001..2004") == [2001, 2002, 2003, 2004]
    assert parse_seeds("2001, 2005..2006") == [2001, 2005, 2006]

    eps = [
        _make_dummy_episode(i, source="ownplay", judge_score={"max_p_std": 0.05 + 0.05 * i, "max_p_succ": 0.2 + 0.1 * i})
        for i in range(6)
    ]
    rng = np.random.default_rng(0)
    chosen = select_audit_episodes(eps, max_audits=2, std_thresh=0.15, spot_check_prob=1.0, rng=rng)
    assert len(chosen) == 2
    assert chosen == [5, 4]


def test_end_to_end_arm3d_phase01_phase2_imagination_ablation_and_sealed_rt_eval(tmp_path: Path):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    eye = _StubTriEye(device=device)
    coach = _MockCoach(win_from_call=3)

    phase1_dir = tmp_path / "run_phase01"
    cfg01 = TrainConfig(
        seed=7,
        n_babble_eps=1,
        probe_ticks=2,
        n_coach_eps=4,
        max_coach_steps=4,
        phase2_rounds=2,
        eps_per_round=2,
        fleet_size=2,
        batch_size=8,
        img_batch_size=4,
        img_samples=4,
        phase1_judge_steps=6,
        phase1_wm_steps=4,
        phase1_compile_steps=6,
        phase2_rl_steps=5,
        judge_audit_steps=4,
        max_audits_per_round=1,
        audit_std_thresh=0.0,
    )
    brain_cfg = BrainConfig(cont_dim=4, btn_dim=0, hist_len=4, chunk_len=4, exec_steps=2, d_model=64, n_keypoints=8, ode_steps=3, n_samples=4)

    trainer01 = UniversalTrainer(
        domain="arm3d",
        out_dir=phase1_dir,
        cfg=cfg01,
        brain_cfg=brain_cfg,
        device=device,
        coach=coach,
        tri_eye=eye,
        env_kwargs={"max_ticks": 24},
        fleet_kwargs={"max_ticks": 24},
    )

    # Phase 0: 0 LLM calls
    sheet = trainer01.run_phase0_motor_probes()
    assert sheet.is_file()
    assert coach.stats()["total_calls"] == 0
    assert len(trainer01.replay) == 1
    ep0_npz = phase1_dir / "episodes" / "ep_00000.npz"
    ep0_json = phase1_dir / "episodes" / "ep_00000.json"
    assert ep0_npz.is_file() and ep0_json.is_file()
    with np.load(ep0_npz) as z:
        assert z["frames"].dtype == np.uint8 and z["frames"].shape[1:] == (240, 320, 3)
        assert z["cont"].dtype == np.float32 and z["cont"].shape == (z["frames"].shape[0] - 1, 4)
        assert z["btn"].dtype == np.uint8 and z["btn"].shape == (z["frames"].shape[0] - 1, 0)
    ep0_meta = json.loads(ep0_json.read_text(encoding="utf-8"))
    assert ep0_meta["source"] == "babble" and "eval_only" in ep0_meta

    # Phase 1: Coach rollouts + failure diagnosis + neural compilation
    p1_ckpt = trainer01.run_phase1_coach_compile()
    assert p1_ckpt.is_file()
    assert coach.diagnose_calls == 1, "Expected diagnose_attempts once after 0 wins in first max(2, N//4) episodes"
    assert (phase1_dir / "train_only_strategy.txt").is_file()
    assert len(trainer01.replay) == 5
    assert trainer01.replay.coach_win_count() == 2

    # Check train_log.jsonl Phase 0 & 1 entries are finite and cleanly structured
    p1_logs = [json.loads(line) for line in (phase1_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["phase"] for row in p1_logs] == ["phase0", "phase1"]
    for k, v in p1_logs[1]["losses"].items():
        assert np.isfinite(v), f"Non-finite Phase 1 loss {k}={v}"

    # Phase 2 Arm A: use_imagination=True, resumed from saved Phase 1 archive (0 Coach steering calls!)
    coach_p2_full = _MockCoach(win_from_call=1)
    p2_full_dir = tmp_path / "run_p2_full"
    cfg_full = TrainConfig(**{**cfg01.__dict__, "use_imagination": True, "img_margin": -1.0, "img_unc_cap": 100.0})
    tr_full = UniversalTrainer(
        domain="arm3d",
        out_dir=p2_full_dir,
        cfg=cfg_full,
        brain_cfg=brain_cfg,
        device=device,
        coach=coach_p2_full,
        tri_eye=eye,
        env_kwargs={"max_ticks": 24},
        fleet_kwargs={"max_ticks": 24},
    )
    loaded = tr_full.resume_from(phase1_dir)
    assert loaded == 5
    best_full = tr_full.run_phase2_ownplay_rl()
    assert best_full.is_file() and (p2_full_dir / "latest.pt").is_file()
    assert coach_p2_full.servo_calls == 0, "Phase 2 must NEVER make Coach steering calls!"
    assert coach_p2_full.judge_calls <= 2, f"Audit budget cap violated: {coach_p2_full.judge_calls}"
    full_logs = [json.loads(line) for line in (p2_full_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(full_logs) == 2
    for row in full_logs:
        assert row["phase"] == "phase2" and row["use_imagination"] is True
        assert "eval_only" in row
        assert row["audits_this_round"] <= 1
        for k, v in row["losses"].items():
            assert np.isfinite(v), f"Non-finite Phase 2 (full) loss {k}={v}"

    # Phase 2 Arm B: use_imagination=False, resumed from EXACT same Phase 1 archive
    p2_nowm_dir = tmp_path / "run_p2_nowm"
    cfg_nowm = TrainConfig(**{**cfg01.__dict__, "use_imagination": False, "max_audits_per_round": 0})
    tr_nowm = UniversalTrainer(
        domain="arm3d",
        out_dir=p2_nowm_dir,
        cfg=cfg_nowm,
        brain_cfg=brain_cfg,
        device=device,
        coach=None,
        tri_eye=eye,
        env_kwargs={"max_ticks": 24},
        fleet_kwargs={"max_ticks": 24},
    )
    assert tr_nowm.resume_from(phase1_dir) == 5
    best_nowm = tr_nowm.run_phase2_ownplay_rl()
    assert best_nowm.is_file()
    nowm_logs = [json.loads(line) for line in (p2_nowm_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["losses"]["policy_img"] == 0.0 and r["losses"]["img_accept_rate"] == 0.0 for r in nowm_logs)
    assert all(r["paid_calls_total"] == 0 for r in nowm_logs)

    # Sealed 10 Hz real-time evaluation (arm=neural AND arm=scratch, H7 strict: 0 paid calls)
    required_eval_keys = {
        "success_rate",
        "wins/N",
        "median_success_time_s",
        "mean_stage",
        "f2p_p50_ms",
        "f2p_p95_ms",
        "f2p_max_ms",
        "late_ticks",
        "total_ticks",
        "paid_calls",
        "paid_usd",
    }
    eval_neural_dir = tmp_path / "eval_neural"
    summary_neural = run_eval(
        domain="arm3d",
        arm="neural",
        ckpt=best_full,
        seeds=[2001, 2002],
        out_dir=eval_neural_dir,
        device=device,
        use_critic=True,
        save_videos=True,
        max_ticks=6,
        hz=10.0,
        tri_eye=eye,
    )
    assert required_eval_keys.issubset(summary_neural.keys())
    assert summary_neural["paid_calls"] == 0 and summary_neural["paid_usd"] == 0.0
    assert summary_neural["total_ticks"] == 12
    assert summary_neural["f2p_p50_ms"] < 100.0
    assert (eval_neural_dir / "eval_summary.json").is_file()
    for s in (2001, 2002):
        assert (eval_neural_dir / "sheets" / f"seed_{s}.png").is_file()
        mp4 = eval_neural_dir / "videos" / f"seed_{s}.mp4"
        assert mp4.is_file() and mp4.stat().st_size > 100

    eval_scratch_dir = tmp_path / "eval_scratch"
    summary_scratch = run_eval(
        domain="arm3d",
        arm="scratch",
        seeds=[2001],
        out_dir=eval_scratch_dir,
        device=device,
        use_critic=False,
        save_videos=False,
        max_ticks=5,
        hz=10.0,
        tri_eye=eye,
    )
    assert summary_scratch["paid_calls"] == 0 and summary_scratch["paid_usd"] == 0.0
    assert summary_scratch["total_ticks"] == 5

    # H7 guard rejects passing paid coach to neural or scratch arm
    with pytest.raises(ValueError):
        run_eval(
            domain="arm3d",
            arm="neural",
            ckpt=best_full,
            seeds=[2001],
            out_dir=tmp_path / "eval_bad",
            device=device,
            max_ticks=3,
            tri_eye=eye,
            coach=coach,
        )


def test_multibutton_domain_and_all_submodules_update(tmp_path: Path):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    eye = _StubTriEye(device=device)
    coach = _MockCoach(win_from_call=1)
    cfg = TrainConfig(
        seed=3,
        n_babble_eps=1,
        probe_ticks=2,
        n_coach_eps=2,
        max_coach_steps=3,
        phase2_rounds=1,
        eps_per_round=2,
        fleet_size=2,
        batch_size=8,
        img_batch_size=4,
        img_samples=4,
        img_margin=-1.0,
        img_unc_cap=100.0,
        phase1_judge_steps=4,
        phase1_wm_steps=3,
        phase1_compile_steps=4,
        phase2_rl_steps=4,
        max_audits_per_round=1,
        audit_std_thresh=0.0,
    )
    brain_cfg = BrainConfig(cont_dim=2, btn_dim=7, hist_len=4, chunk_len=4, exec_steps=2, d_model=64, n_keypoints=8, ode_steps=3, n_samples=4)
    tr = UniversalTrainer(
        domain="synth_btn",
        out_dir=tmp_path / "btn_run",
        cfg=cfg,
        brain_cfg=brain_cfg,
        device=device,
        coach=coach,
        tri_eye=eye,
        env_factory=lambda: _SyntheticMultiBtnEnv(max_ticks=20),
        fleet_factory=lambda n: _SyntheticMultiBtnFleet(n, max_ticks=20),
    )

    before_sd = {k: v.detach().clone() for k, v in tr.brain.state_dict().items()}
    best_ckpt = tr.run_all()
    assert best_ckpt.is_file()
    after_sd = tr.brain.state_dict()

    for prefix in ("vis_enc.", "hist_enc.", "policy.", "critic.q1.", "critic.q2.", "critic.v.", "critic.q1_tgt.", "critic.q2_tgt.", "world_model.heads.", "judge.heads."):
        keys = [k for k in before_sd if k.startswith(prefix) and before_sd[k].is_floating_point()]
        assert keys, f"No keys found for {prefix}"
        changed = any(not torch.equal(before_sd[k], after_sd[k]) for k in keys)
        assert changed, f"Submodule {prefix} weights never changed during training!"

    # Frozen Osband priors must NEVER change
    for k in before_sd:
        if k.startswith("judge.priors."):
            assert torch.equal(before_sd[k], after_sd[k]), f"Frozen prior {k} mutated!"

    # Verify calibration agreement drops audit spot-check rate when >= 92% over last 12 audits
    tr.audit_history = [True] * 12
    tr.cfg.phase2_rounds = 1
    tr.cfg.max_audits_per_round = 4
    tr.cfg.spot_check_start = 0.50
    tr.run_phase2_ownplay_rl()
    logs = [json.loads(line) for line in (tmp_path / "btn_run" / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    last_p2 = logs[-1]
    assert last_p2["p_audit_effective"] <= 0.03
    assert last_p2["audits_this_round"] <= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real TriEye RT eval test")
def test_real_gpu_tri_eye_parity_and_sealed_rt_eval_arm3d(tmp_path: Path):
    from couch.adapter.env_proto import make_env
    from couch.brain.tri_eye import TriEye

    with make_env("arm3d", max_ticks=10) as env:
        f_list = [env.reset(101)]
        for k in range(5):
            rgb, _, _ = env.step(np.array([0.4, -0.2, 0.3, 1.0], dtype=np.float32), np.zeros(0, dtype=np.uint8))
            f_list.append(rgb)
    frames = np.stack(f_list, axis=0)

    eye = TriEye(device="cuda:0", batch_size=1, use_vjepa=False, use_cudagraph=False)
    p_batch, d_batch, vj_batch = encode_episode_frames(eye, frames, use_vjepa=False, batch_size=4)
    assert vj_batch is None
    assert p_batch.shape == (6, GRID_H * GRID_W, DINO_DIM) and p_batch.dtype == np.float16
    assert d_batch.shape == (6, DEPTH_CH, GRID_H, GRID_W) and d_batch.dtype == np.float16

    eye.reset(1)
    p_seq, d_seq = [], []
    for t in range(6):
        o = eye.step(frames[t : t + 1], first=np.array([t == 0], dtype=bool))
        p_seq.append(o["p"][0].cpu().numpy())
        d_seq.append(o["depth_map"][0].cpu().numpy())
    p_seq_arr = np.stack(p_seq).astype(np.float32)
    d_seq_arr = np.stack(d_seq).astype(np.float32)
    p_b_f = p_batch.astype(np.float32)
    d_b_f = d_batch.astype(np.float32)
    assert float(np.mean(np.abs(p_b_f - p_seq_arr))) < 1e-2
    assert float(np.mean(np.abs(d_b_f - d_seq_arr))) < 1e-2
    cos_p = float(np.sum(p_b_f * p_seq_arr) / (np.linalg.norm(p_b_f) * np.linalg.norm(p_seq_arr) + 1e-8))
    cos_d = float(np.sum(d_b_f * d_seq_arr) / (np.linalg.norm(d_b_f) * np.linalg.norm(d_seq_arr) + 1e-8))
    assert cos_p > 0.999 and cos_d > 0.999

    brain = VisuoMotorBrain(BrainConfig(cont_dim=4, btn_dim=0, use_vjepa=False, exec_steps=2))
    ckpt = tmp_path / "dummy_arm3d.pt"
    brain.save(ckpt)
    out = tmp_path / "rt_real_eye"
    summary = run_eval(
        domain="arm3d",
        arm="neural",
        ckpt=ckpt,
        seeds=[2001],
        out_dir=out,
        device="cuda:0",
        use_critic=True,
        save_videos=True,
        max_ticks=5,
        hz=10.0,
    )
    assert summary["paid_calls"] == 0 and summary["paid_usd"] == 0.0
    assert summary["total_ticks"] == 5
    assert summary["late_ticks"] == 0
    assert summary["f2p_p50_ms"] < 30.0
    assert summary["f2p_p95_ms"] < 50.0
    assert (out / "videos" / "seed_2001.mp4").is_file()


def test_cli_entrypoints_smoke(tmp_path: Path):
    from scripts.train_universal import build_parser as build_train_parser

    for script in (TRAIN_CLI_PATH, EVAL_CLI_PATH):
        proc = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{script.name} --help failed: {proc.stderr}"

    t_args_no = build_train_parser().parse_args(
        ["--domain", "arm3d", "--out", str(tmp_path / "x"), "--phase", "phase2", "--no-imagination"]
    )
    assert t_args_no.use_imagination is False
    t_args_yes = build_train_parser().parse_args(
        [
            "--domain",
            "panda_dyn",
            "--out",
            str(tmp_path / "y"),
            "--phase",
            "curriculum",
            "--use-imagination",
            "--active-coach-max",
            "2",
            "--active-coach-rounds",
            "3",
            "--active-coach-target-wr",
            "0.85",
            "--no-rgb-stem",
            "--critic-ens",
            "4",
            "--critic-lcb-beta",
            "1.5",
            "--no-spatial-judge",
            "--n-milestones",
            "2",
            "--max-milestones",
            "3",
            "--frontier-max-ticks",
            "60",
            "--prefix-max-ticks",
            "40",
        ]
    )
    assert t_args_yes.domain == "panda_dyn"
    assert t_args_yes.phase == "curriculum"
    assert t_args_yes.use_imagination is True
    assert t_args_yes.active_coach_max == 2
    assert t_args_yes.use_rgb_stem is False
    assert t_args_yes.spatial_judge is False
    assert t_args_yes.critic_ens == 4
    assert t_args_yes.n_milestones == 2
    assert t_args_yes.max_milestones == 3
    assert t_args_yes.frontier_max_ticks == 60
    assert t_args_yes.prefix_max_ticks == 40

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_dir = tmp_path / "cli_eval_scratch"
    proc = subprocess.run(
        [
            sys.executable,
            str(EVAL_CLI_PATH),
            "--domain",
            "arm3d",
            "--arm",
            "scratch",
            "--seeds",
            "2001",
            "--out",
            str(out_dir),
            "--device",
            device,
            "--no-critic",
            "--max-ticks",
            "4",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"eval_universal CLI failed: {proc.stderr}\n{proc.stdout}"
    data = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert data["paid_calls"] == 0 and data["paid_usd"] == 0.0 and data["total_ticks"] == 4

    out_panda = tmp_path / "cli_eval_panda_dyn"
    proc_p = subprocess.run(
        [
            sys.executable,
            str(EVAL_CLI_PATH),
            "--domain",
            "panda_dyn",
            "--arm",
            "scratch",
            "--seeds",
            "2001",
            "--out",
            str(out_panda),
            "--device",
            device,
            "--no-critic",
            "--max-ticks",
            "4",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_p.returncode == 0, f"panda_dyn RT eval CLI failed: {proc_p.stderr}\n{proc_p.stdout}"
    pdata = json.loads((out_panda / "eval_summary.json").read_text(encoding="utf-8"))
    assert pdata["domain"] == "panda_dyn"
    assert pdata["paid_calls"] == 0 and pdata["paid_usd"] == 0.0 and pdata["total_ticks"] == 4


def test_v2_rgb_small_k4_cql_cem_spatial_judge_and_hard_negative_mining(tmp_path: Path):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    eye = _StubTriEye(device=device)

    # Exact rgb_small parity with extract_rgb_small and zero view leaks
    raw_frames = np.random.default_rng(11).integers(0, 256, size=(5, 240, 320, 3), dtype=np.uint8)
    u8_small = frames_to_rgb_small_u8(raw_frames)
    f32_small = extract_rgb_small(raw_frames, dtype=torch.float32).cpu().numpy()
    assert u8_small.shape == (5, 3, RGB_H, RGB_W) and u8_small.dtype == np.uint8
    assert float(np.max(np.abs(u8_small.astype(np.float32) / 255.0 - f32_small))) <= (1.0 / 255.0 + 1e-5)

    # Hard-negative mining boosts audited fails with max_p_succ > 0.40
    bcfg = BrainConfig(
        cont_dim=2,
        btn_dim=7,
        hist_len=4,
        chunk_len=4,
        exec_steps=2,
        d_model=64,
        n_keypoints=8,
        ode_steps=3,
        n_samples=4,
        use_rgb_stem=True,
        critic_ens=4,
        critic_lcb_beta=1.0,
        spatial_judge=True,
        n_milestones=1,
    )
    rep = UniversalReplay(bcfg, max_episodes=16)
    win_ep = _make_dummy_episode(
        0, t_len=16, cont_dim=2, btn_dim=7, verdict={"success": 1, "success_frame": 6, "progress": 1.0, "num_panels": 8}
    )
    win_ep.rgb_small = np.full((17, 3, RGB_H, RGB_W), 200, dtype=np.uint8)
    raw_rgb_ref = win_ep.rgb_small
    rep.add(win_ep)
    assert not np.shares_memory(rep.episodes[0].rgb_small, raw_rgb_ref), "rgb_small NumPy view leak!"

    hard_fail = _make_dummy_episode(
        1,
        t_len=16,
        cont_dim=2,
        btn_dim=7,
        source="ownplay",
        verdict={"success": 0, "success_frame": None, "progress": 0.4, "num_panels": 8},
        judge_score={
            "max_p_succ": 0.85,
            "max_p_std": 0.05,
            "max_prog": 0.4,
            "sustained_win_tick": None,
            "p_succ_curve": [0.1] * 10 + [0.85] * 7,
        },
    )
    hard_fail.rgb_small = np.full((17, 3, RGB_H, RGB_W), 111, dtype=np.uint8)
    rep.add(hard_fail)
    for fid in range(2, 10):
        easy_fail = _make_dummy_episode(
            fid,
            t_len=16,
            cont_dim=2,
            btn_dim=7,
            source="ownplay",
            verdict={"success": 0, "success_frame": None, "progress": 0.05, "num_panels": 8},
            judge_score={"max_p_succ": 0.05, "max_p_std": 0.02, "max_prog": 0.05, "sustained_win_tick": None},
        )
        easy_fail.rgb_small = np.full((17, 3, RGB_H, RGB_W), 22, dtype=np.uint8)
        rep.add(easy_fail)

    jb = rep.sample_judge_batch(256, device, np.random.default_rng(0))
    assert len(jb) == 10
    _, _, _, _, t_succ_b, _, _, rgb_cur_b, rgb_0_b, rgb_prev_b = jb
    assert rgb_cur_b.shape == (256, 3, RGB_H, RGB_W) and rgb_cur_b.dtype == torch.uint8
    assert rgb_0_b.shape == (256, 3, RGB_H, RGB_W) and rgb_prev_b.shape == (256, 3, RGB_H, RGB_W)
    neg_rgb_means = rgb_cur_b[t_succ_b < 0.5].float().mean(dim=(1, 2, 3)).cpu().numpy()
    hard_hits = int(np.sum(np.abs(neg_rgb_means - 111.0) < 1.0))
    assert hard_hits >= 15, f"Expected hard-negative mining to upsample false-positive fail, got {hard_hits}"

    # End-to-end v2 training with rgb_stem, K=4 CQL critic, H=2 CEM imagination, spatial_judge=True
    coach = _MockCoach(win_from_call=1)
    cfg = TrainConfig(
        seed=5,
        n_babble_eps=1,
        probe_ticks=2,
        n_coach_eps=2,
        max_coach_steps=3,
        phase2_rounds=1,
        eps_per_round=2,
        fleet_size=2,
        batch_size=8,
        img_batch_size=4,
        img_samples=6,
        img_horizon=2,
        img_cem_iters=2,
        img_unc_quantile=0.75,
        img_margin=-1.0,
        img_unc_cap=100.0,
        cql_weight=0.05,
        cql_margin=0.10,
        phase1_judge_steps=5,
        phase1_wm_steps=3,
        phase1_compile_steps=5,
        phase2_rl_steps=5,
        max_audits_per_round=1,
        audit_std_thresh=0.0,
    )
    tr = UniversalTrainer(
        domain="synth_btn",
        out_dir=tmp_path / "v2_run",
        cfg=cfg,
        brain_cfg=bcfg,
        device=device,
        coach=coach,
        tri_eye=eye,
        env_factory=lambda: _SyntheticMultiBtnEnv(max_ticks=20),
        fleet_factory=lambda n: _SyntheticMultiBtnFleet(n, max_ticks=20),
    )
    before_sd = {k: v.detach().clone() for k, v in tr.brain.state_dict().items()}
    ckpt = tr.run_all()
    assert ckpt.is_file()
    after_sd = tr.brain.state_dict()

    for prefix in (
        "vis_enc.rgb_stem.",
        "vis_enc.",
        "hist_enc.",
        "policy.",
        "critic.q1.",
        "critic.q2.",
        "critic.q_extra.",
        "critic.v.",
        "critic.q1_tgt.",
        "critic.q2_tgt.",
        "critic.q_extra_tgt.",
        "world_model.heads.",
        "judge.heads.",
    ):
        keys = [k for k in before_sd if k.startswith(prefix) and before_sd[k].is_floating_point()]
        assert keys, f"No keys found for {prefix}"
        assert any(not torch.equal(before_sd[k], after_sd[k]) for k in keys), f"Submodule {prefix} never changed!"
    for k in before_sd:
        if k.startswith("judge.priors."):
            assert torch.equal(before_sd[k], after_sd[k]), f"Frozen prior {k} mutated!"

    logs = [json.loads(line) for line in (tmp_path / "v2_run" / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    p2_row = [r for r in logs if r["phase"] == "phase2"][-1]
    assert np.isfinite(p2_row["losses"]["cql"]) and np.isfinite(p2_row["losses"]["policy_img"])
    assert p2_row["losses"]["img_accept_rate"] > 0.0
    assert all(ep.rgb_small is not None and ep.rgb_small.shape[1:] == (3, RGB_H, RGB_W) for ep in tr.replay.episodes)


def test_active_failure_coaching_gating(tmp_path: Path):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    eye = _StubTriEye(device=device)
    bcfg = BrainConfig(
        cont_dim=2, btn_dim=7, hist_len=4, chunk_len=4, exec_steps=2, d_model=64, n_keypoints=8, ode_steps=3, n_samples=4
    )

    # Case 1: px_win_rate = 0.0 < target (0.90) -> fires active coaching (1 episode/round, servo_calls > 0)
    coach_fail = _MockCoach(win_from_call=999)
    cfg_low = TrainConfig(
        seed=1,
        n_babble_eps=1,
        probe_ticks=2,
        n_coach_eps=2,
        max_coach_steps=2,
        phase2_rounds=2,
        eps_per_round=2,
        fleet_size=2,
        batch_size=8,
        img_batch_size=4,
        img_samples=4,
        use_imagination=False,
        phase1_judge_steps=3,
        phase1_wm_steps=2,
        phase1_compile_steps=3,
        phase2_rl_steps=2,
        judge_audit_steps=2,
        max_audits_per_round=1,
        audit_std_thresh=0.0,
        active_coach_max_per_round=1,
        active_coach_max_rounds=1,
        active_coach_target_wr=0.90,
    )
    tr_low = UniversalTrainer(
        domain="synth_btn",
        out_dir=tmp_path / "active_low",
        cfg=cfg_low,
        brain_cfg=bcfg,
        device=device,
        coach=coach_fail,
        tri_eye=eye,
        env_factory=lambda: _SyntheticMultiBtnEnv(max_ticks=16),
        fleet_factory=lambda n: _SyntheticMultiBtnFleet(n, max_ticks=16),
    )
    tr_low.run_phase0_motor_probes()
    tr_low.run_phase1_coach_compile()
    servo_before_p2 = coach_fail.servo_calls
    tr_low.run_phase2_ownplay_rl()
    servo_during_p2 = coach_fail.servo_calls - servo_before_p2
    assert servo_during_p2 > 0, "Expected active failure coaching to fire in round 0 when px_win_rate < target"
    p2_logs = [
        json.loads(line)
        for line in (tmp_path / "active_low" / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["phase"] == "phase2"
    ]
    assert p2_logs[0]["active_coach_eps_this_round"] == 1
    assert p2_logs[1]["active_coach_eps_this_round"] == 0, "Active coaching must stop after active_coach_max_rounds"

    # Case 2: px_win_rate >= target -> drops to 0 active coaching calls
    coach_ok = _MockCoach(win_from_call=1)
    cfg_hi = TrainConfig(**{**cfg_low.__dict__, "max_audits_per_round": 2, "active_coach_target_wr": 0.50})
    tr_hi = UniversalTrainer(
        domain="synth_btn",
        out_dir=tmp_path / "active_hi",
        cfg=cfg_hi,
        brain_cfg=bcfg,
        device=device,
        coach=coach_ok,
        tri_eye=eye,
        env_factory=lambda: _SyntheticMultiBtnEnv(max_ticks=16),
        fleet_factory=lambda n: _SyntheticMultiBtnFleet(n, max_ticks=16),
    )
    tr_hi.run_phase0_motor_probes()
    tr_hi.run_phase1_coach_compile()
    servo_before_hi = coach_ok.servo_calls
    tr_hi.run_phase2_ownplay_rl()
    assert coach_ok.servo_calls == servo_before_hi, "Active coaching must make 0 servo calls when px_win_rate >= target!"
    hi_logs = [
        json.loads(line)
        for line in (tmp_path / "active_hi" / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["phase"] == "phase2"
    ]
    assert all(row["active_coach_eps_this_round"] == 0 for row in hi_logs)


def test_multi_milestone_curriculum_handoff_stratified_replay_and_rt_eval(tmp_path: Path):
    # 1. Staged pure-pixel rewards across M0 -> M1
    ep_m = _make_dummy_episode(
        0,
        t_len=30,
        cont_dim=2,
        btn_dim=7,
        source="ownplay",
    )
    ep_m.milestone_id = 1
    ep_m.milestone_scores = {
        0: {"sustained_win_tick": 8, "max_p_succ": 0.9, "max_prog": 1.0},
        1: {"sustained_win_tick": 20, "max_p_succ": 0.9, "max_prog": 1.0},
    }
    rew, done_e, alen = build_episode_rewards(ep_m, step_cost=0.002)
    assert alen == 21
    assert rew[8] == pytest.approx(1.0 - 0.002, abs=1e-5)
    assert rew[20] == pytest.approx(1.0 - 0.002, abs=1e-5)
    assert done_e[8] == 0.0 and done_e[20] == 1.0 and float(done_e.sum()) == 1.0
    assert float(rew[21:].sum()) == 0.0

    # 2. Stratified replay protection across milestones (M1 flood NEVER evicts M0 wins)
    bcfg = BrainConfig(
        cont_dim=2, btn_dim=7, hist_len=4, chunk_len=4, exec_steps=2, d_model=64, n_keypoints=8, ode_steps=3, n_samples=4
    )
    rep = UniversalReplay(bcfg, max_episodes=10, protected_frac=0.60)
    for mid0 in range(3):
        e0 = _make_dummy_episode(
            mid0,
            t_len=16,
            cont_dim=2,
            btn_dim=7,
            verdict={"success": 1, "success_frame": 6, "progress": 1.0, "num_panels": 8},
        )
        e0.milestone_id = 0
        rep.add(e0)
    for mid1 in range(3, 20):
        e1 = _make_dummy_episode(
            mid1,
            t_len=16,
            cont_dim=2,
            btn_dim=7,
            verdict={"success": 1, "success_frame": 6, "progress": 1.0, "num_panels": 8},
        )
        e1.milestone_id = 1
        rep.add(e1)
    assert len(rep) == 10
    m0_kept = [e for e in rep.episodes if e.milestone_id == 0 and e.is_coach_win]
    m1_kept = [e for e in rep.episodes if e.milestone_id == 1 and e.is_coach_win]
    assert len(m0_kept) >= 2 and len(m1_kept) >= 2, f"Expected balanced retention across milestones, got m0={len(m0_kept)}, m1={len(m1_kept)}"

    # 3. Full M0 -> M1 autonomous curriculum with zero-savestate neural handoff
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    eye = _StubTriEye(device=device)
    proposals = [
        {
            "name": "reach_midway",
            "objective": "Move indicator to the midway zone.",
            "success_criteria": "Indicator clearly enters the midway zone.",
            "is_final_goal": False,
            "reason": "First intermediate milestone.",
        },
        {
            "name": "reach_target",
            "objective": "Continue from midway to final target zone.",
            "success_criteria": "Indicator clearly reaches final target zone.",
            "is_final_goal": True,
            "reason": "Final goal reachable in one short stage.",
        },
    ]
    coach = _MockCoach(win_from_call=1, milestone_proposals=proposals)
    cfg = TrainConfig(
        seed=9,
        n_babble_eps=1,
        probe_ticks=2,
        n_coach_eps=2,
        max_coach_steps=2,
        phase2_rounds=1,
        eps_per_round=2,
        fleet_size=2,
        max_episodes=20,
        batch_size=8,
        img_batch_size=4,
        img_samples=4,
        phase1_judge_steps=12,
        phase1_wm_steps=2,
        phase1_compile_steps=4,
        phase2_rl_steps=3,
        judge_audit_steps=3,
        max_audits_per_round=1,
        audit_std_thresh=0.0,
        judge_succ_thresh=0.10,
        judge_sustain=1,
        prefix_max_ticks=8,
        prefix_settle_ticks=1,
    )
    run_dir = tmp_path / "curr_run"
    tr = UniversalTrainer(
        domain="synth_btn",
        out_dir=run_dir,
        cfg=cfg,
        brain_cfg=bcfg,
        device=device,
        coach=coach,
        tri_eye=eye,
        env_factory=lambda: _SyntheticMultiBtnEnv(max_ticks=24),
        fleet_factory=lambda n: _SyntheticMultiBtnFleet(n, max_ticks=24),
    )
    ckpt = tr.run_curriculum(max_milestones=3)
    assert ckpt.is_file()
    assert coach.milestone_calls == 2, "Curriculum must stop early once is_final_goal=True!"
    assert tr.brain.judge.n_milestones == 2
    assert tr.brain.cfg.n_milestones == 2
    assert (run_dir / "curriculum_state.json").is_file()
    assert (run_dir / "milestone_0_compiled.pt").is_file()
    assert (run_dir / "milestone_1_compiled.pt").is_file()
    assert len(coach.seen_criteria) >= 2

    m0_eps = [e for e in tr.replay.episodes if e.milestone_id == 0 and e.is_coach_win]
    m1_eps = [e for e in tr.replay.episodes if e.milestone_id == 1 and e.source == "coach"]
    assert len(m0_eps) >= 1, "M0 wins must be retained in replay after M1 stage!"
    assert len(m1_eps) >= 1 and any(e.handoff_tick is not None and e.handoff_tick > 0 for e in m1_eps), (
        f"Expected M1 coach episodes with neural prefix handoff_tick > 0, got {[e.handoff_tick for e in m1_eps]}"
    )

    # Rejudge existing replay episodes against M0 cleanly
    n_rj = tr.rejudge_replay_for_milestone(0, proposals[0], max_eps=2)
    assert n_rj == 2

    # Frozen 10 Hz real-time eval on trained multi-milestone checkpoint: strictly 0 paid calls!
    eval_out = tmp_path / "curr_eval"
    summary = run_eval(
        domain="synth_btn",
        arm="neural",
        ckpt=ckpt,
        seeds=[2001],
        out_dir=eval_out,
        device=device,
        use_critic=True,
        max_ticks=5,
        hz=10.0,
        tri_eye=eye,
        env_factory=lambda: _SyntheticMultiBtnEnv(max_ticks=24),
    )
    assert summary["paid_calls"] == 0 and summary["paid_usd"] == 0.0 and summary["total_ticks"] == 5


def test_v3_judge_gap_skip_audit_fallback_and_ref_anchor(tmp_path: Path):
    from couch.brain.trainer import _coach_win_panel_gap, _map_coach_win_tick, select_audit_episodes

    # 1) Contact-sheet quantization gap skip: pre-win negatives must stay strictly before f_win - gap
    bcfg = BrainConfig(cont_dim=2, btn_dim=0, hist_len=4, chunk_len=4, exec_steps=1, d_model=32, n_keypoints=4)
    rep = UniversalReplay(bcfg, max_episodes=16)
    verdict = {"success": 1, "success_frame": 6, "progress": 1.0, "num_panels": 8}
    ep_w = _make_dummy_episode(0, t_len=70, cont_dim=2, btn_dim=0, verdict=verdict)
    # Encode frame index into dino_p[:, 0, 0] so we can inspect sampled indices directly
    for fi in range(71):
        ep_w.dino_p[fi] = float(fi)
    ep_f = _make_dummy_episode(1, t_len=70, cont_dim=2, btn_dim=0, verdict={"success": 0, "progress": 0.1, "num_panels": 8})
    ep_f.dino_p[:] = -1.0
    rep.add(ep_w)
    rep.add(ep_f)

    gap = _coach_win_panel_gap(verdict, 70)
    f_win = _map_coach_win_tick(verdict, 70) + 1
    assert gap == 10 and f_win > gap
    rng = np.random.default_rng(7)
    p, _, _, _, ts, _, _, _, _, _ = rep.sample_judge_batch(512, "cpu", rng, milestone_idx=0)
    pos_frac = float((ts > 0.5).float().mean())
    assert 0.40 <= pos_frac <= 0.60, f"Expected ~50/50 positive ratio, got {pos_frac:.3f}"
    # Winning episode's negative samples must never come from the ambiguous gap [f_win - gap, f_win)
    neg_from_win = p[(ts < 0.5) & (p[:, 0, 0] >= 0.0), 0, 0].float().numpy()
    assert len(neg_from_win) > 20
    assert float(neg_from_win.max()) < float(f_win - gap), (
        f"Poisoned negative frame sampled in gap: max={neg_from_win.max()} >= {f_win - gap}"
    )

    # 2) Top-candidate audit fallback prevents recall-collapse blindness when all max_p_succ < 0.50 & std < 0.15
    ep_low1 = _make_dummy_episode(10, t_len=16, cont_dim=2, btn_dim=0)
    ep_low1.judge_net_score = {"max_p_succ": 0.12, "max_p_std": 0.03, "max_prog": 0.20}
    ep_low2 = _make_dummy_episode(11, t_len=16, cont_dim=2, btn_dim=0)
    ep_low2.judge_net_score = {"max_p_succ": 0.34, "max_p_std": 0.04, "max_prog": 0.60}
    chosen = select_audit_episodes([ep_low1, ep_low2], max_audits=2, std_thresh=0.15, spot_check_prob=0.10, rng=rng)
    assert chosen == [1], f"Expected top-candidate fallback [1], got {chosen}"

    # 3) Equal per-milestone stratified pool + frozen ref_anchor_loss zero at step 0 and finite with grads
    eye = _StubTriEye(device="cpu")
    tr = UniversalTrainer(
        domain="synth_btn",
        out_dir=tmp_path / "ref_anchor_test",
        cfg=TrainConfig(seed=3, batch_size=8, ref_anchor_w=0.2, save_ownplay_frames=False),
        brain_cfg=BrainConfig(cont_dim=2, btn_dim=2, hist_len=4, chunk_len=4, exec_steps=1, d_model=32, n_keypoints=4, n_milestones=3),
        device="cpu",
        tri_eye=eye,
        env_factory=lambda: _SyntheticMultiBtnEnv(max_ticks=16),
        fleet_factory=lambda n: _SyntheticMultiBtnFleet(n, max_ticks=16),
    )
    for m_id, n_cnt in ((0, 1), (1, 5)):
        for k in range(n_cnt):
            e = _make_dummy_episode(100 + m_id * 10 + k, t_len=12, cont_dim=2, btn_dim=2, verdict={"success": 1, "success_frame": 7, "progress": 1.0, "num_panels": 8})
            e.milestone_id = m_id
            tr.replay.add(e)
    pool, ws = tr._prior_milestone_pool(2)
    assert pool is not None and ws is not None
    w_m0 = float(ws[[e.milestone_id == 0 for e in pool]].sum())
    w_m1 = float(ws[[e.milestone_id == 1 for e in pool]].sum())
    assert abs(w_m0 - 0.5) < 1e-6 and abs(w_m1 - 0.5) < 1e-6, f"Expected equal milestone share, got {w_m0} vs {w_m1}"

    tr._capture_ref_anchor()
    l_ref = tr._ref_anchor_loss(2)
    assert torch.isfinite(l_ref)
    l_ref.backward()
    assert any(par.grad is not None and torch.isfinite(par.grad).all() for par in tr.brain.policy.parameters())

    # 4) Verify Phase-2 audit & frontier sheets slice to frontier segment after prior milestone
    from couch.brain.trainer import _frontier_segment_offset

    ep_multi = _make_dummy_episode(200, t_len=30, cont_dim=2, btn_dim=2)
    ep_multi.milestone_scores = {1: {"sustained_win_tick": 12, "max_p_succ": 0.9, "max_p_std": 0.02, "max_prog": 1.0}}
    assert _frontier_segment_offset(ep_multi, 0, 31) == 0
    assert _frontier_segment_offset(ep_multi, 2, 31) == 12
    assert _frontier_segment_offset(ep_multi, 2, 15) == 0  # boundary guard: needs >4 remaining frames
    ep_multi.handoff_tick = 18
    assert _frontier_segment_offset(ep_multi, 2, 31) == 18
    assert TrainConfig().judge_pos_weight == 1.0



