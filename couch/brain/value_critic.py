from __future__ import annotations

import base64
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
from typing import Any, Sequence

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.brain.coach import extract_json, make_contact_sheet, sample_episode_indices
from couch.brain.frontier_oracle import FrontierOracle


def _spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 3 or np.std(ax) < 1e-8 or np.std(ay) < 1e-8:
        return 0.0
    rx = np.argsort(np.argsort(ax)).astype(np.float64)
    ry = np.argsort(np.argsort(ay)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


class PixelOutcomeSense:
    """Pure-pixel universal HUD/event reward anchor (H1/H6 strict; wraps FastGpuHud when available)."""

    def __init__(
        self,
        game: str,
        device: str | torch.device = "cuda:0",
        *,
        w_objective: float = 1.0,
        w_progress: float = 0.05,
        w_hurt: float = -0.15,
        w_death: float = -0.50,
    ) -> None:
        self.game = str(game)
        self.device = torch.device(device)
        self.w_objective = float(w_objective)
        self.w_progress = float(w_progress)
        self.w_hurt = float(w_hurt)
        self.w_death = float(w_death)
        self._hud = None
        if self.game == "sm64":
            try:
                from couch.brain.hud_sense import FastGpuHud
                self._hud = FastGpuHud("sm64", n=1, device=self.device, hud_stride=1, meter_stride=4, lite=False)
            except Exception:
                self._hud = None

    def close(self) -> None:
        if self._hud is not None:
            self._hud.close()

    def score_episode_detailed(self, frames_rgb: np.ndarray) -> dict[str, Any]:
        t_len = int(len(frames_rgb))
        rewards = np.zeros(max(0, t_len - 1), dtype=np.float32)
        text_box_mask = np.zeros(t_len, dtype=bool)
        stage_hud_mask = np.zeros(t_len, dtype=bool)
        progress_series = np.full(t_len, -1, dtype=np.int32)
        objective_series = np.full(t_len, -1, dtype=np.int32)
        obj_pos_ticks: list[int] = []
        prog_pos_ticks: list[int] = []
        hurt_ticks: list[int] = []
        dead_ticks: list[int] = []
        obj_events = 0.0
        prog_events = 0.0
        hurt_events = 0.0
        death_events = 0.0
        if self._hud is None or t_len < 2:
            return {
                "rewards": rewards,
                "objective_up": obj_events,
                "progress_up": prog_events,
                "hurt": hurt_events,
                "deaths": death_events,
                "text_box_frac": 0.0,
                "text_box_mask": text_box_mask,
                "stage_hud_mask": stage_hud_mask,
                "progress_series": progress_series,
                "objective_series": objective_series,
                "obj_pos_ticks": obj_pos_ticks,
                "prog_pos_ticks": prog_pos_ticks,
                "hurt_ticks": hurt_ticks,
                "dead_ticks": dead_ticks,
            }

        import cv2

        def _project_for_hud(frame: np.ndarray) -> np.ndarray:
            h, w = frame.shape[:2]
            if h == 240 and w == 320:
                return frame
            w240 = int(round(w * (240.0 / max(1, h))))
            if w240 > 320:
                # Preserve aspect ratio (circular meters/fonts) and edge-anchored top-left/top-right HUD counters.
                rs = cv2.resize(frame, (w240, 240), interpolation=cv2.INTER_AREA)
                x0 = (w240 - 320) // 2
                proj = rs[:, x0 : x0 + 320].copy()
                proj[:48, :84] = rs[:48, :84]
                proj[:48, -84:] = rs[:48, -84:]
                return proj
            return cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)

        self._hud.reset()
        text_boxes = 0
        for i in range(t_len):
            f_i = _project_for_hud(frames_rgb[i])
            frm = f_i[None, ...]
            is_fade = np.array([float(frm.mean()) < 10.0], dtype=bool)
            first = np.array([i == 0], dtype=bool)
            gpu_t = torch.from_numpy(np.ascontiguousarray(frm)).to(self.device, non_blocking=True)
            out = self._hud.step(frm, gpu_t, first=first, is_fade=is_fade)
            if bool(out["text_box"][0]):
                text_boxes += 1
                text_box_mask[i] = True
            stage_hud_mask[i] = bool(out["stage_hud"][0])
            progress_series[i] = int(out["coins"][0])
            objective_series[i] = int(out["stars"][0])
            if i > 0:
                op = float(out["obj_pos"][0])
                pp = float(out["prog_pos"][0])
                ht = float(out["hurt"][0])
                dd = 1.0 if bool(out["dead"][0]) else 0.0
                if op > 0.0:
                    obj_pos_ticks.append(i)
                if pp > 0.0:
                    prog_pos_ticks.append(i)
                if ht > 0.0:
                    hurt_ticks.append(i)
                if dd > 0.0:
                    dead_ticks.append(i)
                obj_events += op
                prog_events += pp
                hurt_events += ht
                death_events += dd
                rewards[i - 1] = (
                    self.w_objective * op
                    + self.w_progress * pp
                    + self.w_hurt * ht
                    + self.w_death * dd
                )
        return {
            "rewards": rewards,
            "objective_up": obj_events,
            "progress_up": prog_events,
            "hurt": hurt_events,
            "deaths": death_events,
            "text_box_frac": text_boxes / max(1, t_len),
            "text_box_mask": text_box_mask,
            "stage_hud_mask": stage_hud_mask,
            "progress_series": progress_series,
            "objective_series": objective_series,
            "obj_pos_ticks": obj_pos_ticks,
            "prog_pos_ticks": prog_pos_ticks,
            "hurt_ticks": hurt_ticks,
            "dead_ticks": dead_ticks,
        }

    def score_episode(self, frames_rgb: np.ndarray) -> dict[str, Any]:
        det = self.score_episode_detailed(frames_rgb)
        return {
            "rewards": det["rewards"],
            "objective_up": det["objective_up"],
            "progress_up": det["progress_up"],
            "hurt": det["hurt"],
            "deaths": det["deaths"],
            "text_box_frac": det["text_box_frac"],
        }


@dataclass
class DenseScoreResult:
    frame_indices: list[int]
    frame_progress: list[float]
    gvl_spearman: float
    terminal_progress: float
    success: int
    reward_hack_flag: bool
    uncertainty: float
    audited_by_oracle: bool = False
    reason: str = ""


class DenseProgressScorer:
    """Local Qwen4-35B GVL temporal ordering + pairwise Robo-Dopamine scorer with active FrontierOracle audits."""

    def __init__(
        self,
        work_dir: Path | str,
        *,
        qwen_url: str = "http://127.0.0.1:8792/v1/chat/completions",
        qwen_model: str = "Qwen/Qwen4-35B-A3B-FP8",
        oracle: FrontierOracle | None = None,
        uncertainty_audit_thresh: float = 0.25,
        timeout_s: float = 90.0,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.qwen_url = str(qwen_url)
        self.qwen_model = str(qwen_model)
        self.oracle = oracle
        self.uncertainty_audit_thresh = float(uncertainty_audit_thresh)
        self.timeout_s = float(timeout_s)
        self._call_idx = 0

    def _call_qwen_vision(self, image_paths: Sequence[Path], system: str, prompt: str) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for p in image_paths:
            b64 = base64.b64encode(Path(p).read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        payload = {
            "model": self.qwen_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "max_tokens": 768,
            "temperature": 0.1,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object"},
        }
        r = requests.post(self.qwen_url, json=payload, timeout=self.timeout_s)
        r.raise_for_status()
        txt = r.json()["choices"][0]["message"]["content"]
        return extract_json(txt)

    def score_trajectory_gvl(
        self,
        frames_rgb: np.ndarray,
        objective: str,
        brief: str,
        *,
        num_frames: int = 8,
        seed: int = 0,
        reference_sheet: Path | None = None,
    ) -> DenseScoreResult:
        """GVL shuffled-frame progress estimation + anti-hacking consistency + optional pairwise audit."""
        self._call_idx += 1
        idxs = sample_episode_indices(len(frames_rgb), num_frames=num_frames)
        # All-shuffled GVL: shuffle ALL frames (including t=0 and t=T-1) so VLM must judge absolute visual progress
        rng = random.Random(int(seed) + self._call_idx * 997)
        perm = list(range(len(idxs)))
        rng.shuffle(perm)

        panel_frames = []
        panel_labels = []
        letter_to_pos: dict[str, int] = {}
        letters = []
        for j, p_i in enumerate(perm):
            letter = chr(ord("A") + j)
            letters.append(letter)
            letter_to_pos[letter] = p_i
            panel_frames.append(frames_rgb[idxs[p_i]])
            panel_labels.append(f"Frame {letter}")

        gvl_sheet = self.work_dir / f"gvl_{self._call_idx:05d}.png"
        make_contact_sheet(panel_frames, panel_labels, gvl_sheet, cols=4, scale=1.0)

        system = (
            "You are a precise visual progress estimator for 3D video games and embodied tasks (Generative Value Learning). "
            "Frames A, B, C... are in SHUFFLED random order — never assume alphabetical order is chronological. "
            "First briefly note what distinct location/action each frame shows, identify any frames in a hazard/failure/stall "
            "and any frames still in the initial starting area, then score each frame's ABSOLUTE progress from 0 to 100 "
            "strictly against the stated objective and manual summary (0 = initial starting position, trapped in a hazard, "
            "taking sustained damage/drain, dead, paused, or stalled; 5-15 = exploring or moving within the initial starting area; "
            "20-45 = progressed into a new zone or completed an early prerequisite step of the objective; "
            "50-75 = actively advancing through a core intermediate phase or target area of the objective; "
            "80-95 = close to or actively engaging the final goal; 100 = clearly achieved the final objective). "
            "Output one raw JSON object only."
        )
        prompt = (
            f"Objective: {objective}\nManual summary:\n{brief[:1200]}\n\n"
            f"Evaluate all shuffled frames {letters}. "
            "List in hazard_frames EVERY frame letter showing the agent trapped in an environmental hazard, "
            "falling out of bounds, dead, paused, or stuck in an unadvanced modal/dialogue overlay (do NOT mark normal active "
            "gameplay as hazard just because a HUD gauge or counter is visible). "
            "List in starting_area_frames ONLY frame letters still in the initial starting area before advancing to a new "
            "zone, phase, or scene required by the objective.\n"
            "Set reward_hack=true if all frames are identical, stalled, paused, or trapped in a hazard.\n"
            "Return JSON with exact keys (observations first, then lists, then scores):\n"
            '{"observations": {"A": "brief 5-word scene", ...}, "hazard_frames": ["..."], "starting_area_frames": ["..."], '
            '"scores": {"A": int, ...}, "success": 0|1, "reward_hack": bool, "confidence": float 0..1, "reason": str}'
        )
        raw = self._call_qwen_vision([gvl_sheet], system, prompt)
        scores_map = raw.get("scores", {}) if isinstance(raw.get("scores"), dict) else {}

        def _parse_frame_letters(key: str) -> set[int]:
            vals = raw.get(key, [])
            out_pos: set[int] = set()
            if isinstance(vals, list):
                for item in vals:
                    s = str(item).strip().replace("Frame ", "").strip().upper()
                    if s in letter_to_pos:
                        out_pos.add(letter_to_pos[s])
            return out_pos

        hazard_pos = _parse_frame_letters("hazard_frames")
        starting_pos = _parse_frame_letters("starting_area_frames")

        ordered_prog = [0.0] * len(idxs)
        for letter, pos in letter_to_pos.items():
            val = scores_map.get(letter, scores_map.get(f"Frame {letter}", 0.0))
            try:
                fval = float(val) / 100.0
            except Exception:
                fval = 0.0
            fval = float(np.clip(fval, 0.0, 1.0))
            if pos in hazard_pos:
                fval = 0.0
            elif pos in starting_pos and fval < 0.90:
                # Starting-area frames cannot claim interior or new-stage progress
                fval = min(fval, 0.15)
            ordered_prog[pos] = fval

        # Temporal ordering consistency (Spearman rho between true time order 0..K-1 and GVL-estimated progress)
        k_len = len(idxs)
        rho = _spearman_corr(list(range(k_len)), ordered_prog)
        end_prog = float(max(ordered_prog[-2:])) if k_len >= 2 else float(ordered_prog[-1])
        start_prog = float(min(ordered_prog[:2])) if k_len >= 2 else float(ordered_prog[0])
        net_delta = end_prog - start_prog
        peak_prog = float(max(ordered_prog)) if ordered_prog else 0.0
        spread = peak_prog - float(min(ordered_prog))

        reward_hack = bool(raw.get("reward_hack", False))
        conf = float(np.clip(float(raw.get("confidence", 0.5)), 0.0, 1.0))
        success = int(bool(raw.get("success", 0)))
        reason = str(raw.get("reason", ""))[:240]

        # Anti-hacking gates:
        # 1) Static / zero-spread clips cannot claim progress
        if spread < 0.04 and end_prog < 0.90:
            reward_hack = True
        # 2) Terminal hazard/water/stall trap: ended in hazard or >=2 of last 3 frames in hazard
        tail_hazards = sum(1 for p in range(max(0, k_len - 3), k_len) if p in hazard_pos)
        if ((k_len - 1) in hazard_pos or tail_hazards >= 2) and success == 0:
            reward_hack = True
            reason = f"[TERMINAL_HAZARD tail={tail_hazards}] {reason}"[:240]
        # 2b) Majority-hazard episode (>=50% of sampled frames in water/pit/dialogue) cannot claim high frontier
        if (not reward_hack) and len(hazard_pos) >= max(3, k_len // 2) and success == 0:
            ordered_prog = [min(p, 0.15) for p in ordered_prog]
            end_prog = min(end_prog, 0.15)
        # 3) Reversed / retreating trajectory: ONLY flag true retreat back below start/peak (never steady frontier hovering!)
        if (net_delta < -0.10 and rho < -0.25) or (end_prog < peak_prog - 0.18 and rho < -0.35 and net_delta <= 0.02):
            reward_hack = True
            reason = f"[RETREAT rho={rho:.2f} net={net_delta:.2f} pk={peak_prog:.2f}->{end_prog:.2f}] {reason}"[:240]

        # Local 35B can NEVER declare final success=1 or >=0.90 unverified (requires HUD objective or FrontierOracle audit)
        if success == 1 or end_prog >= 0.90:
            success = 0
            end_prog = min(end_prog, 0.85)
            ordered_prog = [min(p, 0.85) for p in ordered_prog]

        if reward_hack:
            ordered_prog = [0.0 for _ in ordered_prog]
            term_prog = 0.0
            success = 0
        else:
            # Preserve true absolute visual progress while damping temporally inconsistent clips
            term_prog = float(end_prog)
            if rho < 0.10 and success == 0:
                damp = max(0.30, 0.55 + rho)
                ordered_prog = [float(p * damp) for p in ordered_prog]
                term_prog *= damp

        uncertainty = float(np.clip((1.0 - conf) + max(0.0, 0.4 - rho) * 0.5, 0.0, 1.0))
        audited = False

        # Pass 2 (Frontier Zoom, H1/H6 universal — runs BEFORE FrontierOracle audit so all high scores get audited!):
        # if episode entered a deeper frontier (>=0.35) with >=180 ticks left, sample 8 dense shuffled frames inside [t_front, T-1]
        zoom_claimed_success = False
        if (not reward_hack) and len(ordered_prog) >= 4:
            front_positions = [p_i for p_i, val in enumerate(ordered_prog) if val >= 0.35]
            if front_positions:
                f_pos0 = front_positions[0]
                t_front = int(idxs[f_pos0])
                rem_len = len(frames_rgb) - t_front
                if rem_len >= 180:
                    z_rel = sample_episode_indices(rem_len, num_frames=8)
                    z_idxs = [t_front + int(k) for k in z_rel]
                    z_perm = list(range(len(z_idxs)))
                    rng.shuffle(z_perm)
                    z_frames, z_labels, z_letters = [], [], []
                    z_l2p: dict[str, int] = {}
                    for j, p_i in enumerate(z_perm):
                        let = chr(ord("A") + j)
                        z_letters.append(let)
                        z_l2p[let] = p_i
                        z_frames.append(frames_rgb[z_idxs[p_i]])
                        z_labels.append(f"Frame {let}")
                    zoom_sheet = self.work_dir / f"gvl_zoom_{self._call_idx:05d}.png"
                    make_contact_sheet(z_frames, z_labels, zoom_sheet, cols=4, scale=1.0)
                    z_sys = (
                        "You are scoring fine-grained visual progress on 8 SHUFFLED frames from an advanced portion of an attempt "
                        "strictly against the stated objective and manual (0 = entry into this section, knocked back, or trapped "
                        "in a hazard; 30 = cleared an early obstacle or sub-step; 60 = advanced deep toward the goal; "
                        "85 = immediately approaching or actively completing the target; 100 = clearly completed the final objective "
                        "with visible confirmation or HUD update). Never confuse transient visual effects or UI icons with "
                        "completing the objective. Output one raw JSON object only."
                    )
                    z_prompt = (
                        f"Objective: {objective}\nManual excerpt:\n{brief[:900]}\n\n"
                        f"Evaluate all shuffled frames {z_letters}. "
                        "List in hazard_frames ONLY frames trapped in a hazard, out of bounds, paused, or dead. "
                        'Return JSON: {"hazard_frames": [...], "scores": {"A": int 0..100, ...}, "success": 0|1}'
                    )
                    try:
                        z_raw = self._call_qwen_vision([zoom_sheet], z_sys, z_prompt)
                        z_scores = z_raw.get("scores", {}) if isinstance(z_raw.get("scores"), dict) else {}
                        z_haz: set[int] = set()
                        for item in z_raw.get("hazard_frames", []) if isinstance(z_raw.get("hazard_frames"), list) else []:
                            s_let = str(item).strip().replace("Frame ", "").strip().upper()
                            if s_let in z_l2p:
                                z_haz.add(z_l2p[s_let])
                        base_p = max(0.40, float(ordered_prog[f_pos0]))
                        z_ordered = [base_p] * len(z_idxs)
                        for let, p_i in z_l2p.items():
                            try:
                                fv = float(z_scores.get(let, 0.0)) / 100.0
                            except Exception:
                                fv = 0.0
                            fv = float(np.clip(fv, 0.0, 0.90))
                            z_ordered[p_i] = min(base_p * 0.65, 0.35) if p_i in z_haz else float(base_p + (0.88 - base_p) * fv)
                        if bool(z_raw.get("success", 0)):
                            zoom_claimed_success = True
                        # Merge coarse pre-frontier frames with high-res within-frontier frames
                        merged = [(idxs[i], ordered_prog[i]) for i in range(f_pos0)] + list(zip(z_idxs, z_ordered))
                        merged.sort(key=lambda pair: pair[0])
                        idxs = [p[0] for p in merged]
                        ordered_prog = [p[1] for p in merged]
                        z_rho = _spearman_corr(list(range(len(z_ordered))), z_ordered)
                        term_prog = float(max(z_ordered[-2:])) if z_rho >= -0.25 else float(z_ordered[-1])
                    except Exception:
                        pass

        # $0 local pairwise verification against best_ref_sheet before claiming new frontier or spending oracle calls
        chrono_sheet: Path | None = None
        if not reward_hack and reference_sheet is not None and term_prog >= 0.18:
            chrono_sheet = self.work_dir / f"chrono_{self._call_idx:05d}.png"
            chrono_labels = [f"#{k+1} t={idx}" for k, idx in enumerate(idxs)]
            make_contact_sheet([frames_rgb[i] for i in idxs], chrono_labels, chrono_sheet, cols=4, scale=1.0)
            try:
                pair = self._call_qwen_vision(
                    [chrono_sheet, reference_sheet],
                    "You compare two chronological gameplay contact sheets A (image 1) and B (image 2). Output raw JSON only.",
                    (
                        f"Objective: {objective}\n"
                        "Compare trajectory A (image 1) vs trajectory B (image 2) strictly against the objective. "
                        "Staying in the initial starting area, stalling, or ending in a hazard/failure is <= 0.10 progress; "
                        "advancing through intermediate milestones scales smoothly between 0.20 and 0.85; completing the objective is 1.0. "
                        'Return JSON: {"winner": "A"|"B"|"tie", "progress_a": float 0..1, "reward_hack_a": bool, "reason": str}'
                    ),
                )
                pa = float(np.clip(float(pair.get("progress_a", term_prog)), 0.0, 0.88))
                if bool(pair.get("reward_hack_a", False)):
                    reward_hack = True
                    ordered_prog = [0.0 for _ in ordered_prog]
                    term_prog = 0.0
                    success = 0
                elif str(pair.get("winner", "")).upper() == "B" and pa < term_prog:
                    ratio = pa / max(1e-4, term_prog)
                    ordered_prog = [float(np.clip(p * ratio, 0.0, 1.0)) for p in ordered_prog]
                    term_prog = pa
            except Exception:
                pass

        # Active FrontierOracle audit ONLY on verified non-trivial breakthroughs (>=0.20 after local check)
        if (
            self.oracle is not None
            and not self.oracle.test_mode
            and not reward_hack
            and reference_sheet is not None
            and (term_prog >= 0.20 or zoom_claimed_success)
            and (uncertainty >= self.uncertainty_audit_thresh or zoom_claimed_success or term_prog >= 0.40)
            and self.oracle.budget.audit_calls < self.oracle.budget.max_audit_calls
        ):
            if chrono_sheet is None:
                chrono_sheet = self.work_dir / f"chrono_{self._call_idx:05d}.png"
                chrono_labels = [f"#{k+1} t={idx}" for k, idx in enumerate(idxs)]
                make_contact_sheet([frames_rgb[i] for i in idxs], chrono_labels, chrono_sheet, cols=4, scale=1.0)
            try:
                verdict = self.oracle.audit_progress_pair(chrono_sheet, reference_sheet, objective, brief)
                audited = True
                term_prog = float(verdict["progress_a"])
                success = int(verdict["success_a"])
                reward_hack = bool(verdict["reward_hack_a"])
                reason = f"[ORACLE] {verdict['reason']}"
                if ordered_prog[-1] > 1e-4:
                    ratio = term_prog / ordered_prog[-1]
                    ordered_prog = [float(np.clip(p * ratio, 0.0, 1.0)) for p in ordered_prog]
                else:
                    ordered_prog = list(np.linspace(0.0, term_prog, len(ordered_prog)))
                uncertainty = 0.05
            except Exception:
                pass

        return DenseScoreResult(
            frame_indices=idxs,
            frame_progress=ordered_prog,
            gvl_spearman=float(rho),
            terminal_progress=float(term_prog),
            success=success,
            reward_hack_flag=reward_hack,
            uncertainty=uncertainty,
            audited_by_oracle=audited,
            reason=reason,
        )

    @staticmethod
    def interpolate_per_tick_progress(num_ticks: int, frame_indices: Sequence[int], frame_progress: Sequence[float]) -> np.ndarray:
        if num_ticks <= 0:
            return np.zeros(0, dtype=np.float32)
        if not frame_indices:
            return np.zeros(num_ticks, dtype=np.float32)
        xp = np.asarray(frame_indices, dtype=np.float32)
        fp = np.asarray(frame_progress, dtype=np.float32)
        x = np.arange(num_ticks, dtype=np.float32)
        return np.interp(x, xp, fp).astype(np.float32)


class DistributionalValueNet(nn.Module):
    """pi*0.6 RECAP Binned Distributional Value Network V_phi(o_t, g) over B=51 categorical support bins."""

    def __init__(
        self,
        vis_dim: int = 1024,
        goal_dim: int = 1024,
        d_model: int = 384,
        n_bins: int = 51,
        v_min: float = -1.0,
        v_max: float = 1.0,
        hist_len: int = 4,
    ) -> None:
        super().__init__()
        self.vis_dim = int(vis_dim)
        self.goal_dim = int(goal_dim)
        self.n_bins = int(n_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.hist_len = int(hist_len)

        self.register_buffer("support", torch.linspace(self.v_min, self.v_max, self.n_bins))
        self.vis_proj = nn.Sequential(nn.LayerNorm(vis_dim * 2), nn.Linear(vis_dim * 2, d_model), nn.SiLU())
        self.goal_proj = nn.Sequential(nn.LayerNorm(goal_dim), nn.Linear(goal_dim, d_model), nn.SiLU())
        self.pos_emb = nn.Parameter(torch.randn(1, hist_len + 1, d_model) * 0.02)
        nhead = 8 if d_model % 8 == 0 else (4 if d_model % 4 == 0 else 2)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, dropout=0.1, activation="gelu", batch_first=True
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, self.n_bins),
        )

    def forward(self, vis_hist: torch.Tensor, goal_emb: torch.Tensor) -> torch.Tensor:
        """
        vis_hist: (B, H, vis_dim) pooled SigLIP2 features
        goal_emb: (B, goal_dim) goal text embedding
        returns: logits (B, n_bins)
        """
        b, h, _ = vis_hist.shape
        dz = torch.zeros_like(vis_hist)
        if h > 1:
            dz[:, 1:] = vis_hist[:, 1:] - vis_hist[:, :-1]
        v_tok = self.vis_proj(torch.cat([vis_hist, dz], dim=-1))
        g_tok = self.goal_proj(goal_emb).unsqueeze(1)
        seq = torch.cat([g_tok, v_tok], dim=1)
        seq = seq + self.pos_emb[:, : seq.shape[1]]
        out = self.temporal(seq)
        return self.head(out[:, -1])

    def expected_value(self, vis_hist: torch.Tensor, goal_emb: torch.Tensor) -> torch.Tensor:
        logits = self.forward(vis_hist, goal_emb)
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.support.float()).sum(dim=-1)

    def two_hot_target(self, returns: torch.Tensor) -> torch.Tensor:
        r = returns.float().clamp(self.v_min, self.v_max)
        delta = (self.v_max - self.v_min) / (self.n_bins - 1)
        pos = (r - self.v_min) / delta
        lo = pos.floor().long().clamp(0, self.n_bins - 1)
        hi = (lo + 1).clamp(0, self.n_bins - 1)
        w_hi = (pos - lo.float()).clamp(0.0, 1.0)
        w_lo = 1.0 - w_hi
        target = torch.zeros(r.shape[0], self.n_bins, device=r.device, dtype=torch.float32)
        target.scatter_add_(1, lo.unsqueeze(1), w_lo.unsqueeze(1))
        target.scatter_add_(1, hi.unsqueeze(1), w_hi.unsqueeze(1))
        return target

    def recap_loss(self, vis_hist: torch.Tensor, goal_emb: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
        logits = self.forward(vis_hist, goal_emb).float()
        target = self.two_hot_target(returns)
        log_probs = F.log_softmax(logits, dim=-1)
        return -(target * log_probs).sum(dim=-1).mean()
