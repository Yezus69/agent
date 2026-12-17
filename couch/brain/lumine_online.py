from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image
import requests

from couch.brain.coach import DEFAULT_CLAUDE_BIN, extract_json, make_contact_sheet, sample_episode_indices
from couch.brain.lumine_s2 import SashTurnRecord, strip_lessons_block

DEFAULT_CODEX_BIN = "/home/yezus/.local/bin/codex"
REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class PixelTraceEvents:
    n_frames: int
    hz: float
    duration_s: float
    text_box_frac: float
    stall_frac: float
    fade_ticks: list[int]
    scene_cut_ticks: list[int]
    text_box_starts: list[int]
    text_box_clears: list[int]
    hud_obj_ticks: list[int]
    hud_prog_ticks: list[int]
    hud_hurt_ticks: list[int]
    hud_dead_ticks: list[int]
    hud_summary: dict[str, float]
    modal_advance_ticks: list[int] = field(default_factory=list)
    text_box_mask: list[bool] = field(default_factory=list)
    stall_mask: list[bool] = field(default_factory=list)

    def to_compact_dict(self) -> dict[str, Any]:
        return {
            "n_frames": self.n_frames,
            "hz": self.hz,
            "duration_s": round(self.duration_s, 2),
            "text_box_frac": round(self.text_box_frac, 4),
            "stall_frac": round(self.stall_frac, 4),
            "n_scene_cuts": len(self.scene_cut_ticks),
            "scene_cut_s": [round(t / self.hz, 1) for t in self.scene_cut_ticks[:12]],
            "text_box_clear_s": [round(t / self.hz, 1) for t in self.text_box_clears[:12]],
            "modal_advance_s": [round(t / self.hz, 1) for t in self.modal_advance_ticks[:16]],
            "hud_obj_s": [round(t / self.hz, 1) for t in self.hud_obj_ticks[:12]],
            "hud_prog_s": [round(t / self.hz, 1) for t in self.hud_prog_ticks[:16]],
            "hud_hurt_s": [round(t / self.hz, 1) for t in self.hud_hurt_ticks[:12]],
            "hud_dead_s": [round(t / self.hz, 1) for t in self.hud_dead_ticks[:12]],
            "hud_summary": self.hud_summary,
        }


def analyze_pixel_trace(
    frames_rgb: np.ndarray,
    hud_detailed: dict[str, Any] | None = None,
    *,
    hz: float = 10.0,
) -> PixelTraceEvents:
    """Pure-pixel universal timeline analyzer (H1/H6 strict: fades, scene cuts, stalls, HUD transitions)."""
    n = int(len(frames_rgb))
    hz_f = max(1e-3, float(hz))
    if n == 0:
        return PixelTraceEvents(
            n_frames=0,
            hz=hz_f,
            duration_s=0.0,
            text_box_frac=0.0,
            stall_frac=0.0,
            fade_ticks=[],
            scene_cut_ticks=[],
            text_box_starts=[],
            text_box_clears=[],
            hud_obj_ticks=[],
            hud_prog_ticks=[],
            hud_hurt_ticks=[],
            hud_dead_ticks=[],
            hud_summary={"objective_up": 0.0, "progress_up": 0.0, "hurt": 0.0, "deaths": 0.0},
        )

    small = np.stack(
        [cv2.resize(np.asarray(f, dtype=np.uint8), (64, 36), interpolation=cv2.INTER_AREA) for f in frames_rgb],
        axis=0,
    ).astype(np.float32)
    luma = small.mean(axis=(1, 2, 3))
    fade_mask = luma < 14.0
    fade_ticks = [int(i) for i in np.flatnonzero(fade_mask)]

    scene_cut_ticks: list[int] = []
    in_fade = False
    last_cut = -999
    for i in range(n):
        if luma[i] < 14.0:
            in_fade = True
        elif in_fade and luma[i] >= 30.0:
            in_fade = False
            if (i - last_cut) >= max(5, int(hz_f)):
                scene_cut_ticks.append(i)
                last_cut = i

    lookback = max(2, int(round(1.5 * hz_f)))
    stall_mask_arr = np.zeros(n, dtype=bool)
    for i in range(lookback, n):
        mad = float(np.abs(small[i] - small[i - lookback]).mean())
        if mad < 3.5:
            stall_mask_arr[i] = True

    if hud_detailed is not None:
        tb_mask = np.asarray(hud_detailed.get("text_box_mask", np.zeros(n, dtype=bool)), dtype=bool)
        if len(tb_mask) != n:
            tb_mask = np.zeros(n, dtype=bool)
        hud_obj = [int(x) for x in hud_detailed.get("obj_pos_ticks", [])]
        hud_prog = [int(x) for x in hud_detailed.get("prog_pos_ticks", [])]
        hud_hurt = [int(x) for x in hud_detailed.get("hurt_ticks", [])]
        hud_dead = [int(x) for x in hud_detailed.get("dead_ticks", [])]
        hud_sum = {
            "objective_up": float(hud_detailed.get("objective_up", 0.0)),
            "progress_up": float(hud_detailed.get("progress_up", 0.0)),
            "hurt": float(hud_detailed.get("hurt", 0.0)),
            "deaths": float(hud_detailed.get("deaths", 0.0)),
        }
    else:
        tb_mask = np.zeros(n, dtype=bool)
        hud_obj, hud_prog, hud_hurt, hud_dead = [], [], [], []
        hud_sum = {"objective_up": 0.0, "progress_up": 0.0, "hurt": 0.0, "deaths": 0.0}

    tb_starts: list[int] = []
    tb_clears: list[int] = []
    modal_advances: list[int] = []
    run_true = 0
    last_adv = -999
    for i in range(n):
        if tb_mask[i]:
            if run_true == 0:
                tb_starts.append(i)
            elif run_true >= 3 and i >= 2 and not fade_mask[i] and not fade_mask[i - 2]:
                # Detect pure-pixel modal page/state change while modal overlay stays active
                delta_tb = float(np.abs(small[i] - small[i - 2]).mean())
                if delta_tb >= 3.0 and (i - last_adv) >= max(6, int(round(0.8 * hz_f))):
                    modal_advances.append(i)
                    last_adv = i
            run_true += 1
        else:
            if run_true >= 4:
                end_ok = min(n, i + 3)
                if not bool(tb_mask[i:end_ok].any()):
                    tb_clears.append(i)
            run_true = 0

    return PixelTraceEvents(
        n_frames=n,
        hz=hz_f,
        duration_s=max(0.0, (n - 1) / hz_f),
        text_box_frac=float(tb_mask.mean()),
        stall_frac=float(stall_mask_arr.mean()),
        fade_ticks=fade_ticks,
        scene_cut_ticks=scene_cut_ticks,
        text_box_starts=tb_starts,
        text_box_clears=tb_clears,
        hud_obj_ticks=hud_obj,
        hud_prog_ticks=hud_prog,
        hud_hurt_ticks=hud_hurt,
        hud_dead_ticks=hud_dead,
        hud_summary=hud_sum,
        modal_advance_ticks=modal_advances,
        text_box_mask=tb_mask.tolist(),
        stall_mask=stall_mask_arr.tolist(),
    )


def select_keyframe_indices(
    n_frames: int,
    events: PixelTraceEvents | None = None,
    *,
    num_frames: int = 16,
) -> list[int]:
    """Chronological pure-pixel keyframe selection mixing uniform grid + scene cuts / dialog clears / HUD gains."""
    if n_frames <= 0:
        raise ValueError("n_frames must be positive")
    k = max(2, int(num_frames))
    if n_frames <= k:
        return list(range(n_frames))

    anchors: list[int] = [0, n_frames - 1]
    if events is not None:
        # Prioritize pure-pixel structural events (never fade black frames!)
        for t in events.hud_obj_ticks[:3]:
            anchors.append(min(n_frames - 1, max(0, t)))
        for t in events.scene_cut_ticks[:4]:
            anchors.append(min(n_frames - 1, t + 5))
        for t in events.text_box_clears[:2]:
            anchors.append(min(n_frames - 1, t + 4))
        for t in events.hud_prog_ticks[:2]:
            anchors.append(min(n_frames - 1, max(0, t)))

    min_gap = max(2, n_frames // (k * 2))
    chosen: list[int] = []
    for idx in sorted(set(anchors)):
        if all(abs(idx - prev) >= min_gap for prev in chosen):
            chosen.append(idx)
    if len(chosen) > k:
        keep_pos = sample_episode_indices(len(chosen), num_frames=k)
        chosen = [chosen[p] for p in keep_pos]

    if len(chosen) < k:
        uniform = sample_episode_indices(n_frames, num_frames=k)
        # Fill remaining slots greedily by farthest distance from already-selected indices
        while len(chosen) < k:
            best_idx = None
            best_dist = -1
            for cand in uniform:
                if cand in chosen:
                    continue
                d = min(abs(cand - c) for c in chosen) if chosen else n_frames
                if d > best_dist:
                    best_dist = d
                    best_idx = cand
            if best_idx is None:
                break
            chosen.append(best_idx)
    return sorted(chosen[:k])


def save_episode_trace(
    episode_dir: Path,
    frames_rgb: np.ndarray,
    turns: Sequence[SashTurnRecord],
    events: PixelTraceEvents,
    *,
    ep_id: str,
    round_idx: int,
    seed: int,
    hypothesis_name: str,
    training_notes: Sequence[str],
    actor_stats: dict[str, Any],
    hz: float = 10.0,
    jpeg_quality: int = 85,
    sheet_frames: int = 16,
    sheet_scale: float = 0.6,
) -> dict[str, Any]:
    """Persist exact SASH JPEG turns, pure-pixel events, and keyframe contact sheet."""
    episode_dir = Path(episode_dir)
    jpg_dir = episode_dir / "frames_jpg"
    jpg_dir.mkdir(parents=True, exist_ok=True)

    n_f = len(frames_rgb)
    saved_turns: list[dict[str, Any]] = []
    for idx, tr in enumerate(turns):
        t_idx = min(max(0, int(tr.req_tick)), max(0, n_f - 1))
        rel = f"frames_jpg/obs_{idx:04d}.jpg"
        jpg_path = episode_dir / rel
        bgr = cv2.cvtColor(np.asarray(frames_rgb[t_idx], dtype=np.uint8), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            raise RuntimeError(f"JPEG encode failed for {jpg_path}")
        jpg_path.write_bytes(buf.tobytes())
        rec = asdict(tr)
        rec["t_s"] = round(tr.req_tick / max(1e-3, hz), 2)
        rec["image_rel"] = rel
        rec["image_path"] = str(jpg_path.resolve())
        saved_turns.append(rec)

    k_idxs = select_keyframe_indices(n_f, events, num_frames=sheet_frames)
    cut_set = set(events.scene_cut_ticks)
    hud_set = set(events.hud_obj_ticks) | set(events.hud_prog_ticks)
    labels: list[str] = []
    for k, fi in enumerate(k_idxs):
        tags: list[str] = []
        if any(abs(fi - c) <= 8 for c in cut_set):
            tags.append("CUT")
        if fi < len(events.text_box_mask) and events.text_box_mask[fi]:
            tags.append("TEXT")
        if any(abs(fi - h) <= 4 for h in hud_set):
            tags.append("HUD+")
        tag_str = f" [{' '.join(tags)}]" if tags else ""
        labels.append(f"#{k + 1} t={fi / hz:.1f}s{tag_str}")

    sheet_path = episode_dir / "sheet.png"
    make_contact_sheet([frames_rgb[i] for i in k_idxs], labels, sheet_path, cols=4, scale=sheet_scale)

    (episode_dir / "turns.json").write_text(json.dumps(saved_turns, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (episode_dir / "pixel_events.json").write_text(
        json.dumps(events.to_compact_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    thoughts_summary = [
        {"t_s": round(tr.req_tick / hz, 1), "thought": tr.thought[:240]}
        for tr in turns
        if tr.thought.strip()
    ]
    meta: dict[str, Any] = {
        "ep_id": ep_id,
        "round_idx": int(round_idx),
        "seed": int(seed),
        "hypothesis_name": str(hypothesis_name),
        "training_notes": list(training_notes),
        "n_frames": n_f,
        "n_turns": len(saved_turns),
        "duration_s": round(events.duration_s, 2),
        "hz": float(hz),
        "sheet_path": str(sheet_path.resolve()),
        "trace_dir": str(episode_dir.resolve()),
        "pixel_events": events.to_compact_dict(),
        "actor_stats": actor_stats,
        "thoughts_summary": thoughts_summary[:24],
    }
    (episode_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


@dataclass
class CoachWindow:
    t_start_s: float
    t_end_s: float
    weight: float = 1.0
    reason: str = ""


@dataclass
class CoachEpisodeVerdict:
    ep_id: str
    rank: int
    progress_score: float
    beat_reference: bool
    milestone_reached: str
    good_windows: list[CoachWindow]
    bad_windows: list[CoachWindow]


@dataclass
class CoachHypothesis:
    name: str
    notes: list[str]


@dataclass
class RoundCoachVerdict:
    round_diagnosis: str
    episodes: dict[str, CoachEpisodeVerdict]
    next_hypotheses: list[CoachHypothesis]
    provider: str = ""
    model: str = ""
    latency_s: float = 0.0
    cost_usd: float = 0.0


def parse_coach_verdict(
    raw_text: str,
    ep_durations: dict[str, float],
    *,
    min_window_s: float = 1.5,
) -> RoundCoachVerdict:
    """Strictly parse and validate Frontier Coach JSON output (clamping times/scores & dropping malformed windows)."""
    data = extract_json(raw_text)
    diagnosis = str(data.get("round_diagnosis", "")).strip()[:400]

    parsed_eps: dict[str, CoachEpisodeVerdict] = {}
    raw_eps = data.get("episodes", [])
    ep_items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_eps, list):
        for item in raw_eps:
            if isinstance(item, dict):
                ep_items.append((str(item.get("ep_id", "")).strip(), item))
    elif isinstance(raw_eps, dict):
        for k, item in raw_eps.items():
            if isinstance(item, dict):
                ep_items.append((str(item.get("ep_id", k)).strip(), item))

    def _resolve_ep_id(raw_id: str) -> str | None:
        if raw_id in ep_durations:
            return raw_id
        low = raw_id.lower()
        for valid_id in ep_durations:
            if valid_id.lower() == low or (low and (valid_id.lower().startswith(low) or low in valid_id.lower())):
                return valid_id
        return None

    for idx, (raw_id, item) in enumerate(ep_items):
        eid = _resolve_ep_id(raw_id)
        if eid is None or eid in parsed_eps:
            continue
        dur = max(0.0, float(ep_durations[eid]))
        try:
            prog = float(np.clip(float(item.get("progress_score", 0.0)), 0.0, 1.0))
        except Exception:
            prog = 0.0
        try:
            rank = max(1, int(item.get("rank", idx + 1)))
        except Exception:
            rank = idx + 1
        beat_ref = bool(item.get("beat_reference", False))
        milestone = str(item.get("milestone_reached", "exploring")).strip()[:80] or "exploring"

        def _parse_windows(raw_list: Any, default_w: float) -> list[CoachWindow]:
            out: list[CoachWindow] = []
            if not isinstance(raw_list, list):
                return out
            for w in raw_list:
                if not isinstance(w, dict):
                    continue
                try:
                    ts = float(np.clip(float(w.get("t_start_s", 0.0)), 0.0, dur))
                    te = float(np.clip(float(w.get("t_end_s", 0.0)), 0.0, dur))
                except Exception:
                    continue
                if te - ts < min_window_s:
                    continue
                try:
                    wt = float(np.clip(float(w.get("weight", default_w)), 0.25, 3.0))
                except Exception:
                    wt = default_w
                out.append(CoachWindow(t_start_s=round(ts, 2), t_end_s=round(te, 2), weight=wt, reason=str(w.get("reason", ""))[:180]))
            return out

        goods = _parse_windows(item.get("good_windows", []), 1.0)
        bads = _parse_windows(item.get("bad_windows", []), 1.0)
        parsed_eps[eid] = CoachEpisodeVerdict(
            ep_id=eid,
            rank=rank,
            progress_score=prog,
            beat_reference=beat_ref,
            milestone_reached=milestone,
            good_windows=goods,
            bad_windows=bads,
        )

    if ep_durations and not parsed_eps:
        raise ValueError(f"Coach JSON matched 0 of {len(ep_durations)} valid episodes: {raw_text[:240]!r}")

    for eid in ep_durations:
        if eid not in parsed_eps:
            parsed_eps[eid] = CoachEpisodeVerdict(
                ep_id=eid,
                rank=len(ep_durations),
                progress_score=0.0,
                beat_reference=False,
                milestone_reached="unranked",
                good_windows=[],
                bad_windows=[],
            )

    hyps: list[CoachHypothesis] = []
    raw_hyps = data.get("next_hypotheses", [])
    if isinstance(raw_hyps, list):
        seen_joined: set[str] = set()
        for idx, h in enumerate(raw_hyps):
            if not isinstance(h, dict):
                continue
            name = str(h.get("name", f"hyp_{idx + 1}")).strip()[:48] or f"hyp_{idx + 1}"
            raw_notes = h.get("notes", [])
            if isinstance(raw_notes, str):
                raw_notes = [raw_notes]
            notes = [str(n).strip()[:220] for n in raw_notes if str(n).strip()][:3]
            if not notes:
                continue
            key = " | ".join(notes).lower()
            if key in seen_joined:
                continue
            seen_joined.add(key)
            hyps.append(CoachHypothesis(name=name, notes=notes))

    return RoundCoachVerdict(round_diagnosis=diagnosis, episodes=parsed_eps, next_hypotheses=hyps)


class FrontierCoach:
    """Training-only paid Frontier Coach & Pairwise Visual Ranker (H1/H3/H6/H7 strict)."""

    def __init__(
        self,
        work_dir: Path | str,
        *,
        provider: str = "claude",
        model: str = "sonnet",
        fallback_provider: str | None = "codex",
        fallback_model: str = "",
        test_mode: bool = False,
        max_calls: int = 12,
        max_usd: float = 2.0,
        claude_bin: str = DEFAULT_CLAUDE_BIN,
        codex_bin: str = DEFAULT_CODEX_BIN,
        timeout_s: float = 180.0,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.provider = str(provider).lower()
        self.model = str(model)
        self.fallback_provider = str(fallback_provider).lower() if fallback_provider else None
        self.fallback_model = str(fallback_model)
        self.test_mode = bool(test_mode)
        self.max_calls = int(max_calls)
        self.max_usd = float(max_usd)
        self.claude_bin = str(claude_bin)
        self.codex_bin = str(codex_bin)
        self.timeout_s = float(timeout_s)
        self.calls_used = 0
        self.total_cost_usd = 0.0
        self.ledger_path = self.work_dir / "coach_ledger.jsonl"

    def _guard(self) -> None:
        if self.test_mode:
            raise RuntimeError("FrontierCoach is forbidden in test_mode (H7)")
        if self.calls_used >= self.max_calls:
            raise RuntimeError(f"FrontierCoach call budget exhausted ({self.calls_used}/{self.max_calls})")
        if self.total_cost_usd >= self.max_usd:
            raise RuntimeError(f"FrontierCoach USD budget exhausted (${self.total_cost_usd:.3f}/${self.max_usd:.2f})")

    def _invoke_provider(
        self,
        provider: str,
        model: str,
        prompt: str,
        image_paths: Sequence[Path],
        system: str,
    ) -> tuple[str, float, float]:
        t0 = time.perf_counter()
        abs_imgs = [str(Path(p).resolve()) for p in image_paths]
        if provider == "claude":
            full_prompt = (
                f"{system}\n\nInspect EVERY image file below with the Read tool before answering:\n"
                + "\n".join(f"- {p}" for p in abs_imgs)
                + f"\n\n{prompt}"
            )
            cmd = [
                self.claude_bin,
                "-p",
                full_prompt,
                "--model",
                model,
                "--output-format",
                "json",
                "--allowedTools",
                "Read",
                "--permission-mode",
                "bypassPermissions",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s, check=False)
            dt = time.perf_counter() - t0
            if proc.returncode != 0:
                raise RuntimeError(f"claude CLI failed ({proc.returncode}): {proc.stderr[:400]}")
            envelope = json.loads(proc.stdout)
            text = str(envelope.get("result", "")).strip()
            cost_usd = float(envelope.get("total_cost_usd", 0.0) or 0.0)
            return text, dt, cost_usd

        if provider == "codex":
            out_file = self.work_dir / f"codex_coach_{int(time.time() * 1000)}.txt"
            cmd = [
                self.codex_bin,
                "exec",
                "--skip-git-repo-check",
                "--output-last-message",
                str(out_file),
            ]
            if model:
                cmd += ["-m", model]
            for img in abs_imgs:
                cmd += ["-i", img]
            cmd.append(f"{system}\n\n{prompt}")
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s, check=False)
            dt = time.perf_counter() - t0
            if proc.returncode != 0:
                raise RuntimeError(f"codex CLI failed ({proc.returncode}): {proc.stderr[:400]}")
            text = out_file.read_text(encoding="utf-8").strip() if out_file.exists() else proc.stdout.strip()
            return text, dt, 0.0

        raise ValueError(f"Unsupported coach provider: {provider}")

    def review_round(
        self,
        round_idx: int,
        episodes: Sequence[dict[str, Any]],
        *,
        objective: str,
        kbm_guide: str,
        kbm_brief: str,
        reference_ep: dict[str, Any] | None = None,
        num_hypotheses: int = 3,
        prior_round_diagnoses: Sequence[str] = (),
    ) -> RoundCoachVerdict:
        """Rank a round's attempts purely from contact sheets, pixel events, and own thoughts; propose next hypotheses."""
        self._guard()
        if not episodes:
            raise ValueError("episodes must be non-empty")

        image_paths: list[Path] = []
        ep_durations: dict[str, float] = {}
        ep_blocks: list[str] = []

        if reference_ep is not None and Path(reference_ep["sheet_path"]).exists():
            ref_path = Path(reference_ep["sheet_path"]).resolve()
            image_paths.append(ref_path)
            ep_blocks.append(
                f"REFERENCE_BEST (from round {reference_ep.get('round_idx', '?')}, "
                f"prior score={reference_ep.get('progress_score', 0.0):.2f}, "
                f"milestone={reference_ep.get('milestone_reached', '?')}): image={ref_path.name}"
            )

        for ep in episodes:
            eid = str(ep["ep_id"])
            sheet_p = Path(ep["sheet_path"]).resolve()
            image_paths.append(sheet_p)
            ep_durations[eid] = float(ep.get("duration_s", 0.0))
            pe = ep.get("pixel_events", {})
            st = ep.get("actor_stats", {})
            thoughts = ep.get("thoughts_summary", [])
            th_lines = "\n".join(f"    t={t['t_s']}s: {t['thought']}" for t in thoughts[:10]) or "    (no thoughts)"
            ep_blocks.append(
                f"EPISODE {eid} | image={sheet_p.name} | hyp={ep.get('hypothesis_name', 'base')} | "
                f"dur={ep.get('duration_s', 0.0)}s | text_box_frac={pe.get('text_box_frac', 0.0):.2f} | "
                f"stall_frac={pe.get('stall_frac', 0.0):.2f} | cuts_s={pe.get('scene_cut_s', [])} | "
                f"text_clears_s={pe.get('text_box_clear_s', [])} | hud={pe.get('hud_summary', {})} | "
                f"top_keys={st.get('top_keys', [])[:6]} | unmapped={st.get('unmapped_keys', [])[:4]}\n"
                f"  Agent thoughts:\n{th_lines}"
            )

        prior_txt = "\n".join(f"- R{i + 1}: {d}" for i, d in enumerate(prior_round_diagnoses[-4:])) or "(first round)"

        system = (
            "You are a skeptical, razor-sharp embodied-AI coach reviewing live autonomous gameplay contact sheets "
            "from one training round. Every panel is labeled with its exact timestamp in seconds (t=XX.Xs). "
            "Judge progress strictly from visible frames and HUD changes — NEVER be fooled by camera spinning, "
            "standing still, waiting in unchanged dialogue boxes, swimming/hazard traps, or retreating back through "
            "an entrance. Every control suggestion MUST use the exact PC keyboard/mouse bindings in the control guide "
            "(NEVER tell the player to press console button letters like 'A' when the PC keybind is 'Space' or 'LB'). "
            "Never give step-by-step walkthrough coordinates or scripted key macros — give crisp, general visual-motor "
            "and control hypotheses grounded in what you actually see. Output ONE raw JSON object only."
        )
        prompt = (
            f"ROUND {round_idx} REVIEW\n"
            f"Objective: {objective}\n\n"
            f"PC Controls (EXACT bindings used by the player — use ONLY these key names):\n{kbm_guide}\n\n"
            f"Game Manual Excerpt:\n{kbm_brief[:1600]}\n\n"
            f"Prior round diagnoses:\n{prior_txt}\n\n"
            "Episodes in this round:\n"
            + "\n\n".join(ep_blocks)
            + "\n\n"
            "TASKS:\n"
            "1. Compare all episodes visually (and against REFERENCE_BEST if provided). Rank them 1..N (1=best). "
            "Assign absolute progress_score in [0.0, 1.0]: 0.0=trapped/stalled/hazard, 0.05-0.18=moving in start zone "
            "or cleared initial blocker, 0.22-0.45=entered new interior/hub/prerequisite zone, 0.50-0.75=entered core "
            "stage and advancing toward goal, 0.80-0.95=engaging final target/boss, 1.0=achieved objective (HUD confirmed).\n"
            "2. For EACH episode, mark exact [t_start_s, t_end_s] good_windows where the player made GENUINE visual "
            "progress (clean navigation toward goal, clearing a modal dialogue box with the right key, entering a new "
            "room/stage, climbing/advancing, collecting items) and bad_windows where it stalled, pressed wrong keys "
            "in a modal box, got trapped in hazards, or backtracked. Give higher weight (1.3-2.0) to breakthrough "
            "moments like clearing a dialog, entering a doorway/portal, or advancing into a new zone.\n"
            f"3. Propose {int(num_hypotheses)} GENUINELY DIFFERENT physical/visual/control hypotheses for next round's "
            "parallel exploration lives. IMPORTANT: Include any ALREADY-VERIFIED critical survival/control rule (such as "
            "rapidly tapping Space or LB with brief releases to clear ANY modal dialogue box in <5s instead of waiting "
            "or pressing literal on-screen gamepad letters like A/C, and avoiding repeating known hazards) as bullet 1 "
            "in EVERY hypothesis, and vary the FRONTIER exploration tactic as bullet 2 across the parallel lives so all "
            "lives clear solved early blockers quickly and explore distinct routes at the furthest frontier. "
            "Keep each bullet <= 28 words and strictly using PC KBM key names.\n\n"
            "Return raw JSON matching this exact schema:\n"
            "{\n"
            '  "round_diagnosis": "1-2 concise sentences",\n'
            '  "episodes": [\n'
            "    {\n"
            '      "ep_id": "...", "rank": 1, "progress_score": 0.35, "beat_reference": true,\n'
            '      "milestone_reached": "short_visual_stage_tag",\n'
            '      "good_windows": [{"t_start_s": 0.0, "t_end_s": 25.0, "weight": 1.2, "reason": "..."}],\n'
            '      "bad_windows": [{"t_start_s": 25.0, "t_end_s": 120.0, "reason": "..."}]\n'
            "    }\n"
            "  ],\n"
            '  "next_hypotheses": [\n'
            '    {"name": "short_id", "notes": ["actionable PC-KBM visual hypothesis <=28 words", "..."]}\n'
            "  ]\n"
            "}"
        )

        attempts = [(self.provider, self.model), (self.provider, self.model)]
        if self.fallback_provider and self.fallback_provider != self.provider:
            attempts.append((self.fallback_provider, self.fallback_model))

        last_exc: Exception | None = None
        for prov, mod in attempts:
            try:
                raw_text, dt_s, cost_usd = self._invoke_provider(prov, mod, prompt, image_paths, system)
                self.total_cost_usd += cost_usd
                verdict = parse_coach_verdict(raw_text, ep_durations)
                verdict.provider = prov
                verdict.model = mod
                verdict.latency_s = round(dt_s, 3)
                verdict.cost_usd = round(cost_usd, 6)
                self.calls_used += 1
                self._log_ledger(round_idx, verdict)
                return verdict
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"All FrontierCoach providers failed: {last_exc}")

    def _log_ledger(self, round_idx: int, verdict: RoundCoachVerdict) -> None:
        rec = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "round_idx": int(round_idx),
            "provider": verdict.provider,
            "model": verdict.model,
            "latency_s": verdict.latency_s,
            "cost_usd": verdict.cost_usd,
            "calls_used": self.calls_used,
            "cumulative_usd": round(self.total_cost_usd, 6),
            "round_diagnosis": verdict.round_diagnosis,
            "episodes": {k: asdict(v) for k, v in verdict.episodes.items()},
            "next_hypotheses": [asdict(h) for h in verdict.next_hypotheses],
        }
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


@dataclass
class TrainingWindow:
    win_id: str
    ep_id: str
    round_idx: int
    tier: int
    event_tag: str
    progress_score: float
    weight: float
    t_start_s: float
    t_end_s: float
    prior_thoughts: list[dict[str, Any]]
    lead_in_turns: list[dict[str, Any]]
    supervised_turns: list[dict[str, Any]]
    is_negative: bool = False
    reason: str = ""

    def to_worker_sample(self) -> dict[str, Any]:
        return {
            "win_id": self.win_id,
            "weight": float(self.weight),
            "prior_thoughts": self.prior_thoughts,
            "lead_in_turns": self.lead_in_turns,
            "supervised_turns": self.supervised_turns,
        }


def _overlaps_any(t_s: float, windows: Sequence[CoachWindow]) -> bool:
    return any(w.t_start_s <= t_s <= w.t_end_s for w in windows)


def extract_windows_from_episode(
    trace_dir: Path,
    verdict: CoachEpisodeVerdict,
    events: PixelTraceEvents,
    *,
    round_idx: int,
    window_frames: int = 16,
    lead_in_frames: int = 4,
    max_prior_thoughts: int = 3,
    stride_frames: int = 12,
    min_supervised_turns: int = 4,
) -> tuple[list[TrainingWindow], list[TrainingWindow]]:
    """Extract clean SASH-layout positive & negative TrainingWindows strictly excluding bad_windows."""
    turns_path = Path(trace_dir) / "turns.json"
    turns: list[dict[str, Any]] = json.loads(turns_path.read_text(encoding="utf-8"))
    if not turns:
        return [], []

    hz = max(1e-3, float(events.hz))
    tier = min(3, max(0, int(verdict.progress_score * 4.0)))
    cut_s = [t / hz for t in events.scene_cut_ticks]
    clear_s = [t / hz for t in events.text_box_clears]
    modal_adv_s = [t / hz for t in events.modal_advance_ticks]
    hud_s = [t / hz for t in (events.hud_obj_ticks + events.hud_prog_ticks)]

    def _turn_pressed_action_btn(tr: dict[str, Any]) -> bool:
        pads = tr.get("pads")
        if isinstance(pads, list) and pads:
            for p in pads:
                if isinstance(p, list) and len(p) > 2 and any(float(v) > 0.5 for v in p[2:5]):
                    return True
            return False
        raw = str(tr.get("raw", "")).lower()
        return any(tok in raw for tok in ("space", "enter", " lb", " f"))

    def _turn_payload(tr: dict[str, Any], weight: float | None = None) -> dict[str, Any]:
        p: dict[str, Any] = {
            "image_path": tr["image_path"],
            "reply": str(tr["raw"]).removesuffix("<|im_end|>"),
        }
        if weight is not None:
            p["weight"] = float(weight)
        return p

    def _prior_good_thoughts(before_idx: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for k in range(before_idx):
            tr = turns[k]
            if not tr.get("has_thought"):
                continue
            if _overlaps_any(float(tr["t_s"]), verdict.bad_windows):
                continue
            out.append(_turn_payload(tr))
        return out[-max_prior_thoughts:] if max_prior_thoughts > 0 else []

    def _lead_in(start_idx: int, exclude_bad: bool = True) -> tuple[list[dict[str, Any]], int]:
        lo = max(0, start_idx - max(0, lead_in_frames))
        out: list[dict[str, Any]] = []
        first_idx = start_idx
        for k in range(lo, start_idx):
            tr = turns[k]
            if exclude_bad and _overlaps_any(float(tr["t_s"]), verdict.bad_windows):
                continue
            if not out:
                first_idx = k
            out.append(_turn_payload(tr))
        return out, first_idx

    pos_windows: list[TrainingWindow] = []
    for w_i, gw in enumerate(verdict.good_windows):
        idxs = [
            k
            for k, tr in enumerate(turns)
            if gw.t_start_s <= float(tr["t_s"]) <= gw.t_end_s
            and not _overlaps_any(float(tr["t_s"]), verdict.bad_windows)
        ]
        if len(idxs) < min_supervised_turns:
            continue

        # Slice contiguous runs into fixed-budget SASH training windows
        step = max(1, int(stride_frames))
        wf = max(min_supervised_turns, int(window_frames))
        chunk_starts = list(range(0, max(1, len(idxs) - wf + 1), step))
        if len(idxs) > wf and chunk_starts[-1] + wf < len(idxs):
            chunk_starts.append(len(idxs) - wf)

        for c_i, cs in enumerate(chunk_starts):
            sub_idxs = idxs[cs : cs + wf]
            if len(sub_idxs) < min_supervised_turns:
                continue
            t0 = float(turns[sub_idxs[0]]["t_s"])
            t1 = float(turns[sub_idxs[-1]]["t_s"])

            has_hud = any(t0 - 1.0 <= ts <= t1 + 1.5 for ts in hud_s)
            has_cut = any(t0 - 1.0 <= ts <= t1 + 1.5 for ts in cut_s)
            has_clear = any(t0 - 1.0 <= ts <= t1 + 2.0 for ts in clear_s)

            # Pure-pixel frozen-stall guard: NEVER drop windows that clear a text box or cross a scene cut/HUD gain!
            if (not has_hud) and (not has_cut) and (not has_clear) and events.stall_mask:
                st_flags = [
                    events.stall_mask[min(len(events.stall_mask) - 1, int(turns[k]["req_tick"]))]
                    for k in sub_idxs
                ]
                if (t1 - t0) >= 12.0 and float(np.mean(st_flags)) >= 0.92:
                    continue

            if has_hud:
                etag = "hud_gain"
                bonus = 1.4
            elif has_cut:
                etag = "scene_cut"
                bonus = 1.3
            elif has_clear:
                etag = "text_clear"
                bonus = 1.35
            else:
                etag = "navigate"
                bonus = 1.0

            w_val = float(np.clip(gw.weight * (0.75 + 0.75 * verdict.progress_score) * bonus, 0.5, 2.5))
            lead, first_lead_idx = _lead_in(sub_idxs[0], exclude_bad=True)
            priors = _prior_good_thoughts(first_lead_idx)
            sup = [_turn_payload(turns[k], weight=w_val) for k in sub_idxs]
            pos_windows.append(
                TrainingWindow(
                    win_id=f"{verdict.ep_id}_g{w_i}_c{c_i}",
                    ep_id=verdict.ep_id,
                    round_idx=int(round_idx),
                    tier=tier,
                    event_tag=etag,
                    progress_score=verdict.progress_score,
                    weight=round(w_val, 3),
                    t_start_s=round(t0, 2),
                    t_end_s=round(t1, 2),
                    prior_thoughts=priors,
                    lead_in_turns=lead,
                    supervised_turns=sup,
                    is_negative=False,
                    reason=gw.reason,
                )
            )

    # Pure-pixel agent-caused modal advance/clear rescue (H1/H3/H6):
    # Even inside slow dialogue spans marked bad by Coach, rescue the crisp 1.8s action window
    # where the agent's own button press actually advanced or cleared the modal box.
    rescued_spans: list[tuple[float, float]] = []
    modal_events_s = sorted(set(round(s, 2) for s in (clear_s + modal_adv_s)))
    for m_i, ev_s in enumerate(modal_events_s):
        win_lo = max(0.0, ev_s - 1.8)
        win_hi = ev_s + 0.8
        cand_idxs = [k for k, tr in enumerate(turns) if win_lo <= float(tr["t_s"]) <= win_hi]
        pre_idxs = [k for k in cand_idxs if float(turns[k]["t_s"]) <= ev_s + 0.1]
        if len(cand_idxs) < min_supervised_turns or not any(_turn_pressed_action_btn(turns[k]) for k in pre_idxs):
            continue
        rescued_spans.append((win_lo, win_hi))
        lead, first_lead_idx = _lead_in(cand_idxs[0], exclude_bad=False)
        priors = _prior_good_thoughts(first_lead_idx)
        w_val = 2.0 if any(abs(ev_s - cs) <= 0.3 for cs in clear_s) else 1.75
        sup = [_turn_payload(turns[k], weight=w_val) for k in cand_idxs[:window_frames]]
        pos_windows.append(
            TrainingWindow(
                win_id=f"{verdict.ep_id}_m{m_i}",
                ep_id=verdict.ep_id,
                round_idx=int(round_idx),
                tier=tier,
                event_tag="text_clear",
                progress_score=max(verdict.progress_score, 0.15),
                weight=round(w_val, 3),
                t_start_s=round(float(turns[cand_idxs[0]]["t_s"]), 2),
                t_end_s=round(float(turns[cand_idxs[min(len(cand_idxs), window_frames) - 1]]["t_s"]), 2),
                prior_thoughts=priors,
                lead_in_turns=lead,
                supervised_turns=sup,
                is_negative=False,
                reason="pure_pixel_verified_modal_advance_or_clear",
            )
        )

    neg_windows: list[TrainingWindow] = []
    for b_i, bw in enumerate(verdict.bad_windows[:3]):
        idxs = [
            k
            for k, tr in enumerate(turns)
            if bw.t_start_s <= float(tr["t_s"]) <= bw.t_end_s
            and not any(lo <= float(tr["t_s"]) <= hi for lo, hi in rescued_spans)
        ]
        if len(idxs) < min_supervised_turns:
            continue
        sub_idxs = idxs[: max(min_supervised_turns, min(12, window_frames))]
        t0 = float(turns[sub_idxs[0]]["t_s"])
        t1 = float(turns[sub_idxs[-1]]["t_s"])
        lead, _ = _lead_in(sub_idxs[0], exclude_bad=False)
        sup = [_turn_payload(turns[k], weight=1.0) for k in sub_idxs]
        neg_windows.append(
            TrainingWindow(
                win_id=f"{verdict.ep_id}_b{b_i}",
                ep_id=verdict.ep_id,
                round_idx=int(round_idx),
                tier=tier,
                event_tag="bad",
                progress_score=verdict.progress_score,
                weight=1.0,
                t_start_s=round(t0, 2),
                t_end_s=round(t1, 2),
                prior_thoughts=[],
                lead_in_turns=lead,
                supervised_turns=sup,
                is_negative=True,
                reason=bw.reason,
            )
        )

    return pos_windows, neg_windows


class FrontierReplayBank:
    """Stratified visual-frontier replay bank preserving earlier skills while oversampling new breakthroughs (H1/H6)."""

    def __init__(self, max_per_bucket: int = 24, max_neg: int = 24) -> None:
        self.max_per_bucket = max(4, int(max_per_bucket))
        self.max_neg = max(4, int(max_neg))
        self.buckets: dict[str, list[TrainingWindow]] = {}
        self.neg_windows: list[TrainingWindow] = []
        self.best_reference_ep: dict[str, Any] | None = None

    def _bucket_key(self, win: TrainingWindow) -> str:
        return f"t{win.tier}_{win.event_tag}"

    def add_windows(self, pos: Sequence[TrainingWindow], neg: Sequence[TrainingWindow] = ()) -> None:
        for w in pos:
            bkey = self._bucket_key(w)
            lst = self.buckets.setdefault(bkey, [])
            lst.append(w)
            lst.sort(key=lambda x: (x.progress_score * x.weight, x.round_idx), reverse=True)
            if len(lst) > self.max_per_bucket:
                del lst[self.max_per_bucket :]
        for nw in neg:
            self.neg_windows.append(nw)
        if len(self.neg_windows) > self.max_neg:
            self.neg_windows = self.neg_windows[-self.max_neg :]

    def maybe_update_reference(self, ep_meta: dict[str, Any], verdict: CoachEpisodeVerdict) -> bool:
        prev_score = float(self.best_reference_ep.get("progress_score", -1.0)) if self.best_reference_ep else -1.0
        if verdict.progress_score > prev_score + 0.01 or (verdict.beat_reference and verdict.progress_score >= prev_score):
            self.best_reference_ep = {
                "ep_id": ep_meta["ep_id"],
                "round_idx": ep_meta["round_idx"],
                "sheet_path": ep_meta["sheet_path"],
                "progress_score": verdict.progress_score,
                "milestone_reached": verdict.milestone_reached,
            }
            return True
        return False

    def total_positive(self) -> int:
        return sum(len(v) for v in self.buckets.values())

    def bucket_counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in sorted(self.buckets.items())}

    def sample_round_batch(
        self,
        round_idx: int,
        n_samples: int,
        *,
        new_frac: float = 0.60,
        rng: random.Random | None = None,
    ) -> list[TrainingWindow]:
        r = rng or random.Random(round_idx * 977 + 13)
        all_pos = [w for lst in self.buckets.values() for w in lst]
        if not all_pos:
            return []

        new_buckets: dict[str, list[TrainingWindow]] = {}
        old_buckets: dict[str, list[TrainingWindow]] = {}
        for bkey, lst in self.buckets.items():
            nw = [w for w in lst if w.round_idx == round_idx]
            ow = [w for w in lst if w.round_idx < round_idx]
            if nw:
                new_buckets[bkey] = nw
            if ow:
                old_buckets[bkey] = ow

        target_n = max(1, int(n_samples))
        if not old_buckets:
            n_new = target_n
            n_old = 0
        elif not new_buckets:
            n_new = 0
            n_old = target_n
        else:
            n_new = max(1, int(round(target_n * float(np.clip(new_frac, 0.1, 0.95)))))
            n_old = target_n - n_new

        def _sample_stratified(bmap: dict[str, list[TrainingWindow]], k: int) -> list[TrainingWindow]:
            if k <= 0 or not bmap:
                return []
            has_higher_tier = any(w.tier >= 1 for lst in bmap.values() for w in lst)
            keys = sorted(bmap.keys(), key=lambda bk: (0 if bk.endswith("_navigate") else 1, bk), reverse=True)
            b_weights: list[float] = []
            for bk in keys:
                pool = bmap[bk]
                max_p = max(w.progress_score for w in pool)
                is_nav = bk.endswith("_navigate")
                if has_higher_tier and bk == "t0_navigate":
                    bw = 0.25
                else:
                    bw = (1.0 + 1.5 * max_p) * (0.85 if is_nav else 1.75)
                b_weights.append(max(0.1, bw))
            w_tot = sum(b_weights)
            raw_q = [k * (w / w_tot) for w in b_weights]
            counts = [int(q) for q in raw_q]
            rem = k - sum(counts)
            if rem > 0:
                order = sorted(range(len(keys)), key=lambda i: raw_q[i] - counts[i], reverse=True)
                for idx in order[:rem]:
                    counts[idx] += 1
            out: list[TrainingWindow] = []
            for bk, cnt in zip(keys, counts):
                if cnt <= 0:
                    continue
                pool = bmap[bk]
                weights = [max(0.1, w.weight * (0.25 + w.progress_score)) for w in pool]
                out.extend(r.choices(pool, weights=weights, k=cnt))
            return out

        chosen = _sample_stratified(new_buckets, n_new) + _sample_stratified(old_buckets, n_old)
        r.shuffle(chosen)
        return chosen

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_per_bucket": self.max_per_bucket,
            "max_neg": self.max_neg,
            "best_reference_ep": self.best_reference_ep,
            "buckets": {k: [asdict(w) for w in v] for k, v in self.buckets.items()},
            "neg_windows": [asdict(w) for w in self.neg_windows],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> FrontierReplayBank:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        bank = cls(max_per_bucket=int(data.get("max_per_bucket", 24)), max_neg=int(data.get("max_neg", 24)))
        bank.best_reference_ep = data.get("best_reference_ep")
        for bk, items in data.get("buckets", {}).items():
            bank.buckets[bk] = [TrainingWindow(**it) for it in items]
        bank.neg_windows = [TrainingWindow(**it) for it in data.get("neg_windows", [])]
        return bank


def parse_sash_mtp_metrics(log_file: Path, start_line: int = 0) -> dict[str, Any]:
    """Parse exact MTP acceptance rate, action/reasoning acceptance, decode retries, and latency from SASH jsonl."""
    if not log_file.exists():
        return {"n_requests": 0}
    lines = log_file.read_text(encoding="utf-8").splitlines()
    sub = lines[max(0, int(start_line)) :]
    rates: list[float] = []
    act_prop = act_acc = reas_prop = reas_acc = 0
    retries = 0
    totals_ms: list[float] = []
    for ln in sub:
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        if rec.get("event") != "request":
            continue
        if rec.get("accept_rate") is not None:
            rates.append(float(rec["accept_rate"]))
        if rec.get("total_ms") is not None:
            totals_ms.append(float(rec["total_ms"]))
        dg = rec.get("decode_guard")
        if isinstance(dg, dict):
            retries += int(dg.get("retries", 0) or 0)
        mpm = rec.get("mtp_phase_metrics")
        if isinstance(mpm, dict):
            pc = mpm.get("phase_counts", {})
            if isinstance(pc, dict):
                ac = pc.get("action", {})
                rc = pc.get("reasoning", {})
                act_prop += int(ac.get("proposed", 0) or 0)
                act_acc += int(ac.get("accepted", 0) or 0)
                reas_prop += int(rc.get("proposed", 0) or 0)
                reas_acc += int(rc.get("accepted", 0) or 0)
    return {
        "n_requests": len(rates),
        "next_line": len(lines),
        "mtp_accept_mean": round(float(np.mean(rates)), 4) if rates else None,
        "mtp_accept_p50": round(float(np.median(rates)), 4) if rates else None,
        "mtp_accept_p10": round(float(np.percentile(rates, 10)), 4) if rates else None,
        "mtp_action_accept": round(act_acc / max(1, act_prop), 4) if act_prop > 0 else None,
        "mtp_reasoning_accept": round(reas_acc / max(1, reas_prop), 4) if reas_prop > 0 else None,
        "decode_retries_total": retries,
        "server_total_ms_p50": round(float(np.median(totals_ms)), 2) if totals_ms else None,
        "server_total_ms_p95": round(float(np.percentile(totals_ms, 95)), 2) if totals_ms else None,
    }


class SashServerManager:
    """Clean PID-scoped lifecycle manager for a local Lumine 2 SASH inference server."""

    def __init__(
        self,
        *,
        gpu_id: int,
        port: int,
        log_file: Path,
        model_path: Path | str,
        max_len: int = 65536,
        reasoning_rounds: int = 15,
        force_thinking_steps: int = 120,
        action_window_frames: int = 120,
        lumine_venv: Path = Path.home() / "venvs" / "lumine2",
    ) -> None:
        self.gpu_id = int(gpu_id)
        self.port = int(port)
        self.log_file = Path(log_file).resolve()
        self.model_path = str(model_path)
        self.max_len = int(max_len)
        self.reasoning_rounds = int(reasoning_rounds)
        self.force_thinking_steps = int(force_thinking_steps)
        self.action_window_frames = int(action_window_frames)
        self.lumine_venv = Path(lumine_venv)
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_f: Any = None
        self._log_cursor = 0

    def start(self, model_path: Path | str | None = None, *, timeout_s: float = 180.0) -> dict[str, Any]:
        self.stop()
        if model_path is not None:
            self.model_path = str(model_path)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._log_cursor = len(self.log_file.read_text(encoding="utf-8").splitlines()) if self.log_file.exists() else 0

        lumine_server_dir = REPO_ROOT / "extern" / "Lumine2" / "server"
        venv_py = self.lumine_venv / "bin" / "python"
        env = os.environ.copy()
        env.update(
            {
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "CUDA_VISIBLE_DEVICES": str(self.gpu_id),
                "ATTENTION_BACKEND": "portable",
                "MODEL_PATH": self.model_path,
                "MAX_LEN": str(self.max_len),
                "REASONING_HISTORY_ROUNDS": str(self.reasoning_rounds),
                "FORCE_THINKING_STEPS": str(self.force_thinking_steps),
                "ACTION_WINDOW_FRAMES": str(self.action_window_frames),
                "PYTHONPATH": str(lumine_server_dir),
            }
        )
        stdout_path = self.log_file.with_suffix(".stdout.log")
        self._stdout_f = stdout_path.open("a", encoding="utf-8")
        t0 = time.perf_counter()
        self._proc = subprocess.Popen(
            [
                str(venv_py),
                "-m",
                "sash.server",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--idle-reset-secs",
                "3600",
                "--log-file",
                str(self.log_file),
            ],
            cwd=str(lumine_server_dir),
            env=env,
            stdout=self._stdout_f,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = t0 + float(timeout_s)
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"sash.server(gpu={self.gpu_id}, port={self.port}) exited early rc={self._proc.returncode}; see {stdout_path}"
                )
            try:
                r = requests.get(f"{self.base_url}/health", timeout=2.0)
                if r.status_code == 200:
                    return {
                        "gpu_id": self.gpu_id,
                        "port": self.port,
                        "pid": self._proc.pid,
                        "model_path": self.model_path,
                        "ready_s": round(time.perf_counter() - t0, 2),
                        "health": r.json(),
                    }
            except Exception:
                pass
            time.sleep(0.2)
        self.stop()
        raise RuntimeError(f"Timed out waiting for sash.server(gpu={self.gpu_id}, port={self.port})")

    def consume_mtp_metrics(self) -> dict[str, Any]:
        m = parse_sash_mtp_metrics(self.log_file, start_line=self._log_cursor)
        self._log_cursor = int(m.get("next_line", self._log_cursor))
        return m

    def reload(self, new_model_path: Path | str, *, warmup_frame_rgb: np.ndarray | None = None, system_prompt: str = "") -> dict[str, Any]:
        info = self.start(new_model_path)
        smoke: dict[str, Any] = {}
        if warmup_frame_rgb is not None and system_prompt:
            cursor_before = len(self.log_file.read_text(encoding="utf-8").splitlines()) if self.log_file.exists() else 0
            pil = Image.fromarray(np.asarray(warmup_frame_rgb, dtype=np.uint8))
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            turn_ms: list[float] = []
            for obs_i in range(2):
                payload = {
                    "model": "Lumine2",
                    "messages": [
                        {"role": "system", "content": strip_lessons_block(system_prompt)},
                        {
                            "role": "user",
                            "observation_index": obs_i,
                            "content": [{"type": "image_url", "image_url": f"data:image/jpeg;base64,{b64}"}],
                        },
                    ],
                    "max_tokens": 128,
                    "stream": False,
                    "include_reasoning_context": True,
                }
                ts = time.perf_counter()
                resp = requests.post(f"{self.base_url}/v1/chat/completions", json=payload, timeout=30.0)
                resp.raise_for_status()
                turn_ms.append(round((time.perf_counter() - ts) * 1000.0, 2))
            requests.post(f"{self.base_url}/reset", timeout=10.0).raise_for_status()
            mtp = parse_sash_mtp_metrics(self.log_file, start_line=cursor_before)
            self._log_cursor = int(mtp.get("next_line", self._log_cursor))
            smoke = {
                "first_turn_ms": turn_ms[0],
                "second_turn_ms": turn_ms[1],
                "mtp_accept_mean": mtp.get("mtp_accept_mean"),
                "decode_retries_total": mtp.get("decode_retries_total", 0),
            }
        info["warmup_smoke"] = smoke
        return info

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
            self._proc = None
        if self._stdout_f is not None:
            try:
                self._stdout_f.close()
            except Exception:
                pass
            self._stdout_f = None

    def __enter__(self) -> SashServerManager:
        return self

    def __exit__(self, *_) -> None:
        self.stop()


class LumineLoRATrainerClient:
    """Persistent JSON-RPC client for the GPU-2 BF16 Qwen3.5-9B LoRA training worker (~/venvs/lumine2)."""

    def __init__(
        self,
        *,
        train_gpu: int = 2,
        log_file: Path,
        lumine_venv: Path = Path.home() / "venvs" / "lumine2",
        worker_script: Path = REPO_ROOT / "scripts" / "lumine2_lora_worker.py",
    ) -> None:
        self.train_gpu = int(train_gpu)
        self.log_file = Path(log_file).resolve()
        self.lumine_venv = Path(lumine_venv)
        self.worker_script = Path(worker_script)
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_f: Any = None

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._stderr_f = self.log_file.open("a", encoding="utf-8")
        env = os.environ.copy()
        env.update(
            {
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "CUDA_VISIBLE_DEVICES": str(self.train_gpu),
                "PYTHONUNBUFFERED": "1",
            }
        )
        self._proc = subprocess.Popen(
            [str(self.lumine_venv / "bin" / "python"), str(self.worker_script), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_f,
            text=True,
            bufsize=1,
            env=env,
        )

    def _call(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError(f"LoRA worker is not running; inspect {self.log_file}")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError(f"LoRA worker closed stdout unexpectedly (rc={self._proc.poll()}); inspect {self.log_file}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"LoRA worker error: {resp.get('error')}")
        return resp

    def init_model(
        self,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        lr: float = 5e-5,
        weight_decay: float = 0.01,
        include_mlp: bool = False,
        resume_lora: Path | str | None = None,
    ) -> dict[str, Any]:
        self.start()
        return self._call(
            {
                "cmd": "init",
                "rank": int(rank),
                "alpha": float(alpha),
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "include_mlp": bool(include_mlp),
                "resume_lora": str(resume_lora) if resume_lora else None,
            }
        )

    def train_round(
        self,
        clean_system_prompt: str,
        pos_windows: Sequence[TrainingWindow],
        *,
        neg_windows: Sequence[TrainingWindow] = (),
        steps: int = 20,
        grad_accum: int = 2,
        lr: float = 5e-5,
        kl_coef: float = 0.04,
        neg_coef: float = 0.0,
        npo_beta: float = 0.25,
        max_kl_stop: float = 1.5,
    ) -> dict[str, Any]:
        stripped = strip_lessons_block(clean_system_prompt)
        if "**Lessons from recent attempts**" in stripped:
            raise ValueError("Failed to strip Lessons block before LoRA training")
        return self._call(
            {
                "cmd": "train_round",
                "system_prompt": stripped,
                "samples": [w.to_worker_sample() for w in pos_windows],
                "neg_samples": [w.to_worker_sample() for w in neg_windows],
                "steps": int(steps),
                "grad_accum": int(grad_accum),
                "lr": float(lr),
                "kl_coef": float(kl_coef),
                "neg_coef": float(neg_coef),
                "npo_beta": float(npo_beta),
                "max_kl_stop": float(max_kl_stop),
            }
        )

    def export_checkpoint(
        self,
        tmpfs_dir: Path | str,
        *,
        save_lora_path: Path | str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._call(
            {
                "cmd": "export",
                "tmpfs_dir": str(tmpfs_dir),
                "save_lora_path": str(save_lora_path) if save_lora_path else None,
                "meta": meta or {},
            }
        )

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._call({"cmd": "shutdown"})
                    self._proc.wait(timeout=10)
            except Exception:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=5)
            self._proc = None
        if self._stderr_f is not None:
            try:
                self._stderr_f.close()
            except Exception:
                pass
            self._stderr_f = None

    def __enter__(self) -> LumineLoRATrainerClient:
        return self

    def __exit__(self, *_) -> None:
        self.close()
