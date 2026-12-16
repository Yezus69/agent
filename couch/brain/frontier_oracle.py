from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Sequence

from couch.brain.coach import extract_json

DEFAULT_CLAUDE_BIN = "/home/yezus/.local/bin/claude"
DEFAULT_CODEX_BIN = "/home/yezus/.local/bin/codex"


@dataclass
class OracleBudget:
    max_audit_calls: int = 30
    max_debrief_calls: int = 6
    audit_calls: int = 0
    debrief_calls: int = 0


class FrontierOracle:
    """Strictly-metered training-time frontier oracle (Claude CLI / Codex CLI / optional Gemini).

    Enforces H7:
      - Raises RuntimeError if called under test_mode=True.
      - NEVER performs per-tick motor steering (only active critic calibration + macro plateau debriefs).
      - Logs every call, provider, latency, and token/cost estimate to oracle_ledger.jsonl.
    """

    def __init__(
        self,
        work_dir: Path | str,
        *,
        provider: str = "claude",
        model: str = "sonnet",
        test_mode: bool = False,
        budget: OracleBudget | None = None,
        claude_bin: str = DEFAULT_CLAUDE_BIN,
        codex_bin: str = DEFAULT_CODEX_BIN,
        timeout_s: float = 120.0,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.provider = str(provider).lower()
        if self.provider not in ("claude", "codex", "gemini"):
            raise ValueError(f"unsupported provider: {provider}")
        self.model = str(model)
        self.test_mode = bool(test_mode)
        self.budget = budget or OracleBudget()
        self.claude_bin = str(claude_bin)
        self.codex_bin = str(codex_bin)
        self.timeout_s = float(timeout_s)
        self.ledger_path = self.work_dir / "oracle_ledger.jsonl"

    def _guard(self, kind: str) -> None:
        if self.test_mode:
            raise RuntimeError(f"FrontierOracle.{kind} is forbidden in test_mode (H7)")
        if kind == "audit" and self.budget.audit_calls >= self.budget.max_audit_calls:
            raise RuntimeError(f"FrontierOracle audit budget exhausted ({self.budget.max_audit_calls})")
        if kind == "debrief" and self.budget.debrief_calls >= self.budget.max_debrief_calls:
            raise RuntimeError(f"FrontierOracle debrief budget exhausted ({self.budget.max_debrief_calls})")

    def _invoke(self, prompt: str, image_paths: Sequence[Path], system: str) -> tuple[str, float, float]:
        t0 = time.perf_counter()
        abs_imgs = [str(Path(p).resolve()) for p in image_paths]
        if self.provider == "claude":
            full_prompt = (
                f"{system}\n\nInspect these image file(s) with the Read tool before answering:\n"
                + "\n".join(f"- {p}" for p in abs_imgs)
                + f"\n\n{prompt}"
            )
            cmd = [
                self.claude_bin,
                "-p",
                full_prompt,
                "--model",
                self.model,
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

        if self.provider == "codex":
            out_file = self.work_dir / f"codex_last_{int(time.time() * 1000)}.txt"
            cmd = [
                self.codex_bin,
                "exec",
                "--skip-git-repo-check",
                "--output-last-message",
                str(out_file),
            ]
            if self.model:
                cmd += ["-m", self.model]
            for img in abs_imgs:
                cmd += ["-i", img]
            cmd.append(f"{system}\n\n{prompt}")
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s, check=False)
            dt = time.perf_counter() - t0
            if proc.returncode != 0:
                raise RuntimeError(f"codex CLI failed ({proc.returncode}): {proc.stderr[:400]}")
            text = out_file.read_text(encoding="utf-8").strip() if out_file.exists() else proc.stdout.strip()
            return text, dt, 0.0

        raise RuntimeError(
            "Gemini provider requested, but no local gemini CLI/API key is configured in this shell. "
            "Use provider='claude' or 'codex', or wire GEMINI_API_KEY."
        )

    def _log(self, kind: str, dt_s: float, cost_usd: float, payload: dict[str, Any]) -> None:
        rec = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "kind": kind,
            "provider": self.provider,
            "model": self.model,
            "latency_s": round(dt_s, 3),
            "cost_usd": round(cost_usd, 6),
            "audit_calls": self.budget.audit_calls,
            "debrief_calls": self.budget.debrief_calls,
            "result": payload,
        }
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def audit_progress_pair(
        self,
        sheet_a: Path | str,
        sheet_b: Path | str,
        objective: str,
        brief: str,
    ) -> dict[str, Any]:
        """Anti-reward-hacking calibration: compare two chronological trajectory sheets."""
        self._guard("audit")
        system = (
            "You are a strict, skeptical embodied-AI progress auditor evaluating two chronological "
            "gameplay contact sheets (Sheet A vs Sheet B). Never be fooled by camera spinning, "
            "pause menus, standing still, or retreating from a goal. Reply with one raw JSON object only."
        )
        prompt = (
            f"Objective: {objective}\nManual summary:\n{brief[:1400]}\n\n"
            f"Sheet A is {Path(sheet_a).name}; Sheet B is {Path(sheet_b).name}.\n"
            "Return JSON with exact keys:\n"
            '{"winner": "A"|"B"|"tie", "progress_a": float 0..1, "progress_b": float 0..1, '
            '"success_a": 0|1, "success_b": 0|1, "reward_hack_a": bool, "reward_hack_b": bool, "reason": str}'
        )
        text, dt, cost = self._invoke(prompt, [Path(sheet_a), Path(sheet_b)], system)
        data = extract_json(text)
        out = {
            "winner": str(data.get("winner", "tie")).strip(),
            "progress_a": float(max(0.0, min(1.0, float(data.get("progress_a", 0.0))))),
            "progress_b": float(max(0.0, min(1.0, float(data.get("progress_b", 0.0))))),
            "success_a": int(bool(data.get("success_a", 0))),
            "success_b": int(bool(data.get("success_b", 0))),
            "reward_hack_a": bool(data.get("reward_hack_a", False)),
            "reward_hack_b": bool(data.get("reward_hack_b", False)),
            "reason": str(data.get("reason", ""))[:300],
        }
        self.budget.audit_calls += 1
        self._log("audit", dt, cost, out)
        return out

    def macro_debrief(
        self,
        failed_sheets: Sequence[Path | str],
        objective: str,
        brief: str,
        recent_lessons: Sequence[str] = (),
    ) -> dict[str, Any]:
        """High-ROI strategic debrief ONLY on multi-life exploration plateaus."""
        self._guard("debrief")
        system = (
            "You are a grandmaster embodied-AI strategist diagnosing why an autonomous player "
            "plateaued across recent lives. Propose one high-level physical/tactical hypothesis "
            "and one durable, visually verifiable subgoal (never raw coordinates or button scripts). "
            "Reply with one raw JSON object only."
        )
        lessons_txt = "\n".join(f"- {x}" for x in recent_lessons[-8:]) or "(none)"
        prompt = (
            f"Ultimate objective: {objective}\nManual brief:\n{brief[:1800]}\n"
            f"Recent local lessons:\n{lessons_txt}\n\n"
            "Inspect the provided contact sheet(s) and return JSON with exact keys:\n"
            '{"cause": str, "hypothesis": str, "next_subgoal": str, "visual_criteria": str}'
        )
        imgs = [Path(p) for p in failed_sheets[:3]]
        text, dt, cost = self._invoke(prompt, imgs, system)
        data = extract_json(text)
        out = {
            "cause": str(data.get("cause", ""))[:240],
            "hypothesis": str(data.get("hypothesis", ""))[:240],
            "next_subgoal": str(data.get("next_subgoal", ""))[:180],
            "visual_criteria": str(data.get("visual_criteria", ""))[:240],
        }
        self.budget.debrief_calls += 1
        self._log("debrief", dt, cost, out)
        return out

    def diagnose_frontier_clip(
        self,
        frontier_sheet: Path | str,
        objective: str,
        brief: str,
        *,
        prior_failures: Sequence[str] = (),
        hud_summary: str = "",
    ) -> dict[str, Any]:
        """Timescale-1 crisp ~13s frontier failure-clip diagnosis (H7 strict: training only)."""
        self._guard("debrief")
        system = (
            "You are a world-class embodied-AI spatial strategist analyzing a crisp 12-frame (~13 second) "
            "chronological clip from the furthest frontier an autonomous player reached before failing or stalling. "
            "Identify the exact spatial/physical cause in these frames and propose ONE concrete, DIFFERENT tactical "
            "approach for the next attempt — grounded strictly in the visible geometry and game manual. "
            "Never suggest button scripts or coordinates. Output one raw JSON object only."
        )
        prior_txt = "\n".join(f"- {f}" for f in prior_failures[-5:]) or "(none yet)"
        prompt = (
            f"Objective: {objective}\nManual brief:\n{brief[:1400]}\n"
            f"HUD summary: {hud_summary or 'none'}\n"
            f"Approaches that ALREADY FAILED at this exact visual frontier (DO NOT repeat these):\n{prior_txt}\n\n"
            "Inspect the 12 chronological frames (#1 -> #12) and return JSON with exact keys:\n"
            '{"scene_summary": str (<=10 words describing this landmark), '
            '"what_failed": str (<=25 words concrete cause in this clip), '
            '"next_tactic": str (<=30 words concrete different spatial tactic to try next life), '
            '"subgoals": [str, ...] (2 to 3 short sequential 4-8 word visual-motor subgoals)}'
        )
        text, dt, cost = self._invoke(prompt, [Path(frontier_sheet)], system)
        data = extract_json(text)
        subs = data.get("subgoals", [])
        if not isinstance(subs, list):
            subs = []
        out = {
            "scene_summary": str(data.get("scene_summary", ""))[:120],
            "what_failed": str(data.get("what_failed", ""))[:200],
            "next_tactic": str(data.get("next_tactic", ""))[:240],
            "subgoals": [str(s).strip()[:100] for s in subs if str(s).strip()][:4],
        }
        self.budget.debrief_calls += 1
        self._log("frontier_clip", dt, cost, out)
        return out
