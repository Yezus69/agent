from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_CLAUDE_BIN = "/home/yezus/.local/bin/claude"
VALID_MODELS = ("sonnet", "haiku")
VALID_KINDS = ("servo", "judge", "calibrate", "diagnose", "milestone")
REPO_ROOT = Path(__file__).resolve().parents[2]

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

_SERVO_SYSTEM = (
    "You are a visual-motor controller operating an embodied agent in a 3D environment "
    "from raw RGB frames and a manual-style brief. Always inspect every referenced image "
    "with the Read tool before acting. Ground actuator effects strictly from the motor-effect "
    "sheet (if given) and observed pixel changes after your previous actions; never assume "
    "sign conventions without visual confirmation. If the previous action failed to move as "
    "intended, adjust direction, magnitude, buttons, or duration immediately. "
    "Reply ONLY with one valid raw JSON object matching the requested schema."
)

_JUDGE_SYSTEM = (
    "You are a strict, skeptical visual evaluator judging an episode purely from its "
    "chronological contact sheet (#1 is start, highest number is end) and the manual-style brief. "
    "Always inspect the referenced image with the Read tool first. Distinguish genuine goal "
    "completion from approaching, stalling, oscillating, or moving AWAY from the goal. "
    "Respect chronological order strictly: starting near a goal and retreating from it is "
    "regression (success=0, low progress), not success. Require clear visual confirmation in "
    "the frames before reporting success=1. "
    "Reply ONLY with one valid raw JSON object matching the requested schema."
)

_CALIBRATE_SYSTEM = (
    "You inspect a motor-effect calibration sheet showing BEFORE | AFTER | DIFF panels for "
    "self-supervised actuator probes. Always use the Read tool first. Describe each actuator's "
    "purely visual screen-space effect concisely and factually. "
    "Reply ONLY with one valid raw JSON object matching the requested schema."
)

_DIAGNOSE_SYSTEM = (
    "You are a physical failure analyst reviewing contact sheets of failed training attempts "
    "in a 3D environment against a manual-style brief. Always inspect every referenced image "
    "with the Read tool first. Identify the primary visible physical cause of failure and give "
    "one concise, actionable strategy adjustment for the next attempt. "
    "Reply ONLY with one valid raw JSON object matching the requested schema."
)

_MILESTONE_SYSTEM = (
    "You are a curriculum planner proposing the single next visually verifiable milestone "
    "for an embodied agent operating from raw RGB frames and a manual-style brief. "
    "Always inspect every referenced frontier contact sheet with the Read tool first. "
    "Compare what the agent currently sees and reaches at its frontier against the ultimate "
    "objective in the brief and any already-completed milestones. "
    "If the ultimate objective is directly achievable from the current frontier within one "
    "short episode (~15-35 seconds), set is_final_goal=true; otherwise propose the single "
    "next concrete, binary sub-milestone reachable within one short episode (is_final_goal=false). "
    "Write strict visual success_criteria verifiable solely from a chronological contact sheet, "
    "distinguishing genuine completion from partial approaches, stalls, or near-misses. "
    "Reply ONLY with one valid raw JSON object matching the requested schema."
)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(10, int(size))
    font = _FONT_CACHE.get(size)
    if font is not None:
        return font
    for path in _FONT_CANDIDATES:
        if Path(path).is_file():
            font = ImageFont.truetype(path, size=size)
            _FONT_CACHE[size] = font
            return font
    font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def _to_rgb_uint8(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB frame, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr)) <= 1.0 and float(np.nanmin(arr)) >= 0.0:
        arr = arr * 255.0
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_w: int) -> str:
    if draw.textlength(text, font=font) <= max_w:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid] + "...", font=font) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return (text[:lo] + "...") if lo > 0 else text[:1]


def _render_panel(
    frame: np.ndarray,
    label: str,
    width: int,
    height: int,
    banner_h: int,
    font: Any,
    highlight: bool = False,
) -> Image.Image:
    rgb = _to_rgb_uint8(frame)
    img = Image.fromarray(rgb, mode="RGB")
    if img.size != (width, height):
        img = img.resize((width, height), Image.Resampling.BILINEAR)
    panel = Image.new("RGB", (width, height + banner_h), (0, 0, 0))
    panel.paste(img, (0, banner_h))
    draw = ImageDraw.Draw(panel)
    draw.rectangle([0, 0, width - 1, banner_h - 1], fill=(12, 12, 12))
    txt = _fit_text(draw, label, font, max(16, width - 10))
    color = (255, 224, 64) if highlight else (255, 255, 255)
    bbox = draw.textbbox((0, 0), txt, font=font)
    ty = max(1, (banner_h - (bbox[3] - bbox[1])) // 2 - bbox[1])
    draw.text((5, ty), txt, fill=color, font=font)
    if highlight:
        draw.rectangle([0, 0, width - 1, height + banner_h - 1], outline=(255, 224, 64), width=2)
    return panel


def make_contact_sheet(
    frames: Sequence[np.ndarray],
    labels: Sequence[str],
    out_path: Path | str,
    cols: int = 4,
    scale: float = 1,
) -> Path:
    if len(frames) == 0:
        raise ValueError("frames must be non-empty")
    if len(labels) != len(frames):
        raise ValueError(f"labels length ({len(labels)}) must match frames ({len(frames)})")
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")

    first = _to_rgb_uint8(frames[0])
    h, w = first.shape[:2]
    pw = max(16, int(round(w * scale)))
    ph = max(16, int(round(h * scale)))
    banner_h = max(20, int(round(24 * max(scale, 0.75))))
    font = _load_font(int(round(13 * max(scale, 0.8))))
    gap = 4

    ncols = max(1, min(int(cols), len(frames)))
    nrows = math.ceil(len(frames) / ncols)
    cell_w, cell_h = pw, ph + banner_h
    canvas_w = ncols * cell_w + (ncols + 1) * gap
    canvas_h = nrows * cell_h + (nrows + 1) * gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), (28, 28, 28))

    for idx, (frame, label) in enumerate(zip(frames, labels)):
        r, c = divmod(idx, ncols)
        highlight = "CURRENT" in label.upper()
        panel = _render_panel(frame, label, pw, ph, banner_h, font, highlight=highlight)
        canvas.paste(panel, (gap + c * (cell_w + gap), gap + r * (cell_h + gap)))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def _diff_highlight(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, float, float]:
    b = _to_rgb_uint8(before).astype(np.float32)
    a = _to_rgb_uint8(after).astype(np.float32)
    if b.shape != a.shape:
        raise ValueError(f"before shape {b.shape} != after shape {a.shape}")
    delta = np.abs(a - b).mean(axis=-1)
    mad = float(delta.mean())
    pct = float((delta > 12.0).mean() * 100.0)

    gray = a.mean(axis=-1, keepdims=True) * 0.35
    base = np.repeat(gray, 3, axis=-1)
    alpha = np.clip((delta - 8.0) / 48.0, 0.0, 1.0)[..., None]
    heat = np.zeros_like(base)
    heat[..., 0] = 255.0
    heat[..., 1] = np.clip(delta * 3.0, 40.0, 235.0)
    heat[..., 2] = 16.0
    blended = base * (1.0 - alpha) + heat * alpha
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8), mad, pct


def build_motor_effect_sheet(
    probe_pairs: Sequence[tuple[str, np.ndarray, np.ndarray]],
    out_path: Path | str,
) -> Path:
    if not probe_pairs:
        raise ValueError("probe_pairs must be non-empty")

    first_b = _to_rgb_uint8(probe_pairs[0][1])
    h, w = first_b.shape[:2]
    n = len(probe_pairs)
    triple_cols = 1 if n <= 5 else 2
    scale = 1.0 if triple_cols == 1 else (0.75 if n <= 12 else 0.625)

    pw = max(32, int(round(w * scale)))
    ph = max(24, int(round(h * scale)))
    banner_h = max(20, int(round(24 * max(scale, 0.8))))
    font = _load_font(int(round(12 * max(scale, 0.85))))
    gap = 3
    group_gap = 12

    cell_h = ph + banner_h
    triple_w = 3 * pw + 2 * gap
    nrows = math.ceil(n / triple_cols)
    canvas_w = triple_cols * triple_w + (triple_cols - 1) * group_gap + 2 * gap
    canvas_h = nrows * cell_h + (nrows + 1) * gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 24))

    for idx, (label, before, after) in enumerate(probe_pairs):
        diff_img, mad, pct = _diff_highlight(before, after)
        r = idx // triple_cols
        gc = idx % triple_cols
        x0 = gap + gc * (triple_w + group_gap)
        y0 = gap + r * (cell_h + gap)
        panels = (
            (before, f"{label} | BEFORE"),
            (after, f"{label} | AFTER"),
            (diff_img, f"{label} | DIFF ({mad:.1f}, {pct:.0f}%)"),
        )
        for j, (frm, title) in enumerate(panels):
            panel = _render_panel(frm, title, pw, ph, banner_h, font)
            canvas.paste(panel, (x0 + j * (pw + gap), y0))

    if triple_cols == 2:
        draw = ImageDraw.Draw(canvas)
        sx = gap + triple_w + group_gap // 2
        draw.line([(sx, 0), (sx, canvas_h - 1)], fill=(96, 96, 96), width=2)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def extract_json(text: str) -> dict[str, Any]:
    s = text.strip()
    if not s:
        raise ValueError("empty response text")
    for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", s, flags=re.IGNORECASE):
        candidate = match.group(1).strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = s.find("{", idx)
        if start == -1:
            break
        try:
            obj, _ = decoder.raw_decode(s, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = start + 1
    raise ValueError(f"no valid JSON object found in response: {s[:200]!r}")


def sample_episode_indices(n: int, num_frames: int = 8) -> list[int]:
    if n <= 0:
        raise ValueError("episode must contain at least one frame")
    k = max(1, int(num_frames))
    if n <= k:
        return list(range(n))
    if k == 1:
        return [n - 1]
    if k == 2:
        return [0, n - 1]
    prefix_k = k - 2
    prefix = [int(round(v)) for v in np.linspace(0, n - 2, prefix_k + 1)[:-1]]
    return prefix + [n - 2, n - 1]


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _to_btn(val: Any) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return 1 if (math.isfinite(val) and val >= 0.5) else 0
    if isinstance(val, str):
        return 1 if val.strip().lower() in ("1", "true", "yes", "on") else 0
    return 0


def _to_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no", ""):
            return False
    return default


def sanitize_directive(raw: dict[str, Any], cont_dim: int, btn_dim: int) -> dict[str, Any]:
    raw_cont = raw.get("cont", [])
    if isinstance(raw_cont, (int, float)):
        raw_cont = [raw_cont]
    elif not isinstance(raw_cont, (list, tuple)):
        raw_cont = []
    cont = [max(-1.0, min(1.0, _to_float(v, 0.0))) for v in raw_cont[:cont_dim]]
    if len(cont) < cont_dim:
        cont.extend([0.0] * (cont_dim - len(cont)))

    raw_btn = raw.get("btn", [])
    if isinstance(raw_btn, (int, float, bool)):
        raw_btn = [raw_btn]
    elif not isinstance(raw_btn, (list, tuple)):
        raw_btn = []
    btn = [_to_btn(v) for v in raw_btn[:btn_dim]]
    if len(btn) < btn_dim:
        btn.extend([0] * (btn_dim - len(btn)))

    ticks_f = _to_float(raw.get("ticks", 4), 4.0)
    ticks = max(1, min(12, int(round(ticks_f))))

    return {
        "obs": str(raw.get("obs", "")).strip(),
        "plan": str(raw.get("plan", "")).strip(),
        "cont": cont,
        "btn": btn,
        "ticks": ticks,
        "done_claim": _to_bool(raw.get("done_claim", False), False),
    }


def sanitize_judgment(raw: dict[str, Any], num_panels: int) -> dict[str, Any]:
    success = _to_btn(raw.get("success", 0))
    sf_raw = raw.get("success_frame")
    success_frame: int | None = None
    if success == 1 and sf_raw is not None:
        try:
            sf_i = int(round(float(sf_raw)))
            success_frame = max(1, min(num_panels, sf_i))
        except (TypeError, ValueError):
            success_frame = None
    progress = max(0.0, min(1.0, _to_float(raw.get("progress", float(success)), float(success))))
    return {
        "success": success,
        "success_frame": success_frame,
        "progress": progress,
        "milestone": str(raw.get("milestone", "")).strip(),
        "reason": str(raw.get("reason", "")).strip(),
    }


def sanitize_milestone(raw: dict[str, Any], fallback_brief: str = "") -> dict[str, Any]:
    is_final_goal = _to_bool(raw.get("is_final_goal", False), False)
    raw_name = "" if raw.get("name") is None else str(raw.get("name"))
    name = re.sub(r"[^a-z0-9]+", "_", raw_name.strip().lower()).strip("_")[:64].strip("_")
    if not name:
        name = "final_goal" if is_final_goal else "milestone"

    raw_obj = "" if raw.get("objective") is None else str(raw.get("objective"))
    objective = raw_obj.strip() or fallback_brief.strip() or "Achieve the objective described in the brief."

    raw_sc = "" if raw.get("success_criteria") is None else str(raw.get("success_criteria"))
    success_criteria = raw_sc.strip() or (
        f"Clear chronological visual confirmation that this objective is completed: {objective}"
    )

    raw_reason = "" if raw.get("reason") is None else str(raw.get("reason"))
    reason = raw_reason.strip()

    return {
        "name": name,
        "objective": objective,
        "success_criteria": success_criteria,
        "is_final_goal": is_final_goal,
        "reason": reason,
    }


def format_milestone_brief(base_brief: str, milestone: dict[str, Any]) -> str:
    m = sanitize_milestone(milestone, fallback_brief=base_brief)
    header = "FINAL GOAL" if m["is_final_goal"] else "ACTIVE MILESTONE"
    parts = [
        f"{header} ({m['name']}):\n{m['objective']}",
        f"SUCCESS CRITERIA:\n{m['success_criteria']}",
    ]
    manual = base_brief.strip()
    if manual:
        parts.append(f"MANUAL CONTEXT (controls, rules, and ultimate goal):\n{manual}")
    return "\n\n".join(parts)


def _slug(val: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(val)).strip("_") or "0"


class FrontierCoach:
    def __init__(
        self,
        work_dir: Path | str,
        model: str = "sonnet",
        judge_model: str | None = None,
        domain: str = "unknown",
        claude_bin: str = DEFAULT_CLAUDE_BIN,
        timeout_s: float = 90.0,
        max_retries: int = 1,
        effort: str | None = "low",
        repo_root: Path | str | None = None,
    ) -> None:
        if model not in VALID_MODELS:
            raise ValueError(f"model must be one of {VALID_MODELS}, got {model!r}")
        resolved_judge = judge_model or model
        if resolved_judge not in VALID_MODELS:
            raise ValueError(f"judge_model must be one of {VALID_MODELS}, got {resolved_judge!r}")

        self.work_dir = Path(work_dir).resolve()
        self.io_dir = self.work_dir / "coach_io"
        self.io_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.work_dir / "coach_calls.jsonl"

        self.model = model
        self.judge_model = resolved_judge
        self.domain = domain
        self.claude_bin = claude_bin
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.effort = str(effort) if effort else None
        self.repo_root = Path(repo_root).resolve() if repo_root else REPO_ROOT

        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []
        self._session_cost: dict[str, float] = {}
        self._seq = 0

    def _next_seq(self) -> int:
        with self._lock:
            self._seq += 1
            return self._seq

    def _run_cli(
        self,
        *,
        prompt: str,
        system_prompt: str,
        kind: str,
        model: str,
        stateless: bool,
        session_id: str | None,
        domain: str,
        episode_id: int | str,
        step_id: int,
    ) -> tuple[str, str, dict[str, Any]]:
        if model not in VALID_MODELS:
            raise ValueError(f"model must be one of {VALID_MODELS}, got {model!r}")
        if kind not in VALID_KINDS:
            raise ValueError(f"kind must be one of {VALID_KINDS}, got {kind!r}")

        cmd = [
            self.claude_bin,
            "-p",
            "--model", model,
            "--tools", "Read",
            "--allowedTools", "Read",
            "--disable-slash-commands",
            "--strict-mcp-config",
            "--system-prompt", system_prompt,
            "--output-format", "json",
        ]
        if self.effort:
            cmd.extend(["--effort", self.effort])
        if session_id:
            cmd.extend(["--resume", session_id])
        elif stateless:
            cmd.append("--no-session-persistence")
        cmd.append(prompt)

        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=str(self.repo_root),
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        latency_s = time.perf_counter() - t0

        envelope: dict[str, Any] = {}
        if proc.stdout.strip():
            try:
                envelope = json.loads(proc.stdout)
            except json.JSONDecodeError:
                try:
                    envelope = extract_json(proc.stdout)
                except ValueError:
                    envelope = {}

        returned_sid = str(envelope.get("session_id") or session_id or "")
        raw_cost = _to_float(envelope.get("total_cost_usd"), 0.0)
        usage = envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {}
        input_tokens = int(usage.get("input_tokens") or 0)
        cache_read = int(usage.get("cache_read_input_tokens") or 0)
        cache_create = int(usage.get("cache_creation_input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)

        with self._lock:
            if session_id and returned_sid and returned_sid in self._session_cost:
                prev_cum = self._session_cost[returned_sid]
                cost_usd = (raw_cost - prev_cum) if raw_cost >= prev_cum else raw_cost
                self._session_cost[returned_sid] = max(prev_cum, raw_cost)
            else:
                cost_usd = raw_cost
                if returned_sid and not stateless:
                    self._session_cost[returned_sid] = raw_cost

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "kind": kind,
            "model": model,
            "latency_s": round(latency_s, 4),
            "cost_usd": round(cost_usd, 8),
            "input_tokens": input_tokens,
            "cache_read": cache_read,
            "cache_create": cache_create,
            "output_tokens": output_tokens,
            "domain": domain,
            "episode_id": episode_id,
            "step_id": step_id,
            "session_id": returned_sid,
            "resumed": bool(session_id),
            "ok": True,
            "summary": "",
        }

        denials = envelope.get("permission_denials") or []
        if proc.returncode != 0 or envelope.get("is_error") or denials:
            err = (
                f"permission_denials={denials}"
                if denials
                else (str(envelope.get("result") or "") or proc.stderr.strip() or proc.stdout.strip())[:300]
            )
            record["ok"] = False
            record["summary"] = f"cli_error: {err[:160]}"
            self._append_record(record)
            raise RuntimeError(f"claude CLI failed (rc={proc.returncode}): {err}")

        return str(envelope.get("result") or ""), returned_sid, record

    def _append_record(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._records.append(record)
            with self.ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=True) + "\n")

    def _call_json(
        self,
        *,
        prompt: str,
        system_prompt: str,
        kind: str,
        model: str,
        stateless: bool,
        session_id: str | None,
        domain: str,
        episode_id: int | str,
        step_id: int,
        summary_fn: Any,
    ) -> tuple[dict[str, Any], str]:
        cur_prompt = prompt
        cur_sid = session_id
        last_err: Exception | None = None

        for attempt in range(self.max_retries + 1):
            text, returned_sid, record = self._run_cli(
                prompt=cur_prompt,
                system_prompt=system_prompt,
                kind=kind,
                model=model,
                stateless=stateless,
                session_id=cur_sid,
                domain=domain,
                episode_id=episode_id,
                step_id=step_id,
            )
            try:
                parsed = extract_json(text)
                record["summary"] = str(summary_fn(parsed))[:200]
                self._append_record(record)
                return parsed, returned_sid
            except ValueError as exc:
                last_err = exc
                record["ok"] = False
                record["summary"] = f"malformed_json_attempt_{attempt + 1}"
                self._append_record(record)
                if attempt < self.max_retries:
                    if not stateless and returned_sid:
                        cur_sid = returned_sid
                        cur_prompt = (
                            "Your previous reply was not valid JSON. Reply ONLY with one "
                            "valid raw JSON object matching the exact requested schema."
                        )
                    else:
                        cur_prompt = (
                            prompt
                            + "\nIMPORTANT: Reply ONLY with one valid raw JSON object matching the schema. "
                            "No prose or extra text."
                        )

        raise ValueError(f"Coach failed to return valid JSON after {self.max_retries + 1} attempts: {last_err}")

    def stats(self) -> dict[str, Any]:
        with self._lock:
            recs = list(self._records)
        total_calls = len(recs)
        total_usd = round(sum(r["cost_usd"] for r in recs), 8)
        calls_by_kind: dict[str, int] = {}
        usd_by_kind: dict[str, float] = {}
        for r in recs:
            k = r["kind"]
            calls_by_kind[k] = calls_by_kind.get(k, 0) + 1
            usd_by_kind[k] = round(usd_by_kind.get(k, 0.0) + r["cost_usd"], 8)
        mean_latency = round(sum(r["latency_s"] for r in recs) / total_calls, 4) if total_calls else 0.0
        return {
            "total_calls": total_calls,
            "total_usd": total_usd,
            "calls_by_kind": calls_by_kind,
            "usd_by_kind": usd_by_kind,
            "mean_latency_s": mean_latency,
            "input_tokens": sum(r["input_tokens"] for r in recs),
            "cache_read": sum(r["cache_read"] for r in recs),
            "cache_create": sum(r["cache_create"] for r in recs),
            "output_tokens": sum(r["output_tokens"] for r in recs),
        }

    def calibrate_motor(
        self,
        motor_sheet_path: Path | str,
        action_labels: Sequence[str],
        brief: str = "",
        *,
        episode_id: int | str = 0,
        domain: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        sheet = Path(motor_sheet_path).resolve()
        if not sheet.is_file():
            raise FileNotFoundError(f"motor sheet not found: {sheet}")
        labels_txt = ", ".join(action_labels)
        prompt = (
            f"Inspect the motor-effect calibration sheet using Read: {sheet}\n"
            f"Actuator labels: [{labels_txt}].\n"
            + (f"Brief:\n{brief.strip()}\n" if brief.strip() else "")
            + 'Reply ONLY with JSON: {"actuators": {"<label>": "concise visual effect"}, "notes": "short summary"}.'
        )
        parsed, _ = self._call_json(
            prompt=prompt,
            system_prompt=_CALIBRATE_SYSTEM,
            kind="calibrate",
            model=model or self.model,
            stateless=True,
            session_id=None,
            domain=domain or self.domain,
            episode_id=episode_id,
            step_id=0,
            summary_fn=lambda d: d.get("notes", f"{len(d.get('actuators', {}))} actuators"),
        )
        actuators = parsed.get("actuators")
        return {
            "actuators": {str(k): str(v) for k, v in actuators.items()} if isinstance(actuators, dict) else {},
            "notes": str(parsed.get("notes", "")).strip(),
        }

    def plan_step(
        self,
        frames_recent: Sequence[np.ndarray],
        prev_action_str: str,
        brief: str,
        cont_dim: int,
        btn_dim: int,
        action_labels: Sequence[str],
        motor_sheet_path: Path | str | None = None,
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
        if len(frames_recent) == 0:
            raise ValueError("frames_recent must be non-empty")

        t_s = tick / max(hz, 1e-6)
        n = len(frames_recent)
        if n == 1:
            sel = [frames_recent[0]]
            labels = [f"CURRENT (t={t_s:.1f}s)"]
            cols = 1
        elif n == 2:
            sel = [frames_recent[0], frames_recent[1]]
            labels = ["#1 PREV", f"#2 CURRENT (t={t_s:.1f}s)"]
            cols = 2
        elif n == 3:
            sel = [frames_recent[0], frames_recent[1], frames_recent[2]]
            labels = ["#1", "#2", f"#3 CURRENT (t={t_s:.1f}s)"]
            cols = 3
        else:
            idxs = [0, n // 3, (2 * n) // 3, n - 1]
            sel = [frames_recent[i] for i in idxs]
            labels = ["#1", "#2", "#3", f"#4 CURRENT (t={t_s:.1f}s)"]
            cols = 2

        sheet_path = self.io_dir / f"servo_ep{_slug(episode_id)}_s{step_idx:03d}_t{tick:04d}.png"
        make_contact_sheet(sel, labels, sheet_path, cols=cols, scale=1)

        cont_labels = list(action_labels[:cont_dim])
        btn_labels = list(action_labels[cont_dim : cont_dim + btn_dim])
        schema_str = (
            '{"obs": "short visual state", "plan": "immediate next physical intent", '
            f'"cont": [<{cont_dim} floats in -1..1>], "btn": [<{btn_dim} ints 0 or 1>], '
            '"ticks": <int 1..10>, "done_claim": <bool>}'
        )

        is_first = step_idx == 0 or not session_id
        if is_first:
            parts = [
                f"Brief:\n{brief.strip()}",
                f"Controller schema: cont_dim={cont_dim} {cont_labels}; btn_dim={btn_dim} {btn_labels}.",
            ]
            if motor_sheet_path is not None:
                mpath = Path(motor_sheet_path).resolve()
                if not mpath.is_file():
                    raise FileNotFoundError(f"motor_sheet_path not found: {mpath}")
                parts.append(
                    f"First inspect the motor-effect calibration sheet with Read: {mpath} "
                    "(each row shows BEFORE | AFTER | DIFF for one actuator probe)."
                )
            if strategy_note.strip():
                parts.append(f"Strategy note from prior attempts:\n{strategy_note.strip()}")
            parts.append(
                f"Inspect the recent observation strip with Read: {sheet_path}\n"
                f"Step {step_idx} | tick {tick}/{max_ticks} | previous action: {prev_action_str}.\n"
                f"Reply ONLY with JSON: {schema_str}"
            )
            prompt = "\n\n".join(parts)
            use_sid = None
        else:
            extra = f" Strategy note: {strategy_note.strip()}." if strategy_note.strip() else ""
            prompt = (
                f"Step {step_idx} | tick {tick}/{max_ticks} | previous action: {prev_action_str}.{extra}\n"
                f"Inspect the new observation strip with Read: {sheet_path}\n"
                f"Verify how the scene responded to your last action and issue the next command.\n"
                f"Reply ONLY with JSON: {schema_str}"
            )
            use_sid = session_id

        parsed, returned_sid = self._call_json(
            prompt=prompt,
            system_prompt=_SERVO_SYSTEM,
            kind="servo",
            model=model or self.model,
            stateless=False,
            session_id=use_sid,
            domain=domain or self.domain,
            episode_id=episode_id,
            step_id=step_idx,
            summary_fn=lambda d: f"{d.get('plan', '')} cont={d.get('cont')} btn={d.get('btn')} ticks={d.get('ticks')}",
        )
        directive = sanitize_directive(parsed, cont_dim=cont_dim, btn_dim=btn_dim)
        return directive, returned_sid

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
        if len(frames) == 0:
            raise ValueError("frames must be non-empty")
        idxs = sample_episode_indices(len(frames), num_frames=num_frames)
        sel = [frames[i] for i in idxs]
        labels = [
            f"#{j + 1} tick={ticks[i]}" if i < len(ticks) else f"#{j + 1} idx={i}"
            for j, i in enumerate(idxs)
        ]

        sheet_path = self.io_dir / f"judge_ep{_slug(episode_id)}_{self._next_seq():04d}.png"
        make_contact_sheet(sel, labels, sheet_path, cols=min(4, len(sel)), scale=1)

        criteria_block = ""
        if success_criteria.strip():
            criteria_block = (
                "STRICT BINARY SUCCESS CRITERIA (require clear visual confirmation of every condition; "
                "near-misses, edge slips, or partial approaches are success=0):\n"
                f"{success_criteria.strip()}\n\n"
            )
        prompt = (
            f"Brief:\n{brief.strip()}\n\n"
            f"{criteria_block}"
            f"Inspect this chronological episode contact sheet (#1 is start, #{len(sel)} is end) "
            f"using Read: {sheet_path}\n"
            "Evaluate purely from visible pixel evidence whether the "
            + ("strict success criteria above were" if criteria_block else "goal in the brief was")
            + " achieved.\n"
            'Reply ONLY with JSON: {"success": 0|1, "success_frame": <int 1..'
            f"{len(sel)} or null>, "
            '"progress": <float 0.0..1.0>, "milestone": "short label", '
            '"reason": "short factual visual evidence"}.'
        )
        parsed, _ = self._call_json(
            prompt=prompt,
            system_prompt=_JUDGE_SYSTEM,
            kind="judge",
            model=model or self.judge_model,
            stateless=True,
            session_id=None,
            domain=domain or self.domain,
            episode_id=episode_id,
            step_id=len(frames) - 1,
            summary_fn=lambda d: f"success={d.get('success')} progress={d.get('progress')} milestone={d.get('milestone', '')}",
        )
        return sanitize_judgment(parsed, num_panels=len(sel))

    def reversal_sanity_check(
        self,
        forward_frames: Sequence[np.ndarray],
        brief: str,
        ticks: Sequence[int] | None = None,
        num_frames: int = 8,
        success_criteria: str = "",
        *,
        episode_id: int | str = 0,
        domain: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        if len(forward_frames) < 2:
            raise ValueError("forward_frames must contain at least 2 frames")
        fwd_ticks = list(ticks) if ticks is not None else list(range(len(forward_frames)))
        rev_frames = list(reversed(forward_frames))
        rev_ticks = sorted(fwd_ticks) if len(fwd_ticks) == len(rev_frames) else list(range(len(rev_frames)))

        fwd = self.judge_episode(
            forward_frames,
            fwd_ticks,
            brief,
            num_frames=num_frames,
            success_criteria=success_criteria,
            episode_id=f"{episode_id}_fwd",
            domain=domain,
            model=model,
        )
        rev = self.judge_episode(
            rev_frames,
            rev_ticks,
            brief,
            num_frames=num_frames,
            success_criteria=success_criteria,
            episode_id=f"{episode_id}_rev",
            domain=domain,
            model=model,
        )

        issues: list[str] = []
        if fwd["success"] == 1 and rev["success"] == 1:
            issues.append("both_forward_and_reversed_marked_success")
        if rev["success"] == 1:
            issues.append("reversed_clip_marked_success")
        margin = fwd["progress"] - rev["progress"]
        if fwd["success"] == 1 and margin < 0.2:
            issues.append("insufficient_progress_margin")
        if fwd["progress"] > 0.5 and rev["progress"] > 0.5:
            issues.append("symmetric_high_progress_contradiction")

        return {
            "passed": len(issues) == 0,
            "issues": issues,
            "forward": fwd,
            "reversed": rev,
            "progress_margin": round(margin, 4),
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
        if not episode_summaries_and_sheets:
            raise ValueError("episode_summaries_and_sheets must be non-empty")

        lines = [f"Brief:\n{brief.strip()}"]
        if prev_strategy.strip():
            lines.append(f"Previous strategy (did not yet succeed):\n{prev_strategy.strip()}")
        lines.append("Inspect each failed attempt contact sheet using Read:")

        for idx, item in enumerate(episode_summaries_and_sheets, start=1):
            if isinstance(item, dict):
                raw_path = item.get("sheet_path") or item.get("sheet") or item.get("path")
                summary = item.get("summary") or item.get("reason") or json.dumps(
                    {k: v for k, v in item.items() if k not in ("sheet_path", "sheet", "path")},
                    default=str,
                )
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                summary, raw_path = item
            elif isinstance(item, (str, Path)):
                summary, raw_path = "(inspect contact sheet)", item
            else:
                raise ValueError(f"unsupported attempt entry at index {idx - 1}: {type(item).__name__}")
            sheet = Path(raw_path).resolve()
            if not sheet.is_file():
                raise FileNotFoundError(f"attempt sheet not found: {sheet}")
            lines.append(f"- Attempt {idx}: summary={summary} | sheet={sheet}")

        lines.append(
            'Reply ONLY with JSON: {"diagnosis": "primary visible physical failure cause", '
            '"strategy": "concise 2-4 sentence physical strategy adjustment for the next attempt"}.'
        )
        prompt = "\n".join(lines)

        parsed, _ = self._call_json(
            prompt=prompt,
            system_prompt=_DIAGNOSE_SYSTEM,
            kind="diagnose",
            model=model or self.model,
            stateless=True,
            session_id=None,
            domain=domain or self.domain,
            episode_id=episode_id,
            step_id=0,
            summary_fn=lambda d: d.get("strategy") or d.get("diagnosis", ""),
        )
        strategy = str(parsed.get("strategy", "")).strip()
        return strategy or str(parsed.get("diagnosis", "")).strip()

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
        if isinstance(frontier_sheets, (str, Path)):
            sheet_inputs: Sequence[Path | str] = [frontier_sheets] if str(frontier_sheets).strip() else []
        else:
            sheet_inputs = frontier_sheets
        if not sheet_inputs:
            raise ValueError("frontier_sheets must be non-empty")

        resolved_sheets: list[Path] = []
        for raw_path in sheet_inputs:
            sheet = Path(raw_path).resolve()
            if not sheet.is_file():
                raise FileNotFoundError(f"frontier sheet not found: {sheet}")
            resolved_sheets.append(sheet)

        sections = [f"Brief:\n{brief.strip()}"]
        if completed_milestones:
            done_lines = ["Completed milestones already mastered (in order):"]
            for idx, item in enumerate(completed_milestones, start=1):
                if isinstance(item, dict):
                    m_name = str(item.get("name") or f"milestone_{idx}").strip()
                    m_obj = str(item.get("objective") or "").strip()
                    entry = f"{m_name}: {m_obj}" if m_obj else m_name
                else:
                    entry = str(item).strip()
                done_lines.append(f"{idx}. {entry}")
            sections.append("\n".join(done_lines))
        else:
            sections.append("Completed milestones already mastered: none yet.")

        sheet_lines = [
            "Inspect these frontier contact sheets using Read "
            "(showing what the agent currently sees and reaches at its frontier):"
        ]
        for idx, sheet in enumerate(resolved_sheets, start=1):
            sheet_lines.append(f"- Frontier sheet {idx}: {sheet}")
        sections.append("\n".join(sheet_lines))

        sections.append(
            "Decide the single next milestone from the current frontier:\n"
            '- If the full ultimate objective in the brief is directly achievable from the current frontier '
            'within one short episode (~15-35 seconds), set "is_final_goal": true and return a crisp '
            "operational objective plus strict visual success criteria for it.\n"
            "- Otherwise (if the ultimate objective requires multiple stages), propose the single next "
            "DURABLE, unmistakable binary state-transition milestone reachable from the current frontier "
            "within one episode (~15-35 seconds) — such as entering a new interior/room/zone/level, "
            "completing a distinct physical sub-task, or triggering a persistent HUD/world state change. "
            "NEVER choose a transient mid-walk waypoint that the agent immediately walks past (and never "
            'fail episodes that progress past the milestone into a further valid state). Set "is_final_goal": false.\n'
            "Reply ONLY with JSON: "
            '{"name": "short_snake_slug", '
            '"objective": "concise operational steering objective from the current frontier", '
            '"success_criteria": "strict observable visual confirmation in a chronological contact sheet", '
            '"is_final_goal": false, "reason": "1-sentence justification"}.'
        )
        prompt = "\n\n".join(sections)

        parsed, _ = self._call_json(
            prompt=prompt,
            system_prompt=_MILESTONE_SYSTEM,
            kind="milestone",
            model=model or self.model,
            stateless=True,
            session_id=None,
            domain=domain or self.domain,
            episode_id=episode_id,
            step_id=0,
            summary_fn=lambda d: (
                f"{d.get('name', '')} final={d.get('is_final_goal', False)}: {d.get('objective', '')}"
            ),
        )
        return sanitize_milestone(parsed, fallback_brief=brief)


Coach = FrontierCoach
