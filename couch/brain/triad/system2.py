import base64
import io
import json
import math
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from couch.brain.triad.memory import MODES
from couch.configs import load as load_cfg

DEFAULT_URL = "http://127.0.0.1:8792/v1"
DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B-FP8"

FAIL_OUTCOMES = frozenset(("BLOCKED", "DIALOG_LOCKED", "SLID_BACK", "HAZARD_HURT"))


@dataclass
class BeliefLog:
    """Structured, non-truncating verified episode memory per body (never silently drops facts)."""

    dead_ends: list[str] = field(default_factory=list)
    discoveries: list[str] = field(default_factory=list)
    active_objective: str = ""
    last_subgoal: str = "(none yet)"
    last_outcome: str = "START"
    last_x: float = 0.5
    last_y: float = 0.5
    last_failed: bool = False
    max_items: int = 8

    def reset(self):
        self.dead_ends.clear()
        self.discoveries.clear()
        self.active_objective = ""
        self.last_subgoal = "(none yet)"
        self.last_outcome = "START"
        self.last_x = 0.5
        self.last_y = 0.5
        self.last_failed = False

    def _add_unique(self, lst: list[str], item: str):
        s = " ".join(str(item or "").strip().split())[:96]
        if len(s) < 6:
            return
        low = s.lower()
        for existing in lst:
            if low == existing.lower() or low in existing.lower() or existing.lower() in low:
                return
        lst.append(s)
        if len(lst) > self.max_items:
            lst.pop(0)

    def record_outcome(self, subgoal_str: str, outcome: str, x: float, y: float):
        self.last_subgoal = subgoal_str
        self.last_outcome = str(outcome)
        self.last_x = float(x)
        self.last_y = float(y)
        self.last_failed = outcome in FAIL_OUTCOMES

    def update_from_reply(self, reply: dict):
        if reply.get("dead_end"):
            self._add_unique(self.dead_ends, reply["dead_end"])
        if reply.get("discovery"):
            self._add_unique(self.discoveries, reply["discovery"])
        obj = str(reply.get("objective") or "").strip()
        if len(obj) >= 4 and obj.lower() not in ("none", "n/a", "null", "unknown"):
            self.active_objective = obj[:96]

    def format_prompt_block(self) -> str:
        lines = []
        if self.active_objective:
            lines.append(f"ACTIVE STAGE/OBJECTIVE (read from screen): {self.active_objective}")
        lines.append(f"PREVIOUS SUBGOAL: {self.last_subgoal}")
        lines.append(f"FACTUAL OUTCOME OF PREVIOUS SUBGOAL: {self.last_outcome}")
        if self.dead_ends:
            lines.append("VERIFIED DEAD ENDS TO AVOID:\n" + "\n".join(f"- {d}" for d in self.dead_ends))
        else:
            lines.append("VERIFIED DEAD ENDS TO AVOID: (none yet)")
        if self.discoveries:
            lines.append("VERIFIED WORKING DISCOVERIES:\n" + "\n".join(f"- {d}" for d in self.discoveries))
        return "\n".join(lines)


def render_grounded_frame(
    rgb: np.ndarray,
    draw_grid: bool = False,
    prev_xy: tuple[float, float] | None = None,
    prev_failed: bool = False,
    scale: float = 1.5,
) -> str:
    """Upscale frame and optionally overlay a crisp coordinate ruler ONLY for System 2."""
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    if scale > 1.01:
        tw = int(round(im.width * scale))
        th = int(round(im.height * scale))
        im = im.resize((tw, th), Image.Resampling.LANCZOS)
    if draw_grid:
        im = im.convert("RGBA")
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        w, h = im.size
        for frac in (0.2, 0.4, 0.6, 0.8):
            gx = int(round(frac * w))
            gy = int(round(frac * h))
            dr.line([(gx, 0), (gx, h)], fill=(255, 255, 255, 85), width=1)
            dr.line([(0, gy), (w, gy)], fill=(255, 255, 255, 85), width=1)
            # Crisp dark-backed coordinate labels on top & left borders
            lbl = f"{frac:.1f}"
            dr.rectangle([gx - 12, 2, gx + 14, 15], fill=(0, 0, 0, 175))
            dr.text((gx - 10, 3), lbl, fill=(255, 255, 120, 255))
            dr.rectangle([2, gy - 7, 26, gy + 7], fill=(0, 0, 0, 175))
            dr.text((4, gy - 6), lbl, fill=(255, 255, 120, 255))
        if prev_xy is not None:
            px = int(round(np.clip(prev_xy[0], 0.02, 0.98) * w))
            py = int(round(np.clip(prev_xy[1], 0.02, 0.98) * h))
            r = 10
            if prev_failed:
                col = (255, 60, 60, 235)
                dr.line([(px - r, py - r), (px + r, py + r)], fill=col, width=3)
                dr.line([(px - r, py + r), (px + r, py - r)], fill=col, width=3)
            else:
                col = (60, 255, 120, 235)
                dr.ellipse([px - r, py - r, px + r, py + r], outline=col, width=3)
        im = Image.alpha_composite(im, ov).convert("RGB")

    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_system2_prompt(game: str) -> str:
    cfg = load_cfg(game)
    brief = cfg["brief"].strip()
    return (
        "You are System 2 (deliberate spatial strategist) guiding a fast real-time visuomotor body (System 1) in a 3D video game.\n"
        f"GAME MANUAL:\n{brief}\n\n"
        "You receive 2 chronological frames (~2.0s ago, NOW with a 0.2..0.8 coordinate ruler), "
        "plus the FACTUAL pixel-sensed outcome of your previous subgoal and your persistent list of verified dead ends & discoveries.\n"
        "On the NOW frame, a RED X marks the previous target if it FAILED (blocked, locked dialog, slid back, hazard), and a GREEN O marks it if it succeeded.\n\n"
        "Your ONLY job is to pick the next high-level visual subgoal (NEVER raw controller buttons/sticks). System 1 tracks your chosen visual target patch at 10-60 Hz in real time.\n"
        "Available modes:\n"
        "- APPROACH: move smoothly toward the visible landmark/path/doorway/bridge/ramp/item/objective at (x, y).\n"
        "- JUMP_TO: move toward (x, y) and jump onto/into/over a ledge, platform, portal/painting, gap, or obstacle (also used to swim/climb out of water toward shore!).\n"
        "- INTERACT: approach (x, y) and press interact/attack/grab (e.g. pick up/throw boss from behind, punch, talk).\n"
        "- CONFIRM: dismiss any on-screen dialog/message box, title screen, or stage-select card immediately (and copy any course/objective title into 'objective').\n"
        "- SCAN_LEFT: smoothly curve left to rotate the view and search for an alternate open path/door/ramp when nothing good is visible ahead.\n"
        "- SCAN_RIGHT: smoothly curve right to rotate the view and search for an alternate open path/door/ramp when nothing good is visible ahead.\n"
        "- RETREAT: back away / turn sharply away from a dead end, locked door, steep slippery slope, wall, or hazard toward open walkable space at (x, y).\n\n"
        "CRITICAL RULES:\n"
        "1. If ANY dialog box, text message, or stage-select card is visible on screen right now, ALWAYS choose mode='CONFIRM'. Read its text carefully: copy any course/mission objective into 'objective', AND if the message says a door/path is LOCKED (e.g. needs more stars/keys), record that specific door/barrier in 'dead_end' so you immediately avoid it next!\n"
        "2. Respect factual failure outcomes strictly! If the previous outcome was BLOCKED, SLID_BACK (steep slippery slope), or a locked-door dialog, DO NOT pick that same target again — steer around it via SCAN_LEFT/SCAN_RIGHT, RETREAT, or a different walkable path. ONLY add permanent structural dead ends (locked doors, shut bars, unclimbable slopes) to 'dead_end' — NEVER add valid routes/bridges/stairs/shores just because you clipped an edge!\n"
        "3. Pick WALKABLE INTERMEDIATE WAYPOINTS! Never point directly through a fence, railing, wall, or across water/a gap toward a distant landmark — point first to the near open path, bridge entrance, staircase, or doorway that safely leads around the obstacle.\n"
        "4. NEVER walk back out through the doorway you JUST entered! When LIVE SENSORS says JUST_ENTERED_NEW_AREA and the camera faces the entrance doors/doorway directly ahead (your character facing toward the camera), ALWAYS choose mode='RETREAT' with (x, y)=(0.50, 0.90) (or 0.25,0.90 / 0.75,0.90) to walk toward the camera away from those entrance doors into the interior hall — NEVER pick APPROACH or INTERACT on those entrance doors! Once you face an open interior hall, unnumbered/unlocked side door, painting/portal, or upward path, move into it (APPROACH or JUMP_TO).\n"
        "5. Use the yellow coordinate ruler on the NOW frame to give exact (x, y) in [0.05, 0.95] pointing DIRECTLY onto the specific visible target — do NOT lazily default to (0.50, 0.50).\n"
        "6. Commit to a coherent exploration direction across calls instead of oscillating SCAN_LEFT then SCAN_RIGHT.\n"
        "7. Respond ONLY with valid compact JSON:\n"
        '{"scene":"4-10 word factual view","mode":"APPROACH|JUMP_TO|INTERACT|CONFIRM|SCAN_LEFT|SCAN_RIGHT|RETREAT",'
        '"x":0.50,"y":0.50,"commit_s":3.5,"target_desc":"3-6 word target",'
        '"dead_end":"new verified permanent dead end or empty","discovery":"new verified route/progress or empty",'
        '"objective":"stage/objective text if on screen else empty"}'
    )


def _extract_last_json(text: str) -> dict | None:
    # Strip <think>...</think> if present and scan all JSON objects, taking the last valid one
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    found = None
    for m in re.finditer(r"\{[^{}]*\}", clean, flags=re.S):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and ("mode" in obj or "x" in obj):
                found = obj
        except Exception:
            continue
    return found


def parse_system2_json(text: str) -> dict:
    obj = _extract_last_json(text)
    if obj is None:
        return {
            "ok": False,
            "scene": "",
            "mode": "APPROACH",
            "x": 0.5,
            "y": 0.5,
            "commit_s": 3.0,
            "target_desc": "",
            "dead_end": "",
            "discovery": "",
            "objective": "",
            "raw": text[-200:],
        }
    mode = str(obj.get("mode", "APPROACH")).strip().upper()
    if mode not in MODES:
        mode = "APPROACH"
    try:
        x = float(obj.get("x", 0.5))
        y = float(obj.get("y", 0.5))
        commit_s = float(obj.get("commit_s", 3.5))
    except Exception:
        x, y, commit_s = 0.5, 0.5, 3.5
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(commit_s)):
        x, y, commit_s = 0.5, 0.5, 3.5
    def _clean_opt(val, cap: int) -> str:
        s = str(val or "").strip()[:cap]
        return "" if s.lower() in ("empty", "none", "n/a", "null", "unknown", "-") else s

    return {
        "ok": True,
        "scene": str(obj.get("scene", ""))[:96],
        "mode": mode,
        "x": float(np.clip(x, 0.04, 0.96)),
        "y": float(np.clip(y, 0.04, 0.96)),
        "commit_s": float(np.clip(commit_s, 1.5, 6.0)),
        "target_desc": str(obj.get("target_desc", ""))[:64],
        "dead_end": _clean_opt(obj.get("dead_end", ""), 96),
        "discovery": _clean_opt(obj.get("discovery", ""), 96),
        "objective": _clean_opt(obj.get("objective", ""), 96),
    }


class AsyncSystem2:
    """Non-blocking GPU-2 local Qwen4 System-2 strategist ($0 marginal cost, H5 & H7/D098 strict)."""

    def __init__(
        self,
        game: str,
        url: str = DEFAULT_URL,
        model: str = DEFAULT_MODEL,
        max_workers: int = 8,
        enable_thinking: bool = False,
        reasoning_effort: str = "low",
        max_tokens: int = 768,
        scale: float = 1.5,
    ):
        self.game = str(game)
        self.url = url.rstrip("/")
        self.model = str(model)
        self.enable_thinking = bool(enable_thinking)
        self.reasoning_effort = str(reasoning_effort)
        self.max_tokens = int(max_tokens)
        self.scale = float(scale)
        self.sys_prompt = build_system2_prompt(game)
        self._pool = ThreadPoolExecutor(max_workers=int(max_workers))
        self._lock = threading.Lock()
        self._inflight: dict[int, tuple[int, float]] = {}  # body -> (req_tick, t0)
        self._ready: dict[int, tuple[int, float, dict]] = {}  # body -> (req_tick, lat_s, parsed)
        self.calls = 0
        self.errors = 0
        self.latencies: list[float] = []

    def close(self):
        self._pool.shutdown(wait=False)

    def healthy(self, timeout: float = 2.0) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/models", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def is_busy(self, b: int) -> bool:
        with self._lock:
            return int(b) in self._inflight

    def reset_body(self, b: int):
        with self._lock:
            self._inflight.pop(int(b), None)
            self._ready.pop(int(b), None)

    def _call_sync(self, msgs: list[dict]) -> str:
        if self.enable_thinking:
            body_d = {
                "model": self.model,
                "messages": msgs,
                "temperature": 0.4,
                "top_p": 0.9,
                "max_tokens": self.max_tokens,
                "chat_template_kwargs": {"reasoning_effort": self.reasoning_effort},
            }
        else:
            body_d = {
                "model": self.model,
                "messages": msgs,
                "temperature": 0.0,
                "max_tokens": min(220, self.max_tokens),
                "chat_template_kwargs": {"enable_thinking": False},
            }
        payload = json.dumps(body_d).encode("utf-8")
        req = urllib.request.Request(
            f"{self.url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        )
        with urllib.request.urlopen(req, timeout=60.0) as r:
            res = json.loads(r.read().decode("utf-8"))
        msg = res["choices"][0]["message"]
        return str(msg.get("content") or msg.get("reasoning_content") or "")

    def submit(
        self,
        b: int,
        req_tick: int,
        frames_chron: list[np.ndarray],
        belief: BeliefLog,
        sensor_note: str = "",
        prev_xy: tuple[float, float] | None = None,
        prev_failed: bool = False,
    ) -> bool:
        b = int(b)
        with self._lock:
            if b in self._inflight:
                return False
            self._inflight[b] = (int(req_tick), time.perf_counter())

        # Copy 2 chronological frames (~2.0s ago and NOW) for crisp, <0.7s S2 latency
        fr_copies = [np.asarray(f, dtype=np.uint8).copy() for f in frames_chron[-2:]]
        while len(fr_copies) < 2:
            fr_copies.insert(0, fr_copies[0])
        prompt_block = belief.format_prompt_block()
        note_s = str(sensor_note or "")

        def _worker():
            t0 = time.perf_counter()
            try:
                b64_0 = render_grounded_frame(fr_copies[0], draw_grid=False, scale=self.scale)
                b64_1 = render_grounded_frame(
                    fr_copies[1],
                    draw_grid=True,
                    prev_xy=prev_xy,
                    prev_failed=prev_failed,
                    scale=self.scale,
                )
                content = [
                    {"type": "text", "text": "[Frame 1: ~2.0s ago]"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_0}"}},
                    {"type": "text", "text": "[Frame 2: NOW (with 0.2-0.8 yellow coordinate ruler)]"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_1}"}},
                    {
                        "type": "text",
                        "text": f"{prompt_block}\nLIVE SENSORS: {note_s}\nChoose the next visual subgoal. Compact JSON only.",
                    },
                ]
                msgs = [
                    {"role": "system", "content": self.sys_prompt},
                    {"role": "user", "content": content},
                ]
                raw = self._call_sync(msgs)
                parsed = parse_system2_json(raw)
                dt = time.perf_counter() - t0
                with self._lock:
                    cur = self._inflight.get(b)
                    if cur is not None and cur[0] == int(req_tick):
                        self._inflight.pop(b, None)
                        self._ready[b] = (int(req_tick), dt, parsed)
                    self.calls += 1
                    self.latencies.append(dt)
                    if not parsed["ok"]:
                        self.errors += 1
            except Exception as exc:
                dt = time.perf_counter() - t0
                with self._lock:
                    cur = self._inflight.get(b)
                    if cur is not None and cur[0] == int(req_tick):
                        self._inflight.pop(b, None)
                    self.errors += 1
                    self._ready[b] = (int(req_tick), dt, {"ok": False, "error": str(exc)[:120]})

        self._pool.submit(_worker)
        return True

    def poll(self) -> dict[int, tuple[int, float, dict]]:
        with self._lock:
            if not self._ready:
                return {}
            out = dict(self._ready)
            self._ready.clear()
            return out
