from __future__ import annotations

import base64
from collections import Counter
from dataclasses import dataclass, field
import json
import math
import re
import threading
import time
from typing import Any, Sequence

import cv2
import numpy as np
import requests

from couch.adapter.env_proto import EnvSpec

_ACTION_START = "<|action_start|>"
_ACTION_SEP = "<|action_sep|>"
_ACTION_END = "<|action_end|>"
_THOUGHT_START = "<|thought_start|>"
_THOUGHT_END = "<|thought_end|>"

_CANONICAL_KEYS: dict[str, str] = {
    "lb": "lmb",
    "lmb": "lmb",
    "rb": "rmb",
    "rmb": "rmb",
    "mb": "mmb",
    "mmb": "mmb",
    "ctrl": "ctrl",
    "lctrl": "ctrl",
    "rctrl": "rctrl",
    "shift": "shift",
    "lshift": "shift",
    "rshift": "rshift",
    "alt": "alt",
    "lalt": "alt",
    "ralt": "ralt",
    "space": "space",
    "enter": "enter",
    "esc": "esc",
    "escape": "esc",
    "tab": "tab",
    "left": "left",
    "right": "right",
    "up": "up",
    "down": "down",
}
for _ch in "abcdefghijklmnopqrstuvwxyz":
    _CANONICAL_KEYS[_ch] = _ch

_LUMINE_PREAMBLE = """You are an experienced PC gamer, highly skilled at using the keyboard and mouse. You know the game mechanics and pacing well, can quickly identify key information in live gameplay images based on the current objective, and can make precise decisions.

You will receive consecutive historical images sampled at 200ms intervals and the corresponding actions that have already been executed. Use the historical images, historical actions, current image, and current objective to plan the actions for the next 200ms. The actions consist of 6 time steps spaced 33ms apart; each action starts at its corresponding time and lasts 33ms, until the next step begins.

You have two operating modes:

1. Instant mode
- Always output actions only.
- Do not output any reasoning.

2. Adaptive Thinking mode
- Output actions only by default.
- Output reasoning only when the current situation changes significantly, the previous strategy no longer applies, or you need to reassess the objective or adjust your tactics.
- If the previous strategy still applies to the current situation, the objective has not changed, and the image contains no significant new information, do not output reasoning; output actions directly.
- Even when you output reasoning, you must also output actions.

**Output Format**
- In Instant mode, or when no reasoning is needed in Adaptive Thinking mode:
<|action_start|>dx dy wheel<|action_sep|> k1 k2 k3<|action_sep|> k4 k5<|action_sep|> k6<|action_sep|> k7<|action_sep|> k8<|action_sep|> k9 k10<|action_end|>

- When reasoning is necessary in Adaptive Thinking mode:
<|thought_start|>reasoning content<|thought_end|><|action_start|>dx dy wheel<|action_sep|> k1 k2 k3<|action_sep|> k4 k5<|action_sep|> k6<|action_sep|> k7<|action_sep|> k8<|action_sep|> k9 k10<|action_end|>

**Instructions**
1. Always output keyboard and mouse actions, enclosed in the <|action_start|> and <|action_end|> tags.
2. In Adaptive Thinking mode, output reasoning only when necessary, enclosed in the <|thought_start|> and <|thought_end|> tags.
3. Mouse movement: first provide the relative displacement dx, dy and the scroll-wheel amount wheel.
- dx>0 means moving the mouse to the right; dx<0 means moving it to the left.
- dy>0 means moving the mouse down; dy<0 means moving it up.
- wheel>0 means scrolling the wheel up; wheel<0 means scrolling it down.
4. Key sequence: after the mouse movement, list exactly 6 groups of keys, each corresponding to 33ms.
- Separate multiple keys in the same group with spaces.
- Separate different groups with <|action_sep|>.
- If a group has no keys, leave that group empty, but retain <|action_sep|>.
5. Every key name must exactly match the spelling in the "Valid Key Names" list below.
6. Output only a plain string in the required format, with no line breaks, explanations, or quotation marks.

**Valid Key Names**
- Mouse buttons: LB RB MB
- Number keys: Zero One Two Three Four Five Six Seven Eight Nine
- Letter keys: A B C D E F G H I J K L M N O P Q R S T U V W X Y Z
- Function keys: F1 F2 F3 F4 F5 F6 F7 F8 F9 F10 F11 F12
- Control keys: Caps Esc Alt Ctrl Shift RAlt RCtrl RShift Space Tab Backspace Enter
- Screenshot key: PrintScreen
- Editing keys: Insert Delete
- Navigation keys: Home End PageUp PageDown Left Up Right Down
- Symbol keys: ; = , - . / ` [ \\ ] '

**Key Constraints**
- Alt Ctrl Shift mean left Alt, left Ctrl, and left Shift by default; RAlt RCtrl RShift mean right Alt, right Ctrl, and right Shift, respectively.
- Use English names for number keys: output One for 1 and Two for 2; do not output 1/2/3/4 directly.
- Use LB/RB/MB for the left, right, and middle mouse buttons, respectively; do not output LMB/RMB/MMB.
- Do not output any key that is not in the valid key names list."""

_PROMPT_KEY_DISPLAY: dict[str, str] = {
    "lb": "LB",
    "lmb": "LB",
    "rb": "RB",
    "rmb": "RB",
    "mb": "MB",
    "mmb": "MB",
    "ctrl": "Ctrl",
    "lctrl": "Ctrl",
    "rctrl": "RCtrl",
    "shift": "Shift",
    "lshift": "Shift",
    "rshift": "RShift",
    "alt": "Alt",
    "lalt": "Alt",
    "ralt": "RAlt",
    "space": "Space",
    "enter": "Enter",
    "esc": "Esc",
    "escape": "Esc",
    "tab": "Tab",
    "left": "Left",
    "right": "Right",
    "up": "Up",
    "down": "Down",
}


def _display_key_name(key: str) -> str:
    low = key.casefold()
    if low in _PROMPT_KEY_DISPLAY:
        return _PROMPT_KEY_DISPLAY[low]
    if len(key) == 1:
        return key.upper()
    return key.title()


@dataclass(frozen=True)
class ActionSlice:
    dx: int
    dy: int
    wheel: int
    keys: tuple[str, ...]


@dataclass
class LumineStepOutput:
    raw: str
    thought: str
    slices: list[ActionSlice]
    latency_ms: float
    error: str | None = None
    reasoning_emitted: bool = False
    obs_idx: int = -1


@dataclass
class SashTurnRecord:
    obs_idx: int
    req_tick: int
    apply_tick: int
    raw: str
    thought: str
    has_thought: bool
    latency_ms: float
    pads: list[list[float]]
    cont_dim: int = 2
    has_action_btn: bool = False


def _split_evenly(total: int, n: int) -> list[int]:
    base, rem = divmod(abs(total), n)
    sign = 1 if total >= 0 else -1
    return [sign * (base + (i < rem)) for i in range(n)]


def parse_lumine_output(raw: str, num_chunks: int = 6) -> tuple[str, list[ActionSlice]]:
    if not isinstance(raw, str) or raw.count(_ACTION_START) != 1 or raw.count(_ACTION_END) != 1:
        raise ValueError(f"malformed action output: {raw!r:.160}")
    prefix, _, rest = raw.partition(_ACTION_START)
    body, _, _ = rest.partition(_ACTION_END)

    thought = ""
    m = re.search(re.escape(_THOUGHT_START) + r"([\s\S]*?)" + re.escape(_THOUGHT_END), prefix)
    if m:
        thought = m.group(1).strip()
    elif prefix.strip():
        clean = re.sub(r"<think>[\s\S]*?</think>", "", prefix).strip()
        thought = clean

    parts = body.split(_ACTION_SEP)
    if len(parts) < 2:
        raise ValueError(f"expected mouse + key slices, got: {body!r:.160}")
    mouse_toks = parts[0].strip().split()
    if len(mouse_toks) != 3:
        raise ValueError(f"expected 'dx dy wheel', got: {parts[0]!r}")
    dx, dy, wheel = (int(mouse_toks[0]), int(mouse_toks[1]), int(mouse_toks[2]))
    dx_s = _split_evenly(dx, num_chunks)
    dy_s = _split_evenly(dy, num_chunks)
    wh_s = _split_evenly(wheel, num_chunks)

    key_parts = parts[1 : 1 + num_chunks]
    while len(key_parts) < num_chunks:
        key_parts.append("")

    slices: list[ActionSlice] = []
    for i in range(num_chunks):
        keys: list[str] = []
        for tok in key_parts[i].strip().split():
            k = _CANONICAL_KEYS.get(tok.casefold(), tok.casefold())
            keys.append(k)
        slices.append(ActionSlice(dx=dx_s[i], dy=dy_s[i], wheel=wh_s[i], keys=tuple(keys)))
    return thought, slices


def default_kbm_bindings_for_spec(spec: EnvSpec) -> dict[str, tuple[str, ...]]:
    """Generic manual-derived PC keyboard/mouse bindings for any EnvSpec action_labels."""
    labels = tuple(spec.action_labels[spec.cont_dim :])
    mapping: dict[str, tuple[str, ...]] = {}
    generic_defaults = {
        "A": ("space", "enter"),
        "B": ("lmb", "f", "e"),
        "Z": ("ctrl", "c"),
        "C_LEFT": ("right",),
        "C_RIGHT": ("left",),
        "C_DOWN": ("down", "v"),
        "C_UP": ("up",),
        "R": ("r",),
        "START": ("esc",),
    }
    for idx, name in enumerate(labels):
        up = name.upper()
        if up in generic_defaults:
            mapping[name] = generic_defaults[up]
        else:
            fallback = ("space", "lmb", "ctrl", "e", "r", "f", "q", "tab")[idx % 8]
            mapping[name] = (fallback,)
    return mapping


def _extract_game_title(spec: EnvSpec) -> str:
    for line in spec.brief.splitlines():
        s = line.strip()
        if s.upper().startswith("GAME:"):
            title = s.split(":", 1)[1].strip()
            title = re.split(r"[,(]", title, maxsplit=1)[0].strip()
            if title:
                return title
    return spec.name


def _adapt_brief_to_kbm(brief: str, spec: EnvSpec, bindings: dict[str, tuple[str, ...]]) -> str:
    """Adapt a raw controller manual brief to PC KBM cleanly without raw gamepad button contradictions."""
    lines: list[str] = []
    skip_controls = False
    for line in brief.splitlines():
        stripped = line.strip()
        if re.match(r"^CONTROLS\b", stripped):
            skip_controls = True
            continue
        if skip_controls:
            if re.match(r"^[A-Z][A-Z0-9 /_-]{2,}(\s*\([^)]*\))?:", stripped):
                skip_controls = False
            else:
                continue
        lines.append(line)
    text = "\n".join(lines).strip()
    if not text:
        return ""

    btn_primary: dict[str, str] = {}
    for name in spec.action_labels[spec.cont_dim :]:
        keys = bindings.get(name, ())
        if keys:
            btn_primary[name.upper()] = _display_key_name(keys[0])

    # Rewrite button-context references from controller button tokens to PC KBM display keys.
    for raw_btn, pc_key in btn_primary.items():
        if raw_btn == pc_key or not re.fullmatch(r"[A-Z][A-Z0-9_]*", raw_btn):
            continue
        esc = re.escape(raw_btn)
        text = re.sub(
            rf"\b(press|hold|tap|release|let go of|then)\s+{esc}\b",
            rf"\1 {pc_key}",
            text,
        )
        text = re.sub(
            rf"\b{esc}\s+(starts|jumps|resumes|gets|to\s+land|in\s+the\s+air|advances|confirms|pauses)\b",
            rf"{pc_key} \1",
            text,
        )
        text = re.sub(rf"\b(with|or)\s+{esc}\b", rf"\1 {pc_key}", text)
        text = re.sub(rf"\b{esc}\s+or\b", rf"{pc_key} or", text)

    text = re.sub(r"\bstick up or\b", "W or", text)
    text = re.sub(r"\bstick up and down\b", "W and S", text)
    text = re.sub(r"\bpush the stick forward\b", "hold W", text)
    text = re.sub(r"\bpush the stick up\b", "hold W", text)
    text = re.sub(r"\bpull the stick back\b", "hold S", text)
    text = re.sub(r"\bpull it back\b", "hold S", text)
    text = re.sub(r"\bpush it forward\b", "hold W", text)
    text = re.sub(r"\bpush the stick\b", "move with WASD", text)
    text = re.sub(r"\bhold the stick down\b", "hold S", text)
    text = re.sub(r"\bthe stick\b", "WASD", text)
    return text


def format_keybind_guide(spec: EnvSpec, bindings: dict[str, tuple[str, ...]] | None = None) -> str:
    bmap = bindings or default_kbm_bindings_for_spec(spec)
    labels = tuple(spec.action_labels[spec.cont_dim :])
    label_set = {name.upper() for name in labels}
    lines = [
        "Basic Movement",
        "Move forward: W",
        "Move backward: S",
        "Move left: A",
        "Move right: D",
        "Walk slowly / tiptoe (hold): Alt",
        "Rotate camera horizontally: Move mouse left (dx<0) or right (dx>0)",
        "Pull camera back: Move mouse down (dy>0)",
        "",
        "Actions",
    ]
    semantic_names = {
        "A": "Jump / Confirm / Advance dialogue (tap cleanly between presses)",
        "B": "Attack / Grab / Throw / Interact / Advance dialogue",
        "Z": "Crouch / Ground-pound / Slide / Crawl",
        "R": "Toggle camera mode",
        "START": "Pause menu",
    }
    skip_camera_buttons = {"C_LEFT", "C_RIGHT", "C_DOWN", "C_UP"}
    for name in labels:
        up = name.upper()
        if up in skip_camera_buttons:
            continue
        mapped = bmap.get(name, ())
        if not mapped:
            continue
        disp = [_display_key_name(k) for k in mapped]
        key_str = " or ".join(dict.fromkeys(disp[:2]))
        desc = semantic_names.get(up, name)
        lines.append(f"{desc}: {key_str}")
    if "B" in label_set and "lmb" in bmap.get("B", ()):
        lines.append("Interact / Talk / Read sign: LB or F")
    return "\n".join(lines)


def build_lumine_system_prompt(
    spec: EnvSpec,
    objective: str,
    *,
    reasoning_rounds: int = 15,
    episodic_notes: Sequence[str] = (),
    bindings: dict[str, tuple[str, ...]] | None = None,
) -> str:
    bmap = bindings or default_kbm_bindings_for_spec(spec)
    guide = format_keybind_guide(spec, bmap)
    game_title = _extract_game_title(spec)
    adapted_brief = _adapt_brief_to_kbm(spec.brief, spec, bmap)
    brief_block = f"\n\n**Game Manual Reference**\n{adapted_brief}" if adapted_brief else ""
    notes_block = ""
    if episodic_notes:
        joined = "\n".join(f"- {n.strip()}" for n in episodic_notes if n.strip())
        if joined:
            notes_block = f"\n\n**Lessons from recent attempts**\n{joined}"

    return (
        f"{_LUMINE_PREAMBLE}\n\n"
        f"**Current Game**\n{game_title}\n\n"
        f"**Basic Controls for the Current Game**\n{guide}"
        f"{brief_block}\n\n"
        "**Operating mode**\nAdaptive Thinking\n\n"
        f"**Overall objective**\n{objective.strip()}{notes_block}\n\n"
        "**Reasoning history**\n"
        f"Up to {int(reasoning_rounds)} previous reasoning rounds follow in chronological order, from oldest to newest. "
        "Each round contains the images, actions, and reasoning from that time. Intermediate frames with actions only and "
        "no reasoning are omitted, so these rounds may be separated by multiple frames and do not form a continuous history. "
        "Their information may be outdated; use it only as a reference.\n"
        "The most recent reasoning round represents the current plan; continue following it by default. It is followed by "
        "consecutive execution frames spaced 200 ms apart. Use the latest image to assess progress: if the plan remains "
        "applicable and is unfinished, continue executing it; if it is complete or the latest observation shows it no longer "
        "applies, replan."
    )


def strip_lessons_block(system_prompt: str) -> str:
    """Strip any training-only '**Lessons from recent attempts**' block for pure Context Distillation (H3/H7)."""
    return re.sub(
        r"(?:\n\n|\n|^)\*\*Lessons from recent attempts\*\*(?:\n[\s\S]*?)?(?=\n\n\*\*Reasoning history\*\*|\Z)",
        "",
        system_prompt,
    ).lstrip("\n") if system_prompt.startswith("**Lessons from recent attempts**") else re.sub(
        r"(?:\n\n|\n)\*\*Lessons from recent attempts\*\*(?:\n[\s\S]*?)?(?=\n\n\*\*Reasoning history\*\*|\Z)",
        "",
        system_prompt,
    )


class KbmToPadMapper:
    """Universal PC KBM+mouse slice -> continuous stick + button pad converter (zero game heuristics)."""

    def __init__(
        self,
        spec: EnvSpec,
        bindings: dict[str, tuple[str, ...]] | None = None,
        mouse_dx_thresh: int = 120,
        mouse_dy_thresh: int = 90,
        invert_cam_x: bool = True,
    ) -> None:
        self.spec = spec
        self.bindings = bindings or default_kbm_bindings_for_spec(spec)
        self.btn_labels = tuple(spec.action_labels[spec.cont_dim :])
        self.mouse_dx_thresh = max(1, int(mouse_dx_thresh))
        self.mouse_dy_thresh = max(1, int(mouse_dy_thresh))
        self.invert_cam_x = bool(invert_cam_x)
        self._btn_index = {name.upper(): i for i, name in enumerate(self.btn_labels)}
        self._mapped_keys: set[str] = {"w", "a", "s", "d", "alt", "shift"}
        for keys in self.bindings.values():
            self._mapped_keys.update(keys)
        self._dx_accum = 0.0
        self._dy_accum = 0.0
        self._cam_cooldown = 0
        self._prev_btn = np.zeros(self.spec.btn_dim, dtype=np.uint8)
        self._btn_hold = np.zeros(self.spec.btn_dim, dtype=np.int32)
        self.key_counts: Counter[str] = Counter()
        self.unmapped_key_counts: Counter[str] = Counter()
        self.cam_pulse_ticks: int = 0

    def reset(self) -> None:
        self._dx_accum = 0.0
        self._dy_accum = 0.0
        self._cam_cooldown = 0
        self._prev_btn.fill(0)
        self._btn_hold.fill(0)
        self.key_counts.clear()
        self.unmapped_key_counts.clear()
        self.cam_pulse_ticks = 0

    def slices_to_pads(
        self,
        slices: Sequence[ActionSlice],
        n_ticks: int = 2,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Group 6 x 33ms slices into n_ticks control ticks (default 2 ticks @ 10 Hz = 200 ms)."""
        if not slices:
            return [
                (
                    np.zeros(self.spec.cont_dim, dtype=np.float32),
                    np.zeros(self.spec.btn_dim, dtype=np.uint8),
                )
                for _ in range(n_ticks)
            ]
        groups = np.array_split(np.arange(len(slices)), max(1, int(n_ticks)))
        out: list[tuple[np.ndarray, np.ndarray]] = []
        for grp in groups:
            sub = [slices[int(i)] for i in grp]
            sx_acc, sy_acc, count = 0.0, 0.0, 0
            dx_sum = sum(s.dx for s in sub)
            dy_sum = sum(s.dy for s in sub)
            keys_union: set[str] = set()
            for s in sub:
                kset = set(s.keys)
                for k in kset:
                    self.key_counts[k] += 1
                    if k not in self._mapped_keys:
                        self.unmapped_key_counts[k] += 1
                keys_union.update(kset)
                vx = float(("d" in kset) - ("a" in kset))
                vy = float(("w" in kset) - ("s" in kset))
                norm = (vx * vx + vy * vy) ** 0.5
                if norm > 1e-6:
                    scale = 0.5 if "alt" in kset else 1.0
                    vx = (vx / norm) * scale
                    vy = (vy / norm) * scale
                sx_acc += vx
                sy_acc += vy
                count += 1
            cont = np.zeros(self.spec.cont_dim, dtype=np.float32)
            if self.spec.cont_dim >= 2 and count > 0:
                cont[0] = float(np.clip(sx_acc / count, -1.0, 1.0))
                cont[1] = float(np.clip(sy_acc / count, -1.0, 1.0))
            if self.spec.cont_dim >= 4:
                cont[2] = float(np.clip(dx_sum / max(1.0, self.mouse_dx_thresh * 4.0), -1.0, 1.0))
                cont[3] = float(np.clip(dy_sum / max(1.0, self.mouse_dy_thresh * 4.0), -1.0, 1.0))

            btn = np.zeros(self.spec.btn_dim, dtype=np.uint8)
            stick_idle = (abs(float(cont[0])) + abs(float(cont[1]))) < 0.05 if self.spec.cont_dim >= 2 else True
            for idx, name in enumerate(self.btn_labels):
                mapped = self.bindings.get(name, ())
                hits = sum(1 for s in sub if any(k in s.keys for k in mapped))
                if hits == 0:
                    btn[idx] = 0
                    self._btn_hold[idx] = 0
                elif hits < len(sub):
                    # Preserve 30 Hz -> 10 Hz tap-release edges against Nyquist aliasing
                    btn[idx] = 0 if self._prev_btn[idx] else 1
                    self._btn_hold[idx] = int(btn[idx])
                else:
                    # Continuous hold: pulse a 1-tick release every 4 ticks when stick is idle (modal dialogues/menus)
                    if stick_idle and self._btn_hold[idx] >= 3:
                        btn[idx] = 0
                        self._btn_hold[idx] = 0
                    else:
                        btn[idx] = 1
                        self._btn_hold[idx] += 1
            # Non-destructive residual integrator for discrete camera buttons:
            # preserves remaining yaw/pitch after each snap; idle decay only bleeds sub-threshold jitter.
            max_dx = float(self.mouse_dx_thresh * 3)
            max_dy = float(self.mouse_dy_thresh * 3)
            if dx_sum != 0:
                self._dx_accum = float(np.clip(self._dx_accum + dx_sum, -max_dx, max_dx))
            if dy_sum != 0:
                self._dy_accum = float(np.clip(self._dy_accum + dy_sum, -max_dy, max_dy))
            if self._cam_cooldown > 0:
                self._cam_cooldown -= 1
            else:
                right_pan_btn = "C_LEFT" if self.invert_cam_x else "C_RIGHT"
                left_pan_btn = "C_RIGHT" if self.invert_cam_x else "C_LEFT"
                if self._dx_accum >= self.mouse_dx_thresh and right_pan_btn in self._btn_index:
                    btn[self._btn_index[right_pan_btn]] = 1
                    self._dx_accum -= float(self.mouse_dx_thresh)
                    self._cam_cooldown = 1
                    self.cam_pulse_ticks += 1
                elif self._dx_accum <= -self.mouse_dx_thresh and left_pan_btn in self._btn_index:
                    btn[self._btn_index[left_pan_btn]] = 1
                    self._dx_accum += float(self.mouse_dx_thresh)
                    self._cam_cooldown = 1
                    self.cam_pulse_ticks += 1
                elif self._dy_accum >= self.mouse_dy_thresh and "C_DOWN" in self._btn_index:
                    btn[self._btn_index["C_DOWN"]] = 1
                    self._dy_accum -= float(self.mouse_dy_thresh)
                    self._cam_cooldown = 1
                    self.cam_pulse_ticks += 1
            if dx_sum == 0 and abs(self._dx_accum) < self.mouse_dx_thresh:
                self._dx_accum *= 0.85
                if abs(self._dx_accum) < 1.0:
                    self._dx_accum = 0.0
            if dy_sum == 0 and abs(self._dy_accum) < self.mouse_dy_thresh:
                self._dy_accum *= 0.85
                if abs(self._dy_accum) < 1.0:
                    self._dy_accum = 0.0
            self._prev_btn[:] = btn
            out.append((cont, btn))
        return out


class LumineS2Client:
    """HTTP client for local Lumine 2 SASH streaming VLM-VLA server (127.0.0.1:8793, $0)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8793",
        model: str = "Lumine2",
        max_tokens: int = 512,
        timeout: float = 30.0,
        target_hw: tuple[int, int] = (360, 640),
        jpeg_quality: int = 85,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self.target_hw = (int(target_hw[0]), int(target_hw[1]))
        self.jpeg_quality = int(jpeg_quality)
        self._session = requests.Session()
        self._lock = threading.Lock()
        self._obs_idx = 0
        self.server_reasoning = True
        self.reasoning_rounds = 15

    def close(self) -> None:
        self._session.close()

    def health(self) -> dict[str, Any]:
        r = self._session.get(f"{self.base_url}/health", timeout=min(10.0, self.timeout))
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict):
            if isinstance(data.get("reasoning"), bool):
                self.server_reasoning = data["reasoning"]
            if isinstance(data.get("reasoning_history_rounds"), int):
                self.reasoning_rounds = int(data["reasoning_history_rounds"])
        return data

    def reset(self, *, retries: int = 10, retry_delay_s: float = 0.2) -> None:
        with self._lock:
            self._obs_idx = 0
            last_resp = None
            for attempt in range(max(1, int(retries))):
                r = self._session.post(f"{self.base_url}/reset", timeout=min(10.0, self.timeout))
                last_resp = r
                if r.status_code == 409 and (attempt + 1) < max(1, int(retries)):
                    time.sleep(float(retry_delay_s))
                    continue
                r.raise_for_status()
                return
            assert last_resp is not None
            last_resp.raise_for_status()

    def encode_frame_b64(self, frame_rgb: np.ndarray) -> str:
        arr = np.asarray(frame_rgb, dtype=np.uint8)
        th, tw = self.target_hw
        if arr.shape[0] != th or arr.shape[1] != tw:
            arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_LINEAR)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def step(self, frame_rgb: np.ndarray, system_prompt: str, *, directive: str = "") -> LumineStepOutput:
        t0 = time.perf_counter()
        b64 = self.encode_frame_b64(frame_rgb)
        with self._lock:
            obs_i = self._obs_idx
            user_content: list[dict[str, Any]] = [
                {"type": "image_url", "image_url": f"data:image/jpeg;base64,{b64}"}
            ]
            if directive and directive.strip():
                user_content.append({"type": "text", "text": f"Tactical directive: {directive.strip()}"})
            user_msg: dict[str, Any] = {
                "role": "user",
                "content": user_content,
            }
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [{"role": "system", "content": system_prompt}, user_msg],
                "max_tokens": self.max_tokens,
                "stream": False,
            }
            if self.server_reasoning:
                payload["include_reasoning_context"] = True
                user_msg["observation_index"] = obs_i
            else:
                payload["action_only"] = True
            try:
                resp = self._session.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                self._obs_idx += 1
                body = resp.json()
                raw = body["choices"][0]["message"]["content"]
                if isinstance(raw, list):
                    raw = "".join(p.get("text", "") for p in raw if isinstance(p, dict))
                thought, slices = parse_lumine_output(raw)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return LumineStepOutput(
                    raw=raw,
                    thought=thought,
                    slices=slices,
                    latency_ms=dt_ms,
                    reasoning_emitted=bool(thought) or (_THOUGHT_START in raw),
                    obs_idx=obs_i,
                )
            except Exception as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return LumineStepOutput(
                    raw="",
                    thought="",
                    slices=[ActionSlice(0, 0, 0, ()) for _ in range(6)],
                    latency_ms=dt_ms,
                    error=str(exc),
                )


@dataclass
class TacticalDirector:
    """Timescale-2 local 35B visual-spatial navigator (GPU 2, $0 marginal cost, ~300 ms, H1/H6/H7 strict).

    Inspects a 4-frame chronological strip + game manual brief + objective and emits one crisp
    tactical spatial directive every few seconds to steer Lumine 2 (GPU 1) and NitroGen-S1 (GPU 0).
    """

    qwen_url: str = "http://127.0.0.1:8792/v1/chat/completions"
    qwen_model: str = "Qwen/Qwen4-35B-A3B-FP8"
    timeout_s: float = 20.0

    def direct_dual(
        self,
        frames_4: Sequence[np.ndarray],
        objective: str,
        brief: str,
        *,
        episodic_notes: Sequence[str] = (),
        prev_directive: str = "",
        just_transitioned: bool = False,
        transition_count: int = 0,
    ) -> tuple[str, str]:
        """Return (s1_subgoal, s2_directive): short HER-aligned spatial intent for S1 + tactical directive for S2."""
        if not frames_4:
            return "", ""
        imgs = [cv2.resize(np.asarray(f, dtype=np.uint8), (320, 240), interpolation=cv2.INTER_AREA) for f in frames_4[-4:]]
        while len(imgs) < 4:
            imgs.insert(0, imgs[0])
        top = np.concatenate([imgs[0], imgs[1]], axis=1)
        bot = np.concatenate([imgs[2], imgs[3]], axis=1)
        grid = np.concatenate([top, bot], axis=0)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return "", ""
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        notes_txt = ("\nLessons:\n" + "\n".join(f"- {n}" for n in episodic_notes if n.strip())) if episodic_notes else ""
        prev_txt = f"\nPrevious directive: {prev_directive}" if prev_directive else ""
        trans_txt = (
            f"\nAREA TRANSITION #{transition_count} JUST OCCURRED! The earlier frames show the previous area and the latest "
            "frames show the new area you just entered. Move deeper into the new area rather than stepping back through the "
            "entrance you just came from (use S if the camera faces the character with the entrance behind them)."
            if just_transitioned
            else ""
        )
        prompt = (
            f"Objective: {objective}\n"
            f"Game manual rules:\n{brief[:1200]}{notes_txt}{prev_txt}{trans_txt}\n\n"
            "UNIVERSAL 3D SPATIAL PRINCIPLES:\n"
            "- Camera-relative movement: W moves away from camera, S toward camera, A left, D right; Space jumps/confirms; LB interacts/attacks.\n"
            "- Commit to clear paths, bridges, ledges, and portals toward the objective; avoid stepping off edges into hazards.\n"
            "- If the 4 frames show the character stalled against the same barrier, hazard, or dead end despite the previous directive, "
            "change direction decisively toward open navigable terrain.\n\n"
            "Look at these 4 chronological frames (top-left -> top-right -> bottom-left -> bottom-right).\n"
            "Return JSON only with:\n"
            '- "location": brief current scene\n'
            '- "subgoal": ONE short 4-8 word pure visual-spatial command with NO keyboard letters '
            '(e.g. "run forward across bridge", "jump straight forward into portal", "turn left away from wall", "climb stairs upward")\n'
            '- "directive": concrete immediate tactical instruction (<=18 words) advancing decisively toward the objective.'
        )
        payload = {
            "model": self.qwen_model,
            "messages": [
                {"role": "system", "content": "Be visually grounded, concrete, and concise. Output raw JSON only."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ],
            "max_tokens": 160,
            "temperature": 0.1,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object"},
        }
        try:
            r = requests.post(self.qwen_url, json=payload, timeout=self.timeout_s)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            m = re.search(r"\{[\s\S]*\}", content)
            obj = json.loads(m.group(0) if m else content)
            sub = str(obj.get("subgoal", "")).strip()[:100]
            dr = str(obj.get("directive", "")).strip()[:200]
            return (sub or dr[:100]), (dr or sub)
        except Exception:
            return "", ""

    def direct(
        self,
        frames_4: Sequence[np.ndarray],
        objective: str,
        brief: str,
        *,
        episodic_notes: Sequence[str] = (),
        prev_directive: str = "",
        just_transitioned: bool = False,
        transition_count: int = 0,
    ) -> str:
        _, dr = self.direct_dual(
            frames_4,
            objective,
            brief,
            episodic_notes=episodic_notes,
            prev_directive=prev_directive,
            just_transitioned=just_transitioned,
            transition_count=transition_count,
        )
        return dr


class LumineStreamingActor:
    """Real-time non-blocking callable adapter wrapping LumineS2Client + KbmToPadMapper."""

    def __init__(
        self,
        client: LumineS2Client,
        spec: EnvSpec,
        objective: str,
        *,
        ticks_per_query: int = 2,
        episodic_notes: Sequence[str] = (),
        bindings: dict[str, tuple[str, ...]] | None = None,
        explore_freeze_unstick: bool = False,
        director: TacticalDirector | None = None,
        director_interval_ticks: int = 30,
        async_mode: bool = True,
        mouse_dx_thresh: int = 120,
        mouse_dy_thresh: int = 90,
    ) -> None:
        self.client = client
        self.spec = spec
        self.objective = objective
        self.ticks_per_query = max(1, int(ticks_per_query))
        self.explore_freeze_unstick = bool(explore_freeze_unstick)
        self.director = director
        self.director_interval_ticks = max(6, int(director_interval_ticks))
        self.async_mode = bool(async_mode)
        if self.async_mode and self.director is not None:
            raise ValueError(
                "LumineStreamingActor(async_mode=True) does not allow synchronous TacticalDirector (H5); "
                "use async_mode=False for lockstep collection or DualRateAgent for async RT."
            )
        self._episodic_notes: list[str] = list(episodic_notes)
        self.mapper = KbmToPadMapper(
            spec,
            bindings=bindings,
            mouse_dx_thresh=mouse_dx_thresh,
            mouse_dy_thresh=mouse_dy_thresh,
        )
        self.base_system_prompt = build_lumine_system_prompt(
            spec,
            objective,
            reasoning_rounds=client.reasoning_rounds,
            episodic_notes=(),
            bindings=bindings,
        )
        self.system_prompt = build_lumine_system_prompt(
            spec,
            objective,
            reasoning_rounds=client.reasoning_rounds,
            episodic_notes=episodic_notes,
            bindings=bindings,
        )
        self._queue: list[tuple[np.ndarray, np.ndarray]] = []
        self.thoughts: list[tuple[int, str]] = []
        self.raw_outputs: list[tuple[int, str]] = []
        self.trace_turns: list[SashTurnRecord] = []
        self.tick_intents: list[str] = []
        self.latencies_ms: list[float] = []
        self.errors: list[str] = []
        self.action_ticks: int = 0
        self.idle_ticks: int = 0
        self._tick = 0
        self._prev_frame: np.ndarray | None = None
        self._frozen_ticks = 0
        self._recent_frames: list[np.ndarray] = []
        self._pre_trans_frames: list[np.ndarray] = []
        self._active_directive: str = ""
        self._pending_directive: str = ""
        self._in_fade: bool = False
        self._transition_trigger: bool = False
        self._transition_count: int = 0
        self._post_trans_ticks: int = 0
        self._query_idx: int = 0

        # Async pipelined worker state (H5 non-blocking 10 Hz playback)
        self._state_lock = threading.Lock()
        self._req_event = threading.Event()
        self._done_event = threading.Event()
        self._done_event.set()
        self._closed = False
        self._episode_gen = 0
        self._inflight = False
        self._last_submit_tick = -999
        self._pending_req: tuple[int, int, np.ndarray, str, str] | None = None
        self._completed: tuple[int, int, LumineStepOutput] | None = None
        self._worker: threading.Thread | None = None
        if self.async_mode:
            self._worker = threading.Thread(target=self._worker_loop, name="lumine-s2-async", daemon=True)
            self._worker.start()

    def _worker_loop(self) -> None:
        while True:
            self._req_event.wait()
            with self._state_lock:
                if self._closed:
                    self._inflight = False
                    self._done_event.set()
                    return
                req = self._pending_req
                self._pending_req = None
                self._req_event.clear()
                if req is None:
                    continue
                gen, req_tick, frame_rgb, sys_prompt, dir_msg = req
            try:
                out = self.client.step(frame_rgb, sys_prompt, directive=dir_msg)
            except Exception as exc:
                out = LumineStepOutput(
                    raw="",
                    thought="",
                    slices=[ActionSlice(0, 0, 0, ()) for _ in range(6)],
                    latency_ms=0.0,
                    error=str(exc),
                )
            with self._state_lock:
                if gen == self._episode_gen:
                    self._completed = (gen, req_tick, out)
                self._inflight = False
                self._done_event.set()

    def stop_episode(self, timeout_s: float = 35.0) -> None:
        """Invalidate and drain any in-flight async inference before episode reset or close."""
        with self._state_lock:
            self._episode_gen += 1
            if self._pending_req is not None:
                # Worker has not dequeued this request yet; cancel atomically to avoid deadlocking on _done_event.
                self._pending_req = None
                self._req_event.clear()
                self._inflight = False
                self._done_event.set()
            self._completed = None
            inflight = self._inflight
        if self.async_mode and inflight:
            self._done_event.wait(timeout=timeout_s)

    def close(self) -> None:
        self.stop_episode()
        with self._state_lock:
            self._closed = True
            self._req_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=5.0)

    def __enter__(self) -> LumineStreamingActor:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def reset_episode(self, *, episodic_notes: Sequence[str] | None = None, objective: str | None = None) -> None:
        self.stop_episode()
        if objective is not None:
            self.objective = objective
            self.base_system_prompt = build_lumine_system_prompt(
                self.spec,
                self.objective,
                reasoning_rounds=self.client.reasoning_rounds,
                episodic_notes=(),
                bindings=self.mapper.bindings,
            )
        if episodic_notes is not None:
            self._episodic_notes = list(episodic_notes)
        if episodic_notes is not None or objective is not None:
            self.system_prompt = build_lumine_system_prompt(
                self.spec,
                self.objective,
                reasoning_rounds=self.client.reasoning_rounds,
                episodic_notes=self._episodic_notes,
                bindings=self.mapper.bindings,
            )
        self.client.reset()
        self.mapper.reset()
        self._queue.clear()
        self.thoughts.clear()
        self.raw_outputs.clear()
        self.trace_turns.clear()
        self.tick_intents.clear()
        self.latencies_ms.clear()
        self.errors.clear()
        self.action_ticks = 0
        self.idle_ticks = 0
        self._tick = 0
        self._prev_frame = None
        self._frozen_ticks = 0
        self._recent_frames.clear()
        self._pre_trans_frames.clear()
        self._active_directive = ""
        self._pending_directive = ""
        self._in_fade = False
        self._transition_trigger = False
        self._transition_count = 0
        self._post_trans_ticks = 0
        self._query_idx = 0
        with self._state_lock:
            self._last_submit_tick = -999
            self._completed = None

    @property
    def latest_intent(self) -> str:
        if self._active_directive:
            return self._active_directive
        return self.thoughts[-1][1] if self.thoughts else self.objective

    def stats(self) -> dict[str, Any]:
        total_keys = sum(self.mapper.key_counts.values())
        unmapped_keys = sum(self.mapper.unmapped_key_counts.values())
        return {
            "n_queries": len(self.latencies_ms),
            "n_thoughts": len(self.thoughts),
            "n_errors": len(self.errors),
            "action_ticks": self.action_ticks,
            "idle_ticks": self.idle_ticks,
            "cam_pulse_ticks": self.mapper.cam_pulse_ticks,
            "cam_pulse_rate": round(self.mapper.cam_pulse_ticks / max(1, self.action_ticks), 4),
            "total_key_hits": total_keys,
            "unmapped_key_hits": unmapped_keys,
            "unmapped_key_rate": round(unmapped_keys / max(1, total_keys), 4),
            "top_keys": self.mapper.key_counts.most_common(12),
            "unmapped_keys": self.mapper.unmapped_key_counts.most_common(12),
            "lumine_infer_ms_p50": round(float(np.median(self.latencies_ms)), 2) if self.latencies_ms else 0.0,
            "lumine_infer_ms_p95": round(float(np.percentile(self.latencies_ms, 95)), 2) if self.latencies_ms else 0.0,
            "lumine_infer_ms_max": round(float(np.max(self.latencies_ms)), 2) if self.latencies_ms else 0.0,
        }

    def _consume_output(self, req_tick: int, out: LumineStepOutput) -> None:
        self.latencies_ms.append(out.latency_ms)
        clean_raw = out.raw.removesuffix("<|im_end|>") if out.raw else ""
        if clean_raw:
            self.raw_outputs.append((req_tick, clean_raw))
        if out.error:
            self.errors.append(out.error)
        if out.thought:
            self.thoughts.append((req_tick, out.thought))
        if not out.error:
            pads = self.mapper.slices_to_pads(out.slices, n_ticks=self.ticks_per_query)
            self._queue = pads
            if clean_raw:
                obs_idx = out.obs_idx if out.obs_idx >= 0 else len(self.trace_turns)
                non_cam_idxs = [
                    j
                    for j, lbl in enumerate(self.mapper.btn_labels)
                    if not (lbl.upper().startswith(("C_", "CAM")) or lbl.upper() == "R")
                ]
                if not non_cam_idxs:
                    non_cam_idxs = list(range(len(self.mapper.btn_labels)))
                has_act = any(int(b[j]) > 0 for _, b in pads for j in non_cam_idxs if j < len(b))
                self.trace_turns.append(
                    SashTurnRecord(
                        obs_idx=int(obs_idx),
                        req_tick=int(req_tick),
                        apply_tick=int(self._tick),
                        raw=clean_raw,
                        thought=out.thought,
                        has_thought=bool(out.reasoning_emitted),
                        latency_ms=round(float(out.latency_ms), 2),
                        pads=[[round(float(x), 4) for x in c.tolist()] + [int(v) for v in b.tolist()] for c, b in pads],
                        cont_dim=int(self.spec.cont_dim),
                        has_action_btn=bool(has_act),
                    )
                )

    def _next_directive(self) -> str:
        if self.director is None:
            return ""
        dir_msg = self._pending_directive or (self._active_directive if (self._query_idx % 3) == 0 else "")
        self._pending_directive = ""
        return dir_msg

    def __call__(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        luma = float(frame_rgb.mean())
        if self.explore_freeze_unstick or self.director is not None:
            if self._prev_frame is not None:
                mad = float(np.abs(frame_rgb.astype(np.int16) - self._prev_frame.astype(np.int16)).mean())
                self._frozen_ticks = (self._frozen_ticks + 1) if mad < 5.0 else 0
            self._prev_frame = frame_rgb.copy()

        if self.director is not None:
            if luma < 22.0:
                self._in_fade = True
            elif self._in_fade and luma >= 35.0:
                self._in_fade = False
                self._transition_trigger = True
                self._transition_count += 1
                self._post_trans_ticks = 60
                self._pre_trans_frames = list(self._recent_frames[-2:])
                self._recent_frames.append(frame_rgb.copy())
                self._queue.clear()
            if self._post_trans_ticks > 0:
                self._post_trans_ticks -= 1
            if (self._tick % 5) == 0 and luma >= 25.0:
                self._recent_frames.append(frame_rgb.copy())
                if len(self._recent_frames) > 30:
                    self._recent_frames.pop(0)
            need_dir = (self._tick % self.director_interval_ticks) == 0 or self._transition_trigger
            if need_dir and luma >= 25.0:
                just_tr = self._transition_trigger or (self._post_trans_ticks > 0)
                self._transition_trigger = False
                if just_tr and self._pre_trans_frames and self._recent_frames:
                    dir_snaps = list(self._pre_trans_frames[-2:]) + [
                        self._recent_frames[max(0, len(self._recent_frames) - 10)],
                        self._recent_frames[-1],
                    ]
                elif self._recent_frames:
                    nf = len(self._recent_frames)
                    dir_snaps = [self._recent_frames[i] for i in (max(0, nf - 7), max(0, nf - 5), max(0, nf - 3), nf - 1)]
                else:
                    dir_snaps = [frame_rgb]
                d = self.director.direct(
                    dir_snaps,
                    self.objective,
                    self.spec.brief,
                    episodic_notes=self._episodic_notes,
                    prev_directive=self._active_directive,
                    just_transitioned=just_tr,
                    transition_count=self._transition_count,
                )
                if d:
                    self._active_directive = d
                    self._pending_directive = d
                    self.thoughts.append((self._tick, f"[DIR] {d}"))

        if self.async_mode:
            if not self._queue:
                completed = None
                with self._state_lock:
                    if self._completed is not None:
                        completed = self._completed
                        self._completed = None
                if completed is not None:
                    gen, req_tick, out = completed
                    if gen == self._episode_gen:
                        self._consume_output(req_tick, out)

            with self._state_lock:
                can_submit = (
                    (not self._inflight)
                    and (self._completed is None)
                    and (not self._closed)
                    and ((self._tick - self._last_submit_tick) >= self.ticks_per_query)
                )
                if can_submit:
                    dir_msg = self._next_directive()
                    self._query_idx += 1
                    self._inflight = True
                    self._last_submit_tick = self._tick
                    self._done_event.clear()
                    self._pending_req = (self._episode_gen, self._tick, frame_rgb.copy(), self.system_prompt, dir_msg)
                    self._req_event.set()
        else:
            if not self._queue:
                dir_msg = self._next_directive()
                self._query_idx += 1
                out = self.client.step(frame_rgb, self.system_prompt, directive=dir_msg)
                self._consume_output(self._tick, out)

        self.tick_intents.append(self.latest_intent)
        self._tick += 1
        if self._queue:
            cont, btn = self._queue.pop(0)
            self.action_ticks += 1
        else:
            cont = np.zeros(self.spec.cont_dim, dtype=np.float32)
            btn = np.zeros(self.spec.btn_dim, dtype=np.uint8)
            self.idle_ticks += 1

        if self.explore_freeze_unstick and self._frozen_ticks >= 10 and self.spec.btn_dim > 0:
            btn = btn.copy()
            btn[0] = 1 if (self._frozen_ticks % 2) == 0 else 0
        return cont, btn


@dataclass
class EpisodicReflector:
    """Timescale-1 cross-life reflection via local Qwen4-35B ($0, training only, disabled in test_mode)."""

    qwen_url: str = "http://127.0.0.1:8792/v1/chat/completions"
    qwen_model: str = "Qwen/Qwen4-35B-A3B-FP8"
    max_notes: int = 3
    test_mode: bool = False
    notes: list[str] = field(default_factory=list)

    def replace_with_strategist(self, hypothesis: str, next_subgoal: str = "") -> None:
        """Replace stale failed notes with a verified macro debrief directive."""
        parts = [p.strip() for p in (next_subgoal, hypothesis) if p and p.strip()]
        if parts:
            self.notes = [f"[STRATEGIST] {' — '.join(parts)[:280]}"]

    def reflect_on_sheet(
        self,
        sheet_path: str,
        objective: str,
        brief: str,
        recent_thoughts: Sequence[str] = (),
        hud_summary: str = "",
    ) -> str:
        if self.test_mode:
            raise RuntimeError("EpisodicReflector is forbidden in test_mode (H7)")
        with open(sheet_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        thoughts_txt = "\n".join(f"- {t[:180]}" for t in recent_thoughts[-6:]) or "(none)"
        prompt = (
            "You are analyzing a chronological gameplay contact sheet from one attempt.\n"
            f"Objective: {objective}\n"
            f"Game manual excerpt (ground truth rules — NEVER invent mechanics not in this manual):\n{brief[:1000]}\n"
            f"HUD/outcome summary: {hud_summary or 'none'}\n"
            f"Agent thoughts during attempt:\n{thoughts_txt}\n"
            f"Prior lessons:\n{chr(10).join('- ' + n for n in self.notes) or '(none)'}\n\n"
            "Look carefully at where the agent succeeded, stalled, backtracked through an entrance, fell, or died. "
            "CRITICAL: Never advise waiting passively for a dialogue box, cutscene text, or menu to auto-timeout — "
            "if consecutive frames show the same text box unchanged, advise actively tapping the confirm key (Space/Enter) "
            "with releases between taps until the text box disappears. "
            "Respond with JSON only: {\"lesson\": \"one concise actionable spatial/tactical adjustment grounded in the manual (<=30 words)\", "
            "\"next_subgoal\": \"short concrete next visual subgoal (<=15 words)\"}."
        )
        payload = {
            "model": self.qwen_model,
            "messages": [
                {"role": "system", "content": "Be factual, concise, grounded strictly in the visible frames. Output raw JSON only."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                },
            ],
            "max_tokens": 384,
            "temperature": 0.2,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object"},
        }
        r = requests.post(self.qwen_url, json=payload, timeout=60.0)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        lesson = ""
        try:
            m = re.search(r"\{[\s\S]*\}", content)
            obj = json.loads(m.group(0) if m else content)
            lesson = str(obj.get("lesson", "")).strip()
        except Exception:
            lesson = content.strip().splitlines()[0][:180]
        if lesson:
            low = lesson.lower()
            # Guard against repeating identical notes or hallucinated passive-wait stalls
            if "wait for" in low and ("dialogue" in low or "cutscene" in low or "text box" in low):
                return ""
            if not any(lesson.lower() == prev.lower() for prev in self.notes):
                self.notes.append(lesson)
                if len(self.notes) > self.max_notes:
                    self.notes = self.notes[-self.max_notes :]
        return lesson
