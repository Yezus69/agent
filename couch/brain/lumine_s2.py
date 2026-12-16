from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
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

_VALID_KEY_PROMPT = """**Valid key names**
- Mouse buttons: LB RB MB
- Number keys: Zero One Two Three Four Five Six Seven Eight Nine
- Letter keys: A B C D E F G H I J K L M N O P Q R S T U V W X Y Z
- Function keys: F1 F2 F3 F4 F5 F6 F7 F8 F9 F10 F11 F12
- Control keys: Caps Esc Alt Ctrl Shift RAlt RCtrl RShift Space Tab Backspace Enter
- Navigation keys: Home End PageUp PageDown Left Up Right Down"""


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
        "C_LEFT": ("left", "q"),
        "C_RIGHT": ("right",),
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


def format_keybind_guide(spec: EnvSpec, bindings: dict[str, tuple[str, ...]] | None = None) -> str:
    bmap = bindings or default_kbm_bindings_for_spec(spec)
    semantic_names = {
        "A": "Jump / Confirm / Advance Text Box",
        "B": "Attack / Grab / Throw / Interact / Skip Text",
        "Z": "Crouch / Ground-Pound / Secondary Trigger",
        "C_LEFT": "Camera Turn Left",
        "C_RIGHT": "Camera Turn Right",
        "C_DOWN": "Camera Pull Back",
        "C_UP": "Camera Look / First-Person",
        "R": "Toggle Camera Zoom (avoid unless stuck)",
        "START": "Pause Menu",
    }
    lines = [
        "STRICT PC KEYBOARD & MOUSE CONTROLS (NEVER press keyboard letter A to confirm — letter A only strafes left!):",
        "- Move forward: W",
        "- Move backward: S",
        "- Strafe left: A",
        "- Strafe right: D",
        "- Walk slowly / tiptoe (hold): Shift",
        "- Rotate camera left / right: move mouse left (dx<0) / right (dx>0), or Left / Right arrow keys",
        "- Pull camera back: move mouse down (dy>0) or Down arrow key",
        "CRITICAL DIALOGUE RULE: Text boxes NEVER auto-advance. Whenever a text box or menu prompt is on screen, "
        "immediately tap Space or LB (release between taps) every turn until it disappears.",
        "Actions:",
    ]
    for name in spec.action_labels[spec.cont_dim :]:
        keys = ", ".join(k.upper() if len(k) == 1 else k.title() for k in bmap.get(name, ()))
        desc = semantic_names.get(name.upper(), name)
        lines.append(f"- {desc}: {keys}")
    return "\n".join(lines)


def build_lumine_system_prompt(
    spec: EnvSpec,
    objective: str,
    *,
    reasoning_rounds: int = 15,
    episodic_notes: Sequence[str] = (),
    bindings: dict[str, tuple[str, ...]] | None = None,
) -> str:
    guide = format_keybind_guide(spec, bindings)
    notes_block = ""
    if episodic_notes:
        joined = "\n".join(f"- {n.strip()}" for n in episodic_notes if n.strip())
        if joined:
            notes_block = f"\n\n**Lessons from recent attempts (apply immediately)**\n{joined}"

    return (
        "You are an experienced PC gamer with advanced keyboard and mouse skills. "
        "You understand 3D game mechanics and timing, quickly identify relevant information "
        "in real-time gameplay images, and make precise decisions based on the current objective.\n\n"
        "You receive consecutive historical images sampled at 200 ms intervals, along with their "
        "corresponding executed actions. Use the historical images, historical actions, current "
        "image, and current objective to plan the next 200 ms of input. Each action contains 6 "
        "time slices spaced 33 ms apart; the input for each slice remains active for 33 ms until "
        "the next slice begins.\n\n"
        "You are in Adaptive Thinking mode:\n"
        "- Output actions only by default.\n"
        "- Output reasoning inside <|thought_start|>...<|thought_end|> only when the situation "
        "changes significantly, you get stuck, a hazard appears, or you need to adjust tactics.\n"
        "- Whenever you output reasoning, you must also output actions.\n\n"
        "**Output format**\n"
        "<|action_start|>dx dy wheel<|action_sep|> k1<|action_sep|> k2<|action_sep|> k3<|action_sep|> k4<|action_sep|> k5<|action_sep|> k6<|action_end|>\n"
        "or with reasoning:\n"
        "<|thought_start|>brief tactical reasoning<|thought_end|><|action_start|>dx dy wheel<|action_sep|> ...<|action_end|>\n\n"
        f"{_VALID_KEY_PROMPT}\n\n"
        f"**Game Manual Brief**\n{spec.brief.strip()}\n\n"
        f"**Basic controls for the current game**\n{guide}\n\n"
        "**Operating mode**\nAdaptive Thinking\n\n"
        f"**Overall objective**\n{objective.strip()}{notes_block}\n\n"
        "**Reasoning history**\n"
        f"Up to {int(reasoning_rounds)} previous reasoning rounds follow in chronological order. "
        "The most recent reasoning round represents the current plan; continue following it unless "
        "the latest image shows progress is stalled or the situation changed."
    )


class KbmToPadMapper:
    """Universal PC KBM+mouse slice -> continuous stick + button pad converter (zero game heuristics)."""

    def __init__(
        self,
        spec: EnvSpec,
        bindings: dict[str, tuple[str, ...]] | None = None,
        mouse_dx_thresh: int = 8,
        mouse_dy_thresh: int = 16,
        invert_cam_x: bool = True,
    ) -> None:
        self.spec = spec
        self.bindings = bindings or default_kbm_bindings_for_spec(spec)
        self.btn_labels = tuple(spec.action_labels[spec.cont_dim :])
        self.mouse_dx_thresh = int(mouse_dx_thresh)
        self.mouse_dy_thresh = int(mouse_dy_thresh)
        self.invert_cam_x = bool(invert_cam_x)
        self._btn_index = {name.upper(): i for i, name in enumerate(self.btn_labels)}
        self._dx_accum = 0.0
        self._dy_accum = 0.0
        self._cam_cooldown = 0
        self._prev_btn = np.zeros(self.spec.btn_dim, dtype=np.uint8)
        self._btn_hold = np.zeros(self.spec.btn_dim, dtype=np.int32)

    def reset(self) -> None:
        self._dx_accum = 0.0
        self._dy_accum = 0.0
        self._cam_cooldown = 0
        self._prev_btn.fill(0)
        self._btn_hold.fill(0)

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
                keys_union.update(kset)
                vx = float(("d" in kset) - ("a" in kset))
                vy = float(("w" in kset) - ("s" in kset))
                norm = (vx * vx + vy * vy) ** 0.5
                if norm > 1e-6:
                    scale = 0.5 if "shift" in kset else 1.0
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
            # Rising-edge pulse accumulator for discrete camera buttons so continuous mouse sweeps rotate smoothly
            self._dx_accum = float(np.clip(self._dx_accum * 0.6 + dx_sum, -80.0, 80.0))
            self._dy_accum = float(np.clip(self._dy_accum * 0.6 + dy_sum, -80.0, 80.0))
            if self._cam_cooldown > 0:
                self._cam_cooldown -= 1
            else:
                right_pan_btn = "C_LEFT" if self.invert_cam_x else "C_RIGHT"
                left_pan_btn = "C_RIGHT" if self.invert_cam_x else "C_LEFT"
                if self._dx_accum >= self.mouse_dx_thresh and right_pan_btn in self._btn_index:
                    btn[self._btn_index[right_pan_btn]] = 1
                    self._dx_accum = 0.0
                    self._cam_cooldown = 1
                elif self._dx_accum <= -self.mouse_dx_thresh and left_pan_btn in self._btn_index:
                    btn[self._btn_index[left_pan_btn]] = 1
                    self._dx_accum = 0.0
                    self._cam_cooldown = 1
                elif self._dy_accum >= self.mouse_dy_thresh and "C_DOWN" in self._btn_index:
                    btn[self._btn_index["C_DOWN"]] = 1
                    self._dy_accum = 0.0
                    self._cam_cooldown = 1
            self._prev_btn[:] = btn
            out.append((cont, btn))
        return out


class LumineS2Client:
    """HTTP client for local Lumine 2 SASH streaming VLM-VLA server (127.0.0.1:8793, $0)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8793",
        model: str = "Lumine2",
        max_tokens: int = 384,
        timeout: float = 30.0,
        target_hw: tuple[int, int] = (480, 640),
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

    def reset(self) -> None:
        with self._lock:
            self._obs_idx = 0
            r = self._session.post(f"{self.base_url}/reset", timeout=min(10.0, self.timeout))
            r.raise_for_status()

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
            self._obs_idx += 1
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
        if not frames_4:
            return ""
        imgs = [cv2.resize(np.asarray(f, dtype=np.uint8), (320, 240), interpolation=cv2.INTER_AREA) for f in frames_4[-4:]]
        while len(imgs) < 4:
            imgs.insert(0, imgs[0])
        top = np.concatenate([imgs[0], imgs[1]], axis=1)
        bot = np.concatenate([imgs[2], imgs[3]], axis=1)
        grid = np.concatenate([top, bot], axis=0)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return ""
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        notes_txt = ("\nLessons:\n" + "\n".join(f"- {n}" for n in episodic_notes if n.strip())) if episodic_notes else ""
        prev_txt = f"\nPrevious directive: {prev_directive}" if prev_directive else ""
        trans_txt = (
            f"\nROOM/AREA TRANSITION #{transition_count} JUST OCCURRED! The first frames show where you came FROM and "
            "the latest frames show the NEW area you just entered. Any closed wooden door immediately adjacent to the "
            "character in the new room is the ENTRANCE DOOR YOU JUST CAME THROUGH — DO NOT open or walk toward it, and "
            "NEVER say 'turn around and press W' (fixed indoor cameras block 180-degree turns!). "
            "ALWAYS command: 'Hold S continuously to walk down toward the camera away from the entrance doors into the open main hall.'"
            if just_transitioned
            else ""
        )
        prompt = (
            f"Objective: {objective}\n"
            f"Game manual rules:\n{brief[:1200]}{notes_txt}{prev_txt}{trans_txt}\n\n"
            "UNIVERSAL 3D THIRD-PERSON CAMERA PHYSICS:\n"
            "- W moves the character UP / INTO the screen (away from the camera).\n"
            "- S moves the character DOWN / TOWARD the camera.\n"
            "- A moves LEFT on screen; D moves RIGHT on screen.\n"
            "- CRITICAL: When inside a foyer/entrance hall right after entering, the closed double doors behind/near the "
            "character lead BACK OUTSIDE. NEVER tell the player to open those entrance doors; command 'Hold S' to walk "
            "toward the camera into the open main hall, then explore the other doors/paintings inside.\n"
            "- PORTAL / PAINTING ENTRY: When standing directly in front of a target doorway, warp portal, or large framed "
            "painting on a wall, command 'Hold W and tap Space to jump straight into the center of the painting/portal.'\n"
            "- HIGH-GROUND & BRIDGE DISCIPLINE: Stay centered on narrow bridges, planks, ramps, and mountain trails; keep "
            "climbing upward toward higher ledges, peaks, and boss arenas. If you fall into water, a trench, or a low canyon "
            "beneath a bridge, DO NOT walk against vertical cliffs — immediately climb the nearest sloped bank or green ramp "
            "back up onto higher ground.\n"
            "- BOSS / LARGE ENEMY RULE: Against large enemies/bosses that resist frontal hits, circle behind them to grab or "
            "attack from behind (LB/Space) rather than running head-on into them.\n"
            "- ANTI-STALL RULE: If the 4 frames show the character still facing the same locked/star door, railing, wall, "
            "moat water, or dead-end trench despite your previous directive, NEVER repeat the same direction — command a "
            "sharp turn/escape (e.g. walk away onto open higher ground or try a different unmarked door)!\n\n"
            "Look at these 4 chronological frames spanning the last ~12 seconds (top-left: ~12s ago -> top-right: ~5s ago -> "
            "bottom-left: ~1.5s ago -> bottom-right: NOW). If the character has made no real forward/upward progress over 12 seconds, "
            "immediately abandon the stuck wall/pit/path and command a decisive new escape direction! "
            "Give ONE concrete immediate movement/action directive (<=22 words) using explicit PC keys (W/S/A/D, Space/LB, mouse left/right) "
            "that advances decisively toward the next milestone without backtracking.\n"
            'Return JSON only: {"location": str, "directive": str}'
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
            "max_tokens": 128,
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
            return str(obj.get("directive", "")).strip()[:200]
        except Exception:
            return ""


class LumineStreamingActor:
    """Real-time callable adapter wrapping LumineS2Client + KbmToPadMapper (+ optional Qwen4 TacticalDirector)."""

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
        director_interval_ticks: int = 20,
    ) -> None:
        self.client = client
        self.spec = spec
        self.objective = objective
        self.ticks_per_query = max(1, int(ticks_per_query))
        self.explore_freeze_unstick = bool(explore_freeze_unstick)
        self.director = director
        self.director_interval_ticks = max(6, int(director_interval_ticks))
        self._episodic_notes: list[str] = list(episodic_notes)
        self.mapper = KbmToPadMapper(spec, bindings=bindings)
        self.system_prompt = build_lumine_system_prompt(
            spec,
            objective,
            reasoning_rounds=client.reasoning_rounds,
            episodic_notes=episodic_notes,
            bindings=bindings,
        )
        self._queue: list[tuple[np.ndarray, np.ndarray]] = []
        self.thoughts: list[tuple[int, str]] = []
        self.tick_intents: list[str] = []
        self.latencies_ms: list[float] = []
        self.errors: list[str] = []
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

    def reset_episode(self, *, episodic_notes: Sequence[str] | None = None, objective: str | None = None) -> None:
        if objective is not None:
            self.objective = objective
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
        self.tick_intents.clear()
        self.latencies_ms.clear()
        self.errors.clear()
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

    @property
    def latest_intent(self) -> str:
        if self._active_directive:
            return self._active_directive
        return self.thoughts[-1][1] if self.thoughts else self.objective

    def __call__(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        luma = float(frame_rgb.mean())
        mad = 0.0
        if self._prev_frame is not None:
            mad = float(np.abs(frame_rgb.astype(np.int16) - self._prev_frame.astype(np.int16)).mean())
            self._frozen_ticks = (self._frozen_ticks + 1) if mad < 5.0 else 0
        self._prev_frame = frame_rgb.copy()

        # Universal fade/scene-transition detector (H1/H6): KEEP pre-transition frames for continuity, re-query Director!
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
        if self.director is not None and need_dir and luma >= 25.0:
            just_tr = self._transition_trigger or (self._post_trans_ticks > 0)
            self._transition_trigger = False
            if just_tr and self._pre_trans_frames and self._recent_frames:
                dir_snaps = list(self._pre_trans_frames[-2:]) + [
                    self._recent_frames[max(0, len(self._recent_frames) - 10)],
                    self._recent_frames[-1],
                ]
            elif self._recent_frames:
                nf = len(self._recent_frames)
                dir_snaps = [self._recent_frames[i] for i in (max(0, nf - 25), max(0, nf - 11), max(0, nf - 4), nf - 1)]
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

        if not self._queue:
            # Refresh active directive every 3 queries (0.6s) + immediately on new directives so Lumine 2 stays locked on target
            dir_msg = self._pending_directive or (self._active_directive if (self._query_idx % 3) == 0 else "")
            self._pending_directive = ""
            self._query_idx += 1
            out = self.client.step(frame_rgb, self.system_prompt, directive=dir_msg)
            self.latencies_ms.append(out.latency_ms)
            if out.error:
                self.errors.append(out.error)
            if out.thought:
                self.thoughts.append((self._tick, out.thought))
            self._queue.extend(self.mapper.slices_to_pads(out.slices, n_ticks=self.ticks_per_query))
        self.tick_intents.append(self.latest_intent)
        self._tick += 1
        cont, btn = self._queue.pop(0)

        # Training-only universal frozen-screen exploration probe (H1/H3/H6): when raw pixels stay near-static >=1.0s
        # (including bobbing animated dialogue boxes / blinking cursors, mad < 5.0), pulse primary confirm cleanly.
        if self.explore_freeze_unstick and self._frozen_ticks >= 10 and self.spec.btn_dim > 0:
            if (self._frozen_ticks % 2) == 0:
                btn = btn.copy()
                btn[0] = 1
            else:
                btn = btn.copy()
                btn[0] = 0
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
