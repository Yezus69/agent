import argparse
import base64
import io
import json
import math
import os
import re
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from couch.configs import load as load_cfg

DEFAULT_MODEL = "Qwen/Qwen3.8-27B-FP8"
DEFAULT_PORT = 8791
VLLM_PY = str(Path.home() / "venvs" / "vllm" / "bin" / "python")
OPPOSITE_BUTTONS = (("C_LEFT", "C_RIGHT"), ("C_UP", "C_DOWN"), ("D_LEFT", "D_RIGHT"), ("D_UP", "D_DOWN"))


def build_steer_prompt(game: str) -> str:
    cfg = load_cfg(game)
    btns = list(cfg["action_buttons"])
    brief = cfg["brief"].strip()
    return (
        "You are an expert 3D video game player guiding a fast visuomotor controller.\n"
        f"GAME MANUAL:\n{brief}\n\n"
        f"ALLOWED BUTTONS: {btns}\n\n"
        "You will see 3 chronological frames of recent play (oldest, middle, NOW) plus an optional Context note.\n"
        "Use the temporal sequence to understand motion, whether the player is stuck, whether they just crossed a doorway/transition, or whether they fell into a hazard.\n"
        "Output the IMMEDIATE visual target and action for the NOW frame:\n"
        "- s: 3 to 7 words describing ONLY what is clearly visible and happening across the 3 frames.\n"
        "- x: horizontal target pixel position on the NOW image in [0.00, 1.00] (0.00=far left edge, 0.50=center, 1.00=far right edge). "
        "Point directly at the visible target to steer toward (open path, bridge, ramp, doorway, entrance, moving lift/platform leading up, item, higher ground, or visible opponent per the manual and ACTIVE LEVEL OBJECTIVE) and AWAY from walls, cliffs, dead ends, or hazards. "
        "Use the exact horizontal location of that target across [0.05, 0.95] (do NOT default to 0.50 unless the target is truly dead center).\n"
        "- y: vertical target pixel position on the NOW image in [0.00, 1.00] (0.00=top edge, 1.00=bottom edge).\n"
        "- f: forward/back drive in [-1.0, 1.0]: +1.0=move forward toward target (x, y); "
        "+0.5 with sharp sideways x near 0.05 or 0.95 when blocked by a wall, cliff, fence, or barrier to steer around it toward open space (NEVER freeze with f=0.0, x=0.5 near walls or platforms!); "
        "-1.0 ONLY when Context says you JUST entered a new area facing the entrance door, OR when sliding down a steep unclimbable slope/wall or Context says TRAPPED/LOOPING (STOP pushing f=+1.0 into an unclimbable slope/wall! Turn sharply away with x=0.05 or 0.95 and f=-0.5 or -1.0 to leave the dead end and follow a walkable path, road, bridge, ramp, archway, or sign around it!).\n"
        f"- b: list from {btns} to press right now. "
        "Press jump/confirm when facing a dialog box, climbable ledge, moving platform, portal/objective, obstacle, or hazard escape; "
        "press attack/interact/grab ONLY when a valid target, boss (e.g. from behind if shielded/armored in front per the manual), pickup, or prompt is clearly visible; "
        "never press opposing directional buttons together; press switch ONLY if unarmed/empty per the manual HUD; otherwise output [].\n"
        "- haz: true if the NOW frame is submerged/swimming in water/lava/pit, dead, taking fatal damage, or pinned stuck facing a wall/cliff/corner with no progress; false otherwise.\n"
        "Respond ONLY with valid compact JSON having keys: s, x, y, f, b, haz."
    )


def build_goal_prompt(game: str) -> str:
    cfg = load_cfg(game)
    brief = cfg["brief"].strip()
    return (
        "You are reading an on-screen game transition, stage-select, or mission-title card.\n"
        f"GAME MANUAL:\n{brief}\n\n"
        "Inspect the screen image(s). If a stage/course/level/mission/quest title or objective name is clearly written on screen, "
        "read and return that exact concise title and objective.\n"
        'Respond ONLY with compact JSON: {"goal": "<exact concise level and objective text read from screen, or empty string if none visible>"}.'
    )


def build_correct_prompt(game: str) -> str:
    cfg = load_cfg(game)
    btns = list(cfg["action_buttons"])
    brief = cfg["brief"].strip()
    return (
        "You are a retrospective causal motor coach training a fast 10 Hz 3D video-game policy.\n"
        f"GAME MANUAL:\n{brief}\n\n"
        f"ALLOWED BUTTONS: {btns}\n\n"
        "You will see 3 high-resolution chronological frames from the agent's OWN play:\n"
        "- Frame 1 (BEFORE): ~1.5s before the decision.\n"
        "- Frame 2 (DECISION): exact moment the fast policy acted; a RED CROSSHAIR marks where it steered.\n"
        "- Frame 3 (RESULT): ~2.0s AFTER that action — showing the ACTUAL OUTCOME that followed!\n"
        "Use Frame 3 (hindsight outcome) AND Frame 2's 3D Depth openness profile to judge the action:\n"
        "- If Frame 3 shows a FAILURE (stalled, looping, slid back down an unclimbable slope/wall, fell off a ledge, trapped in water/hazard, hit/hurt, or bounced off an enemy/barrier), "
        "DO NOT repeat the red crosshair's action! Output the CORRECTED visual target (x, y) in [0.00, 1.00], drive f in [-1.0, 1.0], and buttons b at Frame 2 that avoids the failure and advances toward the objective.\n"
        "- If Frame 3 shows an unexplored FRONTIER or active enemy/boss/platform/door, output the exact visual target (x, y), drive f, and buttons b from "
        f"{btns} at Frame 2 to keep advancing (e.g., follow open walkable paths/bridges/ramps/platforms, jump over hazards/ledges, circle behind armored enemies/bosses and interact/grab/throw per the manual, or advance dialog/menus).\n"
        "Use exact horizontal coordinates across [0.05, 0.95] (do NOT default to 0.50 unless truly centered).\n"
        "Never press opposing directional buttons together.\n"
        "Respond ONLY with valid compact JSON having keys: s, x, y, f, b, haz."
    )


def build_pair_prompt(game: str) -> str:
    cfg = load_cfg(game)
    brief = cfg["brief"].strip()
    return (
        "You are an expert, strictly objective video-game progress judge.\n"
        f"GAME MANUAL:\n{brief}\n\n"
        "Compare Clip A (3 chronological frames: BEFORE -> STATE -> REALIZED OUTCOME AFTER) against Clip B from the same game.\n"
        "Inspect BOTH the 3D scene/elevation/outcome AND all visible HUD counters/gauges described in the manual.\n"
        "First determine EACH clip's TRUE area purely from its pixels and HUD (DO NOT assume a clip is inside a course/stage unless its pixels & manual stage HUD show it is!):\n"
        "- Check if the player is submerged/swimming in water/moat/lava/pit or losing health/air on the meter (HAZARD!).\n"
        "- Check if the clip's FINAL frame actually held/advanced progress vs slid back, stalled, or took damage.\n"
        "Strict progress ranking (highest to lowest):\n"
        "1. Completing objective/boss or higher HUD objective count > actively fighting boss or reaching high peak/deep landmark inside an active stage > "
        "advancing higher/deeper inside an active stage (higher elevation/ramps/archways/lifts with lower terrain below, higher HUD progress/items) > "
        "low start/wall inside an active stage > inside hub/building interior > starting exterior on dry land > submerged/swimming in water/moat/lava/pit or taking hazard damage or dead.\n"
        "2. Forced choice: ALWAYS pick 'A' or 'B' (never 'tie').\n"
        "3. Set haz_a / haz_b = true if that clip's FINAL frame is submerged/swimming in water/lava/pit, draining health/air, dead, or pinned stuck.\n"
        "Respond ONLY with compact JSON in this exact key order:\n"
        '{"a": "10-18 words on Clip A true area, HUD, hazard/elevation", '
        '"b": "10-18 words on Clip B true area, HUD, hazard/elevation", '
        '"haz_a": bool, "haz_b": bool, "winner": "A"|"B"}'
    )


def build_think_scout_prompt(game: str) -> str:
    cfg = load_cfg(game)
    btns = list(cfg["action_buttons"])
    brief = cfg["brief"].strip()
    return (
        "You are an expert 3D video game player guiding a fast 10 Hz visuomotor visual tracker.\n"
        f"GAME MANUAL:\n{brief}\n\n"
        f"ALLOWED BUTTONS: {btns}\n\n"
        "You will see up to 4 high-resolution chronological frames spanning the last 30 seconds (ending at NOW), "
        "plus 3D Depth openness sectors, moving-object detection, live fast-policy probabilities, loop/stall status, "
        "and your own persistent episode memory of verified discoveries and dead ends.\n"
        "Think briefly and concretely about 3D geometry and physics:\n"
        "- If a menu, stage-select card, or dialog box is on screen, press confirm/jump immediately to proceed.\n"
        "- Inspect the 30-second trajectory carefully: did the player just slide back down a steep/slippery slope, bounce off a closed barrier/wall, fall off a bridge, or circle in place? "
        "If YES, DO NOT repeat that dead end — record it in 'mem' and steer sharply toward an alternate open walkable path, bridge, moving lift/platform, ramp, doorway, or archway!\n"
        "- Point (x, y) in [0.00, 1.00] directly at the exact visible landmark, path, lift, doorway, objective, or boss flank to track continuously at 10 Hz (use full [0.05, 0.95], avoid lazy 0.50 center unless truly centered).\n"
        "- Press buttons ONLY when physically appropriate right now (jump ledges/hazards/menus, attack/interact/grab vulnerable targets or behind armored bosses per the manual); never press opposing directional buttons together.\n"
        "Respond ONLY with valid compact JSON having keys:\n"
        '{"s": "3-8 word scene", "x": float, "y": float, "f": float, '
        f'"b": list from {btns}, "haz": bool, "mem": "short verified dead-end or landmark note if new else empty"}}.'
    )


def build_episode_judge_prompt(game: str) -> str:
    cfg = load_cfg(game)
    brief = cfg["brief"].strip()
    return (
        "You are a strict, impartial whole-episode progress judge for a 3D video game.\n"
        f"GAME MANUAL:\n{brief}\n\n"
        "Compare Episode A (chronological frames from Start -> Peak/End + pure-pixel HUD stats) against Episode B.\n"
        "Carefully inspect BOTH the 3D scenes across time AND all visible HUD counters/indicators described in the manual.\n"
        "Determine which episode achieved GREATER real progress toward completing the game objective:\n"
        "- Completing an objective/boss/stage > actively fighting/reaching the final objective/boss/high peak inside a stage > "
        "climbing deeper along bridges, moving lifts, archways, ramps, or corridors inside an active stage > "
        "standing near the start/low wall of an active stage > inside a hub/interior > outside starting area > trapped in water/lava/pit or dead.\n"
        "- Between two episodes in the same area: higher vantage/elevation where lower terrain drops away below, deeper past barriers/gates/lifts/archways, closer to the active objective, higher HUD progress/items, and fewer deaths/stalls strictly win.\n"
        "- Forced choice: ALWAYS pick either 'A' or 'B' (never 'tie').\n"
        'Keep reasoning concise (2-4 sentences), then respond ONLY with valid compact JSON: {"winner": "A"|"B", "why": "short reason"}.'
    )


def build_debrief_prompt(game: str) -> str:
    cfg = load_cfg(game)
    brief = cfg["brief"].strip()
    return (
        "You are an autonomous embodied game-playing strategist reviewing your own team's BEST episodes from the latest round.\n"
        f"GAME MANUAL:\n{brief}\n\n"
        "You will see chronological high-resolution frames from the top-ranked episodes plus your previous Tactical Playbook.\n"
        "Update the Tactical Playbook to at most 5 concise, concrete, VERIFIED bullets grounded strictly in what actually worked or failed in the frames:\n"
        "- Record verified dead ends/traps to AVOID (e.g. slippery slopes that slid back, closed barriers, pits/water).\n"
        "- Record verified working routes, platforms, lifts, archways, and next-frontier tactics toward the active objective/boss.\n"
        "- Remove any old bullet contradicted by new visual evidence.\n"
        'Respond ONLY with compact JSON: {"playbook": "5 short numbered bullets separated by newlines (<500 chars total)"}.'
    )


def _extract_json(text: str) -> dict | None:
    for m in re.finditer(r"\{[^{}]*\}", text, flags=re.S):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def parse_steer_json(text: str, allowed_buttons: list[str] | tuple[str, ...]) -> dict:
    allowed = set(allowed_buttons)
    obj = _extract_json(text)
    if obj is None or not any(k in obj for k in ("x", "f", "b")):
        return {"x": 0.5, "y": 0.5, "f": 1.0, "b": [], "haz": False, "s": "", "ok": False}
    try:
        rx = float(obj.get("x", 0.5))
        ry = float(obj.get("y", 0.5))
        rf = float(obj.get("f", 1.0))
    except Exception:
        return {"x": 0.5, "y": 0.5, "f": 1.0, "b": [], "haz": False, "s": "", "ok": False}
    if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rf)):
        return {"x": 0.5, "y": 0.5, "f": 1.0, "b": [], "haz": False, "s": "", "ok": False}

    raw_b = obj.get("b", [])
    if isinstance(raw_b, str):
        raw_b = [raw_b]
    if not isinstance(raw_b, list):
        raw_b = []
    b = [str(k) for k in raw_b if isinstance(k, str) and k in allowed]
    for ka, kb in OPPOSITE_BUTTONS:
        if ka in b and kb in b:
            b = [k for k in b if k != kb]
    return {
        "x": float(np.clip(rx, 0.0, 1.0)),
        "y": float(np.clip(ry, 0.0, 1.0)),
        "f": float(np.clip(rf, -1.0, 1.0)),
        "b": sorted(set(b)),
        "haz": bool(obj.get("haz", False)),
        "s": str(obj.get("s", ""))[:80],
        "ok": True,
    }


def parse_goal_json(text: str) -> str:
    obj = _extract_json(text)
    if obj is None:
        return ""
    g = str(obj.get("goal", "")).strip()
    if g.lower() in ("none", "n/a", "null", "unknown", "no", "no text", "no objective"):
        return ""
    return g[:120]


def parse_pair_json(text: str) -> dict:
    obj = _extract_json(text)
    if obj is None:
        return {"winner": "tie", "haz_a": False, "haz_b": False, "why": "", "ok": False}
    w = str(obj.get("winner", "tie")).strip().upper()
    if w not in ("A", "B", "TIE"):
        w = "TIE"
    why = str(obj.get("why") or "").strip()
    if not why and ("a" in obj or "b" in obj):
        why = f"A:{str(obj.get('a', ''))[:65]} | B:{str(obj.get('b', ''))[:65]}"
    return {
        "winner": w,
        "haz_a": bool(obj.get("haz_a", False)),
        "haz_b": bool(obj.get("haz_b", False)),
        "why": why[:140],
        "ok": True,
    }


def symmetric_consensus(fwd: dict, rev: dict) -> dict:
    """Combine (A, B) and swapped (B, A) judgments to eliminate position bias completely."""
    wf, wr = fwd.get("winner", "TIE"), rev.get("winner", "TIE")
    if wf == "A" and wr == "B":
        pref = 1.0  # A strictly beats B
    elif wf == "B" and wr == "A":
        pref = -1.0  # B strictly beats A
    else:
        pref = 0.0  # tie or inconsistent -> dropped from BT ranking loss
    haz_a = 0.5 * (float(bool(fwd.get("haz_a", False))) + float(bool(rev.get("haz_b", False))))
    haz_b = 0.5 * (float(bool(fwd.get("haz_b", False))) + float(bool(rev.get("haz_a", False))))
    return {"pref": pref, "haz_a": haz_a, "haz_b": haz_b, "agreed": pref != 0.0}


def encode_rgb_b64(rgb: np.ndarray, quality: int = 95, png: bool = True) -> str:
    buf = io.BytesIO()
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    if png:
        im.save(buf, format="PNG", compress_level=1)
    else:
        im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class S2MindClient:
    def __init__(
        self,
        url: str = f"http://127.0.0.1:{DEFAULT_PORT}",
        gpu: int = 2,
        model: str = DEFAULT_MODEL,
        auto_start: bool = True,
        log_path: str | Path | None = None,
    ):
        self.url = url.rstrip("/")
        self.gpu = int(gpu)
        self.model = model
        self.log_path = Path(log_path) if log_path is not None else None
        self._log_fp = None
        self.proc = None
        if not self.healthy():
            if not auto_start:
                raise RuntimeError(f"S2Mind server not reachable at {self.url}")
            self._start_server()

    def healthy(self, timeout: float = 2.0) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def _start_server(self):
        port = int(self.url.rsplit(":", 1)[-1])
        env = os.environ.copy()
        env.update(
            {
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "CUDA_VISIBLE_DEVICES": str(self.gpu),
                "VLLM_USE_DEEP_GEMM": "0",
                "VLLM_USE_FLASHINFER_SAMPLER": "0",
                "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
                "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            }
        )
        cmd = [VLLM_PY, "-m", "couch.brain.s2_mind", "--port", str(port), "--model", self.model]
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fp = open(self.log_path, "w", encoding="utf-8")
            out_target = self._log_fp
        else:
            out_target = subprocess.DEVNULL
        self.proc = subprocess.Popen(cmd, env=env, stdout=out_target, stderr=subprocess.STDOUT)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 180.0:
            if self.proc.poll() is not None:
                rc = self.proc.returncode
                self.close()
                tail = self.log_path.read_text(errors="replace")[-1500:] if (self.log_path and self.log_path.is_file()) else ""
                raise RuntimeError(f"S2Mind server exited early ({rc}):\n{tail}")
            if self.healthy(timeout=1.0):
                return
            time.sleep(1.0)
        self.close()
        raise TimeoutError(f"S2Mind server did not become healthy at {self.url} in 180s")

    def label_steer_clips(
        self,
        game: str,
        clips: list[list[np.ndarray]],
        notes: list[str] | None = None,
        scale: int = 2,
        timeout: float = 240.0,
    ) -> tuple[list[dict], float]:
        payload = json.dumps(
            {
                "game": game,
                "scale": int(scale),
                "clips_b64": [[encode_rgb_b64(im) for im in clip] for clip in clips],
                "notes": notes or [""] * len(clips),
            }
        ).encode("utf-8")
        req = urllib.request.Request(f"{self.url}/steer", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.loads(r.read().decode("utf-8"))
        return res["labels"], float(res["dt_s"])

    def label_retrospective_clips(
        self,
        game: str,
        triplets: list[list[np.ndarray]],
        notes: list[str],
        scale: int = 1,
        timeout: float = 240.0,
    ) -> tuple[list[dict], float]:
        """Retrospective causal counterfactual correction on [BEFORE, DECISION+crosshair, RESULT] high-res PNG clips."""
        payload = json.dumps(
            {
                "game": game,
                "scale": int(scale),
                "clips_b64": [[encode_rgb_b64(im, png=True) for im in clip] for clip in triplets],
                "notes": notes,
            }
        ).encode("utf-8")
        req = urllib.request.Request(f"{self.url}/correct", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.loads(r.read().decode("utf-8"))
        return res["labels"], float(res["dt_s"])

    def read_goal_from_frames(self, game: str, frames: list[np.ndarray], scale: int = 2, timeout: float = 60.0) -> str:
        """Read any visible level/stage/mission objective banner directly from game pixels (H1 & H6 strict)."""
        payload = json.dumps(
            {"game": game, "scale": int(scale), "frames_b64": [encode_rgb_b64(im) for im in frames[:3]]}
        ).encode("utf-8")
        req = urllib.request.Request(f"{self.url}/read_goal", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.loads(r.read().decode("utf-8"))
        return str(res.get("goal", "")).strip()

    def judge_pairs_symmetric(
        self,
        game: str,
        pairs: list[tuple[list[np.ndarray], list[np.ndarray]]],
        goals: list[str] | None = None,
        metas: list[tuple[str, str]] | None = None,
        scale: int = 2,
        timeout: float = 300.0,
    ) -> tuple[list[dict], float]:
        """Run symmetric (A, B) + (B, A) pairwise comparisons and return consensus-filtered preferences."""
        payload = json.dumps(
            {
                "game": game,
                "scale": int(scale),
                "goals": goals or [""] * len(pairs),
                "metas": [[str(a), str(b)] for a, b in metas] if metas is not None else [["", ""]] * len(pairs),
                "pairs_b64": [
                    [[encode_rgb_b64(im, png=True) for im in ca], [encode_rgb_b64(im, png=True) for im in cb]]
                    for ca, cb in pairs
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(f"{self.url}/pairs", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.loads(r.read().decode("utf-8"))
        return res["results"], float(res["dt_s"])

    def think_steer_batch(
        self,
        game: str,
        clips: list[list[np.ndarray]],
        labels_list: list[list[str]],
        notes: list[str],
        memories: list[str] | None = None,
        playbook: str = "",
        scale: int = 1,
        timeout: float = 180.0,
    ) -> tuple[list[dict], float]:
        """Batched high-res lossless PNG Thinking scout queries (reasoning_effort='low', temp=0.6)."""
        payload = json.dumps(
            {
                "game": game,
                "scale": int(scale),
                "clips_b64": [[encode_rgb_b64(im, png=True) for im in clip] for clip in clips],
                "labels_list": labels_list,
                "notes": notes,
                "memories": memories or [""] * len(clips),
                "playbook": str(playbook),
            }
        ).encode("utf-8")
        req = urllib.request.Request(f"{self.url}/think_steer", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.loads(r.read().decode("utf-8"))
        return res["labels"], float(res["dt_s"])

    def judge_episodes_symmetric(
        self,
        game: str,
        pairs: list[tuple[list[np.ndarray], list[np.ndarray]]],
        meta_pairs: list[tuple[str, str]],
        goal: str = "",
        scale: int = 1,
        timeout: float = 300.0,
    ) -> tuple[list[dict], float]:
        """Symmetric (A, B) + (B, A) Whole-Episode High-Res Thinking Tournament Judge."""
        payload = json.dumps(
            {
                "game": game,
                "scale": int(scale),
                "goal": str(goal),
                "meta_pairs": [[str(a), str(b)] for a, b in meta_pairs],
                "pairs_b64": [
                    [[encode_rgb_b64(im, png=True) for im in ca], [encode_rgb_b64(im, png=True) for im in cb]]
                    for ca, cb in pairs
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(f"{self.url}/judge_episodes", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.loads(r.read().decode("utf-8"))
        return res["results"], float(res["dt_s"])

    def debrief_champions(
        self,
        game: str,
        strips: list[list[np.ndarray]],
        metas: list[str],
        prev_playbook: str = "",
        goal: str = "",
        scale: int = 1,
        timeout: float = 120.0,
    ) -> tuple[str, float]:
        """Update concise verified tactical playbook from Top-2 Champion high-res chronological strips."""
        payload = json.dumps(
            {
                "game": game,
                "scale": int(scale),
                "goal": str(goal),
                "prev_playbook": str(prev_playbook),
                "metas": [str(m) for m in metas],
                "strips_b64": [[encode_rgb_b64(im, png=True) for im in st] for st in strips],
            }
        ).encode("utf-8")
        req = urllib.request.Request(f"{self.url}/debrief", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.loads(r.read().decode("utf-8"))
        return str(res.get("playbook", "")), float(res.get("dt_s", 0.0))

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.proc = None
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None


def serve(port: int, model_id: str, gpu_mem: float = 0.85):
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=model_id,
        enforce_eager=True,
        gpu_memory_utilization=gpu_mem,
        max_model_len=8192,
        limit_mm_per_prompt={"image": 8},
    )
    tok = llm.get_tokenizer()
    sp_steer = SamplingParams(temperature=0.0, max_tokens=110)
    sp_pair = SamplingParams(temperature=0.0, max_tokens=110)
    lock = threading.Lock()
    prompt_cache: dict[tuple[str, str], tuple[str, list[str]]] = {}
    print(f"[s2_mind] Loaded {model_id} in {time.perf_counter() - t0:.1f}s on port {port}", flush=True)

    def _apply(msgs):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def get_steer_tmpl(game: str, note: str):
        key = ("steer", game)
        if key not in prompt_cache:
            cfg = load_cfg(game)
            prompt_cache[key] = (build_steer_prompt(game), list(cfg["action_buttons"]))
        sys_p, allowed = prompt_cache[key]
        tail = f"Context: {note}\nJSON only." if note else "JSON only."
        msgs = [
            {"role": "system", "content": sys_p},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "image"},
                    {"type": "text", "text": tail},
                ],
            },
        ]
        return _apply(msgs), allowed

    def get_pair_tmpl(game: str, goal: str = ""):
        key = ("pair", game, goal)
        if key not in prompt_cache:
            sys_p = build_pair_prompt(game)
            tail = f"ACTIVE LEVEL OBJECTIVE (read from game screen): {goal}\nJSON only." if goal else "JSON only."
            msgs = [
                {"role": "system", "content": sys_p},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Clip A:"},
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "text", "text": "Clip B:"},
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "text", "text": tail},
                    ],
                },
            ]
            prompt_cache[key] = (_apply(msgs), [])
        return prompt_cache[key][0]

    def get_goal_tmpl(game: str, n_im: int):
        key = ("goal", game, n_im)
        if key not in prompt_cache:
            sys_p = build_goal_prompt(game)
            content = [{"type": "image"} for _ in range(n_im)] + [{"type": "text", "text": "JSON only."}]
            msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": content}]
            prompt_cache[key] = (_apply(msgs), [])
        return prompt_cache[key][0]

    def _dec(b64: str, scale: int) -> Image.Image:
        im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        if scale > 1:
            im = im.resize((im.width * scale, im.height * scale), Image.Resampling.BILINEAR)
        return im

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, obj: dict):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "model": model_id})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                game = body["game"]
                scale = int(body.get("scale", 2))

                if self.path == "/steer":
                    clips_b64 = body["clips_b64"]
                    notes = body.get("notes") or [""] * len(clips_b64)
                    reqs, allowed = [], []
                    for clip, note in zip(clips_b64, notes):
                        tmpl, allowed = get_steer_tmpl(game, str(note))
                        ims = [_dec(b64, scale) for b64 in clip]
                        while len(ims) < 3:
                            ims.insert(0, ims[0])
                        reqs.append({"prompt": tmpl, "multi_modal_data": {"image": ims[-3:]}})
                    t1 = time.perf_counter()
                    with lock:
                        outs = llm.generate(reqs, sp_steer, use_tqdm=False)
                    dt = time.perf_counter() - t1
                    labels = [parse_steer_json(o.outputs[0].text, allowed) for o in outs]
                    self._send(200, {"labels": labels, "dt_s": round(dt, 3)})
                    return

                if self.path == "/read_goal":
                    frames_b64 = body["frames_b64"]
                    ims = [_dec(x, scale) for x in frames_b64[:3]]
                    tmpl = get_goal_tmpl(game, len(ims))
                    t1 = time.perf_counter()
                    with lock:
                        outs = llm.generate([{"prompt": tmpl, "multi_modal_data": {"image": ims}}], sp_pair, use_tqdm=False)
                    dt = time.perf_counter() - t1
                    self._send(200, {"goal": parse_goal_json(outs[0].outputs[0].text), "dt_s": round(dt, 3)})
                    return

                if self.path == "/pairs":
                    pairs_b64 = body["pairs_b64"]
                    goals = body.get("goals") or [""] * len(pairs_b64)
                    reqs = []
                    for (ca_b64, cb_b64), goal in zip(pairs_b64, goals):
                        tmpl = get_pair_tmpl(game, str(goal))
                        ia = [_dec(x, scale) for x in ca_b64]
                        ib = [_dec(x, scale) for x in cb_b64]
                        while len(ia) < 3:
                            ia.insert(0, ia[0])
                        while len(ib) < 3:
                            ib.insert(0, ib[0])
                        ia, ib = ia[-3:], ib[-3:]
                        reqs.append({"prompt": tmpl, "multi_modal_data": {"image": ia + ib}})
                        reqs.append({"prompt": tmpl, "multi_modal_data": {"image": ib + ia}})
                    t1 = time.perf_counter()
                    with lock:
                        outs = llm.generate(reqs, sp_pair, use_tqdm=False)
                    dt = time.perf_counter() - t1
                    results = []
                    for i in range(len(pairs_b64)):
                        fwd = parse_pair_json(outs[2 * i].outputs[0].text)
                        rev = parse_pair_json(outs[2 * i + 1].outputs[0].text)
                        results.append(symmetric_consensus(fwd, rev))
                    self._send(200, {"results": results, "dt_s": round(dt, 3)})
                    return

                self._send(404, {"error": "not found"})
            except Exception as exc:
                self._send(400, {"error": str(exc)})

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def serve_openai(port: int, model_id: str, openai_url: str, max_workers: int = 16):
    """Serve S2Mind (/steer, /pairs, /read_goal) over a local OpenAI-compatible VLM server (e.g. SGLang Qwen4)."""
    base_url = openai_url.rstrip("/")
    pool = ThreadPoolExecutor(max_workers=int(max_workers))
    cfg_cache: dict[str, tuple[str, str, str, list[str]]] = {}
    print(f"[s2_mind] Proxying {model_id} via {base_url} on port {port} (workers={max_workers})", flush=True)

    def get_prompts(game: str):
        if game not in cfg_cache:
            cfg = load_cfg(game)
            cfg_cache[game] = (
                build_steer_prompt(game),
                build_pair_prompt(game),
                build_goal_prompt(game),
                build_correct_prompt(game),
                build_think_scout_prompt(game),
                build_episode_judge_prompt(game),
                build_debrief_prompt(game),
                list(cfg["action_buttons"]),
            )
        return cfg_cache[game]

    def _upscale_b64(b64: str, scale: int) -> str:
        if scale <= 1:
            return b64
        im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        # Cap Lanczos upscale at ~720px wide so native 480x360 stays ultra-crisp PNG without bloat
        tw = min(720, im.width * scale)
        th = max(1, int(round(im.height * (tw / float(im.width)))))
        if tw != im.width:
            im = im.resize((tw, th), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", compress_level=1)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _call_one(msgs: list[dict], max_tokens: int = 128, think: bool = False) -> str:
        if think:
            body_d = {
                "model": model_id,
                "messages": msgs,
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "max_tokens": int(max_tokens),
                "chat_template_kwargs": {"reasoning_effort": "low"},
            }
        else:
            body_d = {
                "model": model_id,
                "messages": msgs,
                "temperature": 0.0,
                "max_tokens": int(max_tokens),
                "chat_template_kwargs": {"enable_thinking": False},
            }
        payload = json.dumps(body_d).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        )
        with urllib.request.urlopen(req, timeout=180.0) as r:
            res = json.loads(r.read().decode("utf-8"))
        msg = res["choices"][0]["message"]
        return str(msg.get("content") or msg.get("reasoning_content") or "")

    def _im_part(b64: str) -> dict:
        mime = "image/png" if b64.startswith("iVBOR") else "image/jpeg"
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, obj: dict):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "model": model_id, "backend": base_url})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                game = body["game"]
                scale = int(body.get("scale", 2))
                sys_steer, sys_pair, sys_goal, sys_corr, sys_tsteer, sys_epj, sys_deb, allowed = get_prompts(game)

                if self.path == "/think_steer":
                    clips_b64 = body["clips_b64"]
                    labels_list = body.get("labels_list") or [[] for _ in clips_b64]
                    notes = body.get("notes") or [""] * len(clips_b64)
                    memories = body.get("memories") or [""] * len(clips_b64)
                    playbook = str(body.get("playbook", "")).strip()
                    pb_line = f"Verified Playbook:\n{playbook}\n" if playbook else ""
                    msg_list = []
                    for clip, lbs, note, mem in zip(clips_b64, labels_list, notes, memories):
                        ims = [_upscale_b64(x, scale) for x in clip]
                        content = []
                        for k, im_b64 in enumerate(ims):
                            lb_k = lbs[k] if k < len(lbs) else f"frame {k + 1}"
                            content.append({"type": "text", "text": f"[{lb_k}]"})
                            content.append(_im_part(im_b64))
                        tail = (
                            f"{pb_line}Episode Memory: {mem or '(none)'}\n"
                            f"Perception: {note}\n"
                            "Think briefly (2-4 sentences), then output compact JSON only."
                        )
                        content.append({"type": "text", "text": tail})
                        msg_list.append([{"role": "system", "content": sys_tsteer}, {"role": "user", "content": content}])
                    t1 = time.perf_counter()
                    texts = list(pool.map(lambda m: _call_one(m, 1024, think=True), msg_list))
                    dt = time.perf_counter() - t1
                    out_labels = []
                    for tx in texts:
                        p_j = parse_steer_json(tx, allowed)
                        raw_j = _extract_json(tx) or {}
                        p_j["mem"] = str(raw_j.get("mem", "")).strip()[:100]
                        out_labels.append(p_j)
                    self._send(200, {"labels": out_labels, "dt_s": round(dt, 3)})
                    return

                if self.path == "/judge_episodes":
                    pairs_b64 = body["pairs_b64"]
                    meta_pairs = body.get("meta_pairs") or [["", ""]] * len(pairs_b64)
                    goal = str(body.get("goal", "")).strip()
                    g_line = f"ACTIVE LEVEL OBJECTIVE (read from screen): {goal}\n" if goal else ""
                    msg_list = []
                    for (ca_b64, cb_b64), (ma, mb) in zip(pairs_b64, meta_pairs):
                        ia = [_upscale_b64(x, scale) for x in ca_b64]
                        ib = [_upscale_b64(x, scale) for x in cb_b64]
                        c_fwd = (
                            [{"type": "text", "text": f"Episode A (Start -> Peak) [{ma}]:"}]
                            + [_im_part(x) for x in ia]
                            + [{"type": "text", "text": f"Episode B (Start -> Peak) [{mb}]:"}]
                            + [_im_part(x) for x in ib]
                            + [{"type": "text", "text": f"{g_line}Which episode achieved GREATER progress toward winning? Brief reasoning, then JSON only."}]
                        )
                        c_rev = (
                            [{"type": "text", "text": f"Episode A (Start -> Peak) [{mb}]:"}]
                            + [_im_part(x) for x in ib]
                            + [{"type": "text", "text": f"Episode B (Start -> Peak) [{ma}]:"}]
                            + [_im_part(x) for x in ia]
                            + [{"type": "text", "text": f"{g_line}Which episode achieved GREATER progress toward winning? Brief reasoning, then JSON only."}]
                        )
                        msg_list.append([{"role": "system", "content": sys_epj}, {"role": "user", "content": c_fwd}])
                        msg_list.append([{"role": "system", "content": sys_epj}, {"role": "user", "content": c_rev}])
                    t1 = time.perf_counter()
                    texts = list(pool.map(lambda m: _call_one(m, 1024, think=True), msg_list))
                    dt = time.perf_counter() - t1
                    results = []
                    for i in range(len(pairs_b64)):
                        fwd = parse_pair_json(texts[2 * i])
                        rev = parse_pair_json(texts[2 * i + 1])
                        cons = symmetric_consensus(fwd, rev)
                        cons["why"] = fwd.get("why") or rev.get("why") or ""
                        results.append(cons)
                    self._send(200, {"results": results, "dt_s": round(dt, 3)})
                    return

                if self.path == "/debrief":
                    strips_b64 = body["strips_b64"]
                    metas = body.get("metas") or [""] * len(strips_b64)
                    prev_pb = str(body.get("prev_playbook", "")).strip()
                    goal = str(body.get("goal", "")).strip()
                    content = []
                    for k, (st, mt) in enumerate(zip(strips_b64[:2], metas[:2])):
                        content.append({"type": "text", "text": f"Top Champion Episode #{k + 1} ({mt}):"})
                        for im_b64 in st:
                            content.append(_im_part(_upscale_b64(im_b64, scale)))
                    content.append(
                        {
                            "type": "text",
                            "text": (
                                f"ACTIVE OBJECTIVE: {goal or '(explore & advance)'}\n"
                                f"PREVIOUS PLAYBOOK:\n{prev_pb or '(none yet)'}\n"
                                "Update the concise 5-bullet Verified Tactical Playbook. JSON only."
                            ),
                        }
                    )
                    t1 = time.perf_counter()
                    tx = _call_one([{"role": "system", "content": sys_deb}, {"role": "user", "content": content}], 1200, think=True)
                    dt = time.perf_counter() - t1
                    raw = _extract_json(tx) or {}
                    pb = str(raw.get("playbook", "")).strip()[:600] or prev_pb
                    self._send(200, {"playbook": pb, "dt_s": round(dt, 3)})
                    return

                if self.path == "/correct":
                    clips_b64 = body["clips_b64"]
                    notes = body.get("notes") or [""] * len(clips_b64)
                    msg_list = []
                    for clip, note in zip(clips_b64, notes):
                        ims = [_upscale_b64(x, scale) for x in clip]
                        while len(ims) < 3:
                            ims.insert(0, ims[0])
                        content = [
                            {"type": "text", "text": "Frame 1 (BEFORE):"},
                            _im_part(ims[-3]),
                            {"type": "text", "text": "Frame 2 (DECISION + red crosshair):"},
                            _im_part(ims[-2]),
                            {"type": "text", "text": "Frame 3 (RESULT 2s LATER):"},
                            _im_part(ims[-1]),
                            {"type": "text", "text": f"{note}\nJSON only."},
                        ]
                        msg_list.append([{"role": "system", "content": sys_corr}, {"role": "user", "content": content}])
                    t1 = time.perf_counter()
                    texts = list(pool.map(lambda m: _call_one(m, 140), msg_list))
                    dt = time.perf_counter() - t1
                    labels = [parse_steer_json(tx, allowed) for tx in texts]
                    self._send(200, {"labels": labels, "dt_s": round(dt, 3)})
                    return

                if self.path == "/steer":
                    clips_b64 = body["clips_b64"]
                    notes = body.get("notes") or [""] * len(clips_b64)
                    msg_list = []
                    for clip, note in zip(clips_b64, notes):
                        ims = [_upscale_b64(x, scale) for x in clip]
                        while len(ims) < 3:
                            ims.insert(0, ims[0])
                        tail = f"Context: {note}\nJSON only." if note else "JSON only."
                        content = [_im_part(x) for x in ims[-3:]] + [{"type": "text", "text": tail}]
                        msg_list.append([{"role": "system", "content": sys_steer}, {"role": "user", "content": content}])
                    t1 = time.perf_counter()
                    texts = list(pool.map(lambda m: _call_one(m, 110), msg_list))
                    dt = time.perf_counter() - t1
                    labels = [parse_steer_json(tx, allowed) for tx in texts]
                    self._send(200, {"labels": labels, "dt_s": round(dt, 3)})
                    return

                if self.path == "/read_goal":
                    frames_b64 = [_upscale_b64(x, scale) for x in body["frames_b64"][:3]]
                    content = [_im_part(x) for x in frames_b64] + [{"type": "text", "text": "JSON only."}]
                    t1 = time.perf_counter()
                    tx = _call_one([{"role": "system", "content": sys_goal}, {"role": "user", "content": content}], 80)
                    dt = time.perf_counter() - t1
                    self._send(200, {"goal": parse_goal_json(tx), "dt_s": round(dt, 3)})
                    return

                if self.path == "/pairs":
                    pairs_b64 = body["pairs_b64"]
                    goals = body.get("goals") or [""] * len(pairs_b64)
                    metas = body.get("metas") or [["", ""]] * len(pairs_b64)
                    msg_list = []
                    for (ca_b64, cb_b64), goal, (ma, mb) in zip(pairs_b64, goals, metas):
                        ia = [_upscale_b64(x, scale) for x in ca_b64]
                        ib = [_upscale_b64(x, scale) for x in cb_b64]
                        while len(ia) < 3:
                            ia.insert(0, ia[0])
                        while len(ib) < 3:
                            ib.insert(0, ib[0])
                        ia, ib = ia[-3:], ib[-3:]
                        g_s = str(goal or "").strip()
                        tail = (
                            f"Note: ONLY if a clip is visibly inside an active course/stage (per manual HUD), "
                            f"evaluate its progress toward: {g_s}.\nOutput JSON only."
                            if g_s
                            else "Output JSON only."
                        )
                        la = f"Clip A ({ma}):" if ma else "Clip A:"
                        lb = f"Clip B ({mb}):" if mb else "Clip B:"
                        la_r = f"Clip A ({mb}):" if mb else "Clip A:"
                        lb_r = f"Clip B ({ma}):" if ma else "Clip B:"
                        c_fwd = (
                            [{"type": "text", "text": la}]
                            + [_im_part(x) for x in ia]
                            + [{"type": "text", "text": lb}]
                            + [_im_part(x) for x in ib]
                            + [{"type": "text", "text": tail}]
                        )
                        c_rev = (
                            [{"type": "text", "text": la_r}]
                            + [_im_part(x) for x in ib]
                            + [{"type": "text", "text": lb_r}]
                            + [_im_part(x) for x in ia]
                            + [{"type": "text", "text": tail}]
                        )
                        msg_list.append([{"role": "system", "content": sys_pair}, {"role": "user", "content": c_fwd}])
                        msg_list.append([{"role": "system", "content": sys_pair}, {"role": "user", "content": c_rev}])
                    t1 = time.perf_counter()
                    texts = list(pool.map(lambda m: _call_one(m, 220, think=False), msg_list))
                    dt = time.perf_counter() - t1
                    results = []
                    for i in range(len(pairs_b64)):
                        fwd = parse_pair_json(texts[2 * i])
                        rev = parse_pair_json(texts[2 * i + 1])
                        cons = symmetric_consensus(fwd, rev)
                        cons["why"] = fwd.get("why") or rev.get("why") or ""
                        results.append(cons)
                    self._send(200, {"results": results, "dt_s": round(dt, 3)})
                    return

                self._send(404, {"error": "not found"})
            except Exception as exc:
                self._send(400, {"error": str(exc)})

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        pool.shutdown(wait=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--openai-url", default="", help="Optional local OpenAI-compatible VLM backend URL (e.g. http://127.0.0.1:8792/v1)")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    if a.openai_url:
        serve_openai(a.port, a.model, a.openai_url, max_workers=a.workers)
    else:
        serve(a.port, a.model, a.gpu_mem)


if __name__ == "__main__":
    main()
