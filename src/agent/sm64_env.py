"""Continuous SM64 lives through the strict pixel/controller native build.

The adapter replays menus and intro from power-on, then advances only by
controller input. A native failure ends the run; it cannot restore or restart
a life. TELEMv1 is retained only for the owner's sealed scoreboard.
Captured frames are area-resampled to the body's 160x90.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from sm64rl.artifacts import NativeArtifacts
from sm64rl.backend2 import NativeProcessBatchLease, Sm64Process
from sm64rl.env.telemetry import parse_telem_v1

from agent import actions as A
from agent.gamespec import GameSpec, Program, StepResult
from agent.measure import SM64_MEASURE, invalid_measure, measure_from_telem

REPO = Path(__file__).resolve().parents[2]
DEFAULT_BOOT = REPO / "configs" / "boot" / "sm64_menu_v1.yaml"
NATIVE_HZ = 30
A_BUTTON_MASK = 0x8000
POLICY_HW = (90, 160)

SM64_SPEC = GameSpec(
    name="sm64",
    actions=A.N64_ACTIONS,
    measure=SM64_MEASURE,
    brief="Super Mario 64 on a Nintendo 64. The controlled character is Mario, seen from behind by a camera that "
          "follows him. Progress means collecting Power Stars, won inside the worlds behind the castle's paintings. "
          "Controls: the stick moves Mario relative to the camera; A jumps (again in the air for a higher jump); B "
          "punches, dives, picks things up and throws them; Z crouches; the C buttons turn the camera; a dialog, a "
          "sign or a menu advances with A. Doors open when Mario walks into them; a painting is entered by jumping "
          "into it; water is swum in slowly and left by climbing onto a bank.",
    mission=(
        "Walk across the grounds, over the bridge, and into the castle's big front door.",
        "In the lobby, walk into the door on the left side, at ground level, nearest the entrance.",
        "In that room, run at the painting of a battlefield on the wall and jump into it.",
        "On the star-select screen press A to choose the first star.",
        "On the battlefield, follow the path that winds up the mountain to its summit.",
        "At the summit, walk up behind the giant Bob-omb king, press B to pick him up and B to throw him; three times.",
        "Touch the Power Star that appears.",
    ),
    programs=(
        Program("walk_into"),                       # a door, an opening: keep pushing until the scene changes
        Program("jump_into", "A", 12, hold=2),      # a painting: a running jump at it, again every 1.2 s
        Program("climb", "A", 30, hold=2),          # a slope, stairs: push, a jump now and then for a ledge
        Program("grab_throw", "B", 10, slow=True, approach="behind", judged=True),   # from its back: walk up (a run
                                                    # and B is a dive), pick up on contact, then throw; each throw is judged
        Program("press_button", "A", 3, push=False),
    ),
    reflexes={"dialog": Program("press_button", "A", 3, push=False), "menu": Program("press_button", "A", 3, push=False),
              "swimming": Program("swim", "A", 8)},
)


def _axis(v: float) -> int:
    return int(round(max(-1.0, min(1.0, float(v))) * 127.0))


def downsample2(frames: np.ndarray) -> np.ndarray:
    """(...,H,W,3) uint8 -> (...,H/2,W/2,3) uint8 box filter."""
    *lead, h, w, c = frames.shape
    f = frames.reshape(*lead, h // 2, 2, w // 2, 2, c).astype(np.uint16)
    return ((f.sum(axis=(-2, -4)) + 2) >> 2).astype(np.uint8)


def to_policy_res(frame: np.ndarray) -> np.ndarray:
    """Any capture size -> exact policy resolution (area resampling).

    The native hidden window does not honour every requested size (a 160x90
    request comes back 232x90 on Windows), so never assume the capture size:
    always resample to POLICY_HW so every instance feeds the body identically."""
    h, w = frame.shape[:2]
    if (h, w) == POLICY_HW:
        return frame
    if h == 2 * POLICY_HW[0] and w == 2 * POLICY_HW[1]:
        return downsample2(frame)
    import cv2
    return cv2.resize(frame, (POLICY_HW[1], POLICY_HW[0]), interpolation=cv2.INTER_AREA)


class _Instance:
    def __init__(self, fleet: "Sm64Fleet", idx: int, capture: tuple[int, int]) -> None:
        self.fleet = fleet
        self.idx = idx
        self.capture = capture
        self.proc: Sm64Process | None = None
        self.generation = 0
        self.last_hi: np.ndarray | None = None
        self.last_frame: np.ndarray | None = None
        self.last_measure: dict = invalid_measure()

    def start(self) -> None:
        f = self.fleet
        d = f.run_dir / "instances" / f"i{self.idx:02d}" / f"g{self.generation:03d}"
        d.mkdir(parents=True, exist_ok=True)
        self.proc = Sm64Process(
            d,
            executable=f.executable,
            headless=True,
            visible=(self.idx == 0 and f.show_window),
            fast=True,
            connect_timeout=f.connect_timeout,
            keep_dir=True,
            allowed_commands=frozenset({"ACTFRAME", "QUIT"}),
            strict_pixels=True,
            pixels=True,
            exclusive=False,
            environment_seed=(f.seed * 1000 + self.idx + 7919 * self.generation) & 0xFFFFFFFF,
            telemetry=True,
            framebuffer_size=self.capture,
        )
        self.proc.start()
        self.generation += 1

    # -- wire ----------------------------------------------------------
    def _accept_frame(self, reply) -> None:
        self.last_hi = np.array(reply.frame, copy=True)
        self.last_frame = to_policy_res(self.last_hi)
        self.last_measure = measure_from_telem(parse_telem_v1(reply.telemetry))

    def act(self, sx: int, sy: int, buttons: int, repeat: int) -> None:
        assert self.proc is not None
        self._accept_frame(self.proc.act_frame(sx, sy, buttons, repeat))

    def send(self, sx: int, sy: int, buttons: int, repeat: int) -> None:
        assert self.proc is not None
        self.proc.send_act_frame(sx, sy, buttons, repeat)

    def recv(self) -> None:
        assert self.proc is not None
        self._accept_frame(self.proc.recv_frame())

    def snapshot(self) -> np.ndarray:
        """One rendered frame of the current state (policy res)."""
        self.act(0, 0, 0, 1)
        return self.last_frame

    def close(self) -> None:
        p, self.proc = self.proc, None
        if p is not None:
            try:
                p.close()
            except Exception:
                pass


class Sm64Fleet:
    """N independent continuous lives, with pipelined pixel/controller stepping."""

    def __init__(
        self,
        n: int,
        run_dir: str | Path,
        *,
        capture: tuple[int, int] = (240, 90),
        hi_capture: tuple[int, int] | None = None,
        frames_per_decision: int = 3,
        boot_record: Path = DEFAULT_BOOT,
        seed: int = 0,
        connect_timeout: float = 90.0,
        show_window: bool = False,
        log: Callable[[str], None] = print,
    ) -> None:
        self.n = int(n)
        self.spec = SM64_SPEC
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.capture = (int(capture[0]), int(capture[1]))
        # One capture size for every instance: the body must see the same
        # field of view on all of them. The coach's looks are upscaled.
        self.hi_capture = self.capture if hi_capture is None else (int(hi_capture[0]), int(hi_capture[1]))
        self.policy_hw = POLICY_HW
        self.fpd = int(frames_per_decision)
        self.boot_record = Path(boot_record)
        self.seed = int(seed)
        self.connect_timeout = float(connect_timeout)
        self.show_window = bool(show_window)
        self.log = log
        arts = NativeArtifacts.load(REPO / "binaries")
        art = arts.require("strict", pixels=True, strict=True, savestate=False, realtime=True,
                           telemetry="TELEMv1", telem_bytes=24, seed_handshake=True)
        self.executable = art.path
        self.native_sha256 = art.sha256
        self._lease = NativeProcessBatchLease()
        self._pool = ThreadPoolExecutor(max_workers=max(4, self.n))
        self.inst = [_Instance(self, i, self.hi_capture if i == 0 else self.capture)
                     for i in range(self.n)]
        self.boot_frame: np.ndarray | None = None
        self.steps = 0
        self.blind_steps = 0

    # -- lifecycle -----------------------------------------------------
    def start(self) -> "Sm64Fleet":
        self._lease.acquire()
        t0 = time.time()
        self.log(f"fleet: starting {self.n} instances (policy {self.capture}, eye {self.hi_capture})")
        self._raise_failed(self._run_all(lambda i: self.inst[i].start()))
        self.log(f"fleet: processes up in {time.time() - t0:.1f}s; replaying boot record")
        t1 = time.time()
        self._raise_failed(self._run_all(lambda i: self._boot_one(self.inst[i])))
        self.boot_frame = self.inst[0].last_frame.copy()
        self.log(f"fleet: menu controller sequence completed in {time.time() - t1:.1f}s")
        return self

    def _boot_one(self, inst: _Instance) -> None:
        rec = yaml.safe_load(self.boot_record.read_text(encoding="utf-8"))
        for step in rec["steps"]:
            a = step["action"]
            for _ in range(int(step.get("repeat", 1))):
                inst.act(_axis(a["stick"][0]), _axis(a["stick"][1]), int(a["buttons"]), int(a["chunk_len"]))
        # Dismiss the intro dialog using controller input only. The boot
        # sequence never branches on telemetry or any other hidden state.
        for _ in range(3):
            inst.act(0, 0, A_BUTTON_MASK, 3)
            inst.act(0, 0, 0, 30)
        inst.act(0, 0, 0, 30)

    def close(self) -> None:
        for i in self.inst:
            i.close()
        self._pool.shutdown(wait=False)
        self._lease.close()

    def __enter__(self) -> "Sm64Fleet":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    # -- stepping ------------------------------------------------------
    def _run_all(self, fn) -> dict[int, Exception]:
        errors: dict[int, Exception] = {}

        def guarded(i: int):
            try:
                fn(i)
                return None
            except Exception as e:  # noqa: BLE001
                return e

        for i, err in enumerate(list(self._pool.map(guarded, range(self.n)))):
            if err is not None:
                errors[i] = err
        return errors

    def _raise_failed(self, errors: dict[int, Exception]) -> None:
        if errors:
            detail = "; ".join(f"instance {i}: {type(err).__name__}: {err}" for i, err in errors.items())
            self.close()
            raise RuntimeError(f"continuous life interrupted; native failure ({detail})") from next(iter(errors.values()))

    def step(self, actions: np.ndarray, frames_per_decision: int | None = None) -> StepResult:
        """Controller input to RGB observations. Evaluation uses measures() separately."""
        actions = np.asarray(actions, dtype=np.int64)
        assert actions.shape == (self.n, A.N_HEADS), actions.shape
        fpd = self.fpd if frames_per_decision is None else int(frames_per_decision)
        natives = [A.to_native(actions[i]) for i in range(self.n)]
        errors = self._run_all(lambda i: self.inst[i].send(*natives[i], fpd))
        errors.update(self._run_all(lambda i: None if i in errors else self.inst[i].recv()))
        self._raise_failed(errors)
        self.steps += 1
        return self._result()

    def step_async(self, actions: np.ndarray, frames_per_decision: int | None = None) -> None:
        """Send the actions and return at once; ``step_wait`` collects the frames. Lets the agent's
        GPU work for the current frame overlap the emulators' work on the next one."""
        actions = np.asarray(actions, dtype=np.int64)
        assert actions.shape == (self.n, A.N_HEADS), actions.shape
        fpd = self.fpd if frames_per_decision is None else int(frames_per_decision)
        natives = [A.to_native(actions[i]) for i in range(self.n)]
        self._pending_errors = self._run_all(lambda i: self.inst[i].send(*natives[i], fpd))

    def step_wait(self) -> StepResult:
        errors = dict(getattr(self, "_pending_errors", {}))
        errors.update(self._run_all(lambda i: None if i in errors else self.inst[i].recv()))
        self._pending_errors = {}
        self._raise_failed(errors)
        self.steps += 1
        return self._result()

    def step_blind(self, actions: np.ndarray, frames_per_decision: int | None = None) -> None:
        """Compatibility for observers discarding images; still uses strict ACTFRAME."""
        self.step(actions, frames_per_decision)
        self.blind_steps += 1

    def _result(self) -> StepResult:
        frames = np.stack([i.last_frame for i in self.inst])
        return StepResult(frames=frames, restarted=[False] * self.n, hi0=self.inst[0].last_hi,
                          full_frames=np.stack([i.last_hi for i in self.inst])
                          if all(i.last_hi.shape == self.inst[0].last_hi.shape for i in self.inst) else None)

    def observe(self) -> StepResult:
        """Last controller-produced frames; no game state query is issued."""
        self._raise_failed(self._run_all(lambda i: None if self.inst[i].last_frame is not None else self.inst[i].snapshot()))
        return self._result()

    def measures(self) -> list[dict]:
        """Owner evaluation only; never included in controller observations."""
        return [dict(i.last_measure) for i in self.inst]


__all__ = ["Sm64Fleet", "SM64_SPEC", "StepResult", "downsample2", "to_policy_res", "DEFAULT_BOOT", "NATIVE_HZ", "POLICY_HW"]
