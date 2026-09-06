"""The SM64 gym: N native instances behind one fleet interface.

Every instance is a hidden pixel build with savestates and TELEMv1
telemetry. Frames go to the body, telemetry goes to the coach and the
reward programs. Boot from power-on replays the declarative
boot record (menus + intro) - the one scripted sequence allowed - and the
resulting playable state is the root of every archive.

Two stepping modes, because the emulator is ~15x faster than its frame
readback on this box:
  * ``step``        sighted: ACTFRAME, frames + telemetry (practice, eval)
  * ``step_blind``  blind: STEP with rendering muted, telemetry only
                    (Go-Explore discovery; thumbnails captured lazily)
All instances capture at one size (default 240x90: the hidden window's
minimum width, and a wide field of view at a small readback cost); frames
are area-resampled to the body's 160x90.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from sm64rl.artifacts import NativeArtifacts
from sm64rl.backend2 import NativeProcessBatchLease, Sm64Process
from sm64rl.env.telemetry import parse_telem_v1

from agent import actions as A
from agent.gamespec import GameSpec
from agent.measure import SM64_MEASURE, in_world, invalid_measure, measure_from_telem, summarize

REPO = Path(__file__).resolve().parents[2]
DEFAULT_BOOT = REPO / "configs" / "boot" / "sm64_menu_v1.yaml"
NATIVE_HZ = 30
A_BUTTON_MASK = 0x8000
POLICY_HW = (90, 160)

SM64_SPEC = GameSpec(
    name="sm64",
    actions=A.N64_ACTIONS,
    measure=SM64_MEASURE,
    frames_per_decision=3,
    policy_hw=POLICY_HW,
    tier="A",
    notes="native port; telemetry place x/y/z; savestates; blind stepping available",
    camera="third_person",
    hfov_deg=70.0,           # sealed probe (rec2): the far field shifts 114 px per radian at 160 px wide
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


@dataclass
class StepResult:
    frames: np.ndarray            # (n, 90, 160, 3) uint8 policy resolution
    measures: list[dict]
    restarted: list[bool] = field(default_factory=list)
    hi0: np.ndarray | None = None  # instance 0 at its capture resolution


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
        self.last_rich: dict | None = None
        self.crashes = 0
        self.render_on = True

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
            allowed_commands=None,
            strict_pixels=False,
            pixels=True,
            exclusive=False,
            environment_seed=(f.seed * 1000 + self.idx + 7919 * self.generation) & 0xFFFFFFFF,
            telemetry=True,
            framebuffer_size=self.capture,
        )
        self.proc.start()
        self.generation += 1
        self.render_on = True

    # -- wire ----------------------------------------------------------
    def _accept_frame(self, reply) -> None:
        self.last_hi = np.array(reply.frame, copy=True)
        self.last_frame = to_policy_res(self.last_hi)
        self.last_measure = measure_from_telem(parse_telem_v1(reply.telemetry))

    def act(self, sx: int, sy: int, buttons: int, repeat: int) -> None:
        assert self.proc is not None
        self.set_render(True)
        self._accept_frame(self.proc.act_frame(sx, sy, buttons, repeat))

    def send(self, sx: int, sy: int, buttons: int, repeat: int) -> None:
        assert self.proc is not None
        self.set_render(True)
        self.proc.send_act_frame(sx, sy, buttons, repeat)

    def recv(self) -> None:
        assert self.proc is not None
        self._accept_frame(self.proc.recv_frame())

    def step_blind(self, sx: int, sy: int, buttons: int, repeat: int) -> None:
        """STEP with rendering muted: telemetry only, no frame."""
        assert self.proc is not None
        self.set_render(False)
        p = self.proc
        p._send(f"STEP {sx} {sy} {buttons} {repeat}")
        p._take_pending(path="step_blind")
        reply = p._read_json(allow_error=True)
        tail = p._read_exact(p._native_telem_bytes, path="TELEMv1 STEP tail")
        p._raise_bridge_reply_error(reply)
        self.last_measure = measure_from_telem(parse_telem_v1(tail))

    def set_render(self, on: bool) -> None:
        if self.render_on == bool(on):
            return
        assert self.proc is not None
        self.last_rich = self.proc.set_render(bool(on))
        self.render_on = bool(on)

    def observe_rich(self) -> dict:
        assert self.proc is not None
        self.last_rich = self.proc.observe()
        return self.last_rich

    def snapshot(self) -> np.ndarray:
        """One rendered frame of the current state (policy res)."""
        self.act(0, 0, 0, 1)
        return self.last_frame

    def save(self) -> bytes:
        assert self.proc is not None
        return self.proc.save_blob()

    def load(self, blob: bytes) -> None:
        assert self.proc is not None
        self.proc.load_blob(blob)
        if self.render_on:
            self.act(0, 0, 0, 1)
        else:
            self.step_blind(0, 0, 0, 1)

    def close(self) -> None:
        p, self.proc = self.proc, None
        if p is not None:
            try:
                p.close()
            except Exception:
                pass


class Sm64Fleet:
    """N instances, pipelined stepping, savestates, boot from power-on."""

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
        art = arts.require("pix", pixels=True, savestate=True, realtime=True,
                           telemetry="TELEMv1", telem_bytes=24, seed_handshake=True)
        self.executable = art.path
        self.native_sha256 = art.sha256
        self._lease = NativeProcessBatchLease()
        self._pool = ThreadPoolExecutor(max_workers=max(4, self.n))
        self.inst = [_Instance(self, i, self.hi_capture if i == 0 else self.capture)
                     for i in range(self.n)]
        self.boot_blob: bytes | None = None
        self.boot_measure: dict | None = None
        self.boot_frame: np.ndarray | None = None
        self.steps = 0
        self.blind_steps = 0

    # -- lifecycle -----------------------------------------------------
    def start(self) -> "Sm64Fleet":
        self._lease.acquire()
        t0 = time.time()
        self.log(f"fleet: starting {self.n} instances (policy {self.capture}, eye {self.hi_capture})")
        list(self._pool.map(lambda i: i.start(), self.inst))
        self.log(f"fleet: processes up in {time.time() - t0:.1f}s; replaying boot record")
        t1 = time.time()
        list(self._pool.map(self._boot_one, self.inst))
        bad = [i.idx for i in self.inst if not in_world(i.last_measure)]
        if bad:
            for b in bad:
                self._dump_png(self.inst[b].last_hi, self.run_dir / f"boot_fail_i{b:02d}.png")
                self.log(f"fleet: instance {b} boot verification failed: {summarize(self.inst[b].last_measure)}")
            raise RuntimeError(f"boot verification failed on instances {bad}")
        self.boot_blob = self.inst[0].save()
        self.boot_measure = dict(self.inst[0].last_measure)
        self.boot_frame = self.inst[0].last_frame.copy()
        self.log(
            f"fleet: booted in {time.time() - t1:.1f}s; root = {summarize(self.boot_measure)}; "
            f"savestate {len(self.boot_blob) / 1e6:.1f} MB"
        )
        return self

    def _boot_one(self, inst: _Instance) -> None:
        rec = yaml.safe_load(self.boot_record.read_text(encoding="utf-8"))
        for step in rec["steps"]:
            a = step["action"]
            for _ in range(int(step.get("repeat", 1))):
                inst.act(_axis(a["stick"][0]), _axis(a["stick"][1]), int(a["buttons"]), int(a["chunk_len"]))
        for _ in range(120):
            if in_world(inst.last_measure) and not inst.last_measure["paused"]:
                break
            inst.act(0, 0, 0, 3)
        # the intro dialog gates on A; then a neutral dwell so the root
        # state is a steady, playable frame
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

    def _recover(self, errors: dict[int, Exception]) -> list[bool]:
        restarted = [False] * self.n
        for i, err in errors.items():
            self.log(f"fleet: instance {i} failed ({type(err).__name__}: {err}); restarting")
            self._restart(i)
            restarted[i] = True
        return restarted

    def step(self, actions: np.ndarray, frames_per_decision: int | None = None) -> StepResult:
        """Sighted step: frames + telemetry for every instance."""
        actions = np.asarray(actions, dtype=np.int64)
        assert actions.shape == (self.n, A.N_HEADS), actions.shape
        fpd = self.fpd if frames_per_decision is None else int(frames_per_decision)
        natives = [A.to_native(actions[i]) for i in range(self.n)]
        errors = self._run_all(lambda i: self.inst[i].send(*natives[i], fpd))
        errors.update(self._run_all(lambda i: None if i in errors else self.inst[i].recv()))
        restarted = self._recover(errors)
        self.steps += 1
        return self._result(restarted)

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
        restarted = self._recover(errors)
        self.steps += 1
        return self._result(restarted)

    def step_blind(self, actions: np.ndarray, frames_per_decision: int | None = None) -> tuple[list[dict], list[bool]]:
        """Blind step: telemetry only, rendering muted. ~15x faster."""
        actions = np.asarray(actions, dtype=np.int64)
        assert actions.shape == (self.n, A.N_HEADS), actions.shape
        fpd = self.fpd if frames_per_decision is None else int(frames_per_decision)
        natives = [A.to_native(actions[i]) for i in range(self.n)]
        errors = self._run_all(lambda i: self.inst[i].step_blind(*natives[i], fpd))
        restarted = self._recover(errors)
        self.blind_steps += 1
        return [dict(i.last_measure) for i in self.inst], restarted

    def step_subset(self, ids: list[int], actions: np.ndarray, blind: bool = True) -> None:
        """Advance only some instances (input replay restores a few at a time);
        blind where possible, the others keep their state."""
        ids = [int(i) for i in ids]
        actions = np.asarray(actions, dtype=np.int64)
        natives = {i: A.to_native(actions[k]) for k, i in enumerate(ids)}
        errors: dict[int, Exception] = {}

        def one(i: int):
            try:
                if blind:
                    self.inst[i].step_blind(*natives[i], self.fpd)
                else:
                    self.inst[i].send(*natives[i], self.fpd)
                    self.inst[i].recv()
            except Exception as e:  # noqa: BLE001
                errors[i] = e
        list(self._pool.map(one, ids))
        if errors:
            self._recover(errors)

    def _restart(self, i: int) -> None:
        inst = self.inst[i]
        inst.crashes += 1
        inst.close()
        inst.start()
        self._boot_one(inst)
        if self.boot_blob is not None:
            inst.load(self.boot_blob)

    def _result(self, restarted: list[bool]) -> StepResult:
        frames = np.stack([i.last_frame for i in self.inst])
        return StepResult(frames=frames, measures=[dict(i.last_measure) for i in self.inst],
                          restarted=restarted, hi0=self.inst[0].last_hi)

    def observe(self) -> StepResult:
        """Last sighted frames (instances that are blind get a fresh snapshot)."""
        self._run_all(lambda i: None if self.inst[i].render_on and self.inst[i].last_frame is not None
                      else self.inst[i].snapshot())
        return self._result([False] * self.n)

    def measures(self) -> list[dict]:
        return [dict(i.last_measure) for i in self.inst]

    def current(self, i: int) -> tuple[np.ndarray, dict]:
        """Latest sighted frame and measure of one instance (snapshots if blind)."""
        inst = self.inst[i]
        if inst.last_frame is None or not inst.render_on:
            inst.snapshot()
        return inst.last_frame, dict(inst.last_measure)

    def snapshot(self, i: int) -> np.ndarray:
        return self.inst[i].snapshot()

    def observe_rich(self, i: int) -> dict:
        return self.inst[i].observe_rich()

    def set_render(self, on: bool) -> None:
        self._run_all(lambda i: self.inst[i].set_render(on))

    # -- savestates ----------------------------------------------------
    def save(self, i: int) -> bytes:
        return self.inst[i].save()

    def load(self, i: int, blob: bytes) -> None:
        try:
            self.inst[i].load(blob)
        except Exception as e:  # noqa: BLE001
            self.log(f"fleet: load on instance {i} failed ({e}); restarting")
            self._restart(i)
            self.inst[i].load(blob)

    def restart(self, ids) -> None:
        """The game's own restart: the power-on state the boot record reaches.
        (A platform without savestates would reboot here; the emulator loads it.)"""
        self.load_many([(int(i), self.boot_blob) for i in ids])

    def load_many(self, pairs: list[tuple[int, bytes]]) -> None:
        list(self._pool.map(lambda p: self.load(p[0], p[1]), pairs))

    # -- misc ----------------------------------------------------------
    @staticmethod
    def _dump_png(frame: np.ndarray | None, path: Path) -> None:
        if frame is None:
            return
        from PIL import Image
        Image.fromarray(frame).save(path)


__all__ = ["Sm64Fleet", "SM64_SPEC", "StepResult", "downsample2", "to_policy_res", "DEFAULT_BOOT", "NATIVE_HZ", "POLICY_HW"]
