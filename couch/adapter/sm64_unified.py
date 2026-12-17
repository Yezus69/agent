from __future__ import annotations

from pathlib import Path
import tempfile
import time
from typing import Sequence

import numpy as np

from couch.adapter.base import CELLS
from couch.adapter.env_proto import DomainEnv, EnvSpec
from couch.adapter.fleet import Fleet, TELEMS
from couch.adapter.sm64 import BUTTONS, MASKS, Sm64, stick_xy
from couch.adapter.sm64_process import STRICT_EXE
from couch.adapter.sm64_rt import RtGame
from couch.configs import load

SM64_ACTION_BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_DOWN", "R")
_BTN_COLS = np.array([1 + BUTTONS.index(b) for b in SM64_ACTION_BUTTONS], dtype=np.int64)
_BTN_MASKS = np.array([MASKS[BUTTONS.index(b)] for b in SM64_ACTION_BUTTONS], dtype=np.int64)
_START_MASK = int(MASKS[BUTTONS.index("START")])
_CELL_VECTORS = np.array(
    [[stick_xy(c)[0] / 127.0, stick_xy(c)[1] / 127.0] for c in range(CELLS)],
    dtype=np.float32,
)
DEFAULT_PREFIX = (15, 25)
DEFAULT_MAX_TICKS = 600


def cont_to_stick_cell(cont: np.ndarray) -> int:
    v = np.clip(np.asarray(cont, dtype=np.float32).reshape(2), -1.0, 1.0)
    return int(np.argmin(np.sum((_CELL_VECTORS - v) ** 2, axis=1)))


def cont_to_stick_cells(cont: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(cont, dtype=np.float32).reshape(-1, 2), -1.0, 1.0)
    d2 = np.sum((v[:, None, :] - _CELL_VECTORS[None, :, :]) ** 2, axis=-1)
    return np.argmin(d2, axis=1).astype(np.int64)


def make_spec(max_ticks: int = DEFAULT_MAX_TICKS) -> EnvSpec:
    return EnvSpec(
        name="sm64",
        cont_dim=2,
        btn_dim=len(SM64_ACTION_BUTTONS),
        action_labels=("stick_x", "stick_y", *SM64_ACTION_BUTTONS),
        brief=load("sm64")["brief"],
        max_ticks=int(max_ticks),
        hz=10.0,
    )


def _apply_prefix(sim: Sm64, seed: int, prefix: tuple[int, int]) -> None:
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    steps = int(rng.integers(prefix[0], prefix[1] + 1))
    for _ in range(steps):
        sx, sy = stick_xy(int(rng.integers(25)))
        pad = int(_BTN_MASKS @ rng.integers(2, size=len(_BTN_MASKS))) & ~_START_MASK
        sim._send(sx, sy, pad, sim.repeat)
        sim.get_frame()


def _info_from_row(row) -> dict:
    names = row.dtype.names or ()
    action = int(row["action"]) if "action" in names else 0
    raw_health = int(row["health"]) if "health" in names else 0
    flags = int(row["flags"])
    return {
        "level": int(row["level"]),
        "x": float(row["x"]),
        "y": float(row["y"]),
        "z": float(row["z"]),
        "coins": 0,
        "stars": int(row["stars"]),
        "health": max(0, raw_health >> 8),
        "dead": bool(flags & 2),
        "water": bool(action != 0 and (action & 0x1C0) == 0xC0),
    }


def _info_from_telem(telem: bytes) -> dict:
    row = np.frombuffer(telem, dtype=TELEMS[len(telem)])[0]
    return _info_from_row(row)


def _info_from_rt_meta(meta: dict) -> dict:
    action = int(meta["action"])
    raw_health = int(meta["health"])
    return {
        "level": int(meta["level"]),
        "x": float(meta["x"]),
        "y": float(meta["y"]),
        "z": float(meta["z"]),
        "coins": 0,
        "stars": int(meta["star_count"]),
        "health": max(0, raw_health >> 8),
        "dead": bool(int(meta["judge_flags"]) & 2),
        "water": bool(action != 0 and (action & 0x1C0) == 0xC0),
    }


class Sm64UnifiedEnv(DomainEnv):
    def __init__(
        self,
        run_dir: str | Path | None = None,
        gpu: int | None = 0,
        prefix: tuple[int, int] | None = DEFAULT_PREFIX,
        max_ticks: int = DEFAULT_MAX_TICKS,
        executable: Path = STRICT_EXE,
        framebuffer: tuple[int, int] = (320, 240),
    ) -> None:
        self.spec = make_spec(max_ticks)
        self._gpu = gpu
        self._prefix = prefix
        self._exe = Path(executable)
        self._framebuffer = (int(framebuffer[0]), int(framebuffer[1]))
        self._tmp = tempfile.TemporaryDirectory(prefix="sm64_unified_") if run_dir is None else None
        self._root = Path(self._tmp.name) if self._tmp is not None else Path(run_dir)
        self._sim: Sm64 | None = None
        self._episode = 0
        self._tick = 0
        self._closed = False
        self._full = np.zeros(15, dtype=np.int64)

    def reset(self, seed: int) -> np.ndarray:
        if self._closed:
            raise RuntimeError("Sm64UnifiedEnv is closed")
        if self._sim is not None:
            self._sim.close()
            self._sim = None
        s32 = int(seed) & 0xFFFFFFFF
        inst_dir = self._root / f"ep_{self._episode}_{s32}"
        self._episode += 1
        self._sim = Sm64(
            inst_dir,
            s32,
            executable=self._exe,
            framebuffer=self._framebuffer,
            tick_hz=10,
            visible=False,
            exclusive=False,
            gpu=self._gpu,
            legacy_boot=self._prefix is not None,
        )
        if self._prefix is not None:
            _apply_prefix(self._sim, s32, self._prefix)
        self._tick = 0
        return self._sim.frame.rgb.copy()

    def step(self, cont: np.ndarray, btn: np.ndarray) -> tuple[np.ndarray, bool, dict]:
        if self._closed or self._sim is None:
            raise RuntimeError("Sm64UnifiedEnv must be reset before stepping")
        btn_u8 = (np.asarray(btn).reshape(self.spec.btn_dim) > 0.5).astype(np.int64)
        self._full.fill(0)
        self._full[0] = cont_to_stick_cell(cont)
        self._full[_BTN_COLS] = 2 * btn_u8
        self._sim.set_pad(self._full)
        self._sim.acks()
        rgb = self._sim.get_frame().rgb.copy()
        self._tick += 1
        done = self._tick >= self.spec.max_ticks
        return rgb, done, _info_from_telem(self._sim.telem)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._sim is not None:
            self._sim.close()
            self._sim = None
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None


class Sm64RealtimeEnv(DomainEnv):
    def __init__(
        self,
        run_dir: str | Path | None = None,
        gpu: int = 0,
        prefix: tuple[int, int] | None = DEFAULT_PREFIX,
        max_ticks: int = DEFAULT_MAX_TICKS,
        executable: Path = STRICT_EXE,
        framebuffer: tuple[int, int] = (320, 240),
    ) -> None:
        self.spec = make_spec(max_ticks)
        self._gpu = int(gpu)
        self._prefix = prefix
        self._exe = Path(executable)
        self._framebuffer = (int(framebuffer[0]), int(framebuffer[1]))
        self._tmp = tempfile.TemporaryDirectory(prefix="sm64_rt_") if run_dir is None else None
        self._root = Path(self._tmp.name) if self._tmp is not None else Path(run_dir)
        self._game: RtGame | None = None
        self._last_meta: dict | None = None
        self._episode = 0
        self._tick = 0
        self._closed = False

    def reset(self, seed: int) -> np.ndarray:
        if self._closed:
            raise RuntimeError("Sm64RealtimeEnv is closed")
        if self._game is not None:
            self._game.close()
            self._game = None
        s32 = int(seed) & 0xFFFFFFFF
        inst_dir = self._root / f"rt_{self._episode}_{s32}"
        self._episode += 1
        self._game = RtGame(
            inst_dir,
            s32,
            framebuffer=self._framebuffer,
            prefix=self._prefix,
            buttons=SM64_ACTION_BUTTONS,
            gpu=self._gpu,
            exe=self._exe,
            start=True,
        )
        rgb, meta = self._game.newest()
        self._last_meta = meta
        self._tick = 0
        return rgb.copy()

    def step_rt(self, cont: np.ndarray, btn: np.ndarray, deadline_ns: int) -> tuple[np.ndarray, bool, dict, float]:
        if self._closed or self._game is None or self._last_meta is None:
            raise RuntimeError("Sm64RealtimeEnv must be reset before stepping")
        cell = cont_to_stick_cell(cont)
        sx, sy = stick_xy(cell)
        btn_u8 = (np.asarray(btn).reshape(self.spec.btn_dim) > 0.5).astype(np.int64)
        pad = int(btn_u8 @ _BTN_MASKS)
        sent_ns = self._game.act(int(sx), int(sy), pad)
        dt_ms = (sent_ns - int(self._last_meta["capture_ns"])) / 1e6
        while (rem_ns := deadline_ns - time.perf_counter_ns()) > 0:
            time.sleep(rem_ns / 1e9)
        rgb, meta = self._game.newest()
        self._last_meta = meta
        self._tick += 1
        done = self._tick >= self.spec.max_ticks
        return rgb.copy(), done, _info_from_rt_meta(meta), float(dt_ms)

    def step(self, cont: np.ndarray, btn: np.ndarray) -> tuple[np.ndarray, bool, dict]:
        deadline_ns = time.perf_counter_ns() + round(1_000_000_000 / self.spec.hz)
        rgb, done, info, _ = self.step_rt(cont, btn, deadline_ns)
        return rgb, done, info

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._game is not None:
            self._game.close()
            self._game = None
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None


class Sm64Fleet:
    def __init__(
        self,
        n: int,
        run_dir: str | Path | None = None,
        gpus: Sequence[int] = (0,),
        prefix: tuple[int, int] | None = DEFAULT_PREFIX,
        max_ticks: int = DEFAULT_MAX_TICKS,
        executable: Path = STRICT_EXE,
        framebuffer: tuple[int, int] = (320, 240),
    ) -> None:
        self.n = int(n)
        self.spec = make_spec(max_ticks)
        self._gpus = tuple(gpus)
        self._prefix = prefix
        self._exe = Path(executable)
        self._framebuffer = (int(framebuffer[0]), int(framebuffer[1]))
        self._tmp = tempfile.TemporaryDirectory(prefix="sm64_fleet_") if run_dir is None else None
        self._root = Path(self._tmp.name) if self._tmp is not None else Path(run_dir)
        self._fleet: Fleet | None = None
        self._episode = 0
        self._ticks = np.zeros(self.n, dtype=np.int64)
        self._full = np.zeros((self.n, 15), dtype=np.int64)
        self._closed = False

    def reset(self, seeds: Sequence[int]) -> np.ndarray:
        if self._closed:
            raise RuntimeError("Sm64Fleet is closed")
        if self._fleet is not None:
            self._fleet.close()
            self._fleet = None
        s32 = [int(s) & 0xFFFFFFFF for s in seeds]
        ep_dir = self._root / f"batch_{self._episode}"
        self._episode += 1
        self._fleet = Fleet(
            self.n,
            ep_dir,
            None,
            framebuffer=self._framebuffer,
            gpus=self._gpus,
            exe=self._exe,
            legacy_boot=self._prefix is not None,
            seeds=s32,
        )
        if self._prefix is not None:
            prefix = self._prefix
            list(self._fleet.pool.map(lambda args: _apply_prefix(args[0], args[1], prefix), zip(self._fleet.sims, s32, strict=True)))
        self._ticks.fill(0)
        return np.stack([sim.frame.rgb for sim in self._fleet.sims]).copy()

    def step(self, cont: np.ndarray, btn: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        if self._closed or self._fleet is None:
            raise RuntimeError("Sm64Fleet must be reset before stepping")
        btn_u8 = (np.asarray(btn).reshape(self.n, self.spec.btn_dim) > 0.5).astype(np.int64)
        self._full.fill(0)
        self._full[:, 0] = cont_to_stick_cells(cont)
        self._full[:, _BTN_COLS] = 2 * btn_u8
        frames = self._fleet.step(self._full).copy()
        tel = self._fleet.telem()
        self._ticks += 1
        dones = self._ticks >= self.spec.max_ticks
        infos = [_info_from_row(tel[i]) for i in range(self.n)]
        return frames, dones, infos

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._fleet is not None:
            self._fleet.close()
            self._fleet = None
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None
