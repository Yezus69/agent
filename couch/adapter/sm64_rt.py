import select
import socket
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from couch.adapter.history import History
from couch.adapter.base import CELLS
from couch.adapter.sm64 import BUTTONS, MASKS, PAD_BUTTONS, Sm64, body_seed, boot_buttons, stick_xy
from couch.adapter.sm64_process import STRICT_EXE, Sm64BridgeError


EXE = STRICT_EXE
RECORD = struct.Struct("!4sHHIQbbHQ")
VERSION = 6
HEADER = struct.Struct("!4sHHIIHHHH7QIIQhhfffIhhhHf")
META = (
    "frame_seq", "game_tick", "applied_action_seq", "capture_ns", "deadline_ns",
    "missed_actions", "missed_deadlines", "star_count", "judge_flags", "progress_count",
    "level", "area", "x", "y", "z", "action", "health", "cam_yaw", "face_yaw", "reserved", "fvel",
)
TELEM = np.dtype([("stars", "<u4"), ("flags", "<u4"), ("progress", "<u8"), ("level", "<i2"), ("area", "<i2"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                  ("action", "<u4"), ("health", "<i2"), ("cam_yaw", "<i2"), ("face_yaw", "<i2"), ("fvel", "<f4")])


class RtGame:
    def __init__(
        self, instance_dir, seed, framebuffer=(320, 240), prefix=(30, 100),
        buttons=PAD_BUTTONS, gpu=0, exe=EXE, start=True,
    ):
        if prefix is not None and (len(prefix) != 2 or not 0 <= prefix[0] <= prefix[1]):
            raise ValueError("prefix must be a nonnegative inclusive range")
        masks = np.array([MASKS[BUTTONS.index(b)] for b in buttons], np.int64)
        if len(set(buttons)) != len(buttons):
            raise ValueError("buttons must be distinct")
        self._closed = False
        self._rt = False
        self._error = None
        self._latest = None
        self._thread = None
        self._ready = threading.Event()
        self._seq = 0
        self.dropped_frames = 0
        self.received_frames = 0
        self.sim = Sm64.__new__(Sm64)
        try:
            Sm64.__init__(
                self.sim, instance_dir, seed, executable=exe, framebuffer=framebuffer,
                exclusive=False, gpu=gpu, legacy_boot=prefix is not None,
            )
            if prefix is not None:
                rng = np.random.default_rng(seed)
                prefix_masks = masks[:len(boot_buttons(buttons))]
                for _ in range(int(rng.integers(prefix[0], prefix[1] + 1))):
                    sx, sy = stick_xy(int(rng.integers(25)))
                    pad = int(prefix_masks @ rng.integers(2, size=len(prefix_masks))) & ~int(MASKS[BUTTONS.index("START")])
                    self.sim._send(sx, sy, pad, self.sim.repeat)
                    self.sim.get_frame()
            self.sock = self.sim.proc.sock
            self.sock.settimeout(10)
            self.sock.sendall(b"RTSTART\n")
            ready = self.sim.proc._read_json()
            expected = {
                "type": "rt_ready", "protocol": 6, "hz": 30, "endian": "big",
                "action_bytes": 32, "frame_header_bytes": 128, "action_queue_capacity": 4,
                "action_history_bytes": 56, "terminal_action_kind": 4, "arm_kind": 5, "clock_start": "armed_action_batch",
            }
            if any(ready.get(k) != v for k, v in expected.items()):
                raise Sm64BridgeError(f"unexpected RTSTART reply: {ready}")
            self._rt = True
            self.history = History(self.sim.proc.action_log, [stick_xy(i) for i in range(CELLS)], masks)
            if start:
                self.start()
        except BaseException:
            self.close()
            raise

    def start(self, wait=True):
        self._seq = 1
        self.sock.sendall(
            RECORD.pack(b"S64R", VERSION, 2, 32, 1, 0, 0, 0, time.perf_counter_ns())
            + RECORD.pack(b"S64R", VERSION, 5, 32, 1, 0, 0, 0, 0)
        )
        self.sock.setblocking(False)
        self._thread = threading.Thread(target=self._read_frames, daemon=True)
        self._thread.start()
        if wait:
            if not self._ready.wait(10):
                raise Sm64BridgeError("no real-time frame within 10 seconds of ARM")
            self.newest()

    def _read(self, size):
        data = bytearray(size)
        view = memoryview(data)
        offset = 0
        while offset < size:
            if self._closed:
                raise Sm64BridgeError("real-time game closed")
            if not select.select([self.sock], [], [], 0.1)[0]:
                continue
            try:
                count = self.sock.recv_into(view[offset:])
            except BlockingIOError:
                continue
            if not count:
                raise Sm64BridgeError("real-time bridge closed connection")
            offset += count
        return data

    def _read_frames(self):
        last = 0
        try:
            while not self._closed:
                magic, version, kind, size, payload, w, h, channels, flags, *values = HEADER.unpack(self._read(HEADER.size))
                if (
                    (magic, version, kind, size, channels, flags) != (b"S64R", VERSION, 1, HEADER.size, 3, 1)
                    or (w, h) != self.sim.proc.framebuffer or payload != w * h * 3
                ):
                    raise Sm64BridgeError("invalid real-time frame header")
                meta = dict(zip(META, values))
                if meta["frame_seq"] <= last:
                    raise Sm64BridgeError("non-increasing real-time frame sequence")
                rgb = np.frombuffer(self._read(payload), np.uint8).reshape(h, w, 3)
                rgb.flags.writeable = False
                self.dropped_frames += meta["frame_seq"] - last - 1
                self.received_frames += 1
                meta["dropped_frames"] = self.dropped_frames
                last = meta["frame_seq"]
                self._latest = rgb, meta
                self._ready.set()
        except Exception as error:
            if not self._closed:
                self._error = error
            self._ready.set()

    def newest(self):
        if self._error is not None:
            raise Sm64BridgeError(f"real-time reader failed: {self._error}") from self._error
        if self._closed or self._latest is None:
            raise Sm64BridgeError("real-time game has no frame")
        rgb, meta = self._latest
        return rgb, meta.copy()

    def act(self, stick_x, stick_y, buttons):
        if self._closed or self._error is not None:
            raise Sm64BridgeError(f"real-time game unavailable: {self._error}")
        send_ns = time.perf_counter_ns()
        record = RECORD.pack(b"S64R", VERSION, 2, 32, self._seq + 1, stick_x, stick_y, buttons, send_ns)
        try:
            t_try = time.perf_counter()
            while True:
                try:
                    sent = self.sock.send(record)
                    break
                except BlockingIOError:
                    if time.perf_counter() - t_try > 0.006:
                        raise
                    time.sleep(0.0002)
            if sent != len(record):
                raise Sm64BridgeError(f"partial real-time action send: {sent}/32 bytes")
        except OSError as error:
            self._error = error
            raise Sm64BridgeError(f"nonblocking real-time action send failed: {error}") from error
        except Sm64BridgeError as error:
            self._error = error
            raise
        self._seq += 1
        return send_ns

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._rt:
            try:
                self.sock.send(RECORD.pack(b"S64R", VERSION, 3, 32, 0, 0, 0, 0, 0))
            except OSError:
                pass
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.sock.close()
            self.sim.proc.sock = None
        if self._thread is not None:
            self._thread.join(1)
        if hasattr(self.sim, "proc"):
            self.sim.close()


class RtFleet:
    def __init__(
        self, n, run_dir, seed, tick_hz=10, framebuffer=(320, 240), gpus=(0,),
        prefix=(30, 100), buttons=PAD_BUTTONS, exe=EXE, align_frames=False, seed_ids=None, live_history=True,
    ):
        if n < 1 or int(n) != n or not gpus or not 10 <= tick_hz <= 30:
            raise ValueError("need n >= 1, gpus, 10 <= tick_hz <= 30")
        self.n, self.buttons = int(n), tuple(buttons)
        self.factors, self.frame_hw = [CELLS] + [2] * len(buttons), tuple(framebuffer[::-1])
        self._masks = np.array([MASKS[BUTTONS.index(b)] for b in buttons], np.int64)
        if len(set(buttons)) != len(buttons):
            raise ValueError("buttons must be distinct")
        self._sticks = np.array([stick_xy(i) for i in range(CELLS)], np.int64)
        self._seed, self._hz = seed, tick_hz
        self._seed_ids = tuple(range(self.n) if seed_ids is None else seed_ids)
        if len(self._seed_ids) != self.n:
            raise ValueError("need one seed index per body")
        self._align_frames = align_frames
        self._live_history = live_history
        self._framebuffer, self._gpus = framebuffer, gpus
        self._prefix, self._exe = prefix, exe
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        self._dir = Path(run_dir)
        self._closed = False
        self.sims = [None] * n
        self._boots = [None] * n
        self._restarts = np.zeros(n, np.int64)
        self._dones = np.zeros(n, bool)
        self._latency = np.full(n, np.nan)
        self._ages = np.zeros(n)
        self._drops = np.zeros(n, np.uint64)
        self._received = np.zeros(n, np.uint64)
        self._executed = np.zeros((n, len(self.factors)), np.int64)
        self._executed[:, 0] = 12
        self._submitted = self._executed.copy()
        self._actions = [{1: pad.copy()} for pad in self._executed]
        self._late = np.zeros(n, bool)
        self._decisions = np.zeros(n, np.int64)
        self._late_total = np.zeros(n, np.int64)
        self._intervals = np.zeros(n, np.int64)
        self._held = np.zeros(n, np.int64)
        self._meta = [None] * n
        self._history = [None] * n
        self.frames = np.empty((n, *self.frame_hw, 3), np.uint8)
        self._pool = ThreadPoolExecutor(n)
        self._epoch = None
        self._deadline = None

    def _start(self):
        try:
            for i in range(self.n):
                self._boots[i] = self._pool.submit(self._boot, i, start=False)
            for i in range(self.n):
                self.sims[i] = self._boots[i].result()
                self._boots[i] = None
            if self._align_frames:
                next_refresh = time.perf_counter_ns() + round(2_000_000_000 / Sm64.native_fps)
            for game in self.sims:
                game.start(wait=False)
            for i, game in enumerate(self.sims):
                if not game._ready.wait(10):
                    raise Sm64BridgeError("no real-time frame within 10 seconds of ARM")
                self._capture(i)
            self._dones[:] = True
            self._epoch = time.perf_counter_ns()
            if self._align_frames and self._epoch < next_refresh:
                # Center the controller clock between first RGB delivery and the next refresh.
                self._epoch = (self._epoch + next_refresh) // 2
                while (left := self._epoch - time.perf_counter_ns()) > 0:
                    time.sleep(left / 1e9)
            self._boundary = 0
            self._age(self._epoch)
        except BaseException:
            self.close()
            raise

    def _boot(self, i, previous=None, start=True):
        if previous is not None:
            previous.close()
        if self._closed:
            return None
        return RtGame(
            self._dir / f"sim{i}", body_seed(self._seed + int(self._restarts[i]), self._seed_ids[i], self._prefix is not None),
            framebuffer=self._framebuffer, prefix=self._prefix, buttons=self.buttons,
            gpu=self._gpus[i % len(self._gpus)], exe=self._exe, start=start,
        )

    def _restart(self, i, game):
        self.sims[i] = None
        self._restarts[i] += 1
        self._boots[i] = self._pool.submit(self._boot, i, game)

    def _capture(self, i):
        game = self.sims[i]
        frame, self._meta[i] = game.newest()
        if self._live_history:
            meta = self._meta[i]
            self._history[i] = game.history.read(meta["frame_seq"], meta["capture_ns"], meta["applied_action_seq"])
        self.frames[i] = frame
        seq = self._meta[i]["applied_action_seq"]
        self._executed[i] = self._actions[i][seq]
        self._actions[i] = {k: v for k, v in self._actions[i].items() if k >= seq}
        self._drops[i] = self._meta[i]["dropped_frames"]
        self._received[i] = self._meta[i]["frame_seq"] - self._drops[i]

    def _age(self, now):
        self._ages[:] = [(now - m["capture_ns"]) / 1e6 for m in self._meta]

    def submit(self, actions):
        if self._closed:
            raise RuntimeError("real-time fleet is closed")
        if self._deadline is not None:
            raise RuntimeError("real-time action already pending")
        actions = np.asarray(actions)
        if (
            actions.shape != (self.n, len(self.factors)) or not np.issubdtype(actions.dtype, np.integer)
            or np.any(actions < 0) or np.any(actions >= self.factors)
        ):
            raise ValueError("actions must be integer [n, 1+nb] within the action factors")
        self._dones[:] = False
        if self._epoch is None:
            self._start()
        now = time.perf_counter_ns()
        previous_boundary = self._boundary
        due = self._epoch + round((previous_boundary + 1) * 1_000_000_000 / self._hz)
        boundary = int((now - self._epoch) * self._hz // 1_000_000_000)
        self._boundary = max(previous_boundary + 1, boundary + (now > self._epoch + round(boundary * 1_000_000_000 / self._hz)))
        elapsed = self._boundary - previous_boundary
        self._deadline = self._epoch + round(self._boundary * 1_000_000_000 / self._hz)
        self._latency.fill(np.nan)
        self._late[:] = False
        for i, game in enumerate(self.sims):
            if game is not None:
                self._late[i] = time.perf_counter_ns() > due
                if not self._late[i]:
                    self._submitted[i] = actions[i]
                sx, sy = self._sticks[self._submitted[i, 0]]
                pad = self._submitted[i, 1:] @ self._masks
                try:
                    sent = game.act(int(sx), int(sy), int(pad))
                except (OSError, EOFError, Sm64BridgeError):
                    self._restart(i, game)
                    continue
                self._actions[i][game._seq] = self._submitted[i].copy()
                self._latency[i] = (sent - self._meta[i]["capture_ns"]) / 1e6
                self._decisions[i] += 1
                self._late_total[i] += int(self._late[i])
                self._intervals[i] += elapsed
                self._held[i] += elapsed - 1 + int(self._late[i])

    def step(self, actions):
        if self._closed:
            raise RuntimeError("real-time fleet is closed")
        if self._deadline is None:
            self.submit(actions)
        while (left := self._deadline - time.perf_counter_ns()) > 0:
            time.sleep(left / 1e9)
        for i, game in enumerate(self.sims):
            try:
                if game is None and self._boots[i].done():
                    game = self.sims[i] = self._boots[i].result()
                    self._boots[i] = None
                    self._executed[i] = 0
                    self._executed[i, 0] = 12
                    self._submitted[i] = self._executed[i]
                    self._actions[i] = {1: self._executed[i].copy()}
                    self._dones[i] = True
                if game is not None:
                    self._capture(i)
            except (OSError, EOFError, Sm64BridgeError):
                self._restart(i, game)
                self._dones[i] = False
        self._age(time.perf_counter_ns())
        self._deadline = None
        return self.frames

    def send(self, actions):
        self.submit(actions)

    def recv(self):
        return self.step(None)

    def initial_frames(self):
        if self._epoch is None:
            self._start()
        return self.frames

    def latency_ms(self):
        return self._latency.copy()

    def executed_actions(self):
        return self._executed.copy()

    def submitted_sequences(self):
        return np.array([game._seq if game is not None else -1 for game in self.sims], np.int64)

    def applied_sequences(self):
        return np.array([m["applied_action_seq"] for m in self._meta], np.int64)

    def frame_times_ns(self):
        return np.array([m["capture_ns"] for m in self._meta], np.int64)

    def action_intervals(self):
        return [h if self.sims[i] is not None else None for i, h in enumerate(self._history)]

    def action_intervals_complete(self):
        return np.array([h is not None and h["complete"] for h in self.action_intervals()], bool)

    def late_actions(self):
        return self._late.copy()

    def deadline_stats(self):
        return {"clock": "scheduled_controller_boundary", "tick_hz": self._hz, "decisions": int(self._decisions.sum()), "late_decisions": int(self._late_total.sum()), "controller_intervals": int(self._intervals.sum()), "held_intervals": int(self._held.sum())}

    def stats(self):
        return {
            **{k: np.array([m[k] for m in self._meta], np.uint64) for k in (
                "frame_seq", "game_tick", "applied_action_seq", "missed_actions", "missed_deadlines",
            )},
            "dropped_frames": self._drops.copy(),
            "received_frames": self._received.copy(),
            "frame_age_ms": self._ages.copy(),
        }

    def dones(self):
        return self._dones.copy()

    def restart(self, mask):
        for i in np.flatnonzero(np.asarray(mask, bool)):
            if self.sims[i] is not None:
                self._restart(i, self.sims[i])

    def live(self):
        return np.array([game is not None for game in self.sims])

    def telem(self):
        return np.array([(m["star_count"], m["judge_flags"], m["progress_count"], m["level"], m["area"], m["x"], m["y"], m["z"], m["action"], m["health"], m["cam_yaw"], m["face_yaw"], m["fvel"])
                         for m in self._meta], TELEM)

    def close(self):
        if self._closed:
            return
        self._closed = True
        for game in self.sims:
            if game is not None:
                game.close()
        self._pool.shutdown(wait=True)
        for future in self._boots:
            if future is not None and future.exception() is None:
                game = future.result()
                if game is not None:
                    game.close()
