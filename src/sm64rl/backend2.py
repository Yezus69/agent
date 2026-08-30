"""Launch isolated SM64 processes and speak the pipelined bridge protocol.

A shared lease protects the native runtime while split send/receive operations
let the environment pool advance multiple processes concurrently.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sm64rl.artifacts import TELEMETRY_WIRE_TELEMV1, TELEMV1_BYTES

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FRAMEBUFFER_SIZE = (320, 240)
MIN_FRAMEBUFFER_SIZE = (64, 48)
MAX_FRAMEBUFFER_SIZE = (640, 360)


class Sm64BridgeError(RuntimeError):
    pass


class _SocketReader:
    """Small lock-free reader over ``socket.recv``.

    ``socket.makefile()`` readers can remain blocked on Windows when another
    thread shuts down the socket, and closing their buffered wrapper can then
    deadlock on its read lock. This reader keeps only protocol lookahead and
    lets socket shutdown interrupt the actual recv call.
    """

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._buffer = bytearray()

    def readline(self) -> bytes:
        while True:
            newline = self._buffer.find(b"\n")
            if newline >= 0:
                end = newline + 1
                line = bytes(self._buffer[:end])
                del self._buffer[:end]
                return line
            chunk = self._sock.recv(64 * 1024)
            if not chunk:
                line = bytes(self._buffer)
                self._buffer.clear()
                return line
            self._buffer.extend(chunk)

    def read(self, size: int) -> bytes:
        if size <= 0:
            return b""
        if self._buffer:
            take = min(size, len(self._buffer))
            chunk = bytes(self._buffer[:take])
            del self._buffer[:take]
            return chunk
        return self._sock.recv(size)

    def close(self) -> None:
        self._buffer.clear()


@dataclass(frozen=True, slots=True)
class NativeFrameReply:
    """One ACTFRAME reply with its sealed native telemetry tail."""

    frame: Any
    game_tick: int
    action_sequence: int
    telemetry: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.telemetry, bytes):
            raise TypeError("native telemetry must remain opaque bytes")
        if len(self.telemetry) != TELEMV1_BYTES:
            raise ValueError(
                f"native telemetry must contain exactly {TELEMV1_BYTES} bytes"
            )


class _NativeProcessLease:
    """Cross-process lease that disappears automatically with its owner."""

    WINDOWS_NAME = "Local\\sm64rl-single-native-process"
    POSIX_PATH = Path(tempfile.gettempdir()) / "sm64rl-single-native-process.lock"

    def __init__(self, resource: object, *, windows: bool) -> None:
        self.resource = resource
        self.windows = bool(windows)

    @classmethod
    def acquire(cls) -> "_NativeProcessLease":
        if sys.platform.startswith("win"):
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateMutexW.argtypes = (
                ctypes.c_void_p,
                ctypes.c_bool,
                ctypes.c_wchar_p,
            )
            kernel32.CreateMutexW.restype = ctypes.c_void_p
            kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
            kernel32.CloseHandle.restype = ctypes.c_bool
            ctypes.set_last_error(0)
            handle = kernel32.CreateMutexW(None, False, cls.WINDOWS_NAME)
            last_error = ctypes.get_last_error()
            if not handle:
                raise Sm64BridgeError("failed to create the SM64 singleton lease")
            if last_error == 183:  # ERROR_ALREADY_EXISTS
                kernel32.CloseHandle(handle)
                raise Sm64BridgeError("another SM64 process is already active")
            return cls(handle, windows=True)

        import fcntl

        descriptor = os.open(cls.POSIX_PATH, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            os.close(descriptor)
            raise Sm64BridgeError("another SM64 process is already active") from error
        return cls(descriptor, windows=False)

    def close(self) -> None:
        resource, self.resource = self.resource, None
        if resource is None:
            return
        if self.windows:
            import ctypes

            ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(resource)
            return
        import fcntl

        descriptor = int(resource)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


class NativeProcessBatchLease:
    """Reserve native-process ownership for a managed concurrent batch.

    The owner holds the same cross-process lease used by ordinary exclusive
    :class:`Sm64Process` instances.  Processes created inside the batch must
    use ``exclusive=False`` and remain the responsibility of the batch owner.
    This prevents an unrelated default/exclusive session from starting while
    the managed workers are active without pretending the batch itself is a
    single-native-process run.
    """

    def __init__(self) -> None:
        self._lease: _NativeProcessLease | None = None

    @property
    def active(self) -> bool:
        return self._lease is not None

    def acquire(self) -> "NativeProcessBatchLease":
        if self._lease is not None:
            raise RuntimeError("native process batch lease is already active")
        self._lease = _NativeProcessLease.acquire()
        return self

    def close(self) -> None:
        lease, self._lease = self._lease, None
        if lease is not None:
            lease.close()

    def __enter__(self) -> "NativeProcessBatchLease":
        return self.acquire()

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.close()


def default_executable(
    repo_root: Path = DEFAULT_REPO_ROOT, version: str = "us", headless: bool = True
) -> Path:
    suffix = ".exe" if sys.platform.startswith("win") else ""
    kind = "rl" if headless else "human"
    # staged binaries survive `make clean` of the port build tree
    staged = repo_root / "binaries" / f"sm64.{version}.{kind}{suffix}"
    if staged.exists():
        return staged
    build_dir = repo_root / "extern" / "sm64-port" / "build" / f"{version}_pc"
    for stem in (
        f"sm64.{version}.{kind}",
        f"sm64.{version}.f3dex2e.{kind}",
        f"sm64.{version}",
    ):
        candidate = build_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    raise Sm64BridgeError(f"No SM64 {kind} executable found in {build_dir}")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class Sm64Process:
    """One SM64 process + bridge connection with a pipelined wire API."""

    def __init__(
        self,
        instance_dir: Path,
        executable: Path | None = None,
        headless: bool = True,
        visible: bool = False,
        fast: bool = True,
        connect_timeout: float = 30.0,
        keep_dir: bool = True,
        allowed_commands: frozenset[str] | None = None,
        strict_pixels: bool = False,
        pixels: bool = False,
        extra_env: Mapping[str, str] | None = None,
        exclusive: bool = True,
        environment_seed: int | None = None,
        telemetry: bool = False,
        launcher: Path | None = None,
        framebuffer_size: tuple[int, int] = DEFAULT_FRAMEBUFFER_SIZE,
    ) -> None:
        self.instance_dir = Path(instance_dir)
        self.executable = (
            Path(executable) if executable else default_executable(headless=headless)
        )
        self.launcher = Path(launcher) if launcher is not None else None
        self.headless = headless
        self.visible = bool(visible)
        self.fast = fast
        self.connect_timeout = connect_timeout
        self.keep_dir = keep_dir
        # None keeps the research/debug bridge fully capable.  A restricted
        # command set is used by the strict pixel-only interface so accidental
        # SAVE/LOAD/WARP/OBS calls fail at the wire boundary rather than merely
        # relying on caller discipline.
        self.allowed_commands = allowed_commands
        self.strict_pixels = strict_pixels
        self.pixels = bool(pixels or strict_pixels)
        if not isinstance(framebuffer_size, tuple) or len(framebuffer_size) != 2:
            raise TypeError("framebuffer_size must be an exact (width, height) tuple")
        width, height = framebuffer_size
        if type(width) is not int or type(height) is not int:
            raise TypeError("framebuffer_size width and height must be exact integers")
        min_width, min_height = MIN_FRAMEBUFFER_SIZE
        if width < min_width or height < min_height:
            raise ValueError(
                "framebuffer_size is below the native 64x48 capture minimum"
            )
        max_width, max_height = MAX_FRAMEBUFFER_SIZE
        if width > max_width or height > max_height:
            raise ValueError(
                "framebuffer_size exceeds the native 640x360 capture limit"
            )
        self.framebuffer_size = (width, height)
        if self.pixels and self.headless and not self.visible and not self.fast:
            raise ValueError(
                "hidden pixel sessions cannot use compositor vsync; "
                "use fast native Present with RTSTART for fixed 30 Hz"
            )
        self.extra_env = {
            str(name): str(value) for name, value in (extra_env or {}).items()
        }
        self.exclusive = bool(exclusive)
        if not isinstance(telemetry, bool):
            raise TypeError("telemetry must be a bool")
        if environment_seed is not None and (
            isinstance(environment_seed, bool) or not isinstance(environment_seed, int)
        ):
            raise TypeError("environment_seed must be an int or None")
        if environment_seed is not None and not 0 <= environment_seed <= 0xFFFFFFFF:
            raise ValueError("environment_seed must be in [0, 4294967295]")
        if telemetry and environment_seed is None:
            raise ValueError("telemetry mode requires an explicit environment_seed")
        self.environment_seed = environment_seed
        self.telemetry = telemetry
        self._command_counts: dict[str, int] = {}
        self.proc: subprocess.Popen | None = None
        self.sock: socket.socket | None = None
        self._reader = None
        self._log_handle = None
        self._lease: _NativeProcessLease | None = None
        self.port: int | None = None
        self._pending = 0  # commands sent but replies not yet read
        self._pending_commands: deque[str] = deque()
        self._native_telem_bytes = 0
        self._seed_handshake_complete = False
        self.bridge_hello: dict[str, Any] | None = None

    # -- lifecycle ---------------------------------------------------------
    def _launch_command(self) -> list[str]:
        command = [str(self.executable)]
        if self.launcher is not None:
            command.insert(0, str(self.launcher))
        return command

    def _launch_environment(self, port: int) -> dict[str, str]:
        """Build the authoritative native-process environment."""

        env = os.environ.copy()
        env.update(self.extra_env)
        env.update(
            {
                "SM64_RL": "1",
                "SM64_RL_PORT": str(port),
                "SM64_RL_HEADLESS": "1" if self.headless else "0",
                # Pixel builds still create a real native render surface.
                # HEADLESS selects the non-interactive executable; HIDDEN is
                # the separate native contract that prevents that surface from
                # becoming a desktop window.
                "SM64_RL_HIDDEN": "0" if self.visible else "1",
                "SM64_RL_FAST": "1" if self.fast else "0",
                "SM64_RL_PIXELS": "1" if self.pixels else "0",
                "SM64_RL_STRICT_PIXELS": "1" if self.strict_pixels else "0",
            }
        )
        if self.pixels:
            # Do not inherit a developer's ambient window override.  Native
            # pixel capture, bridge limits, timing, and checkpoint evidence all
            # use this explicit validated render surface.
            width, height = self.framebuffer_size
            env["SM64_RL_WINDOW"] = f"{width}x{height}"
        return env

    def _configure_bridge_hello(self, hello: dict[str, Any]) -> None:
        capability_fields = ("telem", "telem_bytes", "seed_required")
        capability_present = any(field in hello for field in capability_fields)
        if not capability_present:
            if self.telemetry:
                raise Sm64BridgeError(
                    "native bridge does not expose the required TELEMv1 capability"
                )
            return
        if (
            hello.get("telem") != TELEMETRY_WIRE_TELEMV1
            or isinstance(hello.get("telem_bytes"), bool)
            or hello.get("telem_bytes") != TELEMV1_BYTES
            or hello.get("seed_required") is not True
        ):
            raise Sm64BridgeError(
                "native bridge advertised an invalid TELEMv1 capability"
            )
        self._native_telem_bytes = TELEMV1_BYTES

    def _perform_seed_handshake(self) -> None:
        if self._native_telem_bytes != TELEMV1_BYTES:
            raise Sm64BridgeError(
                "seed handshake requires the negotiated TELEMv1 capability"
            )
        if self._seed_handshake_complete:
            raise Sm64BridgeError("native seed handshake was already performed")
        if self.sock is None:
            raise Sm64BridgeError("bridge not connected")
        # Pixels-only sessions default to seed zero. Telemetry sessions require
        # an explicit per-instance seed.
        seed = 0 if self.environment_seed is None else self.environment_seed
        self.sock.sendall(f"SEED {seed}\n".encode("ascii"))
        self._command_counts["SEED"] = self._command_counts.get("SEED", 0) + 1
        self._seed_handshake_complete = True
        reply = self._read_json()
        if set(reply) != {"type", "seed"} or reply.get("type") != "seeded":
            raise Sm64BridgeError(f"unexpected native seed acknowledgment: {reply}")
        acknowledged = reply.get("seed")
        if (
            isinstance(acknowledged, bool)
            or not isinstance(acknowledged, int)
            or acknowledged != seed
        ):
            raise Sm64BridgeError(f"native seed acknowledgment mismatch: {reply}")

    def start(self) -> dict[str, Any]:
        if (
            self.proc is not None
            or self.sock is not None
            or self._log_handle is not None
            or self._lease is not None
        ):
            raise RuntimeError("SM64 process is already started")
        self._pending = 0
        self._pending_commands.clear()
        self._native_telem_bytes = 0
        self._seed_handshake_complete = False
        self.bridge_hello = None
        if self.exclusive:
            self._lease = _NativeProcessLease.acquire()
        try:
            self.instance_dir.mkdir(parents=True, exist_ok=True)
            self.port = find_free_port()
            env = self._launch_environment(self.port)
            self._log_handle = open(
                self.instance_dir / "sm64.log", "w", encoding="utf-8"
            )
            self.proc = subprocess.Popen(
                self._launch_command(),
                cwd=str(self.instance_dir),
                env=env,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
            )

            deadline = time.monotonic() + self.connect_timeout
            last_error: OSError | None = None
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise Sm64BridgeError(
                        "SM64 exited during startup "
                        f"(rc={self.proc.returncode}); see "
                        f"{self.instance_dir / 'sm64.log'}"
                    )
                try:
                    self.sock = socket.create_connection(
                        ("127.0.0.1", self.port), timeout=2.0
                    )
                    break
                except OSError as exc:
                    last_error = exc
                    time.sleep(0.05)
            else:
                raise Sm64BridgeError(
                    f"timed out connecting to SM64 bridge: {last_error}"
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Sm64BridgeError(
                    "timed out before the SM64 bridge handshake completed"
                )
            self.sock.settimeout(remaining)
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if isinstance(self.sock, socket.socket):
                self._reader = _SocketReader(self.sock)
            else:
                # Keep lightweight socket doubles usable in lifecycle tests.
                self._reader = self.sock.makefile("rb")
            try:
                hello = self._read_json()
                if hello.get("type") != "hello" or hello.get("protocol") != 2:
                    raise Sm64BridgeError(f"unexpected greeting: {hello}")
                self.bridge_hello = dict(hello)
                self._configure_bridge_hello(hello)
                initial = self._read_json()
                if self._native_telem_bytes:
                    self._perform_seed_handshake()
            except socket.timeout as error:
                raise Sm64BridgeError(
                    "timed out during the SM64 bridge handshake"
                ) from error
            self.sock.settimeout(None)  # blocking reads after bounded startup
            return initial
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        sock, reader, process, log_handle, lease = (
            self.sock,
            self._reader,
            self.proc,
            self._log_handle,
            self._lease,
        )
        self.sock = None
        self._reader = None
        self._log_handle = None
        self._pending = 0
        self._pending_commands.clear()
        process_survived = False
        if sock is not None:
            try:
                sock.sendall(b"QUIT\n")
            except OSError:
                pass
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
            if reader is not None:
                try:
                    reader.close()
                except (OSError, ValueError):
                    pass
        if process is not None:
            try:
                alive = process.poll() is None
            except OSError:
                alive = True
            if alive:
                try:
                    process.terminate()
                    process.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        process.kill()
                        process.wait(timeout=3)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            try:
                process_survived = process.poll() is None
            except OSError:
                process_survived = True
        if log_handle is not None:
            try:
                log_handle.close()
            except (OSError, ValueError):
                pass
        if process_survived:
            self.proc = process
            if lease is not None:
                self._lease = lease
        else:
            self.proc = None
            if lease is not None:
                try:
                    lease.close()
                except BaseException:
                    # The exact lease object remains reachable for a later
                    # retry even when its release operation itself fails.
                    self._lease = lease
                    raise
                else:
                    self._lease = None
        if not process_survived and not self.keep_dir and self.instance_dir.exists():
            shutil.rmtree(self.instance_dir, ignore_errors=True)
        if process_survived:
            raise Sm64BridgeError(
                "native SM64 process survived terminate and kill; "
                "exact process ownership was retained for retry"
            )

    @property
    def alive(self) -> bool:
        return self.process_alive and self.sock is not None

    @property
    def process_alive(self) -> bool:
        if self.proc is None:
            return False
        try:
            return self.proc.poll() is None
        except OSError:
            return True

    def abort_transport(self) -> None:
        """Force blocked socket I/O to wake without waiting for process exit."""

        sock = self.sock
        self.sock = None
        self._reader = None
        self._pending = 0
        self._pending_commands.clear()
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        # Do not close the buffered reader here. On Windows, close() waits for
        # its internal lock and deadlocks when another thread is blocked in
        # readline()/read(). The socket shutdown above wakes that operation;
        # after its stack releases the last reader reference, normal finalizing
        # closes the makefile wrapper without blocking the aborting thread.

    @property
    def command_counts(self) -> dict[str, int]:
        """Copy of bridge commands issued in this process.

        Only command names are recorded, never payloads or controller
        trajectories.
        """
        return dict(self._command_counts)

    # -- pipelined wire API --------------------------------------------------
    def send_step(self, stick_x: int, stick_y: int, buttons: int, repeat: int) -> None:
        if self.telemetry:
            raise Sm64BridgeError(
                "sealed telemetry mode permits ACTFRAME transitions only"
            )
        self._send(f"STEP {stick_x} {stick_y} {buttons} {repeat}")

    def send_save(self, slot: int) -> None:
        self._send(f"SAVE {slot}")

    def send_load(self, slot: int) -> None:
        self._send(f"LOAD {slot}")

    def send_save_file(self, path: str | Path) -> None:
        self._send(f"SAVEF {path}")

    def send_load_file(self, path: str | Path) -> None:
        self._send(f"LOADF {path}")

    def send_obs(self) -> None:
        self._send("OBS")

    def recv(self) -> dict[str, Any]:
        opcode = self._take_pending(path="recv()")
        reply = self._read_json(allow_error=True)
        if opcode == "STEP" and self._native_telem_bytes:
            self._read_exact(
                self._native_telem_bytes,
                path="TELEMv1 STEP tail",
            )
        self._raise_bridge_reply_error(reply)
        return reply

    # -- convenience synchronous ops -----------------------------------------
    def step(
        self, stick_x: int, stick_y: int, buttons: int, repeat: int = 1
    ) -> dict[str, Any]:
        self.send_step(stick_x, stick_y, buttons, repeat)
        return self.recv()

    def save_slot(self, slot: int) -> dict[str, Any]:
        self.send_save(slot)
        return self.recv()

    def load_slot(self, slot: int) -> dict[str, Any]:
        self.send_load(slot)
        return self.recv()

    def save_file(self, path: str | Path) -> dict[str, Any]:
        self.send_save_file(path)
        return self.recv()

    def load_file(self, path: str | Path) -> dict[str, Any]:
        self.send_load_file(path)
        return self.recv()

    def save_blob(self) -> bytes:
        """SAVEB: fetch the full savestate as bytes over the socket."""
        self._send("SAVEB")
        self._take_pending(expected="SAVEB", path="save_blob()")
        msg = self._read_json()
        if msg.get("type") != "blob":
            raise Sm64BridgeError(f"unexpected SAVEB reply: {msg}")
        size = int(msg["size"])
        return self._read_exact(size, path="SAVEB payload")

    def load_blob(self, data: bytes) -> dict[str, Any]:
        """LOADB: restore a savestate from bytes over the socket."""
        self._authorize("LOADB")
        if self.sock is None:
            raise Sm64BridgeError("bridge not connected")
        self.sock.sendall(f"LOADB {len(data)}\n".encode("ascii"))
        self.sock.sendall(data)
        self._command_counts["LOADB"] = self._command_counts.get("LOADB", 0) + 1
        return self._read_json()

    def observe(self) -> dict[str, Any]:
        self.send_obs()
        return self.recv()

    def set_render(self, on: bool) -> dict[str, Any]:
        """RENDER 0/1 (pixels builds): suppress rasterization during
        restore-dense phases like archive materialization."""
        self._send(f"RENDER {1 if on else 0}")
        return self.recv()

    def begin_realtime(self) -> dict[str, Any]:
        """Negotiate the terminal binary ``RTSTART`` protocol.

        After a successful reply the caller must stop using the line-oriented
        methods on this object.  :mod:`sm64rl.rt` owns the binary stream and
        performs its clean shutdown handshake.
        """
        self._send("RTSTART")
        return self.recv()

    def act_frame(
        self, stick_x: int, stick_y: int, buttons: int, repeat: int = 1
    ) -> tuple[Any, int, int] | NativeFrameReply:
        """Atomic raw action -> RGB frame transition with no state observation.

        Pixels-only mode returns ``(frame, game_tick, action_sequence)``.
        Telemetry mode returns :class:`NativeFrameReply` with the opaque
        24-byte native telemetry tail.
        """
        self.send_act_frame(stick_x, stick_y, buttons, repeat)
        return self.recv_frame()

    def send_act_frame(
        self, stick_x: int, stick_y: int, buttons: int, repeat: int = 1
    ) -> None:
        """Pipeline one pixels-only ACTFRAME request."""

        self._send(f"ACTFRAME {stick_x} {stick_y} {buttons} {repeat}")

    def recv_frame(self) -> tuple[Any, int, int] | NativeFrameReply:
        """Receive one frame requested by :meth:`send_act_frame`."""

        return self._recv_frame(expected_opcode="ACTFRAME")

    def get_frame(self):
        """FRAME: fetch the last rendered frame as an (h, w, 3) uint8 RGB
        array (top-down). Requires a pixels-enabled process (SM64_RL_PIXELS=1
        with the GL backend); returns None when no frame is available yet."""
        self._send("FRAME")
        try:
            frame, _tick, _action_seq = self._recv_frame(expected_opcode="FRAME")
        except Sm64BridgeError as exc:
            if "no frame" in str(exc):
                return None
            raise
        return frame

    def _recv_frame(
        self,
        *,
        expected_opcode: str,
    ) -> tuple[Any, int, int] | NativeFrameReply:
        import numpy as np

        self._take_pending(
            expected=expected_opcode,
            path="frame receive",
        )
        msg = self._read_json(allow_error=True)
        if msg.get("type") == "error":
            if expected_opcode == "ACTFRAME" and self._native_telem_bytes:
                self._read_exact(
                    self._native_telem_bytes,
                    path="TELEMv1 ACTFRAME error tail",
                )
            self._raise_bridge_reply_error(msg)
        if msg.get("type") != "frame":
            raise Sm64BridgeError(f"unexpected FRAME reply: {msg}")
        w, h, size = int(msg["w"]), int(msg["h"]), int(msg["size"])
        data = self._read_exact(size, path="FRAME payload")
        frame = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)
        tick = int(msg.get("tick", -1))
        action_sequence = int(msg.get("action_seq", -1))
        if expected_opcode == "ACTFRAME" and self._native_telem_bytes:
            telemetry = self._read_exact(
                self._native_telem_bytes,
                path="TELEMv1 ACTFRAME tail",
            )
            if self.telemetry:
                return NativeFrameReply(
                    frame=frame,
                    game_tick=tick,
                    action_sequence=action_sequence,
                    telemetry=telemetry,
                )
        elif expected_opcode == "ACTFRAME" and self.telemetry:
            raise Sm64BridgeError("TELEMv1 ACTFRAME tail was not negotiated")
        return frame, tick, action_sequence

    # -- internals -------------------------------------------------------------
    def _take_pending(
        self,
        *,
        path: str,
        expected: str | None = None,
    ) -> str:
        if self._pending <= 0 or not self._pending_commands:
            raise Sm64BridgeError(f"{path} with no pending command")
        opcode = self._pending_commands[0]
        if expected is not None and opcode != expected:
            raise Sm64BridgeError(
                f"{path} expected {expected}, pending command is {opcode}"
            )
        self._pending -= 1
        self._pending_commands.popleft()
        return opcode

    def _read_exact(self, size: int, *, path: str) -> bytes:
        reader = self._reader
        if reader is None:
            raise Sm64BridgeError("bridge not connected")
        chunks: list[bytes] = []
        remaining = size
        while remaining:
            chunk = reader.read(remaining)
            if not chunk:
                received = size - remaining
                raise Sm64BridgeError(
                    f"short {path}: received {received} of {size} bytes"
                )
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _authorize(self, opcode: str) -> None:
        opcode = opcode.upper()
        if self.allowed_commands is not None and opcode not in self.allowed_commands:
            raise Sm64BridgeError(
                f"bridge command {opcode!r} is disabled by this session's capability policy"
            )

    def _send(self, line: str) -> None:
        opcode = line.partition(" ")[0].upper()
        self._authorize(opcode)
        if self.sock is None:
            raise Sm64BridgeError("bridge not connected")
        self.sock.sendall((line + "\n").encode("ascii"))
        self._pending += 1
        self._pending_commands.append(opcode)
        self._command_counts[opcode] = self._command_counts.get(opcode, 0) + 1

    @staticmethod
    def _raise_bridge_reply_error(message: dict[str, Any]) -> None:
        if message.get("type") == "error":
            raise Sm64BridgeError(message.get("message", "bridge error"))

    def _read_json(self, *, allow_error: bool = False) -> dict[str, Any]:
        reader = self._reader
        if reader is None:
            raise Sm64BridgeError("bridge not connected")
        line = reader.readline()
        if not line:
            raise Sm64BridgeError("bridge closed connection")
        message = json.loads(line)
        if not isinstance(message, dict):
            raise Sm64BridgeError("bridge returned a non-object JSON message")
        if not allow_error:
            self._raise_bridge_reply_error(message)
        return message
