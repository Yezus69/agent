from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
STRICT_EXE = REPO / "binaries" / "v3" / ("sm64.us.strict.exe" if sys.platform.startswith("win") else "sm64.us.strict")
TELEM_BYTES = {"TELEMv1": 24, "TELEMv2": 64}
_PORTS, _PORT_LOCK = set(), threading.Lock()
PORTS = None


class Sm64BridgeError(RuntimeError):
    pass


class _SocketReader:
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
        if self._buffer:
            take = min(size, len(self._buffer))
            chunk = bytes(self._buffer[:take])
            del self._buffer[:take]
            return chunk
        return self._sock.recv(size)


def _lease():
    if sys.platform.startswith("win"):
        import ctypes

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p)
        k.CreateMutexW.restype = ctypes.c_void_p
        k.CloseHandle.argtypes = (ctypes.c_void_p,)
        ctypes.set_last_error(0)
        handle = k.CreateMutexW(None, False, "Local\\sm64rl-single-native-process")
        if not handle:
            raise Sm64BridgeError("failed to create the SM64 singleton lease")
        if ctypes.get_last_error() == 183:
            k.CloseHandle(handle)
            raise Sm64BridgeError("another SM64 process is already active")
        return lambda: k.CloseHandle(handle)
    import fcntl

    fd = os.open(Path(tempfile.gettempdir()) / "sm64rl-single-native-process.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        os.close(fd)
        raise Sm64BridgeError("another SM64 process is already active") from error

    def release():
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    return release


def kill_children_with_parent():
    if not sys.platform.startswith("win"):
        return
    import ctypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetInformationJobObject.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
    k.AssignProcessToJobObject.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    job, info = k.CreateJobObjectW(None, None), (ctypes.c_uint32 * 36)()
    info[4] = 0x2000
    if not (k.SetInformationJobObject(job, 9, info, 144) and k.AssignProcessToJobObject(job, k.GetCurrentProcess())):
        raise Sm64BridgeError(f"job object failed: {ctypes.get_last_error()}")


def artifact(exe: Path) -> dict:
    manifest = json.loads((exe.parent / "manifest.json").read_text(encoding="utf-8-sig"))
    return next(a for a in manifest["artifacts"] if a["file"] == exe.name)


def _verify(exe: Path) -> None:
    if hashlib.sha256(exe.read_bytes()).hexdigest() != artifact(exe)["sha256"]:
        raise Sm64BridgeError(f"{exe.name} does not match {exe.parent / 'manifest.json'}")


class Sm64Process:
    def __init__(
        self,
        instance_dir: Path,
        seed: int,
        executable: Path = STRICT_EXE,
        framebuffer: tuple[int, int] = (320, 240),
        visible: bool = False,
        connect_timeout: float = 300.0,
        exclusive: bool = True,
        dxgi_adapter: int | None = None,
    ) -> None:
        w, h = framebuffer
        if not (64 <= w <= 640 and 48 <= h <= 360):
            raise ValueError("framebuffer must lie within 64x48..640x360")
        if not 0 <= seed <= 0xFFFFFFFF:
            raise ValueError("seed must be a u32")
        self.instance_dir = Path(instance_dir)
        self.seed = seed
        self.executable = Path(executable)
        self.framebuffer = (w, h)
        self.visible = visible
        self.connect_timeout = connect_timeout
        self.exclusive = exclusive
        self.dxgi_adapter = dxgi_adapter
        self.proc = None
        self.sock = None
        self.telem = b""
        self.telem_bytes = 0
        self._reader = None
        self._log = None
        self._release = None
        self._pending = 0
        self._port = None

    def start(self) -> None:
        if self.proc is not None:
            raise RuntimeError("SM64 process is already started")
        _verify(self.executable)
        self._release = _lease() if self.exclusive else None
        try:
            self.instance_dir.mkdir(parents=True, exist_ok=True)
            port = None
            while port is None:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe, _PORT_LOCK:
                    try:
                        probe.bind(("127.0.0.1", next(PORTS) if PORTS else 0))
                    except OSError:
                        continue
                    if probe.getsockname()[1] not in _PORTS:
                        port = self._port = probe.getsockname()[1]
                        _PORTS.add(port)
            env = os.environ | {
                "SM64_RL": "1",
                "SM64_RL_PORT": str(port),
                "SM64_RL_HEADLESS": "1",
                "SM64_RL_HIDDEN": "0" if self.visible else "1",
                "SM64_RL_FAST": "1",
                "SM64_RL_PIXELS": "1",
                "SM64_RL_STRICT_PIXELS": "1",
                "SM64_RL_NO_AUDIO": "1",
                "SM64_RL_WINDOW": f"{self.framebuffer[0]}x{self.framebuffer[1]}",
            }
            if self.dxgi_adapter is not None:
                env["SM64_DXGI_ADAPTER"] = str(self.dxgi_adapter)
            self._log = open(self.instance_dir / "sm64.log", "w", encoding="utf-8")
            self.proc = subprocess.Popen(
                [str(self.executable)], cwd=str(self.instance_dir), env=env, stdout=self._log, stderr=subprocess.STDOUT
            )
            deadline = time.monotonic() + self.connect_timeout
            while True:
                if self.proc.poll() is not None:
                    raise Sm64BridgeError(
                        f"SM64 exited during startup (rc={self.proc.returncode}); see {self._log.name}"
                    )
                try:
                    self.sock = socket.create_connection(("127.0.0.1", port), timeout=10.0)
                    break
                except OSError as error:
                    if time.monotonic() > deadline:
                        raise Sm64BridgeError(f"timed out connecting to SM64 bridge: {error}") from error
                    time.sleep(0.05)
            self.sock.settimeout(max(deadline - time.monotonic(), 1.0))
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._reader = _SocketReader(self.sock)
            hello = self._read_json()
            self.telem_bytes = TELEM_BYTES.get(hello.get("telem"), 0)
            if hello.get("protocol") != 2 or not self.telem_bytes or hello.get("telem_bytes") != self.telem_bytes:
                raise Sm64BridgeError(f"unexpected greeting: {hello}")
            self._read_json()
            self.sock.sendall(f"SEED {self.seed}\n".encode("ascii"))
            if self._read_json() != {"type": "seeded", "seed": self.seed}:
                raise Sm64BridgeError("native seed acknowledgment mismatch")
            self.sock.settimeout(None)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        sock, proc, log, release = self.sock, self.proc, self._log, self._release
        self.sock = self._reader = self._log = self._release = None
        self._pending = 0
        if sock is not None:
            for step in (lambda: sock.sendall(b"QUIT\n"), lambda: sock.shutdown(socket.SHUT_RDWR), sock.close):
                try:
                    step()
                except OSError:
                    pass
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
        self.proc = None
        if log is not None:
            log.close()
        if release is not None:
            release()
        _PORTS.discard(self._port)

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and self.sock is not None

    def send_act_frame(self, stick_x: int, stick_y: int, buttons: int, repeat: int = 3) -> None:
        if self.sock is None:
            raise Sm64BridgeError("bridge not connected")
        self.sock.sendall(f"ACTFRAME {stick_x} {stick_y} {buttons} {repeat}\n".encode("ascii"))
        self._pending += 1

    def recv_frame(self) -> tuple[np.ndarray, int, int]:
        if self._pending <= 0:
            raise Sm64BridgeError("recv_frame with no pending ACTFRAME")
        self._pending -= 1
        msg = self._read_json(allow_error=True)
        if msg.get("type") == "error":
            self._read_exact(self.telem_bytes)
            raise Sm64BridgeError(msg.get("message", "bridge error"))
        if msg.get("type") != "frame":
            raise Sm64BridgeError(f"unexpected ACTFRAME reply: {msg}")
        frame = np.frombuffer(self._read_exact(int(msg["size"])), dtype=np.uint8).reshape(
            int(msg["h"]), int(msg["w"]), 3
        )
        self.telem = self._read_exact(self.telem_bytes)
        return frame, int(msg.get("tick", -1)), int(msg.get("action_seq", -1))

    def act_frame(self, stick_x: int, stick_y: int, buttons: int, repeat: int = 3) -> tuple[np.ndarray, int, int]:
        self.send_act_frame(stick_x, stick_y, buttons, repeat)
        return self.recv_frame()

    def _read_exact(self, size: int) -> bytes:
        chunks, remaining = [], size
        while remaining:
            chunk = self._reader.read(remaining)
            if not chunk:
                raise Sm64BridgeError(f"short read: {size - remaining} of {size} bytes")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _read_json(self, allow_error: bool = False) -> dict:
        line = self._reader.readline()
        if not line:
            raise Sm64BridgeError("bridge closed connection")
        msg = json.loads(line)
        if not isinstance(msg, dict):
            raise Sm64BridgeError("bridge returned a non-object JSON message")
        if msg.get("type") == "error" and not allow_error:
            raise Sm64BridgeError(msg.get("message", "bridge error"))
        return msg
