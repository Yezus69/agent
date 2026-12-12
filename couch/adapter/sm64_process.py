from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import os
import signal
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
STRICT_EXE = REPO / "binaries" / "sm64.us.strict"
TELEM_BYTES = {"TELEMv1": 24, "TELEMv2": 64}
_PORTS, _PORT_LOCK = set(), threading.Lock()
_SPAWN_LOCK = threading.Lock()
PORTS = None
PR_SET_PDEATHSIG = 1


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


def kill_children_with_parent(sig=signal.SIGKILL):
    if ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, int(sig), 0, 0, 0):
        raise Sm64BridgeError(f"prctl failed: {ctypes.get_errno()}")


def artifact(exe: Path) -> dict:
    manifest = json.loads((exe.parent / "manifest.json").read_text())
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
        gpu: int | None = None,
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
        self.gpu = gpu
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
            self.action_log = self.instance_dir.resolve() / f"actions-{uuid.uuid4().hex}.rt6"
            env = os.environ | {
                "SM64_RL_ACTION_LOG": str(self.action_log),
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
            if self.gpu is not None:
                env["SM64_RL_GPU"] = str(self.gpu)
            self._log = open(self.instance_dir / "sm64.log", "a", encoding="utf-8")
            # Fleet workers can boot concurrently, but avoid concurrent forks with Python pre-exec hooks.
            with _SPAWN_LOCK:
                self.proc = subprocess.Popen(
                    [str(self.executable)], cwd=str(self.instance_dir), env=env,
                    stdout=self._log, stderr=subprocess.STDOUT, preexec_fn=kill_children_with_parent,
                )
            deadline = time.monotonic() + self.connect_timeout
            while True:
                if self.proc.poll() is not None:
                    raise Sm64BridgeError(
                        f"SM64 exited during startup (rc={self.proc.returncode}); see {self._log.name}"
                    )
                try:
                    sock = socket.create_connection(("127.0.0.1", port), timeout=10.0)
                    # On loopback the kernel can choose the pending server port as
                    # the client's ephemeral port. No game will send a greeting.
                    if sock.getsockname() == sock.getpeername():
                        sock.close()
                        raise ConnectionRefusedError("loopback client connected to itself")
                    self.sock = sock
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

    def command(self, line: str) -> dict:
        if self.sock is None or self._pending:
            raise Sm64BridgeError("command needs a connected, idle bridge")
        self.sock.sendall(f"{line}\n".encode("ascii"))
        return self._read_json()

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
            try:
                rc = self.proc.wait(timeout=2) if self.proc is not None else None
            except subprocess.TimeoutExpired:
                rc = None
            raise Sm64BridgeError(f"bridge closed connection (game rc={rc})")
        msg = json.loads(line)
        if not isinstance(msg, dict):
            raise Sm64BridgeError("bridge returned a non-object JSON message")
        if msg.get("type") == "error" and not allow_error:
            raise Sm64BridgeError(msg.get("message", "bridge error"))
        return msg
