import json
import socket
import struct
import threading
from pathlib import Path

import numpy as np
import pytest
import yaml

from couch.adapter import sm64_process as m

HELLO = b'{"type":"hello","protocol":2,"telem":"TELEMv1","telem_bytes":24,"seed_required":true}\n{"type":"ready"}\n'


class FakeGame:
    def __init__(self, port):
        self.server = socket.create_server(("127.0.0.1", port))
        self.lines = []
        self.returncode = None
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        conn, _ = self.server.accept()
        rd = conn.makefile("rb")
        conn.sendall(HELLO)
        seed = int(rd.readline().split()[1])
        conn.sendall(json.dumps({"type": "seeded", "seed": seed}).encode() + b"\n")
        tick = 0
        while True:
            line = rd.readline()
            self.lines.append(line)
            if not line or line.startswith(b"QUIT"):
                break
            _, sx, sy, buttons, repeat = line.split()
            tick += int(repeat)
            frame = np.full((4, 6, 3), int(buttons) & 0xFF, np.uint8)
            head = {"type": "frame", "w": 6, "h": 4, "size": frame.nbytes, "tick": tick, "action_seq": tick}
            tail = struct.pack("<IhhBBhfff", tick, 16, 1, 0, 0, 0, 1.0, 2.0, 3.0)
            conn.sendall(json.dumps(head).encode() + b"\n" + frame.tobytes() + tail)
        conn.close()
        self.server.close()

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0

    def wait(self, timeout=None):
        return 0


@pytest.fixture
def game(monkeypatch, tmp_path):
    games = []
    monkeypatch.setattr(m, "_verify", lambda exe: None)
    monkeypatch.setattr(
        m.subprocess,
        "Popen",
        lambda cmd, cwd, env, stdout, stderr: games.append(FakeGame(int(env["SM64_RL_PORT"]))) or games[-1],
    )
    proc = m.Sm64Process(tmp_path, seed=7, executable=tmp_path / "sm64.us.strict.exe", connect_timeout=5.0)
    proc.start()
    yield proc, games[0]
    proc.close()


def test_lockstep_frames_and_tail(game):
    proc, fake = game
    frame, tick, seq = proc.act_frame(0, 127, 0x0008, 3)
    assert frame.shape == (4, 6, 3) and frame.dtype == np.uint8 and int(frame[0, 0, 0]) == 8
    assert tick == 3 and struct.unpack("<IhhBBhfff", proc.telem)[1] == 16
    proc.send_act_frame(0, 0, 0, 3)
    proc.send_act_frame(0, 0, 0, 3)
    assert proc.recv_frame()[1] == 6 and proc.recv_frame()[1] == 9
    with pytest.raises(m.Sm64BridgeError, match="no pending"):
        proc.recv_frame()


def test_close_sends_quit_and_releases(game):
    proc, fake = game
    proc.close()
    assert fake.lines[-1].startswith(b"QUIT") and proc.proc is None and proc.sock is None
    m._lease()()


def test_boot_record_is_controller_only():
    record = yaml.safe_load((Path(__file__).resolve().parents[1] / "adapter" / "sm64_boot.yaml").read_text())
    assert record["tick_hz"] == 30
    for step in record["steps"]:
        assert set(step) == {"phase", "action", "repeat"}
        assert set(step["action"]) == {"stick", "buttons", "chunk_len"}
        assert step["action"]["stick"] == [0.0, 0.0]
