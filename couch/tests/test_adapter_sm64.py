import json
import os
import socket
import struct
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from couch.adapter import sm64_process as m
from couch.adapter.base import CELLS, STICK, stick_cell, stick_dir
from couch.adapter.sm64 import BOOT, MASKS, Sm64, frame_ns, stick_xy

HELLO = b'{"type":"hello","protocol":2,"telem":"TELEMv1","telem_bytes":24,"seed_required":true}\n{"type":"ready"}\n'
BOOT_FRAMES = sum(s["action"]["chunk_len"] * s["repeat"] for s in BOOT) + 3 * 33 + 30


class FakeGame:
    def __init__(self, port):
        self.server = socket.create_server(("127.0.0.1", port))
        self.lines = []
        self.seed = None
        self.returncode = None
        self.server_thread = threading.Thread(target=self.serve, daemon=True)
        self.server_thread.start()

    def serve(self):
        conn, _ = self.server.accept()
        rd = conn.makefile("rb")
        conn.sendall(HELLO)
        self.seed = int(rd.readline().split()[1])
        conn.sendall(json.dumps({"type": "seeded", "seed": self.seed}).encode() + b"\n")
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
def games(monkeypatch):
    games = []
    monkeypatch.setattr(m, "_verify", lambda exe: None)
    monkeypatch.setattr(
        m.subprocess,
        "Popen",
        lambda cmd, cwd, env, stdout, stderr, preexec_fn: games.append(FakeGame(int(env["SM64_RL_PORT"]))) or games[-1],
    )
    return games


@pytest.fixture
def game(games, tmp_path):
    proc = m.Sm64Process(tmp_path, seed=7, executable=tmp_path / "sm64.us.strict", connect_timeout=5.0)
    proc.start()
    yield proc, games[0]
    proc.close()


def test_self_connection_during_startup_is_closed_and_retried(games, tmp_path, monkeypatch):
    real_connect = socket.create_connection
    attempts = []

    class Loop:
        closed = False

        def getsockname(self):
            return attempts[0]

        getpeername = getsockname

        def close(self):
            self.closed = True

    loop = Loop()

    def connect(address, timeout):
        attempts.append(address)
        return loop if len(attempts) == 1 else real_connect(address, timeout)

    monkeypatch.setattr(socket, "create_connection", connect)
    proc = m.Sm64Process(tmp_path, seed=11, executable=tmp_path / "sm64.us.strict", connect_timeout=5.0)
    try:
        proc.start()
        assert loop.closed and len(attempts) == 2
        assert games[0].seed == 11
    finally:
        proc.close()


@pytest.fixture
def adapter(games, tmp_path):
    ad = Sm64(tmp_path, seed=7, executable=tmp_path / "sm64.us.strict")
    yield ad, games
    ad.close()


def acts(fake):
    return [tuple(int(x) for x in ln.split()[1:]) for ln in fake.lines if ln.startswith(b"ACTFRAME")]


def pad(cell=12, **btn):
    a = np.zeros(15, np.int16)
    a[0] = cell
    for k, v in btn.items():
        a[1 + Sm64.action_spec.names["btn"].index(k)] = v
    return a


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


def test_stick_cells():
    assert stick_xy(STICK["center"]) == (0, 0) and stick_dir(12)[2] == 0
    assert stick_xy(STICK["forward"]) == (0, 127) and stick_xy(STICK["back"]) == (0, -127)
    assert stick_xy(STICK["left"]) == (-127, 0) and stick_xy(STICK["right"]) == (127, 0)
    assert stick_xy(STICK["forward_left"]) == (-90, 90) and stick_xy(STICK["back_right"]) == (90, -90)
    assert stick_xy(STICK["half_forward"]) == (0, 40) and stick_xy(STICK["half_left"]) == (-40, 0)
    assert stick_xy(STICK["half_back_right"]) == (28, -28) and stick_xy(STICK["half_forward_left"]) == (-28, 28)
    assert stick_xy(23) == (57, 114) and stick_dir(23)[2] == 2
    assert len(set(STICK.values())) == 17 and all(0 <= c < 25 for c in STICK.values())
    names = ("none", "up", "up-right", "right", "down-right", "down", "down-left", "left", "up-left")
    assert [stick_cell(s) for s in names] == [12, 22, 24, 14, 4, 2, 0, 10, 20] and [stick_cell(s, True) for s in names] == [12, 17, 18, 13, 8, 7, 6, 11, 16]
    assert [stick_xy(stick_cell(s)) for s in names] == [(0, 0), (0, 127), (90, 90), (127, 0), (90, -90), (0, -127), (-90, -90), (-127, 0), (-90, 90)]


def test_sharded_fleet_send_recv():
    from types import SimpleNamespace

    from couch.adapter.fleet import ShardedFleet

    calls = []
    fleet = ShardedFleet.__new__(ShardedFleet)
    fleet._acts = np.zeros((2, 3), np.int32)
    fleet.frames = np.zeros((2, 4, 6, 3), np.uint8)
    fleet.conns = [SimpleNamespace(send=lambda cmd, i=i: calls.append(("send", i, cmd)),
                                   poll=lambda timeout, i=i: calls.append(("poll", i, timeout)) or True,
                                   recv=lambda i=i: calls.append(("recv", i)) or float(i + 1)) for i in range(2)]
    pad = np.arange(6).reshape(2, 3)
    fleet.send(pad)
    np.testing.assert_array_equal(fleet._acts, pad)
    assert calls == [("send", 0, -1), ("send", 1, -1)]
    assert fleet.recv() is fleet.frames and fleet.work_s == [1.0, 2.0]
    expected = [("send", 0, -1), ("send", 1, -1), ("poll", 0, 300), ("recv", 0), ("poll", 1, 300), ("recv", 1)]
    assert calls == expected
    calls.clear()
    assert fleet.step(pad + 1) is fleet.frames and calls == expected
    np.testing.assert_array_equal(fleet._acts, pad + 1)


def test_action_spec():
    spec = Sm64.action_spec
    assert spec.factors == [("stick_l", "grid", 25), ("btn", "tap_hold", 14)] and len(spec.names["btn"]) == 14
    assert len(set(MASKS.tolist())) == 14 and int(MASKS.sum()) == 0xFF3F
    assert Sm64.native_fps == 30 and Sm64.realtime is False and "Power Stars" in Sm64.brief


def test_boot_replays_record_then_post_boot(adapter):
    ad, games = adapter
    lines = acts(games[0])
    want = [(0, 0, s["action"]["buttons"], s["action"]["chunk_len"]) for s in BOOT for _ in range(s["repeat"])]
    want += [(0, 0, 0x8000, 3), (0, 0, 0, 30)] * 3 + [(0, 0, 0, 30)]
    assert lines == want and games[0].seed == 7
    f = ad.get_frame()
    assert f.frame_id == BOOT_FRAMES and f.capture_ns == frame_ns(BOOT_FRAMES) and f.rgb.shape == (4, 6, 3)
    assert ad.get_frame() is f and ad.acks() == []


def test_set_pad_hold_one_burst(adapter):
    ad, games = adapter
    before = ad.get_frame()
    cmd = ad.set_pad(pad(STICK["forward"], A=2, C_UP=2))
    f = ad.get_frame()
    assert cmd == 1 and acts(games[0])[-1] == (0, 127, 0x8008, 3)
    assert f.frame_id == before.frame_id + 3 and int(f.rgb[0, 0, 0]) == 8
    (ack,) = ad.acks()
    assert (ack.command_id, ack.apply_ns, ack.release_ns) == (1, before.capture_ns, None)
    assert ad.acks() == []


def test_set_pad_tap_splits_two_bursts(adapter):
    ad, games = adapter
    before = ad.get_frame()
    ad.set_pad(pad(STICK["half_right"], B=1, Z=2))
    assert ad.get_frame().frame_id == before.frame_id + 3
    assert acts(games[0])[-2:] == [(40, 0, 0x6000, 2), (40, 0, 0x2000, 1)]
    (ack,) = ad.acks()
    assert ack.release_ns == ack.apply_ns + 2 * 100_000_000 // 3 and ack.apply_ns == before.capture_ns
    ad.set_pad(pad(START=1), tap_frames=3)
    f = ad.get_frame()
    assert acts(games[0])[-1] == (0, 0, 0x1000, 3) and ad.acks()[0].release_ns == f.capture_ns


def test_pipelined_commands_get_lockstep_timestamps(adapter):
    ad, games = adapter
    t0 = ad.get_frame().capture_ns
    ids = [ad.set_pad(pad(A=1)), ad.set_pad(pad()), ad.set_pad(pad(B=2))]
    assert ids == [1, 2, 3] and ad.pending == 1
    acks = ad.acks()
    assert [a.apply_ns for a in acks] == [t0 + k * 100_000_000 for k in range(3)]
    assert [a.release_ns for a in acks] == [t0 + 200_000_000 // 3, None, None]
    assert ad.get_frame().capture_ns == t0 + 300_000_000 and ad.pending == 0


def test_telem_passthrough(adapter):
    ad, _ = adapter
    assert struct.unpack("<IhhBBhfff", ad.telem)[1:3] == (16, 1) and len(ad.telem) == 24


def test_close_quits_and_releases_lease(adapter):
    ad, games = adapter
    ad.close()
    games[0].server_thread.join(1)
    assert games[0].lines[-1].startswith(b"QUIT") and ad.proc.proc is None
    m._lease()()


@pytest.mark.skipif(not (m.STRICT_EXE.exists() and os.environ.get("COUCH_LIVE")), reason="boots the game: set COUCH_LIVE=1")
def test_live_smoke(tmp_path):
    t = time.perf_counter()
    ad = Sm64(tmp_path, seed=1)
    boot_s = time.perf_counter() - t
    try:
        rng = np.random.default_rng(0)
        f0 = ad.get_frame()
        assert f0.rgb.shape == (240, 320, 3) and f0.rgb.dtype == np.uint8
        ids, t = [f0.frame_id], time.perf_counter()
        for k in range(30):
            a = np.concatenate([[rng.integers(25)], rng.integers(3, size=14)]).astype(np.int16)
            if k == 0:
                a[1:] = 0
                a[1] = 1
            ad.set_pad(a)
            f = ad.get_frame()
            ids.append(f.frame_id)
            assert f.rgb.shape == (240, 320, 3)
        ms = (time.perf_counter() - t) * 1000 / 30
        assert np.all(np.diff(ids) == 3)
        acks = ad.acks()
        assert len(acks) == 30 and acks[0].release_ns == acks[0].apply_ns + 2 * 100_000_000 // 3
        assert [a.apply_ns for a in acks] == [frame_ns(i) for i in ids[:-1]]
        assert len(ad.telem) == ad.proc.telem_bytes == 64
        print(f"boot {boot_s:.2f}s tick {ms:.2f}ms")
    finally:
        ad.close()


def valid_save(path, stars, tag=0):
    f = bytearray(0x38)
    f[12:12 + stars], f[40] = b"\x01" * stars, tag
    f[0x34:0x36] = b"AD"
    f[0x36:0x38] = (sum(f[:0x36]) & 0xFFFF).to_bytes(2, "little")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(f))
    return bytes(f)


@pytest.fixture
def lockstep(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from couch.adapter import fleet as fl

    sims, fleets = [], []

    class Sim:
        def __init__(self, instance_dir, seed, exe, **kw):
            self.d = Path(instance_dir)
            assert all(s.closed for s in sims if s.d == self.d)
            self.d.mkdir(parents=True, exist_ok=True)
            self.booted = (self.d / fl.SAVE).read_bytes() if (self.d / fl.SAVE).exists() else None
            self.frame = SimpleNamespace(rgb=np.zeros((4, 6, 3), np.uint8))
            self.proc = SimpleNamespace(telem_bytes=fl.TELEM.itemsize)
            self.telem = b"\0" * fl.TELEM.itemsize
            self.pads, self.fail, self.closed = [], None, False
            sims.append(self)

        def set_pad(self, action):
            if self.fail == "send":
                raise m.Sm64BridgeError("simulated process failure")
            self.pads.append(action.copy())

        def get_frame(self):
            if self.fail == "recv":
                raise EOFError("simulated process failure")
            return self.frame

        def acks(self):
            return []

        def close(self):
            self.closed = True

    monkeypatch.setattr(fl, "Sm64", Sim)
    monkeypatch.setattr(fl.CTX, "Process", threading.Thread)
    monkeypatch.setattr(fl.sm64_process, "artifact", lambda exe: {"telem_bytes": fl.TELEM.itemsize})
    monkeypatch.setattr(fl.sm64_process, "kill_children_with_parent", lambda: None)
    monkeypatch.setattr(fl.sm64_process, "PORTS", None)

    def make(shards=1, prefix=(1, 1), **kw):
        fleet = fl.make(2, tmp_path, 7, shards=shards, framebuffer=(6, 4), gpus=(0,), prefix=prefix, **kw)
        fleets.append(fleet)
        return fleet

    yield make, sims
    for fleet in fleets:
        if any(p.is_alive() for p in fleet.procs):
            fleet.close()


def test_the_boot_prefix_presses_random_buttons_but_never_start(lockstep, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from couch.adapter import sm64_rt as rt

    make, sims = lockstep
    make(prefix=(200, 200))
    assert len(sims) == 2 and all(len(s.pads) == 200 and not any(p[4] for p in s.pads) and any(p[1] == 2 for p in s.pads) for s in sims)
    sent = []
    monkeypatch.setattr(rt.Sm64, "__init__", lambda self, *a, **kw: setattr(self, "proc", SimpleNamespace(sock=None)) or setattr(self, "repeat", 3))
    monkeypatch.setattr(rt.Sm64, "_send", lambda self, sx, sy, buttons, repeat: sent.append(buttons))
    monkeypatch.setattr(rt.Sm64, "get_frame", lambda self: None)
    monkeypatch.setattr(rt.RtGame, "close", lambda self: None)
    with pytest.raises(AttributeError):
        rt.RtGame(tmp_path, 7, prefix=(200, 200))
    assert len(sent) == 200 and not any(b & 0x1000 for b in sent) and any(b & 0x8000 for b in sent)


@pytest.mark.parametrize("failure", ["send", "recv"])
def test_worker_keeps_saves_and_flags_process_starts_once(lockstep, tmp_path, monkeypatch, failure):
    from couch.adapter.fleet import SAVE

    paths = [tmp_path / f"sim{j}" / SAVE for j in range(2)]
    data = [valid_save(p, j + 1, j) for j, p in enumerate(paths)]
    stamps = [p.stat().st_mtime_ns for p in paths]
    monkeypatch.setattr(Path, "unlink", lambda *a, **kw: pytest.fail("adapter deleted a file"))
    monkeypatch.setattr(Path, "write_bytes", lambda *a, **kw: pytest.fail("adapter rewrote a file"))
    make, sims = lockstep
    fleet = make()
    action = np.zeros((2, len(fleet.factors)), np.int32)
    action[:, 0] = 12
    fleet.step(action)
    assert fleet.dones().tolist() == [True, True] and len(sims) == 2
    fleet.step(action)
    assert not fleet.dones().any() and len(sims) == 2
    sims[0].fail = failure
    fleet.step(action)
    assert fleet.dones().tolist() == [True, True] and len(sims) == 4
    assert all(s.closed for s in sims[:2])
    assert sorted(s.d for s in sims[:2]) == sorted(s.d for s in sims[2:])
    assert [s.booted for s in sorted(sims[2:], key=lambda s: s.d)] == data
    assert all(len(s.pads) >= 1 for s in sims[2:])
    for _ in range(4):
        fleet.step(action)
        assert not fleet.dones().any()
    assert [p.read_bytes() for p in paths] == data
    assert [p.stat().st_mtime_ns for p in paths] == stamps


def test_scheduled_restart_relaunches_every_game_in_place_and_keeps_saves(lockstep, tmp_path, monkeypatch):
    from couch.adapter.fleet import SAVE

    paths = [tmp_path / f"sim{j}" / SAVE for j in range(2)]
    data = [valid_save(p, j + 2, j) for j, p in enumerate(paths)]
    monkeypatch.setattr(Path, "unlink", lambda *a, **kw: pytest.fail("adapter deleted a file"))
    make, sims = lockstep
    fleet = make(restart_every=3)
    action = np.zeros((2, len(fleet.factors)), np.int32)
    action[:, 0] = 12
    flags = []
    for _ in range(8):
        fleet.step(action)
        flags.append(fleet.dones().tolist())
    assert flags == [[True, True], [False, False], [True, True], [False, False], [False, False], [True, True], [False, False], [False, False]]
    assert len(sims) == 6 and all(s.closed for s in sims[:4])
    assert sorted(s.d for s in sims[4:]) == sorted(s.d for s in sims[:2])
    assert [s.booted for s in sorted(sims[4:], key=lambda s: s.d)] == data


def test_a_held_game_keeps_playing_past_its_scheduled_restart_until_the_agent_lets_go(lockstep):
    make, sims = lockstep
    fleet = make(shards=2, restart_every=3)
    action = np.zeros((2, len(fleet.factors)), np.int32)
    action[:, 0] = 12
    flags = []
    for k in range(8):
        fleet.hold(np.array([k < 5, False]))
        fleet.step(action)
        flags.append(fleet.dones().tolist())
    assert flags == [[True, True], [False, False], [False, True], [False, False], [False, False], [True, True], [False, False], [False, False]], flags


def test_second_fleet_reuses_directories_across_shards_and_start_factor(lockstep, tmp_path):
    from couch.adapter.fleet import SAVE

    make, sims = lockstep
    first = make()
    dirs = sorted(s.d for s in sims)
    data = [valid_save(d / SAVE, j + 1) for j, d in enumerate(dirs)]
    first.close()
    second = make(shards=2)
    resumed = sorted(sims[2:], key=lambda s: s.d)
    assert [s.d for s in resumed] == dirs and [s.booted for s in resumed] == data
    assert second.buttons == ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
    assert second.factors == [CELLS] + [2] * len(second.buttons)
    action = np.zeros((2, len(second.factors)), np.int32)
    action[:, 0], action[:, -1] = 12, 1
    second.send(action)
    assert second.recv().shape == (2, 4, 6, 3)
    assert [s.pads[-1][4] for s in sims[2:]] == [2, 2]
    assert sorted(tmp_path.iterdir()) == [tmp_path / "sim0", tmp_path / "sim1"]


def test_fleet_start_reaches_game(games, tmp_path):
    from couch.adapter.fleet import Fleet

    fleet = Fleet(1, tmp_path, 0, exe=tmp_path / "sm64.us.strict")
    try:
        action = pad(START=2)[None]
        fleet.step(action)
        assert acts(games[0])[-1] == (0, 0, 0x1000, 3) and action[0, 4] == 2
    finally:
        fleet.close()


@pytest.fixture
def realtime(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from couch.adapter import sm64_rt as rt
    from couch.adapter.fleet import SAVE

    sims, fleets, now = [], [], [0]

    def sleep(seconds):
        now[0] += round(seconds * 1e9)

    class Game:
        def __init__(self, instance_dir, seed, start=True, **kw):
            self.d = Path(instance_dir)
            assert all(s.closed for s in sims if s.d == self.d)
            self.d.mkdir(parents=True, exist_ok=True)
            self.booted = (self.d / SAVE).read_bytes() if (self.d / SAVE).exists() else None
            self._seq, self.closed, self.fail = 1, False, None
            self._ready = threading.Event()
            self.history = SimpleNamespace(read=lambda *args: {"complete": False, "segments": []})
            self.pads = []
            sims.append(self)
            if start:
                self.start()

        def start(self, wait=True):
            self._ready.set()

        def act(self, sx, sy, buttons):
            if self.fail == "send":
                raise m.Sm64BridgeError("simulated process failure")
            self.pads.append((sx, sy, buttons))
            self._seq += 1
            return now[0]

        def newest(self):
            if self.fail == "recv":
                raise m.Sm64BridgeError("simulated reader failure")
            meta = dict.fromkeys(rt.META, 0)
            meta.update(frame_seq=self._seq, applied_action_seq=self._seq, capture_ns=now[0], dropped_frames=0)
            return np.zeros((4, 6, 3), np.uint8), meta

        def close(self):
            self.closed = True

    monkeypatch.setattr(rt, "RtGame", Game)
    monkeypatch.setattr(rt, "time", SimpleNamespace(perf_counter_ns=lambda: now[0], sleep=sleep))

    def make():
        fleet = rt.RtFleet(2, tmp_path, 7, framebuffer=(6, 4), prefix=(0, 0))
        fleets.append(fleet)
        return fleet

    yield make, sims
    for fleet in fleets:
        fleet.close()


@pytest.mark.parametrize("failure", ["send", "recv"])
def test_rt_keeps_saves_and_flags_process_starts_once(realtime, tmp_path, monkeypatch, failure):
    from couch.adapter.fleet import SAVE

    paths = [tmp_path / f"sim{j}" / SAVE for j in range(2)]
    data = [valid_save(p, j + 1) for j, p in enumerate(paths)]
    stamps = [p.stat().st_mtime_ns for p in paths]
    monkeypatch.setattr(Path, "unlink", lambda *a, **kw: pytest.fail("adapter deleted a file"))
    monkeypatch.setattr(Path, "write_bytes", lambda *a, **kw: pytest.fail("adapter rewrote a file"))
    make, sims = realtime
    fleet = make()
    action = np.zeros((2, len(fleet.factors)), np.int32)
    action[:, 0], action[:, -1] = 12, 1
    assert fleet.step(action).shape == (2, 4, 6, 3) and fleet.dones().tolist() == [True, True]
    assert fleet.buttons[-1] == "START" and fleet.factors == [CELLS] + [2] * len(fleet.buttons)
    first = fleet.sims.copy()
    assert [s.pads[-1][2] for s in first] == [0x1000, 0x1000]
    np.testing.assert_array_equal(fleet.executed_actions(), action)
    fleet.step(action)
    assert not fleet.dones().any()
    first[0].fail = failure
    fleet.submit(action)
    if failure == "send":
        fleet._boots[0].result(timeout=2)
    fleet.step(action)
    if not fleet.live()[0]:
        fleet._boots[0].result(timeout=2)
        fleet.step(action)
    assert fleet.dones().tolist() == [True, False] and len(sims) == 3
    assert first[0].closed and fleet.sims[0].d == first[0].d and fleet.sims[0].booted == data[0]
    for _ in range(4):
        fleet.step(action)
        assert not fleet.dones().any() and fleet.live().all()
    assert len(sims) == 3 and [p.read_bytes() for p in paths] == data
    assert [p.stat().st_mtime_ns for p in paths] == stamps
    assert fleet.late_actions().tolist() == [False, False]
    assert fleet.deadline_stats()["late_decisions"] == 0


def test_second_rt_fleet_reuses_directories(realtime):
    from couch.adapter.fleet import SAVE

    make, sims = realtime
    first = make()
    action = np.zeros((2, len(first.factors)), np.int32)
    action[:, 0] = 12
    first.step(action)
    dirs = [s.d for s in first.sims]
    data = [valid_save(d / SAVE, j + 1) for j, d in enumerate(dirs)]
    first.close()
    second = make()
    second.step(action)
    assert [s.d for s in second.sims] == dirs and [s.booted for s in second.sims] == data
    assert second.dones().tolist() == [True, True]


@pytest.mark.parametrize("rt_first", [False, True])
def test_fleets_share_save_lineages(lockstep, realtime, tmp_path, rt_first):
    from couch.adapter.fleet import SAVE

    lock_make, lock_sims = lockstep
    rt_make, _ = realtime
    action = np.zeros((2, 9), np.int32)
    action[:, 0] = 12
    first = rt_make() if rt_first else lock_make(shards=2)
    first.step(action)
    paths = [tmp_path / f"sim{j}" / SAVE for j in range(2)]
    data = [valid_save(path, j + 1) for j, path in enumerate(paths)]
    first.close()
    second = lock_make(shards=1) if rt_first else rt_make()
    second.step(action)
    if rt_first:
        assert [s.booted for s in sorted(lock_sims[-2:], key=lambda s: s.d)] == data
    else:
        assert [s.booted for s in second.sims] == data
    assert [path.read_bytes() for path in paths] == data
    assert sorted(tmp_path.iterdir()) == [path.parent for path in paths]


class CrashingGame(FakeGame):
    def serve(self):
        conn, _ = self.server.accept()
        rd = conn.makefile("rb")
        conn.sendall(HELLO)
        self.seed = int(rd.readline().split()[1])
        conn.sendall(json.dumps({"type": "seeded", "seed": self.seed}).encode() + b"\n")
        rd.readline()
        self.returncode = 139
        conn.close()
        self.server.close()

    def wait(self, timeout=None):
        return self.returncode


def test_the_game_log_survives_a_restart_and_a_dropped_bridge_names_the_exit_code(monkeypatch, tmp_path):
    games = []

    def popen(cmd, cwd, env, stdout, stderr, preexec_fn):
        stdout.write(f"boot {len(games)}\n")
        stdout.flush()
        games.append((CrashingGame if games else FakeGame)(int(env["SM64_RL_PORT"])))
        return games[-1]

    monkeypatch.setattr(m, "_verify", lambda exe: None)
    monkeypatch.setattr(m.subprocess, "Popen", popen)
    for crash in (False, True):
        p = m.Sm64Process(tmp_path, seed=7, executable=tmp_path / "sm64.us.strict", connect_timeout=5.0)
        p.start()
        if crash:
            with pytest.raises(m.Sm64BridgeError, match="rc=139"):
                p.act_frame(0, 0, 0, 3)
        else:
            p.act_frame(0, 0, 0, 3)
        p.close()
    assert (tmp_path / "sm64.log").read_text().splitlines() == ["boot 0", "boot 1"]


def test_an_agent_restart_relaunches_only_that_lockstep_game_in_place_and_keeps_its_save(lockstep, tmp_path, monkeypatch):
    from couch.adapter.fleet import SAVE

    paths = [tmp_path / f"sim{j}" / SAVE for j in range(2)]
    data = [valid_save(p, j + 3, j) for j, p in enumerate(paths)]
    monkeypatch.setattr(Path, "unlink", lambda *a, **kw: pytest.fail("adapter deleted a file"))
    make, sims = lockstep
    fleet = make(prefix=(5, 5))
    action = np.zeros((2, len(fleet.factors)), np.int32)
    action[:, 0] = 12
    fleet.step(action)
    fleet.step(action)
    fleet.restart(np.array([True, False]))
    fleet.step(action)
    assert fleet.dones().tolist() == [True, False] and len(sims) == 3
    old0, old1 = (next(s for s in sims[:2] if s.d == paths[j].parent) for j in range(2))
    assert old0.closed and not old1.closed and sims[2].d == old0.d and sims[2].booted == data[0]
    assert len(sims[2].pads) >= 5 and not any(p[4] for p in sims[2].pads[:5])
    fleet.step(action)
    assert not fleet.dones().any() and len(sims) == 3 and [p.read_bytes() for p in paths] == data


def test_an_agent_restart_relaunches_only_that_realtime_game(realtime):
    make, sims = realtime
    fleet = make()
    action = np.zeros((2, len(fleet.factors)), np.int32)
    action[:, 0] = 12
    fleet.step(action)
    fleet.step(action)
    first = fleet.sims.copy()
    fleet.restart(np.array([False, True]))
    assert fleet.live().tolist() == [True, False]
    fleet._boots[1].result(timeout=2)
    fleet.step(action)
    assert fleet.dones().tolist() == [False, True] and first[1].closed and not first[0].closed and fleet.sims[1].d == first[1].d


EARNED = bytes.fromhex("000000000000000001000000200000000000000000000000000000000000000000000000000200000000000000000000000000004144a800")
MENU = bytes.fromhex("fcffff3fabaaaa2a565555150100000000000000000000000000000049480907") * 2


def game_save(path, stars=None, flags=1, coins=0, block=None):
    f = bytearray(block or bytes(56))
    if block is None:
        f[8:12] = flags.to_bytes(4, "little")
        for course, bits in (stars or {}).items():
            f[12 + course] = bits
        f[37] = coins
        f[52:54] = b"AD"
        f[54:56] = (sum(f[:54]) & 0xFFFF).to_bytes(2, "little")
    empty = bytearray(56)
    empty[52:54], empty[54:56] = b"AD", (ord("A") + ord("D")).to_bytes(2, "little")
    b = bytes(f) * 2 + bytes(empty) * 6 + MENU
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b)
    return b


def game_accepts(block):
    return block[52:54] == b"AD" and int.from_bytes(block[54:56], "little") == sum(block[:54]) & 0xFFFF


def test_summit_exam_counts_only_the_new_king_bit_per_body(tmp_path):
    from scripts.summit import exam_result
    import hashlib
    import json

    start = tmp_path / "initial.sav"
    digest = hashlib.sha256(game_save(start, block=EARNED)).hexdigest()
    cfg = {"frozen": 1, "rt": 1, "envs": 2, "seed": 5, "starting_saves": [digest] * 2}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    meta = {"ticks": 2, "rt": {"controller_intervals": 4, "tick_hz": 10}, "wall_seconds": .2, "frame_to_pad_ms": {"p95": 42.}}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    (tmp_path / "telem").mkdir()
    (tmp_path / "telem/t00000000.npz").touch()
    other, king = [tmp_path / "sims" / f"sim{i}" / "sm64_save_file.bin" for i in range(2)]
    game_save(other, {0: 0x22, 1: 1})
    game_save(king, {0: 0x21})
    D = {"level": np.array([[9, 9], [6, 9]]), "action": np.array([[1, 0x1302], [0, 0x1302]]), "stars": np.array([[1, 1], [2, 1]])}
    out = exam_result(tmp_path, D, start)
    assert out["king_star_saved_bodies"] == [1] and out["king_star_saved_rate"] == .5
    assert out["bob_star_pickups_for_film"] == [[1, 0], [0, 1]] and out["king_pickup_unresolved_bodies"] == [0]
    with pytest.raises(ValueError, match="already present"):
        exam_result(tmp_path, D, king)
    with pytest.raises(ValueError, match="starting_saves"):
        exam_result(tmp_path, D, None)
    invalid = bytearray(king.read_bytes())
    invalid[54] ^= 1
    invalid[110] ^= 1
    king.write_bytes(invalid)
    with pytest.raises(ValueError, match="invalid"):
        exam_result(tmp_path, D, start)


def test_lineage_save_keeps_every_star_any_body_saved_in_a_file_the_game_accepts(tmp_path):
    from couch.adapter.fleet import merge_saves, save_stars

    assert game_accepts(EARNED) and save_stars(EARNED) == 1
    lineage = tmp_path / "lineage" / "sm64_save_file.bin"
    game_save(lineage, block=EARNED)
    body = game_save(tmp_path / "sim0" / "sm64_save_file.bin", {1: 0x01, 2: 0x80}, flags=1 | 0x800 | 0x10000, coins=9)
    corrupt = bytearray(game_save(tmp_path / "sim1" / "sm64_save_file.bin", {3: 0x7F}))
    corrupt[54] ^= 1
    corrupt[110] ^= 1
    (tmp_path / "sim1" / "sm64_save_file.bin").write_bytes(bytes(corrupt))
    game_save(tmp_path / "sim2" / "sm64_save_file.bin", {4: 0x7F}, flags=0)
    paths = [lineage] + [tmp_path / f"sim{j}" / "sm64_save_file.bin" for j in range(4)]
    assert merge_saves(paths, lineage) == 2
    out = lineage.read_bytes()
    assert len(out) == 512 and out[:56] == out[56:112] and out[112:448] == body[112:448] and out[448:] == MENU
    a = out[:56]
    assert game_accepts(a)
    assert a[12] == 0x20 and a[13] == 0x01 and a[14] == 0x80 and a[15] == 0 and a[16] == 0
    assert int.from_bytes(a[8:12], "little") == 1 | 0x800 and a[37] == 9
    assert merge_saves([lineage, tmp_path / "missing.bin"], tmp_path / "sim9" / "sm64_save_file.bin") == 2
    assert (tmp_path / "sim9" / "sm64_save_file.bin").read_bytes() == out
    assert merge_saves([tmp_path / "sim1" / "sm64_save_file.bin"], tmp_path / "x.bin") == -1 and not (tmp_path / "x.bin").exists()


def test_telem_keeps_optional_signed_camera_yaw_in_eval_archive(tmp_path):
    from couch.adapter.sm64_rt import TELEM
    from couch.adapter.sm64_senses import Judge as Telem

    packet = np.zeros(2, dtype=TELEM)
    packet["cam_yaw"] = [16384, -32768]
    packet["z"] = [17., 32.]
    for available in [True, False]:
        run = tmp_path / str(available)
        store = Telem(run)
        data = packet if available else {k: packet[k] for k in packet.dtype.names if k != "cam_yaw"}
        store.add(3, data)
        store.flush()
        with np.load(run / "telem/t00000003.npz") as archive:
            assert ("cam_yaw" in archive) == available
            assert archive["pos"][0, :, 2].tolist() == [17., 32.]
            if available:
                assert archive["cam_yaw"].tolist() == [[16384, -32768]]
