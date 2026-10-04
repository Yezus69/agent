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
from couch.adapter.base import STICK, stick_dir
from couch.adapter.sm64 import BOOT, MASKS, Sm64, frame_ns, stick_xy

HELLO = b'{"type":"hello","protocol":2,"telem":"TELEMv1","telem_bytes":24,"seed_required":true}\n{"type":"ready"}\n'
BOOT_FRAMES = sum(s["action"]["chunk_len"] * s["repeat"] for s in BOOT) + 3 * 33 + 30


class FakeGame:
    def __init__(self, port):
        self.server = socket.create_server(("127.0.0.1", port))
        self.lines = []
        self.seed = None
        self.returncode = None
        threading.Thread(target=self.serve, daemon=True).start()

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
        lambda cmd, cwd, env, stdout, stderr: games.append(FakeGame(int(env["SM64_RL_PORT"]))) or games[-1],
    )
    return games


@pytest.fixture
def game(games, tmp_path):
    proc = m.Sm64Process(tmp_path, seed=7, executable=tmp_path / "sm64.us.strict.exe", connect_timeout=5.0)
    proc.start()
    yield proc, games[0]
    proc.close()


@pytest.fixture
def adapter(games, tmp_path):
    ad = Sm64(tmp_path, seed=7, executable=tmp_path / "sm64.us.strict.exe")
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


def test_reset_relaunches_with_next_seed(adapter):
    ad, games = adapter
    ad.set_pad(pad(A=1))
    ad.reset()
    assert games[0].lines[-1].startswith(b"QUIT") and len(games) == 2 and games[1].seed == 8
    assert acts(games[1]) == acts(games[0])[: len(acts(games[1]))] and len(acts(games[1])) == len(acts(games[0])) - 2
    assert ad.get_frame().frame_id == BOOT_FRAMES and ad.acks() == [] and ad.pending == 0
    assert ad.set_pad(pad()) == 2 and ad.get_frame().frame_id == BOOT_FRAMES + 3


def test_close_quits_and_releases_lease(adapter):
    ad, games = adapter
    ad.close()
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
        assert len(ad.telem) == 24
        t = time.perf_counter()
        ad.reset()
        reset_s = time.perf_counter() - t
        assert ad.get_frame().frame_id == ids[0] and ad.get_frame().rgb.shape == (240, 320, 3)
        print(f"boot {boot_s:.2f}s tick {ms:.2f}ms reset {reset_s:.2f}s")
    finally:
        ad.close()


def test_carry_save_on_equal_stars(tmp_path):
    from couch.adapter.fleet import carry_save, saved_stars

    def save(path, stars, tag):
        f = bytearray(0x38)
        f[12:12 + stars], f[40] = b"\x01" * stars, tag
        f[0x34:0x36] = b"AD"
        f[0x36:0x38] = (sum(f[:0x36]) & 0xFFFF).to_bytes(2, "little")
        path.write_bytes(bytes(f))
        return path

    src, dst, new = save(tmp_path / "a.bin", 2, 1), save(tmp_path / "b.bin", 2, 2), tmp_path / "new" / "c.bin"
    carry_save(src, dst)
    assert dst.read_bytes()[40] == 2 and saved_stars(dst) == 2
    import os
    os.utime(src, (os.path.getmtime(dst) + 5, os.path.getmtime(dst) + 5))
    carry_save(src, dst)
    assert dst.read_bytes() == src.read_bytes() and saved_stars(dst) == 2
    carry_save(save(src, 1, 3), dst)
    assert saved_stars(dst) == 2
    carry_save(tmp_path / "missing.bin", new)
    assert not new.exists()
    carry_save(src, new)
    assert saved_stars(new) == 1


def valid_save(path, stars, tag=0):
    f = bytearray(0x38)
    f[12:12 + stars], f[40] = b"\x01" * stars, tag
    f[0x34:0x36] = b"AD"
    f[0x36:0x38] = (sum(f[:0x36]) & 0xFFFF).to_bytes(2, "little")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(f))
    return bytes(f)


def test_fresher_and_sync_saves(tmp_path):
    from couch.adapter.fleet import SAVE, fresher, sync_saves

    class Fleet:
        n = 2

        def __init__(self):
            self.resets = []

        def _reset(self, j):
            self.resets.append(j)

    old, new = tmp_path / "old", tmp_path / "new"
    a = valid_save(old / "sim0" / SAVE, 3, 1)
    valid_save(new / "sim0" / SAVE, 2, 2)
    valid_save(old / "sim1" / SAVE, 1, 3)
    valid_save(new / "sim1" / SAVE, 1, 3)
    assert fresher(old / "sim0" / SAVE, new / "sim0" / SAVE) and not fresher(old / "sim1" / SAVE, new / "sim1" / SAVE)
    assert not fresher(new / "sim0" / SAVE, old / "sim0" / SAVE) and not fresher(tmp_path / "none", new / "sim0" / SAVE) and fresher(old / "sim0" / SAVE, tmp_path / "none")
    fleet = Fleet()
    assert sync_saves(old, new, fleet) == [0] and fleet.resets == [0] and (new / "sim0" / SAVE).read_bytes() == a
    assert sync_saves(old, new, fleet) == [] and fleet.resets == [0]


def test_worker_carries_a_save_written_after_the_spare_booted(tmp_path, monkeypatch):
    import multiprocessing as mp
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from couch.adapter import fleet as fl
    from couch.adapter.fleet import SAVE, TELEM

    fleets = []

    class Sim:
        def __init__(self, d):
            self.d, self.frame = d, type("F", (), {"rgb": np.zeros((4, 6, 3), np.uint8)})()
            self.booted = (d / SAVE).read_bytes() if (d / SAVE).exists() else None
            self.telem = b"\0" * TELEM.itemsize

        def set_pad(self, a):
            pass

        def acks(self):
            return []

        def get_frame(self):
            return self.frame

    class Fleet:
        def __init__(self, m, d, seed, framebuffer, adapters, exe):
            time.sleep(0.05)
            self.n, self.d, self.resets = m, Path(d), []
            self.sims = [Sim(self.d / f"sim{j}") for j in range(m)]
            self.pool = ThreadPoolExecutor(m)
            fleets.append(self)

        def telem(self):
            return np.zeros(self.n, TELEM)

        def send(self, full):
            pass

        def _reset(self, j):
            self.resets.append(j)
            self.sims[j] = Sim(self.d / f"sim{j}")

        def close(self):
            pass

    monkeypatch.setattr(fl, "Fleet", Fleet)
    monkeypatch.setattr(fl.sm64_process, "kill_children_with_parent", lambda: None)
    n, fb = 1, (6, 4)
    bufs = (mp.RawArray("B", n * 6 * 4 * 3), mp.RawArray("B", n * TELEM.itemsize), mp.RawArray("i", n * 2), mp.RawArray("B", n), mp.RawArray("B", n), mp.RawArray("B", n))
    a, b = mp.Pipe()
    old = valid_save(tmp_path / "w0a" / "sim0" / SAVE, 1, 1)
    t = threading.Thread(target=fl._work, args=(0, 0, 1, n, str(tmp_path), 0, fb, (0,), "exe", 3, 3, (0, 0), [0, 1], [25, 2], 0.0, bufs, b), daemon=True)
    t.start()
    assert a.recv() > 0 and len(fleets) == 1 and fleets[0].sims[0].booted == old
    a.send(-1)
    a.recv()
    time.sleep(0.3)
    assert len(fleets) == 2 and fleets[1].sims[0].booted == old
    new = valid_save(tmp_path / "w0a" / "sim0" / SAVE, 2, 7)
    for _ in range(2):
        a.send(-1)
        a.recv()
    assert np.frombuffer(bufs[3], np.bool_)[0]
    assert fleets[1].resets == [0] and fleets[1].sims[0].booted == new and (tmp_path / "w0b" / "sim0" / SAVE).read_bytes() == new
    a.send(None)
    t.join(5)


def test_worker_wipe_starts_a_new_game_and_flags_it(tmp_path, monkeypatch):
    import multiprocessing as mp
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from couch.adapter import fleet as fl
    from couch.adapter.fleet import SAVE, TELEM

    fleets = []

    class Sim:
        def __init__(self, d):
            self.frame = type("F", (), {"rgb": np.zeros((4, 6, 3), np.uint8)})()
            self.booted = (d / SAVE).read_bytes() if (d / SAVE).exists() else None
            self.telem = b"\0" * TELEM.itemsize

        def set_pad(self, a):
            pass

        def acks(self):
            return []

        def get_frame(self):
            return self.frame

    class Fleet:
        def __init__(self, m, d, seed, framebuffer, adapters, exe):
            self.n, self.d = m, Path(d)
            self.sims = [Sim(self.d / f"sim{j}") for j in range(m)]
            self.pool = ThreadPoolExecutor(m)
            fleets.append(self)

        def telem(self):
            return np.zeros(self.n, TELEM)

        def send(self, full):
            pass

        def _reset(self, j):
            raise AssertionError(j)

        def close(self):
            pass

    monkeypatch.setattr(fl, "Fleet", Fleet)
    monkeypatch.setattr(fl.sm64_process, "kill_children_with_parent", lambda: None)
    n = 1
    bufs = tuple(mp.RawArray(t, k) for t, k in (("B", n * 6 * 4 * 3), ("B", n * TELEM.itemsize), ("i", n * 2), ("B", n), ("B", n), ("B", n)))
    a, b = mp.Pipe()
    valid_save(tmp_path / "w0a" / "sim0" / SAVE, 3)
    valid_save(tmp_path / "w0b" / "sim0" / SAVE, 3)
    t = threading.Thread(target=fl._work, args=(0, 0, 1, n, str(tmp_path), 0, (6, 4), (0,), "exe", 3, 3, (0, 0), [0, 1], [25, 2], 1.0, bufs, b), daemon=True)
    t.start()
    a.recv()
    assert fleets[0].sims[0].booted is None
    wiped = []
    for _ in range(4):
        a.send(-1)
        a.recv()
        wiped.append(bool(np.frombuffer(bufs[5], np.bool_)[0]))
    a.send(None)
    t.join(5)
    assert len(fleets) >= 2 and all(f.sims[0].booted is None for f in fleets) and True in wiped
    assert not (tmp_path / "w0a" / "sim0" / SAVE).exists() and not (tmp_path / "w0b" / "sim0" / SAVE).exists()


def test_relaunch_boots_a_new_game_beside_the_old_one_and_only_a_wipe_deletes_the_save(games, tmp_path):
    from couch.adapter.fleet import SAVE, Fleet

    fleet = Fleet(2, tmp_path, 0, exe=tmp_path / "sm64.us.strict.exe")
    for j in range(2):
        (tmp_path / f"sim{j}" / SAVE).write_bytes(b"x")
    old = fleet.sims[0]
    new = fleet.relaunch(0, True)
    assert old.proc.alive and new.proc.alive and new.proc.instance_dir == old.proc.instance_dir and new.proc.seed == old.proc.seed + 1
    assert not (tmp_path / "sim0" / SAVE).exists()
    fleet.swap(0, new)
    kept = fleet.relaunch(1, False)
    assert (tmp_path / "sim1" / SAVE).exists()
    fleet.swap(1, kept)
    fleet.pool.shutdown()
    assert fleet.sims == [new, kept] and not old.proc.alive and new.proc.alive
    fleet.close()


def test_worker_relaunches_a_requested_env_in_the_background_and_flags_only_a_wipe(tmp_path, monkeypatch):
    import multiprocessing as mp
    from concurrent.futures import ThreadPoolExecutor

    from couch.adapter import fleet as fl
    from couch.adapter.fleet import TELEM

    class Sim:
        frame, telem = type("F", (), {"rgb": np.zeros((4, 6, 3), np.uint8)})(), b"\0" * TELEM.itemsize

        def set_pad(self, a):
            pass

        def acks(self):
            return []

        def get_frame(self):
            return self.frame

    class Fleet:
        def __init__(self, m, d, seed, framebuffer, adapters, exe):
            self.n, self.sims, self.pool, self.made = m, [Sim() for _ in range(m)], ThreadPoolExecutor(m), []
            fleets.append(self)

        def telem(self):
            return np.zeros(self.n, TELEM)

        def send(self, full):
            pass

        def relaunch(self, j, wipe):
            time.sleep(0.2)
            self.made.append((j, wipe))
            return Sim()

        def swap(self, j, sim):
            self.sims[j] = sim

        def close(self):
            pass

    fleets = []
    monkeypatch.setattr(fl, "Fleet", Fleet)
    monkeypatch.setattr(fl.sm64_process, "kill_children_with_parent", lambda: None)
    n = 2
    bufs = tuple(mp.RawArray(t, k) for t, k in (("B", n * 6 * 4 * 3), ("B", n * TELEM.itemsize), ("i", n * 2), ("B", n), ("B", n), ("B", n)))
    _, _, _, dones, wants, wiped = fl._views(*bufs, n, (4, 6))
    a, b = mp.Pipe()
    t = threading.Thread(target=fl._work, args=(0, 0, 2, n, str(tmp_path), 0, (6, 4), (0,), "exe", 1000, 1000, (0, 0), [0, 1], [25, 2], 1.0, bufs, b), daemon=True)
    t.start()
    a.recv()
    first = list(fleets[0].sims)
    wants[0], wants[1], seen = 2, 1, []
    for _ in range(25):
        a.send(-1)
        a.recv()
        seen.append((dones.copy(), wiped.copy()))
        time.sleep(0.03)
    a.send(None)
    t.join(5)
    d, w = np.array([x[0] for x in seen]), np.array([x[1] for x in seen])
    assert d.sum(0).tolist() == [1, 1] and w.sum(0).tolist() == [1, 0] and (d[:, 0] == w[:, 0]).all() and not d[:2].any() and not wants.any()
    assert len(fleets) == 1 and sorted(fleets[0].made) == [(0, True), (1, False)] and all(x is not y for x, y in zip(first, fleets[0].sims))
