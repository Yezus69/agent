import itertools
import multiprocessing as mp
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from couch.adapter import sm64_process
from couch.adapter.base import CELLS
from couch.adapter.sm64 import BUTTONS, PAD_BUTTONS, Sm64, body_seed, boot_buttons

TELEM = np.dtype(
    [
        ("timer", "<u4"),
        ("level", "<i2"),
        ("area", "<i2"),
        ("flags", "u1"),
        ("pad", "u1"),
        ("stars", "<i2"),
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
    ]
)
TELEM2 = np.dtype(
    TELEM.descr
    + [
        ("cam", "<f4", 3),
        ("focus", "<f4", 3),
        ("fvel", "<f4"),
        ("action", "<u4"),
        ("face_yaw", "<i2"),
        ("cam_yaw", "<i2"),
        ("health", "<i2"),
        ("pad2", "<u2"),
    ]
)
TELEMS = {d.itemsize: d for d in (TELEM, TELEM2)}
SAVE = "sm64_save_file.bin"
CTX = mp.get_context("spawn")


def save_stars(block):
    return sum(bin(x & 0x7F).count("1") for x in block[12:37]) + bin(block[11] & 0x1F).count("1")


def merge_saves(paths, out):
    import fcntl

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.parent / ".merge.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        saves = []
        for p in map(Path, paths):
            b = p.read_bytes() if p.is_file() else b""
            if len(b) == 512:
                saves.append(b)
        buf = bytearray(saves[0]) if saves else bytearray()
        best = -1
        for slot in range(0, 448, 112):
            copies = (b[offset:offset + 56] for b in saves for offset in (slot, slot + 56))
            blocks = [s for s in copies if s[52:54] == b"AD" and int.from_bytes(s[54:56], "little") == sum(s[:54]) & 0xFFFF and s[8] & 1]
            if not blocks:
                continue
            f, flags = bytearray(56), 0
            for s in blocks:
                flags |= int.from_bytes(s[8:12], "little")
                f[12:37] = bytes(x | y for x, y in zip(f[12:37], s[12:37]))
                f[37:52] = bytes(max(x, y) for x, y in zip(f[37:52], s[37:52]))
            f[8:12] = (flags & ~0xF0000).to_bytes(4, "little")
            f[52:54] = b"AD"
            f[54:56] = (sum(f[:54]) & 0xFFFF).to_bytes(2, "little")
            buf[slot:slot + 112] = f * 2
            best = max(best, save_stars(f))
        if best < 0:
            return -1
        if not out.is_file() or out.read_bytes() != bytes(buf):
            tmp = out.with_name(out.name + ".tmp")
            tmp.write_bytes(bytes(buf))
            os.replace(tmp, out)
        return best


class Fleet:
    def __init__(self, n, run_dir, seed, framebuffer=(320, 240), gpus=(None,), exe=sm64_process.STRICT_EXE,
                 first=0, legacy_boot=True, seeds=None):
        self.n = n
        self.factors = [CELLS] + [3] * 14
        if seeds is None:
            seeds = [body_seed(seed, i, legacy_boot) for i in range(n)]
        if len(seeds) != n:
            raise ValueError("need one seed per game")
        self.pool = ThreadPoolExecutor(n)
        futs = [self.pool.submit(Sm64, Path(run_dir) / f"sim{first + i}", int(s), exe, framebuffer=framebuffer,
                                 exclusive=False, gpu=gpus[i % len(gpus)], legacy_boot=legacy_boot)
                for i, s in enumerate(seeds)]
        sims, err = [], None
        for f in futs:
            try:
                sims.append(f.result())
            except Exception as e:
                err = e
        if err is not None:
            for sim in sims:
                sim.close()
            self.pool.shutdown()
            raise err
        self.sims = sims
        self.frame_hw = self.sims[0].frame.rgb.shape[:2]
        self.dtype = TELEMS[self.sims[0].proc.telem_bytes]

    def send(self, actions):
        for sim, a in zip(self.sims, actions, strict=True):
            sim.set_pad(a)
            sim.acks()

    def recv(self):
        return np.stack([sim.get_frame().rgb for sim in self.sims])

    def step(self, actions):
        self.send(actions)
        return self.recv()

    def telem(self):
        return np.frombuffer(b"".join(sim.telem for sim in self.sims), self.dtype)

    def close(self):
        for sim in self.sims:
            sim.close()
        self.pool.shutdown()


def _views(fb, tb, ab, db, wb, hb, n, hw):
    return (
        np.frombuffer(fb, np.uint8).reshape(n, *hw, 3),
        np.frombuffer(tb, TELEMS[len(tb) // n]),
        np.frombuffer(ab, np.int32).reshape(n, -1),
        np.frombuffer(db, np.bool_),
        np.frombuffer(wb, np.bool_),
        np.frombuffer(hb, np.bool_),
    )


def _work(k, lo, hi, n, run_dir, seed, framebuffer, gpus, exe, prefix, cols, factors, bufs, conn, every=0):
    sm64_process.kill_children_with_parent()
    sm64_process.PORTS = itertools.cycle([20000 + 700 * ((k + os.getppid()) % 36) + (os.getpid() + j) % 700 for j in range(700)])
    frames, telem, acts, dones, want, hold = _views(*bufs, n, framebuffer[::-1])
    rng, m = np.random.default_rng([seed, k]), hi - lo
    prefix_cols = cols[:len(factors)]
    gpus = tuple(gpus[(lo + j) % len(gpus)] for j in range(len(gpus)))
    full = np.zeros((m, 15), np.int64)

    def boot(restarts):
        if restarts == 0 and k > 0:
            time.sleep(0.15 * k)
        t0 = time.perf_counter()
        for attempt in range(6):
            try:
                fleet = Fleet(m, run_dir, body_seed(seed + restarts, lo, prefix is not None), framebuffer, gpus, exe, first=lo, legacy_boot=prefix is not None)
                break
            except (sm64_process.Sm64BridgeError, OSError, EOFError) as error:
                if attempt == 5:
                    raise
                print(f"shard {k}: boot failed ({error!r}); retrying", flush=True)
                time.sleep(1 + attempt)
        if prefix is None:
            return fleet, time.perf_counter() - t0
        ks = rng.integers(prefix[0], prefix[1] + 1, m)
        a = np.zeros((prefix[1], m, 15), np.int64)
        a[:, :, prefix_cols] = rng.integers(0, factors, (prefix[1], m, len(factors)))
        a[:, :, prefix_cols[1:]] *= 2
        a[:, :, 1 + BUTTONS.index("START")] = 0

        def play(j):
            for t in range(ks[j]):
                fleet.sims[j].set_pad(a[t, j])
            fleet.sims[j].acks()
            fleet.sims[j].get_frame()

        try:
            list(fleet.pool.map(play, range(m)))
        except BaseException:
            fleet.close()
            raise
        return fleet, time.perf_counter() - t0

    def emit():
        for j, sim in enumerate(fleet.sims):
            frames[lo + j] = sim.get_frame().rgb
        telem[lo:hi] = fleet.telem()

    def one(j):
        alone[j] += 1
        fleet.sims[j].close()
        for attempt in range(6):
            try:
                restart_seed = seed + restarts + 7919 * int(alone[j]) + 104729 * attempt
                sim = Sm64(Path(run_dir) / f"sim{lo + j}", body_seed(restart_seed, lo + j, prefix is not None), exe, framebuffer=framebuffer, exclusive=False,
                           gpu=gpus[j % len(gpus)], legacy_boot=prefix is not None)
                break
            except sm64_process.Sm64BridgeError as error:
                if attempt == 5:
                    raise
                print(f"shard {k}: game {lo + j} failed to start ({error!r}); retrying", flush=True)
                time.sleep(1 + attempt)
        fleet.sims[j] = sim
        if prefix is not None:
            a = np.zeros((int(rng.integers(prefix[0], prefix[1] + 1)), 15), np.int64)
            a[:, prefix_cols] = rng.integers(0, factors, (len(a), len(factors)))
            a[:, prefix_cols[1:]] *= 2
            a[:, 1 + BUTTONS.index("START")] = 0
            for x in a:
                sim.set_pad(x)
            sim.acks()
            sim.get_frame()

    restarts = since = 0
    alone = np.zeros(m, np.int64)
    fleet, boot_s = boot(restarts)
    try:
        emit()
        dones[lo:hi] = True
        first = prefix is not None
        conn.send(boot_s)
        while conn.recv() is not None:
            now = time.perf_counter()
            dones[lo:hi] = first
            first = False
            full[:, cols] = acts[lo:hi]
            full[:, cols[1:]] *= 2
            try:
                fleet.send(full)
                emit()
                since += 1
                why = "scheduled" if every and since >= every and not hold[lo:hi].any() else None
            except (OSError, EOFError, sm64_process.Sm64BridgeError) as error:
                why = f"failed ({error!r})"
            if why:
                print(f"shard {k}: a game {why}; restarting in place", flush=True)
                fleet.close()
                restarts, since = restarts + 1, 0
                fleet, _ = boot(restarts)
                emit()
                dones[lo:hi] = True
                want[lo:hi] = False
            elif want[lo:hi].any():
                try:
                    for j in np.flatnonzero(want[lo:hi]):
                        print(f"shard {k}: game {lo + j} restarts in place on the agent's request", flush=True)
                        one(j)
                        dones[lo + j], want[lo + j] = True, False
                    emit()
                except (OSError, EOFError, sm64_process.Sm64BridgeError) as error:
                    print(f"shard {k}: a game failed to restart ({error!r}); restarting the shard", flush=True)
                    fleet.close()
                    restarts, since = restarts + 1, 0
                    fleet, _ = boot(restarts)
                    emit()
                    dones[lo:hi] = True
                    want[lo:hi] = False
            conn.send(time.perf_counter() - now)
    finally:
        fleet.close()


class ShardedFleet:
    remap = None

    def __init__(
        self,
        n,
        run_dir,
        seed,
        shards,
        framebuffer=(320, 240),
        gpus=(0,),
        prefix=(30, 100),
        buttons=PAD_BUTTONS,
        exe=sm64_process.STRICT_EXE,
        restart_every=0,
    ):
        self.n, self.factors, self.frame_hw = n, [CELLS] + [2] * len(buttons), framebuffer[::-1]
        self.buttons = tuple(buttons)
        cols = [0] + [1 + BUTTONS.index(b) for b in buttons]
        bufs = (
            mp.RawArray("B", n * framebuffer[0] * framebuffer[1] * 3),
            mp.RawArray("B", n * sm64_process.artifact(Path(exe))["telem_bytes"]),
            mp.RawArray("i", n * len(cols)),
            mp.RawArray("B", n),
            mp.RawArray("B", n),
            mp.RawArray("B", n),
        )
        self.frames, self._telem, self._acts, self._dones, self._want, self._hold = _views(*bufs, n, self.frame_hw)
        self.cuts = np.linspace(0, n, shards + 1).astype(int)
        self.conns, self.procs = [], []
        for k, (lo, hi) in enumerate(zip(self.cuts[:-1], self.cuts[1:])):
            a, b = mp.Pipe()
            args = (k, lo, hi, n, str(run_dir), seed, framebuffer, gpus, exe, prefix, cols, self.factors[:1 + len(boot_buttons(buttons))], bufs, b)
            re_k = int(restart_every[k]) if isinstance(restart_every, (list, tuple)) else int(restart_every)
            p = CTX.Process(target=_work, args=args, kwargs={"every": re_k + re_k // 360 * k}, daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.boot_s = self._recv(self.conns)

    def _recv(self, conns):
        out = []
        for c in conns:
            if not c.poll(300):
                raise TimeoutError("SM64 shard did not answer in 300 s")
            out.append(c.recv())
        return out

    def send(self, actions):
        self._acts[:] = actions if self.remap is None else self.remap(actions)
        for c in self.conns:
            c.send(-1)

    def recv(self):
        self.work_s = self._recv(self.conns)
        return self.frames

    def initial_frames(self):
        return self.frames

    def step(self, actions):
        self.send(actions)
        return self.recv()

    def dones(self):
        return self._dones.copy()

    def restart(self, mask):
        self._want[np.asarray(mask, bool)] = True

    def hold(self, mask):
        self._hold[:] = np.asarray(mask, bool)

    def live(self):
        return np.ones(self.n, bool)

    def telem(self):
        return self._telem.copy()

    def latency_ms(self):
        return None

    def close(self):
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join(30)
            if p.is_alive():
                p.kill()
                p.join()


def make(n, run_dir, seed, **kw):
    return ShardedFleet(n, run_dir, seed, kw.pop("shards", 8), **kw)
