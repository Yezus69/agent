import itertools
import multiprocessing as mp
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from couch.adapter import sm64_process
from couch.adapter.sm64 import BUTTONS, Sm64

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
START = 4
SAVE = "sm64_save_file.bin"


def saved_stars(path):
    try:
        b = Path(path).read_bytes()
    except OSError:
        return -1
    out = [-1]
    for o in (0, 0x38):
        f = b[o:o + 0x38]
        if len(f) == 0x38 and f[0x34:0x36] == b"AD" and int.from_bytes(f[0x36:0x38], "little") == sum(f[:0x36]) & 0xFFFF:
            out.append(sum(bin(x & 0x7F).count("1") for x in f[12:37]) + bin(f[11] & 0x7F).count("1"))
    return max(out)


def carry_save(src, dst):
    a, b = saved_stars(src), saved_stars(dst)
    if a > b >= -1 or (a == b >= 0 and Path(src).stat().st_mtime > Path(dst).stat().st_mtime):
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(Path(src).read_bytes())


def fresher(src, dst):
    src, dst = Path(src), Path(dst)
    return src.exists() and (not dst.exists() or src.read_bytes() != dst.read_bytes()) and 0 <= saved_stars(src) >= saved_stars(dst)


def sync_saves(old_dir, new_dir, fleet, skip=()):
    moved = []
    for j in (j for j in range(fleet.n) if j not in skip):
        src, dst = Path(old_dir) / f"sim{j}" / SAVE, Path(new_dir) / f"sim{j}" / SAVE
        if fresher(src, dst):
            carry_save(src, dst)
            fleet._reset(j)
            moved.append(j)
    return moved


class Fleet:
    def __init__(self, n, run_dir, seed, framebuffer=(320, 240), adapters=(None,), exe=sm64_process.STRICT_EXE):
        self.n = n
        self.factors = [25] + [3] * 14
        self.pool = ThreadPoolExecutor(n)
        self.sims = list(
            self.pool.map(
                lambda i: Sm64(
                    Path(run_dir) / f"sim{i}",
                    seed + (i << 16),
                    exe,
                    framebuffer=framebuffer,
                    exclusive=False,
                    dxgi_adapter=adapters[i % len(adapters)],
                ),
                range(n),
            )
        )
        self.frame_hw = self.sims[0].frame.rgb.shape[:2]
        self.dtype = TELEMS[self.sims[0].proc.telem_bytes]

    def send(self, actions):
        actions = np.array(actions)
        actions[:, START] = 0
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

    def reset(self, i=None):
        list(self.pool.map(self._reset, range(self.n) if i is None else [i]))

    def _reset(self, i):
        sim = self.sims[i]
        sim.get_frame()
        sim.proc.close()
        sim.reset()

    def relaunch(self, i, wipe):
        p = self.sims[i].proc
        if wipe:
            (p.instance_dir / SAVE).unlink(missing_ok=True)
        return Sm64(p.instance_dir, p.seed + 1, p.executable, framebuffer=p.framebuffer, exclusive=p.exclusive, dxgi_adapter=p.dxgi_adapter)

    def swap(self, i, sim):
        self.pool.submit(self.sims[i].close)
        self.sims[i] = sim

    def close(self):
        for sim in self.sims:
            sim.close()
        self.pool.shutdown()


def _views(fb, tb, ab, db, wb, xb, n, hw):
    return (
        np.frombuffer(fb, np.uint8).reshape(n, *hw, 3),
        np.frombuffer(tb, TELEMS[len(tb) // n]),
        np.frombuffer(ab, np.int32).reshape(n, -1),
        np.frombuffer(db, np.bool_),
        np.frombuffer(wb, np.uint8),
        np.frombuffer(xb, np.bool_),
    )


def quiet_close(fleet, wipe=()):
    try:
        fleet.close()
    except (OSError, EOFError, sm64_process.Sm64BridgeError):
        pass
    for path in wipe:
        Path(path).unlink(missing_ok=True)


def _work(k, lo, hi, n, run_dir, seed, framebuffer, adapters, exe, first, episode_ticks, prefix, cols, factors, wipe, bufs, conn):
    sm64_process.kill_children_with_parent()
    sm64_process.PORTS = itertools.cycle([20000 + 1000 * k + (os.getpid() + j) % 1000 for j in range(1000)])
    frames, telem, acts, dones, wants, wiped = _views(*bufs, n, framebuffer[::-1])
    rng, pool, m = np.random.default_rng([seed, k]), ThreadPoolExecutor(1), hi - lo
    adapters = tuple(adapters[(lo + j) % len(adapters)] for j in range(len(adapters)))
    full = np.zeros((m, 15), np.int64)

    def boot(ep):
        t0 = time.perf_counter()
        d, old = (Path(run_dir) / f"w{k}{'ab'[(ep + j) % 2]}" for j in (0, 1))
        fresh = np.flatnonzero(rng.random(m) < wipe)
        for j in range(m):
            if j in fresh:
                (d / f"sim{j}" / SAVE).unlink(missing_ok=True)
            else:
                carry_save(old / f"sim{j}" / SAVE, d / f"sim{j}" / SAVE)
        fleet = Fleet(m, d, seed + (lo << 16) + ep, framebuffer, adapters, exe)
        ks = rng.integers(prefix[0], prefix[1] + 1, m)
        a = np.zeros((prefix[1], m, 15), np.int64)
        a[:, :, cols] = rng.integers(0, factors, (prefix[1], m, len(factors)))
        a[:, :, cols[1:]] *= 2

        def play(j):
            for t in range(ks[j]):
                fleet.sims[j].set_pad(a[t, j])
            fleet.sims[j].acks()
            fleet.sims[j].get_frame()

        list(fleet.pool.map(play, range(m)))
        return fleet, time.perf_counter() - t0, d, fresh

    def emit():
        for j, sim in enumerate(fleet.sims):
            frames[lo + j] = sim.get_frame().rgb
        telem[lo:hi] = fleet.telem()

    ep, spare, dt, left, fix = 0, None, None, first, {}
    fleet, boot_s, fdir, _ = boot(0)
    try:
        emit()
        conn.send(boot_s)
        last = time.perf_counter()
        while (cmd := conn.recv()) is not None:
            now = time.perf_counter()
            dt, last = now - last if dt is None else 0.9 * dt + 0.1 * (now - last), now
            left = left - 1 if cmd < 0 else 0
            if spare is None and left * dt <= 2 * boot_s:
                ep += 1
                spare = pool.submit(boot, ep)
            dones[lo:hi], wiped[lo:hi] = left == 0, False
            if left:
                for j in np.flatnonzero(wants[lo:hi]):
                    if j not in fix:
                        fix[j] = (wipe := bool(wants[lo + j] == 2)), fleet.pool.submit(fleet.relaunch, int(j), wipe)
                    elif fix[j][1].done():
                        wipe, f = fix.pop(j)
                        try:
                            fleet.swap(int(j), f.result())
                            dones[lo + j], wiped[lo + j] = True, wipe
                        except (OSError, EOFError, sm64_process.Sm64BridgeError) as error:
                            print(f"shard {k}: restart of env {lo + j} failed ({error!r})", flush=True)
                        wants[lo + j] = 0
                full[:, cols] = acts[lo:hi]
                full[:, cols[1:]] *= 2
                try:
                    fleet.send(full)
                    emit()
                    conn.send(time.perf_counter() - now)
                    continue
                except (OSError, EOFError, sm64_process.Sm64BridgeError) as error:
                    print(f"shard {k}: a game failed ({error!r}); its episodes end here", flush=True)
                    dones[lo:hi] = True
                    if spare is None:
                        ep += 1
                        spare = pool.submit(boot, ep)
            old, odir, (fleet, boot_s, fdir, fresh), spare, left = fleet, fdir, spare.result(), None, episode_ticks
            for _, f in fix.values():
                pool.submit(lambda f: f.result().close(), f)
            fix, wants[lo:hi] = {}, 0
            wiped[lo + fresh] = True
            try:
                moved = sync_saves(odir, fdir, fleet, skip=fresh)
            except (OSError, EOFError, sm64_process.Sm64BridgeError) as error:
                moved = f"failed ({error!r})"
            if moved:
                print(f"shard {k}: saves written after the spare booted carried into envs {moved}", flush=True)
            pool.submit(quiet_close, old, [odir / f"sim{j}" / SAVE for j in fresh])
            emit()
            conn.send(time.perf_counter() - now)
    finally:
        pool.shutdown()
        fleet.close()
        if spare is not None:
            spare.result()[0].close()


class ShardedFleet:
    def __init__(
        self,
        n,
        run_dir,
        seed,
        shards,
        framebuffer=(320, 240),
        adapters=(2,),
        episode_ticks=2400,
        prefix=(30, 100),
        buttons=("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN"),
        stagger=True,
        exe=sm64_process.STRICT_EXE,
        wipe=0.0,
    ):
        assert "START" not in buttons
        self.n, self.factors, self.frame_hw = n, [25] + [2] * len(buttons), framebuffer[::-1]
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
        self.frames, self._telem, self._acts, self._dones, self._wants, self._wiped = _views(*bufs, n, self.frame_hw)
        self.cuts = np.linspace(0, n, shards + 1).astype(int)
        self.conns, self.procs = [], []
        for k, (lo, hi) in enumerate(zip(self.cuts[:-1], self.cuts[1:])):
            a, b = mp.Pipe()
            first = episode_ticks * (shards + k + 1) // (2 * shards) if stagger else episode_ticks
            args = (k, lo, hi, n, str(run_dir), seed, framebuffer, adapters, exe, first, episode_ticks, prefix, cols, self.factors, wipe, bufs, b)
            p = mp.Process(target=_work, args=args, daemon=True)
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
        self._acts[:] = actions
        for c in self.conns:
            c.send(-1)

    def recv(self):
        self.work_s = self._recv(self.conns)
        return self.frames

    def step(self, actions):
        self.send(actions)
        return self.recv()

    def dones(self):
        return self._dones.copy()

    def wiped(self):
        return self._wiped.copy()

    def live(self):
        return np.ones(self.n, bool)

    def telem(self):
        return self._telem.copy()

    def latency_ms(self):
        return None

    def request(self, i, wipe=False):
        self._wants[i] = 1 + wipe

    def reset(self, i):
        c = self.conns[int(np.searchsorted(self.cuts, i, "right")) - 1]
        c.send(i)
        self._recv([c])

    def close(self):
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join(30)
            p.kill()


def make(n, run_dir, seed, **kw):
    return ShardedFleet(n, run_dir, seed, kw.pop("shards", 8), **kw)
