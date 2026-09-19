import multiprocessing as mp
import os
import sys
import time

import numpy as np

TELEM = np.dtype([("room", "u1"), ("x", "u1"), ("y", "u1"), ("lives", "u1"), ("score", "i4"), ("episode", "i4"), ("t", "i4"), ("done", "?")])
H, W = 210, 160


def _views(fb, tb, ab, n):
    return np.frombuffer(fb, np.uint8).reshape(n, H, W, 3), np.frombuffer(tb, TELEM), np.frombuffer(ab, np.int32)


def _work(lo, hi, n, game, seed, frameskip, fb, tb, ab, conn):
    import ale_py.roms

    ale_py.ALEInterface.setLoggerMode(ale_py.LoggerMode.Error)
    frames, telem, acts = _views(fb, tb, ab, n)
    envs = []
    for i in range(lo, hi):
        e = ale_py.ALEInterface()
        e.setInt("random_seed", seed + i)
        e.setFloat("repeat_action_probability", 0.25)
        e.setInt("frame_skip", frameskip)
        e.setInt("max_num_frames_per_episode", 108000)
        e.loadROM(getattr(ale_py.roms, game))
        envs.append(e)
    legal = envs[0].getLegalActionSet()

    def emit(i, e, reward):
        ram, r = e.getRAM(), telem[i]
        if reward is None or r["done"]:
            r["episode"] += 1
            r["score"] = r["t"] = 0
        r["room"], r["x"], r["y"], r["lives"] = ram[3], ram[42], ram[43], ram[58]
        r["score"] += reward or 0
        r["t"] += reward is not None
        r["done"] = reward is not None and e.game_over()
        e.getScreenRGB(frames[i])
        if r["done"]:
            e.reset_game()

    for i, e in zip(range(lo, hi), envs):
        emit(i, e, None)
    conn.send(None)
    while (cmd := conn.recv()) is not None:
        for i, e in zip(range(lo, hi), envs):
            if cmd == i:
                e.reset_game()
                emit(i, e, None)
            elif cmd < 0:
                emit(i, e, e.act(legal[acts[i]]))
        conn.send(None)


class AleVec:
    def __init__(self, n, game="MontezumaRevenge", seed=0, frameskip=6, workers=None):
        self.n, self.factors, self.frame_hw = n, [18], (H, W)
        workers = min(n, workers or os.cpu_count())
        bufs = mp.RawArray("B", n * H * W * 3), mp.RawArray("B", n * TELEM.itemsize), mp.RawArray("i", n)
        self.frames, self._telem, self._acts = _views(*bufs, n)
        self._telem["episode"] = -1
        cuts = np.linspace(0, n, workers + 1).astype(int)
        self.conns, self.procs = [], []
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            a, b = mp.Pipe()
            p = mp.Process(target=_work, args=(lo, hi, n, game, seed, frameskip, *bufs, b), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self._sync(None)

    def _sync(self, cmd):
        for c in self.conns:
            if cmd is not None:
                c.send(cmd)
        for c in self.conns:
            c.recv()

    def step(self, actions):
        self._acts[:] = np.asarray(actions).reshape(self.n)
        self._sync(-1)
        return self.frames

    def telem(self):
        return self._telem.copy()

    def dones(self):
        return self._telem["done"].copy()

    def reset(self, i):
        self._sync(i)

    def close(self):
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join(5)
            p.kill()


def make(n, run_dir, seed, **kw):
    return AleVec(n, seed=seed, **kw)


if __name__ == "__main__":
    import cv2
    from concurrent.futures import ThreadPoolExecutor

    mode, rng, pool = sys.argv[1], np.random.default_rng(0), ThreadPoolExecutor(12)
    enc = lambda xs: [cv2.imencode(".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1] for x in xs]
    if mode == "bench":
        for n in map(int, sys.argv[2:]):
            env = AleVec(n)
            for jpeg in ("none", "serial", "overlapped"):
                futs, t0 = [], time.perf_counter()
                for _ in range(500):
                    f = env.step(rng.integers(18, size=(n, 1)))
                    [x.result() for x in futs]
                    futs = [] if jpeg == "none" else [pool.submit(enc, c) for c in np.array_split(f.copy(), 12)]
                    jpeg == "serial" and [x.result() for x in futs]
                print(f"n={n} workers={len(env.procs)} jpeg={jpeg} {500 * n / (time.perf_counter() - t0):.0f} decisions/s", flush=True)
            env.close()
    if mode == "random":
        n, k, eps, rooms, t0 = 24, -(-int(sys.argv[2]) // 24), [], set(), time.perf_counter()
        env = AleVec(n, seed=int(sys.argv[3]))
        while env.telem()["episode"].min() < k:
            env.step(rng.integers(18, size=(n, 1)))
            t = env.telem()
            t = t[t["episode"] < k]
            rooms.update(t["room"].tolist())
            eps += [(int(r["score"]), int(r["t"])) for r in t[t["done"]]]
        env.close()
        s, l = np.array(eps).T
        print(f"episodes={len(eps)} mean_score={s.mean():.2f} max_score={s.max()} frac_any_reward={(s > 0).mean():.4f} rooms={sorted(rooms)} mean_len={l.mean():.0f} median_len={int(np.median(l))} max_len={l.max()} decisions={l.sum()} wall_s={time.perf_counter() - t0:.0f}")
