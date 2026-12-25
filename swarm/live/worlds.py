"""A batch of pictureless Stage twins. Keep one row per process, including across lives."""
import ctypes as ct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/yezus/agent/.claude/worktrees/practice-worlds")
from yard.stage import Stage

GAMES = ("star_isles", "silent_shrines", "toy_planets", "pocket_kingdom", "wide_ashes", "ashen_keep")
FAST = ("many_bodies", "wobble_isles", "clock_tower", "leaps", "star_isles", "seven_echoes")


def _build():
    with tempfile.TemporaryDirectory() as d:
        so = Path(d) / "bridge.so"
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-pthread",
                        Path(__file__).with_name("bridge.c"), "-o", so], check=True)
        bridge = ct.CDLL(str(so), use_errno=True)
    for fn in (bridge.collect, bridge.gather, bridge.post):
        fn.argtypes = [ct.c_int, ct.POINTER(ct.c_void_p), ct.c_void_p]
        fn.restype = ct.c_int
    bridge.wait_seconds.restype = ct.c_double
    return bridge


_bridge = _build()


class Worlds:
    def __init__(self, n, offset=0, games=GAMES):
        self.n = n
        self.resets = 0
        self.seeds = [1000 + offset + i for i in range(n)]
        self.stages = [None] * n

        def launch(i):
            name = games[(offset + i) % len(games)]
            stage = self.stages[i] = Stage([name], pictures=False)
            stage.start(self.seeds[i], aside=True)

        try:
            with ThreadPoolExecutor(min(n, 16)) as pool:
                list(pool.map(launch, range(n)))
            self.mem = (ct.c_void_p * n)(*(s.at for s in self.stages))
        except BaseException:
            self.close()
            raise

    def _call(self, fn, a, width):
        if a.shape != (self.n, width) or a.dtype != np.float32 or not a.flags.c_contiguous:
            raise ValueError(f"expected contiguous float32 [{self.n},{width}]")
        err = fn(self.n, self.mem, a.ctypes.data)
        if err:
            stage = self.stages[err - 1]
            raise RuntimeError(f"{fn.__name__} failed at row {err-1} {stage.games}, "
                               f"errno {ct.get_errno()}, twin exit {stage.jobs['twin'].poll()}")

    def gather(self, x):
        """Wait for starts or pad steps. Replace terminal observations with new starts."""
        self._call(_bridge.collect, x, 384)
        ended = np.flatnonzero(x[:, 3])
        if len(ended):
            self.resets += len(ended)
            for i in ended:
                self.seeds[i] += 10000
                self.stages[i].start(self.seeds[i], aside=True)
            for i in ended:
                self.stages[i]._wait()
            self._call(_bridge.gather, x, 384)
            if x[:, 3].any():
                raise RuntimeError("game ended on reset")

    def press(self, p):
        """Submit one decision per game. The next gather waits for completion."""
        self._call(_bridge.post, p, 18)

    def close(self):
        for s in self.stages:
            if s is not None:
                s.close()
