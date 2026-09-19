from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from couch.adapter.sm64 import Sm64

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
START = 4


class Fleet:
    def __init__(self, n, run_dir, seed, framebuffer=(320, 240), adapters=(None,)):
        self.n = n
        self.factors = [25] + [3] * 14
        self.pool = ThreadPoolExecutor(n)
        self.sims = list(
            self.pool.map(
                lambda i: Sm64(
                    Path(run_dir) / f"sim{i}",
                    seed + (i << 16),
                    framebuffer=framebuffer,
                    exclusive=False,
                    dxgi_adapter=adapters[i % len(adapters)],
                ),
                range(n),
            )
        )
        self.frame_hw = self.sims[0].frame.rgb.shape[:2]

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
        return np.frombuffer(b"".join(sim.telem for sim in self.sims), TELEM)

    def reset(self, i=None):
        list(self.pool.map(self._reset, range(self.n) if i is None else [i]))

    def _reset(self, i):
        sim = self.sims[i]
        sim.get_frame()
        sim.proc.close()
        (sim.proc.instance_dir / "sm64_save_file.bin").unlink(missing_ok=True)
        sim.reset()

    def close(self):
        for sim in self.sims:
            sim.close()
        self.pool.shutdown()
