import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.adapter.fleet import TELEMS
from couch.adapter.sm64 import BUTTONS, Sm64


def pad(stick=12, **held):
    a = np.zeros(15, np.int64)
    a[0] = stick
    for k, v in held.items():
        a[1 + BUTTONS.index(k)] = v
    return a


def script(rng, ticks):
    s = [pad()] * 15
    for _ in range(3):
        for b in ("A", "B", "Z"):
            s += [pad(**{b: 2})] * 2 + [pad()] * 13
    ring = [22, 23, 24, 19, 14, 9, 4, 3, 2, 1, 0, 5, 10, 15, 20, 21]
    while len(s) < ticks:
        cell = ring[rng.integers(16)]
        n = int(rng.integers(8, 35))
        tap = rng.random() < 0.25
        for i in range(n):
            s.append(pad(cell, A=2) if tap and i in (n // 2, n // 2 + 1) else pad(cell))
        if rng.random() < 0.3:
            s += [pad()] * int(rng.integers(4, 12))
    return s[:ticks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ticks", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sim = Sm64(out / "sim", a.seed, exclusive=False, gpu=a.gpu)
    frames, pads, telem = [sim.get_frame().rgb.copy()], [], [sim.telem]
    t0 = time.time()
    for p in script(np.random.default_rng(a.seed), a.ticks):
        sim.set_pad(p)
        frames.append(sim.get_frame().rgb.copy())
        pads.append(p)
        telem.append(sim.telem)
    print(len(pads), "ticks", round(len(pads) / (time.time() - t0), 1), "ticks/s", flush=True)
    sim.close()
    te = np.frombuffer(b"".join(telem), TELEMS[len(telem[0])])
    np.savez_compressed(out / "probe.npz", frames=np.stack(frames), pads=np.stack(pads), telem=te)
    print(te[["level", "x", "y", "z"]][::200])


if __name__ == "__main__":
    main()
