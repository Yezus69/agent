import sys, time
import numpy as np, torch
sys.path.insert(0, ".")
from concurrent.futures import ThreadPoolExecutor
from couch.agent.signals import Eyes
from couch.agent.play import roundtrip
pool = ThreadPoolExecutor(8)
for n in (16, 8, 4):
    eyes = Eyes("cuda", (240, 320), batch_size=n)
    frames = [np.random.randint(0, 255, (240, 320, 3), np.uint8) for _ in range(n)]
    for _ in range(5):
        eyes(np.stack(list(pool.map(roundtrip, frames)))); torch.cuda.synchronize()
    T = {"jpeg": [], "encode": []}
    for _ in range(50):
        t0 = time.perf_counter(); x = np.stack(list(pool.map(roundtrip, frames))); t1 = time.perf_counter()
        eyes(x); torch.cuda.synchronize(); t2 = time.perf_counter()
        T["jpeg"].append(t1 - t0); T["encode"].append(t2 - t1)
    print(n, {k: round(float(np.median(v)) * 1000, 1) for k, v in T.items()})
