import time
from pathlib import Path

from couch.runtime.publish import write_blob


def run(trainer, publish_dir, first_update_s=180, rate_caps=(1, 3), publish_every_s=5, stop_file=None):
    stop_file = Path(stop_file or Path(publish_dir) / "STOP")
    t0 = time.time()
    while time.time() < t0 + first_update_s and not stop_file.exists():
        time.sleep(min(1.0, t0 + first_update_s - time.time()))
    n, last_pub = 0, 0.0
    while not stop_file.exists():
        t1 = time.perf_counter()
        stats = trainer.update()
        n += 1
        if time.time() - last_pub >= publish_every_s:
            blob, sidecar = trainer.publish_blob()
            v = write_blob(blob, dict(sidecar, updates=n), publish_dir)
            last_pub = time.time()
            print(f"update {n} publish v{v} " + " ".join(f"{k}={float(x):.4g}" for k, x in stats.items()))
        cap = rate_caps[0] if time.time() - t0 < 600 else rate_caps[1]
        time.sleep(max(0.0, 1 / cap - (time.perf_counter() - t1)))
    return n
