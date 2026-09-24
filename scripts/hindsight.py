import argparse
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.agent.avatar import Avatar
from couch.agent.hindsight import Tracker, frames, label
from couch.agent.signals import Eyes

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--avatar", required=True)
    p.add_argument("--every", type=int, default=3)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--horizon", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    run = Path(a.run)
    out = run / "hindsight"
    out.mkdir(exist_ok=True)
    eyes = Eyes("cuda", (240, 320), batch_size=1)
    av = Avatar(a.avatar, "cuda")
    tk = Tracker("cuda")
    while True:
        k, n = (int(x) for x in a.shard.split("/"))
        todo = [q for q in sorted((run / "episodes").glob("e??_?????.npz")) if zlib.crc32(q.name.encode()) % n == k and not (out / q.name).exists()]
        for q in todo:
            t0 = time.time()
            z = np.load(q)
            if "film_tick" not in z.files or len(z["film_tick"]) < 60:
                np.savez(out / q.name, rows=np.zeros((0, 6), np.float32))
                continue
            v = frames(z)
            feet, ok = zip(*[(f.cpu(), o.cpu()) for f, o in (av.feet(eyes(torch.from_numpy(v[s:s + 64]).cuda())[0]) for s in range(0, len(v), 64))])
            feet, ok = torch.cat(feet).numpy(), torch.cat(ok).numpy()
            torch.cuda.empty_cache()
            rows = label(v, feet, ok, tk, horizon=a.horizon, every=a.every, batch=a.batch)
            np.savez(out / q.name, rows=rows, feet=feet, ok=ok)
            print(f"{q.name} {len(v)} frames {len(rows)} rows {time.time() - t0:.0f}s", flush=True)
        if not a.wait or (run / "STOP").exists() or ((run / "log.jsonl").exists() and not todo and time.time() - (run / "log.jsonl").stat().st_mtime > 600):
            break
        time.sleep(30)
