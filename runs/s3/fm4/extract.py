import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from couch.agent.hindsight import extract
from couch.agent.policy import Policy
from couch.agent.signals import Eyes
from couch.agent.spot import Spot

if __name__ == "__main__":
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    net = Policy.load("runs/s1/r5a/policy.pt", "cuda")
    eyes, feet = Eyes("cuda", (240, 320), batch_size=64), Spot("runs/s2/spot/mario_v2.pt")
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(run.glob("episodes/*.npz")):
        dst = out / f"{run.name}_{f.stem}.npz"
        lock = dst.with_suffix(".lock")
        if dst.exists():
            continue
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.close(fd)
        t0 = time.time()
        ok = extract(f, dst, eyes, feet, net)
        lock.unlink()
        print(json.dumps({"file": str(f), "ok": ok, "s": round(time.time() - t0, 1)}), flush=True)
