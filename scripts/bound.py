import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.chain import STAR, Chain


def rss_mb():
    import psutil

    return psutil.Process(os.getpid()).memory_info().rss / 2 ** 20


def du_mb(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 2 ** 20


class FakeS2:
    def __init__(self, names, rng):
        self.names, self.rng, self.calls = names, rng, {}

    def ask(self, text, frames=(), key=None, effort=None, **kw):
        self.calls[key] = self.calls.get(key, 0) + 1
        f = Future()
        if key == "sheet":
            n, m = int(re.search(r"shows (\d+) numbered", text).group(1)), int(re.search(r"\[<(\d+) values", text).group(1))
            f.set_result([{"sample": k + 1, "answers": [bool(self.rng.random() < 0.3) for _ in range(m)]} for k in range(n)])
        elif key == "box":
            f.set_result({"box": [100, 60, 300, 260] if self.rng.random() < 0.6 else None, "n": 1})
        elif key in ("look", "audit", "verify", "strong"):
            f.set_result({"why": "x", "true": bool(self.rng.random() < 0.15)})
        else:
            f.set_result(None)
        return f

    def stats(self):
        return {"s2_calls": sum(self.calls.values())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--envs", type=int, default=24)
    p.add_argument("--objects", type=int, default=50)
    p.add_argument("--cap", type=int, default=3000)
    p.add_argument("--ocap", type=int, default=3000)
    p.add_argument("--parts", type=int, default=64)
    p.add_argument("--every", type=float, default=20.0)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    names = [f"object number {k} of the course" for k in range(a.objects)]
    conds = [{"text": f"the avatar is beside {names[k]}", "kind": "frame", "counter": None, "gain": None, "object": names[k]} for k in range(min(14, a.objects))] + [{"text": "the lid of the box opens", "kind": "clip", "counter": None, "gain": None, "object": names[0]}, dict(STAR, object=None)]
    chain = {"star": "the thing", "where": "here", "why": "", "conditions": conds}
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    s2 = FakeS2(names, rng)
    c = Chain(a.envs, s2, "G", run, chain, device="cpu", base=0.2, lag=2, embedder=lambda t: np.eye(len(t), 64, dtype=np.float32), verify=True, cool=1, probe=1, strong=s2, strong_min=2.0)
    c.lab.cap, c.lab.ocap, c.lab.parts, c.lab.wait, c.lab.every, c.lab.rate, c.lab.inflight = a.cap, a.ocap, a.parts, 0.0, 20.0, 4000, 64
    for nm in names:
        c.lab.want(nm, [q["text"] for q in conds if q.get("object") == nm])
    frames = np.zeros((a.envs, 240, 320, 3), np.uint8)
    yy, xx = np.mgrid[:240, :320]
    t0, last, rows = time.time(), time.time(), []
    tick = 0
    while time.time() - t0 < a.minutes * 60:
        tick += 1
        phase = tick / 7.0
        frames[:] = (127 + 120 * np.sin(xx / 23.0 + phase) * np.cos(yy / 17.0 - phase))[None, :, :, None].astype(np.uint8)
        frames[:, :8, :8, 0] = tick % 251
        patches = torch.from_numpy(rng.normal(size=(a.envs, 300, 768)).astype(np.float16))
        hud = {"picks": np.zeros(a.envs, int), "rise": np.zeros(a.envs, int), "star": np.zeros(a.envs, bool), "stars": np.zeros(a.envs, int), "entry": np.zeros(a.envs, bool)}
        d = (tick + 13 * np.arange(a.envs)) % 150 == 0
        c.near[:] = 1.0
        c(patches, frames, hud, d, np.ones(a.envs, bool))
        if time.time() - last >= a.every:
            last = time.time()
            st = c.lab.stats()
            row = {"min": round((last - t0) / 60, 2), "tick": tick, "rss_mb": round(rss_mb()), "disk_mb": round(du_mb(run), 1), "store": st["labelled"], "negatives": st["negatives"],
                   "rows": sum(len(o["rows"]) for o in c.lab.objs.values()), "boxes": sum(c.lab.nbox(k) for k in c.lab.objs), "parts": len(list((run / "store").glob("part_*.npz"))), "calls": st["calls"], "strong": len(list((run / "strong").glob("*.jpg"))) if (run / "strong").exists() else 0}
            rows.append(row)
            print(json.dumps(row), flush=True)
            (run / "bound.jsonl").open("a").write(json.dumps(row) + "\n")
    c.close()


if __name__ == "__main__":
    main()
