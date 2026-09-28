import json
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import forward as fw
from couch.agent.forward import Forward, samples


def one(args):
    f, acts = args
    e = dict(np.load(f))
    if acts:
        e["goal"] = e["goal"].copy()
        e["goal"][e["goal"][:, 2] < 1, 0] = -1
    return samples(e, np.random.default_rng(zlib.crc32(Path(f).name.encode())), k=40, near=0, far=0, stride=2)


def build(files, acts):
    ctx, chunk, rows = [], [], []
    with Pool(12) as p:
        for c, ch, r in p.imap_unordered(one, [(str(f), acts) for f in files]):
            rows += [(x[0] + len(ctx),) + x[1:] for x in r]
            ctx += c
            chunk += ch
    a, q, y, m, q0 = map(np.stack, zip(*rows))
    return {"ctx": np.stack(ctx), "chunk": np.stack(chunk), "a": a, "q": q, "y": y, "m": m, "q0": q0}


if __name__ == "__main__":
    real, shuf, base, out = sys.argv[1:5]
    held = {"held_b2": sorted(Path("runs/b2/cache").glob("p2_e2[0-3]_*.npz"))} | {f"held_{r}": sorted(Path("runs/s3/cache").glob(f"{r}_e2[0-3]_*.npz")) for r in ("b3", "b4", "b5", "b6", "b7", "b8")}
    nets = {"real": (Forward.load(real), False), "shuffled_model": (Forward.load(shuf), True), "base": (Forward.load(base), False)}
    held = {s: f for s, f in held.items() if len(sys.argv) < 6 or s in sys.argv[5].split(",")}
    res = {}
    for s, f in held.items():
        for acts in (False, True):
            if f:
                res[s + ("_act_goals" if acts else "_goals")] = fw.report(nets, fw.gpu(build(f, acts)))
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
