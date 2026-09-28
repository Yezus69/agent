import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import forward as fw

PARTS = Path("runs/s3/fm4/parts")


def save(res, dst):
    c, ch, r = res
    if not r:
        np.savez(dst, empty=np.zeros(0))
        return
    a, q, y, m, q0 = map(np.stack, zip(*r))
    np.savez(dst, ctx=np.stack(c), chunk=np.stack(ch), a=a, q=q, y=y, m=m, q0=q0)


def assemble(prefix, out, held, val):
    sets = {"train": [], "val": [], f"held_{prefix}": []}
    for f in sorted(PARTS.glob(f"{prefix}_*.npz")):
        s = f"held_{prefix}" if any(h in f.name for h in held) else "val" if val in f.name else "train"
        z = np.load(f)
        if "a" in z.files:
            sets[s].append({k: z[k] for k in fw.KEYS})
    D = {}
    for s, parts in [x for x in sets.items() if x[1]]:
        off = np.cumsum([0] + [len(p["ctx"]) for p in parts[:-1]])
        D[s] = {k: np.concatenate([p[k] + o if k == "a" else p[k] for p, o in zip(parts, off)]) for k in fw.KEYS}
    np.savez(out, **{f"{s}.{k}": v for s, d in D.items() for k, v in d.items()})
    print(json.dumps({"assembled": out, "files": {s: len(p) for s, p in sets.items()}, "anchors": {s: len(d["ctx"]) for s, d in D.items()}, "queries": {s: len(d["q"]) for s, d in D.items()}}), flush=True)


if __name__ == "__main__":
    prefix, log, workers = sys.argv[1], sys.argv[2], int(sys.argv[3])
    PARTS.mkdir(parents=True, exist_ok=True)
    busy, t0 = {}, time.time()
    with Pool(workers) as pool:
        while True:
            done = Path(log).exists() and "extracted" in Path(log).read_text()
            for f in sorted(Path("runs/s3/cache").glob(f"{prefix}_*.npz")):
                dst = PARTS / f.name
                if f.name in busy or dst.exists() or f.with_suffix(".lock").exists():
                    continue
                busy[f.name] = pool.apply_async(fw.one, ((str(f), 40, 2, 2, 3, 40),))
            for name, r in list(busy.items()):
                if r.ready():
                    save(r.get(), PARTS / name)
                    del busy[name]
                    print(json.dumps({"part": name, "min": round((time.time() - t0) / 60, 1)}), flush=True)
            if done and not busy and all((PARTS / f.name).exists() for f in Path("runs/s3/cache").glob(f"{prefix}_*.npz")):
                break
            time.sleep(10)
    if len(sys.argv) > 4:
        assemble(prefix, sys.argv[4], sys.argv[5].split(","), "_e11_")
