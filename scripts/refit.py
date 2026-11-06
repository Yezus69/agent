import json
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import one as drv
from couch.agent.one import SPEC, Ring, densify


def load(r_, path):
    with np.load(path) as z:
        for k in SPEC:
            if k not in z.files:
                continue
            dst = getattr(r_, k)
            if k == "x":
                src = drv.npz_memmap(path, "x")
                if src.shape == dst.shape:
                    for i in range(0, len(src), 2048):
                        dst[i:i + 2048] = src[i:i + 2048]
            elif z[k].shape == dst.shape:
                dst[:] = z[k]
        r_.t = int(z["t"])
        if "kept" in z.files:
            r_.meta[2] = int(z["kept"])
        if "t_end" in z.files and int(z["t_end"]) > r_.t:
            r_.meta[3] = int(z["t_end"]) - r_.c


def main():
    a = drv.play_args(sys.argv[1:])
    run, src = Path(a.run), Path(a.resume_from)
    run.mkdir(parents=True, exist_ok=True)
    ring, reserve, vault = Ring(a.cap, a.envs), Ring(a.reserve, 1), Ring(a.vault, 1)
    for r_, name in ((ring, "learner_replay.npz"), (reserve, "reserve.npz"), (vault, "vault.npz")):
        load(r_, src / name)
        if r_ is not ring:
            r_.meta[2] = int(r_.seg.max()) + 1
    rings = ((ring, "replay"), (reserve, "reserve"), (vault, "vault"))
    print(json.dumps({"densified": {n: densify(r_, by_seg=r_ is not ring) for r_, n in rings},
                      "star_steps_relabelled": {n: drv.relabel_steps(r_, a.check_pay) for r_, n in rings},
                      "repriced_deaths": {n: drv.reprice(r_, a.death_cost) for r_, n in rings}}), flush=True)
    json.dump(vars(a), open(run / "config.json", "w"), indent=1)
    threading.Timer(a.minutes * 60, lambda: (run / "STOP_LEARN").touch()).start()
    drv.learner(vars(a), ring.arrays, reserve.arrays, vault.arrays)


if __name__ == "__main__":
    main()
