import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from climb_read import telemetry
from couch.agent import far


def places(run, sigma, every=10):
    D, lit = telemetry(run), far.read(run, keys=("lit",))["lit"]
    T = min(len(lit), len(D["level"]))
    pos, out = np.zeros((lit.shape[1], 4), np.float32), []
    for t in range(T):
        at = np.concatenate([D["pos"][t], D["level"][t][:, None] * 20.0 * sigma], 1).astype(np.float32)
        pos = np.where((((D["action"][t] & 0x800) == 0) | (at[:, 3] != pos[:, 3]))[:, None], at, pos)
        if t % every == 0 and lit[t].any():
            out.append(pos[lit[t]].copy())
    return np.concatenate(out)


def main(run, out, sigma, cap=65536, k=16):
    P = places(run, sigma)
    rng = np.random.default_rng(0)
    R = far.true_place(torch.as_tensor(P[rng.permutation(len(P))[:cap]]), sigma)
    q = far.true_place(torch.as_tensor(P[rng.permutation(len(P))[:20000]]), sigma)
    raw = torch.cat([1.0 - (q[i:i + 2000] @ R.T).topk(k, -1).values.mean(-1) for i in range(0, len(q), 2000)])
    torch.save({"R": R.half(), "seen": len(P), "raw": raw.tolist()}, out)
    print({"places": len(P), "kept": len(R), "rarity_q": [round(float(v), 4) for v in raw.quantile(torch.tensor([0.01, 0.5, 0.99]))]})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]))
