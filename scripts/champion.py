import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from one import load_net


def population(path):
    files = sorted(Path(path).glob("state_*.pt"), key=lambda q: int(q.stem.split("_")[1])) if Path(path).is_dir() else [Path(path)]
    sts = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    cat = lambda k: torch.cat([st[k] for st in sts]) if torch.is_tensor(sts[0][k]) else np.concatenate([np.asarray(st[k]) for st in sts])
    out = {k: cat(k) for k in ("V", "U", "Q", "id", "root", "stars", "age")}
    out["K"] = np.concatenate([np.asarray(st["K"]) for st in sts]) if all(st.get("K") is not None for st in sts) else None
    return out


def champion(p):
    roots = collections.Counter()
    for r, s in zip(p["root"].tolist(), p["stars"].tolist()):
        roots[r] += s
    key = [(int(s), roots[int(r)], int(g)) for s, r, g in zip(p["stars"], p["root"], p["age"])]
    return max(range(len(key)), key=lambda i: key[i])


if __name__ == "__main__":
    src, ckpt, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    p = population(src)
    i = champion(p)
    net, s = load_net(ckpt, "cpu")
    net.fast_gv, net.fast_gu, net.fast_gq = p["V"][i].float().clone(), p["U"][i].float().clone(), p["Q"][i].float().clone()
    if p["K"] is not None:
        net.fast_gk = torch.as_tensor(p["K"][i], dtype=torch.float32)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": s.get("updates", 0), "genome": {"id": int(p["id"][i]), "root": int(p["root"][i]),
                "stars": int(p["stars"][i]), "age_h": round(float(p["age"][i]) / 36000, 3), "from": str(src)}}, out / "net.pt")
    print(json.dumps({"champion": int(i), "id": int(p["id"][i]), "root": int(p["root"][i]), "stars": int(p["stars"][i]), "age_h": round(float(p["age"][i]) / 36000, 3),
                      "population": len(p["id"]), "with_star": int((p["stars"] > 0).sum()), "roots": len(set(p["root"].tolist()))}))
