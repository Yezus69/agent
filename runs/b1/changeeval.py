import sys, json
import numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from pathlib import Path
from couch.agent.hindsight import Episodes, collate
from couch.agent.policy import Policy
from couch.agent.ppo import logp
from hindsight import split
net = Policy.load(sys.argv[1], "cuda")
files = sorted(Path("runs/b1/cache").glob("*.npz"))
_, te = split(files, ["c2_e2"])
ep = Episodes(te, mix=1.0)
rng = np.random.default_rng(3)
items = [x for x in (ep.sample(rng) for _ in range(1024)) if x is not None]
dec = [ep.relabel(x, items[(j + 1 + rng.integers(len(items) - 1)) % len(items)]["track"]) for j, x in enumerate(items)]
out = {}
with torch.no_grad():
    for name, batch in (("real", items), ("decoy", dec)):
        tot = {"all": [0, 0, 0], "change": [0, 0, 0], "first": [0, 0, 0]}
        for s in range(0, len(batch), 64):
            b = collate(batch[s:s + 64], "cuda"); r = collate(items[s:s + 64], "cuda")
            h = torch.zeros(1, b["tok"].shape[1], net.cfg["hid"], device="cuda")
            st, bt, _, _ = net(b["tok"].float(), b["prev"], b["vec"], h, b["heat"])
            on = b["on"] & b["valid"]
            ch = on & (b["act"][..., 0] != b["prev"][..., 0])
            first = on & ~torch.cat([torch.zeros_like(on[:1]), on[:-1]], 0)
            lp = logp(st, bt, b["act"])
            cell = st.argmax(-1); sx, sy = (cell % 5 - 2).float(), (cell // 5 - 2).float()
            du, dv = r["vec"][..., 5], r["vec"][..., 6]
            cos = (sx * du - sy * dv) / (torch.hypot(sx, sy) * torch.hypot(du, dv)).clamp(min=1e-6)
            tw = (cos > 0.7).float()
            for k, m in (("all", on), ("change", ch), ("first", first)):
                tot[k][0] += float(-(lp * m).sum()); tot[k][1] += float((tw * m).sum()); tot[k][2] += float(m.sum())
        out[name] = {k: {"nll": round(v[0] / v[2], 4), "toward": round(v[1] / v[2], 3), "n": int(v[2])} for k, v in tot.items()}
print(json.dumps(out))
