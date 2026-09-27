import json, sys
from pathlib import Path
import numpy as np
files = ["runs/s1/probes/labels.json", "runs/s2/spot/labels.json", "runs/s2/spot/strict_labels.json", "runs/s2/spot/post_clean.json",
         "runs/s2/spot/star_labels.json", "runs/s2/spot/star_labels2.json", "runs/s2/spot/star_labels3.json"]
keys = set()
for f in files:
    if not Path(f).exists(): continue
    d = json.load(open(f))
    for k, v in d.items():
        if isinstance(v, dict) and all(isinstance(x, dict) for x in list(v.values())[:3]) and ":" not in k.split("npz")[-1][:1]:
            if k.startswith("codex") or " | " in k or k.startswith("the ") or k.startswith("a "):
                keys |= set(v.keys()); continue
        keys.add(k)
keys = sorted(x for x in keys if ".npz:" in x)
store = Path("runs/s2/spot/frames.npz")
old = dict(np.load(store, allow_pickle=True)["index"].item()) if store.exists() else {}
by = {}
for k in keys:
    ep, i = k.rsplit(":", 1); by.setdefault(ep, []).append(int(i))
K, T, J = [], [], []
miss = 0
for ep, idx in sorted(by.items()):
    if not Path(ep).exists():
        miss += len(idx); continue
    z = np.load(ep); off, jp, ft = z["film_off"], z["film_jpg"], z["film_tick"]
    for i in idx:
        K.append(f"{ep}:{i}"); T.append(int(ft[i])); J.append(jp[off[i]:off[i + 1]].tobytes())
offs = np.cumsum([0] + [len(x) for x in J])
np.savez(store, keys=np.array(K), ticks=np.array(T, np.int32), off=offs, jpg=np.frombuffer(b"".join(J), np.uint8))
print(json.dumps({"keys": len(keys), "stored": len(K), "missing_episodes_frames": miss, "MB": round(offs[-1] / 1e6, 1)}))
