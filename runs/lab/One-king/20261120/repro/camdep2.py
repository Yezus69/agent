import json, sys
import numpy as np, torch, torch.nn as nn
from pathlib import Path
ROOT = Path("/home/yezus/agent/runs/lab/One-king/20261120")
dev = torch.device("cuda:2")
rng = np.random.default_rng(0)
def telem(run):
    parts, nxt = [], None
    for f in sorted((run / "telem").glob("t*.npz")):
        k = int(f.stem[1:])
        if nxt is not None and k != nxt: break
        with np.load(f) as z:
            parts.append({c: z[c] for c in ("level", "pos", "action", "cam", "focus")})
        nxt = k + len(parts[-1]["level"])
    return {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
def load(actor_dir, tape_dir, nmax):
    m = json.load(open(tape_dir / "meta.json")); cap = m["cap"]; head = int(np.load(tape_dir / "head.npy")[0])
    tel = telem(actor_dir)
    T = min(head, len(tel["level"])); lo = max(0, head - cap)
    ticks = np.arange(lo, T)
    lv = tel["level"][ticks]; act = tel["action"][ticks].astype(np.int64)
    tt, bb = np.nonzero((lv == 9) & (act != 0))
    pick = np.sort(rng.choice(len(tt), min(nmax, len(tt)), replace=False))
    tt, bb = tt[pick], bb[pick]
    gt = ticks[tt]; rows = gt % cap
    pos = tel["pos"][gt, bb]; cam = tel["cam"][gt, bb]; foc = tel["focus"][gt, bb]
    yaw = np.degrees(np.arctan2(foc[:, 0] - cam[:, 0], foc[:, 2] - cam[:, 2]))
    out = {"pos": pos, "yaw": yaw, "body": bb, "tick": gt}
    for k in ("e", "h", "place", "lid"):
        arr = np.load(tape_dir / f"{k}.npy", mmap_mode="r")
        out[k] = np.stack([np.asarray(arr[r, b]) for r, b in zip(rows, bb)]).astype(np.float32 if k != "lid" else np.int64)
    return out
train = [load(ROOT / f"runA/{arm}/{a}", next((ROOT / f"runA/{arm}/pool").glob(f"{a}-*")), 60000) for arm in ("new", "parent") for a in ("A0", "A1")]
test = [load(ROOT / "runB/control" / a, next((ROOT / "runB/control/pool").glob(f"{a}-*")), 60000) for a in ("A0", "A1")]
cat = lambda L, k: np.concatenate([d[k] for d in L])
res = {}
probes = {}
for k in ("h", "e", "place"):
    X = torch.as_tensor(cat(train, k), device=dev); Y = torch.as_tensor(cat(train, "pos")[:, [0, 2]] / 1000.0, device=dev)
    mu, sd = X.mean(0), X.std(0) + 1e-4
    net = nn.Sequential(nn.Linear(X.shape[1], 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 2)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    for step in range(6000):
        i = torch.randint(0, len(X), (2048,), device=dev)
        loss = (net((X[i] - mu) / sd) - Y[i]).abs().sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    probes[k] = (net, mu, sd)
for ti, d in enumerate(test):
    N = len(d["pos"])
    with torch.no_grad():
        pred = {k: (probes[k][0]((torch.as_tensor(d[k], device=dev) - probes[k][1]) / probes[k][2]).cpu().numpy() * 1000.0) for k in probes}
    err = {k: float(np.median(np.linalg.norm(pred[k] - d["pos"][:, [0, 2]], axis=1))) for k in pred}
    i = rng.integers(N, size=6_000_000); j = rng.integers(N, size=6_000_000)
    cross = d["lid"][i] != d["lid"][j]
    cross &= ~((d["body"][i] == d["body"][j]) & (np.abs(d["tick"][i] - d["tick"][j]) < 600))
    p = d["pos"]
    dx = np.linalg.norm(p[i][:, [0, 2]] - p[j][:, [0, 2]], axis=1); dy = np.abs(p[i, 1] - p[j, 1])
    dyaw = np.abs((d["yaw"][i] - d["yaw"][j] + 180) % 360 - 180)
    same = cross & (dx < 150) & (dy < 100) & (dyaw > 90)
    far = cross & (dx > 800) & (dx < 1500) & (dyaw < 20)
    r = {"rows": int(N), "probe_median_err_units": {k: round(v, 0) for k, v in err.items()}, "pairs_same_place_diff_yaw_crosslife": int(same.sum()), "pairs_far_same_yaw_crosslife": int(far.sum())}
    for k in ("h", "e", "place"):
        x = d[k] / (np.linalg.norm(d[k], axis=1, keepdims=True) + 1e-6)
        c = np.einsum("nd,nd->n", x[i], x[j])
        a, b = rng.choice(c[same], 20000), rng.choice(c[far], 20000)
        pa = np.linalg.norm(pred[k][i] - pred[k][j], axis=1)
        a2, b2 = rng.choice(pa[same], 20000), rng.choice(pa[far], 20000)
        r[k] = {"raw_cos_P(same>far)": round(float((a > b).mean()), 3), "oracle_probe_P(closer)": round(float((a2 < b2).mean()), 3),
                "probe_dist_same_med": round(float(np.median(pa[same])), 0), "probe_dist_far_med": round(float(np.median(pa[far])), 0)}
    res[f"test{ti}"] = r
    print(json.dumps(r), flush=True)
json.dump(res, open("/home/yezus/agent/runs/lab/One-king/20261120/repro/camdep2.json", "w"), indent=1)
