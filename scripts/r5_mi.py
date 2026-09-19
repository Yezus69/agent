import sys, json, numpy as np, collections
sys.path.insert(0, "scripts")
import r5_bridge as R, r4_coach as r4
part, channel = sys.argv[1], sys.argv[2]
q = json.load(open(R.OUT / f"q_{channel}_{part}.json"))
xs = [c for c in R.names(part) if c in q]
acts = {c: r4.load(c)[2].astype(int) for c in xs}
lab = {c: np.array([int(np.argmax(q[c][str(min(19, (t + 3) // 10))])) for t in range(200)]) for c in xs}
def mi(x, y):
    n = len(x); j = collections.Counter(zip(x, y)); a = collections.Counter(x); b = collections.Counter(y)
    v = sum(c / n * np.log2(c * n / (a[i] * b[k])) for (i, k), c in j.items())
    return v - (len(a) - 1) * (len(b) - 1) / (2 * n * np.log(2))
def total(m):
    L = np.concatenate([lab[m[c]] for c in xs]); A = np.concatenate([acts[c] for c in xs])
    return np.array([mi(L.tolist(), A[:, k].tolist()) for k in range(4)])
true = total({c: c for c in xs})
rng = np.random.default_rng(0); null = []
for i in range(200):
    null.append(total(R.packet_map(xs, 1000 + i)))
null = np.array(null)
print(f"{channel} {part}: clips {len(xs)} ticks {200 * len(xs)}")
for k, h in enumerate(("stick", "A", "B", "Z")):
    print(f"  {h}: MI(label; action) = {true[k]:.4f} bits/decision   shuffled-packet mean {null[:, k].mean():.4f}  99th pct {np.quantile(null[:, k], .99):.4f}")
print(f"  total (sum of heads): {true.sum():.4f} bits/decision = {true.sum() * 200:.1f} bits/clip;  shuffled {null.sum(1).mean():.4f}, 99th pct {np.quantile(null.sum(1), .99):.4f}")
