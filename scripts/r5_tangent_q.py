import sys, json, numpy as np
sys.path.insert(0, ".")
from scripts import r5_tangent as T
from scripts import r4_coach as r4
start = 10
def feats(a):
    on = np.zeros((200, 3), bool)
    on[1:] = (a[1:, 1:] > 0) & (a[:-1, 1:] == 0)
    out = []
    for w in range(19):
        s, o = a[start + 10 * w: start + 10 * w + 10], on[start + 10 * w: start + 10 * w + 10]
        b = []
        for j in range(3):
            b += [(s[:, j + 1] > 0).mean(), o[:, j].sum()]
        out.append(np.r_[np.bincount(s[:, 0], minlength=25) / len(s), (s[:, 0] % 5 - 2).mean(), (s[:, 0] // 5 - 2).mean(), b])
    return np.array(out)
clips = sorted(p.stem for p in (T.OUT / "z").glob("*.npz"))
split = {"seed": 0, "train": [c for c in clips if T.identity(c)[1] in (0, 1)], "heldout": [c for c in clips if T.identity(c)[1] == 2]}
json.dump(split, open(T.OUT.parent / "split_tan3.json", "w"))
RAW = {c: feats(r4.load(c)[2].astype(int)) for c in clips}
for tag, dfile in (("tan3", "D3"), ("tan3S0", "D3_shift0"), ("tan3S1", "D3_shift1"), ("tan3S2", "D3_shift2")):
    D = np.load(T.OUT / f"{dfile}.npy")
    meta = json.load(open(T.OUT / f"{dfile}_meta.json"))
    assert meta["start"] == start
    F = {c: (RAW[c] - np.array(meta["um"])) / np.array(meta["us"]) for c in clips}
    S = {c: F[c] @ D.T for c in clips}
    tr = np.concatenate([S[c] for c in split["train"]]); m, s = tr.mean(0), tr.std(0) + 1e-9
    for part in ("train", "heldout"):
        q = {}
        for c in split[part]:
            zs = 2.0 * (S[c] - m) / s
            p = np.exp(zs - zs.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            rows = np.zeros((20, 8)); rows[0, 7] = 1; rows[1:, :6] = p
            q[c] = {str(w): rows[w].tolist() for w in range(20)}
        json.dump(q, open(T.OUT.parent / f"q_{tag}_{part}.json", "w"))
    print(tag, len(split["train"]), len(split["heldout"]))
