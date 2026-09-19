import sys, json, re, numpy as np, torch
from pathlib import Path
from safetensors import safe_open
from transformers import AutoTokenizer
sys.path.insert(0, ".")
from scripts import r5_tangent as T
snap = next(p for p in (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots").iterdir() if p.is_dir())
idx = json.load(open(snap / "model.safetensors.index.json"))["weight_map"]
key = "lm_head.weight"
with safe_open(str(snap / idx[key]), "pt") as f:
    U = f.get_tensor(key).float().numpy()
tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
dim = 64
shuffle = len(sys.argv) > 1 and sys.argv[1] == "shuffle"
pca, projected, sets = T.arrays("h", dim)
z, u, y, policy, meta = sets["train"]
if shuffle:
    rng = np.random.default_rng(0); ix = np.arange(len(u))
    for p in set(policy):
        j = np.flatnonzero(policy == p); ix[j] = rng.permutation(j)
    u = u[ix]
um, us = u.mean(0), u.std(0) + 1e-6
X = np.c_[z, (u - um) / us, np.ones(len(z))]
W = np.linalg.solve(X.T @ X + 10.0 * np.eye(X.shape[1]), X.T @ y)
M = W[dim:dim + u.shape[1]].T
words = [tok.decode([i]) for i in range(U.shape[0])]
keep = np.array([bool(re.fullmatch(r" [a-z]{4,}", w)) for w in words])
Uk = U[keep]; wk = [w for w, k in zip(words, keep) if k]
P = Uk @ pca.components_.T
P = P - P.mean(0)
D = P @ M
names = [f"stick({c % 5 - 2:+d},{c // 5 - 2:+d})" for c in range(25)] + ["stick_x", "stick_y", "A_rate", "A_onsets", "B_rate", "B_onsets", "Z_rate", "Z_onsets"]
print(f"vocabulary kept (lowercase words with leading space): {len(wk)}  shuffle={shuffle}")
for feat in ("A_onsets", "B_onsets", "Z_onsets", "Z_rate", "stick(+0,+0)"):
    d = D[:, names.index(feat)]
    top = np.argsort(-d)[:25]
    print(f"{feat}: top words ->", ", ".join(wk[i].strip() for i in top))
    for probe in ("jumping", "punching", "kicking", "crouching", "standing", "running", "diving", "swimming"):
        if " " + probe in wk:
            r = int((d > d[wk.index(" " + probe)]).sum()) + 1
            print(f"     rank of '{probe}': {r}/{len(wk)}", end="")
    print()
