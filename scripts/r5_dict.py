import sys, json, numpy as np
from pathlib import Path
from safetensors import safe_open
from transformers import AutoTokenizer
sys.path.insert(0, ".")
from scripts import r5_tangent as T
from scripts import r4_coach as r4
GROUPS = {"jump": ["jumping"], "dive": ["diving", "sliding"], "crouch": ["crawling", "kneeling"], "punch": ["punching", "kicking"], "run": ["running", "walking"], "stand": ["standing"]}
REF = ["jumping", "diving", "sliding", "crawling", "kneeling", "punching", "kicking", "running", "walking", "standing", "swimming", "falling", "climbing", "flying"]
NAMES = [f"stick({c % 5 - 2:+d},{c // 5 - 2:+d})" for c in range(25)] + ["stick_x", "stick_y", "A_rate", "A_onsets", "B_rate", "B_onsets", "Z_rate", "Z_onsets"]
dim, start = 64, int(sys.argv[1]) if len(sys.argv) > 1 else 10
snap = next(p for p in (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots").iterdir() if p.is_dir())
tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
ids = {}
for w in REF:
    e = tok.encode(" " + w, add_special_tokens=False)
    assert len(e) == 1, w
    ids[w] = e[0]
idx = json.load(open(snap / "model.safetensors.index.json"))["weight_map"]
with safe_open(str(snap / idx["lm_head.weight"]), "pt") as f:
    U = f.get_tensor("lm_head.weight")[[ids[w] for w in REF]].float().numpy()
files = sorted((T.OUT / "z").glob("*.npz"))
raw = {p.stem: np.load(p)["h"].astype(np.float32) for p in files}
from sklearn.decomposition import PCA
pca = PCA(n_components=dim, svd_solver="randomized", random_state=0).fit(np.concatenate([v for n, v in raw.items() if T.identity(n)[1] in (0, 1)]))
Z = {n: pca.transform(v).astype(np.float32) for n, v in raw.items()}
Up = U @ pca.components_.T
Up = Up - Up.mean(0)
G = np.stack([Up[[REF.index(w) for w in ws]].mean(0) for ws in GROUPS.values()])
ACT = {n: r4.load(n)[2].astype(int) for n in raw}
def feats(a, shift=0):
    a = np.roll(a, shift, 0)
    on = np.zeros((200, 3), bool)
    on[1:] = (a[1:, 1:] > 0) & (a[:-1, 1:] == 0)
    out = []
    for w in range(19):
        s = a[start + 10 * w: start + 10 * w + 10]
        if len(s) == 0:
            s = a[-1:]
        o = on[start + 10 * w: start + 10 * w + 10]
        h = np.bincount(s[:, 0], minlength=25) / len(s)
        b = []
        for j in range(3):
            b += [(s[:, j + 1] > 0).mean(), o[:, j].sum()]
        out.append(np.r_[h, (s[:, 0] % 5 - 2).mean(), (s[:, 0] // 5 - 2).mean(), b])
    return np.array(out, np.float32)
def fit(clips, rng=None):
    z = np.concatenate([Z[c][:19] for c in clips]); y = np.concatenate([Z[c][1:] - Z[c][:19] for c in clips])
    u = np.concatenate([feats(ACT[c], 0 if rng is None else int(rng.integers(30, 171))) for c in clips])
    um, us = u.mean(0), u.std(0) + 1e-6
    X = np.c_[z, (u - um) / us, np.ones(len(z))]
    W = np.linalg.solve(X.T @ X + 10.0 * np.eye(X.shape[1]), X.T @ y)
    return W[dim:dim + u.shape[1]].T, um, us
rng = np.random.default_rng(0)
cols = [NAMES.index(n) for n in ("A_onsets", "B_onsets", "Z_onsets", "Z_rate", "stick(+0,+0)")]
print(f"action window = ticks [10w+{start}, 10w+{start + 10}); null = circular shift of each clip's whole action trace by 30..170 ticks, 200 draws; clips {len(raw)}")
for split, seeds in (("train", (0, 1)), ("heldout", (2,))):
    clips = [c for c in raw if T.identity(c)[1] in seeds]
    M, um, us = fit(clips)
    D = G @ M
    N = np.stack([G @ fit(clips, rng)[0] for _ in range(200)])
    zs = (D - N.mean(0)) / N.std(0)
    print(f"\n{split}: clips {len(clips)} transitions {19 * len(clips)}")
    print("  rows jump dive crouch punch run stand; cols A_onsets B_onsets Z_onsets Z_rate stick_centre;  value (z vs circular-shift null)")
    for i, g in enumerate(GROUPS):
        print("   ", g.ljust(7), "  ".join(f"{D[i, j]:+.3f} ({zs[i, j]:+5.1f})" for j in cols))
    if split == "train" and start == 10:
        np.save(T.OUT / "D3.npy", D)
        json.dump({"um": um.tolist(), "us": us.tolist(), "start": start}, open(T.OUT / "D3_meta.json", "w"))
        for k in range(3):
            Ms, ums, uss = fit(clips, np.random.default_rng(100 + k))
            np.save(T.OUT / f"D3_shift{k}.npy", G @ Ms)
            json.dump({"um": ums.tolist(), "us": uss.tolist(), "start": start}, open(T.OUT / f"D3_shift{k}_meta.json", "w"))
