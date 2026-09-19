import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import r4_coach as r4

OUT = ROOT / "runs/r5/tangent"
WORDS = ["jumping", "diving", "sliding", "kneeling", "crawling", "punching", "kicking", "running", "walking", "standing", "swimming", "falling", "climbing", "flying"]
EFFECTS = ["jump", "dive", "crouch", "punch", "run", "stand"]
WORD_GROUPS = {"jump": ["jumping"], "dive": ["diving", "sliding"], "crouch": ["kneeling", "crawling"], "punch": ["punching", "kicking"], "run": ["running", "walking"], "stand": ["standing"]}


def identity(name):
    m = re.match(r"^([A-Za-z]+)(\d)_", name)
    if not m:
        raise ValueError(name)
    return m.group(1), int(m.group(2))


def action_features(act, w):
    a, prev = act[10 * w + 10:10 * w + 20], act[10 * w + 9:10 * w + 19]
    h = np.bincount(a[:, 0], minlength=25).astype(np.float32) / len(a)
    x = a[:, 0] % 5 - 2
    y = a[:, 0] // 5 - 2
    b = []
    for j in range(1, 4):
        q = a[:, j] > 0
        b += [q.mean(), np.count_nonzero(q & ~(prev[:, j] > 0))]
    return np.r_[h, x.mean(), y.mean(), b].astype(np.float32)


def extract(limit="0", batch="8"):
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    snaps = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots"
    model_path = next(p for p in snaps.iterdir() if p.is_dir())
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, min_pixels=80 * 28 * 28, max_pixels=110 * 28 * 28)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to("cuda").eval()
    torch.set_grad_enabled(False)
    head = model.get_output_embeddings()
    ids = [processor.tokenizer.encode(" " + w, add_special_tokens=False) for w in WORDS]
    assert all(len(i) == 1 for i in ids)
    ids = [i[0] for i in ids]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "z").mkdir(exist_ok=True)
    (OUT / "words.json").write_text(json.dumps(dict(zip(WORDS, ids)), indent=1), encoding="utf-8")
    np.save(OUT / "U.npy", head.weight.detach().float().cpu().numpy()[ids])
    names = sorted(p.stem for p in r4.CLIPS.glob("*.npz"))
    names = np.random.default_rng(0).permutation(names).tolist()
    if int(limit):
        names = names[: int(limit)]
    prompt = [{"role": "user", "content": [{"type": "image"}] * 6 + [{"type": "text", "text": "These are six consecutive frames from Super Mario 64 spanning one second. In one word, what is Mario doing?"}]}]
    text = processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True) + "Mario is"
    checked, done, t0 = False, 0, time.time()
    base = getattr(model, "model", model)
    norm = getattr(getattr(base, "language_model", base), "norm", None)
    apply_norm = False
    for ci, name in enumerate(names):
        dst = OUT / "z" / f"{name}.npz"
        if dst.exists():
            continue
        clip = r4.load(name)
        hs, es, ls = [], [], []
        for first in range(0, 20, int(batch)):
            ws = list(range(first, min(20, first + int(batch))))
            images = [Image.fromarray(r4.frame(clip, min(199, 10 * w + k))[..., ::-1]) for w in ws for k in (0, 2, 4, 6, 8, 10)]
            inp = processor(text=[text] * len(ws), images=images, padding=True, return_tensors="pt")
            inp = {k: v.to("cuda") for k, v in inp.items()}
            with torch.no_grad():
                out = model(**inp, output_hidden_states=True, use_cache=False, logits_to_keep=1)
            h = out.hidden_states[-1][:, -1]
            if not checked:
                direct = (head(h).float() - out.logits[:, -1].float()).abs().max().item()
                altered = float("inf") if norm is None else (head(norm(h)).float() - out.logits[:, -1].float()).abs().max().item()
                apply_norm = altered < direct
                error = min(direct, altered)
                print(f"lm_head max error {error:.6g} ({'applied final norm' if apply_norm else 'hidden_states[-1]'})", flush=True)
                if error > 1e-2:
                    raise RuntimeError(f"lm_head verification failed: {error}")
                checked = True
            if apply_norm:
                h = norm(h)
            hs.append(h.float().cpu().numpy())
            es.append(out.hidden_states[-9][:, -1].float().cpu().numpy())
            ls.append(out.logits[:, -1, ids].float().cpu().numpy())
            done += len(ws)
            print(f"{ci + 1}/{len(names)} {done / (time.time() - t0):.2f} windows/s", flush=True)
            del out, inp
        np.savez(dst, h=np.concatenate(hs).astype(np.float16), early=np.concatenate(es).astype(np.float16), logits=np.concatenate(ls).astype(np.float16))


class MLP(torch.nn.Module):
    def __init__(self, n, d):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, d))

    def forward(self, x):
        return self.net(x)


def arrays(key, dim):
    files = sorted((OUT / "z").glob("*.npz"))
    raw = {p.stem: np.load(p)[key].astype(np.float32) for p in files}
    train = np.concatenate([v for n, v in raw.items() if identity(n)[1] in (0, 1)])
    pca = PCA(n_components=min(dim, train.shape[0] - 1, train.shape[1]), svd_solver="randomized", random_state=0).fit(train)
    projected = {n: pca.transform(v).astype(np.float32) for n, v in raw.items()}
    return pca, projected, datasets(projected)


def datasets(projected):
    sets = {}
    for split, seeds in (("train", (0, 1)), ("test", (2,))):
        z, u, y, policy, meta = [], [], [], [], []
        for name, q in projected.items():
            p, seed = identity(name)
            if seed not in seeds:
                continue
            act = r4.load(name)[2]
            for w in range(19):
                z.append(q[w]); y.append(q[w + 1] - q[w]); u.append(action_features(act, w)); policy.append(p); meta.append((name, w))
        sets[split] = tuple(map(np.asarray, (z, u, y, policy, meta)))
    return sets


def train_net(z, u, y):
    x = np.concatenate([z, u], 1) if u is not None else z
    xm, xs = x.mean(0), x.std(0) + 1e-6
    ym, ys = y.mean(0), y.std(0) + 1e-6
    tx = torch.from_numpy((x - xm) / xs).float()
    ty = torch.from_numpy((y - ym) / ys).float()
    torch.manual_seed(0)
    net = MLP(x.shape[1], y.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    for _ in range(20):
        for ix in torch.randperm(len(tx)).split(512):
            loss = (net(tx[ix]) - ty[ix]).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return {"state": net.state_dict(), "xm": xm, "xs": xs, "ym": ym, "ys": ys, "nin": x.shape[1]}


def predict(bundle, z, u=None):
    x = np.concatenate([z, u], 1) if u is not None else z
    net = MLP(bundle["nin"], len(bundle["ym"]))
    net.load_state_dict(bundle["state"]); net.eval()
    with torch.no_grad():
        q = net(torch.from_numpy((x - bundle["xm"]) / bundle["xs"]).float()).numpy()
    return q * bundle["ys"] + bundle["ym"]


def r2(y, q):
    return float(np.mean(1 - np.mean((y - q) ** 2, 0) / (np.var(y, 0) + 1e-8)))


def fit(dim="64"):
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    pca, _, sets = arrays("h", int(dim))
    z, u, y, policy, _ = sets["train"]
    rng, us = np.random.default_rng(0), u.copy()
    for p in np.unique(policy):
        ix = np.flatnonzero(policy == p); us[ix] = u[rng.permutation(ix)]
    models = {"B": train_net(z, u, y), "B0": train_net(z, None, y), "Bs": train_net(z, us, y)}
    U = np.load(OUT / "U.npy").astype(np.float32)
    d = U @ pca.components_.T
    d -= d.mean(0, keepdims=True)
    tz, tu, ty, _, _ = sets["test"]
    pred = {"B": predict(models["B"], tz, tu), "B0": predict(models["B0"], tz), "Bs": predict(models["Bs"], tz, tu)}
    lines = [f"action_features 33; PCA {pca.n_components_}"]
    lines += [f"{k} heldout_R2 {r2(ty, q):.4f} word_R2 {r2(ty @ d.T, q @ d.T):.4f}" for k, q in pred.items()]
    epca, _, esets = arrays("early", int(dim))
    ez, eu, ey, ep, _ = esets["train"]
    eus = eu.copy()
    for p in np.unique(ep):
        ix = np.flatnonzero(ep == p); eus[ix] = eu[rng.permutation(ix)]
    etz, etu, ety, _, _ = esets["test"]
    for k, uu in (("B", eu), ("B0", None), ("Bs", eus)):
        m = train_net(ez, uu, ey)
        lines.append(f"early_{k} heldout_R2 {r2(ety, predict(m, etz, etu if k != 'B0' else None)):.4f}")
    artifact = {"pca_mean": pca.mean_, "pca_components": pca.components_, "directions": d, "models": models, "words": WORDS}
    torch.save(artifact, OUT / "fit.pt")
    print("\n".join(lines))


def auc(y, s):
    return float("nan") if len(np.unique(y)) < 2 else roc_auc_score(y, s)


def gate():
    a = torch.load(OUT / "fit.pt", map_location="cpu", weights_only=False)
    projected = {p.stem: ((np.load(p)["h"].astype(np.float32) - a["pca_mean"]) @ a["pca_components"].T).astype(np.float32) for p in sorted((OUT / "z").glob("*.npz"))}
    sets = datasets(projected)
    tz, tu, _, _, meta = sets["test"]
    pb = predict(a["models"]["B"], tz, tu); p0 = predict(a["models"]["B0"], tz); ps = predict(a["models"]["Bs"], tz, tu)
    words = {w: a["directions"][i] for i, w in enumerate(a["words"])}
    dirs = np.stack([np.mean([words[w] for w in WORD_GROUPS[g]], 0) for g in EFFECTS])
    truth = np.zeros((len(meta), 6), bool)
    future = np.zeros_like(pb)
    clips = {}
    for i, (name, sw) in enumerate(meta):
        w = int(sw); clip = clips.setdefault(name, r4.load(name)); tel = clip[3]; names = np.array([r4.NAMES.get(int(x), "?") for x in tel["action"]]); lo, hi = 10 * w + 10, 10 * w + 20
        for j, g in enumerate(EFFECTS[:4]):
            hit = np.array([bool(re.match(r4.FINE[g], n)) for n in names]); truth[i, j] = np.any(hit[lo:hi] & ~hit[lo - 1:hi - 1])
        truth[i, 4] = np.count_nonzero(names[lo:hi] == "ACT_WALKING") >= 7
        truth[i, 5] = sum(r4.klass(x) == "idle" for x in tel["action"][lo:hi]) >= 7
        q = projected[name]; future[i] = q[w + 1] - q[w]
    scores, shuffled, hindsight = (pb - p0) @ dirs.T, (ps - p0) @ dirs.T, future @ dirs.T
    matrix = np.array([[auc(truth[:, k], scores[:, g]) for k in range(6)] for g in range(6)])
    smatrix = np.array([[auc(truth[:, k], shuffled[:, g]) for k in range(6)] for g in range(6)])
    rng = np.random.default_rng(1); rd = rng.normal(size=(200, pb.shape[1])); rd /= np.linalg.norm(rd, axis=1, keepdims=True)
    null = np.array([[auc(truth[:, k], (pb - p0) @ q) for k in range(6)] for q in rd])
    href = np.array([auc(truth[:, k], hindsight[:, k]) for k in range(6)])
    ci, clip_names = [], np.array([x[0] for x in meta]); unique = np.unique(clip_names)
    for k in range(6):
        vals = []
        for _ in range(1000):
            pick = rng.choice(unique, len(unique), replace=True); ix = np.concatenate([np.flatnonzero(clip_names == c) for c in pick]); vals.append(auc(truth[ix, k], scores[ix, k]))
        ci.append(np.nanpercentile(vals, [2.5, 97.5]))
    null_mean, null99 = np.nanmean(null, 0), np.nanpercentile(null, 99, axis=0)
    passed = [matrix[k, k] >= .65 and ci[k][0] > smatrix[k, k] and ci[k][0] > null99[k] for k in range(4)]
    lines = ["rows=direction, columns=truth " + " ".join(EFFECTS), "B", np.array2string(matrix, precision=3), "Bs", np.array2string(smatrix, precision=3)]
    lines += ["effect diag shuffled null_mean null_p99 hindsight ci95 pass"] + [f"{g} {matrix[k,k]:.3f} {smatrix[k,k]:.3f} {null_mean[k]:.3f} {null99[k]:.3f} {href[k]:.3f} [{ci[k][0]:.3f},{ci[k][1]:.3f}] {passed[k] if k < 4 else '-'}" for k, g in enumerate(EFFECTS)]
    lines += [f"BAR {'ALIVE' if sum(passed) >= 3 else 'DEAD'} ({sum(passed)}/4 onset effects)"]
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8"); print("\n".join(lines))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
