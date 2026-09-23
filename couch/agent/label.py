import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from couch.agent.pursuit import bilinear

PROBES = (
    ("Where in this picture is {x}? Answer left, middle, right, or none. Use picture thirds; answer none when it is absent.", "Location:", ("left", "middle", "right", "none")),
    ("How close is Mario to {x} in this picture? Answer near, far, or unknown. Answer unknown when its location cannot be determined.", "Distance:", ("near", "far", "unknown")),
)


class Labeler:
    def __init__(self, device="cuda"):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        snaps = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots"
        path = next(p for p in snaps.iterdir() if p.is_dir())
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True, min_pixels=80 * 28 * 28, max_pixels=110 * 28 * 28)
        self.proc.tokenizer.padding_side = "left"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device).eval()
        self.device = device
        self.ids = [[self.proc.tokenizer.encode(" " + w, add_special_tokens=False)[0] for w in words] for _, _, words in PROBES]

    @torch.no_grad()
    def __call__(self, images, text, batch=20):
        out = []
        for (question, prefix, _), ids in zip(PROBES, self.ids):
            prompt = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question.format(x=text)}]}]
            chat = self.proc.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True) + prefix
            rows = []
            for s in range(0, len(images), batch):
                chunk = [Image.fromarray(im) if isinstance(im, np.ndarray) else im for im in images[s:s + batch]]
                inp = {k: v.to(self.device) for k, v in self.proc(text=[chat] * len(chunk), images=chunk, padding=True, return_tensors="pt").items()}
                logits = self.model(**inp, use_cache=False, logits_to_keep=1).logits[:, -1].float()
                rows.append(logits.log_softmax(-1)[:, ids].cpu().numpy())
            out.append(np.concatenate(rows))
        return np.concatenate(out, 1).astype(np.float32)


def ridge(A, Y, lam, device="cuda"):
    A, Y = torch.as_tensor(A, dtype=torch.float64, device=device), torch.as_tensor(Y, dtype=torch.float64, device=device)
    return torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1], dtype=torch.float64, device=device), A.T @ Y).float().cpu().numpy()


def fit(body, name, text, f, logp, groups, lam=1e4, device="cuda"):
    f, Y = np.asarray(f, np.float32), np.asarray(logp, np.float32)
    ym, ys, fm, fs = Y.mean(0), Y.std(0) + 1e-6, f.mean(0), f.std(0) + 1e-6
    A, T = np.c_[(f - fm) / fs, np.ones(len(f), np.float32)], (Y - ym) / ys
    folds = np.asarray(groups) % 3
    r2 = np.mean([1 - ((T[folds == k] - A[folds == k] @ ridge(A[folds != k], T[folds != k], lam, device)) ** 2).mean(0) / (T[folds == k].var(0) + 1e-9) for k in range(3) if (folds == k).any() and (folds != k).any()], 0)
    head = ridge(A, T, lam, device)
    m = torch.load(Path(body) / "map7.pt", weights_only=False, map_location="cpu")
    q = bilinear(torch.as_tensor(A @ head), torch.as_tensor(np.asarray(m["UD"], np.float32)), torch.as_tensor(np.asarray(m["b"], np.float32))).numpy()
    spread = float(np.median(q.max(1) - q.mean(1)))
    torch.save({"fm": fm, "fs": fs, "head": head, "ym": ym, "ys": ys, "b": m["b"], "bs": m["bs"], "UD": m["UD"], "spread": spread, "text": text, "frames": len(f), "r2": r2.tolist()}, Path(body) / "nouns" / f"{name}.pt")
    return {"noun": name, "frames": len(f), "r2": np.round(r2, 3).tolist(), "p_none": float(np.median(np.exp(Y[:, 3]))), "seen": float((np.exp(Y[:, 3]) < .5).mean()), "spread": spread}


def frames(run, scene=None, limit=3000, seed=0, rare=0.5):
    rows, cls = [], []
    for p in sorted((Path(run) / "episodes").glob("e??_?????.npz")):
        z = np.load(p)
        keep = np.flatnonzero(z["scene"] == scene) if scene else np.arange(len(z["tick"]))
        if len(keep):
            f = z["f"][keep].astype(np.float32)
            spread = f[:, 768:].reshape(len(keep), -1, 768).std(1).mean(1)
            rows += [(p, int(k), s) for k, s in zip(keep, spread)]
            cls.append(f[:, :768] / np.linalg.norm(f[:, :768], axis=1, keepdims=True))
    rng = np.random.default_rng(seed)
    if len(rows) > limit:
        F = np.concatenate(cls)
        ref = F[rng.choice(len(F), min(2000, len(F)), replace=False)]
        score = 1 - np.sort(F @ ref.T, 1)[:, -10:].mean(1)
        varied = np.array([r[2] for r in rows]) >= np.percentile([r[2] for r in rows], 40)
        top = [i for i in np.argsort(-score) if varied[i]][: int(limit * rare)]
        rest = np.setdiff1d(np.arange(len(rows)), top)
        pick = np.concatenate([top, rng.choice(rest, limit - len(top), replace=False)]).astype(int)
        rows = [rows[i] for i in sorted(pick)]
    rows = [(p, k) for p, k, _ in rows]
    feats, images, groups, cache = [], [], [], {}
    for p, k in rows:
        if p not in cache:
            z = np.load(p)
            cache = {p: (z["f"], z["jpg"], z["off"])}
        f, jpg, off = cache[p]
        feats.append(f[k].astype(np.float32))
        images.append(np.asarray(Image.open(io.BytesIO(jpg[off[k]:off[k + 1]].tobytes())).convert("RGB")))
        groups.append(hash(p.stem) & 0xFFFF)
    return np.stack(feats) if feats else np.zeros((0, 9984), np.float32), images, np.array(groups)
