import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROMPT = "Locate {x} in the image. Output the bounding box as JSON: {{\"bbox_2d\": [x1, y1, x2, y2]}}. If it is not visible, output {{\"bbox_2d\": null}}."


class Grounder:
    def __init__(self, device="cuda"):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        snaps = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots"
        path = next(p for p in snaps.iterdir() if p.is_dir())
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True, min_pixels=256 * 28 * 28, max_pixels=400 * 28 * 28)
        self.proc.tokenizer.padding_side = "left"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, images, text, batch=16):
        prompt = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(x=text)}]}]
        chat = self.proc.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        out = []
        for s in range(0, len(images), batch):
            chunk = [Image.fromarray(im) for im in images[s:s + batch]]
            inp = self.proc(text=[chat] * len(chunk), images=chunk, padding=True, return_tensors="pt").to(self.device)
            gen = self.model.generate(**inp, max_new_tokens=40, do_sample=False)
            texts = self.proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            for im, (h, w), t in zip(chunk, (inp["image_grid_thw"][:, 1:] * 14).tolist(), texts):
                m = re.search(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", t)
                if m is None:
                    out.append(None)
                    continue
                x1, y1, x2, y2 = (float(v) for v in m.groups())
                sx, sy = im.width / w, im.height / h
                out.append((x1 * sx, y1 * sy, x2 * sx, y2 * sy))
        return out


def targets(box, hw, cell=16):
    R, C = hw[0] // cell, hw[1] // cell
    y = np.zeros((R, C), np.float32)
    if box is not None:
        x1, y1, x2, y2 = box
        cx, cy = (np.arange(C) + 0.5) * cell, (np.arange(R) + 0.5) * cell
        y[np.ix_((cy >= y1 - 4) & (cy <= y2 + 4), (cx >= x1 - 4) & (cx <= x2 + 4))] = 1
    return y.ravel()


def fit(patches, boxes, hw, steps=2000, device="cuda"):
    X = torch.as_tensor(np.asarray(patches, np.float32), device=device)
    Y = torch.as_tensor(np.stack([targets(b, hw) for b in boxes]), device=device)
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    lin = torch.nn.Linear(X.shape[-1], 1).to(device)
    opt = torch.optim.AdamW(lin.parameters(), 1e-3, weight_decay=1e-2)
    pos = Y.mean().clamp(min=1e-3)
    for _ in range(steps):
        i = torch.randint(len(X), (64,), device=device)
        lg = lin((X[i] - mu) / sd)[..., 0]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, Y[i], pos_weight=(1 - pos) / pos / 4)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"mu": mu.cpu(), "sd": sd.cpu(), "w": lin.weight.detach()[0].cpu(), "b": float(lin.bias.detach()), "hw": list(hw)}


class Avatar:
    def __init__(self, path, device):
        v = torch.load(path, weights_only=False, map_location="cpu")
        self.mu, self.sd, self.w, self.b = v["mu"].to(device), v["sd"].to(device), v["w"].to(device), v["b"]
        self.R, self.C = v["hw"][0] // 16, v["hw"][1] // 16
        self.g = (v["gate_mu"].to(device), v["gate_sd"].to(device), v["gate_w"].to(device), v["gate_b"]) if "gate_w" in v else None

    @torch.no_grad()
    def gate(self, patches):
        if self.g is None:
            return torch.ones(len(patches), device=patches.device)
        mu, sd, w, b = self.g
        return torch.sigmoid(((patches.float().mean(1) - mu) / sd) @ w + b)

    @torch.no_grad()
    def prob(self, patches):
        return torch.sigmoid(((patches.float() - self.mu) / self.sd) @ self.w + self.b).view(len(patches), self.R, self.C)

    @torch.no_grad()
    def feet(self, patches, thr=0.5):
        p = self.prob(patches)
        m = p * (p > thr)
        s = m.sum((1, 2))
        cx = (m.sum(1) * (torch.arange(self.C, device=p.device) + 0.5)).sum(1) / s.clamp(min=1e-6) * 16
        rows = (m.amax(2) > 0).float() * (torch.arange(self.R, device=p.device) + 1)
        return torch.stack([cx, rows.amax(1) * 16], 1), s > 0
