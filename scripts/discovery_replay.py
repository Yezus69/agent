"""Fit and replay a frozen visual memory on unassisted, verified practice footage."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from couch.brain.discovery import SituationMemory
from scripts.skill_replay import TRAIN_ARCHIVES


def verified_frames(batch):
    record = json.loads((batch / "verification.json").read_text())
    desc = json.loads((batch / "run.json").read_text())
    if not (record["verified"] and desc["blank"] and record["ticks"] == desc["ticks"]):
        raise ValueError("expected complete verified blank practice")
    for f in ("run.json", "actions.npz", "wire.npz"):
        if hashlib.sha256((batch / f).read_bytes()).hexdigest() != record["sha256"][f]:
            raise ValueError("practice manifest changed")
    rgb = np.load(batch / "rgb.npy", mmap_mode="r")
    if len(rgb) != record["starts"] or rgb.shape[1] * 10 != record["ticks"]:
        raise ValueError("expected one recorded image per second")
    if [hashlib.sha256(row).hexdigest() for row in rgb] != record["rgb_sha256"]:
        raise ValueError("recording changed")
    with np.load(batch / "actions.npz") as a:
        seeds = a["seeds"].tolist()
    if len(set(seeds)) != len(rgb) or len(seeds) != len(rgb):
        raise ValueError("invalid seed manifest")
    return rgb, seeds


PRIOR = "facebook/dinov3-vitb16-pretrain-lvd1689m"


@torch.inference_mode()
def encode(rgb, device):
    from transformers import AutoModel

    net = AutoModel.from_pretrained(PRIOR, dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]
    flat = rgb.reshape(-1, *rgb.shape[2:])
    parts = []
    for t in range(0, len(flat), 64):
        x = torch.tensor(flat[t : t + 64], device=device).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
        h = net(pixel_values=((x - mean) / std).to(net.dtype))
        parts.append(F.normalize(h.pooler_output.float(), dim=-1).cpu())
    return torch.cat(parts).reshape(*rgb.shape[:2], -1)


def fit(history, batch, out, device):
    from scripts.prepare_effects import PRACTICE

    rgb, seeds = verified_frames(batch)
    if set(seeds) != set(PRACTICE[:8]):
        raise ValueError("expected only the eight discovery starts")
    archive = []
    for name in TRAIN_ARCHIVES:
        frames, keys = verified_frames(history / name)
        cached = np.load(history / name / "dino_embs_cache.npy", mmap_mode="r")
        if keys[:8] != list(PRACTICE[:8]) or cached.shape[:2] != frames.shape[:2]:
            raise ValueError("misaligned training archive")
        archive.append(cached[:8].reshape(-1, cached.shape[-1]))
    bank = torch.from_numpy(np.concatenate(archive))
    models = list(SituationMemory.fit(encode(rgb, device), bank))
    with out.open("xb") as f:
        torch.save(dict(prior=PRIOR, memories=[m.state_dict() for m in models]), f)
    print(len(models), "candidate situations")


def score(model, batch, out, device):
    data = torch.load(model, map_location="cpu", weights_only=True)
    if data["prior"] != PRIOR:
        raise ValueError("incompatible feature extractor")
    rgb, seeds = verified_frames(batch)
    x = encode(rgb, device)
    scores = [SituationMemory(**m)(x).numpy() for m in data["memories"]]
    result = np.stack(scores) if scores else np.empty((0, *x.shape[:2]), dtype=np.float32)
    with out.open("xb") as f:
        np.savez(f, margins=result, seeds=seeds)
    print("frames closer to each candidate than to background by start", (result > 0).sum(-1).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--fit-history", type=Path)
    op.add_argument("--score-model", type=Path)
    p.add_argument("batch", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.fit_history:
        fit(a.fit_history, a.batch, a.out, a.device)
    else:
        score(a.score_model, a.batch, a.out, a.device)
