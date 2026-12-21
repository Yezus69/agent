"""Fit a portable visual effect model from verified randomized blank starts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from couch.adapter.base import CELLS, STICK
from couch.adapter.sm64_senses import ACTION_MASK
from couch.brain.consequences import Observer, learn_effects
from couch.brain.motor_probe import Probe, motor_basis
from scripts.verify_practice import verify

SPAN = 4
BASIS = motor_basis(CELLS, STICK["center"], ACTION_MASK)


def load_probe(path, seed):
    report = verify(path)
    if not json.loads((path / "run.json").read_text()).get("blank") or not report["inputs_sha256"]:
        raise ValueError("blank-start observation traces required")
    n, t = report["starts"], report["ticks"]
    # Reject an imported, scripted or assisted history even if its wire matches.
    random_actor = Probe(BASIS, seed, SPAN)
    random_actor.reset(n)
    with np.load(path / "actions.npz") as z:
        pads = z["plans"]
    expected = np.stack([random_actor.act(range(n)) for _ in range(t)], axis=1)
    if not np.array_equal(pads, expected):
        raise ValueError("actions differ from the randomized probe")
    lookup = {a.tobytes(): i for i, a in enumerate(BASIS[0])}
    idx = np.array([[lookup[a.tobytes()] for a in row[::SPAN]] for row in pads])
    frames = np.load(path / "inputs.npy", mmap_mode="r")[:, ::SPAN]
    scores = np.load(path / "labels.npy")
    if frames.shape[:2] != scores.shape[:2] or not np.isfinite(scores).all():
        raise ValueError("unaligned labels")
    return frames, scores.argmax(-1), idx


def fit(root, device):
    goals = json.loads((root / "goals.json").read_text())
    samples = [load_probe(root / f"probe{i}", 12000 + i) for i in range(3)]
    frames, labels, acts = [np.concatenate(group) for group in zip(*samples, strict=True)]
    effects = learn_effects(labels, acts, len(goals), len(BASIS[0]))
    torch.manual_seed(721)
    net = Observer(len(goals)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    x = torch.as_tensor(frames.reshape(-1, 60, 80, 3), device=device)
    y = torch.as_tensor(labels.ravel(), device=device)
    for epoch in range(8):
        hits = 0
        for idx in torch.randperm(len(y), device=device).split(256):
            logits = net(x[idx])
            loss = F.cross_entropy(logits, y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            hits += (logits.detach().argmax(-1) == y[idx]).sum()
        print(epoch, hits.item() / len(y), flush=True)
    with (root / "brain.pt").open("xb") as f:
        torch.save(dict(observer=net.cpu().state_dict(), effects=torch.from_numpy(effects), goals=goals, span=SPAN), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cuda:2")
    args = p.parse_args()
    fit(args.root, args.device)
