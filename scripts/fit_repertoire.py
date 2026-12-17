"""Fit a shared command decoder and visual response detector from recorded trials."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from couch.adapter.base import CELLS, STICK
from couch.adapter.sm64_senses import BUTTONS
from couch.brain.repertoire import Motor, Onset


def read_commands(root, row):
    if row is None:
        return None
    with np.load(root / row["path"] / "game.npz") as record:
        i, length = row["index"], row["length"]
        start = int(record["onset"][i])
        data = record["applied"][start : start + length, i]
        if start < 0 or not np.array_equal(data, record["plans"][i, :length]):
            raise ValueError(f"mismatched command history: {row}")
        return data


def fit_motor(root, bank, field, device):
    ticks = max(s["selected"]["length"] for s in bank.values())
    a = np.zeros((len(bank), ticks, 1 + len(BUTTONS)), np.int64)
    a[:, :, 0] = STICK["center"]
    for i, row in enumerate(bank.values()):
        cmd = read_commands(root, row[field])
        if cmd is not None:
            a[i, : len(cmd)] = cmd
    return compile_commands(a, device, field), ticks


def compile_commands(a, device, field):
    groups, ticks, controls = a.shape
    target = torch.as_tensor(a, device=device, dtype=torch.long)
    net = Motor(groups, ticks, controls - 1).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    g = torch.arange(groups, device=device)[:, None]
    t = torch.arange(ticks, device=device)
    for step in range(1000):
        logits = net(g, t)
        stick, buttons = logits[..., :CELLS], logits[..., CELLS:]
        loss = F.cross_entropy(stick.transpose(1, 2), target[..., 0])
        loss = loss + F.binary_cross_entropy_with_logits(buttons, target[..., 1:].float())
        if step % 20 == 0:
            wrong = (stick.argmax(-1) != target[..., 0]) | ((buttons > 0) != target[..., 1:]).any(-1)
            if not wrong.any():
                print(field, step, "entire command set reproduced")
                return net.cpu().state_dict()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    raise RuntimeError("incomplete command fit")


def fit_onset(root, batches, device):
    images, labels = [], []
    for folder in batches:
        with np.load(root / folder / "game.npz") as data:
            frames, plans = data["frames"], data["plans"]
            if not np.array_equal(frames[::2, 0], frames[1::2, 0]):
                raise ValueError("unmatched starting observations")
            for v, seq in zip(frames, plans, strict=True):
                active = (seq[:, 0] != STICK["center"]) | seq[:, 1:].any(1)
                if active.any():
                    first = int(active.argmax())
                    images.extend(zip(v[: first + 1], v[1 : first + 2], strict=True))
                    labels.extend([0] * first + [1])
    x = torch.as_tensor(np.array(images), device=device)
    y = torch.tensor(labels, device=device, dtype=torch.float32)
    net = Onset().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(250):
        pred = net(x[:, 0], x[:, 1])
        loss = F.binary_cross_entropy_with_logits(pred, y, pos_weight=(1 - y).sum() / y.sum())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    print("onset training", int(((pred > 0) == y).sum()), len(y))
    return net.cpu().state_dict()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    root = args.manifest.parent
    spec = json.loads(args.manifest.read_text())
    args.out.mkdir(parents=True)
    torch.manual_seed(732)
    data = torch.load(spec["parent"], map_location="cpu", weights_only=True)
    onset = fit_onset(root, spec["calibration"], args.device)
    for key in ["start", "selected"]:
        model, ticks = fit_motor(root, spec["bank"], key, args.device)
        data["repertoire"] = dict(
            starts=spec["starts"],
            goals=list(spec["bank"]),
            buttons=list(BUTTONS),
            ticks=ticks,
            onset=onset,
            motor=model,
        )
        torch.save(data, args.out / (key + ".pt"))


if __name__ == "__main__":
    main()
