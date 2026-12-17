"""Fit the next-experiment rule and compare it on disjoint SM64 intervention groups."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from couch.adapter.base import CELLS
from couch.brain.inquiry import Inquiry, distances, normalize, reveal, sample, train


def load_groups(path, device):
    with np.load(path) as data:
        pads, y, names = data["pads"], data["y"], data["names"].tolist()
    if pads.ndim != 4 or pads.shape[:2] != y.shape or pads.shape[1] != 16 or min(pads.shape) < 1:
        raise ValueError("expected [group,16,steps,controls] pads and one score per attempt")
    if len(names) != len(y) or len(set(names)) != len(names) or not np.isfinite(y).all():
        raise ValueError("need distinct group names and finite outcomes")
    if pads.dtype != np.uint8 or (pads[..., 0] >= CELLS).any() or (pads[..., 1:] > 1).any():
        raise ValueError("expected stick cells and binary buttons")
    return names, distances(torch.as_tensor(pads, device=device)), torch.tensor(y, dtype=torch.float32, device=device)


@torch.no_grad()
def compare(net, d, scores, rng, splits):
    a, b, c, h, p, q = sample(d, scores, rng, splits, 2, 6)
    # Every possible third observation leads to a separate choice among the same eight final actions.
    picks = reveal(net, a, b, c, h, p).argmax(-1)
    active = net.probe(a, b, c, h).argmax(-1, keepdim=True)
    greedy = net.predict(a, h).argmax(-1, keepdim=True)
    swapped = h.flip(1)
    wrong = reveal(net, a, b, c, swapped, p).argmax(-1)
    reversed_probe = net.probe(a, b, c, swapped).argmax(-1, keepdim=True)
    blind_probe = net.probe(a, b, c, torch.zeros_like(h)).argmax(-1, keepdim=True)
    choices = {
        "two": net.predict(b, h).argmax(-1, keepdim=True),
        "active": picks.gather(1, active),
        "greedy": picks.gather(1, greedy),
        "diverse": picks.gather(1, a.amin(-1).argmax(-1, keepdim=True)),
        "exchanged": wrong.gather(1, reversed_probe),
        "uniform": picks,
    }
    result = {}
    for metric, y in [("raw", q), ("normalized", normalize(q))]:
        result[metric] = {name: float(y.gather(1, ids).mean()) for name, ids in choices.items()}
        result[metric].update(blind=float(y.mean()), best=float(y.max(1).values.mean()))
    result["different_probe"] = float((active != greedy).float().mean())
    result["different_final"] = float((choices["active"] != choices["greedy"]).float().mean())
    y = normalize(q)
    result["ablation"] = {
        "blind_experiment": float(y.gather(1, picks.gather(1, blind_probe)).mean()),
        "reverse_experiment": float(y.gather(1, picks.gather(1, reversed_probe)).mean()),
        "reverse_later": float(y.gather(1, wrong.gather(1, active)).mean()),
        "changed_blind": float((active != blind_probe).float().mean()),
        "changed_reverse": float((active != reversed_probe).float().mean()),
    }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--train", type=Path)
    source.add_argument("--weights", type=Path)
    p.add_argument("--hold", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=8931)
    p.add_argument("--splits", type=int, default=2048)
    args = p.parse_args()
    if args.splits <= 0:
        p.error("splits must be positive")
    torch.manual_seed(args.seed)
    net = Inquiry()
    args.out.mkdir(parents=True)
    if args.train:
        names, d, y = load_groups(args.train, args.device)
        train(net.to(args.device), d, y, torch.Generator(device=args.device).manual_seed(args.seed + 1))
        with (args.out / "selection.pt").open("xb") as f:
            torch.save(net.cpu().state_dict(), f)
    else:
        names = []
        net.load_state_dict(torch.load(args.weights, weights_only=True, map_location="cpu"))
    held, d, y = load_groups(args.hold, "cpu")
    if set(names) & set(held):
        p.error("overlapping training and comparison groups")
    rng = torch.Generator().manual_seed(args.seed + 2)
    rows = [compare(net, x[None], v[None], rng, args.splits) for x, v in zip(d, y, strict=True)]
    summary = {m: {k: np.mean([r[m][k] for r in rows]) for k in rows[0][m]} for m in ["raw", "normalized"]}
    ablation = {k: np.mean([r["ablation"][k] for r in rows]) for k in rows[0]["ablation"]}
    report = dict(summary=summary, ablation=ablation, groups=dict(zip(held, rows, strict=True)),
                  seed=args.seed, splits=args.splits)
    (args.out / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
