"""Fit execution-delay compensation using paired observations from the same play."""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut

from couch.brain.response import response_features


def identify(folder):
    moves, changes, labels = [], [], []
    for record in sorted(folder.glob("*/sensed.npz")):
        with np.load(record) as batch:
            moves.append(batch["pad"][1, :, 0])
            delta = np.diff(batch["images"][1:].astype("f"), axis=0)
            changes.append(np.abs(delta).mean((2, 3, 4)).T)
            labels.append(batch["condition"])
    cells, diffs, y = np.concatenate(moves), np.vstack(changes), np.concatenate(labels)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("need both immediate and delayed practice")
    candidates = []
    for span in range(1, diffs.shape[1]+1):
        x = response_features(diffs[:, :span], cells)

        def fit(ids):
            mu, scale = x[ids].mean(0), x[ids].std(0).clip(1e-6)
            clf = LogisticRegression(max_iter=500).fit((x[ids]-mu)/scale, y[ids])
            w = clf.coef_[0]/scale
            return w, float(clf.intercept_[0]-mu@w)

        prediction = np.zeros(len(y))
        for train, test in LeaveOneGroupOut().split(x, y, cells):
            w, bias = fit(train)
            prediction[test] = x[test]@w + bias
        w, bias = fit(np.arange(len(y)))
        errors = int(((2.*y-1)*prediction <= 0).sum())
        print(f"{span} observations, {errors}/{len(y)} held-out direction errors")
        candidates.append((errors, span, dict(weight=torch.tensor(w), bias=bias, span=span)))
    return min(candidates, key=lambda item: item[:2])[2]


def project(initial, features, labels, margin, epochs=96, seed=8351):
    """Minimum norm pairwise updates on violated multiclass margins."""
    base, x = initial.numpy().astype("d"), features.numpy().astype("d")
    w, y, gap = base.copy(), labels.numpy(), margin.numpy()
    norm = np.square(x).sum(1)
    rng = np.random.default_rng(seed)
    best = (len(x), float("inf"))
    kept = base
    for _ in range(epochs):
        scores = x @ w.T
        index = np.arange(len(x)), y
        own = scores[index]
        scores[index] = -np.inf
        violations = np.flatnonzero(own-scores.max(1) < gap)
        if not len(violations):
            kept = w
            break
        for i in rng.permutation(violations):
            logits = w @ x[i]
            k = y[i]
            value, logits[k] = logits[k], -np.inf
            j = logits.argmax()
            if value-logits[j] < gap[i]:
                delta = x[i]*((gap[i]-value+logits[j])/(2*norm[i]))
                w[k] += delta
                w[j] -= delta
        errors = int(((x @ w.T).argmax(1) != y).sum())
        candidate = errors, np.linalg.norm(w-base)
        if candidate < best:
            kept, best = w.copy(), candidate
        if errors == 0:
            break
    return torch.tensor(kept, dtype=initial.dtype)


def adapt(weights, views):
    head = torch.cat([weights["cmd_out.weight"], weights["cmd_out.bias"][:, None]], 1)
    valid = views["success"].bool()
    if not valid.any():
        raise ValueError("need at least one successful traversal")
    bias = torch.ones_like(views["full"][:, :1])
    now, early = (torch.cat([views[key], bias], 1) for key in ("full", "earlier"))
    logits = now @ head.T
    targets = logits.argmax(1)
    top = logits.topk(2).values
    gap = top[:, 0]-top[:, 1]
    margin = torch.minimum(gap, gap.median())*.5
    aligned = torch.cat([now[valid], early[valid]])
    new = project(head, aligned, targets[valid].repeat(2), margin[valid].repeat(2))
    return dict(weight=new[:, :-1].contiguous(), bias=new[:, -1].contiguous())


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    for opt in ("start", "views", "probes", "out"):
        parse.add_argument("--"+opt, type=Path, required=True)
    args = parse.parse_args()
    torch.set_num_threads(1)
    start = torch.load(args.start, map_location="cpu", weights_only=True)
    nominal, _ = torch.load(args.views, map_location="cpu", weights_only=True)
    readout = adapt(start["g5_spatial"]["weights"], nominal)
    readout["observer"] = identify(args.probes)
    start["sensorimotor"] = readout
    with args.out.open("xb") as output:
        torch.save(start, output)


if __name__ == "__main__":
    main()
