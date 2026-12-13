"""Predict consequences on randomized held commands and motion on every other transition."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.base import STICK
from couch.brain.action_effects import ActionEffects, displacement, outcomes
from couch.brain.cawl_schema import draw, read_transitions, validate


def contexts(index, data, t, b, history):
    prior = np.maximum.accumulate(np.where(data["first"], np.arange(len(index))[:, None], 0), 0)
    earliest = prior[t, b]
    slots = t[:, None] + np.arange(1-history, 1)
    rows = np.maximum(slots, earliest[:, None])
    observations = index[rows, b[:, None]]
    past = data["pad"][rows[:, :-1], b[:, None]]
    missing = slots[:, :-1] < earliest[:, None]
    past[missing] = 0
    past[:, :, 0][missing] = STICK["center"]
    return observations, past


def rows(index, data, history, randomized):
    if randomized:
        t, b, h = (data[k] for k in ("tick", "body", "hold"))
        last = t + h
        reset = data["first"].cumsum(0)
        ok = (last < len(index)) & (reset[last.clip(max=len(index)-1), b] == reset[t, b])
        table = {k: data[k][ok] for k in ("candidates", "action", "mu", "hold", "tick", "body")}
        t, b, last = t[ok], b[ok], last[ok]
        table["row"] = np.flatnonzero(ok)
    else:
        t, b = np.where(~data["first"][1:])
        last = t + 1
        table = {"executed": data["pad"][t, b]}
    ids, past = contexts(index, data, t, b, history)
    return table | {"ids": ids, "past": past, "future": index[last, b]}


class Experience:
    def __init__(self, paths, device, history):
        self.device = torch.device(device)
        self.paths = paths
        decisions, steps = [], []
        layout, extent = [], 0
        identities = set()
        for source, p in enumerate(paths):
            data = read_transitions(p)
            validate(data)
            with np.load(p / "vision.npz") as features:
                identities.add((str(features["basis"]), tuple(json.loads((p/"config.json").read_text())["buttons"])))
                index = features["index"] + extent
                assert index.shape == data["first"].shape
                cls = features["cls"]
            grid = np.load(p / "patches.npy", mmap_mode="c")
            assert len(grid) == len(cls)
            layout.append((grid, cls))
            extent += len(grid)
            dec = rows(index, data, history, True)
            dec["source"] = np.full(len(dec["row"]), source)
            decisions.append(dec)
            steps.append(rows(index, data, history, False))
        if len(identities) != 1:
            raise ValueError("mixed visual bases or controllers")
        self.basis, self.buttons = identities.pop()
        self.grid = torch.empty((extent, *grid.shape[1:]), device=self.device, dtype=torch.float16)
        self.full = torch.empty((extent, cls.shape[1]), device=self.device, dtype=torch.float16)
        labels = []
        i = 0
        for grid, cls in layout:
            sl = slice(i, i+len(grid))
            self.grid[sl].copy_(torch.from_numpy(grid))
            self.full[sl].copy_(torch.from_numpy(cls))
            for x, y in zip(self.grid[sl].split(512), self.full[sl].split(512), strict=True):
                labels.append(outcomes(x, y))
            i += len(grid)
        self.outcome = torch.cat(labels)
        self.decisions = self.tensorize(decisions)
        self.steps = self.tensorize(steps)
        self.shape = dict(channels=grid.shape[1], global_dim=cls.shape[1], pad_size=len(self.buttons)+1,
                          output_dim=self.outcome.shape[-1], history=history)
        print("observations", extent, "transitions", len(self.steps["ids"]), "decisions", len(self.decisions["ids"]),
              flush=True)

    def tensorize(self, parts):
        arrays = {k: np.concatenate([a[k] for a in parts]) for k in parts[0]}
        return {k: torch.as_tensor(v, device=self.device) for k, v in arrays.items()}

    def state(self, net, table, ix):
        ids = table["ids"][ix].long()
        return net.state(self.grid[ids], self.full[ids], table["past"][ix])

    def target(self, table, ix):
        return displacement(self.outcome[table["ids"][ix, -1].long()], self.outcome[table["future"][ix].long()])


def train_epoch(net, data, opt, batch, step_rng):
    net.train()
    d, u = data.decisions, data.steps
    n = len(d["ids"])
    order = torch.randperm(len(u["ids"]), device=data.device, generator=step_rng)
    groups = min(n, (len(order)+batch-1)//batch)
    trials = torch.randperm(n, device=data.device, generator=step_rng).tensor_split(groups)
    totals = torch.zeros(4, device=data.device)
    for ix, di in zip(order.tensor_split(groups), trials, strict=True):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = data.state(net, u, ix)
            motion = net.immediate(state, u["executed"][ix])
            probe = data.state(net, d, di)
            value, gain, blind = net.forecast(probe, *(d[k][di] for k in ("candidates", "hold", "mu", "action")))
        target = data.target(d, di)
        residual = target - value.detach()
        terms = torch.stack((F.mse_loss(motion, data.target(u, ix)), F.mse_loss(value, target),
                             F.mse_loss(gain, residual), F.mse_loss(blind, residual)))
        terms.sum().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        totals += terms.detach()
    return (totals / groups).tolist()


@torch.inference_mode()
def evaluate(net, data, batch, seed):
    net.eval()
    d = data.decisions
    predictions = []
    replacement = draw(d["mu"].cpu().numpy(), np.random.default_rng(seed))
    redrawn = torch.as_tensor(replacement, device=data.device)
    for i in range(0, len(redrawn), batch):
        ix = slice(i, i+batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = data.state(net, d, ix)
            spec = [d[k][ix] for k in ("candidates", "hold", "mu")]
            v, a, blind = net.forecast(state, *spec, d["action"][ix])
            _, shuffled, _ = net.forecast(state, *spec, redrawn[ix])
        delta = data.target(d, ix) - v
        predictions.append(torch.stack([e.square().mean(-1) for e in (delta, delta-a, delta-blind, delta-shuffled)], 1))
    losses = torch.cat(predictions).cpu().numpy()
    return losses, dict(zip(("situation", "action", "blind", "redraw"), losses.mean(0).tolist(), strict=True))


def train(args):
    torch.cuda.set_device(args.device)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True)
    cfg = {k: str(v) for k, v in vars(args).items()}
    (args.out/"settings.json").write_text(json.dumps(cfg, indent=2) + "\n")
    data = Experience(args.training, args.device, args.history)
    val = Experience(args.validation, args.device, args.history)
    if (val.basis, val.buttons) != (data.basis, data.buttons):
        raise ValueError("incompatible validation data")
    net = ActionEffects(**data.shape).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, fused=True)
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    results = []
    for epoch in range(args.epochs+1):
        losses = train_epoch(net, data, opt, args.batch, rng) if epoch else []
        quality, review = evaluate(net, val, args.batch, args.seed)
        print("epoch", epoch, losses, review, flush=True)
        results.append(dict(epoch=epoch, train=losses, validation=review))
        (args.out/"metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    d = val.decisions
    np.savez_compressed(args.out/"validation.npz", loss=quality, **{
        k: d[k].cpu().numpy() for k in ("source", "body", "tick", "hold", "action")})
    torch.save(dict(shape=data.shape, weights=net.state_dict(), basis=data.basis, buttons=data.buttons),
               args.out/"model.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", nargs="+", type=Path, required=True)
    p.add_argument("--validation", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--history", type=int, default=4)
    p.add_argument("--batch", type=int, default=192)
    train(p.parse_args())
