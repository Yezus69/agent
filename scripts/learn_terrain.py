"""Learn corrections from batches of observed movement, adverse events and attempted interventions."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter1d
from sklearn.mixture import GaussianMixture

from couch.brain.terrain import classify, logit, risk_features, stall_features
from scripts.fit_interventions import fit_nuisance


def classifier(x, y):
    x = x.double()
    if not torch.isfinite(x).all() or not y.any() or y.all():
        raise ValueError("need finite observations of both outcomes")
    mean, std = x.mean(0), x.std(0).clamp_min(1e-3)
    z = ((x - mean) / std).clamp(-4, 4)
    w = torch.nn.Parameter(z.new_zeros(z.shape[-1]))
    bias = torch.nn.Parameter(y.double().mean().logit())
    optimizer = torch.optim.LBFGS([w, bias], max_iter=75, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z @ w + bias, y.double(), reduction="sum") + .5*w.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return dict(mean=mean.float(), std=std.float(), w=w.detach().float(), bias=bias.detach().float())


def risk_examples(body, obj, losses, memory):
    """The input at t ends at t. A loss at t+1 belongs to the first subsequent observation."""
    if body.shape[:2] != obj.shape[:2] or body.shape[:2] != losses.shape or not 0 < memory < len(body):
        raise ValueError("use aligned time-major histories longer than the forecast horizon")
    z = risk_features(body, obj[..., :6], obj[..., 6], obj[..., 7:10])
    t = torch.arange(len(z)-memory, device=z.device)[:, None]
    window = t + torch.arange(1, memory+1, device=z.device)
    x = z[(window-memory).clamp_min(0)].transpose(1, 2)
    state = torch.cat((x[..., -1, :], x.mean(-2), x[..., -1, :] - x[..., 0, :]), -1)
    return state.flatten(0, 1), losses[window].any(1).flatten()


def warn(batches, memory):
    """Set the actuation threshold on predictions made without each recording group."""
    if len(batches) < 2:
        raise ValueError("need independent groups")
    x, y = zip(*(risk_examples(*record, memory) for record in batches))
    predictions = []
    for i, data in enumerate(x):
        probe = classifier(torch.cat(x[:i]+x[i+1:]), torch.cat(y[:i]+y[i+1:]))
        predictions.append(logit(data, probe))
    scores, truth = torch.cat(predictions), torch.cat(y)
    ranks = scores.argsort(descending=True)
    tp = truth[ranks].float().cumsum(0)
    precision = tp / torch.arange(1, len(tp)+1, device=tp.device)
    recall = tp / tp[-1]
    f1 = 2*precision*recall / (precision+recall).clamp_min(1e-6)
    return classifier(torch.cat(x), truth) | dict(cut=float(scores[ranks[f1.argmax()]]), memory=memory)


def slowdown(batches, horizon):
    examples, progress = [], []
    for measurement, flow in batches:
        if measurement.shape[:2] != flow.shape[:2]:
            raise ValueError("motion and state must describe the same transitions")
        speed = uniform_filter1d(flow[..., :2].numpy(), horizon, axis=0)
        distance = np.linalg.norm(np.arcsinh(speed*horizon), axis=-1)
        progress.append(uniform_filter1d(distance, horizon, axis=0, mode="nearest").ravel())
        x = measurement
        features = stall_features(x[..., :6], x[..., 6], x[..., 7:9], x[..., 9:12], x[..., 12])
        examples.append(features.flatten(0, 1))
    samples = np.concatenate(progress)[:, None]
    mix = GaussianMixture(2, random_state=4).fit(samples)
    confidence = mix.predict_proba(samples)[:, mix.means_.argmin()]
    return classifier(torch.cat(examples), torch.from_numpy(confidence > .5))


def reinforce(parameters, travel, shuffle=None):
    """Consolidate the repeated high-return behavior and preserve a matched control."""
    if (len(parameters) != len(travel) or np.ndim(travel) != 1 or len(travel) < 2
            or not np.isfinite(parameters).all() or not np.isfinite(travel).all()):
        raise ValueError("need aligned, finite attempts")
    y = np.asarray(travel, dtype=float).reshape(-1, 1)
    candidates = [GaussianMixture(n, n_init=4, random_state=3961).fit(y) for n in range(1, min(4, len(np.unique(y))) + 1)]
    model = min(candidates, key=lambda m: m.bic(y))
    credit = model.predict_proba(y)[:, model.means_.argmax()]
    if len(model.means_) == 1 or credit.sum() < 2:
        raise ValueError("no repeated improvement identified")
    if shuffle is not None:
        credit = np.random.default_rng(shuffle).permutation(credit)
    return torch.as_tensor(np.average(parameters, axis=0, weights=credit), dtype=torch.float32)


def visual(x, y):
    tiles = x.unflatten(1, (13, -1))
    center = tiles.mean(0)
    std = (tiles-center).square().mean((0, 2)).sqrt().clamp_min(1e-5)[:, None]
    z = F.normalize(((tiles-center)/std).flatten(1), dim=1)
    weights, _, _ = fit_nuisance(z.double(), y.reshape(len(z), -1).double())
    return dict(center=center, std=std, weight=weights.float().squeeze(1))


def anticipate(groups, horizon, device):
    """Fit both imminent loss and relative time until a loss of visual support."""
    early, phase, episodes = [], [], []
    for batch in groups:
        examples, records = [], []
        for features, start, end in batch:
            if not 0 <= start < end < len(features):
                raise ValueError("invalid loss interval")
            if end-start < horizon*2 or end <= horizon*2:
                continue
            t = np.unique(np.r_[np.arange(0, end-3*horizon, horizon),
                               np.arange(max(0, end-3*horizon), min(end+horizon, len(features)))])
            delta = (end-t[:, None])/horizon - np.arange(3)
            phase.append((features[t], torch.from_numpy(np.exp(-2*delta**2))))
            if end+horizon >= len(features):
                continue
            t = np.unique(np.r_[np.linspace(0, end-2*horizon, horizon, dtype=int),
                               np.arange(end-2*horizon, end+horizon+1, max(1, horizon//4)),
                               end-horizon, end, end+horizon])
            examples.append((features[t], torch.from_numpy(np.exp(-2*((end-t)/horizon-1)**2))))
            records.append((features, end))
        early.append(examples)
        episodes.append(records)

    def learn(rows):
        x, y = zip(*rows)
        return visual(torch.cat(x).float().to(device), torch.cat(y).to(device))

    if len(early) < 2 or not all(early):
        raise ValueError("need multiple groups with complete losses")
    cuts = []
    for i, rows in enumerate(episodes):
        state = learn(sum(early[:i]+early[i+1:], []))
        for features, end in rows:
            y = classify(features[:end].float().to(device), state)
            cuts.append([float(y[end-horizon]), float(y[:end-2*horizon].max())])
    loss = learn(sum(early, []))
    loss["cut"] = float(np.median(np.mean(cuts, axis=1)))
    return loss, learn(phase)


def update(data, samples, device, shuffle=None):
    nav = data["navigation"].copy()
    horizon = data["motion"]["memory"] * 2
    if "impacts" in samples:
        nav["risk"] = warn(samples["impacts"], horizon//2)
    if "flow" in samples:
        nav["reject"] = slowdown(samples["flow"], horizon)
    if "travel" in samples:
        weights, progress = samples["travel"]
        nav["steering"] = reinforce(weights.numpy(), progress.numpy(), shuffle)
    if "losses" in samples:
        nav["loss"], nav["phase"] = anticipate(samples["losses"], horizon, device)
    if "offers" in samples:
        bounds, utility = samples["offers"]
        if bounds.ndim != 1 or bounds.shape != utility.shape or not torch.isfinite(bounds).all():
            raise ValueError("each threshold needs a measured utility")
        if not torch.isfinite(utility).all() or (utility > 0).sum() < 2 or (utility < 0).any():
            raise ValueError("insufficient observed improvements")
        nav["phase_cut"] = float(bounds @ utility / utility.sum())
    return data | {"navigation": nav}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("start", "samples", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--shuffle", type=int, help="permute the steering credit across the same attempts")
    args = cli.parse_args()
    torch.set_num_threads(1)
    checkpoint, examples = [torch.load(f, map_location="cpu", weights_only=True) for f in (args.start, args.samples)]
    result = update(checkpoint, examples, args.device, args.shuffle)
    with args.out.open("xb") as out:
        torch.save(result, out)
