"""Training only. Distill categorical visual evidence, never a teacher's text or proposed actions."""

import re

import torch
from torch.nn import functional as F

from couch.brain.scene_reader import SceneReader, features


def annotations(text, count):
    rows = {}
    for line in text.splitlines():
        if line.strip().startswith("DEBRIEF"):
            break
        match = re.fullmatch(r"(\d+)\s+([PISU]{4})\s+([BVMANU])(?:\s+.*)?", line.strip())
        if match:
            key, modes, change = match.groups()
            if int(key) in rows:
                raise ValueError("duplicate review row")
            rows[int(key)] = modes + change
    if rows.keys() != set(range(count)):
        raise ValueError("incomplete annotation sequence")
    return [rows[i] for i in range(count)]


def agreement(answers, count):
    if len(answers) < 2:
        raise ValueError("need independent verified annotations")
    labels = []
    for rows in zip(*(annotations(answer, count) for answer in answers), strict=True):
        labels.append(
            [
                codes.find(values[0]) if len(set(values)) == 1 else -1
                for values, codes in zip(zip(*rows, strict=True), ["PIS"] * 4 + ["BVMAN"], strict=True)
            ]
        )
    return torch.tensor(labels)


def _fit(layer, x, y, shuffle):
    keep = y >= 0
    x, y = x[keep].double(), y[keep]
    if len(torch.unique(y)) < 2:
        raise ValueError("insufficient teacher agreement")
    if shuffle is not None:
        y = y[torch.randperm(len(y), generator=shuffle)]
    layer.double()
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    optimizer = torch.optim.LBFGS(layer.parameters(), line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        objective = F.cross_entropy(layer(x), y, reduction="sum") + layer.weight.square().sum() / 2
        objective.backward()
        return objective

    optimizer.step(loss)
    layer.float()


def distill(encoder, clips, labels, *, shuffle_seed=None):
    if labels.shape != (len(clips), 5):
        raise ValueError("need four contexts and one change per clip")
    if encoder.training:
        raise ValueError("distillation requires a frozen visual encoder in eval mode")
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        z, change = features(encoder, clips)
        student = SceneReader(encoder, z.shape[-1]).to(z.device)
    shuffle = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
    _fit(student.context, z.flatten(0, 1), labels[:, :4].flatten(), shuffle)
    _fit(student.change, change, labels[:, 4], shuffle)
    return student.eval()
