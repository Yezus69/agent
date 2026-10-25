import os
from pathlib import Path

import torch
import torch.nn as nn


def store(obj, path):
    with open(f"{path}.tmp", "wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(f"{path}.tmp", path)
    fd = os.open(Path(path).parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Tokens(nn.Module):
    def __init__(self, d=768, k=64, grid=(15, 20), need=100000, per=32):
        super().__init__()
        self.k, self.grid, self.need, self.per, self.got, self.kept = k, tuple(grid), need, per, [], None
        self.register_buffer("mean", torch.zeros(d))
        self.register_buffer("proj", torch.zeros(d, k))
        self.register_buffer("ready", torch.tensor(False))

    def offer(self, patches):
        x = patches.flatten(0, -2)
        self.got.append(x[torch.randperm(len(x), device=x.device)[:self.per * len(patches)]].float())
        if sum(map(len, self.got)) >= self.need:
            self.fit(torch.cat(self.got))
            self.got = []
        return bool(self.ready)

    def fit(self, x):
        self.mean.copy_(x.mean(0))
        x = x - self.mean
        val, vec = torch.linalg.eigh(x.T @ x / len(x))
        top = val.flip(0)[:self.k].clamp(min=1e-8)
        self.proj.copy_(vec.flip(1)[:, :self.k] / top.sqrt())
        self.ready.fill_(True)
        self.kept = float(top.sum() / val.sum())

    def encode(self, patches):
        y = (patches.float() - self.mean) @ self.proj
        return (y * 127 / 4).round().clamp(-127, 127).to(torch.int8).view(len(patches), *self.grid, self.k)

    def decode(self, q):
        return q.float() * (4 / 127)
