import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from couch.agent.one import NB, STICK


class VerbHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.register_buffer("ids", torch.empty(0, dtype=torch.long))
        self.register_buffer("basis", torch.empty(0, d + 1, 3))
        self.register_buffer("read", torch.empty(0, NB, 5))

    def _tables(self, ids, basis, read):
        ids, basis, read = [torch.as_tensor(v, device=self.ids.device).detach() for v in (ids, basis, read)]
        if (ids.ndim != 1 or ids.dtype != torch.long or (ids < 0).any() or len(ids.unique()) != len(ids)
                or basis.shape != (len(ids), *self.basis.shape[1:]) or read.shape != (len(ids), NB, 5)
                or not basis.is_floating_point() or not read.is_floating_point()
                or not basis.isfinite().all() or not read.isfinite().all()):
            raise ValueError("incompatible native verb ids, state projections or button effects")
        return ids, basis.to(self.basis), read.to(self.read)

    def restore(self, ids, basis, read):
        self.ids, self.basis, self.read = (v.clone() for v in self._tables(ids, basis, read))

    def install(self, ids, basis, read):
        ids = torch.as_tensor(ids, device=self.ids.device)
        basis = torch.as_tensor(basis, device=self.ids.device)
        if ids.ndim == 1 and basis.shape == self.basis.shape[1:]:
            basis = basis.expand(len(ids), -1, -1)
        ids, basis, read = self._tables(ids, basis, read)
        merged = torch.cat((self.ids, ids[~torch.isin(ids, self.ids)]))
        new_basis, new_read = basis.new_empty((len(merged), *basis.shape[1:])), read.new_empty((len(merged), NB, 5))
        new_basis[:len(self.ids)], new_read[:len(self.ids)] = self.basis, self.read
        if len(ids):
            slot = (merged[None] == ids[:, None]).long().argmax(1)
            new_basis[slot], new_read[slot] = basis, read
        self.ids, self.basis, self.read = merged, new_basis, new_read

    def scores(self, h, ordinary_pad, slots):
        if (h.shape[:-1] != slots.shape or h.shape[-1] != self.basis.shape[1]-1
                or ordinary_pad.shape != (*slots.shape, NB+1) or slots.dtype != torch.long):
            raise ValueError("native states, full pads and verb slots must share a batch shape")
        if not len(self.ids):
            return h.new_zeros((*slots.shape, NB), dtype=torch.float32)
        with torch.autocast(h.device.type, enabled=False):
            index = slots.clamp(0, len(self.ids)-1)
            basis, read = self.basis[index].float(), self.read[index].float()
            norm = F.normalize(h.float(), dim=-1, eps=1e-7)
            axes = ((norm.unsqueeze(-2) @ basis[..., :-1, :]).squeeze(-2) + basis[..., -1, :]).clamp(-3, 3)
            scores = read[..., 0] + (read[..., 1:4] * axes.unsqueeze(-2)).sum(-1)
            scores = scores + read[..., 4] * (1-2*ordinary_pad[..., 1:].float())
            return scores.masked_fill(((slots < 0) | (slots >= len(self.ids))).unsqueeze(-1), 0)


@torch.no_grad()
def fit_verbs(h, ordinary_pad, assigned_control, observed, body, randomized, *, shuffle_seed=None):
    h, pad, bit, y, body, verified = [torch.as_tensor(v, device="cpu").detach()
                                      for v in (h, ordinary_pad, assigned_control, observed, body, randomized)]
    integers = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
    if (h.ndim != 2 or h.shape[1] < 3 or pad.shape != (len(h), NB+1) or y.ndim != 2
            or len(y) != len(h) or not y.shape[1] or verified.dtype != torch.bool
            or any(a.shape != (len(h),) for a in (bit, body, verified))
            or pad.dtype not in integers or bit.dtype not in integers or body.dtype not in integers):
        raise ValueError("expected native states, full pads, assigned button, goal observations and randomized body receipts")
    h, pad, bit, y, body = [a[verified] for a in (h, pad, bit, y, body)]
    if (len(h) < 3 or not h.isfinite().all() or not y.isfinite().all() or ((bit < -1) | (bit >= NB)).any()
            or ((y < 0) | (y > 1)).any() or ((pad[:, 0] < 0) | (pad[:, 0] >= STICK)).any()
            or ((pad[:, 1:] != 0) & (pad[:, 1:] != 1)).any()):
        raise ValueError("invalid randomized control or visual outcome in verb fit")
    h = F.normalize(h.double(), dim=1, eps=1e-7)
    axes = torch.linalg.svd(h-h.mean(0), full_matrices=False).Vh[:3].T
    projected = h @ axes
    mean, scale = projected.mean(0), projected.std(0, correction=0).clamp_min(.01)
    basis = torch.cat((axes, -mean[None])) / scale
    c = F.pad(((projected-mean)/scale).clamp(-3, 3), (1, 0), value=1)
    buttons = pad[:, 1:].double()
    effects = c.new_zeros(len(h), NB, 5)
    rows = (bit >= 0).nonzero().flatten()
    chosen = bit[rows].long()
    effects[rows, chosen, :4] = c[rows]
    effects[rows, chosen, 4] = 1-2*buttons[rows, chosen]
    x = torch.cat((c, buttons-.5, effects.flatten(1)), 1)
    y = y.double()
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        for group in body.unique():
            ix = torch.where(body == group)[0].numpy()
            y[ix] = y[rng.permutation(ix)].clone()
    gram = x.T @ x
    gram.diagonal().add_(.2*gram.diagonal().mean().clamp_min(1))
    weights = torch.linalg.solve(gram, x.T @ y).T[:, 4+NB:].reshape(-1, NB, 5)
    if len(weights) > 1:
        weights = (weights - weights.mean(0)) * (len(weights)/(len(weights)-1))
    return basis.float(), weights.float()
