import numpy as np
import torch
import torch.nn.functional as F_
from torch import nn

from couch.learn.losses import masked_mean
from couch.student.blocks import Block
from couch.student.heads import symlog

F_DIM = 340


def f_inputs(c, tgt_feat0, tfeats0, hud_vals, hud_mask, hops_goal, new_recent, since_entry):
    hv = np.sign(hud_vals) * np.log1p(np.abs(hud_vals)) * hud_mask
    tail = np.stack(
        [np.where(hops_goal >= 0, hops_goal / 10, -1.0), new_recent, since_entry / 100, 0 * since_entry], -1
    )
    return np.concatenate([c, tgt_feat0, tfeats0, hv, tail], -1).astype(np.float32)


class Assessor(nn.Module):
    def __init__(self, f_dim=340, d=256, blocks=2, heads=4, window=8, gc_in=945):
        super().__init__()
        self.inp = nn.Linear(f_dim, d)
        self.temb = nn.Parameter(torch.zeros(window, d))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(blocks))
        self.gc = nn.Linear(gc_in, d)
        self.psi_mlp = nn.Sequential(nn.Linear(2 * d, 512), nn.SiLU(), nn.Linear(512, 1))
        self.kappa_mlp = nn.Sequential(nn.Linear(3 * d + 1, 512), nn.SiLU(), nn.Linear(512, 3))

    def window(self, f):
        x = self.inp(f.float())
        x = x + self.temb.to(x.dtype)
        for blk in self.blocks:
            x = blk(x)
        return x.mean(1)

    def psi_logit(self, f, goal_inputs):
        return self.psi_mlp(torch.cat([self.window(f), self.gc(goal_inputs.float())], -1)).squeeze(-1)

    def psi(self, f, goal_inputs):
        return torch.sigmoid(self.psi_logit(f, goal_inputs))

    def kappa(self, f_start, f_now, goal_inputs, dt):
        x = [self.window(f_start), self.window(f_now), self.gc(goal_inputs.float()), symlog(dt.float())[:, None]]
        return self.kappa_mlp(torch.cat(x, -1))


def endpoints(assessor, clips):
    f, g = clips["f"], clips["goal_inputs"]
    w = assessor.temb.shape[0]
    n = clips["valid"].sum(1).long()
    idx = (n[:, None] - w + torch.arange(w, device=f.device))[:, :, None].expand(-1, w, f.shape[2])
    return assessor.psi_logit(torch.cat([f[:, :w], f.gather(1, idx)]), torch.cat([g, g])).chunk(2)


def psi_loss(assessor, clips, weights):
    f, valid, g = clips["f"], clips["valid"].float(), clips["goal_inputs"]
    start, end = endpoints(assessor, clips)
    p_start, p_end = start.sigmoid(), end.sigmoid()
    diff = p_end - p_start
    train = 1 - clips.get("holdout", torch.zeros_like(start)).float()
    ew = clips["end_w"].float() * train
    target = clips["end_state"].float().clamp_min(0) / 3
    parts = {
        "end": (F_.binary_cross_entropy_with_logits(end, target, reduction="none") * ew).sum()
        / ((clips["end_w"] > 0).float() * train).sum().clamp_min(1)
    }
    a, b = clips["pair_idx"].unbind(1)
    preferred = clips["preferred"]
    target = torch.where(preferred == 2, 0.5, (preferred == 0).float())
    bt = F_.binary_cross_entropy_with_logits(p_end[a] - p_end[b], target, reduction="none")
    pair_mask = clips.get("pair_valid", torch.ones_like(preferred)).float()
    pair_mask *= 1 - clips.get("pair_holdout", torch.zeros_like(preferred)).float()
    parts["pair"] = masked_mean(bt, pair_mask)
    s = clips["within"].float()
    within = F_.binary_cross_entropy_with_logits(diff, (s.clamp(-1, 1) + 1) / 2, reduction="none")
    parts["within"] = masked_mean(within, (s >= -1).float() * train * clips.get("weight", torch.ones_like(s)))
    if "camera" in weights:
        parts["camera"] = diff.sum() * 0
    w = assessor.temb.shape[0]
    if weights["bootstrap"]:
        win = f.unfold(1, w, 1).permute(0, 1, 3, 2)[:, 1:].reshape(-1, w, f.shape[2])
        lg = assessor.psi_logit(win, g.repeat_interleave(f.shape[1] - w, 0)).view(f.shape[0], -1)
        bce = F_.binary_cross_entropy_with_logits(lg, clips["phi_target"][:, w:].float(), reduction="none")
        mask = clips["bootstrap_mask"][:, w:].float() * valid[:, w:] * train[:, None]
        parts["bootstrap"] = masked_mean(bce, mask)
    else:
        parts["bootstrap"] = diff.sum() * 0
    return sum(weights[k] * v for k, v in parts.items()), parts


def kappa_loss(assessor, pairs):
    logits = assessor.kappa(pairs["f_before"], pairs["f_after"], pairs["goal_inputs"], pairs["dt"])
    loss = F_.cross_entropy(logits, pairs["answer"].long(), reduction="none")
    return masked_mean(loss, 1 - pairs.get("holdout", torch.zeros_like(loss)).float())
