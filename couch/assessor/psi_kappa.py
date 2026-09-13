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
    def __init__(self, f_dim=340, d=256, blocks=2, heads=4, window=8, gc_in=936):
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


def psi_loss(assessor, clips, weights):
    f, valid, g = clips["f"], clips["valid"].float(), clips["goal_inputs"]
    b, t, _ = f.shape
    w = assessor.temb.shape[0]
    n = valid.sum(1).long()
    idx = (n[:, None] - w + torch.arange(w, device=f.device))[:, :, None].expand(b, w, f.shape[2])
    logit = assessor.psi_logit(torch.cat([f[:, :w], f.gather(1, idx)]), torch.cat([g, g]))
    p_start, p_end = torch.sigmoid(logit).chunk(2)
    diff = p_end - p_start
    bce = F_.binary_cross_entropy_with_logits(logit[b:], clips["end_state"].float() / 3, reduction="none")
    parts = {"end": masked_mean(bce, clips["end_w"].float())}
    a, c = clips["pair_idx"].unbind(1)
    bt = -F_.logsigmoid((2 * clips["preferred"].float() - 1) * (p_end[a] - p_end[c]))
    parts["pair"] = bt.sum() / max(len(bt), 1)
    s = clips["within"].float()
    parts["within"] = masked_mean(-F_.logsigmoid(s * diff), (s != 0).float())
    parts["camera"] = masked_mean(-0.5 * (F_.logsigmoid(diff) + F_.logsigmoid(-diff)), clips["camera_only"].float())
    if weights["bootstrap"]:
        win = f.unfold(1, w, 1).permute(0, 1, 3, 2)[:, 1:].reshape(-1, w, f.shape[2])
        lg = assessor.psi_logit(win, g.repeat_interleave(t - w, 0)).view(b, t - w)
        bce = F_.binary_cross_entropy_with_logits(lg, clips["phi_target"][:, w:].float(), reduction="none")
        parts["bootstrap"] = masked_mean(bce, clips["bootstrap_mask"][:, w:].float() * valid[:, w:])
    else:
        parts["bootstrap"] = torch.zeros((), device=f.device)
    return sum(weights[k] * v for k, v in parts.items()), parts


def kappa_loss(assessor, pairs):
    logits = assessor.kappa(pairs["f_before"], pairs["f_after"], pairs["goal_inputs"], pairs["dt"])
    return F_.cross_entropy(logits, pairs["answer"].long())
