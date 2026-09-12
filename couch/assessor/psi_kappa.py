import torch
import torch.nn.functional as F_
from torch import nn

from couch.student.heads import symlog


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.w1, self.w2 = nn.Linear(d, 6 * d), nn.Linear(3 * d, d)
        for lin in (self.o, self.w2):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).transpose(1, 3).unbind(2)
        x = x + self.o(F_.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d))
        a, g = self.w1(self.n2(x)).chunk(2, -1)
        return x + self.w2(F_.silu(a) * g)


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
        x = self.inp(f.float()) + self.temb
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


def _mean(x, m):
    return (x * m).sum() / m.sum().clamp(min=1)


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
    parts = {"end": _mean(bce, clips["end_w"].float())}
    a, c = clips["pair_idx"].unbind(1)
    bt = -F_.logsigmoid((2 * clips["preferred"].float() - 1) * (p_end[a] - p_end[c]))
    parts["pair"] = bt.sum() / max(len(bt), 1)
    s = clips["within"].float()
    parts["within"] = _mean(-F_.logsigmoid(s * diff), (s != 0).float())
    parts["camera"] = _mean(-0.5 * (F_.logsigmoid(diff) + F_.logsigmoid(-diff)), clips["camera_only"].float())
    if weights["bootstrap"]:
        win = f.unfold(1, w, 1).permute(0, 1, 3, 2)[:, 1:].reshape(-1, w, f.shape[2])
        lg = assessor.psi_logit(win, g.repeat_interleave(t - w, 0)).view(b, t - w)
        bce = F_.binary_cross_entropy_with_logits(lg, clips["phi_target"][:, w:].float(), reduction="none")
        parts["bootstrap"] = _mean(bce, clips["bootstrap_mask"][:, w:].float() * valid[:, w:])
    else:
        parts["bootstrap"] = torch.zeros((), device=f.device)
    return sum(weights[k] * v for k, v in parts.items()), parts


def kappa_loss(assessor, pairs):
    logits = assessor.kappa(pairs["f_before"], pairs["f_after"], pairs["goal_inputs"], pairs["dt"])
    return F_.cross_entropy(logits, pairs["answer"].long())
