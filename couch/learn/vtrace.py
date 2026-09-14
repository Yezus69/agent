import torch

from couch.learn.losses import masked_mean
from couch.student.heads import twohot_ce


def vtrace(r, v, v_boot, log_ratio, cont, disc, seg_end, valid, lam):
    r, v, v_boot, cont, disc = (x.float() for x in (r, v, v_boot, cont, disc))
    rho = log_ratio.float().exp().clamp(max=1.0)
    end = seg_end | (valid & ~torch.cat([valid[:, 1:], torch.zeros_like(valid[:, :1])], 1))
    g = disc * cont
    v_next = torch.where(end, v_boot, torch.cat([v[:, 1:], v_boot[:, -1:]], 1))
    delta = rho * (r + g * v_next - v)
    acc = torch.zeros_like(v[:, 0])
    out = []
    for t in reversed(range(r.shape[1])):
        acc = delta[:, t] + (~end[:, t]) * g[:, t] * lam * rho[:, t] * acc
        out.append(acc)
    targets = v + torch.stack(out[::-1], 1)
    tgt_next = torch.where(end, v_boot, torch.cat([targets[:, 1:], v_boot[:, -1:]], 1))
    adv = rho * (r + g * tgt_next - v)
    return targets * valid, adv * valid


def critic_loss(v1_logits, v2_logits, targets, v1_ema, v2_ema, valid, weight=1.0):
    ce = (
        twohot_ce(v1_logits, targets)
        + twohot_ce(v1_logits, v1_ema)
        + twohot_ce(v2_logits, targets)
        + twohot_ce(v2_logits, v2_ema)
    )
    return masked_mean(ce * weight, valid)


def actor_loss(logprob, entropy, adv, scale, valid, eta=3e-4):
    w = (adv / scale).detach()
    return -masked_mean(w * logprob.sum(-1) + eta * entropy, valid)
