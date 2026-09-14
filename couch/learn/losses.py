import torch
import torch.nn.functional as F_

from couch.student.heads import symlog, twohot_ce
from couch.student.rssm import probs


def kl_balanced(q_logits, p_logits, free_bits=1.0, unimix=0.01):
    lq, lp = probs(q_logits, unimix).log(), probs(p_logits, unimix).log()

    def kl(a, b):
        return (a.exp() * (a - b)).sum((-1, -2))

    return kl(lq.detach(), lp).clamp(min=free_bits).mean(), kl(lq, lp.detach()).clamp(min=free_bits).mean()


def pred_loss(F_hat, F, c_hat, c):
    f = ((F_hat.float() - F.float()) ** 2).sum(-1).mean(-1)
    return (f + ((c_hat.float() - c.float()) ** 2).sum(-1)).mean()


def open_loop_loss(F_hat_k, F_future, valid, decay=0.5):
    err = ((F_hat_k.float() - F_future.float()) ** 2).sum(-1).mean(-1)
    w = decay ** torch.arange(1, err.shape[1] + 1, device=err.device, dtype=err.dtype)
    return (err * w * valid).sum(1).mean()


def masked_mean(x, valid):
    return (x * valid).sum() / valid.sum().clamp(min=1)


def held_gain(d, horizon, gain, area_ratio):
    phi, inst, a = d["phi"], d["goal_instance_id"], d["a"]
    tf, tpl = d["tfeats"][:, :, 0], d["tgt_feat"][:, :, 0]
    tracked = d["tgt_mask"][:, :, 0].bool() & (tf[:, :, 3] == 0) & (tf[:, :, 2] > 0)
    valid = tracked & d["local_valid"].bool() & ~d["ambiguous"].bool()
    valid &= (d["flags"][:, :, 25:27] == 0).all(-1)
    valid &= inst > 0
    n = phi.shape[1] - horizon
    out = torch.zeros_like(valid)
    if n <= 0:
        return out
    good = (phi[:, horizon:] - phi[:, :n] > gain)
    good &= tf[:, horizon:, 2] >= area_ratio * tf[:, :n, 2]
    for k in range(horizon + 1):
        good &= valid[:, k : k + n] & (inst[:, k : k + n] == inst[:, :n])
        good &= (tpl[:, k : k + n] == tpl[:, :n]).all(-1)
        if k < horizon:
            good &= (a[:, k : k + n] == a[:, :n]).all(-1)
            good &= d["override_mask"][:, k : k + n].bool().any(-1)
    for k in range(horizon):
        out[:, k : k + n] |= good
    return out


def plan_loss(next_logits, dijkstra_next, dist_symlog, dijkstra_dist, valid):
    ce = F_.cross_entropy(next_logits.float(), dijkstra_next.clamp(min=0), reduction="none")
    return masked_mean(ce + (dist_symlog.float() - symlog(dijkstra_dist.float())) ** 2, valid)


def idm_loss(logits, a, valid):
    ce = sum(
        F_.cross_entropy(lg.float().flatten(0, -2), a[..., f].flatten(), reduction="none")
        for f, lg in enumerate(logits)
    )
    return masked_mean(ce.view(valid.shape), valid)


def hud_loss(hud_logits, vals, val_mask, is_bar):
    counter = twohot_ce(hud_logits[..., :-1], vals)
    bar = F_.binary_cross_entropy_with_logits(hud_logits[..., -1].float(), vals.float(), reduction="none")
    return masked_mean(torch.where(is_bar, bar, counter), val_mask)


def ground_loss(patch_logits, patch_target, visible_logit, visible, valid):
    ce = -(patch_target.float() * F_.log_softmax(patch_logits.float(), -1)).sum(-1) * visible
    bce = F_.binary_cross_entropy_with_logits(visible_logit.float(), visible.float(), reduction="none")
    return masked_mean(ce + bce, valid)


def cos_loss(pred, target, valid):
    return masked_mean(1 - F_.cosine_similarity(pred.float(), target.float(), -1), valid)


def contract_loss(type_logits, succ_logits, elem_logits, k_hat, type_, succ, elem, k, k_valid, valid):
    pairs = ((type_logits, type_), (succ_logits, succ), (elem_logits, elem))
    ce = sum(F_.cross_entropy(lg.float(), y, reduction="none") for lg, y in pairs)
    huber = F_.huber_loss(k_hat.float(), symlog(k.float()), reduction="none") * k_valid
    return masked_mean(ce + huber, valid)


def qh_loss(q1_logits, q2_logits, y_H):
    return (twohot_ce(q1_logits, y_H) + twohot_ce(q2_logits, y_H)).mean()


def succ_loss(p_succ, log_dur, outcome, tau):
    success = outcome == 0
    huber = F_.huber_loss(log_dur.float(), tau.float().clamp(min=1e-3).log(), reduction="none")
    return F_.cross_entropy(p_succ.float(), outcome) + masked_mean(huber, success)
