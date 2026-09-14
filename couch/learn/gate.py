import numpy as np
import torch
import torch.nn.functional as F_

from couch.learn import rewards
from couch.student.heads import twohot, twohot_ce
from couch.student.model import PERCEPTION


def posterior(trainer, win, steps=None):
    st, bi = trainer.student, trainer.lc["burnin"]
    d = {k: torch.as_tensor(win[k], device=trainer.device) for k in PERCEPTION + ("a", "ambiguous", "hz0")}
    x = {k: d[k] for k in PERCEPTION}
    h = st.wm_core({k: v[:, :bi] for k, v in x.items()}, d["a"][:, :bi], d["hz0"][:, : st.d_h].float())[-1]
    sl = slice(bi, None if steps is None else bi + steps)
    return st.wm_core({k: v[:, sl] for k, v in x.items()}, d["a"][:, sl], h)[0], d


@torch.no_grad()
def holdout(trainer, n_windows=8):
    st, lc, T, bi = trainer.student, trainer.lc, trainer.lc["T"], trainer.lc["burnin"]
    win = trainer.replay.sample_windows(n_windows, T + lc["T_extra"], bi, trainer.rng, **trainer.sw, holdout=True)
    lab = trainer.providers["labels"](win, trainer.version)
    with torch.autocast("cuda", torch.bfloat16, enabled=trainer.device.type == "cuda"):
        hz, d = posterior(trainer, win)
        loc = st.loc(st.aux(hz[:, :T])).float()
        logits = st.idm(d["F"][:, bi:-1], d["F"][:, bi + 1 :])
    a, ok = d["a"][:, bi : bi + T].long(), d["ambiguous"][:, bi + 1 : bi + T + 1] == 0
    nz = ok[..., None] & (a != torch.tensor(st.neutral, device=a.device))
    acc = torch.stack(
        [((lg.argmax(-1) == a[..., f]) & nz[..., f]).sum() / nz[..., f].sum() for f, lg in enumerate(logits)]
    )
    tgt, valid = (torch.as_tensor(lab[k][:, :T], device=trainer.device) for k in ("loc_target", "loc_valid"))
    cos = F_.cosine_similarity(loc, tgt.float(), -1)
    return acc.float().cpu().numpy(), cos[valid.bool()].mean().item()


def targets(win, lab, cfg):
    lc, rw = cfg["learn"], cfg["rewards"]
    bi, H, gamma = lc["burnin"], lc["H_max"], rw["gamma_L"]
    seg, kind = zip(
        *[
            rewards.segments(inst, *(lab[k][b] for k in ("completion", "life_lost", "reset")))
            for b, inst in enumerate(win["goal_instance_id"][:, bi:])
        ],
        strict=True,
    )
    seg, kind = np.stack(seg), np.stack(kind)
    sl = slice(1, H + 1)
    nxt = lab["phi_next"][:, sl] if "phi_next" in lab else lab["phi"][:, 2 : H + 2]
    phi = gamma * nxt * (kind[:, sl] == 0) - lab["phi"][:, sl]
    comp, root, life = (lab[k][:, sl] for k in ("completion", "r_root", "life_lost"))
    r = rewards.compose(comp, phi, root, life, 0.0, rw["root_in_local"], rw["death"])
    valid = (win["ambiguous"][:, bi + 1 : bi + H + 1] == 0) & (seg[:, sl] == seg[:, :1])
    valid = np.logical_and.accumulate(valid, axis=1) & (lab["mask"][:, :1] == 0)
    return valid, comp, r


def ratio(a, b):
    return float(a / b) if b > 0 and np.isfinite(a) and np.isfinite(b) else None


def summarize(errors, valid, goal_loss, reward_loss, goal, reward, cfg):
    counts = valid.sum(0)
    means = [
        np.divide(np.where(valid, e, 0).sum(0), counts, out=np.full(len(counts), np.nan), where=counts > 0)
        for e in errors
    ]
    real, copy, shuffled = means
    H = max(np.flatnonzero(real < cfg["copy_ratio"] * copy) + 1, default=0)
    sensitivity = ratio(real[cfg["min_H"] - 1], shuffled[cfg["min_H"] - 1])
    mask = valid.copy()
    mask[:, max(H, cfg["min_H"]) :] = False
    goal, reward = goal[mask], reward[mask]
    p, marginal = goal.mean() if len(goal) else 0.0, reward.mean(0) if len(reward) else np.zeros(reward.shape[-1])
    gb = -sum(x * np.log(x) for x in (p, 1 - p) if x > 0)
    rb = -(marginal * np.log(np.maximum(marginal, 1e-30))).sum()
    gl, rl = (x[mask].mean() if mask.any() else np.nan for x in (goal_loss, reward_loss))
    gm, rm = ratio(gl, gb), ratio(rl, rb)
    passed = (
        H >= cfg["min_H"]
        and sensitivity is not None
        and sensitivity < cfg["action_sensitivity_max"]
        and all(x is not None and x <= 1 - cfg["event_logloss_margin"] for x in (gm, rm))
    )
    out = dict(H_eff=int(H), w_im=min(1.0, H / cfg["min_H"]) if passed else 0.0, action_sensitivity=sensitivity)
    out.update(imagination_samples=counts.tolist(), imagination_event_samples=int(mask.sum()))
    for key, value in zip(
        ("imagination_open_mse", "imagination_copy_mse", "imagination_shuffled_mse"), means, strict=True
    ):
        out[key] = [float(x) if np.isfinite(x) else None for x in value]
    out.update(goal_logloss=float(gl) if np.isfinite(gl) else None, goal_base_logloss=float(gb))
    out.update(reward_logloss=float(rl) if np.isfinite(rl) else None, reward_base_logloss=float(rb))
    out.update(goal_logloss_margin=None if gm is None else 1 - gm, reward_logloss_margin=None if rm is None else 1 - rm)
    return out


@torch.no_grad()
def measure(trainer):
    st, lc, device = trainer.student, trainer.lc, trainer.device
    cfg, bi, H = lc["imagination"], lc["burnin"], lc["H_max"]
    rng = np.random.default_rng(trainer.step)
    n = cfg["holdout_windows"]
    win = trainer.replay.sample_windows(n, max(lc["T"], H + 1) + lc["T_extra"], bi, rng, **trainer.sw, holdout=True)
    lab = trainer.providers["labels"](win, trainer.version)
    valid, goal, reward = targets(win, lab, trainer.cfg)
    groups = np.unique(win["start"], return_inverse=True)[1]
    order = np.argsort(rng.permutation(groups.max() + 1)[groups], kind="stable")
    donors = np.empty(n, np.int64)
    donors[order] = np.roll(order, n // 2)
    distinct = win["start"][donors] != win["start"]
    errors, gl, rl, rt = np.zeros((3, n, H)), np.zeros((n, H)), np.zeros((n, H)), []
    generators = [torch.Generator(device=device).manual_seed(trainer.step) for _ in range(2)]
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
        for i in range(0, n, 8):
            sl = slice(i, i + 8)
            hz, d = posterior(trainer, {k: v[sl] for k, v in win.items()}, 1)
            h, z = hz[:, 0, : st.d_h], hz[:, 0, st.d_h :]
            hs, zs = h, z
            g = trainer.replay.goal_inputs(win["goal_instance_id"][sl, bi])
            gctx = st.goal(torch.as_tensor(g, device=device).float())
            a = torch.as_tensor(win["a"][donors[sl], bi : bi + H], device=device).long()
            target = torch.as_tensor(reward[sl], device=device).float()
            done = torch.as_tensor(goal[sl], device=device).float()
            for k in range(H):
                h = st.rssm.gru(h, z, st.rssm.action_emb(d["a"][:, bi + k].long()))
                hs = st.rssm.gru(hs, zs, st.rssm.action_emb(a[:, k]))
                z = st.rssm.sample(st.rssm.prior(h), generators[0])
                zs = st.rssm.sample(st.rssm.prior(hs), generators[1])
                A, As = (st.aux(torch.cat(x, -1)) for x in ((h, z), (hs, zs)))
                f, fs = st.decoder(A)[0].float(), st.decoder(As)[0].float()
                truth, origin = d["F"][:, bi + k + 1].float(), d["F"][:, bi].float()
                errors[:, sl, k] = torch.stack([(x - truth).square().flatten(1).mean(1) for x in (f, origin, fs)]).cpu()
                ag = torch.cat([A, gctx], -1)
                logits = st.r_l(ag)
                gl[sl, k] = F_.binary_cross_entropy_with_logits(
                    st.d_goal(ag)[..., 0].float(), done[:, k], reduction="none"
                ).cpu()
                rl[sl, k] = twohot_ce(logits, target[:, k]).cpu()
            rt.append(twohot(target, logits.shape[-1]).cpu().numpy())
    if not distinct.all():
        errors[2] = np.nan
    return summarize(errors, valid, gl, rl, goal, np.concatenate(rt), cfg)
