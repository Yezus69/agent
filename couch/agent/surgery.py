import numpy as np
import torch

from couch.agent.squirrel import BUTTONS7, STICK, kl, onehot, policy, tokens


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    x = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return round(float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), 4)


def dead(x):
    x = x.reshape(-1, x.shape[-1]).float()
    return round(float((x.std(0) < 1e-3).float().mean()), 4)


def states(ag, x, a, f):
    with ag.amp():
        return ag.observe_seq(torch.as_tensor(x, device=ag.dev), onehot(torch.as_tensor(a, device=ag.dev)), torch.as_tensor(f, device=ag.dev))


@torch.no_grad()
def surgery(ag, stores, rng, B=16, T=64, Tc=200, horizons=(1, 5, 10, 20, 30)):
    out, acts = {}, {}
    hooks = [m[5].register_forward_hook(lambda mod, i, o, k=k: acts.__setitem__(k, o.detach())) for k, m in (("rew", ag.rew), ("critic", ag.critic), ("actor", ag.actor))]
    try:
        x, a, r, f = stores.sample(rng, B, T, held=True, focus=0.0)
        h, z, post, prior = states(ag, x, a, f)
        feat = torch.cat([h, z], -1)
        with ag.amp():
            e = ag.enc(torch.as_tensor(x, device=ag.dev))
            v = ag.twohot.mean(ag.critic(feat))
            ag.rew(feat)
            logits = ag.actor(feat)
        used = (post.mean((0, 1)) > 0.01).sum(-1).float()
        out["units"] = {"embed_dead": dead(e), "h_saturated": round(float(((h.abs() > 0.99).float().mean((0, 1)) > 0.95).float().mean()), 4),
                        "z_classes_used_mean": round(float(used.mean()), 2), "z_classes_used_min": int(used.min()), "post_entropy": round(float(-(post * post.log()).sum(-1).mean()), 3),
                        "kl_post_prior": round(float(kl(post, prior).mean()), 4), **{f"{k}_hidden_dead": dead(v_) for k, v_ in acts.items()}}
        hh, zz = h[:, :-1].flatten(0, 1), z[:, :-1].flatten(0, 1)
        real = onehot(torch.as_tensor(a[:, 1:].reshape(-1, a.shape[-1]), device=ag.dev))
        other = real[torch.randperm(len(real), device=ag.dev)]
        with ag.amp():
            p, q = ag.rssm.prior(ag.rssm.step(hh, zz, real)), ag.rssm.prior(ag.rssm.step(hh, zz, other))
        out["action_effect_kl"] = round(float(kl(p, q).mean()), 5)
        p_, b_ = policy(logits)
        ent = -(p_ * p_.log()).sum(-1)
        pf = p_.flatten(0, 1)
        i, j = torch.randint(len(pf), (512,), device=ag.dev), torch.randint(len(pf), (512,), device=ag.dev)
        out["policy"] = {"stick_entropy": round(float(ent.mean()), 3), "stick_entropy_max": round(float(np.log(STICK)), 3),
                         "press": dict(zip(BUTTONS7, b_.mean((0, 1)).float().cpu().numpy().round(4).tolist())), "state_tv": round(float(0.5 * (pf[i] - pf[j]).abs().sum(-1).mean()), 4)}
        out["value_mean_uniform"] = round(float(v.mean()), 4)
        t0, real_mse, shuf_mse, copy_mse = 16, {}, {}, {}
        perm = torch.randperm(B, device=ag.dev)
        A = onehot(torch.as_tensor(a, device=ag.dev))
        tok = tokens(torch.as_tensor(x, device=ag.dev))
        for name, AA in (("real", A), ("shuffled", A[perm])):
            hh, zz = h[:, t0], z[:, t0]
            for k in range(1, max(horizons) + 1):
                with ag.amp():
                    hh = ag.rssm.step(hh, zz, AA[:, t0 + k])
                    zz = ag.rssm.sample(ag.rssm.prior(hh))
                    if k in horizons:
                        err = ((ag.dec(torch.cat([hh, zz], -1)).float() - tok[:, t0 + k]) ** 2).mean()
                        (real_mse if name == "real" else shuf_mse)[k] = round(float(err), 6)
        for k in horizons:
            copy_mse[k] = round(float(((tok[:, t0] - tok[:, t0 + k]) ** 2).mean()), 6)
        out["imagine_mse"] = {"real": real_mse, "shuffled": shuf_mse, "copy_last": copy_mse}
        x, a, r, f = stores.sample(rng, B, T, held=True, focus=1.0)
        h, z, _, _ = states(ag, x, a, f)
        with ag.amp():
            pr = ag.twohot.mean(ag.rew(torch.cat([h, z], -1))).float().cpu().numpy()
        neg = pr[r == 0]
        out["reward"] = {"death_auc": auc(-pr[r < 0], -neg), "arrival_auc": auc(pr[r > 0], neg), "deaths": int((r < 0).sum()), "arrivals": int((r > 0).sum()),
                         "pred_death_mean": round(float(pr[r < 0].mean()), 4) if (r < 0).any() else None, "pred_arrival_mean": round(float(pr[r > 0].mean()), 4) if (r > 0).any() else None,
                         "pred_other_mean": round(float(neg.mean()), 5)}
        lags, credit = (0, 5, 10, 20, 40, 80, 150), {"arrival": {}, "death": {}}
        x, a, r, f = stores.sample(rng, B, Tc, held=True, focus=1.0)
        h, z, _, _ = states(ag, x, a, f)
        with ag.amp():
            vals = ag.twohot.mean(ag.critic(torch.cat([h, z], -1))).float().cpu().numpy()
        for kind, sign in (("arrival", 1), ("death", -1)):
            for lag in lags:
                vs = [vals[b, t - lag] for b, t in zip(*np.nonzero(np.sign(r) == sign)) if t - lag >= 8 and not f[b, t - lag:t + 1].any()]
                credit[kind][lag] = round(float(np.mean(vs)), 4) if vs else None
        credit["random"] = round(float(vals[:, 8:].mean()), 4)
        out["credit_value_by_lag"] = credit
    finally:
        for hk in hooks:
            hk.remove()
    return out
