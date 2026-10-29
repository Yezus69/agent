import numpy as np
import torch

from couch.agent.squirrel import BUTTONS7, STICK, dclass, kl, onehot, policy, sample, tokens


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


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return round(float(np.corrcoef(ra, rb)[0, 1]), 4) if len(a) > 2 else None


@torch.no_grad()
def place_quality(place, rho, stores, rng, B=8, T=640, lags=(1, 5, 10, 20, 50, 100, 300, 600), w=3):
    x, a, r, f = stores.sample(rng, B, T, held=True, focus=0.0)[:4]
    dev = next(place.parameters()).device
    phi = torch.cat([place(torch.as_tensor(x[k:k + 2], device=dev)) for k in range(0, B, 2)]).float()
    fc = np.cumsum(f, 1)
    out = {"rho": round(float(rho), 4), "by_lag": {}}
    for lag in lags:
        t = np.arange(0, T - lag)
        ok = (fc[:, t + lag] - fc[:, t]) == 0
        d = (phi[:, t + lag] - phi[:, t]).norm(dim=-1).cpu().numpy()[ok]
        out["by_lag"][lag] = {"d": round(float(d.mean()), 4), "within_rho": round(float((d <= rho).mean()), 4), "n": int(len(d))} if len(d) else None
    i, j, j2 = rng.integers(0, B, 4096), rng.integers(0, T, 4096), rng.integers(0, T, 4096)
    i2 = (i + 1 + rng.integers(0, max(B - 1, 1), 4096)) % B
    out["random_within_rho"] = round(float(((phi[i, j] - phi[i2, j2]).norm(dim=-1) <= rho).float().mean()), 4)
    bi, t1 = rng.integers(0, B, 4096), rng.integers(0, T - 1, 4096)
    t2 = t1 + 1 + (rng.random(4096) * (T - 1 - t1)).astype(int)
    ok = (fc[bi, t2] - fc[bi, t1]) == 0
    d = (phi[bi, t2] - phi[bi, t1]).norm(dim=-1).cpu().numpy()
    out["spearman_lag"] = spearman(d[ok], (t2 - t1)[ok])
    cam = a[..., 4:8].any(-1) & (a[..., 0] == 12)
    move = ~a[..., 4:8].any(-1) & (a[..., 0] != 12)
    for name, mask in (("camera_only", cam), ("moving", move)):
        win = np.lib.stride_tricks.sliding_window_view(mask[:, 1:], w, axis=1).all(-1)
        t = np.arange(win.shape[1])
        ok = win & ((fc[:, t + w] - fc[:, t]) == 0)
        d = (phi[:, t + w] - phi[:, t]).norm(dim=-1).cpu().numpy()[ok]
        out[f"{name}_d{w}"] = {"d": round(float(d.mean()), 4), "n": int(len(d))} if len(d) else None
    return out


def before_events(stores, rng, B, T):
    out = []
    while len(out) < B:
        j, row, i = stores.hev[int(rng.integers(len(stores.hev)))]
        if row - T + 2 >= 0 and row + 2 <= stores.items[j]["R"]:
            out.append(stores.seq(j, row - T + 2, i, T))
    return tuple(np.stack([o[k] for o in out]) for k in range(5))


@torch.no_grad()
def surgery(ag, stores, rng, B=16, T=64, Tc=640, Bc=48, horizons=(1, 5, 10, 20, 30)):
    out, acts = {}, {}
    hooks = [m[5].register_forward_hook(lambda mod, i, o, k=k: acts.__setitem__(k, o.detach())) for k, m in (("rew", ag.rew), ("critic", ag.critic.net), ("actor", ag.actor.net))]
    try:
        x, a, r, f = stores.sample(rng, B, T, held=True, focus=0.0)[:4]
        h, z, post, prior = states(ag, x, a, f)
        feat = torch.cat([h, z], -1)
        g0, m0 = torch.zeros_like(feat), torch.zeros(feat.shape[:-1], device=ag.dev)
        with ag.amp():
            e = ag.enc(torch.as_tensor(x, device=ag.dev))
            v = ag.value(feat, g0, m0)
            ag.rew(feat)
            logits = ag.actor(feat, g0, m0)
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
        A = onehot(torch.as_tensor(a, device=ag.dev))
        F_ = torch.as_tensor(f, device=ag.dev)
        with ag.amp():
            _, acc8 = ag.contrast(h, z, post, A, F_, k=8, n=512, M=4)
            _, acc20 = ag.contrast(h, z, post, A, F_, k=20, n=512, M=4)
        out["legacy_command_acc"] = {"8": round(acc8, 4), "20": round(acc20, 4), "chance": 0.2, "target_contains_actions": True}
        with ag.amp():
            _, va8, ve8 = ag.visual_contrast(h, z, torch.as_tensor(x, device=ag.dev), A, F_, k=8)
            _, va20, ve20 = ag.visual_contrast(h, z, torch.as_tensor(x, device=ag.dev), A, F_, k=20)
        out["visual_command_acc"] = {"8": round(va8, 4), "20": round(va20, 4), "chance": 0.2, "target_contains_actions": False,
                                     "future_error_8": ve8, "future_error_20": ve20}
        p_, b_ = policy(logits)
        ent = -(p_ * p_.log()).sum(-1)
        pf = p_.flatten(0, 1)
        i, j = torch.randint(len(pf), (512,), device=ag.dev), torch.randint(len(pf), (512,), device=ag.dev)
        out["policy"] = {"stick_entropy": round(float(ent.mean()), 3), "stick_entropy_max": round(float(np.log(STICK)), 3),
                         "press": dict(zip(BUTTONS7, b_.mean((0, 1)).float().cpu().numpy().round(4).tolist())), "state_tv": round(float(0.5 * (pf[i] - pf[j]).abs().sum(-1).mean()), 4)}
        out["value_mean_uniform"] = round(float(v.mean()), 4)
        t1 = torch.randint(0, T - 1, (1024,), device=ag.dev)
        bi = torch.randint(B, (1024,), device=ag.dev)
        t2 = (t1 + (torch.rand(1024, device=ag.dev) * (T - t1)).long()).clamp(max=T - 1)
        clean = (F_.float().cumsum(1)[bi, t2] - F_.float().cumsum(1)[bi, t1]) == 0
        with ag.amp():
            dpred = ag.dist(feat[bi, t1].float(), feat[bi, t2].float()).float()
            dfar = ag.dist(feat[bi, t1].float(), feat[(bi + 1) % B, t2].float()).float()
        lag = (t2 - t1)[clean].cpu().numpy()
        out["reach"] = {"spearman_lag": spearman(dpred[clean].cpu().numpy(), lag), "near_vs_other_auc": auc(-dpred[clean & ((t2 - t1) < 8)].cpu().numpy(), -dfar.cpu().numpy()),
                        "class_acc": round(float((dclass(t2 - t1)[clean] == ag.reach(torch.cat([feat[bi, t1].float(), feat[bi, t2].float()], -1)).float().argmax(-1)[clean]).float().mean()), 4)}
        t0, real_mse, shuf_mse, copy_mse = 16, {}, {}, {}
        perm = torch.randperm(B, device=ag.dev)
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
        s0, sg = feat[:, 8].float(), feat[:, 40].float()
        ends = {}
        for name, gm in (("goal", torch.ones(B, device=ag.dev)), ("no_goal", torch.zeros(B, device=ag.dev))):
            hh, zz = s0[:, :ag.rssm.deter], s0[:, ag.rssm.deter:]
            hh, zz, G, M = hh.repeat(8, 1), zz.repeat(8, 1), sg.repeat(8, 1), gm.repeat(8)
            with ag.amp():
                for _ in range(32):
                    act = sample(ag.actor(torch.cat([hh, zz], -1), G, M))
                    hh = ag.rssm.step(hh, zz, onehot(act))
                    zz = ag.rssm.sample(ag.rssm.prior(hh))
                ends[name] = float(ag.dist(torch.cat([hh, zz], -1), G).float().mean())
        with ag.amp():
            start = float(ag.dist(s0, sg).float().mean())
        out["goal_following"] = {"dist_start": round(start, 3), "dist_end_goal": round(ends["goal"], 3), "dist_end_no_goal": round(ends["no_goal"], 3)}
        x, a, r, f = stores.sample(rng, B, T, held=True, focus=1.0)[:4]
        h, z, _, _ = states(ag, x, a, f)
        with ag.amp():
            pr = ag.twohot.mean(ag.rew(torch.cat([h, z], -1))).float().cpu().numpy()
        neg = pr[r == 0]
        out["reward"] = {"death_auc": auc(-pr[r < 0], -neg), "arrival_auc": auc(pr[r > 0], neg), "deaths": int((r < 0).sum()), "arrivals": int((r > 0).sum()),
                         "pred_death_mean": round(float(pr[r < 0].mean()), 4) if (r < 0).any() else None, "pred_arrival_mean": round(float(pr[r > 0].mean()), 4) if (r > 0).any() else None,
                         "pred_other_mean": round(float(neg.mean()), 5)}
        lags, credit, label, gap = (1, 5, 20, 80, 150, 300, 450, 600), {"arrival": {}, "death": {}}, {"arrival": {}, "death": {}}, {"arrival": {}, "death": {}}
        x, a, r, f, G = before_events(stores, rng, Bc, Tc)
        e = Tc - 2
        vals, q90 = [], []
        for k in range(0, len(x), 8):
            h, z, _, _ = states(ag, x[k:k + 8], a[k:k + 8], f[k:k + 8])
            with ag.amp():
                vals.append(ag.value(torch.cat([h, z], -1)).float().cpu().numpy())
                q90.append(ag.twohot.quantile(ag.outcome(torch.cat([h, z], -1)), 0.9).float().cpu().numpy())
        vals, q90 = np.concatenate(vals), np.concatenate(q90)
        outq = {"arrival": {}, "death": {}}
        for kind, sign in (("arrival", 1), ("death", -1)):
            rows = np.flatnonzero(np.sign(r[:, e]) == sign)
            for lag in lags:
                keep = [b for b in rows if not f[b, e - lag:e + 1].any()]
                credit[kind][lag] = round(float(vals[keep, e - lag].mean()), 4) if keep else None
                label[kind][lag] = round(float(np.nanmean(G[keep, e - lag])), 4) if keep else None
                gap[kind][lag] = round(float(np.nanmean(G[keep, e - lag] - vals[keep, e - lag])), 4) if keep else None
                outq[kind][lag] = round(float(q90[keep, e - lag].mean()), 4) if keep else None
            credit[kind]["n"] = len(rows)
        xr, ar, rr, fr, Gr = stores.sample(rng, 16, T, held=True, focus=0.0)[:5]
        h, z, _, _ = states(ag, xr, ar, fr)
        with ag.amp():
            vr = ag.value(torch.cat([h, z], -1)).float().cpu().numpy()[:, 8:]
            qr = ag.twohot.quantile(ag.outcome(torch.cat([h, z], -1)), 0.9).float().cpu().numpy()[:, 8:]
        credit["random"], label["random"], outq["random"] = round(float(vr.mean()), 4), round(float(np.nanmean(Gr[:, 8:])), 4), round(float(qr.mean()), 4)
        out["outcome_q90_by_lag"] = outq
        out["credit_value_by_lag"], out["return_label_by_lag"], out["advantage_by_lag"] = credit, label, gap
        if getattr(ag, "place_w", 0) > 0:
            out["place"] = place_quality(ag.place, float(ag.place_rho), stores, rng)
    finally:
        for hk in hooks:
            hk.remove()
    return out


@torch.no_grad()
def depth_check(ag, rng, B=16, T=320, burn=16):
    rp = ag.replay
    if rp is None or not ag.depth or rp.t < T + 1:
        return None
    lo = max(0, rp.t - rp.c) + T
    rows = [(int(rng.integers(lo, max(lo + 1, rp.t - 1500))), int(rng.integers(rp.n))) for _ in range(B)]
    K = [np.arange(r - T + 1, r + 1) % rp.c for r, _ in rows]
    I = [i for _, i in rows]
    x, a, f = (np.stack([arr[k, i] for k, i in zip(K, I)]) for arr in (rp.x, rp.a, rp.f))
    el, dw, dead, G = (np.stack([arr[k, i] for k, i in zip(K, I)]) for arr in (rp.el, rp.d, rp.dead, rp.G + rp.Gd))
    ph, v = [], []
    for k in range(0, B, 4):
        h, z, _, _ = states(ag, x[k:k + 4], a[k:k + 4], f[k:k + 4])
        feat = torch.cat([h, z], -1)
        with ag.amp():
            ph.append(ag.phi(feat.float()).float().cpu().numpy())
            v.append(ag.value(feat).float().cpu().numpy())
    ph, v = np.concatenate(ph), np.concatenate(v)
    fc = np.cumsum(f, 1)
    life = (fc == fc[:, burn:burn + 1]) & (np.arange(T)[None] >= burn)
    ok = life & (el >= 0)
    dphi = np.zeros_like(ph)
    dphi[:, 1:] = np.where(life[:, 1:] & life[:, :-1], ph[:, 1:] - ph[:, :-1], np.nan)
    cam = a[..., 4:8].any(-1) & (a[..., 0] == 12)
    move = ~a[..., 4:8].any(-1) & (a[..., 0] != 12)
    after = np.zeros_like(dead)
    for k in range(1, 51):
        after[:, k:] |= dead[:, :-k]
    fin = ok & np.isfinite(G)
    out = {"rows": int(ok.sum()), "spearman_phi_elapsed": spearman(ph[ok], el[ok]) if ok.sum() > 2 else None,
           "cover": round(float((el[ok] * 0.1 / 60.0 >= ph[ok]).mean()), 4) if ok.any() else None, "phi_mean": round(float(ph[ok].mean()), 4) if ok.any() else None,
           "abs_dphi_camera": round(float(np.nanmean(np.abs(dphi[cam & life]))), 5) if (cam & life).any() else None,
           "abs_dphi_moving": round(float(np.nanmean(np.abs(dphi[move & life]))), 5) if (move & life).any() else None,
           "dphi_after_death_50": round(float(np.nansum(dphi[after & life]) / max(int(dead.sum()), 1)), 4) if dead.any() else None,
           "written_pos": round(float(dw[dw > 0].sum()), 4), "written_neg": round(float(dw[dw < 0].sum()), 4),
           "spearman_value_return": spearman(v[fin], G[fin]) if fin.sum() > 2 else None, "spearman_value_phi": spearman(v[ok], ph[ok]) if ok.sum() > 2 else None}
    return out


@torch.no_grad()
def live_credit(ag, rng, B=12, T=320, lags=(1, 5, 20, 80, 150, 300)):
    rp = ag.replay
    if rp is None or rp.t < T + 1:
        return None
    lo = max(0, rp.t - rp.c) + T
    ev = rp.events(lo)
    out = {}

    def vals(pick):
        W = [w for w in (rp.window(r, i, T) for r, i in pick) if w is not None]
        if not W:
            return None, None, None
        x, a, f = (np.stack([w[j] for w in W]) for j in range(3))
        v, o = [], []
        for k in range(0, len(x), 4):
            h, z, _, _ = states(ag, x[k:k + 4], a[k:k + 4], f[k:k + 4])
            feat = torch.cat([h, z], -1)
            with ag.amp():
                v.append(ag.value(feat).float().cpu().numpy())
                o.append(ag.twohot.mean(ag.outcome(feat)).float().cpu().numpy())
        return np.concatenate(v), np.concatenate(o), f
    for kind, sign in (("pay", 1), ("death", -1)):
        rows = [(int(r), int(i)) for r, i in ev if np.sign(rp.r[int(r) % rp.c, int(i)]) == sign]
        if not rows:
            out[kind] = {"n": 0}
            continue
        v, o, f = vals([rows[k] for k in rng.integers(len(rows), size=min(B, len(rows)))])
        if v is None:
            out[kind] = {"n": len(rows)}
            continue
        e = T - 1
        row = {"n": len(rows), "value": {}, "outcome": {}}
        for lag in lags:
            keep = [b for b in range(len(v)) if not f[b, e - lag + 1:e + 1].any()]
            row["value"][lag] = round(float(v[keep, e - lag].mean()), 4) if keep else None
            row["outcome"][lag] = round(float(o[keep, e - lag].mean()), 4) if keep else None
        out[kind] = row
    rr = [(int(rng.integers(lo, rp.t)), int(rng.integers(rp.n))) for _ in range(B)]
    v, o, _ = vals(rr)
    out["random"] = {"value": round(float(v[:, 8:].mean()), 4), "outcome": round(float(o[:, 8:].mean()), 4)} if v is not None else None
    return out
