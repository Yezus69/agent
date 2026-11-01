import argparse
import copy
import hashlib
import json
import struct
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from numpy.lib import format as npf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from couch.agent.squirrel import BINS, BURN, BUTTONS7, MC_H, NA, STICK, K, kl, lambda_return, load, logp_ent, onehot, policy, policy_kl, sample, tokens
from couch.agent.surgery import auc
from ladder import HIGH, LAND, NEAR, SUMMIT
from landings import telemetry

ZONES = ("climb", "slope", "foot", "base", "course_low", "course_entry", "grounds", "castle", "courtyard", "other_level", "transition", "none")
GROUPS = {"wm": ("enc", "rssm", "dec", "rew", "reach"), "actor": ("actor",), "critic": ("critic", "outcome"), "ens": ("ens",), "ps": ("ps",), "pot": ("pot",), "danger": ("danger",),
          "sense": ("sc_in", "sc_dec", "pain_h", "cont_h")}
TERMS = {"wm": ("rec", "rew", "dyn", "rep", "contrast", "reach", "sc", "pain_h", "cont_h", "danger_wm", "ps_joint"), "ens": ("ens",),
         "actor": ("actor_ext", "actor_int", "actor_goal", "actor_ent", "sil", "actor_pawr", "actor_kl", "actor_bc"), "pot": ("pot",),
         "critic": ("critic_ext_ret", "critic_ext_slow", "critic_int_ret", "critic_int_slow", "critic_goal_ret", "critic_goal_slow", "critic_mc", "outcome_mc"), "ps": ("ps_huber", "ps_bt", "ps_l2"),
         "danger": ("danger",)}
CLIP = {"wm": 1000.0, "actor": 100.0, "critic": 100.0, "ens": 100.0, "ps": 100.0, "pot": 100.0, "danger": 100.0, "sense": 1000.0}
HEADS = ("ps", "v_ext", "v_int", "v_goal", "v_slow", "outcome", "rew", "ent", "disag", "pot", "danger", "pain_h", "cont_h")
OFFS = np.arange(-300, 51, 5)
LAGS = (1, 10, 50, 150, 300)
PAIRS = (("climb", "foot"), ("slope", "foot"), ("foot", "base"), ("foot", "course_low"), ("base", "course_low"), ("course_low", "grounds"), ("grounds", "castle"))


def sig(x, d=4):
    return None if x is None or not np.isfinite(x) else float(f"{float(x):.{d}g}")


def members(path):
    out = {}
    with zipfile.ZipFile(path) as zf, open(path, "rb") as fh:
        for info in zf.infolist():
            fh.seek(info.header_offset)
            head = fh.read(30)
            if head[:4] != b"PK\x03\x04" or struct.unpack("<H", head[8:10])[0]:
                raise ValueError(f"{path}:{info.filename} is not a stored npz member")
            fh.seek(info.header_offset + 30 + sum(struct.unpack("<HH", head[26:30])))
            ver = npf.read_magic(fh)
            shape, fortran, dtype = (npf.read_array_header_1_0 if ver == (1, 0) else npf.read_array_header_2_0)(fh)
            if fortran:
                raise ValueError(f"{path}:{info.filename} is fortran-ordered")
            out[info.filename.removesuffix(".npy")] = (str(path), fh.tell(), dtype, shape)
    return out


def mm(m):
    path, off, dt, shape = m
    return np.memmap(path, dt, "r", off, shape) if shape else np.fromfile(path, dt, 1, offset=off)[0]


class Rep:
    def __init__(self, path):
        self.m = members(path)
        self.t, (self.c, self.n) = int(mm(self.m["t"])), self.m["x"][3][:2]
        self.s = {k: np.array(mm(self.m[k])) for k in ("a", "r", "f", "G", "dead", "h", "pain", "sc", "zs", "hk") if k in self.m}
        self.x = mm(self.m["x"])
        self.hs = mm(self.m["hs"]) if "hs" in self.m else None

    def slots(self, k):
        path, off, dt, shape = self.m["x"]
        row = int(np.prod(shape[1:]))
        runs = np.split(k, np.flatnonzero(np.diff(k) != 1) + 1)
        return np.concatenate([np.fromfile(path, dt, len(s) * row, offset=off + int(s[0]) * row).reshape(len(s), *shape[1:]) for s in runs])

    def batch(self, rng, B, T, starts=None):
        lo = max(0, self.t - self.c)
        s, e = rng.integers(lo, self.t - T + 1, B), rng.integers(0, self.n, B)[:, None]
        if starts is not None:
            pick = starts[rng.integers(len(starts), size=B)]
            s, e = pick[:, 0], pick[:, 1][:, None]
        rows = s[:, None] + np.arange(T)
        k = rows % self.c
        out = (self.x[k, e], self.s["a"][k, e], self.s["r"][k, e], self.s["f"][k, e], np.where(rows < self.t - MC_H, self.s["G"][k, e], np.nan).astype(np.float32), self.s["h"][k, e],
               self.s["dead"][k, e])
        if "sc" not in self.s:
            return out + ((self.s["pain"][k, e],) if "pain" in self.s else ())
        k0, e0 = (s - 1) % self.c, e[:, 0]
        ok0 = (s - 1 >= lo) & self.s["hk"][k0, e0]
        h0 = np.where(ok0[:, None], np.asarray(self.hs[k0, e0]), 0).astype(np.float16)
        z0 = np.where(ok0[:, None], self.s["zs"][k0, e0], -1).astype(np.int8)
        return out + (self.s["pain"][k, e] if "pain" in self.s else np.zeros(k.shape, np.float32), self.s["sc"][k, e], h0, z0)


def zones_of(run):
    run = Path(run)
    D = telemetry(run)
    T, n = D["level"].shape
    mark = np.zeros((T + 1, n), bool)
    mark[0] = True
    for L in map(json.loads, open(run / "lives.jsonl")):
        if L["end"] <= T:
            mark[L["end"], L["body"]] = True
    lv, pos, act = D["level"], D["pos"], D["action"]
    y, d = pos[..., 1], np.linalg.norm(pos - np.array(SUMMIT), axis=-1)
    course = (lv == 9) & (act != 0) & (np.abs(pos).sum(-1) > 0)
    cs = np.cumsum(course & (y <= LAND), 0)
    st = np.maximum.accumulate(np.where(mark[:T], np.arange(T)[:, None], 0), 0)
    landed = course & ((cs - np.where(st > 0, np.take_along_axis(cs, np.maximum(st - 1, 0), 0), 0)) > 0)
    near = landed & (d < NEAR)
    z = np.full((T, n), ZONES.index("transition"), np.int8)
    z[(act != 0) & (lv != 0) & ~np.isin(lv, (6, 9, 16, 26))] = ZONES.index("other_level")
    for cond, k in (((lv == 26) & (act != 0), "courtyard"), ((lv == 6) & (act != 0), "castle"), ((lv == 16) & (act != 0), "grounds"), (course & ~landed, "course_entry"),
                    (landed & (d >= NEAR), "course_low"), (near & (y < 1000), "base"), (near & (y >= 1000) & (y < 1450), "foot"), (near & (y >= 1450) & (y < HIGH), "slope"), (near & (y >= HIGH), "climb")):
        z[cond] = ZONES.index(k)
    return z


def anchors(run):
    run = Path(run)
    rows = [r for r in map(json.loads, open(run / "judge.jsonl")) if r.get("kind") == "review" and r["pairs"] > 0]
    names = sorted(p.name for p in (run / "judged").glob("c*.npz"))[-len(rows):] if rows else []
    out = []
    for r, nm in zip(rows, names, strict=True):
        with np.load(run / "judged" / nm) as z:
            own = ("ts" in z.files) and (z["ts"], z["rs"].astype(float))
        if own:
            out.append({"name": nm, "key": r["key"], "body": r["body"], "off": r["row_off"], "ticks": own[0], "terra": own[1]})
            continue
        ks = list(range(r["born"], r["end"] + 1, 10))
        kk = [ks[s] for s in sorted(set(np.linspace(0, len(ks) - 1, min(96, len(ks))).round().astype(int).tolist()))]
        if r["frames"] != len(kk) or r["answered"] != len(kk):
            continue
        idx = sorted(set(np.linspace(0, len(kk) - 1, min(24, len(kk))).round().astype(int).tolist()))
        out.append({"name": nm, "key": r["key"], "body": r["body"], "off": r["row_off"], "ticks": np.array([kk[i] for i in idx]), "terra": np.array(r["progress"], float)[idx]})
    return out


def pool(jdir, cap, seed=None, tau=0.0, reserve=(), share=0.0):
    parts = []
    for j, p in enumerate(sorted(Path(jdir).glob("c*.npz"))):
        m = members(p)
        side = p.with_name("r" + p.name[1:])
        if "xs" in m and "rs" not in m and side.exists():
            m |= members(side)
        y, rs = np.array(mm(m["y"]), np.float32), np.array(mm(m["rs"]), np.float64) if "rs" in m else None
        rng = np.random.default_rng([seed, j]) if seed is not None else None
        ys, rss = (rng.permutation(y), None if rs is None else rng.permutation(rs)) if rng is not None else (y, rs)
        parts.append({"name": p.name, "m": m, "y": y, "ys": ys, "rs": rss, "ts": np.array(mm(m["ts"]), np.int64) if "ts" in m else None, "rev": "xs" in m})
    res = [i for i, q in enumerate(parts) if q["name"] in set(reserve)]
    old = [i for i, q in enumerate(parts) if q["rev"] and i not in res]
    drop = set(old[:max(0, len(old) - cap)]) if cap else set()
    kept = [i for i in range(len(parts)) if i not in drop]
    idx = np.array([(i, r) for i in kept for r in range(len(parts[i]["y"]))], int).reshape(-1, 2)
    held = idx[:, 1] % 10 == 9
    soft = np.array([tau > 0 and parts[i]["rs"] is not None for i in idx[:, 0]], bool)
    rv = np.array([parts[i]["rev"] for i in idx[:, 0]], bool)
    train = np.where(soft[:, None], np.stack([idx[:, 0], -np.ones(len(idx), int)], 1), idx)[~held]
    return {"parts": parts, "kept": kept, "train": train, "val": idx[held & rv] if (held & rv).any() else idx[held], "reserve": res, "tau": tau, "share": share}


def pair(q, r):
    m = q["m"]
    if q["rev"]:
        ia, ib = int(mm(m["ia"])[r]), int(mm(m["ib"])[r])
        return tuple(np.array(mm(m[k])[j]) for j in (ia, ib) for k in ("xs", "as", "fs"))
    return tuple(np.array(mm(m[k])[r]) for k in ("xa", "aa", "fa", "xb", "ab", "fb"))


def draw(pl, i, r, rng, gap=50):
    q = pl["parts"][i]
    if r < 0 and pl["tau"] > 0 and q["rs"] is not None:
        t, s = q["ts"], q["rs"]
        for _ in range(16):
            a, b = (int(v) for v in rng.integers(len(t), size=2))
            if abs(t[a] - t[b]) >= gap:
                d = (s[a] - s[b]) / pl["tau"]
                return tuple(np.array(mm(q["m"][k])[j]) for j in (a, b) for k in ("xs", "as", "fs")) + (np.float32(1.0 / (1.0 + np.exp(-d))), np.float32(d))
    r = r if r >= 0 else int(rng.integers(len(q["y"])))
    return pair(q, r) + (np.float32(q["ys"][r]), np.float32(np.nan))


def bce(d, y):
    return float(np.mean(np.maximum(d, 0) - d * y + np.log1p(np.exp(-np.abs(d))))) if len(d) else None


def acc(d, y):
    s = y != 0.5
    return sig(np.mean((d[s] > 0) == (y[s] > 0.5))) if s.any() else None


@torch.no_grad()
def wfeat(ag, x, a, f, bs=128):
    out = []
    for i in range(0, len(x), bs):
        with ag.amp():
            h, z, _, _ = ag.observe_seq(torch.as_tensor(np.array(x[i:i + bs]), device=ag.dev), onehot(torch.as_tensor(np.array(a[i:i + bs]), device=ag.dev)), torch.as_tensor(np.array(f[i:i + bs]), device=ag.dev))
        out.append(torch.cat([h[:, -1], z[:, -1]], -1).float())
    return torch.cat(out)


@torch.no_grad()
def heads(ag, feat, a_next=None):
    g0, m0 = torch.zeros_like(feat), torch.zeros(len(feat), device=ag.dev)
    with ag.amp():
        v = ag.values(ag.critic, feat, g0, m0)
        out = {"ps": ag.ps(feat).float().squeeze(-1), "v_ext": v[0], "v_int": v[1], "v_goal": v[2], "v_slow": ag.values(ag.slow, feat, g0, m0)[0],
               "outcome": ag.twohot.mean(ag.outcome(feat)), "rew": ag.twohot.mean(ag.rew(feat)), "pot": ag.twohot.mean(ag.pot(feat)), "danger": ag.danger(feat).float().squeeze(-1),
               "pain_h": ag.twohot.mean(ag.pain_h(feat)), "cont_h": torch.sigmoid(ag.cont_h(feat).float().squeeze(-1))}
        p, b = policy(ag.actor(feat, g0, m0))
        out["ent"] = -(p * p.log()).sum(-1)
        out["disag"] = ag.ens.disag(torch.cat([feat, onehot(a_next)], -1)) / ag.int_m.clamp(min=1e-8) if a_next is not None else torch.full((len(feat),), float("nan"), device=ag.dev)
    return {k: v.float().cpu().numpy() for k, v in out.items()}, p.float().cpu().numpy(), b.float().cpu().numpy()


def mheads(ag, x, a, f, k):
    outs = [heads(ag, wfeat(ag, x, a, f)) for _ in range(k)]
    return {h: np.mean([o[0][h] for o in outs], 0) for h in outs[0][0]}, np.mean([o[1] for o in outs], 0), np.mean([o[2] for o in outs], 0)


def state_hash(ag):
    h = hashlib.sha256()
    for k, v in sorted(ag.state_dict().items()):
        h.update(k.encode() + v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def layer(name):
    return "ens." + name[-1] if name.startswith("ens.") else name.rsplit(".", 1)[0]


def weights(ag, prev):
    agg = {"modules": {}, "layers": {}}
    for name, p in ag.named_parameters():
        w = p.detach().float()
        q = prev.get(name) if prev is not None else None
        d = float(((w - q.to(w.device).float()) ** 2).sum()) if q is not None and q.shape == p.shape else np.nan
        for key, kind in ((name.split(".")[0], "modules"), (layer(name), "layers")):
            s = agg[kind].setdefault(key, [0.0, 0.0, 0])
            s[0], s[1], s[2] = s[0] + float((w * w).sum()), s[1] + d, s[2] + w.numel()
    out = {kind: {k: {"norm": sig(np.sqrt(s[0])), "rel_update": sig(np.sqrt(s[1]) / max(np.sqrt(s[0]), 1e-12)), "params": s[2]} for k, s in v.items()} for kind, v in agg.items()}
    c = torch.cat([p.detach().float().flatten() for p in ag.critic.parameters()])
    s = torch.cat([p.detach().float().flatten() for p in ag.slow.parameters()])
    out["slow_lag"] = sig(float((s - c).norm() / c.norm()))
    out["buffers"] = {k: [sig(v) for v in np.atleast_1d(getattr(ag, k).detach().float().cpu().numpy())] for k in ("int_m", "ret_lo", "ret_hi", "a_std") if hasattr(ag, k)}
    return out


@torch.no_grad()
def activations(ag, x, a, f, sc=None):
    acc_, gates, hooks = {}, [], []

    def add(k, pre, post, ax):
        p = pre.detach().float().movedim(ax, -1).reshape(-1, pre.shape[ax])
        v = post.detach().float().movedim(ax, -1).reshape(-1, post.shape[ax])
        sg = torch.sigmoid(p)
        flat = (sg * (1 + p * (1 - sg))).abs() < 0.05
        s = acc_.setdefault(k, [0, 0, 0, 0, 0])
        s[0] += len(v)
        for j, u in ((1, v), (2, v * v), (3, v.abs()), (4, flat.float())):
            s[j] = s[j] + u.double().sum(0)
    for name, mod in ag.named_modules():
        if isinstance(mod, torch.nn.SiLU) and not name.startswith("slow."):
            hooks.append(mod.register_forward_hook(lambda m, i, o, k=name: add(k, i[0], o, 1 if o.dim() == 4 else -1)))
    hooks.append(ag.rssm.norm.register_forward_hook(lambda m, i, o: gates.append(o.detach().float())))
    dev = ag.dev
    try:
        X, A, Fl = torch.as_tensor(x, device=dev), onehot(torch.as_tensor(a, device=dev)), torch.as_tensor(f, device=dev)
        B, T = Fl.shape
        with ag.amp():
            h, z, post, prior = ag.observe_seq(X, A, Fl, sc=None if sc is None else torch.as_tensor(sc, device=dev, dtype=torch.float32))
            feat = torch.cat([h, z], -1)
            ag.dec(feat)
            ft = feat.float().flatten(0, 1)
            for mod in (ag.rew, ag.outcome, ag.ps, ag.pain_h, ag.cont_h, ag.sc_dec, ag.danger):
                mod(ft)
            later = (torch.arange(T, device=dev)[None] + torch.randint(4, 49, (B, T), device=dev)).clamp(max=T - 1)
            gfeat = feat[torch.arange(B, device=dev)[:, None], later].float().flatten(0, 1)
            gm = ((torch.rand(B, T, device=dev) < ag.goal_p) & (later > torch.arange(T, device=dev)[None])).float().flatten()
            ag.actor(ft, gfeat, gm)
            ag.critic(ft, gfeat, gm)
            i, j = torch.randint(len(ft), (2048,), device=dev), torch.randint(len(ft), (2048,), device=dev)
            ag.reach(torch.cat([ft[i], ft[j]], -1))
            xe = torch.cat([feat.float()[:, :-1], A[:, 1:]], -1).reshape(-1, ft.shape[-1] + NA)
            e = ag.ens
            pre1 = torch.baddbmm(e.b1, xe.unsqueeze(0).expand(len(e.w1), -1, -1), e.w1)
            pre2 = torch.baddbmm(e.b2, F.silu(pre1), e.w2)
            for k, pre in (("ens.1", pre1), ("ens.2", pre2)):
                add(k, pre.permute(1, 0, 2).reshape(len(xe), -1), F.silu(pre).permute(1, 0, 2).reshape(len(xe), -1), -1)
            hh, zz = h[:, :-1].flatten(0, 1), z[:, :-1].flatten(0, 1)
            real = A[:, 1:].flatten(0, 1)
            pr, pq = ag.rssm.prior(ag.rssm.step(hh, zz, real)), ag.rssm.prior(ag.rssm.step(hh, zz, real[torch.randperm(len(real), device=dev)]))
    finally:
        for hk in hooks:
            hk.remove()
    layers = {}
    for k, s in acc_.items():
        n, mean = s[0], s[1] / s[0]
        std = (s[2] / n - mean ** 2).clamp(min=0).sqrt()
        layers[k] = {"units": int(len(mean)), "rms": sig(float((s[2] / n).mean().sqrt())), "mean_abs": sig(float((s[3] / n).mean())),
                     "dead": sig(float((std < 1e-3).float().mean())), "saturated": sig(float((s[4] / n >= 0.99).float().mean()))}
    G = torch.stack(gates[:T])
    D = ag.rssm.deter
    rg, ug = G[..., :D], torch.sigmoid(G[..., 2 * D:] - 1.0).reshape(-1, D)
    used = (post.mean((0, 1)) > 0.01).sum(-1).float()
    agg = post.float().mean((0, 1))
    klv = kl(post, prior).float()
    rssm = {"post_entropy": sig(float(-(post * post.log()).sum(-1).mean())), "prior_entropy": sig(float(-(prior * prior.log()).sum(-1).mean())), "entropy_max": sig(np.log(ag.rssm.classes)),
            "z_classes_used_mean": sig(float(used.mean())), "z_classes_used_min": int(used.min()), "z_perplexity_mean": sig(float((-(agg * agg.log()).sum(-1)).exp().mean())),
            "kl_post_prior": sig(float(klv.mean())), "kl_below_free_bits": sig(float((klv < 1.0).float().mean())),
            "h_saturated": sig(float(((h.abs() > 0.99).float().mean((0, 1)) > 0.95).float().mean())), "h_dead": sig(float((h.reshape(-1, D).float().std(0) < 1e-3).float().mean())),
            "h_rms": sig(float(h.float().pow(2).mean().sqrt())), "update_gate_mean": sig(float(ug.mean())), "update_gate_frozen": sig(float(((ug < 0.01).float().mean(0) >= 0.99).float().mean())),
            "update_gate_open": sig(float(((ug > 0.99).float().mean(0) >= 0.99).float().mean())), "reset_gate_mean": sig(float(torch.sigmoid(rg).mean())),
            "action_effect_kl": sig(float(kl(pr, pq).mean()))}
    return layers, rssm


def ac_terms(ag, feat, gfeat, gm, real, pw=None):
    gam, D, dev = ag.gamma, ag.rssm.deter, ag.dev
    f0, g, m = feat.flatten(0, 1), gfeat.flatten(0, 1), gm.flatten()
    with torch.no_grad(), ag.amp():
        h, z = f0[:, :D], f0[:, D:]
        hs, zs, acts = [h], [z], []
        for _ in range(ag.Hz):
            a = sample(ag.actor(torch.cat([h, z], -1), g, m))
            h = ag.rssm.step(h, z, onehot(a))
            z = ag.rssm.sample(ag.rssm.prior(h))
            hs.append(h)
            zs.append(z)
            acts.append(a)
        feats = torch.cat([torch.stack(hs), torch.stack(zs)], -1).float()
        acts = torch.stack(acts)
        G, Mk = g.unsqueeze(0).expand(len(feats), -1, -1), m.unsqueeze(0).expand(len(feats), -1)
        r_ext = ag.twohot.mean(ag.rew(feats[1:])).float()
        r_rew, r_sense = r_ext, torch.zeros_like(r_ext)
        if ag.imag_ps:
            pv = ag.ps(feats).float().squeeze(-1)
            if ag.sense_adv:
                r_sense = r_sense + ag.imag_ps * (pv[1:] - pv[:-1])
            else:
                r_ext = r_ext + ag.imag_ps * (pv[1:] - pv[:-1])
        r_pain = ag.twohot.mean(ag.pain_h(feats[1:])).float().clamp(max=0.0) if ag.pain_im else torch.zeros_like(r_ext)
        if ag.sense_adv:
            r_sense = r_sense + ag.pain_im * r_pain
        else:
            r_ext = r_ext + ag.pain_im * r_pain
        cont = 1.0 - torch.sigmoid(ag.cont_h(feats[1:]).float().squeeze(-1)) if ag.cont_im else None
        if ag.sense_adv:
            r_int, int_m = r_sense, ag.int_m
        elif ag.beta:
            r_int = ag.ens.disag(torch.cat([feats[:-1], onehot(acts)], -1)).float()
            int_m = 0.99 * ag.int_m + 0.01 * r_int.mean()
            r_int = r_int / int_m.clamp(min=1e-8)
        else:
            r_int, int_m = torch.zeros_like(r_ext), ag.int_m
        if ag.goal_p > 0:
            d = ag.dist(feats, G).float()
            r_goal = Mk[1:] * (d[:-1] - d[1:]) / 8.0
        else:
            d, r_goal = torch.zeros(len(feats), *r_ext.shape[1:], device=dev), torch.zeros_like(r_ext)
        slow = ag.values(ag.slow, feats, G, Mk)
        slow[0] = ag.twohot.mean(ag.outcome(feats)).float()
        rets = [lambda_return(rr, vs, gam, ag.lam, cont) for rr, vs in zip((r_ext, r_int, r_goal), slow, strict=True)]
        vals = ag.values(ag.critic, feats[:-1], G[:-1], Mk[:-1])
        vals[0] = slow[0][:-1]
        q = torch.stack([torch.quantile(x.flatten()[:65536], torch.tensor([0.05, 0.95], device=dev)) for x in rets])
        S = ((0.99 * ag.ret_hi + 0.01 * q[:, 1]) - (0.99 * ag.ret_lo + 0.01 * q[:, 0])).clamp(min=1.0)
        advs = [(R - v) / S[k] for k, (R, v) in enumerate(zip(rets, vals, strict=True))]
        w = gam ** torch.arange(ag.Hz, device=dev, dtype=torch.float32)[:, None]
        if cont is not None:
            w = w * torch.cat([torch.ones_like(cont[:1]), torch.cumprod(cont[:-1], 0)])
        ret0 = lambda_return(torch.zeros_like(r_ext), slow[0], gam, ag.lam, cont)
    out = {}
    with ag.amp():
        lp, ent = logp_ent(ag.actor(feats[:-1], G[:-1], Mk[:-1]), acts)
        out["actor_ext"] = -(w * lp * advs[0]).mean()
        out["actor_int"] = -(w * lp * (ag.sense_adv if ag.sense_adv else ag.beta) * advs[1]).mean()
        out["actor_goal"] = -(w * lp * Mk[:-1] * advs[2]).mean()
        out["actor_ent"] = -(w * ag.eta * ent).mean()
        fe, Gr, ok, okA, did, vs = real
        okS = ok[:, :-1] & okA
        wt = ((Gr[:, :-1] - vs[:, :-1]).clamp(0.0, 2.0) * (Gr[:, :-1] > 0) * okS).detach()
        if ag.sil and okS.any() and wt.sum() > 0:
            lpr, _ = logp_ent(ag.actor(fe[:, :-1], torch.zeros_like(fe[:, :-1]), torch.zeros(fe.shape[0], fe.shape[1] - 1, device=dev)), did)
            out["sil"] = ag.sil * (-(wt * lpr).sum() / wt.sum().clamp(min=1.0))
        if ag.kl_actor and okS.sum() > 1:
            g0, m0 = torch.zeros_like(fe[:, :-1]), torch.zeros(fe.shape[0], fe.shape[1] - 1, device=dev)
            with torch.no_grad():
                ls = ag.actor_slow(fe[:, :-1], g0, m0)
            out["actor_kl"] = ag.kl_actor * policy_kl(ls, ag.actor(fe[:, :-1], g0, m0))[okS].mean()
        if ag.bc and okA.any():
            lpb, _ = logp_ent(ag.actor(fe[:, :-1], torch.zeros_like(fe[:, :-1]), torch.zeros(fe.shape[0], fe.shape[1] - 1, device=dev)), did)
            out["actor_bc"] = ag.bc * (-lpb[okA].mean())
        if pw is not None and pw[2].any() and int(ag.pot_n) + 1 > ag.pawr_warm:
            n = pw[1].shape[1]
            lpp, _ = logp_ent(ag.actor(fe[:, :n], torch.zeros_like(fe[:, :n]), torch.zeros(fe.shape[0], n, device=dev)), did[:, :n])
            out["actor_pawr"] = ag.pawr * (-(pw[1] * lpp)[pw[2]].mean())
        cl = ag.critic(feats[:-1], G[:-1], Mk[:-1]).float()
        for k, nm in enumerate(("ext", "int", "goal")):
            c = cl[..., k * BINS:(k + 1) * BINS]
            out[f"critic_{nm}_ret"] = (w * ag.twohot.loss(c, rets[k])).mean()
            out[f"critic_{nm}_slow"] = (w * ag.twohot.loss(c, slow[k][:-1])).mean()
        if ag.mc and ok.any():
            cr = ag.critic(fe, torch.zeros_like(fe), torch.zeros(fe.shape[:-1], device=dev)).float()[..., :BINS]
            out["critic_mc"] = ag.mc * ag.twohot.loss(cr[ok], Gr[ok]).mean()
            out["outcome_mc"] = ag.mc * ag.twohot.loss(ag.outcome(fe[ok]).float(), Gr[ok]).mean()
    gmask = m.bool()
    stats = {"S": S.cpu().numpy().round(4).tolist(), "adv_ext_abs": sig(float(advs[0].abs().mean())), "adv_int_abs": sig(float(((ag.sense_adv if ag.sense_adv else ag.beta) * advs[1]).abs().mean())),
             "adv_goal_abs": sig(float((Mk[:-1] * advs[2]).abs().mean())), "r_ext_mean": sig(float(r_ext.mean())), "r_ext_max": sig(float(r_ext.max())), "r_ext_min": sig(float(r_ext.min())),
             "adv_ext_from_reward_head_abs": sig(float(((rets[0] - ret0) / S[0]).abs().mean())), "adv_ext_from_outcome_abs": sig(float(((ret0 - vals[0]) / S[0]).abs().mean())),
             "ret_ext": sig(float(rets[0].mean())), "outcome_imag_mean": sig(float(slow[0].mean())), "outcome_change_over_horizon_abs": sig(float((slow[0][-1] - slow[0][0]).abs().mean())),
             "ent": sig(float(ent.detach().mean())), "ent_max": sig(float(np.log(STICK) + 7 * np.log(2))), "goal_d_start": sig(float(d[0][gmask].mean())) if gmask.any() else None,
             "goal_d_end": sig(float(d[-1][gmask].mean())) if gmask.any() else None, "sil_pos": sig(float((wt > 0).sum() / okS.sum().clamp(min=1))), "sil_w": sig(float(wt.sum() / okS.sum().clamp(min=1))),
             "G_rows": int(ok.sum()), "int_m": sig(float(int_m)), "r_rew_max": sig(float(r_rew.max())), "r_rew_min": sig(float(r_rew.min())),
             "r_pain_mean": sig(float(r_pain.mean())), "r_pain_min": sig(float(r_pain.min())), "cont_mean": sig(float(cont.mean())) if cont is not None else None,
             "cont_min": sig(float(cont.min())) if cont is not None else None}
    return out, stats


def draw_jb(pl, rng, B=64):
    res = pl["reserve"]
    k = int(round(B * pl["share"])) if res else 0
    pick = pl["train"][rng.integers(len(pl["train"]), size=B - k)]
    if k:
        pick = np.concatenate([pick, np.stack([np.array(res)[rng.integers(len(res), size=k)], -np.ones(k, int)], 1)])
    items = [draw(pl, int(i), int(r), rng) for i, r in pick]
    return tuple(np.stack([np.asarray(it[k]) for it in items]) for k in range(8))


def ps_terms(ag, pl, rng, seed, B=64, jb=None):
    jb = draw_jb(pl, rng, B) if jb is None else jb
    xa, aa, fa, xb, ab, fb, y, tt = jb
    torch.manual_seed(seed + 1)
    with torch.no_grad(), ag.amp():
        h, z, _, _ = ag.observe_seq(torch.as_tensor(np.concatenate([xa, xb]), device=ag.dev), onehot(torch.as_tensor(np.concatenate([aa, ab]), device=ag.dev)), torch.as_tensor(np.concatenate([fa, fb]), device=ag.dev))
    p = ag.ps_value(torch.cat([h[:, -1], z[:, -1]], -1).float())
    d, yt, t = p[:B] - p[B:], torch.as_tensor(y, device=ag.dev, dtype=torch.float32), torch.as_tensor(tt, device=ag.dev, dtype=torch.float32)
    reg = torch.isfinite(t) & (ag.ps_delta > 0)
    terms = {"ps_l2": 1e-3 * (p ** 2).mean()}
    if reg.any():
        terms["ps_huber"] = F.huber_loss(d[reg], t[reg], delta=ag.ps_delta, reduction="sum") / B
    if (~reg).any():
        terms["ps_bt"] = F.binary_cross_entropy_with_logits(d[~reg], yt[~reg], reduction="sum") / B
    return terms, {"ps_batch_acc": acc(d.detach().cpu().numpy(), y), "ps_abs": sig(float(p.detach().abs().mean())), "ps_huber_pairs": int(reg.sum())}, jb


class Fixed:
    def __init__(self, b):
        self.b = b

    def sample(self, rng, B):
        return self.b


def verify(ag, batch, tots, jb, seed):
    gen, ag.gen = ag.gen, None
    try:
        twin = copy.deepcopy(ag)
    finally:
        ag.gen = gen
    twin.gen = torch.Generator().manual_seed(seed)
    names = {id(p): n for n, p in twin.named_parameters()}
    got = {}

    def capture(name, loss, *more):
        params = twin.groups[name]
        gs = torch.autograd.grad(loss, params, allow_unused=True)
        got[name] = {names[id(p)]: g.float() for p, g in zip(params, gs, strict=True) if g is not None}
        return torch.sqrt(sum((g * g).sum() for g in got[name].values()))
    twin.step_opt = capture
    torch.manual_seed(seed)
    joint = jb is not None and twin.ps_wm > 0
    twin.train_step(batch, log=True, judged=Fixed(jb) if joint else None)
    if jb is not None and not joint:
        torch.manual_seed(seed + 1)
        twin.ps_step(Fixed(jb), B=len(jb[-1]))
    out = {}
    for grp, real in got.items():
        mine = tots.get(grp, {})
        rr, mm_, rm = dot(real, real), dot(mine, mine), dot(real, mine)
        out[grp] = {"cos": sig(rm / max(np.sqrt(rr * mm_), 1e-30), 6), "norm_real": sig(np.sqrt(rr)), "norm_mirror": sig(np.sqrt(mm_))}
    twin.__dict__.pop("step_opt", None)
    return out


def adam_denom(ag, opt, name):
    out = {}
    if not opt or name not in opt or not opt[name]["state"]:
        return out
    groups = ag.groups
    pid = {id(p): n for n, p in ag.named_parameters()}
    pg = opt[name]["param_groups"][0]
    for i, p in enumerate(groups[name]):
        st = opt[name]["state"].get(i)
        if st is not None:
            v = st["exp_avg_sq"].to(ag.dev).float() / (1 - pg["betas"][1] ** float(st["step"]))
            out[pid[id(p)]] = (v.sqrt() + pg["eps"], st["exp_avg"].to(ag.dev).float())
    return out


def dot(u, v, den=None):
    return sum(float((u[n] * v[n] / (den[n][0] ** 2 if den else 1)).sum()) for n in u if n in v and (not den or n in den))


def gradients(ag, batch, opt, pl, seed):
    jb = draw_jb(pl, np.random.default_rng([seed, 5])) if pl is not None else None
    torch.manual_seed(seed)
    dev = ag.dev
    o = ag.unpack(batch)
    X, A, Fl, Rw, Gt, dead, fresh, did = o["x"], o["a"], o["f"], o["r"], o["G"], o["dead"], o["fresh"], o["did"]
    terms = {}
    with ag.amp():
        h, z, post, prior = ag.observe_seq(o["xa"], o["aa"], o["fa"], o["h0"], o["z0"], o["burn"], o["sca"])
        feat = torch.cat([h, z], -1)
        dyn, rep = kl(post.detach(), prior), kl(post, prior.detach())
        con, con_acc = ag.contrast(h, z, post, A, Fl) if ag.contrast_w else (torch.zeros((), device=dev), 0.0)
        rch, rch_acc = ag.reach_loss(feat.detach().float(), Fl) if ag.goal_p > 0 else (torch.zeros((), device=dev), 0.0)
        terms |= {"rec": (((ag.dec(feat).float() - tokens(X)) ** 2).sum((-3, -2, -1)) / K).mean(), "rew": ag.twohot.loss(ag.rew(feat), Rw).mean(), "dyn": 0.5 * dyn.clamp(min=1.0).mean(),
                  "rep": 0.1 * rep.clamp(min=1.0).mean(), "contrast": ag.contrast_w * con}
        if ag.goal_p > 0:
            terms["reach"] = rch
        if ag.wm_senses:
            terms |= {("danger_wm" if k == "danger" else k): v for k, v in ag.sense_terms(feat, Fl, dead, o["pcol"], o["sc"]).items()}
        if jb is not None and ag.ps_wm > 0:
            terms["ps_joint"] = ag.ps_wm * ag.ps_terms(jb, grad=True)[0]
    feat = feat.detach().float()
    ok = ~Fl[:, 1:]
    if ag.beta:
        with ag.amp():
            pred = ag.ens(torch.cat([feat[:, :-1], A[:, 1:]], -1)[ok])
            terms["ens"] = ((pred.float() - post.detach().flatten(-2)[:, 1:][ok].float().unsqueeze(0)) ** 2).mean()
    B, T = Fl.shape
    later = (torch.arange(T, device=dev)[None] + torch.randint(4, 49, (B, T), device=dev)).clamp(max=T - 1)
    gfeat = feat[torch.arange(B, device=dev)[:, None], later]
    gm = ((torch.rand(B, T, device=dev) < ag.goal_p) & (later > torch.arange(T, device=dev)[None])).float()
    okG = torch.isfinite(Gt)
    okG[:, :BURN] = False
    with torch.no_grad(), ag.amp():
        v_slow = ag.values(ag.slow, feat, torch.zeros_like(feat), torch.zeros(B, T, device=dev))[0].float()
    okA = ~Fl[:, 1:]
    okA[:, :BURN] = False
    pw = ag.pawr_targets(feat, Rw, Fl, fresh, dead, o["pain"])
    if pw is not None:
        with ag.amp():
            terms["pot"] = ag.twohot.loss(ag.pot(feat[:, BURN:pw[0].shape[1]]), pw[0][:, BURN:]).mean()
            if not ag.wm_senses:
                terms["danger"] = F.mse_loss(ag.danger(feat[:, BURN:pw[0].shape[1]]).float().squeeze(-1), pw[5][:, BURN:])
    t_ac, stats = ac_terms(ag, feat, gfeat, gm, (feat, torch.nan_to_num(Gt), okG, okA & fresh, did, v_slow), pw=pw)
    if pw is not None:
        stats |= {"pawr_rows": sig(float(pw[2].float().mean())), "pawr_sd": sig(float(pw[3])), "pawr_A_mean": sig(float(pw[4][pw[2]].mean())) if pw[2].any() else None}
    terms |= t_ac
    if jb is not None and not ag.ps_wm:
        t_ps, s_ps, jb = ps_terms(ag, pl, None, seed, jb=jb)
        terms |= t_ps
        stats |= s_ps
    stats |= {"contrast_acc": sig(con_acc), "reach_acc": sig(rch_acc), "dyn_kl": sig(float(dyn.mean())), "dyn_below_free_bits": sig(float((dyn < 1.0).float().mean())),
              "r_pos": int((Rw > 0).sum()), "r_neg": int((Rw < 0).sum()), "V_slow_real": sig(float(v_slow[okG].mean())) if okG.any() else None, "G_real": sig(float(Gt[okG].mean())) if okG.any() else None}
    named = [(n, p) for n, p in ag.named_parameters() if p.requires_grad]
    owner = {n: next((g for g, mods in GROUPS.items() if n.split(".")[0] in mods), None) for n, _ in named}
    per, vec = {}, {}
    keys = list(terms)
    keys = [k for k in keys if terms[k].requires_grad]
    for j, k in enumerate(keys):
        gs = torch.autograd.grad(terms[k], [p for _, p in named], retain_graph=j < len(keys) - 1, allow_unused=True)
        gd = {n: g.float() for (n, _), g in zip(named, gs, strict=True) if g is not None}
        mods, lays = {}, {}
        for n, g in gd.items():
            s = float((g * g).sum())
            mods[n.split(".")[0]] = mods.get(n.split(".")[0], 0.0) + s
            lays[layer(n)] = lays.get(layer(n), 0.0) + s
        grp = next(g for g, ts in TERMS.items() if k in ts)
        per[k] = {"loss": sig(float(terms[k].detach())), "group": grp, "norm": sig(np.sqrt(sum(mods.values()))), "modules": {m_: sig(np.sqrt(v)) for m_, v in mods.items()},
                  "layers": {l_: sig(np.sqrt(v)) for l_, v in lays.items() if v > 0}, "outside_group": sig(np.sqrt(sum(v for m_, v in mods.items() if m_ not in GROUPS[grp])))}
        vec[k] = {n: g for n, g in gd.items() if owner[n] == grp}
        del gs, gd
    groups, tots = {}, {}
    for grp, ts in TERMS.items():
        ts = [t for t in ts if t in vec]
        if not ts:
            continue
        den = adam_denom(ag, opt, grp)
        names = sorted({n for t in ts for n in vec[t]})
        tot = {n: sum(vec[t][n] for t in ts if n in vec[t]) for n in names}
        nt = np.sqrt(sum(float((g * g).sum()) for g in tot.values()))
        rec = {"terms": ts, "total_norm": sig(nt), "clip": CLIP[grp], "clipped": bool(nt > CLIP[grp]), "share": {}, "proj": {}, "adam_share": {}, "adam_proj": {}}
        tt, ta = max(dot(tot, tot), 1e-30), max(dot(tot, tot, den), 1e-30) if den else None
        for t in ts:
            rec["share"][t] = sig(np.sqrt(dot(vec[t], vec[t]) / tt))
            rec["proj"][t] = sig(dot(vec[t], tot) / tt)
            if den:
                rec["adam_share"][t] = sig(np.sqrt(dot(vec[t], vec[t], den) / ta))
                rec["adam_proj"][t] = sig(dot(vec[t], tot, den) / ta)
        if den:
            mom = {n: den[n][1] for n in names if n in den}
            rec["cos_momentum"] = sig(dot(tot, mom) / max(np.sqrt(dot(tot, tot) * dot(mom, mom)), 1e-30))
        if grp == "actor":
            rec["cos"] = {f"{u}|{v}": sig(dot(vec[u], vec[v]) / max(np.sqrt(dot(vec[u], vec[u]) * dot(vec[v], vec[v])), 1e-30)) for i, u in enumerate(ts) for v in ts[i + 1:]}
        groups[grp] = rec
        tots[grp] = tot
    return {"terms": per, "groups": groups, "stats": stats}, tots, jb


@torch.no_grad()
def sense_eval(ag, pl, seed=0, ns=4):
    torch.manual_seed(seed)
    parts = pl["parts"]
    out = {"pool_parts": len(pl["kept"]), "pool_train_entries": int(len(pl["train"])), "pool_val_pairs": int(len(pl["val"])), "reserve": [parts[i]["name"] for i in pl["reserve"]], "tau": pl["tau"]}
    D, rho = {"train": [], "val": []}, []
    for i in [i for i in pl["kept"] if parts[i]["rev"]]:
        m = parts[i]["m"]
        ps = mheads(ag, mm(m["xs"]), mm(m["as"]), mm(m["fs"]), ns)[0]["ps"]
        ia, ib = np.array(mm(m["ia"])), np.array(mm(m["ib"]))
        for r in range(len(ia)):
            D["val" if r % 10 == 9 else "train"].append((ps[ia[r]] - ps[ib[r]], parts[i]["y"][r], parts[i]["ys"][r]))
        rs = parts[i]["rs"]
        if rs is not None and len(rs) == len(ps) and rs.std() > 0 and ps.std() > 0:
            rho.append(np.corrcoef(np.argsort(np.argsort(ps)), np.argsort(np.argsort(rs)))[0, 1])
    for k, v in D.items():
        if v:
            d, y, ys = (np.array(c, np.float32) for c in zip(*v, strict=True))
            out[f"review_{k}"] = {"pairs": len(d), "bce": sig(bce(d, y)), "acc": acc(d, y), "bce_seen": sig(bce(d, ys)), "acc_seen": acc(d, ys)}
    out["review_rank_corr_seen"] = sig(np.mean(rho)) if rho else None
    olds = np.array([(i, r) for i in pl["kept"] if not parts[i]["rev"] for r in range(len(parts[i]["y"]))], int).reshape(-1, 2)
    for nm, sel in (("old_val_first256", olds[olds[:, 1] % 10 == 9][:256]), ("old_train_512", olds[olds[:, 1] % 10 != 9][:512])):
        if len(sel):
            items = [pair(parts[i], r) for i, r in sel]
            pa = mheads(ag, np.stack([it[0] for it in items]), np.stack([it[1] for it in items]), np.stack([it[2] for it in items]), ns)[0]["ps"]
            pb = mheads(ag, np.stack([it[3] for it in items]), np.stack([it[4] for it in items]), np.stack([it[5] for it in items]), ns)[0]["ps"]
            y, ys = np.array([parts[i]["y"][r] for i, r in sel]), np.array([parts[i]["ys"][r] for i, r in sel])
            out[nm] = {"pairs": len(sel), "bce": sig(bce(pa - pb, y)), "acc": acc(pa - pb, y), "bce_seen": sig(bce(pa - pb, ys)), "acc_seen": acc(pa - pb, ys)}
    return out


@torch.no_grad()
def anchor_probe(ag, jdir, runs, zmaps, rep, rep_run, row_off, cap=600, seed=0, ns=4):
    torch.manual_seed(seed)
    rng, cand, check = np.random.default_rng(seed), [], {"chunks": 0, "label_match": 0, "replay_checked": 0, "replay_equal": 0}
    for run in runs:
        Z = zmaps[run]
        mg = json.load(open(Path(run) / "config.json")).get("judge_margin", 5.0) if (Path(run) / "config.json").exists() else 5.0
        for an in anchors(run):
            p = Path(jdir) / an["name"]
            if not p.exists():
                continue
            m = members(p)
            ia, ib, y = np.array(mm(m["ia"])), np.array(mm(m["ib"])), np.array(mm(m["y"]))
            pr = an["terra"]
            ok = m["xs"][3][0] == len(pr) and bool((np.where(pr[ia] - pr[ib] > mg, 1.0, np.where(pr[ib] - pr[ia] > mg, 0.0, 0.5)) == y).all())
            check["chunks"] += 1
            check["label_match"] += int(ok)
            if not ok:
                continue
            if run == rep_run and an["off"] == row_off and check["replay_checked"] < 200:
                xs = mm(m["xs"])
                for q, k in enumerate(an["ticks"]):
                    row = int(k) + an["off"]
                    if rep.t - rep.c <= row - 31 and row < rep.t and check["replay_checked"] < 200:
                        check["replay_checked"] += 1
                        check["replay_equal"] += int(np.array_equal(xs[q, -1], rep.x[row % rep.c, an["body"]]) and np.array_equal(xs[q, 0], rep.x[(row - 31) % rep.c, an["body"]]))
            zz = Z[np.clip(an["ticks"] - 1, 0, len(Z) - 1), an["body"]]
            for q in range(len(pr)):
                cand.append((str(p), q, int(zz[q]), float(pr[q]), Path(run).name, an["key"], an["body"], int(an["ticks"][q])))
    by = {}
    for c in cand:
        by.setdefault(c[2], []).append(c)
    sel = []
    for zk, lst in sorted(by.items()):
        sel += lst if ZONES[zk] in ("climb", "slope", "foot") or len(lst) <= cap else [lst[i] for i in sorted(rng.permutation(len(lst))[:cap])]
    if not sel:
        return {"check": check}
    cache, parts = {}, []
    for j in range(0, len(sel), 256):
        w = [[np.array(mm(cache.setdefault(c[0], members(c[0]))[key])[c[1]]) for key in ("xs", "as", "fs")] for c in sel[j:j + 256]]
        parts.append(mheads(ag, *(np.stack([x[q] for x in w]) for q in range(3)), ns))
    H = {k: np.concatenate([q[0][k] for q in parts]) for k in parts[0][0]}
    b = np.concatenate([q[2] for q in parts])
    zk = np.array([c[2] for c in sel])
    terra = np.array([c[3] for c in sel])
    out = {"check": check, "zones": {}}
    for k in sorted(set(zk.tolist())):
        msk = zk == k
        out["zones"][ZONES[k]] = {"n": int(msk.sum()), "of": len(by[k]), "terra": sig(terra[msk].mean()), "terra_median": sig(np.median(terra[msk])), "ps_median": sig(np.median(H["ps"][msk])),
                                  **{h: sig(np.nanmean(H[h][msk])) for h in ("ps", "v_ext", "outcome", "rew", "ent")}, "press": dict(zip(BUTTONS7, b[msk].mean(0).round(4).tolist(), strict=True))}
    top, low = zk == ZONES.index("climb"), np.isin(zk, [ZONES.index("foot"), ZONES.index("base")])
    if top.any() and low.any():
        out["frontier_gap"] = {h: sig(np.median(v[top]) - np.median(v[low])) for h, v in (("ps", H["ps"]), ("outcome", H["outcome"]), ("v_ext", H["v_ext"]), ("terra", terra))} | {"climb": int(top.sum()), "foot_base": int(low.sum())}
    rk = lambda v: np.argsort(np.argsort(v))
    out["rank_corr_sense_terra"] = sig(np.corrcoef(rk(H["ps"]), rk(terra))[0, 1])
    out["rank_corr_outcome_terra"] = sig(np.corrcoef(rk(H["outcome"]), rk(terra))[0, 1])
    out["auc"] = {f"{u}>{v}": {h: auc(H[h][zk == ZONES.index(u)], H[h][zk == ZONES.index(v)]) for h in ("ps", "v_ext", "outcome")} | {"terra": auc(terra[zk == ZONES.index(u)], terra[zk == ZONES.index(v)])}
                  for u, v in PAIRS if (zk == ZONES.index(u)).any() and (zk == ZONES.index(v)).any()}
    out["frontier"] = [{"run": c[4], "review": c[5], "body": c[6], "tick": c[7], "zone": ZONES[c[2]], "terra": c[3], "ps": sig(H["ps"][j]), "v_ext": sig(H["v_ext"][j]), "outcome": sig(H["outcome"][j])}
                       for j, c in enumerate(sel) if ZONES[c[2]] in ("climb", "slope")]
    return out


@torch.no_grad()
def sweep(ag, rep, L=256, seed=0):
    torch.manual_seed(seed)
    dev, c, n = ag.dev, rep.c, rep.n
    rows = np.arange(max(0, rep.t - c), rep.t)
    R = len(rows)
    S = {k: np.full((R, n), np.nan, np.float32) for k in HEADS}
    S["press"], S["stick"] = np.zeros((R, n, 7), np.float16), np.zeros((R, n, STICK), np.float16)
    h, z = torch.zeros(n, ag.rssm.deter, device=dev), torch.zeros(n, ag.rssm.stoch * ag.rssm.classes, device=dev)
    A, Fl = rep.s["a"], rep.s["f"]
    nxt = A[np.minimum(rows + 1, rep.t - 1) % c]
    SC = rep.s.get("sc") if ag.use_sc else None
    for j0 in range(0, R, L):
        j1 = min(R, j0 + L)
        k = rows[j0:j1] % c
        X, Ab, Fb = torch.as_tensor(rep.slots(k), device=dev), onehot(torch.as_tensor(A[k], device=dev)), torch.as_tensor(Fl[k], device=dev)
        Sc = None if SC is None else torch.as_tensor(SC[k], device=dev, dtype=torch.float32)
        hs, zs = [], []
        with ag.amp():
            e = torch.cat([ag.embed(X[i:i + 64], None if Sc is None else Sc[i:i + 64]) for i in range(0, len(X), 64)])
            for i in range(len(X)):
                m = (~Fb[i]).float()[:, None]
                h = ag.rssm.step(h * m, z * m, Ab[i] * m)
                z = ag.rssm.sample(ag.rssm.post(h, e[i]))
                hs.append(h)
                zs.append(z)
        out, p, b = heads(ag, torch.cat([torch.stack(hs), torch.stack(zs)], -1).float().flatten(0, 1), torch.as_tensor(nxt[j0:j1], device=dev).flatten(0, 1))
        for key in HEADS:
            S[key][j0:j1] = out[key].reshape(j1 - j0, n)
        S["press"][j0:j1], S["stick"][j0:j1] = b.reshape(j1 - j0, n, 7), p.reshape(j1 - j0, n, STICK)
    S["disag"][-1] = np.nan
    return rows, S


def silw(S, G):
    return np.where(np.isfinite(G), np.clip(G - S["v_slow"], 0.0, 2.0) * (G > 0), np.nan)


def zone_stats(Zr, S, G, ok, r, dead, f):
    sil = silw(S, G)
    out = {}
    for k, nm in enumerate(ZONES):
        m = (Zr == k) & ok
        if not m.any():
            continue
        g, sw = G[m][np.isfinite(G[m])], sil[m][np.isfinite(sil[m])]
        st = S["stick"][m].astype(np.float32).mean(0)
        out[nm] = {"n": int(m.sum()), "bodies": int(m.any(0).sum()), **{h: sig(np.nanmean(S[h][m])) for h in HEADS}, "ps_q10_50_90": np.nanpercentile(S["ps"][m], [10, 50, 90]).round(3).tolist(),
                   "pay_pos_per_1k": sig(1000 * r[m & (r > 0) & ~dead].sum() / m.sum()), "pay_neg_per_1k": sig(1000 * r[m & (r < 0) & ~dead].sum() / m.sum()),
                   "deaths_per_1k": sig(1000 * (m & dead).sum() / m.sum()), "forfeit_per_1k": sig(1000 * r[m & dead].sum() / m.sum()),
                   "G": sig(g.mean()) if len(g) else None, "G_rows": int(len(g)), "sil_w": sig(sw.mean()) if len(sw) else None, "sil_pos": sig((sw > 0).mean()) if len(sw) else None,
                   "press": dict(zip(BUTTONS7, S["press"][m].astype(np.float32).mean(0).round(4).tolist(), strict=True)), "stick_top3": [[int(i), round(float(st[i]), 4)] for i in np.argsort(-st)[:3]]}
    seg = np.cumsum(f | np.vstack([np.zeros((1, r.shape[1]), bool), dead[:-1]]), 0)
    js, bs = np.nonzero(dead & ok)
    back = np.maximum(js - 50, 0)
    keep = seg[back, bs] == seg[js, bs]
    zd = np.bincount(Zr[back[keep], bs[keep]], minlength=len(ZONES))
    for k, nm in enumerate(ZONES):
        if nm in out:
            out[nm]["deaths_5s_later"] = int(zd[k])
    aucs, rs = {}, np.random.default_rng(0)
    for u, v in PAIRS:
        mu, mv = (Zr == ZONES.index(u)) & ok, (Zr == ZONES.index(v)) & ok
        if mu.any() and mv.any():
            aucs[f"{u}>{v}"] = {h: auc(*(x[rs.permutation(len(x))[:20000]] for x in (S[h][mu], S[h][mv]))) for h in ("ps", "v_ext", "outcome")}
    return out, aucs


def danger_read(S, rows, run, off, ok):
    D = telemetry(run)
    hp, lv, act = D["health"].astype(np.int64), D["level"], D["action"].astype(np.int64)
    w = np.where((act != 0) & (hp >= 0x100), np.minimum(hp >> 8, 8), -1)
    fall = np.zeros(w.shape, np.int64)
    fall[1:] = (w[1:] >= 0) & (w[:-1] >= 0) & (lv[1:] == lv[:-1]) & (w[1:] < w[:-1])
    cf = np.vstack([np.zeros((1, w.shape[1]), np.int64), fall.cumsum(0)])
    gone = np.vstack([np.zeros((1, w.shape[1]), np.int64), (w < 0).cumsum(0)])
    T = len(w)
    t = np.clip(rows - off - 1, 0, T - 42)
    v = ((rows - off - 1) >= 0) & ((rows - off - 1) < T - 42)
    win = lambda c, lo, hi: c[t + hi + 1] - c[t + lo + 1]
    pre = v[:, None] & (win(cf, 5, 25) > 0) & (win(cf, 0, 4) == 0) & (win(gone, 0, 25) == 0) & ok
    calm = v[:, None] & (win(cf, 0, 40) == 0) & (win(gone, 0, 40) == 0) & ok
    out, rs = {"prehit": int(pre.sum()), "calm": int(calm.sum())}, np.random.default_rng(0)
    for h in ("danger", "v_ext", "pot", "outcome", "pain_h", "cont_h"):
        a_, b_ = S[h][calm], S[h][pre]
        a_, b_ = a_[np.isfinite(a_)], b_[np.isfinite(b_)]
        out[f"{h}_auc_calm_over_prehit"] = sig(auc(a_[rs.permutation(len(a_))[:50000]], b_[rs.permutation(len(b_))[:50000]])) if len(a_) and len(b_) else None
        out[f"{h}_prehit_minus_calm"] = sig(float(np.nanmean(b_) - np.nanmean(a_))) if len(a_) and len(b_) else None
    return out


def sense_read(S, rep, rows, ok, lead=(5, 25)):
    k = rows % rep.c
    R, n = len(rows), rep.n
    pain = rep.s["pain"][k] < 0 if "pain" in rep.s else np.zeros((R, n), bool)
    dead = rep.s["dead"][k]
    out, rs = {"pain_rows": int((pain & ok).sum()), "death_rows": int((dead & ok).sum())}, np.random.default_rng(0)

    def ahead(ev, lo, hi):
        c = np.vstack([np.zeros((1, n), np.int64), ev.cumsum(0)])
        t = np.arange(R)
        a_, b_ = np.clip(t + lo, 0, R), np.clip(t + hi + 1, 0, R)
        return (c[b_] - c[a_]) > 0
    calm = ~ahead(pain | dead, 0, 60) & ok
    for nm, ev in (("pain", pain), ("death", dead)):
        pre = ahead(ev, *lead) & ~ahead(ev, 0, lead[0] - 1) & ok
        at = ev & ok
        rec = {"pre_rows": int(pre.sum()), "calm_rows": int(calm.sum())}
        for h in ("danger", "pain_h", "cont_h", "v_ext", "outcome"):
            if h not in S:
                continue
            c_, p_, a_ = S[h][calm], S[h][pre], S[h][at]
            c_, p_, a_ = c_[np.isfinite(c_)], p_[np.isfinite(p_)], a_[np.isfinite(a_)]
            c_ = c_[rs.permutation(len(c_))[:50000]]
            rec[f"{h}_auc_calm_over_pre"] = sig(auc(c_, p_[rs.permutation(len(p_))[:50000]])) if len(c_) and len(p_) else None
            rec[f"{h}_auc_calm_over_at"] = sig(auc(c_, a_)) if len(c_) and len(a_) else None
        out[nm] = rec
    return out


@torch.no_grad()
def imag_drift(ag, rep, S, rows, ok, seed=0, N=512, H=None):
    H = H or ag.Hz
    rng = np.random.default_rng([seed, 17])
    batch = rep.batch(rng, N, 32 + ag.burn_in)
    o = ag.unpack(batch)
    torch.manual_seed(seed + 3)
    with ag.amp():
        h, z, _, _ = ag.observe_seq(o["xa"], o["aa"], o["fa"], o["h0"], o["z0"], o["burn"], o["sca"])
        h, z = h[:, -1].float(), z[:, -1].float()
        g0, m0 = torch.zeros(N, ag.feat, device=ag.dev), torch.zeros(N, device=ag.dev)
        ps = [ag.ps(torch.cat([h, z], -1)).float().squeeze(-1)]
        for _ in range(H):
            a = sample(ag.actor(torch.cat([h, z], -1), g0, m0))
            h = ag.rssm.step(h, z, onehot(a))
            z = ag.rssm.sample(ag.rssm.prior(h))
            ps.append(ag.ps(torch.cat([h, z], -1)).float().squeeze(-1))
    P = torch.stack(ps).cpu().numpy()
    di = np.abs(np.diff(P, axis=0))
    k = rows % rep.c
    seg = np.cumsum(rep.s["f"][k] | rep.s["dead"][k], 0)
    dr = np.abs(np.diff(S["ps"], axis=0))
    same = (seg[1:] == seg[:-1]) & ok[1:] & ok[:-1] & np.isfinite(dr)
    dr = dr[same]
    top = P[0] >= np.quantile(P[0], 0.9)
    q = lambda v: [sig(float(np.quantile(v, x))) for x in (0.5, 0.9, 0.99)] if len(v) else None
    return {"starts": N, "steps": H, "imag_step_q50_q90_q99": q(di.ravel()), "real_step_q50_q90_q99": q(dr), "imag_share_above_1": sig(float((di > 1).mean())),
            "real_share_above_1": sig(float((dr > 1).mean())) if len(dr) else None, "imag_path_change_mean": sig(float((P[-1] - P[0]).mean())),
            "top_decile_imag_share_above_1": sig(float((di[:, top] > 1).mean())) if top.any() else None, "top_decile_imag_path_change_mean": sig(float((P[-1] - P[0])[top].mean())) if top.any() else None}


def credit(S, r, dead, f, G, ok):
    R, n = r.shape
    seg = np.cumsum(f | np.vstack([np.zeros((1, n), bool), dead[:-1]]), 0)
    o15 = np.full((R, n), np.nan, np.float32)
    o15[:-15] = np.where(seg[15:] == seg[:-15], S["outcome"][15:] - S["outcome"][:-15], np.nan)
    series = (("v_ext", S["v_ext"]), ("outcome", S["outcome"]), ("G", G), ("ps", S["ps"]), ("sil_w", silw(S, G)), ("outcome_15", o15), ("danger", S["danger"]))
    out = {"offsets": OFFS.tolist(), "baseline": {k: sig(np.nanmean(np.where(ok, A, np.nan))) for k, A in series}}
    for nm, ev in (("pos", (r > 0) & ~dead), ("neg", (r < 0) & ~dead), ("death", dead)):
        js, bs = np.nonzero(ev & ok)
        rec = {"events": int(len(js)), "bodies": int(len(set(bs.tolist())))}
        for key, A in series:
            curve, cnt = [], []
            for o in OFFS:
                j2 = js + o
                jc = np.clip(j2, 0, R - 1)
                dseg = seg[jc, bs] - seg[js, bs]
                good = (j2 >= 0) & (j2 < R) & ok[jc, bs] & ((dseg == 0) if (o <= 0 or nm != "death") else (dseg <= 1))
                v = A[jc, bs][good]
                v = v[np.isfinite(v)]
                curve.append(sig(v.mean()) if len(v) else None)
                cnt.append(int(len(v)))
            rec[key] = curve
        rec["count_G"] = cnt
        out[nm] = rec
    same1 = (seg[1:] == seg[:-1]) & ok[1:] & ok[:-1]
    pays = {"all": r, "pos": np.where((r > 0) & ~dead, r, 0.0), "death": np.where(dead, r, 0.0)}
    corr = {}
    for key in ("v_ext", "outcome"):
        V = S[key]
        dV = V[1:] - V[:-1]
        mu, sd = np.nanmean(dV[same1]), np.nanstd(dV[same1])
        rec = {}
        for k in LAGS:
            valid = same1[:R - k] & (seg[k:] == seg[:R - k]) & ok[k:] & np.isfinite(dV[:R - k])
            x = dV[:R - k][valid]
            row = {}
            for pn, P in pays.items():
                y = P[k:][valid]
                row[pn] = sig(np.corrcoef(x, y)[0, 1]) if y.std() > 0 and x.std() > 0 else None
            for pn, P in (("pos", pays["pos"] > 0), ("death", dead)):
                hit = P[k:][valid]
                row[f"trig_{pn}_sd"] = sig((x[hit].mean() - mu) / sd) if hit.any() and sd > 0 else None
            rec[str(k)] = row
        corr[key] = rec
    out["corr_dV_pay"] = corr
    okg = ok & np.isfinite(G)
    out["corr_with_G"] = {k: sig(np.corrcoef(S[k][okg], G[okg])[0, 1]) for k in ("v_ext", "v_slow", "outcome", "ps")} if okg.sum() > 2 else {}
    return out


def contact_sheet(path, run, rows, off, Zr, S, ok, per=6, seed=0):
    files = sorted(Path(run).glob("frames/f*.npz"))
    if not files:
        return
    starts = np.array([int(p.stem[1:]) for p in files])
    rng, tiles = np.random.default_rng(seed), []
    for k, nm in enumerate(ZONES):
        idx = np.argwhere((Zr == k) & ok & ((rows - off - 1) % 10 == 0)[:, None])
        if not len(idx):
            continue
        line = []
        for j, i in idx[rng.permutation(len(idx))[:per]]:
            tick = int(rows[j] - off - 1)
            fi = int(np.searchsorted(starts, tick, side="right") - 1)
            if fi < 0:
                continue
            with np.load(files[fi]) as zf:
                q = np.flatnonzero((zf["tick"] == tick) & (zf["body"] == i))
                if not len(q):
                    continue
                img = cv2.imdecode(zf["jpg"][zf["off"][q[0]]:zf["off"][q[0] + 1]], cv2.IMREAD_COLOR)
            cv2.putText(img, f"{nm} b{i} t{tick}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(img, f"ps {S['ps'][j, i]:.2f} V {S['v_ext'][j, i]:.2f} out {S['outcome'][j, i]:.2f}", (4, 186), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            line.append(img)
        if line:
            tiles.append(np.concatenate(line + [np.zeros_like(line[0])] * (per - len(line)), 1))
    if tiles:
        cv2.imwrite(str(path), np.concatenate(tiles, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])


def flags(res):
    out = [f"MIRROR STALE for {k}: surgery's split no longer reproduces Squirrel's own gradient (cos {v['cos']}, norms {v['norm_mirror']} vs {v['norm_real']})"
           for k, v in res.get("verify", {}).items() if (v["cos"] or 0) < 0.999 or abs((v["norm_mirror"] or 0) / max(v["norm_real"] or 1e-12, 1e-12) - 1) > 0.01]
    W = res["weights"]
    if res.get("prev"):
        for m_, v in W["modules"].items():
            if m_ in ("slow",) or v["rel_update"] is None:
                continue
            if v["rel_update"] < 1e-5:
                out.append(f"IDLE module {m_}: relative update {v['rel_update']} since --prev")
        for l_, v in W["layers"].items():
            if v["rel_update"] is not None and v["rel_update"] < 1e-6 and l_.split(".")[0] != "slow":
                out.append(f"IDLE layer {l_}: relative update {v['rel_update']}")
    for l_, v in res["activations"].items():
        if (v["dead"] or 0) > 0.1:
            out.append(f"DEAD units {l_}: {v['dead']:.0%} of {v['units']}")
        if (v["saturated"] or 0) > 0.1:
            out.append(f"SATURATED units {l_}: {v['saturated']:.0%} of {v['units']} with |silu'| < 0.05 on 99% of the probe")
    R_ = res["rssm"]
    if R_["z_classes_used_mean"] < 4:
        out.append(f"RSSM latents collapsed: {R_['z_classes_used_mean']} classes used per latent")
    if R_["action_effect_kl"] < 1e-3:
        out.append(f"RSSM ignores the action: action effect KL {R_['action_effect_kl']}")
    if R_["h_saturated"] > 0.1:
        out.append(f"RSSM h saturated in {R_['h_saturated']:.0%} of units")
    g = res.get("grads")
    if g:
        for k, v in g["terms"].items():
            if not v["norm"]:
                out.append(f"NO GRADIENT from term {k} (loss {v['loss']})")
        a = g["groups"].get("actor", {})
        ap = a.get("adam_proj") or a.get("proj") or {}
        if ap and (ap.get("actor_ext") or 0) < 0.2:
            out.append(f"ACTOR barely moved by the extrinsic advantage: its projection share {ap.get('actor_ext')} (adam metric), sil {ap.get('sil')}, entropy {ap.get('actor_ent')}")
        s = g["stats"]
        if s.get("r_ext_max") is not None and abs(s["r_ext_max"]) < 0.05:
            out.append(f"REWARD head silent in imagination (max {s['r_ext_max']}): the extrinsic return is the outcome-head bootstrap alone")
        for grp, v in g["groups"].items():
            if v.get("cos_momentum") is not None and v["cos_momentum"] < -0.25:
                out.append(f"GRADIENT of {grp} points against its Adam momentum (cos {v['cos_momentum']}) on this batch")
            if v.get("clipped"):
                out.append(f"GRADIENT of {grp} clipped: total norm {v['total_norm']} > {v['clip']}")
    sense = res.get("sense", {})
    rv = sense.get("review_val", {})
    if rv and (rv.get("acc") or 0) < 0.65:
        out.append(f"SENSE fits Terra's held-out review pairs poorly: acc {rv.get('acc')} (bce {rv.get('bce')})")
    an = res.get("anchors", {}).get("zones", {})
    for top in ("climb", "slope"):
        if top in an and "foot" in an and an[top]["terra"] > an["foot"]["terra"] and an[top]["ps"] <= an["foot"]["ps"]:
            out.append(f"SENSE does not pay the frontier: Terra {top} {an[top]['terra']} > foot {an['foot']['terra']} but sense {an[top]['ps']} <= {an['foot']['ps']}")
    for top in ("climb", "slope"):
        if top in an and "foot" in an and an[top]["outcome"] is not None and an[top]["outcome"] <= an["foot"]["outcome"]:
            out.append(f"OUTCOME head values the {top} no higher than the foot: {an[top]['outcome']} vs {an['foot']['outcome']}")
    for ev, rec in res.get("senses", {}).items():
        if not isinstance(rec, dict):
            continue
        for h in ("danger", "pain_h", "cont_h"):
            v = rec.get(f"{h}_auc_calm_over_pre")
            if v is not None and abs(v - 0.5) < 0.1 and rec.get("pre_rows", 0) >= 20:
                out.append(f"SENSE {h} does not anticipate {ev}: AUC {v} on {rec['pre_rows']} rows 0.5-2.5 s before")
    dr = res.get("imag_drift", {})
    if dr.get("imag_share_above_1") is not None and dr.get("real_share_above_1") and dr["imag_share_above_1"] > 5 * dr["real_share_above_1"]:
        out.append(f"IMAGINATION drifts: {dr['imag_share_above_1']} of imagined steps move the progress sense by more than 1 against {dr['real_share_above_1']} of real ticks")
    cr = res.get("credit", {})
    cg = cr.get("corr_with_G", {}).get("v_ext")
    if cg is not None and cg < 0.3:
        out.append(f"CREDIT: the critic does not track the exact return (corr {cg})")
    pos = cr.get("pos")
    if pos and pos["events"]:
        pre = [v for o, v in zip(OFFS.tolist(), pos["outcome_15"], strict=True) if -60 <= o <= -15 and v is not None]
        if pre and np.mean(pre) <= 0:
            out.append(f"CREDIT: the outcome head does not rise over the 15-tick imagination horizon before positive payments (mean change {np.mean(pre):.3f} at -60..-15): imagination cannot credit the decisions that led to them")
    return out


def first_off(run):
    p = Path(run) / "judge.jsonl"
    line = open(p).readline() if p.exists() else ""
    return json.loads(line)["row_off"] if line.strip() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prev")
    ap.add_argument("--replay", required=True)
    ap.add_argument("--row-off", type=int)
    ap.add_argument("--telem-run", default="", help="comma-separated runs: the first is the replay's own run (zones of replay rows); every run tags its own judged anchors")
    ap.add_argument("--judged")
    ap.add_argument("--judged-cap", type=int)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--grad", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--burn", type=int, default=300)
    ap.add_argument("--sheet", default="")
    ap.add_argument("--batch-rows", default="", help="a .npy of (replay row, body) sequence starts for the gradient batch, e.g. chosen by evaluation-only zone; default random rows")
    a = ap.parse_args()
    t0, T = time.time(), {}
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    rep = Rep(a.replay)
    runs = [r for r in a.telem_run.split(",") if r]
    conf = json.load(open(Path(runs[0]) / "config.json")) if runs and (Path(runs[0]) / "config.json").exists() else {}
    row_off = a.row_off if a.row_off is not None else first_off(runs[0]) if runs else None
    meta = json.load(open(Path(runs[0]) / "meta.json")) if runs and (Path(runs[0]) / "meta.json").exists() else {}
    if row_off is None and meta:
        row_off = rep.t - meta["ticks"]
    s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg, opt = s["cfg"], s.get("opt")
    ag = load(a.ckpt, rep.n, device=a.device, learn=False, replay=False, batch=cfg.get("B"), seq=cfg.get("T"), horizon=cfg.get("Hz"), eta=cfg.get("eta"), gamma=cfg.get("gamma"), lam=cfg.get("lam"))
    del s
    torch.manual_seed(a.seed)
    h0 = state_hash(ag)
    res = {"ckpt": a.ckpt, "prev": a.prev, "replay": a.replay, "replay_t": rep.t, "replay_rows": rep.c, "bodies": rep.n, "row_off": row_off,
           "row_off_check": (rep.t - meta["ticks"] == row_off) if meta and row_off is not None else None, "updates": ag.updates, "cfg": cfg, "telem_runs": runs, "judged": a.judged}
    prev = torch.load(a.prev, map_location="cpu", weights_only=False)["model"] if a.prev else None
    res["weights"] = weights(ag, prev)
    del prev
    T["weights"] = time.time() - t0
    batch = rep.batch(np.random.default_rng(a.seed), ag.B, ag.T + ag.burn_in, np.load(a.batch_rows) if a.batch_rows else None)
    res["batch"] = {"B": ag.B, "T": ag.T, "burn_in": ag.burn_in, "r_pos": int((batch[2] > 0).sum()), "r_neg": int((batch[2] < 0).sum()), "first": int(batch[3].sum()), "G_finite": int(np.isfinite(batch[4]).sum()),
                    "held": int(batch[5].sum()), "stored_starts": float((batch[10] >= 0).all(-1).mean()) if len(batch) > 10 else None}
    res["activations"], res["rssm"] = activations(ag, batch[0], batch[1], batch[3], batch[8] if len(batch) > 8 and ag.use_sc else None)
    T["activations"] = time.time() - t0
    seen, reserve = conf.get("seed") if conf.get("judged_shuffle") else None, []
    if conf.get("judged_front") and (Path(runs[0]) / "learn.jsonl").exists():
        for line in open(Path(runs[0]) / "learn.jsonl"):
            row = json.loads(line)
            if "reserve_chunks" in row and row.get("updates", 0) <= ag.updates:
                reserve = row["reserve_chunks"]
    pl = pool(a.judged, a.judged_cap if a.judged_cap is not None else conf.get("judged_cap", 200), seen, conf.get("ps_tau") or 0.0, reserve, conf.get("judged_share") or 0.0) if a.judged else None
    if a.grad:
        res["grads"], tots, jb = gradients(ag, batch, opt, pl, a.seed)
        T["grads"] = time.time() - t0
        res["verify"] = verify(ag, batch, tots, jb, a.seed)
        del tots
        torch.cuda.empty_cache()
        T["verify"] = time.time() - t0
    if pl is not None:
        res["sense"] = sense_eval(ag, pl, a.seed) | {"labels_permuted_for_training": seen is not None}
        T["sense"] = time.time() - t0
    zmaps = {r: zones_of(r) for r in runs if (Path(r) / "telem").exists()}
    if a.judged and runs:
        res["anchors"] = anchor_probe(ag, a.judged, [r for r in runs if r in zmaps and (Path(r) / "judge.jsonl").exists()], zmaps, rep, runs[0], row_off, seed=a.seed)
        T["anchors"] = time.time() - t0
    rows, S = sweep(ag, rep, seed=a.seed)
    T["sweep"] = time.time() - t0
    k = rows % rep.c
    r, dead, f, G = rep.s["r"][k], rep.s["dead"][k], rep.s["f"][k], np.where((rows < rep.t - MC_H)[:, None], rep.s["G"][k], np.nan)
    ok = np.zeros(r.shape, bool)
    ok[a.burn:] = True
    offs = {u: row_off if j == 0 else first_off(u) for j, u in enumerate(runs)}
    if runs and runs[0] in zmaps and row_off is not None:
        Zr = np.full((len(rows), rep.n), ZONES.index("none"), np.int8)
        for u in reversed([u for u in runs if u in zmaps and offs[u] is not None]):
            ti = rows - offs[u] - 1
            v = (ti >= 0) & (ti < len(zmaps[u]))
            Zr[v] = zmaps[u][ti[v]]
        res["zone_rows_by_run"] = {Path(u).name: int(((rows - offs[u] - 1 >= 0) & (rows - offs[u] - 1 < len(zmaps[u]))).sum()) for u in runs if u in zmaps and offs[u] is not None}
        res["zones"], res["zone_auc"] = zone_stats(Zr, S, G, ok, r, dead, f)
        res["danger_read"] = danger_read(S, rows, runs[0], row_off, ok)
        if a.sheet:
            contact_sheet(a.sheet, runs[0], rows, row_off, Zr, S, ok, seed=a.seed)
    res["credit"] = credit(S, r, dead, f, G, ok)
    res["senses"] = sense_read(S, rep, rows, ok)
    res["imag_drift"] = imag_drift(ag, rep, S, rows, ok, a.seed)
    T["senses"] = time.time() - t0
    res["sweep"] = {"rows": int(len(rows)), "burn": a.burn, "ticks": [int(rows[0] - (row_off or 0)), int(rows[-1] - (row_off or 0))], "payments_pos": int(((r > 0) & ~dead & ok).sum()),
                    "payments_neg": int(((r < 0) & ~dead & ok).sum()), "deaths": int((dead & ok).sum()), "restarts": int((f & ok).sum()),
                    **{f"{h}_mean": sig(np.nanmean(S[h][ok])) for h in HEADS}, "press": dict(zip(BUTTONS7, S["press"][ok].astype(np.float32).mean(0).round(4).tolist(), strict=True))}
    h1 = state_hash(ag)
    res["state_hash"], res["unchanged"] = h0, h0 == h1
    if h0 != h1:
        raise RuntimeError("model state changed during surgery")
    res["flags"] = flags(res)
    res["seconds"] = {k: round(v, 1) for k, v in T.items()} | {"total": round(time.time() - t0, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"out": a.out, "updates": res["updates"], "unchanged": res["unchanged"], "seconds": res["seconds"]}))
    for fl in res["flags"]:
        print("FLAG", fl)


if __name__ == "__main__":
    main()
