import inspect
import json
import math
from pathlib import Path

import numpy as np
import torch

from couch.agent.motor import H

ROW = np.dtype([("tick", "<i4"), ("i", "<i2"), ("flag", "u1"), ("allow", "u1"), ("cell", "u1"), ("gx", "<f2"), ("gy", "<f2"), ("sum", "<i8")])
FORCED, XP, COMMIT, ACTIVE, CONTROL, PV, PROP, WAIT = 1, 2, 4, 8, 16, 32, 64, 128
GAMMA, PX = 0.995, 30.0
DELAYS = (0, 5, 10, 20, 30, 50)
TROW = np.dtype([("tick", "<i4"), ("i", "<i2"), ("d", "u1"), ("hold", "u1"), ("gain", "<f4")])
EK, AVATAR, ENEMY, ES, ASZ = (5, 10, 20, 30, 50), 1, 2, 6.0, (16.0, 24.0)
KSW = (5, 10, 20, 30, 50, 100, 150)


def paths(m, s0, b, ent, n):
    x, v = ent[..., 2:4].float(), ent[..., 6:8].float()
    k = torch.tensor((0,) + EK, device=ent.device, dtype=torch.float32)
    f = getattr(m, "ent_ahead", None)
    kn = torch.cat([x[:, None], f(s0, b, ent).float()], 1) if f is not None else x[:, None] + k[None, :, None, None] * v[:, None]
    t = torch.arange(1, n + 1, device=ent.device, dtype=torch.float32)
    i = torch.searchsorted(k, t).clamp(1, len(k) - 1)
    return kn[:, i - 1] + ((t - k[i - 1]) / (k[i] - k[i - 1]))[None, :, None, None] * (kn[:, i] - kn[:, i - 1])


def scene(m, s0, b, ent, tgt, top, n):
    ent, tgt = ent.float(), torch.as_tensor(tgt, device=ent.device)
    av = (ent[..., 1] == AVATAR) & (ent[..., 10] > 0)
    asz = torch.where(av.any(1)[:, None], (ent[..., 4:6] * av[..., None]).sum(1) / av.sum(1).clamp_min(1)[:, None], torch.tensor(ASZ, device=ent.device))
    on = (ent[..., 0] == tgt[:, None].float()) & (tgt[:, None] > 0)
    live = ((ent[..., 1] == ENEMY) & ~on).float() * ent[..., 9].clamp(0, 1)
    return {"E": paths(m, s0, b, ent, n), "sz": ent[..., 4:6], "asz": asz, "live": live, "tgt": torch.where(on.any(1), on.float().argmax(1), -1), "top": torch.as_tensor(top, device=ent.device, dtype=torch.bool)}


def touch(av, E, s):
    B, x = len(av), [1] * (av.dim() - 2)
    sz, asz, live = s["sz"].view(B, *x, -1, 2), s["asz"].view(B, *x, 1, 2), s["live"].view(B, *x, -1)
    d = av[..., None, :] - E
    d = torch.stack([d[..., 0], d[..., 1] - asz[..., 1] / 2], -1)
    return (torch.sigmoid(-((d.abs() - (sz + asz) / 2).amax(-1)) / ES) * live).amax(-1)


def aim(E, s, g):
    B, x = len(E), [1] * (E.dim() - 3)
    t = s["tgt"].clamp_min(0).view(B, *x, 1, 1).expand(*E.shape[:-2], 1, 2)
    c = E.gather(-2, t)[..., 0, :]
    c = torch.stack([c[..., 0], c[..., 1] - (s["top"].float() * s["sz"][torch.arange(B, device=E.device), s["tgt"].clamp_min(0), 1] / 2).view(B, *x)], -1)
    return torch.where((s["tgt"] >= 0).view(B, *x, 1), c, g)


def over(feet, air, s, E):
    B = len(feet)
    j, ar = s["tgt"].clamp_min(0), torch.arange(B, device=feet.device)
    c, sz = E[ar, j], s["sz"][ar, j]
    top = c[:, 1] - sz[:, 1] / 2
    return (s["tgt"] >= 0) & s["top"] & (air > 0.5) & ((feet[:, 0] - c[:, 0]).abs() <= sz[:, 0] / 2) & (feet[:, 1] <= top + sz[:, 1] / 4) & (feet[:, 1] >= top - 2 * s["asz"][:, 1])


def auc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, bool)
    if y.all() or not y.any():
        return float("nan")
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    r = np.empty(len(p))
    r[np.argsort(p, kind="stable")] = np.arange(1, len(p) + 1)
    r = (np.bincount(inv, r) / cnt)[inv]
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def family(nact):
    sec = [(-1, 0)] + [(b, g) for b in range(nact) for g in (0, 2)]
    return np.array([(b, h, s, g, o, r) for b in range(nact) for h in (1, 2, 3, 5) for s, g in sec for o in (-1, 0, 1) for r in (0, 3)], np.int64)


def temper(s, cap=0.5):
    s = np.asarray(s, np.float64)
    p = lambda t: np.exp((s - s.max()) / t) / np.exp((s - s.max()) / t).sum()
    lo, hi = 1e-3, 1e4
    if p(lo).max() <= cap:
        return lo, p(lo)
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if p(mid).max() > cap else (lo, mid)
    return hi, p(hi)


def worth(out, m):
    u, hit, fade = out["u"], out["hit"].amax(-1), out["fade"].amax(-1)
    hz = out["hz"] * torch.as_tensor([float(x > 0) for x in (getattr(m, "hzevents", None) or [0, 0, 0])], device=u.device, dtype=u.dtype)
    near = lambda q, k: hit + (1 - hit) * GAMMA ** (H + k) * q
    h = torch.maximum(u[..., 1], torch.maximum(near(hz[..., 0], 20), near(hz[..., 1], 50)))
    return torch.stack([torch.maximum(u[..., 0], fade), h, torch.maximum(u[..., 2], GAMMA ** (H + 50) * hz[..., 2]), u[..., 3]], -1)


def delayed(m, s0, b, cand, dl, foot, goal, P, ks, cost, parts=False, ent=None):
    B, N = dl.shape
    L, z = int(dl.max()), torch.zeros(B, 1, device=s0.device)
    hs, ph, pf = s0[:, None], z, z
    if L:
        hp = m.roll(s0, m.start_pad.expand(B, L, -1))
        e = torch.sigmoid(m.ev(hp).float())
        eh = e[..., 4] if ent is None else torch.maximum(e[..., 4], touch(foot[:, None] + m.dyn.out(hp).float()[..., :2], ent["E"][:, :L], ent))
        hs, ph, pf = torch.cat([s0[:, None], hp.to(s0.dtype)], 1), torch.cat([z, eh.cummax(1).values], 1), torch.cat([z, e[..., 3].cummax(1).values], 1)
    st = hs.gather(1, dl[..., None].expand(-1, -1, hs.shape[-1]))
    h = m.roll(st.flatten(0, 1), cand.flatten(0, 1))
    T = h.shape[1]
    o, ev = m.dyn.out(h).float().view(B, N, T, 3), m.ev(h).float().view(B, N, T, 5)
    stand, f, g = ev[..., :3].softmax(-1)[..., 0], foot[:, None, None], goal[:, None, None]
    c = torch.zeros_like(stand)
    if ent is not None:
        Et = ent["E"][torch.arange(B, device=dl.device)[:, None, None], dl[..., None] + torch.arange(T, device=dl.device)]
        c, g = touch(f + o[..., :2], Et, ent), aim(Et, ent, g.expand(-1, N, T, -1))
    dist = stand * (f + o[..., :2] - g).norm(dim=-1) + (1 - stand) * (f - g).norm(dim=-1)
    k = torch.as_tensor(ks, device=dl.device)
    gc = (dist[..., k] + cost * (dl[..., None] + k + 1).float()).min(-1).values + dist[..., -1]
    bs = b[:, None].expand(-1, N, -1).flatten(0, 1)
    out = {"u": m.value(h[:, -1], bs).float().view(B, N, -1), "hz": m.horizon(h[:, -1], bs).float().view(B, N, -1),
           "hit": torch.maximum(torch.maximum(ph.gather(1, dl)[..., None], torch.sigmoid(ev[..., 4])), c), "fade": torch.maximum(pf.gather(1, dl)[..., None], torch.sigmoid(ev[..., 3]))}
    r = torch.as_tensor(P, device=dl.device, dtype=torch.float32)[:, None] * worth(out, m)
    return torch.cat([gc[..., None], r], -1) if parts else gc + r.sum(-1)


def grid(nk, hd=None, delays=DELAYS):
    dl = torch.as_tensor(delays).repeat_interleave(nk)
    ci = torch.arange(nk).repeat(len(delays))
    if hd is None:
        return dl[None], ci[None]
    B = len(hd)
    dl, ci = torch.cat([dl[None].expand(B, -1), torch.as_tensor(hd)[:, None]], 1), torch.cat([ci, torch.tensor([nk - 1])])[None].expand(B, -1)
    return dl, ci


def price(m, pd):
    ph = pd * float(m.p_dh or 0.0)
    tm = getattr(m, "t_ms", None)
    pm = np.full_like(pd, PX * tm / 10) if tm else pd.copy()
    pdl = np.maximum(pm * float(getattr(m, "p_md", None) or 0.0), ph)
    on = np.array([float(x > 0) for x in (getattr(m, "events", None) or [1, 1, 0, 0])], np.float32)
    return np.stack([pd, ph, -pdl, -pm], 1).astype(np.float32) * on[None]


def emb(m, tok3, prev, foot3, ent=None):
    return m.embed(tok3, prev, foot3) if ent is None else m.embed(tok3, prev, foot3, ent)


def ek(ent):
    return {} if ent is None else {"ent": ent}


def stamp(path):
    return Path(path).stat().st_mtime if path and Path(path).exists() else None


def vectors(model, path):
    g = getattr(model, "goals", None)
    if model is not None and g is None and path and Path(path).exists():
        try:
            g = torch.load(path, map_location="cpu", mmap=True).get("goals")
        except (OSError, RuntimeError, EOFError):
            g = None
    return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in (g or {}).items()}


class Belief:
    def __init__(self, model, path, ctx):
        self.model, self.path, self.ctx, self.mtime = model, path, ctx, stamp(path)
        self.E, self.P, self.len, self.head = None, None, 0, 0
        self.goals, self.pv = vectors(model, path), None

    def push(self, tok3, prev, foot3, pads, ent=None):
        if self.model is None:
            return
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=tok3.is_cuda):
            e = emb(self.model, tok3, prev, foot3, ent).float()
        if self.E is None:
            self.E, self.P = torch.zeros(len(e), self.ctx, e.shape[-1], device=e.device), torch.zeros(len(e), self.ctx, np.asarray(pads).shape[-1], dtype=torch.long, device=e.device)
        self.E[:, self.head], self.P[:, self.head] = e, torch.as_tensor(pads, device=e.device)
        self.head, self.len = (self.head + 1) % self.ctx, min(self.len + 1, self.ctx)

    def state(self, rows, dev):
        if self.E is None or not self.len:
            return torch.zeros(len(rows), self.model.hb, device=dev)
        order = (self.head - self.len + torch.arange(self.len, device=dev)) % self.ctx
        r = torch.as_tensor(np.asarray(rows), device=dev)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=self.E.is_cuda):
            return self.model.track(self.E[r][:, order], self.P[r][:, order])[:, -1].float()

    def reload(self, dev):
        mt = stamp(self.path)
        if mt is None or mt == self.mtime:
            return False
        from couch.agent.crl import CRL
        try:
            m = CRL.load(self.path, dev)
        except (OSError, RuntimeError, EOFError, KeyError):
            return False
        self.model, self.mtime, self.E, self.len, self.head = m, mt, None, 0, 0
        self.goals, self.pv = vectors(m, self.path), None
        return True


def checksum(futs):
    w = (torch.arange(futs[0, :-1].numel(), device=futs.device) * 2654435761) % 2 ** 31
    return (futs[:, :-1].flatten(1) * w).sum(1) % 2 ** 31


class Scorer:
    def __init__(self, n, factors, buttons, act, run, seed=0, xp=0.3, arms=("C",), model=None, tick=0, structured=48, ctx=150, path=None, xmodel=None, xpath=None, cmodel=None, cpath=None, ret=60.0, prop=0, phead=None, ptwin=None, timing=(), tk=16, tmargin=0.0, tterms=(0, 1, 2), ents=False, strike=False, wm=None, wpol=None, wpath=None, warm=None, wbeta=1.0):
        self.n, self.factors, self.xp, self.tick, self.m, self.run = n, list(factors), xp, tick, structured, Path(run)
        self.ent = None
        self.live = Belief(model, path, ctx)
        self.xb = self.live if xpath is None or xpath == path else Belief(xmodel, xpath, ctx)
        self.ctl = Belief(cmodel, cpath, ctx) if cpath else None
        self.ret, self.dret, self.priced = [None] * n, ret, set()
        if "W" in arms and self.ctl is None:
            raise ValueError("arm W needs a control model")
        self.arm = [arms[i % len(arms)] for i in range(n)]
        self.wm, self.wpol, self.wpath, self.wbeta, self.wmp, self.wmc = wm, wpol, wpath, wbeta, None, {}
        if wm is not None:
            from couch.agent.wmp import Belief as Frames
            self.arm = ["M" if warm is None or warm[i] else a for i, a in enumerate(self.arm)]
            self.wmp, self.wmt = Frames(n, factors, next(wm.parameters()).device), stamp(wpath)
        if model is not None or wm is not None:
            arms = list(dict.fromkeys(list(arms) + ["M"] * (wm is not None)))
            json.dump({"arms": arms, "envs": {a: [i for i in range(n) if self.arm[i] == a] for a in arms}}, open(self.run / "crl_arms.json", "w"))
        self.xa = ["A" if i % 4 < 2 else "U" for i in range(n)]
        json.dump({a: [i for i in range(n) if self.xa[i] == a] for a in ("A", "U")}, open(self.run / "xp_arms.json", "w"))
        g = int(round(math.sqrt(factors[0])))
        ang = lambda c: math.atan2(c // g - g // 2, c % g - g // 2)
        ring = sorted((c for c in range(factors[0]) if max(abs(c % g - g // 2), abs(c // g - g // 2)) == g // 2), key=ang)
        self.ring, self.ang = torch.tensor(ring), torch.tensor([ang(c) for c in ring])
        self.ab, self.fam = torch.tensor([1 + list(buttons).index(b) for b in act]), torch.from_numpy(family(len(act)))
        self.seed, self.rng, self.gen = seed, np.random.default_rng(seed + 53), {}
        self.planned, self.forced, self.pick, self.eleft = np.zeros(n, bool), np.zeros(n, bool), np.full(n, -1), np.zeros(n, int)
        self.cell, self.allow, self.goal, self.sum = np.zeros(n, np.uint8), np.zeros(n, np.uint8), np.zeros((n, 2), np.float32), np.zeros(n, np.int64)
        self.gh, self.hn, self.seen, self.lastg, self.lastxp = np.zeros((n, 11)), np.zeros(n, int), np.full(n, -10 ** 9), np.zeros((n, 2), np.float32), np.full(n, -10 ** 9)
        self.rc, self.rl, self.rp, self.rk, self.ra = [None] * n, np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
        self.perm, self.futs, self.raw, self.mem = None, None, None, None
        self.wp, self.pvon, self.pvt, self.lastpv = [None] * n, np.zeros(n, bool), None, np.full(n, -10 ** 9)
        self.stats = {"xp_asks": 0, "xp": 0, "xp_ticks": 0, "xp_full": 0, "xp_cut": 0, "xp_active": 0, "xp_fallback": 0, "xp_control": 0} | ({"crl_plans": 0, "commit": 0, "commit_ticks": 0, "commit_full": 0, "commit_cut": 0, "reloads": 0} if model is not None else {})
        self.stats |= {"pv_plans": 0, "pv_fallback": 0, "pv_nogoal": 0} if "P" in arms else {}
        self.stats |= {"risk_plans": 0} if {"V", "W"} & set(arms) else {}
        self.prop, self.phead, self.ptwin, self.pon, self.pchunk = prop, phead, ptwin, np.zeros(n, bool), [None] * n
        self.parm = ["M" if self.arm[i] == "M" else ("T" if ptwin is not None and i % 2 else "P") if phead is not None else ("W" if self.arm[i] == "W" else "V") for i in range(n)]
        self.tarms, self.tk, self.tmargin, self.tterms, self.hc, self.hd, self.hg, self.tw, self.trows = set(timing), tk, tmargin, np.isin(np.arange(4), tterms).astype(np.float32), [None] * n, np.zeros(n, int), np.zeros(n, np.float32), np.zeros(n, int), []
        if self.tarms:
            self.stats |= {"timing_plans": 0, "timing_holds": 0, "timing_go": 0, "timing_wait_ticks": 0, "timing_broken": 0}
        self.ents, self.strike, self.ent, self.buttons, self.at, self.fams = ents, strike, None, list(buttons), None, [None] * n
        self.stats |= {"fam_plans": 0, "fam_picks": 0}
        self.famat = np.full(n, -10 ** 9)
        self.tgt, self.top, self.sk, self.lastsk = np.zeros(n, np.int64), np.zeros(n, bool), [None] * n, np.full(n, -10 ** 9)
        if strike:
            self.stats |= {"strike_checks": 0, "strikes": 0}
        self.prow = np.dtype([("tick", "<i4"), ("i", "<i2"), ("pick", "<i2"), ("chunk", "i1", (H, len(factors)))])
        if prop:
            self.stats |= {"prop_plans": 0, "prop_picks": 0}
            json.dump({a: [i for i in range(n) if self.parm[i] == a] for a in ("P", "T", "V", "W", "M")} | {"k": prop}, open(self.run / "prop_arms.json", "w"))
        if wm is not None:
            self.stats |= {"wm_plans": 0, "wm_props": 0, "wm_reloads": 0, "wm_aim": 0}
            self.log({"kind": "wm", "wm": str(wpol.wm_path), "policy": str(wpath), "policy_step": int(wpol.step), "wm_step": int(getattr(wm, "step", -1)), "beta": wbeta, "tick": int(tick), "bodies": [i for i in range(n) if self.arm[i] == "M"],
                      "p_dh": wpol.p_dh, "p_md": wpol.p_md, "t_ms": wpol.t_ms, "events": wpol.events})

    def chunk(self, m, k):
        dev = m.device
        fam, ring, ab = self.fam.to(dev), self.ring.to(dev), self.ab.to(dev)
        b, h, s, g, o, r = fam[m].T
        t, bi = torch.arange(H, device=dev)[None], torch.arange(len(m), device=dev)[:, None]
        out = torch.zeros(len(m), H, len(self.factors), dtype=torch.long, device=dev)
        out[..., 0] = ring[(k + o) % len(ring)][:, None]
        e1 = r + h
        s2 = e1 + g + (s == b).long()
        out[bi, t, ab[b][:, None]] = ((t >= r[:, None]) & (t < e1[:, None])).long()
        c2 = ab[s.clamp(min=0)][:, None]
        out[bi, t, c2] = torch.maximum(out[bi, t, c2], ((s >= 0)[:, None] & (t >= s2[:, None]) & (t < (s2 + h)[:, None])).long())
        return out, torch.where(s >= 0, s2 + h, e1) + 2

    def toward(self, v):
        a = torch.atan2(-v[:, 1], v[:, 0])
        return ((a[:, None] - self.ang.to(v.device)[None] + math.pi) % (2 * math.pi) - math.pi).abs().argmin(1)

    def draw(self, chunks, tick, idx, k, samples, stops, dev):
        g = self.gen.get(dev)
        if g is None:
            g = self.gen[dev] = torch.Generator(dev)
        g.manual_seed(self.seed * 1000003 + int(tick))
        chunks.gen[dev] = g
        futs = chunks.gseq(self.n, samples, dev)
        mem = torch.randint(0, len(self.fam), (self.n, self.m), generator=g, device=dev)
        perm = torch.rand(self.n, samples, generator=g, device=dev).argsort(1)
        i = torch.as_tensor(np.asarray(idx), device=dev)
        futs, self.perm, self.mem = futs[i], perm[i], mem[i]
        futs[:, stops:stops + self.m] = self.chunk(mem[i].flatten(), k.repeat_interleave(self.m))[0].view(len(i), self.m, H, -1)
        self.raw = futs[:, stops:stops + self.m].clone()
        return futs

    def regen(self, chunks, row, i, samples, stops, dev):
        row, i = np.atleast_1d(row), [int(x) for x in np.atleast_1d(i)]
        k = (self.ring.to(dev)[None] == torch.as_tensor(row["cell"].astype(np.int64), device=dev)[:, None]).long().argmax(1)
        futs = self.draw(chunks, row["tick"][0], i, k, samples, len(stops), dev)
        for m, s in enumerate(stops):
            futs[:, m, s:, 0], futs[:, m, s:, 1:] = self.factors[0] // 2, 0
        futs[..., 1:] *= torch.as_tensor(np.unpackbits(row["allow"][:, None], 1, bitorder="little")[:, :len(self.factors) - 1], dtype=futs.dtype, device=dev)[:, None, None]
        for j, (r, b) in enumerate(zip(row, i)):
            if self.arm[b] in ("K", "S") or r["flag"] & PV:
                futs[j, len(stops):len(stops) + self.m] = self.raw[j]
            if r["flag"] & PROP:
                futs[j, samples - 1 - self.prop:samples - 1] = 0
        return futs

    def check(self, futs):
        if self.prop:
            futs = futs.clone()
            futs[:, futs.shape[1] - 1 - self.prop:-1] = 0
        return checksum(futs)

    def propose(self, idx, tok3, prev, foot3, goals, futs):
        from couch.agent.crl import goalvec
        dev, S = futs.device, futs.shape[1]
        assert S - 1 - self.prop >= self.m + len(self.plan.stops)
        g = goalvec(foot3[:, -1].float(), goals.float())
        for arm, head, bel in (("P", self.phead, self.live), ("T", self.ptwin, self.live), ("V", None, self.live), ("W", None, self.ctl)):
            J = [j for j, i in enumerate(idx) if self.parm[i] == arm]
            head = head if head is not None or bel is None or bel.model is None else bel.model.prop
            if J and head is not None:
                jt, m = torch.as_tensor(J, device=dev), bel.model
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=futs.is_cuda):
                    s = m.start(emb(m, tok3[jt], prev[jt], foot3[jt], self.E([idx[j] for j in J], dev)), bel.state([idx[j] for j in J], dev)).float()
                futs[jt, S - 1 - self.prop:S - 1] = head.sample(s, g[jt], self.prop, self.gen[dev]).to(futs.dtype)
                self.pon[[idx[j] for j in J]] = True
                self.stats["prop_plans"] += len(J)
        J = [j for j, i in enumerate(idx) if self.parm[i] == "M"]
        if J and self.wm is not None:
            from couch.agent.wmp import gfeat, summary
            ids, jt = [idx[j] for j in J], torch.as_tensor(J, device=dev)
            s = summary(self.wmem(ids, tok3[jt, -1], foot3[jt, -1]))
            with torch.no_grad():
                x = self.wpol.actor.sample(s, gfeat(foot3[jt, -1], self.waim(ids, goals[jt]), torch.ones(len(J), device=dev)), self.wmp.last[ids].to(dev), self.prop, self.gen[dev])
            futs[jt, S - 1 - self.prop:S - 1] = x.to(futs.dtype)
            self.pon[ids] = True
            self.stats["prop_plans"] += len(J)
            self.stats["wm_props"] += len(J)

    def pool(self, plan, idx, foot3, goals, allow, tok3=None, prev=None):
        k, self.plan = self.toward(goals - foot3[:, -1, :2]), plan
        self.planned[idx], self.cell[idx], self.goal[idx] = True, self.ring[k.cpu()].numpy(), goals.cpu().numpy()
        self.allow[idx] = np.packbits(np.asarray(allow, bool).reshape(len(idx), -1), 1, bitorder="little")[:, 0] if allow is not None else 255
        futs = self.draw(plan.chunks, self.tick, idx, k, plan.samples, len(plan.stops), goals.device)
        a = len(plan.stops) + self.m
        for j, i in enumerate(idx):
            if self.fams[i] is not None:
                futs[j, a:a + len(self.fams[i])] = torch.as_tensor(self.fams[i], device=futs.device, dtype=futs.dtype)
                self.stats["fam_plans"] += 1
        if self.prop and (self.model is not None or self.wm is not None) and tok3 is not None:
            self.propose(idx, tok3, prev, foot3, goals, futs)
        return futs

    def wmem(self, ids, tok, foot):
        miss = [q for q, i in enumerate(ids) if i not in self.wmc]
        if miss:
            sel = torch.as_tensor(miss, device=tok.device)
            ent = None if self.ent is None else self.ent[[ids[q] for q in miss]].numpy()
            for i, m in zip([ids[q] for q in miss], self.wmp.mem(self.wm, [ids[q] for q in miss], tok[sel], foot[sel], ent)):
                self.wmc[i] = m
        return torch.stack([self.wmc[i] for i in ids])

    def waim(self, ids, goals):
        if not self.ents or self.ent is None:
            return goals.float()
        g, e = goals.float().clone(), self.ent[ids].to(goals.device)
        for q, i in enumerate(ids):
            on = (e[q, :, 0] == float(self.tgt[i])) & (e[q, :, 10] > 0)
            if self.tgt[i] > 0 and on.any():
                r = e[q, int(on.float().argmax())]
                g[q] = torch.stack([r[2], r[3] - float(self.top[i]) * r[5] / 2])
                self.stats["wm_aim"] += 1
        return g

    def pd(self, ids):
        known = [r for r in self.ret if r is not None]
        dflt = float(np.median(known)) if known else self.dret
        return np.array([PX * (self.ret[i] if self.ret[i] is not None else dflt) for i in ids], np.float32), known, dflt

    def wcost(self, idx, tok3, foot3, futs, d):
        J = [j for j, i in enumerate(idx) if self.arm[i] == "M"]
        if not J:
            return d
        jt = torch.as_tensor(J, device=d.device)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=futs.is_cuda):
            d[jt] = d[jt] + self.harm([idx[j] for j in J], tok3[jt, -1], foot3[jt, -1], futs[jt], H).to(d.dtype)
        self.stats["wm_plans"] += len(J)
        return d

    def harm(self, ids, tok, foot, pads, kend, dl=0):
        from couch.agent.wmp import cost
        dev, f = pads.device, foot[:, :2].float()
        P = torch.as_tensor(price(self.wpol, self.pd(ids)[0]) * self.tterms, device=dev)
        return cost(self.wm, self.wpol, self.wmem(ids, tok, foot), pads, f, f, torch.zeros(len(ids), device=dev), P, kend, self.plan.cost, self.wbeta, dl=dl)[0].float()

    def wdelayed(self, ids, tok, foot, cand, dl, g0):
        from couch.agent.wmp import place
        kend = torch.as_tensor([min(k for k in KSW if k >= x) for x in range(int(dl.max()) + H + 1)], device=dl.device)[dl + H]
        return g0.float() + self.plan.cost * dl + self.harm(ids, tok, foot, place(cand, dl, int(kend.max()), self.factors), kend, dl)

    def E(self, ids, dev):
        return None if self.ent is None else torch.as_tensor(self.ent, dtype=torch.float32)[torch.as_tensor(np.asarray(ids), dtype=torch.long)].to(dev)

    def predict(self, tok3, prev, foot3, futs, b, ent=None):
        m, (B, S, T) = self.model, futs.shape[:3]
        with torch.autocast("cuda", torch.bfloat16, enabled=futs.is_cuda):
            h = m.roll(m.start(emb(m, tok3, prev, foot3, ent), b)[:, None].expand(-1, S, -1).reshape(B * S, -1), futs.flatten(0, 1))
            o, ev = m.dyn.out(h).float().view(B, S, T, 3), m.ev(h).float().view(B, S, T, 5)
        return foot3[:, -1, None, None, :2] + o[..., :2], ev[..., :3].softmax(-1)[..., 0]

    @property
    def model(self):
        return self.live.model

    def belief(self, rows, dev):
        return self.live.state(rows, dev)

    def crl(self, idx, tok3, prev, foot3, futs, d, goals):
        J = [j for j, i in enumerate(idx) if self.arm[i] in ("K", "S")]
        if not J:
            return d
        plan, dev = self.plan, d.device
        jt = torch.as_tensor(J, device=dev)
        f = futs[jt]
        sh = torch.as_tensor([self.arm[idx[j]] == "S" for j in J], device=dev)
        if sh.any():
            fs = f.clone()
            fs[..., 1:] = f[torch.arange(len(J), device=dev)[:, None], self.perm[jt]][..., 1:]
            f = torch.where(sh[:, None, None, None], fs, f)
        pix, stand = self.predict(tok3[jt], prev[jt], foot3[jt], f, self.belief([idx[j] for j in J], dev), self.E([idx[j] for j in J], dev))
        g = goals[jt][:, None, None]
        dist = stand * (pix - g).norm(dim=-1) + (1 - stand) * (foot3[jt, -1, None, None, :2] - g).norm(dim=-1)
        ks = torch.tensor(plan.ks, device=dev)
        dd = (dist[:, :, ks] + plan.cost * (ks + 1).float()).min(-1).values + dist[:, :, -1]
        if plan.keep:
            warm = torch.as_tensor([plan.best[idx[j]] is not None for j in J], device=dev)
            dd[:, -1] = torch.where(warm, dd[:, -1] - plan.keep, dd[:, -1])
        d[jt] = dd
        self.stats["crl_plans"] += len(J)
        return d

    def eligible(self, idx, tok3, prev, foot3, futs):
        J = [j for j, i in enumerate(idx) if self.arm[i] == "P"]
        if not J:
            return []
        m, gv = self.model, self.live.goals
        if m is not None and self.live.pv is None:
            j, g = J[0], next(iter(gv.values()), None)
            self.live.pv = g is not None and "goal" in inspect.signature(m.predict).parameters and "pv" in m.predict(tok3[j:j + 1], prev[j:j + 1], foot3[j:j + 1], futs[j:j + 1, :1], self.belief([idx[j]], futs.device), goal=g[None].to(futs.device))
            self.log({"kind": "pv_head", "ok": bool(self.live.pv), "goals": sorted(gv), "tick": int(self.tick)})
        self.stats["pv_nogoal"] += sum(self.wp[idx[j]] not in gv and self.wp[idx[j]] is not None for j in J)
        ok = [j for j in J if m is not None and self.live.pv and self.wp[idx[j]] in gv]
        self.stats["pv_fallback"] += len(J) - len(ok)
        self.pvon[[idx[j] for j in ok]] = True
        return ok

    def value(self, idx, tok3, prev, foot3, futs, d, J):
        if not J:
            return d
        dev, ids = d.device, [idx[j] for j in J]
        jt, g = torch.as_tensor(J, device=dev), torch.stack([self.live.goals[self.wp[i]] for i in ids]).to(dev)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=futs.is_cuda):
            out = self.model.predict(tok3[jt], prev[jt], foot3[jt], futs[jt], self.belief(ids, dev), goal=g, **ek(self.E(ids, dev)))
        pv = out["pv"].float()
        s = pv - 0.5 * (out["hit"].float().amax(-1) + out["fade"].float().amax(-1))
        d[jt] = -s
        self.pvt = (ids, pv, s)
        self.stats["pv_plans"] += len(J)
        return d

    def prices(self, name, bel, ids):
        m = bel.model
        pd, known, dflt = self.pd(ids)
        P = price(m, pd)
        if name not in self.priced:
            self.priced.add(name)
            self.log({"kind": "price", "model": name, "path": str(bel.path), "tick": int(self.tick), "p_dh": m.p_dh, "p_md": getattr(m, "p_md", None), "t_ms": getattr(m, "t_ms", None), "events": getattr(m, "events", None), "hzevents": getattr(m, "hzevents", None),
                      "ret_known": len(known), "ret_default": dflt, "P_d": float(np.median(P[:, 0])), "P_h": float(np.median(P[:, 1])), "P_dl": float(np.median(P[:, 2])), "P_m": float(np.median(P[:, 3]))})
        return P

    def see(self, ent):
        self.ent = None if ent is None else torch.as_tensor(np.asarray(ent, np.float32))

    def scene(self, m, s0, b, ids, n):
        if not self.ents or self.ent is None:
            return None
        return scene(m, s0, b, self.ent[ids].to(s0.device), self.tgt[ids], self.top[ids], n)

    def risk(self, idx, tok3, prev, foot3, futs, d):
        for arm, name, bel in (("V", "live", self.live), ("W", "control", self.ctl)):
            J = [j for j, i in enumerate(idx) if self.arm[i] == arm]
            if not J or bel is None or bel.model is None:
                continue
            ids, dev = [idx[j] for j in J], d.device
            P = self.prices(name, bel, ids)
            if not P.any():
                continue
            jt = torch.as_tensor(J, device=dev)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=futs.is_cuda):
                b, e = bel.state(ids, dev), self.E(ids, dev)
                out = bel.model.predict(tok3[jt], prev[jt], foot3[jt], futs[jt], b, **ek(e))
                if "ent_c" in out and out["ent_ok"].any():
                    c = out["ent_c"].float().amax(-1)[out["ent_ok"][:, None].expand(-1, out["ent_c"].shape[1], -1)]
                    k = self.stats.get("ent_c_n", 0)
                    self.stats["ent_c_mean"] = (self.stats.get("ent_c_mean", 0.0) * k + float(c.sum())) / (k + len(c))
                    self.stats["ent_c_n"], self.stats["ent_c_max"] = k + len(c), max(self.stats.get("ent_c_max", 0.0), float(c.max()))
                if self.ents and self.ent is not None:
                    sc = self.scene(bel.model, bel.model.start(emb(bel.model, tok3[jt], prev[jt], foot3[jt], e), b), b, ids, futs.shape[2])
                    out["hit"] = torch.maximum(out["hit"].float(), touch(out["pix"].float(), sc["E"][:, None], sc))
            r = (torch.as_tensor(P, device=dev)[:, None] * worth({k: v.float() for k, v in out.items() if k in ("u", "hz", "hit", "fade")}, bel.model)).sum(-1)
            d[jt] = d[jt] + r.to(d.dtype)
            self.stats["risk_plans"] += len(J)
        return d

    def cost(self, idx, tok3, prev, foot3, futs, d, goals):
        P = self.eligible(idx, tok3, prev, foot3, futs)
        a, own = len(self.plan.stops), [j for j, i in enumerate(idx) if self.arm[i] in ("K", "S") or self.pvon[i]]
        if own:
            jt = torch.as_tensor(own, device=d.device)
            futs[jt, a:a + self.m] = self.raw[jt]
        self.sum[idx], self.futs, self.at = self.check(futs).cpu().numpy(), futs, (idx, tok3, prev, foot3)
        g0 = d.clone()
        if self.model is not None:
            d = self.risk(idx, tok3, prev, foot3, futs, self.value(idx, tok3, prev, foot3, futs, self.crl(idx, tok3, prev, foot3, futs, d, goals), P))
        if self.wm is not None:
            d = self.wcost(idx, tok3, foot3, futs, d)
        x = torch.cat([(goals - foot3[:, -1, :2]).norm(dim=-1, keepdim=True), ((foot3[:, -1, 2] > 0.5) & (foot3[:, -1, 3] > 0.5)).float()[:, None], goals], 1).cpu().numpy()
        for j, i in enumerate(idx):
            gap = x[j, 0]
            if self.seen[i] != self.tick - 1 or np.abs(x[j, 2:] - self.lastg[i]).max() > 20:
                self.hn[i] = 0
            self.gh[i] = np.roll(self.gh[i], -1)
            self.gh[i, -1], self.hn[i], self.seen[i], self.lastg[i] = gap, self.hn[i] + 1, self.tick, x[j, 2:]
            if self.rk[i]:
                c, p = self.rc[i], self.rp[i]
                futs[j, -1], d[j, -1] = torch.cat([c[p:], c[-1:].expand(p, -1)]), -float("inf")
                continue
            if self.xp and x[j, 1] and 15 <= gap <= 80 and self.hn[i] >= 11 and self.gh[i, 0] - gap < 3 and self.tick - self.lastxp[i] >= 30:
                self.lastxp[i] = self.tick
                self.stats["xp_asks"] += 1
                if self.rng.random() >= self.xp:
                    self.log({"kind": "xp_skip", "env": int(i), "tick": self.tick, "p": self.xp, "arm": self.arm[i]})
                    continue
                q, info = self.active(i, tok3[j:j + 1], prev[j:j + 1], foot3[j:j + 1], self.raw[j], goals[j:j + 1]) if self.xa[i] == "A" else (None, {})
                if q is None:
                    q = np.full(self.m, 1.0 / self.m)
                    self.stats["xp_fallback"] += self.xa[i] == "A"
                r = int(self.rng.choice(self.m, p=q))
                c = self.raw[j, r].clone()
                L = int(np.flatnonzero(c[:, 1:].any(-1).cpu().numpy())[-1]) + 3
                ctl = bool(self.rng.random() < 0.5)
                if ctl:
                    c[:, 1:] = 0
                self.rc[i], self.rl[i], self.rp[i], self.rk[i], self.ra[i] = c, L, 0, XP, (ACTIVE if info else 0) | (CONTROL if ctl else 0)
                futs[j, -1], d[j, -1] = c, -float("inf")
                self.stats["xp"] += 1
                self.stats["xp_active"] += bool(info)
                self.stats["xp_control"] += ctl
                self.log({"kind": "xp", "env": int(i), "tick": self.tick, "family": int(self.mem[j, r]), "row": r, "p": self.xp, "q": float(q[r]), "control": ctl, "pc": float(q[r]) * 0.5, "arm": self.arm[i], "xarm": self.xa[i],
                          "fallback": self.xa[i] == "A" and not info, "len": L, "gap": round(float(gap), 1)} | {k: v[r] if k == "s" else v for k, v in info.items()})
        return self.timing(idx, tok3, prev, foot3, futs, d, goals, g0) if self.tarms and (self.model is not None or self.wm is not None) else d

    def timing(self, idx, tok3, prev, foot3, futs, d, goals, g0):
        for arm, name, bel in (("V", "live", self.live), ("W", "control", self.ctl), ("M", "wm", None)):
            J = [j for j, i in enumerate(idx) if self.arm[i] == arm and arm in self.tarms and not self.rk[i] and self.plan.left[i] <= 0]
            if not J or (self.wm is None if arm == "M" else bel is None or bel.model is None):
                continue
            m, ids, dev = None if arm == "M" else bel.model, [idx[j] for j in J], d.device
            jt = torch.as_tensor(J, device=dev)
            k = max(1, min(self.tk, d.shape[1]) // 2)
            top = torch.cat([g0[jt].argsort(-1)[:, :k], d[jt].argsort(-1)[:, :k]], 1)
            cand, gq = futs[jt[:, None], top], g0[jt[:, None], top]
            held = [self.hc[i] is not None for i in ids]
            if any(held):
                cand = torch.cat([cand, torch.stack([self.hc[i] if self.hc[i] is not None else cand[q, 0] for q, i in enumerate(ids)])[:, None]], 1)
                gq = torch.cat([gq, torch.as_tensor(self.hg[ids], device=dev, dtype=gq.dtype)[:, None]], 1)
            dl, ci = grid(cand.shape[1], self.hd[ids] if any(held) else None)
            dl, ci = dl.to(dev).expand(len(J), -1).contiguous(), ci.to(dev).expand(len(J), -1)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=futs.is_cuda):
                if arm == "M":
                    c = self.wdelayed(ids, tok3[jt, -1], foot3[jt, -1], cand[torch.arange(len(J), device=dev)[:, None], ci], dl, gq.gather(1, ci))
                else:
                    b = bel.state(ids, dev)
                    s0 = m.start(emb(m, tok3[jt], prev[jt], foot3[jt], self.E(ids, dev)), b)
                    c = delayed(m, s0, b, cand[torch.arange(len(J), device=dev)[:, None], ci], dl, foot3[jt, -1, :2].float(), goals[jt].float(), self.prices(name, bel, ids) * self.tterms, self.plan.ks, self.plan.cost, ent=self.scene(m, s0, b, ids, int(dl.max()) + H))
            hm = torch.as_tensor(held, device=dev)[:, None]
            c = torch.where(hm & (dl > torch.as_tensor(self.hd[ids], device=dev)[:, None]), float("inf"), c)
            if any(held):
                c[:, -1] = torch.where(hm[:, 0], c[:, -1], float("inf"))
            best = c.argmin(-1)
            gain = (torch.where(dl == 0, c, float("inf")).min(-1).values - c.gather(1, best[:, None])[:, 0]).float().cpu().numpy()
            bi = ci.gather(1, best[:, None])[:, 0]
            bd, bc, bg = dl.gather(1, best[:, None])[:, 0].cpu().numpy(), cand[torch.arange(len(J), device=dev), bi], gq.gather(1, bi[:, None])[:, 0].float().cpu().numpy()
            for q, (j, i) in enumerate(zip(J, ids)):
                w = int(bd[q])
                if w and (held[q] or gain[q] > self.tmargin):
                    sp = torch.as_tensor([self.factors[0] // 2] + [0] * (len(self.factors) - 1), device=dev, dtype=futs.dtype)
                    futs[j, -1], d[j, -1], self.tw[i], self.hc[i], self.hg[i] = torch.cat([sp.expand(w, -1), bc[q]])[:H], -float("inf"), w, bc[q].clone(), bg[q]
                    if not held[q]:
                        self.stats["timing_holds"] += 1
                        self.log({"kind": "delay", "what": "wait", "env": int(i), "tick": int(self.tick), "d": w, "gain": round(float(gain[q]), 2), "arm": arm})
                elif held[q]:
                    futs[j, -1], d[j, -1], self.hc[i], self.hd[i] = bc[q], -float("inf"), None, 0
                    self.stats["timing_go"] += 1
                self.trows.append((int(self.tick), int(i), w, int(self.tw[i] > 0) | 2 * int(held[q]), float(gain[q])))
            self.stats["timing_plans"] += len(J)
        return d

    def active(self, i, tok3, prev, foot3, cand, goal):
        from couch.agent import crl
        if self.xb.model is None or not hasattr(crl, "spread_rows"):
            return None, {}
        b = self.xb.state([i], cand.device)
        with torch.no_grad():
            try:
                s = crl.spread_rows(self.xb.model, tok3, prev, foot3, cand[None], b)
            except (KeyError, AttributeError):
                s = None
            if s is None:
                return None, {}
            out = self.xb.model.predict(tok3, prev, foot3, cand[None], b, **ek(self.E([i], cand.device)))
            g, ks = goal[:, None, None], torch.tensor(self.plan.ks, device=cand.device)
            stand = out["saw"][..., 0]
            dist = stand * (out["pix"] - g).norm(dim=-1) + (1 - stand) * (foot3[:, -1, None, None, :2] - g).norm(dim=-1)
            cost = ((dist[:, :, ks] + self.plan.cost * (ks + 1).float()).min(-1).values + dist[:, :, -1])[0].float().cpu().numpy()
        s = s[0].float().cpu().numpy()
        ok = np.flatnonzero(cost <= np.quantile(cost, 0.25))
        tau, p = temper(s[ok])
        q = np.zeros(self.m)
        q[ok] = p
        return q, {"tau": float(tau), "eligible": len(ok), "s": [round(float(x), 2) for x in s], "smax": round(float(s[ok].max()), 2)}

    def chose(self, plan, idx, b):
        for i, _ in plan.forced:
            self.eleft[i] = plan.commit
        self.pick[idx] = b.cpu().numpy()
        a = len(plan.stops) + self.m
        got = [i for i in idx if self.fams[i] is not None and a <= self.pick[i] < a + len(self.fams[i])]
        self.stats["fam_picks"] += len(got)
        for i in got:
            if self.tick - self.famat[i] >= 10:
                self.famat[i] = self.tick
                with open(self.run / "loop" / "log.jsonl", "a") as fh:
                    fh.write(json.dumps({"kind": "pick", "tick": int(self.tick), "env": int(i), "row": int(self.pick[i] - a), "pick": int(self.pick[i])}) + "\n")
        if self.strike:
            self.hit(idx, b)
        S = self.futs.shape[1]
        for j, i in enumerate(idx):
            if self.pon[i] and S - 1 - self.prop <= self.pick[i] < S - 1:
                self.pchunk[i] = self.futs[j, b[j]].cpu().numpy()
        self.note()
        a = len(plan.stops)
        st = [j for j, i in enumerate(idx) if (self.arm[i] in ("K", "S") or self.pvon[i]) and a <= self.pick[i] < a + self.m and not self.rk[i]]
        if st:
            jt = torch.as_tensor(st, device=b.device)
            c = self.futs[jt, b[jt]]
            on = c[..., 1:].any(-1)
            L = torch.where(on.any(1), H + 2 - on.flip(1).float().argmax(1), 0).cpu().numpy()
            for j, l in zip(st, L):
                if l:
                    self.rc[idx[j]], self.rl[idx[j]], self.rp[idx[j]], self.rk[idx[j]], self.ra[idx[j]] = c[st.index(j)], int(l), 0, COMMIT, 0
                    self.stats["commit"] += 1
        on = self.eleft[idx] > 0
        self.forced[idx] = on
        self.eleft[idx] -= on

    def hit(self, idx, b):
        J = [j for j, i in enumerate(idx) if self.sk[i] is not None and self.top[i] and self.tgt[i] > 0 and self.tick - self.lastsk[i] >= 15 and not self.rk[i]]
        if not J or self.ent is None or self.at is None or list(self.at[0]) != list(idx):
            return
        _, tok3, prev, foot3 = self.at
        for name, bel in (("live", self.live), ("control", self.ctl)):
            K = [j for j in J if (self.arm[idx[j]] == "W") == (name == "control") and self.arm[idx[j]] != "M"]
            if not K or bel is None or bel.model is None:
                continue
            m, ids, dev = bel.model, [idx[j] for j in K], self.futs.device
            jt = torch.as_tensor(K, device=dev)
            c = self.futs[jt, b[jt]]
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=c.is_cuda):
                bb = bel.state(ids, dev)
                s0 = m.start(emb(m, tok3[jt], prev[jt], foot3[jt], self.E(ids, dev)), bb)
                h = m.roll(s0, c)
                o, ev = m.dyn.out(h).float(), m.ev(h).float()
                sc = scene(m, s0, bb, self.ent[ids].to(dev), self.tgt[ids], self.top[ids], 2)
            feet, air = foot3[jt, -1, :2].float() + o[:, 1, :2], ev[:, 1, :3].softmax(-1)[:, 1]
            ok = over(feet, air, sc, sc["E"][:, 1]).cpu().numpy()
            self.stats["strike_checks"] += len(K)
            for q, (j, i) in enumerate(zip(K, ids)):
                if not ok[q]:
                    continue
                c = self.futs[j, b[j]]
                c[:2, 0], c[:2, 1:] = self.factors[0] // 2, 0
                c[:2, self.sk[i]] = 1
                self.lastsk[i], self.rc[i], self.rl[i], self.rp[i], self.rk[i], self.ra[i] = self.tick, c.clone(), 2, 0, COMMIT, 0
                self.stats["strikes"] += 1
                self.log({"kind": "strike", "env": int(i), "tick": int(self.tick), "wp": self.wp[i], "entity": int(self.tgt[i]), "feet": [round(float(x), 1) for x in feet[q]], "air": round(float(air[q]), 3), "arm": self.arm[i]})

    def note(self):
        if self.pvt is None:
            return
        (ids, pv, s), self.pvt = self.pvt, None
        r = [k for k, i in enumerate(ids) if self.tick - self.lastpv[i] >= 10 and not self.rk[i]]
        if not r:
            return
        with open(self.run / "pv.jsonl", "a") as fh:
            for k, p, q in zip(r, pv[r].cpu().numpy(), s[r].cpu().numpy()):
                i = ids[k]
                c, self.lastpv[i] = int(self.pick[i]), self.tick
                fh.write(json.dumps({"tick": int(self.tick), "env": int(i), "wp": self.wp[i], "row": c, "pv": float(p[c]), "max": float(p.max()), "med": float(np.median(p)), "score": float(q[c]), "smax": float(q.max())}) + "\n")

    def keys(self, w):
        if w is None:
            return None
        names = w.get("strike") or next((p["buttons"] for p in reversed(w.get("program") or []) if p.get("buttons")), None)
        cols = [1 + self.buttons.index(x) for x in names or () if x in self.buttons]
        return cols or None

    def log(self, row):
        with open(self.run / "experiments.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")

    def mark(self, i, back, bit, col="ev"):
        if self.wmp is not None:
            self.wmp.mark(i, back, bit, col)

    def reload(self, dev):
        if self.wm is not None and stamp(self.wpath) not in (None, self.wmt):
            from couch.agent.wmp import load
            try:
                wm, pol = load(None, self.wpath, dev)
            except (OSError, RuntimeError, EOFError, KeyError):
                wm = None
            if wm is not None:
                self.wm, self.wpol, self.wmt, self.wmc = wm, pol, stamp(self.wpath), {}
                self.stats["wm_reloads"] += 1
                self.log({"kind": "reload", "model": "wm", "path": str(self.wpath), "wm": str(pol.wm_path), "policy_step": int(pol.step), "tick": int(self.tick)})
        for name, b in [("live", self.live)] + [("xp", self.xb)] * (self.xb is not self.live) + [("control", self.ctl)] * (self.ctl is not None):
            if b.reload(dev):
                self.priced.discard(name)
                self.stats["reloads"] = self.stats.get("reloads", 0) + 1
                self.log({"kind": "reload", "model": name, "path": str(b.path), "tick": int(self.tick), "mtime": b.mtime})

    def step(self, tick, tok3, prev, foot3, pads, done, cut, wps=None):
        if tick % 600 == 0:
            self.reload(tok3.device)
        rows = np.zeros(self.n, ROW)
        rows["tick"], rows["i"] = tick, np.where(self.planned, self.pick, -1)
        rows["allow"], rows["cell"], rows["gx"], rows["gy"], rows["sum"] = np.where(self.planned, self.allow, 0), np.where(self.planned, self.cell, 0), self.goal[:, 0], self.goal[:, 1], np.where(self.planned, self.sum, 0)
        flag = np.where(self.forced & self.planned, FORCED, 0) | np.where(self.pvon & self.planned, PV, 0)
        for i in np.flatnonzero(self.rk):
            k, name = self.rk[i], "xp" if self.rk[i] == XP else "commit"
            ok = self.planned[i] and (pads[i] == self.rc[i][self.rp[i]].cpu().numpy()).all()
            if ok and (k == XP or self.rp[i]):
                flag[i] |= k | self.ra[i]
                self.stats[name + "_ticks"] += 1
            self.rp[i] += ok
            if self.rp[i] >= self.rl[i] or not ok or done[i] or cut[i]:
                self.stats[name + ("_full" if self.rp[i] >= self.rl[i] else "_cut")] += 1
                self.rc[i], self.rk[i] = None, 0
        if self.tarms:
            sp = np.array([self.factors[0] // 2] + [0] * (len(self.factors) - 1))
            for i in range(self.n):
                if self.tw[i] and self.planned[i] and (pads[i] == sp).all() and not (done[i] or cut[i]):
                    flag[i] |= WAIT
                    self.hd[i] = self.tw[i] - 1
                    self.stats["timing_wait_ticks"] += 1
                elif self.hc[i] is not None:
                    self.hc[i], self.hd[i] = None, 0
                    self.stats["timing_broken"] += 1
            if self.trows:
                with open(self.run / "timing.bin", "ab") as fh:
                    fh.write(np.array(self.trows, TROW).tobytes())
            self.tw[:], self.trows = 0, []
        rows["flag"] = flag | np.where(self.pon & self.planned, PROP, 0)
        got = [i for i in range(self.n) if self.pchunk[i] is not None and self.planned[i]]
        if got:
            pr = np.zeros(len(got), self.prow)
            pr["tick"], pr["i"], pr["pick"], pr["chunk"] = tick, got, self.pick[got], np.stack([self.pchunk[i] for i in got])
            with open(self.run / "prop.bin", "ab") as fh:
                fh.write(pr.tobytes())
            self.stats["prop_picks"] += len(got)
        ent = self.E(np.arange(self.n), tok3.device)
        self.live.push(tok3, prev, foot3, pads, ent)
        if self.xb is not self.live:
            self.xb.push(tok3, prev, foot3, pads, ent)
        if self.ctl is not None:
            self.ctl.push(tok3, prev, foot3, pads, ent)
        if self.wmp is not None:
            self.wmp.push(tok3[:, -1], foot3[:, -1], pads, None if self.ent is None else self.ent.numpy())
            self.wmc = {}
        with open(self.run / "plan.bin", "ab") as fh:
            fh.write(rows.tobytes())
        self.hn[np.asarray(done, bool)] = 0
        if wps is not None:
            self.wp = [w["id"] if w is not None and w.get("pads") is None else None for w in wps]
            self.tgt[:] = [int(w.get("entity") or 0) if w is not None else 0 for w in wps]
            self.top[:] = [w is not None and w.get("on") == "top" for w in wps]
            self.sk = [self.keys(w) for w in wps]
            self.ret = [w.get("ret") if w is not None else None for w in wps]
        self.planned[:], self.forced[:], self.goal[:], self.pvon[:], self.pon[:], self.pchunk = False, False, 0, False, False, [None] * self.n
        self.tick = tick + 1
        return self.stats
