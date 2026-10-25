import contextlib
import json
import os
import zlib
import types
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.motor import Chunks
from couch.agent.policy import PRIOR, Pad, Policy, cem
from couch.agent.wm import EV as EVN, FACT, NEUTRAL, SLOW, Feed, Model, blocks, padvec

COUNTERS = ("coins", "stars", "lives", "health")
ERRCTX = 32
GAMMA, NSTEP, ARRIVE, TCOPY, LAM = 0.999, 10, 10, 250, 0.5
MODES = ("on", "off", "shuffled")


def hudfeat(cnt):
    v = torch.as_tensor(cnt)[..., :3].float()
    return torch.cat([torch.log1p(v.clamp(min=0)) / 3, (v >= 0).float()], -1)


class Value(nn.Module):
    def __init__(self, d=240, g=240, w=512):
        super().__init__()
        self.cfg = {"d": d, "g": g, "w": w}
        self.net = nn.Sequential(nn.Linear(d + g + 1 + 6, w), nn.LayerNorm(w), nn.GELU(), nn.Linear(w, w), nn.LayerNorm(w), nn.GELU(), nn.Linear(w, 1))

    def forward(self, z, goal, paid, hud):
        return self.net(torch.cat([z.float(), goal.float(), paid.float()[..., None], hud.float()], -1))[..., 0]


def ends(src, flag):
    from couch.agent.ledger import DONE, LIFE_DOWN
    return ((torch.as_tensor(src).long() & LIFE_DOWN) > 0) | ((torch.as_tensor(flag).long() & DONE) > 0)


def vtarget(r, end, vnext, n=NSTEP, gamma=GAMMA):
    B, L = r.shape
    T = L - n
    c = torch.cat([torch.zeros_like(r[:, :1]), end.float().cumsum(1)], 1)
    t = torch.arange(T, device=r.device)
    g = torch.zeros(B, T, device=r.device)
    for k in range(1, n + 1):
        alive = (c[:, t + k] - c[:, t + 1]) == 0
        g = g + (gamma ** (k - 1)) * r[:, t + k] * alive
    boot = (c[:, t + n + 1] - c[:, t + 1]) == 0
    return g + (gamma ** n) * vnext[:, n:] * boot


def evbits(src, flag):
    from couch.agent.ledger import COIN_UP, LIFE_DOWN, STAR
    s = torch.as_tensor(src).long()
    e = ((s & LIFE_DOWN) > 0).long() | (((s & COIN_UP) > 0).long() << 1) | (((s & STAR) > 0).long() << 2)
    end = ends(src, flag)
    return e.to(torch.uint8), torch.cat([end[:, 1:], torch.zeros_like(end[:, :1])], 1)


def tensors(x, dev):
    if isinstance(x, dict):
        return {k: tensors(v, dev) for k, v in x.items()}
    return torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x).to(dev, non_blocking=True)


class Attempts:
    def __init__(self, feed, root, hold=5, beta=0.5, k=16, cap=64):
        self.feed, self.path, self.hold, self.beta, self.k, self.cap = feed, Path(root) / "attempts.jsonl", hold, beta, k, cap
        self.si = feed.ar.where.get(str(Path(root).resolve()))
        self.off, self.rows, self.rng = 0, [], np.random.default_rng(0)
        self.stats = {"attempts": 0, "successes": 0, "deaths": 0}

    def poll(self):
        if self.si is None or not self.path.exists():
            return
        with open(self.path) as fh:
            fh.seek(self.off)
            for line in fh:
                if not line.endswith("\n"):
                    break
                self.off += len(line)
                try:
                    r = json.loads(line)
                    au = r.get("audit")
                    au = (au.get("reward", au.get("success")) if isinstance(au, dict) else au) if au is not None else None
                    r = {"id": str(r["id"]), "body": int(r["body"]), "row0": int(r["row0"]), "row1": int(r["row1"]), "reward": float(r["reward"]), "word": str(r.get("word", "")), "event": r.get("event"),
                         "audit": None if au is None else float(au)}
                except (ValueError, KeyError, TypeError):
                    continue
                if r["row1"] <= r["row0"]:
                    continue
                run = self.feed.ar.runs[self.si]
                d = np.flatnonzero(run.term[r["row0"]:min(r["row1"], run.R), r["body"]])
                r["end"] = min(int(r["event"]) if r["event"] is not None else r["row1"], r["row0"] + int(d[0]) if len(d) else r["row1"])
                r["died"] = bool(len(d))
                r["goal"] = r["id"].rsplit("#", 1)[0]
                r["held"] = zlib.crc32(r["id"].encode()) % self.hold == 0
                self.rows.append(r)
                self.stats["attempts"] += 1
                self.stats["successes"] += r["reward"] >= 1
                self.stats["deaths"] += r["died"]

    def pick(self, held=False):
        pool = [r for r in self.rows if r["held"] == held and r["end"] > r["row0"]]
        if not pool:
            return []
        n = min(self.k, len(pool))
        recent = pool[-max(n, len(pool) // 4):]
        out = [recent[i] for i in self.rng.choice(len(recent), (n + 1) // 2)] + [pool[i] for i in self.rng.choice(len(pool), n // 2)]
        return out


class Learner:
    def __init__(self, model, sampler=None, device="cuda", batch=32, seq=50, lr=1e-4, wd=1e-3, clip=1.0, warm=1000, policy=None, plr=3e-4, every=50, states=64, plan=(128, 16, 4), horizons=(10, 20), chunk=False, value=None, mode=None, heads=False, seed=0):
        self.dev = torch.device(device)
        self.model, self.sampler, self.batch, self.seq, self.clip, self.warm, self.lr = model.to(self.dev), sampler, batch, seq, clip, warm, lr
        self.every, self.states, self.plan, self.horizons, self.chunk = every, states, plan, horizons, chunk
        self.attempts = None
        d = model.d - model.v
        self.hithead = nn.Sequential(nn.Linear(3 * d, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 1)).to(self.dev)
        self.hopt = torch.optim.AdamW(self.hithead.parameters(), lr=3e-4)
        self.policy = (policy or Policy(model.d, model.k, goal=model.d - model.v)).to(self.dev)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        self.popt = torch.optim.AdamW(self.policy.parameters(), lr=plr, weight_decay=wd)
        self.n, self.q, self.hitp, self.prior = 0, None, {"a": -4.0, "b": 1.0, "level": 1.01}, PRIOR.clone().to(self.dev)
        self.amp = lambda: torch.autocast(self.dev.type, torch.bfloat16, enabled=self.dev.type == "cuda")
        self.mode = mode or os.environ.get("JEPA_OBJECTIVE", "on")
        if self.mode not in MODES:
            raise ValueError(f"JEPA_OBJECTIVE must be one of {MODES}")
        self.value = (value or Value(model.d - model.v, model.d - model.v)).to(self.dev)
        self.vtarget = Value(**self.value.cfg).to(self.dev)
        self.vtarget.load_state_dict(self.value.state_dict())
        self.vopt = torch.optim.AdamW(self.value.parameters(), lr=3e-4, weight_decay=wd)
        self.heads, self.gen = heads, torch.Generator(device="cpu").manual_seed(seed)
        if heads:
            for k, q in self.model.named_parameters():
                q.requires_grad_(k.startswith(("ep.", "es.")))

    def outcomes(self, bt):
        B = bt["r"].shape[0]
        if self.mode == "shuffled":
            perm = torch.randperm(B, generator=self.gen).to(self.dev)
            for k in ("r", "src"):
                bt[k] = bt[k][perm]
        bt["evb"], bt["term"] = evbits(bt["src"], bt["flag"])
        return bt

    def vupdate(self, bt, z):
        from couch.agent.ledger import GOAL, RATE
        md, B, L = self.model, *bt["r"].shape
        zp = md.place(z.float())
        hud = hudfeat(bt["cnt"])
        r = bt["r"].float() - RATE["goal"] * ((bt["src"].long() & GOAL) > 0).float()
        end = ends(bt["src"], bt["flag"])
        kind = torch.randint(0, 3, (B,), generator=self.gen).to(self.dev)
        grow = (L // 2 + torch.randint(0, L - L // 2, (B,), generator=self.gen)).to(self.dev)
        arr = (grow - ARRIVE).clamp(min=1)
        if self.mode == "shuffled":
            arr = arr[torch.randperm(B, generator=self.gen).to(self.dev)]
        rows = torch.arange(L, device=self.dev)
        gv = zp[torch.arange(B, device=self.dev), grow]
        gv = torch.where((kind == 0)[:, None], torch.zeros_like(gv), torch.where((kind == 2)[:, None], gv.roll(1, 0), gv))
        hind = (kind == 1)[:, None]
        paid = hind & (rows[None] >= arr[:, None])
        r = r + RATE["goal"] * (hind & (rows[None] == arr[:, None])).float()
        G = gv[:, None].expand(B, L, -1)
        with torch.no_grad():
            vn = self.vtarget(zp, G, paid, hud)
            tgt = vtarget(r, end, vn)
        v = self.value(zp[:, :L - NSTEP], G[:, :L - NSTEP], paid[:, :L - NSTEP], hud[:, :L - NSTEP])
        loss = F.smooth_l1_loss(v, tgt, beta=0.1)
        self.vopt.zero_grad(set_to_none=True)
        loss.backward()
        self.vopt.step()
        if self.n % TCOPY == 0:
            self.vtarget.load_state_dict(self.value.state_dict())
        return {"v_loss": float(loss.detach()), "v_mean": float(v.detach().mean()), "v_std": float(v.detach().std()), "r_events": float((r != 0).float().sum())}

    def update(self, bt):
        bt = self.outcomes(tensors(bt, self.dev))
        self.model.train(not self.heads)
        for g in self.opt.param_groups:
            g["lr"] = self.lr * min(1.0, (self.n + 1) / self.warm)
        with self.amp():
            o = self.model.loss(bt["tokens"], bt["pad"].long(), bt.get("cam"), bt.get("evb"), bt.get("term"), bt.get("foot"), bt.get("par"), keep=True)
        z = o.pop("z")
        self.opt.zero_grad(set_to_none=True)
        o["loss"].backward()
        o["gnorm"] = torch.nn.utils.clip_grad_norm_([q for q in self.model.parameters() if q.requires_grad], self.clip)
        self.opt.step()
        self.n += 1
        vm = self.vupdate(bt, z)
        with torch.no_grad():
            self.prior.mul_(0.99).add_(0.01 * padvec(bt["pad"]).flatten(0, -2).mean(0))
        rate = o.pop("ev_rate", None)
        m = dict(zip(o, torch.stack([v.detach().float() for v in o.values()]).tolist())) | vm
        if rate is not None:
            m["ev_rate"] = [round(x, 5) for x in rate.tolist()]
        if self.every and self.n % self.every == 0 and self.model.k == 1 and not self.heads:
            m |= self.teach(bt)
        if self.attempts is not None and self.n % 5 == 0:
            m |= self.attempt_update()
        return m

    @torch.no_grad()
    def attempt_states(self, rs):
        md, out = self.model, []
        md.eval()
        for r in rs:
            run, b = self.attempts.feed.ar.runs[self.attempts.si], r["body"]
            lo, hi = r["row0"], min(r["end"], r["row0"] + self.attempts.cap)
            x = self.attempts.feed.read(np.array([[self.attempts.si, lo, b]], np.int64), hi - lo + 1)
            with self.amp():
                z = md.encode(x["tokens"].to(self.dev))[0].float()
            out.append((z, x["pad"][0].to(self.dev).long(), r))
        return out

    def attempt_update(self):
        A = self.attempts
        A.poll()
        rs = A.pick()
        if not rs:
            return {}
        succ = {}
        for r in A.rows:
            if r["reward"] >= 1 and not r["held"]:
                succ[r["goal"]] = r
        data = self.attempt_states(rs + [succ[g] for g in {r["goal"] for r in rs} if g in succ])
        goal = {d[2]["goal"]: self.model.place(d[0][-1]) for d in data if d[2]["reward"] >= 1}
        base = {}
        for r in A.rows:
            base.setdefault(r["goal"], []).append(r["reward"])
        loss, n = 0.0, 0
        self.model.train()
        self.policy.train()
        for z, pad, r in data[:len(rs)]:
            g = goal.get(r["goal"])
            if g is None:
                continue
            adv = r["reward"] - float(np.mean(base[r["goal"]]))
            w = float(np.clip(np.exp(adv / A.beta), 0, 20))
            T = len(z) - 1
            left = torch.arange(T, 0, -1, device=self.dev)
            with self.amp():
                lg = self.policy(z[:-1], g.expand(T, -1), left)
            loss = loss + w * self.policy.loss(lg, pad[:-1, None])
            n += 1
        if not n:
            return {}
        self.popt.zero_grad(set_to_none=True)
        (loss / n).backward()
        self.popt.step()
        out = {"awr": float(loss.detach()) / n, "attempts_used": n}
        pairs = [(self.model.place(z[-1]).detach(), goal[r["goal"]], float(r["audit"] if r["audit"] is not None else r["reward"] >= 1)) for z, pad, r in data[:len(rs)] if r["goal"] in goal]
        if pairs:
            e, g, y = (torch.stack([x[k] if k < 2 else torch.tensor(x[k], device=self.dev) for x in pairs]) for k in range(3))
            hl = F.binary_cross_entropy_with_logits(self.hithead(torch.cat([e, g, e * g], -1).float())[:, 0], y.float())
            self.hopt.zero_grad(set_to_none=True)
            hl.backward()
            self.hopt.step()
            out["hit_head_loss"] = float(hl.detach())
        return out

    @torch.no_grad()
    def attempt_eval(self):
        A = self.attempts
        hs = [r for r in A.rows if r["held"] and r["reward"] >= 1][-32:]
        if not hs:
            return {}
        agree, tot, pa, pt = 0, 0, 0, 0
        S, E, it = self.plan
        for z, pad, r in self.attempt_states(hs):
            g = self.model.place(z[-1])
            T = len(z) - 1
            mode = Pad(self.policy(z[:-1], g.expand(T, -1), torch.arange(T, 0, -1, device=self.dev))[:, 0]).mode()
            agree += int((mode[:, 0] == pad[:-1, 0]).sum())
            tot += T
            if T >= 2:
                j = int(self.attempts.rng.integers(1, T))
                with self.amp():
                    best, _, _ = cem(self.model, z[None, :j + 1], padvec(pad[None, :j + 1]), g[None], min(20, T - j), 1, S=S, E=E, iters=it, prior=self.prior, space=self.model.place, chunk=self.chunk, reach=True)
                pa += int(best[0, 0, 0] == pad[j, 0])
                pt += 1
        au = [r for r in A.rows if r["held"] and r["audit"] is not None][-64:]
        ag = None
        if au:
            succ = {r["goal"]: r for r in A.rows if r["reward"] >= 1 and not r["held"]}
            got = [(z, r) for z, pad, r in self.attempt_states([r for r in au if r["goal"] in succ])]
            gz = {r["goal"]: self.model.place(z[-1]) for z, pad, r in self.attempt_states([succ[g] for g in {r["goal"] for _, r in got}])}
            if got:
                pr = torch.stack([torch.sigmoid(self.hithead(torch.cat([self.model.place(z[-1]), gz[r["goal"]], self.model.place(z[-1]) * gz[r["goal"]]], -1).float()))[0] for z, r in got])
                ag = float(((pr.cpu() >= 0.5).float() == torch.tensor([float(r["audit"] >= 0.5) for _, r in got])).float().mean())
        recent = A.rows[-50:]
        pol, pln = agree / max(tot, 1), pa / max(pt, 1)
        return {"hit_head_audit_agreement": ag, "audited_heldout": len(au), "heldout_success_stick_agreement": pol, "planner_success_stick_agreement": pln, "blend": bool(pt >= 10 and pol > pln), "deaths_per_attempt_last50": float(np.mean([r["died"] for r in recent])) if recent else None}

    @torch.no_grad()
    def targets(self, z, pad, b, t, h):
        md = self.model
        P = md.ctx
        i = torch.arange(P, device=z.device)
        zc = z[b[:, None], t[:, None] - P + 1 + i]
        ac = padvec(pad[b[:, None], t[:, None] - P + 1 + i])
        g = md.moment(z[b[:, None], (t + h)[:, None] + torch.tensor([-20, -10, 0, 10, 20], device=z.device)])
        S, E, it = self.plan
        best = torch.zeros(len(b), 9, dtype=torch.long, device=z.device)
        for hh in h.unique().tolist():
            j = (h == hh).nonzero().flatten()
            plan, _, _ = cem(md, zc[j], ac[j], g[j], hh, 1, S=S, E=E, iters=it, prior=self.prior, space=md.place, chunk=self.chunk)
            best[j] = plan[:, 0]
        return z[b, t], g, best

    def teach(self, bt):
        md = self.model
        md.eval()
        with self.amp(), torch.no_grad():
            z = md.encode(bt["tokens"]).float()
        B, T = z.shape[:2]
        hmax = max(self.horizons) + 20
        if T - 1 - hmax < md.ctx - 1:
            md.train()
            return {}
        b = torch.randint(0, B, (self.states,), device=z.device)
        t = torch.randint(md.ctx - 1, T - hmax, (self.states,), device=z.device)
        h = torch.tensor(self.horizons, device=z.device)[torch.randint(0, len(self.horizons), (self.states,), device=z.device)]
        with self.amp():
            zt, g, best = self.targets(z, bt["pad"].long(), b, t, h)
        md.train()
        l = self.distill(zt, g, h, best[:, None])
        with torch.no_grad():
            mode = Pad(self.policy(zt, g, h)[:, 0]).mode()
            lp = bt["pad"].long()[b, t]
        return {"distill": l, "pol_stick": float((mode[:, 0] == best[:, 0]).float().mean()), "pol_btn": float((mode[:, 1:] == best[:, 1:]).float().mean()),
                "plan_vs_logged_stick": float((best[:, 0] == lp[:, 0]).float().mean())}

    @torch.no_grad()
    def calibrate(self, feed, n=1024, rate=0.05):
        self.hitp = calibrate(self.model, feed, n, rate, self.amp)
        return self.hitp

    def distill(self, z, g, left, plan):
        self.policy.train()
        with self.amp():
            lg = self.policy(z, g, left)
        l = self.policy.loss(lg, plan)
        self.popt.zero_grad(set_to_none=True)
        l.backward()
        self.popt.step()
        return float(l.detach())

    def step(self):
        if self.q is None:
            self.q = self.sampler.stream(self.batch, self.seq) if hasattr(self.sampler, "stream") else None
        bt = self.q.get() if self.q is not None else self.sampler.sample(self.batch, self.seq)
        return None if bt is None else self.update(bt)

    def state_dict(self):
        cur = self.sampler.state_dict() if hasattr(self.sampler, "state_dict") else getattr(self.sampler, "cursor", None)
        return {"cfg": self.model.cfg, "pcfg": self.policy.cfg, "model": self.model.state_dict(), "policy": self.policy.state_dict(), "opt": self.opt.state_dict(), "popt": self.popt.state_dict(),
                "step": self.n, "cursor": cur, "hit": dict(self.hitp), "prior": self.prior.cpu(), "hithead": self.hithead.state_dict(),
                "vcfg": self.value.cfg, "value": self.value.state_dict(), "vtarget": self.vtarget.state_dict(), "vopt": self.vopt.state_dict(), "objective": self.mode, "unit": getattr(self, "unit", None)}

    def load_state_dict(self, st):
        self.model.load_state_dict(st["model"])
        self.policy.load_state_dict(st["policy"])
        if "opt" in st:
            self.opt.load_state_dict(st["opt"])
            self.popt.load_state_dict(st["popt"])
        self.n, self.hitp = st.get("step", 0), dict(st.get("hit", self.hitp))
        self.prior = st.get("prior", self.prior).to(self.dev)
        if "hithead" in st:
            self.hithead.load_state_dict(st["hithead"])
        if "value" in st:
            self.value.load_state_dict(st["value"])
            self.vtarget.load_state_dict(st.get("vtarget", st["value"]))
            if "vopt" in st and not self.heads:
                self.vopt.load_state_dict(st["vopt"])
        self.unit = st.get("unit")
        cur = st.get("cursor")
        if cur is not None and self.sampler is not None:
            if hasattr(self.sampler, "load_state_dict"):
                self.sampler.load_state_dict(cur)
            else:
                self.sampler.cursor = cur

    def save(self, path):
        tmp = Path(str(path) + ".tmp")
        torch.save(self.state_dict(), tmp)
        tmp.replace(path)

    @classmethod
    def build(cls, st, sampler=None, device="cuda", **kw):
        m, p = Model(**st["cfg"]), Policy(**st["pcfg"])
        lr = cls(m, sampler, device, policy=p, **kw)
        lr.load_state_dict(st)
        return lr


MOMENT, HIST = (-20, -10, 0, 10, 20), 150
GOALCTX, FAST = tuple(range(-SLOW + 1, 1)), (-20, -15, -10, -5, 0)


@torch.no_grad()
def calibrate(model, feed, n=1024, rate=0.05, amp=None, split="held"):
    model.eval()
    keys = feed.keys(n, 41, split, np.zeros(n, bool))
    zs = []
    for i in range(0, n, 64):
        tok = feed.read(keys[i:i + 64], 41)["tokens"].to(next(model.parameters()).device)
        with (amp() if amp else torch.autocast(tok.device.type, torch.bfloat16, enabled=tok.device.type == "cuda")):
            zs.append(model.encode(tok).float())
    z = torch.cat(zs)
    c, m = model.place(z[:, 20]), model.moment(z[:, [20 + o for o in MOMENT]])
    other = [np.flatnonzero((keys[:, 0] == keys[i, 0]) & (keys[:, 2] != keys[i, 2])) for i in range(n)]
    pick = torch.tensor([int(np.random.default_rng(i).choice(o)) if len(o) else -1 for i, o in enumerate(other)], device=z.device)
    ok = pick >= 0
    dr = (c[ok] - m[pick[ok]]).pow(2).mean(-1)
    ds = (c - m).pow(2).mean(-1)
    if not len(dr):
        return {"a": -1.0, "b": 0.0, "level": 1.01, "separable": False, "pairs": 0}
    tau = float(torch.quantile(dr, rate))
    self_rate = float((ds < tau).float().mean())
    lag = {f"lag{L}_rate": round(float(((model.place(z[:, 20 - L]) - m).pow(2).mean(-1) < tau).float().mean()), 4) for L in (10, 20)}
    sep = self_rate > 0.5
    k = 10.0 / max(tau, 1e-6)
    harm = harmcal(model, feed, amp, split)
    return harm | {"a": -k, "b": k * tau, "level": 1.01, "tau_level": 0.5, "tau": tau, "random_pair_rate": rate, "same_moment_rate": round(self_rate, 4), "separable": sep, "pairs": int(ok.sum())} | lag | {
            "rule": "diagnostic only: p(hit) >= tau_level where at most 5% of held-out random frame-vs-moment pairs (same store, different body) are hits; level > 1 so no goal ends on hit (live, short-lag and other-body goals read as hits at once); lagN_rate = own frame N ticks before the moment's centre judged a hit"}


def light_frames(rec, v):
    if v in rec.cache:
        rec.cache.move_to_end(v)
        return rec.cache[v]
    i, r, b = int(rec.S[v]), int(rec.R[v]), int(rec.B[v])
    run = rec.runs[i]
    rows = np.clip(np.arange(r - SLOW + 1, r + 1), run.lbeg[r, b], r)
    out = {"tok": np.asarray(run.v["tok"][rows, b]), "pad": np.asarray(run.v["pad"][rows, b]).astype(np.int64), "ref": {"store": str(run.root), "row": r, "body": b}}
    rec.cache[v] = out
    while len(rec.cache) > 512:
        rec.cache.popitem(last=False)
    return out


HARM = ("lives", "term")


@torch.no_grad()
def harmcal(model, feed, amp=None, split="held", n=2000, cap=600, seed=0):
    from couch.agent.wm import EV
    H, rng, dev = model.ctx, np.random.default_rng(seed), next(model.parameters()).device
    L = H + 1
    pos = []
    for si, run in enumerate(feed.ar.runs):
        feed.evb(si, 0, 0, 1)
        ev = feed.evs[si]
        for b in feed.ar.bodies[split][si]:
            rows = np.flatnonzero(run.term[:run.R, b]) + 1
            if len(ev):
                rows = np.r_[rows, np.flatnonzero((np.asarray(ev[:min(run.R, len(ev)), b]) & 1) > 0)]
            for r in rows:
                t0 = int(r) - int(rng.integers(0, 5)) - H
                if t0 >= 0 and t0 + L <= run.R and run.send[t0, b] >= t0 + L - 1:
                    pos.append((si, t0, int(b)))
    if len(pos) < 20:
        return {"harm_op": float("inf"), "harm_positives": len(pos)}
    pos = [pos[i] for i in rng.permutation(len(pos))[:cap]]
    try:
        neg = feed.keys(len(pos), L, split, np.zeros(len(pos), bool))
    except ValueError:
        return {"harm_op": float("inf"), "harm_positives": len(pos)}
    j = [EV.index(h) for h in HARM]

    def score(keys):
        out = []
        for i in range(0, len(keys), 32):
            x = feed.read(np.asarray(keys[i:i + 32], np.int64), L)
            tok, pad = x["tokens"].to(dev), x["pad"].to(dev)
            with (amp() if amp else torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda")):
                pr = torch.sigmoid(model.event(model.predict(model.encode(tok)[:, :-1], padvec(pad[:, :-1]))[:, -1].float()).float())
            out.append(pr[..., j, 0].amax(-1).cpu())
        return torch.cat(out)

    pp, pn = score(pos), score(neg)
    op = float(pp.median())
    return {"harm_op": op, "harm_positives": len(pos), "harm_pos_median": round(op, 5), "harm_neg_median": round(float(pn.median()), 5), "harm_neg_above_op": round(float((pn >= op).float().mean()), 4),
            "harm_rule": "harm_op = the median predicted lives-drop/terminal-within-5-ticks probability on held-out states 1-5 ticks before a stable lives drop or a terminal transition; the planner pays p/harm_op (1 = a typical pre-death state) on top of the goal cost normalised to [0, 1] across candidates"}


def ten(x, dev):
    return (x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x))).to(dev)


def num(x):
    x = float(x)
    return None if x != x else round(x, 5)


class Agent:
    def __init__(self, model, policy, n, device, st=None, plan=True, horizon=20, hz=2.0, search=(128, 16, 4), chunk=True):
        self.dev = torch.device(device)
        self.model, self.policy = model.to(self.dev).eval(), policy.to(self.dev).eval()
        self.n, self.ckpt, self.plan, self.lock = n, st, plan, threading.RLock()
        st = st or {}
        self.hitp, self.prior = dict(st.get("hit", {"a": -4.0, "b": 1.0, "level": 1.01})), st.get("prior", PRIOR).to(self.dev)
        self.level = float(self.hitp["level"])
        self.z = torch.zeros(n, model.ctx, model.d, device=self.dev)
        self.a = torch.tensor(NEUTRAL, device=self.dev).repeat(n, model.ctx, 1)
        self.len = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.tick = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.gdim = model.d - model.v
        self.goal, self.left = torch.zeros(n, self.gdim + (model.slow.ds if model.slow is not None else 0), device=self.dev), torch.zeros(n, dtype=torch.long, device=self.dev)
        self.plans = torch.zeros(n, max(horizon, 2 * SLOW), 9, dtype=torch.long, device=self.dev)
        self.plen = torch.full((n,), horizon, dtype=torch.long, device=self.dev)
        self.ptick = torch.full((n,), -10 ** 9, dtype=torch.long, device=self.dev)
        self.horizon, self.hz, self.search, self.version, self.pver, self.nplan, self.ptimes, self.blend, self.chunk, self.slowleft = horizon, hz, search, 0, -1, 0, [], False, chunk, 100
        self.learner, self.thread, self.planner, self.alive, self.planning, self.info, self.llock = None, None, None, False, False, {}, threading.Lock()
        self.err, self.moment, self.train_device, self.live_store, self.feed = np.full(n, np.nan, np.float32), GOALCTX, "cuda:1", None, None
        self.tok, self.gframes, self.gframe, self.recall, self.rmode, self.rlast = None, {}, [None] * n, None, "off", 0.0
        self.rstat = {"replans": 0, "subgoal_replans": 0, "ticks_to_goal": [], "goals": {}}
        self.goalkind, self.cost, self.ainfo, self.hour, self.src, self.ups, self.blog = os.environ.get("JEPA_GOAL", "frame"), os.environ.get("JEPA_COST", "reach"), {}, time.time(), None, [], []
        self.harm, self.hstat = os.environ.get("JEPA_HARM", "off") == "on", []
        self.chunks, self.xp, self.pstream = Chunks(n, FACT, int(time.time()) % 2 ** 31), np.zeros(n, bool), None
        self.amp = lambda: torch.autocast(self.dev.type, torch.bfloat16, enabled=self.dev.type == "cuda")
        self.objective = os.environ.get("JEPA_OBJECTIVE", "off")
        if self.objective not in MODES:
            raise ValueError(f"JEPA_OBJECTIVE must be one of {MODES}")
        self.free = os.environ.get("JEPA_FREEPLAN", "0") == "1"
        if self.free and self.objective == "off":
            raise ValueError("JEPA_FREEPLAN needs JEPA_OBJECTIVE on or shuffled")
        self.value = Value(**st.get("vcfg", {"d": self.gdim, "g": self.gdim})).to(self.dev).eval()
        if "value" in st:
            self.value.load_state_dict(st["value"])
        elif self.objective != "off":
            raise ValueError("JEPA_OBJECTIVE is on but the checkpoint has no value head")
        self.unit = st.get("unit")
        if self.objective != "off" and not self.unit:
            raise ValueError("JEPA_OBJECTIVE is on but the checkpoint has no goal-distance unit")
        self.paid, self.hud = torch.zeros(n, dtype=torch.bool, device=self.dev), torch.zeros(n, 6, device=self.dev)
        self.route = np.full(n, -1, np.int64)
        self.src, self.pver_of = np.zeros(n, np.uint8), torch.full((n,), -1, dtype=torch.long, device=self.dev)
        self.plog, self.pbuf = None, []

    @torch.no_grad()
    def observe(self, tok, thumb, hud, pad, first):
        tok, pad, first = ten(tok, self.dev), ten(pad, self.dev), ten(first, self.dev).bool()
        nt = torch.tensor(NEUTRAL, device=self.dev)
        with self.lock, self.amp():
            self.len = torch.where(first, 0, self.len)
            self.a = torch.where(first[:, None, None], nt, self.a)
            self.a = torch.cat([self.a[:, 1:], torch.where(first[:, None], nt, pad.long())[:, None]], 1)
            z = self.model.encode(tok).float()
            if self.model.k == 1:
                zp = self.model.predict(self.z[:, -ERRCTX:], padvec(self.a[:, -ERRCTX:]))[:, -1].float()
                e = (self.model.place(zp) - self.model.place(z)).pow(2).mean(-1)
                self.err = torch.where(first | (self.len == 0), float("nan"), e).cpu().numpy().astype(np.float32)
            self.z = torch.cat([self.z[:, 1:], z[:, None]], 1)
            self.len = (self.len + 1).clamp(max=self.model.ctx)
            self.tick += 1
            self.tok = tok.clone()
            h = {"z": self.z.clone(), "a": self.a.clone(), "len": self.len.clone()}
        return h, z

    @torch.no_grad()
    def encode_goal(self, tok, thumb=None, hud=None, pad=None, remember=True):
        g = self.goalvec(tok, pad)
        if remember:
            t = ten(tok, self.dev)
            for v, c in zip(g, t[:, -1] if t.dim() == 5 else t):
                self.gframes[v.cpu().numpy().tobytes()] = c.clone()
            while len(self.gframes) > 256:
                self.gframes.pop(next(iter(self.gframes)))
        return g

    @torch.no_grad()
    def goalvec(self, tok, pad=None):
        tok = ten(tok, self.dev)
        with self.lock, self.amp():
            z = self.model.encode(tok if tok.dim() == 5 else tok[:, None]).float()
            M = z.shape[1]
            if self.goalkind == "moment":
                fast = self.model.moment(z[:, [o + M - 1 for o in FAST if o + M - 1 >= 0]] if M == len(self.moment) else z)
            else:
                fast = self.model.place(z[:, -1])
            if self.model.slow is None:
                return fast
            if M == SLOW:
                pv = ten(pad, self.dev).long() if pad is not None else torch.tensor(NEUTRAL, device=self.dev).expand(len(z), SLOW, -1)
                slow = self.model.slowstate(z, pv)[:, 0].float()
            else:
                slow = torch.zeros(len(z), self.model.slow.ds, device=self.dev)
            return torch.cat([fast, slow], -1)

    @torch.no_grad()
    def act(self, h, z, goal, left):
        goal, left, z = ten(goal, self.dev).float(), ten(left, self.dev).long(), ten(z, self.dev).float()
        has, graw = left > 0, goal
        if goal.shape[-1] == self.gdim:
            goal = torch.cat([goal, torch.zeros(len(goal), self.goal.shape[-1] - self.gdim, device=self.dev)], -1)
        hot = lambda p: torch.cat([F.one_hot(p[..., 0].long(), 25).float(), p[..., 1:].float()], -1)
        with self.lock, self.amp():
            new = ~has | (left > self.left) | (goal != self.goal).any(-1)
            self.ptick = torch.where(new, -10 ** 9, self.ptick)
            for i in new.nonzero().flatten().tolist():
                self.gframe[i] = self.gframes.get(graw[i].cpu().numpy().tobytes()) if has[i] else None
                self.route[i] = -1
            self.goal, self.left = torch.where(has[:, None], goal, self.goal), left.clone()
            j = self.tick - self.ptick
            use = has & (j >= 0) & (j < self.plen)
            probs = hot(torch.tensor(NEUTRAL, device=self.dev)).expand(self.n, -1)
            if self.blend:
                probs = Pad(self.policy(z, goal[:, :self.gdim], left)[:, 0]).probs
            if use.any() and not self.blend:
                probs = torch.where(use[:, None], hot(self.plans[torch.arange(self.n, device=self.dev), j.clamp(0, self.plans.shape[1] - 1)]), probs)
            free = ~has & (j >= 0) & (j < self.plen) & self.free
            if free.any():
                probs = torch.where(free[:, None], hot(self.plans[torch.arange(self.n, device=self.dev), j.clamp(0, self.plans.shape[1] - 1)]), probs)
            cmd = has | free
            probs = torch.where(cmd[:, None], probs, hot(torch.as_tensor(self.chunks.step(), device=self.dev)))
            self.xp = (~cmd).cpu().numpy()
            src = torch.where(~cmd, 3, torch.where(torch.as_tensor(self.blend, device=self.dev) & has, 2, torch.where(use | free, 1, 0)))
            self.src = src.to(torch.uint8).cpu().numpy()
        if self.plan and self.planner is None:
            self.plan_start()
        return Pad.from_probs(probs)

    @torch.no_grad()
    def context(self, paid, cnt):
        with self.lock:
            self.paid = torch.as_tensor(np.asarray(paid, bool), device=self.dev)
            self.hud = hudfeat(np.asarray(cnt)).to(self.dev)

    @torch.no_grad()
    def hit(self, h, z, goal):
        d = (self.model.place(ten(z, self.dev).float()) - ten(goal, self.dev).float()[:, :self.gdim]).pow(2).mean(-1)
        return torch.sigmoid(self.hitp["a"] * d + self.hitp["b"])

    def harmfn(self):
        op = self.hitp.get("harm_op", float("inf"))
        if not self.harm or not np.isfinite(op):
            return None
        j = [EVN.index(h) for h in HARM]
        md = self.pmodel
        return lambda zs: torch.sigmoid(md.event(zs).float())[..., j, 0].amax(-1).amax(-1) / op

    def plan_start(self):
        with self.lock:
            if self.planner is not None:
                return
            self.planning = True
            self.pmodel = Model(**self.model.cfg).to(self.dev).eval()
            self.pvalue = Value(**self.value.cfg).to(self.dev).eval()
            self.pstream = torch.cuda.Stream(self.dev) if self.dev.type == "cuda" and os.environ.get("JEPA_PSTREAM", "1") != "0" else None
            self.planner = threading.Thread(target=self.plan_loop, daemon=True)
        self.planner.start()

    @torch.no_grad()
    def plan_loop(self):
        S, E, it = self.search
        while self.planning:
            t0 = time.time()
            try:
                with self.lock:
                    if self.pver != self.version:
                        self.pmodel.load_state_dict(self.model.state_dict())
                        self.pvalue.load_state_dict(self.value.state_dict())
                        self.pver = self.version
                    live = ((self.left > 0) | torch.as_tensor(self.free, device=self.dev)) & (self.len > 1)
                    slow = live & (self.left >= self.slowleft) & (self.goal[:, self.gdim:].abs().sum(-1) > 0) & (self.len >= SLOW) if self.pmodel.slow is not None else torch.zeros_like(live)
                    snap = {k: (self.z[m].clone(), self.a[m].clone(), torch.where((self.left[m] > 0)[:, None], self.goal[m], torch.zeros_like(self.goal[m])), self.tick[m].clone(), m.nonzero().flatten()) for k, m in (("fast", live & ~slow), ("slow", slow))}
                    ctx = (self.paid.clone(), self.hud.clone(), self.left.clone())
                    rq = [i for i in live.nonzero().flatten().tolist() if self.gframe[i] is not None] if self.recall is not None else []
                    rtok = self.tok[rq].clone() if rq else None
                if rq:
                    self.recall_tick(snap, rq, rtok)
                cs = self.pstream
                if cs is not None:
                    cs.wait_stream(torch.cuda.current_stream(self.dev))
                done = []
                for kind, (zc, a, g, tk, idx) in snap.items():
                    if not len(idx):
                        continue
                    with (torch.cuda.stream(cs) if cs is not None else contextlib.nullcontext()), self.amp():
                        if kind == "fast":
                            ac = padvec(torch.cat([a[:, 1:], a[:, -1:]], 1))
                            hinfo = {}
                            ob = self.objfn(g[:, :self.gdim], ctx[0][idx], ctx[1][idx], ctx[2][idx] > 0) if self.objective != "off" else None
                            best, _, _ = cem(self.pmodel, zc, ac, g[:, :self.gdim], self.horizon, 1, S=S, E=E, iters=it, prior=self.prior, space=self.pmodel.place, chunk=self.chunk, reach=self.cost == "reach", harm=self.harmfn(), info=hinfo, objective=ob)
                            if ob is not None and "parts" in hinfo:
                                self.pbuf.append((idx.cpu().numpy(), tk.cpu().numpy(), hinfo["parts"].float().cpu().numpy(), hinfo["spread"].float().cpu().numpy(), self.pver))
                            if "harm" in hinfo:
                                self.hstat = (self.hstat + [float(hinfo["harm"].mean()), float(hinfo["harm"].amin(1).mean())])[-200:]
                        else:
                            s0 = self.pmodel.slowstate(zc[:, -SLOW:], torch.cat([a[:, -SLOW + 1:], a[:, -1:]], 1))[:, 0]
                            sl = self.pmodel.slow
                            roll = lambda pv: sl.step(sl.step(s0[:, None].expand(-1, pv.shape[1], -1), pv[:, :, :SLOW]), pv[:, :, SLOW:])
                            best, _, _ = cem(self.pmodel, zc, None, g[:, self.gdim:], 2 * SLOW, 1, S=4 * S, E=4 * E, iters=it, prior=self.prior, chunk=self.chunk, roll=roll)
                    done.append((idx, best, tk))
                if cs is not None:
                    cs.synchronize()
                    for _, best, _ in done:
                        best.record_stream(torch.cuda.current_stream(self.dev))
                with self.lock:
                    for idx, best, tk in done:
                        self.plans[idx, :best.shape[1]], self.ptick[idx], self.plen[idx] = best, tk, best.shape[1]
                        self.pver_of[idx] = self.pver
                        self.nplan += len(idx)
                    if done:
                        self.ptimes = (self.ptimes + [(time.time(), time.time() - t0, sum(len(d[0]) for d in done))])[-200:]
                self.flushlog()
            except Exception as e:
                self.info = dict(self.info, plan_error=repr(e))
            time.sleep(max(0.0, 1.0 / self.hz - (time.time() - t0)))

    def objfn(self, goal, paid, hud, has):
        from couch.agent.ledger import RATE
        md, V, H, unit = self.pmodel, self.pvalue, self.horizon, float(self.unit)

        def f(zs, gcost):
            N, S = zs.shape[:2]
            zl = zs[:, :, -1]
            p = torch.sigmoid(md.event(zl).float())[..., 1]
            rhat = RATE["stars"] * p[..., 2] + RATE["coins"] * p[..., 1] - RATE["lives"] * torch.maximum(p[..., 0], p[..., 3])
            v = (GAMMA ** H) * V(md.place(zl), goal[:, None].expand(N, S, -1), paid[:, None].expand(N, S), hud[:, None].expand(N, S, -1))
            gt = torch.where(has[:, None], LAM * gcost / unit, torch.zeros_like(gcost))
            return rhat + v, torch.stack([gt, rhat, v], -1)
        return f

    def flushlog(self):
        if self.plog is None or not self.pbuf:
            self.pbuf = []
            return
        with open(self.plog, "a") as fh:
            for idx, tk, parts, spread, ver in self.pbuf:
                for i, t, pt, sp in zip(idx.tolist(), tk.tolist(), parts.tolist(), spread.tolist()):
                    fh.write(json.dumps({"body": i, "tick": t, "goal": round(pt[0], 5), "reward": round(pt[1], 6), "value": round(pt[2], 5), "cost": round(pt[0] - pt[1] - pt[2], 5), "spread": round(sp, 5), "version": ver}) + "\n")
        self.pbuf = []

    def attach_recall(self, mode="on", index="/home/yezus/agent/runs/s5/recall/index.pt", seed=0):
        from couch.agent.archive import Archive
        from couch.agent.recall import Recall
        self.rmode = mode
        if mode == "off":
            return
        if not Path(index).exists():
            raise FileNotFoundError(f"recall index {index} is missing (scripts/recall_eval.py writes it)")
        st = torch.load(index, map_location="cpu", weights_only=False)
        rec = Recall(Archive(st["roots"]), self.dev, build=False)
        rec.load(st)
        rec.frames = types.MethodType(light_frames, rec)
        if mode == "shuffled":
            sh = rec.pairs.copy()
            sh[:, 1] = np.random.default_rng(seed).permutation(sh[:, 1])
            rec.graph(sh)
        self.recall = rec

    @torch.no_grad()
    def recall_tick(self, snap, rq, rtok):
        gfs = [self.gframe[i] for i in rq]
        res = self.recall.subgoals(rtok, gfs)
        sub = {i: r for i, r in zip(rq, res) if r[0] is not None and r[1] > 0}
        for i in rq:
            key = id(self.gframe[i])
            g = self.rstat["goals"].setdefault(key, {"replans": 0, "subgoal": 0, "ticks_to_goal": []})
            g["replans"] += 1
            self.rstat["replans"] += 1
            if i in sub:
                g["subgoal"] += 1
                ttg = int(sub[i][0].get("total", sub[i][0]["left"]))
                with self.lock:
                    if self.gframe[i] is gfs[rq.index(i)]:
                        self.route[i] = ttg
                g["ticks_to_goal"].append(ttg)
                self.rstat["subgoal_replans"] += 1
                self.rstat["ticks_to_goal"] = (self.rstat["ticks_to_goal"] + [ttg])[-500:]
        while len(self.rstat["goals"]) > 100:
            self.rstat["goals"].pop(next(iter(self.rstat["goals"])))
        if not sub:
            return
        gv = self.goalvec(torch.stack([torch.as_tensor(sub[i][0]["tok"]) for i in sub]).to(self.dev), torch.stack([torch.as_tensor(sub[i][0]["pad"]) for i in sub]).to(self.dev))
        for kind, (zc, a, g, tk, idx) in list(snap.items()):
            hitm = [j for j, i in enumerate(idx.tolist()) if i in sub]
            if not hitm:
                continue
            g = g.clone()
            for j in hitm:
                g[j, :gv.shape[1]] = gv[list(sub).index(idx[j].item())]
            if kind == "slow":
                f = snap["fast"]
                keep = [j for j in range(len(idx)) if j not in hitm]
                move = torch.tensor(hitm, dtype=torch.long, device=idx.device)
                snap["fast"] = tuple(torch.cat([x, y[move]]) for x, y in zip(f, (zc, a, g, tk, idx)))
                kk = torch.tensor(keep, dtype=torch.long, device=idx.device)
                snap["slow"] = tuple(y[kk] for y in (zc, a, g, tk, idx))
            else:
                snap["fast"] = (zc, a, g, tk, idx)

    def versions(self):
        import subprocess
        here = Path(__file__).resolve().parent
        head = subprocess.run(["g" + "it", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip()
        return {"code_commit": head, "parent_checkpoint": self.src, "step": int((self.ckpt or {}).get("step", 0)), "goal": self.goalkind, "cost": self.cost, "harm": self.harm, "harm_op": self.hitp.get("harm_op"),
                "recall": self.rmode, "recall_index": os.environ.get("JEPA_RECALL_INDEX", "/home/yezus/agent/runs/s5/recall/index.pt") if self.rmode != "off" else None, "chunk": self.chunk,
                "objective": self.objective, "unit": self.unit, "lambda": LAM, "gamma": GAMMA, "nstep": NSTEP, "free": self.free,
                "search": list(self.search), "horizon": self.horizon, "hz": self.hz, "hit_level": self.level, "moment": list(self.moment), "model_cfg": self.model.cfg}

    def state_dict(self):
        if self.learner is not None:
            with self.llock:
                return self.learner.state_dict()
        if self.ckpt is not None:
            return self.ckpt
        return {"cfg": self.model.cfg, "pcfg": self.policy.cfg, "model": self.model.state_dict(), "policy": self.policy.state_dict(), "step": 0, "hit": self.hitp, "prior": self.prior.cpu(),
                "vcfg": self.value.cfg, "value": self.value.state_dict(), "unit": self.unit}

    def load_state_dict(self, st):
        with self.lock:
            self.model.load_state_dict(st["model"])
            self.policy.load_state_dict(st["policy"])
            self.hitp, self.prior = dict(st.get("hit", self.hitp)), st.get("prior", self.prior).to(self.dev)
            self.level, self.ckpt = float(self.hitp["level"]), st
            self.version += 1

    def save(self, path):
        tmp = Path(str(path) + ".tmp")
        torch.save(self.state_dict(), tmp)
        tmp.replace(path)

    def start(self, archive=None, device=None, sync=50, learn=True, **kw):
        if self.plan:
            self.plan_start()
        if not learn:
            return
        if archive is None:
            from couch.agent.archive import Archive, stores
            live = [Path(self.live_store.root)] if self.live_store is not None else []
            archive = Feed(Archive(stores() + live), self.model.ctx)
        self.feed = archive
        self.learner = Learner.build(self.state_dict(), archive, device or self.train_device, mode=self.objective, **kw)
        if self.live_store is not None and hasattr(archive, "ar"):
            self.learner.attempts = Attempts(archive, self.live_store.root)
        self.alive = True
        self.thread = threading.Thread(target=self.loop, args=(sync,), daemon=True)
        self.thread.start()

    def loop(self, sync):
        try:
            while self.alive:
                with self.llock:
                    m = self.learner.step()
                    if self.learner.n % 200 == 0 and hasattr(getattr(self.feed, "ar", None), "refresh"):
                        with self.feed.lock:
                            self.feed.ar.refresh()
                if m is None:
                    time.sleep(1.0)
                    continue
                self.info = {k: v for k, v in m.items() if isinstance(v, (int, float, list))} | {"step": self.learner.n} | self.ainfo
                self.ups.append(time.time())
                self.ups = [x for x in self.ups if x > time.time() - 3600]
                self.info["updates_last_hour"] = len(self.ups)
                if self.learner.attempts is not None and self.learner.n % 200 == 0:
                    self.ainfo = dict(self.learner.attempts.stats) | self.learner.attempt_eval()
                    self.blend = bool(self.ainfo.get("blend", False))
                    self.blog = (self.blog + [{"t": round(time.time()), "step": self.learner.n, "policy": self.ainfo.get("heldout_success_stick_agreement"), "planner": self.ainfo.get("planner_success_stick_agreement"), "blend": self.blend}])[-24:]
                    self.info["blend_log"] = self.blog
                if time.time() - self.hour > 3600:
                    self.hour = time.time()
                    d = Path(os.environ.get("JEPA_CKPT_DIR", str(Path(self.live_store.root).parent) if self.live_store is not None else "."))
                    with self.llock:
                        self.learner.calibrate(self.feed)
                        self.learner.save(d / f"gate_{self.learner.n:07d}.pt")
                    self.info = dict(self.info, last_checkpoint=str(d / f"gate_{self.learner.n:07d}.pt"))
                if self.recall is not None and self.live_store is not None and time.time() - self.rlast > 60:
                    self.rlast = time.time()
                    try:
                        self.recall.refresh(self.live_store)
                    except Exception as e:
                        self.info = dict(self.info, recall_refresh_error=repr(e))
                if self.learner.n % sync == 0:
                    self.pull()
        except Exception as e:
            self.info = dict(self.info, error=repr(e))
            self.alive = False

    def pull(self):
        with self.llock:
            ms = {k: v.to(self.dev, copy=True) for k, v in self.learner.model.state_dict().items()}
            ps = {k: v.to(self.dev, copy=True) for k, v in self.learner.policy.state_dict().items()}
            vs = {k: v.to(self.dev, copy=True) for k, v in self.learner.value.state_dict().items()}
            hp, pr = dict(self.learner.hitp), self.learner.prior.to(self.dev, copy=True)
        with self.lock:
            self.model.load_state_dict(ms)
            self.policy.load_state_dict(ps)
            self.value.load_state_dict(vs)
            self.hitp, self.level, self.prior = hp, float(hp["level"]), pr
            self.version += 1

    def stop(self):
        self.alive, self.planning = False, False
        for t in (self.thread, self.planner):
            if t is not None:
                t.join(timeout=60)

    def stats(self):
        with self.lock:
            e = self.err[np.isfinite(self.err)]
            has = (self.left > 0) & (self.ptick >= 0)
            age = (self.tick - self.ptick)[has].float().cpu().numpy()
            pt = [x for x in self.ptimes if x[0] > time.time() - 60]
            out = {"err_mean": num(e.mean()) if len(e) else None, "err_p50": num(np.percentile(e, 50)) if len(e) else None, "err_p99": num(np.percentile(e, 99)) if len(e) else None,
                   "plan_age_p50": num(np.percentile(age, 50)) if len(age) else None, "plan_age_p99": num(np.percentile(age, 99)) if len(age) else None,
                   "replans_per_s": num(sum(x[2] for x in pt) / max(1.0, min(60.0, time.time() - pt[0][0] + 1.0 / self.hz))) if pt else 0.0, "plan_ms_p99": num(1000 * np.percentile([x[1] for x in pt], 99)) if pt else None, "plans": int(self.nplan),
                   "level": float(self.level), "running": bool(self.alive), "planning": bool(self.planning),
                   "harm": bool(self.harm and np.isfinite(self.hitp.get("harm_op", float("inf")))), "harm_cost_mean": num(np.mean(self.hstat[0::2])) if self.hstat else None, "harm_cost_best_mean": num(np.mean(self.hstat[1::2])) if self.hstat else None}
        if self.rmode != "off":
            tt = self.rstat["ticks_to_goal"]
            out |= {"recall": self.rmode, "recall_replans": self.rstat["replans"], "recall_subgoal_replans": self.rstat["subgoal_replans"],
                    "recall_ticks_to_goal_p50": num(np.percentile(tt, 50)) if tt else None, "recall_goals": [[g["replans"], g["subgoal"], int(np.median(g["ticks_to_goal"])) if g["ticks_to_goal"] else None] for g in list(self.rstat["goals"].values())[-20:]]}
        if self.feed is not None and self.live_store is not None:
            out |= {"live_rows": int(self.feed.ar.runs[-1].R), "live_windows": int(self.feed.drawn.get(len(self.feed.ar.runs) - 1, 0))}
        return out | {k: v for k, v in self.info.items() if isinstance(v, (int, float, str, list)) and not isinstance(v, bool)}


def load(path="init", n=1, factors=FACT, device="cuda", plan=True, train_device="cuda:1", horizon=20, hz=2.0, search=(128, 16, 4), chunk=True, recall=None, **cfg):
    if tuple(factors) != FACT:
        raise ValueError(f"the JEPA pad layout is {FACT}, got {tuple(factors)}")
    st = None
    if path not in (None, "", "init") and Path(path).exists():
        st = torch.load(path, map_location="cpu", weights_only=False)
    elif path not in (None, "", "init"):
        print(f"learn.load: {path} does not exist, fresh init", flush=True)
    m = Model(**((st["cfg"] | {k: v for k, v in cfg.items() if k in ("winv", "wslow", "waux", "wplace", "pq")}) if st else cfg))
    p = Policy(**st["pcfg"]) if st else Policy(m.d, m.k, goal=m.d - m.v)
    if st:
        m.load_state_dict(st["model"], strict=False)
        p.load_state_dict(st["policy"])
    ag = Agent(m, p, n, device, st, plan, horizon, hz, search, chunk)
    ag.train_device, ag.src = train_device, str(path) if st else None
    mode = recall or os.environ.get("JEPA_RECALL", "off")
    if mode != "off":
        ag.attach_recall(mode, os.environ.get("JEPA_RECALL_INDEX", "/home/yezus/agent/runs/s5/recall/index.pt"))
    return ag
