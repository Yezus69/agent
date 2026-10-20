import json
import math
from pathlib import Path

import numpy as np
import torch

from couch.agent.motor import H

ROW = np.dtype([("tick", "<i4"), ("i", "<i2"), ("flag", "u1"), ("allow", "u1"), ("cell", "u1"), ("gx", "<f2"), ("gy", "<f2"), ("sum", "<i8")])
FORCED, XP, COMMIT = 1, 2, 4


def family(nact):
    sec = [(-1, 0)] + [(b, g) for b in range(nact) for g in (0, 2)]
    return np.array([(b, h, s, g, o, r) for b in range(nact) for h in (1, 2, 3, 5) for s, g in sec for o in (-1, 0, 1) for r in (0, 3)], np.int64)


def checksum(futs):
    w = (torch.arange(futs[0, :-1].numel(), device=futs.device) * 2654435761) % 2 ** 31
    return (futs[:, :-1].flatten(1) * w).sum(1) % 2 ** 31


class Scorer:
    def __init__(self, n, factors, buttons, act, run, seed=0, xp=0.3, arms=("C",), model=None, tick=0, structured=48, ctx=150):
        self.n, self.factors, self.xp, self.model, self.tick, self.m, self.run, self.ctx = n, list(factors), xp, model, tick, structured, Path(run), ctx
        self.arm = [arms[i % len(arms)] for i in range(n)]
        if model is not None:
            json.dump({"arms": list(arms), "envs": {a: [i for i in range(n) if self.arm[i] == a] for a in arms}}, open(self.run / "crl_arms.json", "w"))
        g = int(round(math.sqrt(factors[0])))
        ang = lambda c: math.atan2(c // g - g // 2, c % g - g // 2)
        ring = sorted((c for c in range(factors[0]) if max(abs(c % g - g // 2), abs(c // g - g // 2)) == g // 2), key=ang)
        self.ring, self.ang = torch.tensor(ring), torch.tensor([ang(c) for c in ring])
        self.ab, self.fam = torch.tensor([1 + list(buttons).index(b) for b in act]), torch.from_numpy(family(len(act)))
        self.seed, self.rng, self.gen = seed, np.random.default_rng(seed + 53), {}
        self.planned, self.forced, self.pick, self.eleft = np.zeros(n, bool), np.zeros(n, bool), np.full(n, -1), np.zeros(n, int)
        self.cell, self.allow, self.goal, self.sum = np.zeros(n, np.uint8), np.zeros(n, np.uint8), np.zeros((n, 2), np.float32), np.zeros(n, np.int64)
        self.gh, self.hn, self.seen, self.lastg, self.lastxp = np.zeros((n, 11)), np.zeros(n, int), np.full(n, -10 ** 9), np.zeros((n, 2), np.float32), np.full(n, -10 ** 9)
        self.rc, self.rl, self.rp, self.rk = [None] * n, np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
        self.E, self.P, self.len, self.head, self.perm, self.futs, self.raw = None, None, 0, 0, None, None, None
        self.stats = {"xp_asks": 0, "xp": 0, "xp_ticks": 0, "xp_full": 0, "xp_cut": 0} | ({"crl_plans": 0, "commit": 0, "commit_ticks": 0, "commit_full": 0, "commit_cut": 0, "reloads": 0} if model is not None else {})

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
        futs, self.perm = futs[i], perm[i]
        futs[:, stops:stops + self.m] = self.chunk(mem[i].flatten(), k.repeat_interleave(self.m))[0].view(len(i), self.m, H, -1)
        self.raw = futs[:, stops:stops + self.m].clone()
        return futs

    def regen(self, chunks, row, i, samples, stops, dev):
        k = (self.ring.to(dev) == int(row["cell"])).nonzero()[0]
        futs = self.draw(chunks, row["tick"], [i], k, samples, len(stops), dev)
        for m, s in enumerate(stops):
            futs[:, m, s:, 0], futs[:, m, s:, 1:] = self.factors[0] // 2, 0
        futs[..., 1:] *= torch.as_tensor(np.unpackbits(np.array([row["allow"]], np.uint8), bitorder="little")[:len(self.factors) - 1], dtype=futs.dtype, device=dev)
        if self.arm[i] in ("K", "S"):
            futs[:, len(stops):len(stops) + self.m] = self.raw
        return futs

    def pool(self, plan, idx, foot3, goals, allow):
        k, self.plan = self.toward(goals - foot3[:, -1, :2]), plan
        self.planned[idx], self.cell[idx], self.goal[idx] = True, self.ring[k.cpu()].numpy(), goals.cpu().numpy()
        self.allow[idx] = np.packbits(np.asarray(allow, bool).reshape(len(idx), -1), 1, bitorder="little")[:, 0] if allow is not None else 255
        return self.draw(plan.chunks, self.tick, idx, k, plan.samples, len(plan.stops), goals.device)

    def predict(self, tok3, prev, foot3, futs, b):
        m, (B, S, T) = self.model, futs.shape[:3]
        with torch.autocast("cuda", torch.bfloat16, enabled=futs.is_cuda):
            h = m.roll(m.start(m.embed(tok3, prev, foot3), b)[:, None].expand(-1, S, -1).reshape(B * S, -1), futs.flatten(0, 1))
            o, ev = m.dyn.out(h).float().view(B, S, T, 3), m.ev(h).float().view(B, S, T, 5)
        return foot3[:, -1, None, None, :2] + o[..., :2], ev[..., :3].softmax(-1)[..., 0]

    def belief(self, rows, dev):
        if self.E is None or not self.len:
            return torch.zeros(len(rows), self.model.hb, device=dev)
        order = (self.head - self.len + torch.arange(self.len, device=dev)) % self.ctx
        r = torch.as_tensor(np.asarray(rows), device=dev)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.E.is_cuda):
            return self.model.track(self.E[r][:, order], self.P[r][:, order])[:, -1].float()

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
        pix, stand = self.predict(tok3[jt], prev[jt], foot3[jt], f, self.belief([idx[j] for j in J], dev))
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

    def cost(self, idx, tok3, prev, foot3, futs, d, goals):
        a, own = len(self.plan.stops), [j for j, i in enumerate(idx) if self.arm[i] in ("K", "S")]
        if own:
            jt = torch.as_tensor(own, device=d.device)
            futs[jt, a:a + self.m] = self.raw[jt]
        self.sum[idx], self.futs = checksum(futs).cpu().numpy(), futs
        if self.model is not None:
            d = self.crl(idx, tok3, prev, foot3, futs, d, goals)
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
                m = int(self.rng.integers(len(self.fam)))
                c, L = self.chunk(torch.tensor([m], device=d.device), (self.ring.to(d.device) == int(self.cell[i])).nonzero()[0])
                self.rc[i], self.rl[i], self.rp[i], self.rk[i] = c[0], int(L[0]), 0, XP
                futs[j, -1], d[j, -1] = c[0], -float("inf")
                self.stats["xp"] += 1
                self.log({"kind": "xp", "env": int(i), "tick": self.tick, "family": m, "p": self.xp, "arm": self.arm[i], "len": int(L[0]), "gap": round(float(gap), 1)})
        return d

    def chose(self, plan, idx, b):
        for i, _ in plan.forced:
            self.eleft[i] = plan.commit
        self.pick[idx] = b.cpu().numpy()
        a = len(plan.stops)
        st = [j for j, i in enumerate(idx) if self.arm[i] in ("K", "S") and a <= self.pick[i] < a + self.m and not self.rk[i]]
        if st:
            jt = torch.as_tensor(st, device=b.device)
            c = self.futs[jt, b[jt]]
            on = c[..., 1:].any(-1)
            L = torch.where(on.any(1), H + 2 - on.flip(1).float().argmax(1), 0).cpu().numpy()
            for j, l in zip(st, L):
                if l:
                    self.rc[idx[j]], self.rl[idx[j]], self.rp[idx[j]], self.rk[idx[j]] = c[st.index(j)], int(l), 0, COMMIT
                    self.stats["commit"] += 1
        on = self.eleft[idx] > 0
        self.forced[idx] = on
        self.eleft[idx] -= on

    def log(self, row):
        with open(self.run / "experiments.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")

    def reload(self, dev):
        path = getattr(self, "path", None)
        if path is None or not Path(path).exists() or Path(path).stat().st_mtime == getattr(self, "mtime", None):
            return
        from couch.agent.crl import CRL
        self.mtime = Path(path).stat().st_mtime
        if getattr(self, "loaded", False):
            self.model, self.E, self.len, self.head = CRL.load(path, dev), None, 0, 0
            self.stats["reloads"] += 1
            self.log({"kind": "reload", "tick": int(self.tick), "mtime": self.mtime})
        self.loaded = True

    def step(self, tick, tok3, prev, foot3, pads, done, cut):
        if self.model is not None and tick % 600 == 0:
            self.reload(tok3.device)
        rows = np.zeros(self.n, ROW)
        rows["tick"], rows["i"] = tick, np.where(self.planned, self.pick, -1)
        rows["allow"], rows["cell"], rows["gx"], rows["gy"], rows["sum"] = np.where(self.planned, self.allow, 0), np.where(self.planned, self.cell, 0), self.goal[:, 0], self.goal[:, 1], np.where(self.planned, self.sum, 0)
        flag = np.where(self.forced & self.planned, FORCED, 0)
        for i in np.flatnonzero(self.rk):
            k, name = self.rk[i], "xp" if self.rk[i] == XP else "commit"
            ok = self.planned[i] and (pads[i] == self.rc[i][self.rp[i]].cpu().numpy()).all()
            if ok and (k == XP or self.rp[i]):
                flag[i] |= k
                self.stats[name + "_ticks"] += 1
            self.rp[i] += ok
            if self.rp[i] >= self.rl[i] or not ok or done[i] or cut[i]:
                self.stats[name + ("_full" if self.rp[i] >= self.rl[i] else "_cut")] += 1
                self.rc[i], self.rk[i] = None, 0
        rows["flag"] = flag
        if self.model is not None:
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=tok3.is_cuda):
                e = self.model.embed(tok3, prev, foot3).float()
            if self.E is None:
                self.E, self.P = torch.zeros(self.n, self.ctx, e.shape[-1], device=e.device), torch.zeros(self.n, self.ctx, len(self.factors), dtype=torch.long, device=e.device)
            self.E[:, self.head], self.P[:, self.head] = e, torch.as_tensor(pads, device=e.device)
            self.head, self.len = (self.head + 1) % self.ctx, min(self.len + 1, self.ctx)
        with open(self.run / "plan.bin", "ab") as fh:
            fh.write(rows.tobytes())
        self.hn[np.asarray(done, bool)] = 0
        self.planned[:], self.forced[:], self.goal[:] = False, False, 0
        self.tick = tick + 1
        return self.stats
