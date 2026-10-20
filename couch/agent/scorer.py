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
    def __init__(self, n, factors, buttons, act, run, seed=0, xp=0.3, arms=("C",), model=None, tick=0, structured=48):
        self.n, self.factors, self.xp, self.model, self.tick, self.m, self.run = n, list(factors), xp, model, tick, structured, Path(run)
        self.arm = [arms[i % len(arms)] for i in range(n)]
        g = int(round(math.sqrt(factors[0])))
        ang = lambda c: math.atan2(c // g - g // 2, c % g - g // 2)
        ring = sorted((c for c in range(factors[0]) if max(abs(c % g - g // 2), abs(c // g - g // 2)) == g // 2), key=ang)
        self.ring, self.ang = torch.tensor(ring), torch.tensor([ang(c) for c in ring])
        self.ab, self.fam = torch.tensor([1 + list(buttons).index(b) for b in act]), torch.from_numpy(family(len(act)))
        self.seed, self.rng, self.gen = seed, np.random.default_rng(seed + 53), {}
        self.planned, self.forced, self.pick, self.eleft = np.zeros(n, bool), np.zeros(n, bool), np.full(n, -1), np.zeros(n, int)
        self.cell, self.allow, self.goal, self.sum = np.zeros(n, np.uint8), np.zeros(n, np.uint8), np.zeros((n, 2), np.float32), np.zeros(n, np.int64)
        self.gh, self.hn, self.seen, self.lastg, self.lastxp = np.zeros((n, 11)), np.zeros(n, int), np.full(n, -10 ** 9), np.zeros((n, 2), np.float32), np.full(n, -10 ** 9)
        self.xpc, self.xpl, self.pos = [None] * n, np.zeros(n, int), np.zeros(n, int)
        self.stats = {"xp_asks": 0, "xp": 0, "xp_ticks": 0, "xp_full": 0, "xp_cut": 0}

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
        i = torch.as_tensor(np.asarray(idx), device=dev)
        futs = futs[i]
        futs[:, stops:stops + self.m] = self.chunk(mem[i].flatten(), k.repeat_interleave(self.m))[0].view(len(i), self.m, H, -1)
        return futs

    def regen(self, chunks, row, i, samples, stops, dev):
        k = (self.ring.to(dev) == int(row["cell"])).nonzero()[0]
        futs = self.draw(chunks, row["tick"], [i], k, samples, len(stops), dev)
        for m, s in enumerate(stops):
            futs[:, m, s:, 0], futs[:, m, s:, 1:] = self.factors[0] // 2, 0
        futs[..., 1:] *= torch.as_tensor(np.unpackbits(np.array([row["allow"]], np.uint8), bitorder="little")[:len(self.factors) - 1], dtype=futs.dtype, device=dev)
        return futs

    def pool(self, plan, idx, foot3, goals, allow):
        k = self.toward(goals - foot3[:, -1, :2])
        self.planned[idx], self.cell[idx], self.goal[idx] = True, self.ring[k.cpu()].numpy(), goals.cpu().numpy()
        self.allow[idx] = np.packbits(np.asarray(allow, bool).reshape(len(idx), -1), 1, bitorder="little")[:, 0] if allow is not None else 255
        return self.draw(plan.chunks, self.tick, idx, k, plan.samples, len(plan.stops), goals.device)

    def cost(self, idx, tok3, prev, foot3, futs, d, goals):
        self.sum[idx] = checksum(futs).cpu().numpy()
        x = torch.cat([(goals - foot3[:, -1, :2]).norm(dim=-1, keepdim=True), ((foot3[:, -1, 2] > 0.5) & (foot3[:, -1, 3] > 0.5)).float()[:, None], goals], 1).cpu().numpy()
        for j, i in enumerate(idx):
            gap = x[j, 0]
            if self.seen[i] != self.tick - 1 or np.abs(x[j, 2:] - self.lastg[i]).max() > 20:
                self.hn[i] = 0
            self.gh[i] = np.roll(self.gh[i], -1)
            self.gh[i, -1], self.hn[i], self.seen[i], self.lastg[i] = gap, self.hn[i] + 1, self.tick, x[j, 2:]
            if self.xpl[i] and self.pos[i] < self.xpl[i]:
                c, p = self.xpc[i], self.pos[i]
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
                self.xpc[i], self.xpl[i], self.pos[i] = c[0], int(L[0]), 0
                futs[j, -1], d[j, -1] = c[0], -float("inf")
                self.stats["xp"] += 1
                self.log({"kind": "xp", "env": int(i), "tick": self.tick, "family": m, "p": self.xp, "arm": self.arm[i], "len": int(L[0]), "gap": round(float(gap), 1)})
        return d

    def chose(self, plan, idx, b):
        for i, _ in plan.forced:
            self.eleft[i] = plan.commit
        self.pick[idx] = b.cpu().numpy()
        on = self.eleft[idx] > 0
        self.forced[idx] = on
        self.eleft[idx] -= on

    def log(self, row):
        with open(self.run / "experiments.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")

    def step(self, tick, tok3, prev, foot3, pads, done, cut):
        rows = np.zeros(self.n, ROW)
        rows["tick"], rows["i"] = tick, np.where(self.planned, self.pick, -1)
        rows["allow"], rows["cell"], rows["gx"], rows["gy"], rows["sum"] = np.where(self.planned, self.allow, 0), np.where(self.planned, self.cell, 0), self.goal[:, 0], self.goal[:, 1], np.where(self.planned, self.sum, 0)
        flag = np.where(self.forced & self.planned, FORCED, 0)
        for i in np.flatnonzero(self.xpl):
            c = self.xpc[i]
            ok = self.planned[i] and (pads[i] == c[self.pos[i]].cpu().numpy()).all()
            if ok:
                flag[i] |= XP
                self.pos[i] += 1
                self.stats["xp_ticks"] += 1
            if self.pos[i] >= self.xpl[i] or not ok or done[i] or cut[i]:
                self.stats["xp_full" if self.pos[i] >= self.xpl[i] else "xp_cut"] += 1
                self.xpl[i], self.xpc[i] = 0, None
        rows["flag"] = flag
        with open(self.run / "plan.bin", "ab") as fh:
            fh.write(rows.tobytes())
        self.hn[np.asarray(done, bool)] = 0
        self.planned[:], self.forced[:], self.goal[:] = False, False, 0
        self.tick = tick + 1
        return self.stats
