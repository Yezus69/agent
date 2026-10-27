import collections
import copy
import json
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent import hands
from couch.agent.motor import onehot

T, LAG, WAIT = 20, 2, 80


class Head(nn.Module):
    def __init__(self, w=256, hid=256, prior=-6.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * w, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, prior)

    def forward(self, z):
        return self.net(z)[..., 0]


def pooled(dyn, h0, futs, h=None):
    B, S, n = futs.shape[:3]
    if h is None:
        h = dyn.gru(onehot(futs, dyn.factors).flatten(0, 1), h0[:, None].expand(-1, S, -1).reshape(B * S, -1)[None].contiguous())[0].view(B, S, n, -1)
    return torch.cat([h0[:, None].expand(-1, S, -1), h.amax(2), h[:, :, -1]], -1)


def auc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    _, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
    r = (counts.cumsum() - (counts - 1) / 2)[inverse]
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


class Score:
    def __init__(self, agent):
        self.agent = agent

    def pool(self, plan, idx, foot3, goals, allow, tok3, prev):
        return plan.chunks.gseq(len(idx), plan.samples, goals.device)

    @torch.no_grad()
    def cost(self, idx, tok3, prev, foot3, futs, d, goals):
        a = self.agent
        last = getattr(a.dyn, "last", None)
        if last is not None and last[0] is futs:
            z = pooled(a.dyn, last[1], futs, last[2])
        else:
            h0 = a.h0[idx] if a.h0 is not None else a.dyn.init(tok3, torch.cat([onehot(prev[:, 0], a.dyn.factors), onehot(prev[:, 1], a.dyn.factors)], -1), foot3)
            z = pooled(a.dyn, h0, futs)
        with a.hlock:
            p = torch.sigmoid(a.land(z))
        out = d - a.weight * p
        b0, b1 = d.argmin(-1), out.argmin(-1)
        flip = (b0 != b1).cpu().numpy()
        a.counts["bonus_spread"] += float((p.amax(-1) - p.amin(-1)).sum()) * a.weight
        a.counts["bonus_n"] += len(idx)
        a.counts["flips"] += int(flip.sum())
        for j in np.flatnonzero(flip)[:1]:
            a.log({"kind": "flip", "body": int(idx[j]), "t": a.t, "p_new": round(float(p[j, b1[j]]), 5), "p_old": round(float(p[j, b0[j]]), 5), "d_new": round(float(d[j, b1[j]]), 1), "d_old": round(float(d[j, b0[j]]), 1),
                   "a_new": int(futs[j, b1[j], :, 1].sum()), "a_old": int(futs[j, b0[j], :, 1].sum())})
        return out

    def chose(self, plan, idx, b):
        pass


class Lander(hands.Hands):
    def __init__(self, *args, land=None, weight=200.0, learn=True, held=4, train_device=None, lr=3e-4, keep=0.05, seed=0, **kw):
        super().__init__(*args, seed=seed, **kw)
        self.land, self.weight, self.learn, self.held, self.keep = land.to(self.dev).eval(), weight, learn, held, keep
        self.plan.score, self.hlock, self.block = Score(self), threading.Lock(), threading.Lock()
        self.wait = getattr(self, "wait", WAIT)
        self.h0, self.ring, self.wins, self.resets = None, collections.deque(maxlen=T + LAG + self.wait + 4), [[] for _ in range(self.n)], [[] for _ in range(self.n)]
        self.pos, self.neg, self.evals, self.negs, self.seen = [], collections.deque(maxlen=200000), [], 0, 0
        self.rng, self.halt, self.thread, self.steps, self.loss = np.random.default_rng(seed + 101), False, None, 0, 0.0
        self.tdev, self.plog, self.logs, self.llock = torch.device(train_device) if train_device else self.dev, None, [], threading.Lock()
        self.live = copy.deepcopy(self.land).to(self.tdev).train()
        self.opt = torch.optim.AdamW(self.live.parameters(), lr, weight_decay=1e-4)

    @torch.no_grad()
    def act(self, h, z, goal, left):
        t = self.t
        if not self.learn:
            return super().act(h, z, goal, left)
        prev = torch.as_tensor(np.stack([self.last, self.next], 1), device=self.dev)
        self.h0 = self.dyn.init(self.tok3, torch.cat([onehot(prev[:, 0], self.dyn.factors), onehot(prev[:, 1], self.dyn.factors)], -1), self.foot3)
        for i in np.flatnonzero(self.reset):
            self.resets[i].append(self.t)
        out = super().act(h, z, goal, left)
        self.ring.append((t, self.h0.half(), self.last.copy()))
        self.settle(t - T - LAG - self.wait)
        return out

    def relabel(self, t, y):
        return y

    def log(self, row):
        with self.llock:
            self.logs.append(json.dumps(row))

    def flush(self):
        with self.llock:
            rows, self.logs = self.logs, []
        if self.plog is not None and rows:
            with open(self.plog, "a") as fh:
                fh.write("\n".join(rows) + "\n")

    def outcome(self, i, onset, success):
        self.seen += 1
        if success:
            self.wins[i].append(onset)
            self.log({"kind": "outcome", "body": int(i), "onset": int(onset), "t": self.t})

    @torch.no_grad()
    def settle(self, t):
        rows = {r[0]: r for r in self.ring}
        if t not in rows or any(t + k not in rows for k in range(1, T + 1)):
            return
        h0 = rows[t][1].float()
        futs = torch.as_tensor(np.stack([rows[t + k][2] for k in range(1, T + 1)], 1), device=self.dev)
        z = pooled(self.dyn, h0, futs[:, None])[:, 0].half().cpu()
        for i in range(self.n):
            if any(t <= r <= t + T for r in self.resets[i]):
                continue
            y = self.relabel(t, any(t < o <= t + T + LAG for o in self.wins[i]))
            keep = y or self.rng.random() < self.keep
            if y:
                with self.hlock:
                    p = float(torch.sigmoid(self.land(z[i].float().to(self.dev))))
                self.log({"kind": "positive", "body": i, "t": t, "held": i % self.held == self.held - 1, "onsets": [o for o in self.wins[i] if t < o <= t + T + LAG], "p": round(p, 5),
                          "pads": futs[i].tolist()})
            with self.block:
                if i % self.held == self.held - 1:
                    if keep:
                        self.evals.append((z[i], y))
                elif y:
                    self.pos.append(z[i])
                else:
                    self.negs += 1
                    if keep:
                        self.neg.append(z[i])
            self.wins[i] = [o for o in self.wins[i] if o > t]
            self.resets[i] = [r for r in self.resets[i] if r > t]

    def start(self):
        if self.learn and self.thread is None:
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()

    def stop(self):
        self.halt = True
        if self.thread is not None:
            self.thread.join(10)
        self.flush()

    def loop(self):
        while not self.halt:
            time.sleep(0.005 if self.update() else 0.2)

    def update(self):
        with self.block:
            P, N = len(self.pos), len(self.neg)
            if P < 1 or N < 64:
                return False
            pi, ni = self.rng.integers(0, P, 32), self.rng.integers(0, N, 96)
            x = torch.stack([self.pos[j] for j in pi] + [self.neg[j] for j in ni]).float().to(self.tdev)
            wpos, wneg = P / (P + self.negs) / (32 / 128), self.negs / (P + self.negs) / (96 / 128)
        y = torch.cat([torch.ones(32), torch.zeros(96)]).to(self.tdev)
        w = torch.cat([torch.full((32,), wpos), torch.full((96,), wneg)]).to(self.tdev)
        loss = (F.binary_cross_entropy_with_logits(self.live(x), y, reduction="none") * w).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.steps += 1
        self.loss = 0.99 * self.loss + 0.01 * float(loss.detach())
        if self.steps % 50 == 0:
            with self.hlock:
                self.land.load_state_dict(self.live.state_dict())
        if self.steps % 1000 == 0:
            self.log({"kind": "update", "steps": self.steps, "loss": round(self.loss, 6), "pos": P, "negs": self.negs, "t": self.t})
        return True

    def save(self, path):
        with self.hlock:
            torch.save({"dyn": {k: v.detach().cpu() for k, v in self.dyn.state_dict().items()}, "land": {k: v.detach().cpu() for k, v in self.land.state_dict().items()}, "weight": self.weight,
                        "learner": "lander", "steps": self.steps, "pos": len(self.pos), "negs": self.negs, "outcomes": self.seen}, path)

    @torch.no_grad()
    def stats(self):
        self.flush()
        spread, flips = self.counts["bonus_spread"] / max(self.counts["bonus_n"], 1), self.counts["flips"]
        out = super().stats() | {"learner": "lander", "steps": self.steps, "loss": round(self.loss, 5), "pos": len(self.pos), "negs": self.negs, "outcomes": self.seen, "bonus_spread": round(spread, 2), "flips": flips}
        with self.block:
            ev = list(self.evals)
        if ev:
            with self.hlock:
                p = torch.sigmoid(self.land(torch.stack([z for z, _ in ev]).float().to(self.dev))).cpu().numpy()
            out |= {"held_pos": int(sum(y for _, y in ev)), "held_n": len(ev), "held_auc": auc(p, [y for _, y in ev])}
        return out


def load(path, n, factors, device="cuda", goals=None, samples=256, eps=0.0, seed=0, learn=True, weight=200.0, train_device=None, heads=hands.HEADS, hw=(240, 320), run=None, brief=None, **kw):
    base = hands.load(path, n, factors, device, goals, samples, eps, seed, heads, hw, run=run, brief=brief)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    land = Head()
    if "land" in sd:
        land.load_state_dict(sd["land"])
        weight = sd.get("weight", weight)
    return Lander(base.dyn, base.foot, base.flow, base.pointer, n, factors, base.dev, hw, samples, eps, land=land, weight=weight, learn=learn, train_device=train_device, seed=seed)
