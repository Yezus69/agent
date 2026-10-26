import collections
import hashlib
import json
import threading
from pathlib import Path

import numpy as np
import torch

from couch.agent.motor import Chunks, Dyn, Flow, Foot, Head, Planner, Proposer
from couch.agent.policy import grow, start_pad
from couch.agent.stub_learner import Point

HEADS = "/home/yezus/agent/runs/motor/labels"
SIDES = ("left", "right", "top", "bottom")


class Free:
    instant = True

    def __init__(self, n, seed=0, every=120, gap=30):
        self.n, self.every, self.gap, self.tok3 = n, every, gap, None
        self.asked, self.rng = np.full(n, -10 ** 9), np.random.default_rng(seed + 31)

    def drop(self, i):
        self.asked[i] = -10 ** 9

    def __call__(self, t, idle, free=None):
        out = [None] * self.n
        for i in range(self.n):
            if t - self.asked[i] >= self.every or (idle[i] and t - self.asked[i] >= self.gap):
                self.asked[i] = t
                c = int(self.rng.integers(304))
                out[i] = ("edge", SIDES[c - 300]) if c >= 300 else ("goal", float((c % 20 + self.rng.random()) * 16), float((c // 20 + self.rng.random()) * 16), None, -1)
        return out


class Hands:
    def __init__(self, dyn, foot, flow, pointer, n, factors, device, hw=(240, 320), samples=256, eps=0.0, seed=0):
        self.dyn, self.foot, self.flow, self.n, self.dev, self.hw = dyn, foot, flow, n, torch.device(device), hw
        self.chunks = Chunks(n, factors, seed)
        self.plan, self.pointer = Planner(n, self.chunks, samples, eps=eps, seed=seed), pointer
        H, W = hw
        self.rim = torch.tensor([(0.0, H / 2), (W - 1.0, H / 2), (W / 2, 0.0), (W / 2, H - 1.0)], device=self.dev)
        self.rest = np.array(start_pad(factors))
        self.last, self.next = np.tile(self.rest, (n, 1)), np.tile(self.rest, (n, 1))
        self.goal, self.fhist = torch.zeros(n, 2, device=self.dev), torch.zeros(n, 10, 2, device=self.dev)
        self.has, self.close, self.left, self.edge = np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int), np.full(n, -1)
        self.gap, self.lastjump, self.planned, self.reset = np.zeros(n), np.zeros(n), np.zeros(n, bool), np.zeros(n, bool)
        self.tok3 = self.foot3 = self.frames = None
        self.t, self.level, self.lock, self.counts = 0, 1.01, threading.RLock(), collections.Counter()
        self.src, self.xp = np.full(n, 3, np.uint8), np.ones(n, bool)

    def see(self, frames):
        self.frames = frames

    @torch.no_grad()
    def observe(self, tok, thumb, hud, pad, first):
        tok, d = torch.as_tensor(tok, device=self.dev), torch.as_tensor(first, device=self.dev).bool()
        self.tok3 = tok[:, None].repeat(1, 3, 1, 1, 1) if self.tok3 is None else torch.where(d[:, None, None, None, None], tok[:, None], torch.cat([self.tok3[:, 1:], tok[:, None]], 1))
        f = self.foot(self.tok3, self.frames)
        self.foot3 = f[:, None].repeat(1, 3, 1) if self.foot3 is None else torch.where(d[:, None, None], f[:, None], torch.cat([self.foot3[:, 1:], f[:, None]], 1))
        for i in np.flatnonzero(d.cpu().numpy()):
            self.last[i], self.next[i], self.has[i], self.edge[i] = self.rest, self.rest, False, -1
            self.plan.best[i] = None
            self.pointer.drop(i)
        self.reset = d.cpu().numpy()
        return None, None

    def aim(self, i, out):
        W, H = self.hw[1], self.hw[0]
        side = out[1] if out[0] == "edge" else None
        if side is None and not (0 <= out[1] < W and 0 <= out[2] < H):
            dx, dy = out[1] / W - 0.5, out[2] / H - 0.5
            side = ("left" if dx < 0 else "right") if abs(dx) > abs(dy) else ("top" if dy < 0 else "bottom")
        if side is None:
            self.goal[i], self.left[i], self.edge[i] = torch.tensor(out[1:3], device=self.dev), 200, -1
        else:
            self.edge[i], self.left[i] = SIDES.index(side), 15
            self.goal[i] = self.rim[self.edge[i]]
        self.has[i], self.close[i] = True, 0
        self.plan.best[i] = None
        self.counts["edges" if side is not None else "goals"] += 1

    @torch.no_grad()
    def act(self, h, z, goal, left):
        sent = self.next.copy()
        prev = torch.as_tensor(np.stack([self.last, sent], 1), device=self.dev)
        new = self.chunks.step().copy()
        self.goal = self.flow.carry(self.goal[:, None], self.tok3[:, 1], self.tok3[:, 2], prev)[0][:, 0]
        jump = (1 - torch.nn.functional.cosine_similarity(self.tok3[:, 1].float().flatten(1), self.tok3[:, 2].float().flatten(1), dim=1)).cpu().numpy()
        cuts, self.lastjump = (self.lastjump > 0.35) & (jump < 0.15) & ~self.reset, jump
        self.counts["cuts"] += int((cuts & self.has & (self.edge < 0)).sum())
        self.has &= ~(cuts & (self.edge < 0))
        self.pointer.tok3 = self.tok3
        for i, out in enumerate(self.pointer(self.t, ~self.has)):
            if out is not None:
                self.aim(i, out)
        self.fhist = torch.cat([self.fhist[:, 1:], self.foot3[:, -1, None, :2]], 1)
        moved = (self.fhist[:, -1] - self.fhist[:, 0]).norm(dim=-1).cpu().numpy()
        last_gap, self.gap = self.gap, (self.goal - self.foot3[:, -1, :2]).norm(dim=-1).cpu().numpy()
        airborne = (self.foot3[:, -1, 4] > 0.5).cpu().numpy()
        near = self.has & (((self.gap < 12) & ~airborne & (np.abs(self.gap - last_gap) < 4)) | ((self.gap < 40) & (moved < 3) & (self.left <= 180)))
        for i in np.flatnonzero(self.has & (self.edge >= 0)):
            self.goal[i] = self.rim[self.edge[i]]
        self.close = np.where(near, self.close + 1, 0)
        self.left -= self.has
        done = self.has & ((self.close >= 3) | (self.left <= 0))
        self.counts["arrived"] += int((self.close >= 3).sum())
        self.has &= ~done
        self.edge[~self.has] = -1
        idx = list(np.flatnonzero(self.has))
        if idx:
            new[idx] = self.plan(self.dyn, idx, self.tok3[idx], prev[idx], self.foot3[idx], self.goal[idx])
        self.planned = self.has.copy()
        self.src, self.xp = np.where(self.planned, 1, 3).astype(np.uint8), ~self.planned
        self.counts["planned"] += len(idx)
        self.counts["ticks"] += self.n
        self.last, self.next, self.t = sent, new, self.t + 1
        return Point(torch.as_tensor(sent, device=self.dev), torch.zeros(self.n, device=self.dev))

    def hit(self, h, z, goal):
        return torch.zeros(self.n, device=self.dev)

    def encode_goal(self, tok, thumb, hud):
        return torch.zeros(len(tok), 2, device=self.dev)

    def save(self, path):
        torch.save({"dyn": {k: v.detach().cpu() for k, v in self.dyn.state_dict().items()}, "learner": "hands"}, path)

    def start(self):
        pass

    def stop(self):
        pass

    def stats(self):
        c = self.counts
        out = {"learner": "hands", "goals": c["goals"], "edges": c["edges"], "arrived": c["arrived"], "cuts": c["cuts"], "planned_share": round(c["planned"] / max(c["ticks"], 1), 4)}
        self.counts = collections.Counter()
        return out


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def goal_source(goals, n, dev, seed=0):
    if goals == "free":
        return Free(n, seed)
    if not str(goals).endswith(".pt") or not Path(goals).exists():
        raise ValueError(f"goals must be 'free' or an existing pointer head .pt, got {goals!r}")
    head = Head().to(dev).eval()
    hd = torch.load(goals, map_location=dev, weights_only=False)
    head.load_state_dict(hd.get("state", hd))
    return Proposer(head, n)


def load(path, n, factors, device="cuda", goals=None, samples=256, eps=0.0, seed=0, heads=HEADS, hw=(240, 320), **kw):
    dev = torch.device(device)
    files = [path, f"{heads}/foot/foot_head.pt", f"{heads}/flow/flow_head.pt"] + ([goals] if str(goals).endswith(".pt") else [])
    print(json.dumps({"hands_loaded": {str(f): sha(f) for f in files}, "goals": str(goals)}), flush=True)
    pointer = goal_source(goals, n, dev, seed)
    dyn, foot, flow = Dyn(factors).to(dev).eval(), Foot().to(dev).eval(), Flow(factors).to(dev).eval()
    sd = torch.load(path, map_location=dev, weights_only=False)
    dyn.load_state_dict(grow(dyn.state_dict(), sd.get("dyn", sd)), strict=False)
    foot.load_state_dict(torch.load(files[1], map_location=dev))
    flow.load_state_dict(torch.load(files[2], map_location=dev))
    return Hands(dyn, foot, flow, pointer, n, factors, dev, hw, samples, eps, seed)
