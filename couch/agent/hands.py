import collections
import threading

import numpy as np
import torch

from couch.agent.motor import Chunks, Dyn, Flow, Foot, Head, Planner, Proposer
from couch.agent.policy import grow, start_pad
from couch.agent.stub_learner import Point

HEADS, HEAD = "/home/yezus/agent/runs/motor/labels", "/home/yezus/agent/runs/motor/propose/head_final.pt"
SIDES = ("left", "right", "top", "bottom")


class Hands:
    def __init__(self, dyn, foot, flow, head, n, factors, device, hw=(240, 320), samples=256, eps=0.0, seed=0):
        self.dyn, self.foot, self.flow, self.n, self.dev, self.hw = dyn, foot, flow, n, torch.device(device), hw
        self.chunks = Chunks(n, factors, seed)
        self.plan, self.pointer = Planner(n, self.chunks, samples, eps=eps, seed=seed), Proposer(head, n)
        H, W = hw
        self.rim = torch.tensor([(0.0, H / 2), (W - 1.0, H / 2), (W / 2, 0.0), (W / 2, H - 1.0)], device=self.dev)
        self.start = np.array(start_pad(factors))
        self.last, self.next = np.tile(self.start, (n, 1)), np.tile(self.start, (n, 1))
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
            self.last[i], self.next[i], self.has[i], self.edge[i] = self.start, self.start, False, -1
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


def load(path, n, factors, device="cuda", samples=256, eps=0.0, seed=0, heads=HEADS, head=HEAD, hw=(240, 320), **kw):
    dev = torch.device(device)
    dyn, foot, flow, pointer = Dyn(factors).to(dev).eval(), Foot().to(dev).eval(), Flow(factors).to(dev).eval(), Head().to(dev).eval()
    sd = torch.load(path, map_location=dev, weights_only=False)
    dyn.load_state_dict(grow(dyn.state_dict(), sd.get("dyn", sd)), strict=False)
    foot.load_state_dict(torch.load(f"{heads}/foot/foot_head.pt", map_location=dev))
    flow.load_state_dict(torch.load(f"{heads}/flow/flow_head.pt", map_location=dev))
    hd = torch.load(head, map_location=dev, weights_only=False)
    pointer.load_state_dict(hd.get("state", hd))
    return Hands(dyn, foot, flow, pointer, n, factors, dev, hw, samples, eps, seed)
