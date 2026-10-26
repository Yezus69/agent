import collections
import hashlib
import json
import threading
from pathlib import Path

import numpy as np
import cv2
import torch

from couch.agent.motor import Chunks, Dyn, Flow, Foot, Head, Planner, Proposer
from couch.agent.policy import grow, start_pad
from couch.agent.stub_learner import Point

HEADS = "/home/yezus/agent/runs/motor/labels"
SIDES = ("left", "right", "top", "bottom")
POINT = ("You are shown 4 frames of the game in time order: 15 s ago, 10 s ago, 5 s ago and NOW (the last image); each is the screen upscaled 2x. Use the earlier frames "
         "to work out where the player is and where they came from. Mark ONE point on the LAST image: the place the character the player controls should go next to make "
         "progress toward the brief's objective (in first person the character is the camera). A controller will steer there and ask you again in 10-30 seconds, so mark the "
         "next useful place on the way (a door, a path, a bridge, a slope, an object, an opponent), not the final goal if it is out of sight or out of reach. Give the point in "
         "pixels of the ORIGINAL frame (half of the position in the image you see): origin top left, x to the right, y down. If the next place is not on screen, give a point on "
         "the screen edge in its direction and set reach to offscreen. Answer JSON: where (where the player is now, a few words), target (a short phrase naming the place), "
         "x, y, reach (walk: walk or run there; jump: needs a jump; offscreen: not visible), edge (the screen edge toward it if offscreen, else none).")
POINTED = {"type": "object", "properties": {"where": {"type": "string"}, "target": {"type": "string"}, "x": {"type": "integer"}, "y": {"type": "integer"},
                                            "reach": {"type": "string", "enum": ["walk", "jump", "offscreen"]}, "edge": {"type": "string", "enum": ["none", "left", "right", "top", "bottom"]}},
           "required": ["where", "target", "x", "y", "reach", "edge"], "additionalProperties": False}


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


def side(a, hw):
    if a.get("edge") in SIDES:
        return a["edge"]
    x, y = a["x"], a["y"]
    return SIDES[int(np.argmin([x, hw[1] - 1 - x, y, hw[0] - 1 - y]))]


class Sol:
    instant = False

    def __init__(self, n, run, brief, dev, hw=(240, 320), every=120, gap=30, budget=2, model="gpt-6.1-sol", effort="medium", s2=None):
        from couch.agent.s2 import S2
        self.n, self.hw, self.every, self.gap, self.effort, self.tok3, self.dir = n, hw, every, gap, effort, None, Path(run) / "sol"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.s2 = s2 or S2(model=model, effort=effort, workers=n + 2, timeout=120.0, log=str(self.dir / "raw.jsonl"), max_weekly=99)
        if self.s2.weekly is None:
            raise RuntimeError("the Codex weekly meter cannot be read")
        self.w0 = self.s2.weekly
        self.s2.max_weekly = self.w0 + budget
        self.text = f"{brief}\n\n{POINT}"
        self.ring, self.k, self.fill = torch.zeros(151, n, *hw, 3, dtype=torch.uint8, device=dev), 0, np.zeros(n, int)
        self.asked, self.fut, self.gen, self.stopped = np.full(n, -10 ** 9), [None] * n, np.zeros(n, int), False
        self.counts = collections.Counter()

    def see(self, frames):
        self.ring[self.k % 151] = frames
        self.k += 1
        self.fill = np.minimum(self.fill + 1, 151)

    def drop(self, i):
        self.asked[i], self.fill[i], self.gen[i] = -10 ** 9, 1, self.gen[i] + 1

    def ask(self, i, t):
        if (self.s2.weekly or 0) >= self.s2.max_weekly:
            if not self.stopped:
                self.log({"stop": "weekly", "t": int(t), "weekly": self.s2.weekly, "w0": self.w0})
            self.stopped = True
            return
        frames = self.ring[[(self.k - 1 - b) % 151 for b in (150, 100, 50, 0)], i].cpu().numpy()
        cv2.imwrite(str(self.dir / f"{i:02d}_{t:07d}.jpg"), np.ascontiguousarray(frames[-1][..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        tok = hashlib.sha1(self.tok3[i, -1].cpu().numpy().tobytes()).hexdigest()[:16] if self.tok3 is not None else None
        self.fut[i], self.asked[i] = (int(t), self.gen[i], self.s2.ask(self.text, list(frames), schema=POINTED, effort=self.effort, key=f"point:{i}:{t}", scale=2), tok), t
        self.counts["asked"] += 1

    def log(self, row):
        with open(self.dir / "answers.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")

    def __call__(self, t, idle, free=None):
        out = [None] * self.n
        for i in range(self.n):
            if self.fut[i] is not None and self.fut[i][2].done():
                t0, g, f, tok = self.fut[i]
                self.fut[i], a = None, f.result() if f.exception() is None else None
                ok = isinstance(a, dict) and isinstance(a.get("x"), int) and isinstance(a.get("y"), int)
                live = bool(g == self.gen[i])
                self.log({"env": i, "asked": t0, "t": int(t), "tok": tok, "live": live, "weekly": self.s2.weekly, "answer": a})
                self.counts["answered" if ok else "failed"] += 1
                if ok and live:
                    x, y = min(self.hw[1] - 1, max(0, a["x"])), min(self.hw[0] - 1, max(0, a["y"]))
                    out[i] = ("edge", side(a, self.hw)) if a.get("reach") == "offscreen" else ("goal", float(x), float(y), a.get("reach"), -1)
            if self.fut[i] is None and self.fill[i] >= 151 and not self.stopped and (t - self.asked[i] >= self.every or (idle[i] and t - self.asked[i] >= self.gap)):
                self.ask(i, t)
        return out

    def stats(self):
        c, self.counts = self.counts, collections.Counter()
        return {f"sol_{k}": v for k, v in c.items()} | self.s2.stats()

    def stop(self):
        self.s2.close()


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
        if hasattr(self.pointer, "see"):
            self.pointer.see(frames)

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
        if hasattr(self.pointer, "stop"):
            self.pointer.stop()

    def stats(self):
        c = self.counts
        out = {"learner": "hands", "goals": c["goals"], "edges": c["edges"], "arrived": c["arrived"], "cuts": c["cuts"], "planned_share": round(c["planned"] / max(c["ticks"], 1), 4)}
        self.counts = collections.Counter()
        return out | (self.pointer.stats() if hasattr(self.pointer, "stats") else {})


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def goal_source(goals, n, dev, seed=0, run=None, brief=None, hw=(240, 320)):
    if goals == "free":
        return Free(n, seed)
    if goals == "sol":
        if run is None or not brief:
            raise ValueError("goals 'sol' needs the run directory and the brief")
        return Sol(n, run, brief, dev, hw)
    if not str(goals).endswith(".pt") or not Path(goals).exists():
        raise ValueError(f"goals must be 'free', 'sol' or an existing pointer head .pt, got {goals!r}")
    head = Head().to(dev).eval()
    hd = torch.load(goals, map_location=dev, weights_only=False)
    head.load_state_dict(hd.get("state", hd))
    return Proposer(head, n)


def load(path, n, factors, device="cuda", goals=None, samples=256, eps=0.0, seed=0, heads=HEADS, hw=(240, 320), run=None, brief=None, **kw):
    dev = torch.device(device)
    files = [path, f"{heads}/foot/foot_head.pt", f"{heads}/flow/flow_head.pt"] + ([goals] if str(goals).endswith(".pt") else [])
    print(json.dumps({"hands_loaded": {str(f): sha(f) for f in files}, "goals": str(goals)} | ({"brief_sha256": hashlib.sha256(brief.encode()).hexdigest()} if goals == "sol" else {})), flush=True)
    pointer = goal_source(goals, n, dev, seed, run, brief, hw)
    dyn, foot, flow = Dyn(factors).to(dev).eval(), Foot().to(dev).eval(), Flow(factors).to(dev).eval()
    sd = torch.load(path, map_location=dev, weights_only=False)
    dyn.load_state_dict(grow(dyn.state_dict(), sd.get("dyn", sd)), strict=False)
    foot.load_state_dict(torch.load(files[1], map_location=dev))
    flow.load_state_dict(torch.load(files[2], map_location=dev))
    return Hands(dyn, foot, flow, pointer, n, factors, dev, hw, samples, eps, seed)
