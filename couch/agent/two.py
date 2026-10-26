import collections
import copy
import hashlib
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent import hands, player
from couch.agent.climb import Sense
from couch.agent.land import auc, pooled
from couch.agent.motor import Asks, Dyn, Flow, Foot, Head, Proposer
from couch.agent.policy import grow
from couch.agent.s2 import QUIET, Slots
from couch.agent.stub_learner import Point

REFLEX, TRY, EDGE = 0, 1, 2
GAP, DEADLINE, EDGE_T, NEAR, STALL, STILL, STEADY, CAM, PRE, MAXTRIES, TURN = 120, 200, 100, 12.0, 40.0, 20, 3, 20, 22, 5, 15
BACK, SLOTS, HOT, EPS, EPS_RETRY, HELD, MEMORY, PENDING, PH, RATIO, BATCH = (150, 100, 50), 16, 0.6, 0.1, 0.5, 4, 18000, 300, 1024, 8, 128
MODEL, MODELS, EFFORT, MARKS, CALLS, SPACE, COOL = "gpt-6.1-sol", ("gpt-6.1-sol", "gpt-6-luna", "gpt-6.1-terra"), "medium", (10, 20, 40, 80), 4, 1.0, 600.0
CADENCE = {"gap": GAP, "deadline": DEADLINE, "edge": EDGE_T, "tries": MAXTRIES, "back": BACK, "near": NEAR, "stall": STALL, "still": STILL, "steady": STEADY, "camera": CAM,
           "positive": PRE, "hot": HOT, "eps": EPS, "eps_retry": EPS_RETRY, "reflect_s": 600.0, "wait_s": 60.0, "turn": TURN, "calls_in_flight": CALLS, "space_s": SPACE, "cool_s": COOL}
SAID = {"success": "reached the point after {s} s", "camera": "reached the point after {s} s, but the camera turned in its last 2 s", "arrival": "the screen faded after {s} s and the body came out in another place",
        "stalled": "stalled {g} px from the point after {s} s, not moving", "gave_up": "gave up after {s} s, {g} px from the point", "died": "died after {s} s", "lost": "the point left the view after {s} s",
        "cut": "the camera cut to another view after {s} s, so the point was lost", "unread": "the screen faded after {s} s and what happened could not be read", "reset": "the game restarted"}
ROW = np.dtype([("t", np.int32), ("body", np.int16), ("try", np.int32), ("y", np.int8), ("held", np.int8), ("g", np.float32, 4), ("h0", np.float16, 256), ("pads", np.int8, (20, 9))])
def forced(S=256):
    return np.dtype([("t", np.int32), ("body", np.int16), ("try", np.int32), ("pick", np.int16), ("k", np.int16), ("eps", np.float32), ("g", np.float32, 4), ("h0", np.float16, 256), ("d", np.float16, S),
                     ("p", np.float16, S), ("futs", np.int8, (S, 20, 9))])


def append(path, b):
    with open(path, "ab") as fh:
        fh.write(b)


def tile(path, ask, x, y, now, qx, qy):
    a, b = np.ascontiguousarray(ask[..., ::-1]), np.ascontiguousarray(now[..., ::-1])
    cv2.circle(a, (int(x), int(y)), 7, (0, 0, 255), 2)
    cv2.circle(b, (int(round(qx)), int(round(qy))), 7, (0, 165, 255), 2)
    cv2.imwrite(str(path), np.concatenate([a, b], 1), [cv2.IMWRITE_JPEG_QUALITY, 85])


def digest(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode() if isinstance(x, str) else json.dumps(x, sort_keys=True).encode()).hexdigest()


def book_sha(d):
    h = hashlib.sha256()
    for name in ("notebook.md", "assign.json", "ledger.json", "notes.jsonl", "places.jsonl", "reflected"):
        p = Path(d) / name
        h.update(name.encode() + b"\0" + (p.read_bytes() if p.exists() else b"-") + b"\0")
    return h.hexdigest()


def frozen(buttons, model=MODEL):
    return {"play": digest(player.HANDS), "reflect": digest(player.REFLECT), "base": digest(player.BASE), "quiet": digest(QUIET), "schema": digest(player.hands_schema(buttons)),
            "model": model, "effort": EFFORT, "cadence": CADENCE}


def hint_buttons(buttons):
    return [b for b in buttons if b != "START"]


class Chunk(nn.Module):
    def __init__(self, w=256, hid=256, prior=-3.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * w + 4, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, prior)

    def forward(self, z, g):
        return self.net(torch.cat([z, g.expand(*z.shape[:-1], g.shape[-1])], -1))[..., 0]


def aim(goal, feet, hw):
    H, W = hw
    return torch.stack([(goal[..., 0] - feet[..., 0]) / (W / 2), (goal[..., 1] - feet[..., 1]) / (H / 2), goal[..., 0] / W - 0.5, goal[..., 1] / H - 0.5], -1)


def ranks(cost, pick):
    return (cost < cost.gather(1, pick[:, None])).sum(1)


@torch.no_grad()
def gate(rows, head, twin, dyn, dev, w=None, B=2000, seed=0):
    rows = [r for r in rows if r["y"] >= 0]
    y = np.array([r["y"] for r in rows], bool)
    if len(rows) < 20 or y.sum() < 3 or (~y).sum() < 3:
        return {"rows": len(rows), "positives": int(y.sum()), "pass": False, "why": "too few rows"}
    P, PT, D, K, A = [], [], [], [], []
    for s in range(0, len(rows), 32):
        b = rows[s:s + 32]
        futs = torch.as_tensor(np.stack([r["futs"] for r in b]), device=dev).long()
        h0 = torch.as_tensor(np.stack([r["h0"] for r in b]), device=dev).float()
        g = torch.as_tensor(np.stack([r["g"] for r in b]), device=dev).float()
        z = pooled(dyn, h0, futs)
        P.append(torch.sigmoid(head(z, g[:, None])))
        PT.append(torch.sigmoid(twin(z, g[:, None])))
        D.append(torch.as_tensor(np.stack([r["d"] for r in b]), device=dev).float())
        K.append(torch.as_tensor([r["pick"] for r in b], device=dev))
        for j, r in enumerate(b):
            if r.get("hint"):
                off = futs[j, r["pick"]].clone()
                off[:, r["hint"]] = 0
                A.append(float(torch.sigmoid(head(pooled(dyn, h0[j:j + 1], off[None, None]), g[j:j + 1, None]))[0, 0] - P[-1][j, r["pick"]]))
    p, pt, d, k = torch.cat(P), torch.cat(PT), torch.cat(D), torch.cat(K)
    sd, sp = (d.amax(1) - d.amin(1)).median(), (p.amax(1) - p.amin(1)).median()
    w = float(sd / sp.clamp_min(1e-6)) if w is None else w
    r_h, r_d, r_t = (ranks(c, k).cpu().numpy() for c in (d - w * p, d, d - w * pt))
    a_h, a_d, a_t = (auc(-r, y) for r in (r_h, r_d, r_t))
    tries = np.array([r["try"] for r in rows])
    ids = np.unique(tries)
    at = {c: np.flatnonzero(tries == c) for c in ids}
    rng, gd, gt = np.random.default_rng(seed), [], []
    for _ in range(B):
        ix = np.concatenate([at[c] for c in rng.choice(ids, len(ids))])
        if y[ix].all() or not y[ix].any():
            continue
        h, dd, tt = auc(-r_h[ix], y[ix]), auc(-r_d[ix], y[ix]), auc(-r_t[ix], y[ix])
        gd.append(h - dd)
        gt.append(h - tt)
    lo_d, lo_t = (float(np.percentile(x, 5)) if x else float("nan") for x in (gd, gt))
    ok = a_h - a_d >= 0.05 and a_h - a_t >= 0.10 and lo_d > 0 and lo_t > 0
    out = {"rows": len(rows), "positives": int(y.sum()), "clusters": len(ids), "w": round(w, 3), "auc_head": round(a_h, 4), "auc_d": round(a_d, 4), "auc_twin": round(a_t, 4),
           "gain_d": round(a_h - a_d, 4), "gain_twin": round(a_h - a_t, 4), "ci90_low_d": round(lo_d, 4), "ci90_low_twin": round(lo_t, 4), "pass": bool(ok)}
    hinted = [r for r in rows if r.get("hint")]
    if hinted:
        out |= {"hinted_rows": len(hinted), "hint_forced_share": round(float(np.mean([r["futs"][r["pick"]][:, r["hint"]].any() for r in hinted])), 4), "hint_zeroed_shift": round(float(np.mean(A)), 6)}
    return out


class Score:
    def __init__(self, a):
        self.a, self.keep = a, None

    def hot(self, idx):
        return [j for j, i in enumerate(idx) if self.a.mode[i] == TRY and self.a.hint[i]]

    def pool(self, plan, idx, foot3, goals, allow, tok3, prev):
        S, hot = plan.samples, self.hot(idx)
        futs = plan.chunks.gseq(len(idx), S, goals.device)
        if hot:
            futs[hot, S // 2:] = plan.chunks.gseq(len(hot), S - S // 2, goals.device, press=self.a.press[[idx[j] for j in hot]])
        return futs

    def plain(self, idx, d):
        m = torch.ones_like(d, dtype=torch.bool)
        hot = self.hot(idx)
        if hot:
            m[hot, d.shape[1] // 2:] = False
        return m

    @torch.no_grad()
    def cost(self, idx, tok3, prev, foot3, futs, d, goals):
        a = self.a
        if not a.learn and a.w == 0:
            return d
        _, h0, h = a.dyn.last
        z = pooled(a.dyn, h0, futs, h)
        g = aim(goals, foot3[:, -1, :2], a.hw)
        with a.hlock:
            p = torch.sigmoid(a.head(z, g[:, None]))
        self.keep = (futs, d, p, h0, g)
        if a.learn:
            o = a.dyn.out(h[torch.arange(len(idx), device=d.device), d.argmin(-1)])
            path = foot3[:, -1, None, :2] + o[..., :2]
            a.soon[idx] = ((path - goals[:, None]).norm(dim=-1) < NEAR).any(-1).cpu().numpy()
        return d - a.w * p

    def chose(self, plan, idx, b):
        a, keep, self.keep = self.a, self.keep, None
        if keep is None or not a.learn:
            return
        futs, d, p, h0, g = keep
        for j, i in enumerate(idx):
            if plan.left[i] == plan.commit - 1:
                a.forced_row(i, futs[j], d[j], p[j], h0[j], g[j], int(b[j]), int(plan.top[j]))


class Two(hands.Hands):
    def __init__(self, dyn, foot, flow, reflex, n, factors, device, hw=(240, 320), samples=256, seed=0, thinker=None, head=None, twin=None, w=0.0, learn=False, shuffle=False,
                 run=None, buttons=(), camera=(), train_device=None, lr=3e-4, marks=MARKS, meta=None):
        super().__init__(dyn, foot, flow, reflex, n, factors, device, hw, samples, 0.0, seed)
        self.th, self.learn, self.shuffle, self.w, self.buttons, self.meta = thinker, learn, shuffle, w, list(buttons), meta or {}
        self.cam = [1 + self.buttons.index(b) for b in camera if b in self.buttons]
        self.head, self.twin, self.hlock, self.block = (head or Chunk()).to(self.dev).eval(), (twin or Chunk()).to(self.dev).eval(), threading.Lock(), threading.Lock()
        self.plan.score = Score(self)
        self.asks, self.sense = Asks(n, self.dev, hw), Sense(n, 0.1252)
        self.mode, self.qleft, self.qk, self.tstart, self.did = np.zeros(n, int), np.zeros(n, int), np.ones(n, int), np.zeros(n, int), np.full(n, -1)
        self.cur, self.held, self.pend, self.phrase = [None] * n, [None] * n, [[] for _ in range(n)], [""] * n
        self.fade_at, self.cut_at, self.reset_at, self.camt, self.gset = (np.full(n, -10 ** 9) for _ in range(5))
        self.drun, self.dark0, self.dark, self.want, self.soon, self.tclose = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, int)
        self.press, self.hint = np.tile(self.chunks.press, (n, 1)).astype(np.float32), [()] * n
        H, W = hw
        self.rf, self.rt = torch.zeros(SLOTS, n, H, W, 3, dtype=torch.uint8, device=self.dev), np.full((SLOTS, n), -1)
        self.fh, self.snap = torch.zeros(n, STILL + 1, 2, device=self.dev), [{} for _ in range(n)]
        self.tid, self.dir, self.rng = 0, Path(run) / "two" if run else None, np.random.default_rng(seed + 211)
        if self.dir is not None:
            (self.dir / "tiles").mkdir(parents=True, exist_ok=True)
        self.disk, self.counts, self.lastjump = ThreadPoolExecutor(1), collections.Counter(), np.zeros(n)
        self.ph, self.trows, self.due, self.recent, self.fts, self.epsv = np.zeros((PH, n, len(factors)), np.int64), {}, collections.deque(), collections.deque(), {}, np.zeros(n, np.float32)
        self.train, self.evals, self.hforced, self.probes, self.gates = [], [], [], [], []
        self.steps, self.loss, self.nrows, self.halt, self.thread = 0, 0.0, 0, False, None
        self.marks = [m for m in marks]
        self.tdev = torch.device(train_device) if train_device else self.dev
        if learn:
            self.tdyn = copy.deepcopy(dyn).to(self.tdev).eval()
            self.live, self.ltwin = copy.deepcopy(self.head).to(self.tdev).train(), copy.deepcopy(self.twin).to(self.tdev).train()
            self.opt = torch.optim.AdamW(list(self.live.parameters()) + list(self.ltwin.parameters()), lr, weight_decay=1e-4)

    def log(self, name, row):
        if self.dir is not None:
            self.disk.submit(player.jlog, self.dir / name, row)

    @torch.no_grad()
    def observe(self, tok, thumb, hud, pad, first):
        out = super().observe(tok, thumb, hud, pad, first)
        t, h = self.t, hud.cpu().numpy() if torch.is_tensor(hud) else np.asarray(hud)
        first = np.asarray(first.cpu() if torch.is_tensor(first) else first, bool)
        self.dark = h[:, 0] == -1
        self.drun = np.where(self.dark, self.drun + 1, 0)
        self.dark0 = np.where(self.dark & (self.drun == 1), t, self.dark0)
        for i in np.flatnonzero(self.drun == 3):
            self.fade_at[i] = self.dark0[i]
            self.snap[i][int(self.dark0[i])] = {"mode": int(self.mode[i]), "age": int(t - self.gset[i]), "pending": bool(self.th is not None and self.th.fut[i] is not None), "try": None if self.cur[i] is None else self.cur[i]["id"]}
        for i in np.flatnonzero(first):
            self.reset_at[i], self.rt[:, i] = t, -1
            if self.cur[i] is not None:
                self.end(i, t, "reset")
            for r in self.pend[i]:
                self.settle(i, r, "reset")
            self.pend[i] = []
            if self.held[i] is not None and self.th is not None:
                self.th.report(i, "dropped: the game restarted after the frames you saw", self.held[i][1]["did"])
            self.held[i], self.mode[i], self.qleft[i], self.edge[i] = None, REFLEX, 0, -1
        self.asks.void(first)
        mt = torch.as_tensor(tok).float().mean((1, 2)).cpu().numpy()
        for e in self.sense.step(t, self.dark, h[:, 1], mt, first):
            i = e["body"]
            s = self.snap[i].pop(int(e["a"]), {})
            self.counts["fade_" + e["kind"]] += 1
            if e["gameover"]:
                self.want[i] = True
            r = next((r for r in self.pend[i] if r["fade"] == e["a"]), None)
            if r is not None:
                self.pend[i].remove(r)
                self.settle(i, r, {"arrival": "arrival", "death": "died"}.get(e["kind"], "unread"))
            elif e["kind"] == "death" and self.th is not None:
                self.th.report(i, "then the body died while " + ("heading for an edge" if s.get("mode") == EDGE else "following its reflex goals"))
            self.log("fades.jsonl", {k: (int(v) if isinstance(v, (np.integer, bool, np.bool_)) else v) for k, v in e.items()} | {"t": int(t), "snap": s})
        for i in range(self.n):
            for r in [r for r in self.pend[i] if t - r["fade"] > PENDING]:
                self.pend[i].remove(r)
                self.settle(i, r, "unread")
            for a in [a for a in self.snap[i] if t - a > 2 * PENDING]:
                self.snap[i].pop(a)
        return out

    def slot(self, i, tick):
        d = np.abs(self.rt[:, i] - tick)
        s = int(d.argmin())
        return s if self.rt[s, i] >= 0 and d[s] <= 9 and self.rt[s, i] >= self.reset_at[i] else None

    def carried(self, i, x, y):
        q = self.asks.map(i, x, y)
        W, H = self.hw[1], self.hw[0]
        if q is None:
            if not self.asks.live[i]:
                return None, None
            p = torch.tensor([float(x), float(y)], device=self.dev)
            dd = (self.asks.grid - p).norm(dim=-1)
            w = (dd < 24).float() / (dd + 4)
            q = p + (w[:, None] * (self.asks.pts[i] - self.asks.grid)).sum(0) / w.sum().clamp_min(1e-6)
            if 0 <= float(q[0]) < W and 0 <= float(q[1]) < H:
                return None, None
        if 0 <= float(q[0]) < W and 0 <= float(q[1]) < H:
            return q, None
        dx, dy = float(q[0]) / W - 0.5, float(q[1]) / H - 0.5
        return q, ("left" if dx < 0 else "right") if abs(dx) > abs(dy) else ("top" if dy < 0 else "bottom")

    def towards(self, i, t, side, left=EDGE_T):
        self.mode[i], self.edge[i], self.has[i], self.left[i], self.close[i], self.gset[i] = EDGE, hands.SIDES.index(side), True, left, 0, t
        self.goal[i] = self.rim[self.edge[i]]
        self.plan.best[i], self.plan.left[i] = None, 0

    def apply(self, i, t, t0, a):
        th, why = self.th, None
        for at, what in ((self.fade_at[i], "the screen faded"), (self.cut_at[i], "the camera cut to another view"), (self.reset_at[i], "the game restarted")):
            if at > t0:
                why = what
        row = {"body": int(i), "did": a["did"], "asked": int(t0), "landed": a["landed"], "applied": int(t)}
        if why:
            th.report(i, f"dropped: {why} after the frames you saw", a["did"])
            self.counts["answer_void"] += 1
            return self.log("applied.jsonl", row | {"fate": "void", "why": why})
        if a["kind"] == "edge":
            self.towards(i, t, a["edge"])
            self.did[i] = a["did"]
            th.report(i, f"headed toward the {a['edge']} edge", a["did"])
            self.counts["answer_edge"] += 1
            return self.log("applied.jsonl", row | {"fate": "edge", "side": a["edge"]})
        q, side = self.carried(i, a["x"], a["y"])
        if q is None:
            th.report(i, "the point left the view before your answer arrived, so it was dropped", a["did"])
            self.counts["answer_lost"] += 1
            return self.log("applied.jsonl", row | {"fate": "lost"})
        if side is not None:
            self.towards(i, t, side)
            self.did[i] = a["did"]
            th.report(i, f"the point had moved off screen, so the body headed toward the {side} edge", a["did"])
            self.counts["answer_offscreen"] += 1
            return self.log("applied.jsonl", row | {"fate": "edge", "side": side, "carried": [round(float(q[0]), 1), round(float(q[1]), 1)]})
        if float((q - self.foot3[i, -1, :2]).norm()) < NEAR:
            th.report(i, "the feet already stood on the point, so no try was made", a["did"])
            self.counts["answer_onfeet"] += 1
            return self.log("applied.jsonl", row | {"fate": "onfeet"})
        self.did[i], self.qk[i], self.qleft[i], self.phrase[i] = a["did"], a["tries"], a["tries"] - 1, a["target"]
        self.hint[i] = tuple(b for b in a["buttons"] if b in self.buttons and b != "START")
        self.press[i] = self.chunks.press
        for b in self.hint[i]:
            j = self.buttons.index(b)
            self.press[i, j] = max(self.press[i, j], HOT)
        self.counts["answer_try"] += 1
        self.log("applied.jsonl", row | {"fate": "try", "x": a["x"], "y": a["y"], "carried": [round(float(q[0]), 1), round(float(q[1]), 1)], "tries": a["tries"], "hint": list(self.hint[i]), "target": a["target"]})
        if self.dir is not None and a.get("frame") is not None:
            self.disk.submit(tile, self.dir / "tiles" / f"{a['did']}.jpg", a["frame"], a["x"], a["y"], self.frames[i].cpu().numpy(), float(q[0]), float(q[1]))
        self.begin(i, t, q)

    def begin(self, i, t, q=None):
        if q is not None:
            self.goal[i] = q
        self.mode[i], self.has[i], self.close[i], self.tclose[i], self.edge[i], self.tstart[i], self.gset[i] = TRY, True, 0, 0, -1, t, t
        self.plan.best[i], self.plan.left[i] = None, 0
        self.tid += 1
        f = self.foot3[i, -1, :2].tolist()
        self.cur[i] = {"id": self.tid, "body": int(i), "did": int(self.did[i]), "k": int(self.qk[i] - self.qleft[i]), "of": int(self.qk[i]), "start": int(t), "target": self.phrase[i],
                       "x": round(float(self.goal[i, 0]), 1), "y": round(float(self.goal[i, 1]), 1), "fx": round(f[0], 1), "fy": round(f[1], 1), "hint": list(self.hint[i])}
        self.trows[self.tid] = []
        self.counts["tries"] += 1
        if self.th is not None:
            self.th.tried(self.phrase[i], "tries")

    def end(self, i, t, why):
        r, self.cur[i] = self.cur[i], None
        r |= {"end": int(t), "why": why, "gap": round(float(self.gap[i]), 1), "cam": bool(t - self.camt[i] < CAM)}
        self.has[i], self.mode[i], self.edge[i] = False, REFLEX, -1
        self.plan.best[i], self.plan.left[i] = None, 0
        if why == "faded":
            r["fade"] = int(self.dark0[i])
            self.pend[i].append(r)
        else:
            self.settle(i, r, "camera" if why == "success" and r["cam"] else why)
        if why == "reset":
            return
        if self.drun[i] > 0:
            self.qleft[i] = 0
            return
        if self.held[i] is not None:
            held, self.held[i] = self.held[i], None
            self.apply(i, t, *held)
        elif why in ("stalled", "gave_up") and self.qleft[i] > 0:
            self.qleft[i] -= 1
            self.begin(i, t)
        else:
            self.qleft[i] = 0

    def settle(self, i, r, out):
        r["outcome"], end = out, r.get("fade", r["end"])
        self.counts["try_" + out] += 1
        if self.th is not None and out != "reset":
            self.th.report(i, f"try {r['k']} of {r['of']}: " + SAID[out].format(s=round((end - r["start"]) / 10), g=int(r["gap"])), r["did"])
            self.th.tried(r["target"], {"success": "reached", "arrival": "reached", "died": "hurt", "lost": "replaced", "cut": "replaced"}.get(out, "gave_up"), (end - r["start"]) / 10)
        self.log("tries.jsonl", r)
        rows = self.trows.pop(r["id"], None)
        if not self.learn or rows is None or out in ("unread", "reset"):
            return
        true = out in ("success", "arrival")
        self.recent.append((r["end"], true))
        while self.recent and self.recent[0][0] < r["end"] - MEMORY:
            self.recent.popleft()
        ok = self.recent[int(self.rng.integers(len(self.recent)))][1] if self.shuffle else true
        y = [int(ok and end - PRE <= t0 < end) for t0, _, _ in rows]
        for tf, b in self.fts.pop(r["id"], []):
            self.log("forced_labels.jsonl", {"t": tf, "body": b, "try": r["id"], "y": int(true and end - PRE <= tf < end), "trained_y": int(ok and end - PRE <= tf < end)})
        for f in self.hforced:
            if f["try"] == r["id"]:
                f["y"] = int(true and end - PRE <= f["t"] < end)
        if rows:
            self.due.append((max(t0 for t0, _, _ in rows) + 21, int(i), r["id"], rows, y))

    def forced_row(self, i, futs, d, p, h0, g, pick, k):
        tr = self.cur[i]["id"] if self.mode[i] == TRY and self.cur[i] is not None else -1
        f = np.zeros((), forced(len(d)))
        f["t"], f["body"], f["try"], f["pick"], f["k"], f["eps"] = self.t, i, tr, pick, k, self.epsv[i]
        f["g"], f["h0"], f["d"], f["p"], f["futs"] = g.float().cpu().numpy(), h0.half().cpu().numpy(), d.half().cpu().numpy(), p.half().cpu().numpy(), futs.to(torch.int8).cpu().numpy()
        self.counts["forced"] += 1
        if tr >= 0:
            self.fts.setdefault(tr, []).append((int(self.t), int(i)))
            if i % HELD == HELD - 1:
                self.hforced.append({name: f[name].copy() for name in f.dtype.names} | {"y": -1, "t": int(self.t), "body": int(i), "try": tr, "pick": pick, "hint": [1 + self.buttons.index(b) for b in self.hint[i]]})
        self.log("forced.jsonl", {"t": int(self.t), "body": int(i), "try": tr, "pick": pick, "k": k, "eps": round(float(self.epsv[i]), 3), "rank": int((f["d"] < f["d"][pick]).sum()), "propensity": round(1 / k, 5),
                                  "start_prob": round(float(self.epsv[i]) / self.plan.commit, 5)})
        if self.dir is not None:
            self.disk.submit(append, self.dir / "forced.bin", f.tobytes())

    def rows_due(self, t):
        while self.due and self.due[0][0] <= t:
            _, i, tr, rows, y = self.due.popleft()
            out = np.zeros(len(rows), ROW)
            for k, (t0, h0, g) in enumerate(rows):
                out[k] = (t0, i, tr, y[k], i % HELD == HELD - 1, g, h0, self.ph[np.arange(t0 + 1, t0 + 21) % PH, i])
            self.log_rows(out)
            with self.block:
                (self.evals if i % HELD == HELD - 1 else self.train).append(out)
                self.nrows += int(len(out)) if i % HELD != HELD - 1 else 0

    def log_rows(self, out):
        if self.dir is not None:
            self.disk.submit(append, self.dir / "rows.bin", out.tobytes())

    @torch.no_grad()
    def act(self, h, z, goal, left):
        t, n, H, W = self.t, self.n, self.hw[0], self.hw[1]
        if self.th is not None and self.th.meterer is None:
            self.th.start()
        sent = self.next.copy()
        self.ph[t % PH] = sent
        prev = torch.as_tensor(np.stack([self.last, sent], 1), device=self.dev)
        new = self.chunks.step().copy()
        if t % 10 == 0 and self.frames is not None:
            k = (t // 10) % SLOTS
            self.rf[k], self.rt[k] = self.frames, t
        moved, vis = self.flow.carry(torch.cat([self.goal[:, None], self.asks.pts], 1), self.tok3[:, 1], self.tok3[:, 2], prev)
        self.goal = moved[:, 0]
        self.asks.update(moved[:, 1:], vis[:, 1:])
        jump = (1 - F.cosine_similarity(self.tok3[:, 1].float().flatten(1), self.tok3[:, 2].float().flatten(1), dim=1)).cpu().numpy()
        cuts, self.lastjump = (self.lastjump > 0.35) & (jump < 0.15) & ~self.reset, jump
        if self.cam:
            self.camt[sent[:, self.cam].any(1)] = t
        view = cuts & (t - self.camt > TURN)
        self.cut_at[view] = t
        self.counts["cuts"] += int(cuts.sum())
        self.counts["cuts_turn"] += int((cuts & ~view).sum())
        self.has &= ~(cuts & (self.edge < 0) & (self.mode == REFLEX))
        if self.th is not None:
            for i, t0, a in self.th(t):
                if a is None:
                    continue
                if self.mode[i] == TRY or self.drun[i] > 0:
                    self.held[i] = (t0, a)
                    self.counts["answer_held"] += 1
                else:
                    self.apply(i, t, t0, a)
            if self.th.capped and self.dir is not None and not (self.dir.parent / "STOP").exists():
                (self.dir.parent / "STOP").touch()
        free = self.mode == REFLEX
        self.pointer.tok3 = self.tok3
        for i, out in enumerate(self.pointer(self.t, free & ~self.has, free)):
            if out is not None and free[i]:
                self.aim(i, out)
                self.gset[i] = t
        self.fhist = torch.cat([self.fhist[:, 1:], self.foot3[:, -1, None, :2]], 1)
        self.fh = torch.cat([self.fh[:, 1:], self.foot3[:, -1, None, :2]], 1)
        mv = (self.fhist[:, -1] - self.fhist[:, 0]).norm(dim=-1).cpu().numpy()
        still = ((self.fh[:, -1] - self.fh[:, 0]).norm(dim=-1) < 3).cpu().numpy()
        last_gap, self.gap = self.gap, (self.goal - self.foot3[:, -1, :2]).norm(dim=-1).cpu().numpy()
        airborne = (self.foot3[:, -1, 4] > 0.5).cpu().numpy()
        on = (self.gap < NEAR) & ~airborne & (np.abs(self.gap - last_gap) < 4)
        tries = self.mode == TRY
        hb = self.has & ~tries
        near = hb & (on | ((self.gap < 40) & (mv < 3) & (self.left <= 180)))
        for i in np.flatnonzero(hb & (self.edge >= 0)):
            self.goal[i] = self.rim[self.edge[i]]
        self.close = np.where(near, self.close + 1, 0)
        self.left -= hb
        done = hb & ((self.close >= 3) | (self.left <= 0))
        self.counts["reflex_arrived"] += int((hb & (self.close >= 3) & (self.mode == REFLEX)).sum())
        self.has &= ~done
        self.edge[~self.has] = -1
        self.mode[(self.mode == EDGE) & ~self.has] = REFLEX
        self.tclose = np.where(tries & on, self.tclose + 1, 0)
        g = self.goal.cpu().numpy()
        inside = (g[:, 0] >= 0) & (g[:, 0] < W) & (g[:, 1] >= 0) & (g[:, 1] < H)
        for i in np.flatnonzero(tries):
            el = t - self.tstart[i]
            why = ("faded" if self.drun[i] >= 3 else "cut" if view[i] else "lost" if not inside[i] else "success" if self.tclose[i] >= STEADY
                   else "stalled" if self.gap[i] < STALL and still[i] and el >= STILL else "gave_up" if el >= DEADLINE else None)
            if why:
                self.end(i, t, why)
        for i in range(n):
            if self.held[i] is not None and self.mode[i] != TRY and self.drun[i] == 0:
                held, self.held[i] = self.held[i], None
                self.apply(i, t, *held)
        if self.th is not None and not self.th.capped:
            self.ask(t)
        idx = list(np.flatnonzero(self.has))
        forced = np.zeros(n, bool)
        if idx:
            eps = np.array([EPS_RETRY if self.mode[i] == TRY and self.qk[i] - self.qleft[i] >= 2 and self.soon[i] else EPS for i in idx]) if self.learn else None
            if eps is not None:
                self.epsv[idx] = eps
            new[idx] = self.plan(self.dyn, idx, self.tok3[idx], prev[idx], self.foot3[idx], self.goal[idx], eps=eps)
            forced[idx] = self.plan.left[idx] > 0
            if self.learn:
                tr = [j for j, i in enumerate(idx) if self.mode[i] == TRY and self.cur[i] is not None]
                if tr:
                    h0 = self.dyn.last[1][tr].half().cpu().numpy()
                    ga = aim(self.goal[[idx[j] for j in tr]], self.foot3[[idx[j] for j in tr], -1, :2], self.hw).cpu().numpy()
                    for m, j in enumerate(tr):
                        self.trows[self.cur[idx[j]]["id"]].append((t, h0[m], ga[m]))
        if self.learn:
            self.rows_due(t)
        self.planned = self.has.copy()
        self.src, self.xp = np.where(self.planned, 1, 3).astype(np.uint8), ~self.planned | forced
        self.counts["ticks"] += n
        for m, name in ((REFLEX, "reflex"), (TRY, "try"), (EDGE, "edge")):
            self.counts["mode_" + name] += int((self.mode == m).sum())
        self.last, self.next, self.t = sent, new, t + 1
        return Point(torch.as_tensor(sent, device=self.dev), torch.zeros(n, device=self.dev))

    def status(self, i, t):
        if self.mode[i] == TRY:
            return f"try {self.qk[i] - self.qleft[i]} of {self.qk[i]} at '{self.phrase[i]}' running for {round((t - self.tstart[i]) / 10)} s, {int(self.gap[i])} px from the point"
        if self.mode[i] == EDGE:
            return f"heading toward the {hands.SIDES[self.edge[i]]} edge for {round((t - self.gset[i]) / 10)} s"
        return None

    def ask(self, t):
        th = self.th
        for i in np.argsort(th.asked, kind="stable"):
            if th.fut[i] is not None or self.held[i] is not None or t - th.asked[i] < GAP or t < 15 * i or self.dark[i] or self.pend[i] or self.sense.open[i] or self.sense.run0[i] >= 0:
                continue
            if not (self.mode[i] in (REFLEX, EDGE) or (self.mode[i] == TRY and self.qleft[i] == 0)):
                continue
            slots = [self.slot(i, t - b) for b in BACK]
            if any(s is None for s in slots):
                continue
            if not th.free():
                return
            fr = torch.stack([self.rf[s, i] for s in slots] + [self.frames[i]]).cpu().numpy()
            if not th.ask(i, t, list(fr), self.status(i, t)):
                return
            self.asks.seed(i)
            self.log("asks.jsonl", {"body": int(i), "t": int(t), "ticks": [int(self.rt[s, i]) for s in slots] + [int(t)], "mode": int(self.mode[i])})

    def start(self):
        if self.th is not None:
            self.th.start()
        if self.learn and self.thread is None:
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()

    def loop(self):
        while not self.halt:
            time.sleep(0.002 if self.update() else 0.2)

    def batch(self):
        with self.block:
            if len(self.train) < 4 or self.steps * BATCH >= self.nrows * RATIO:
                return None
            pick = [self.train[k] for k in self.rng.integers(0, len(self.train), BATCH)]
        rows = np.stack([r[self.rng.integers(len(r))] for r in pick])
        to = lambda x, dt: torch.as_tensor(np.ascontiguousarray(x), device=self.tdev).to(dt)
        return to(rows["h0"], torch.float32), to(rows["g"], torch.float32), to(rows["pads"], torch.long), to(rows["y"], torch.float32)

    def update(self):
        if self.marks and self.t * self.n / 36000 >= self.marks[0]:
            self.mark(self.marks.pop(0))
        b = self.batch()
        if b is None:
            return False
        h0, g, pads, y = b
        with torch.no_grad():
            z = pooled(self.tdyn, h0, pads[:, None])[:, 0]
            zt = pooled(self.tdyn, h0, pads[torch.randperm(len(pads), device=self.tdev)][:, None])[:, 0]
        loss = F.binary_cross_entropy_with_logits(self.live(z, g), y) + F.binary_cross_entropy_with_logits(self.ltwin(zt, g), y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.steps += 1
        self.loss = 0.99 * self.loss + 0.01 * float(loss.detach()) if self.steps > 1 else float(loss.detach())
        if self.steps % 50 == 0 or self.steps in (1, 10):
            with self.hlock:
                self.head.load_state_dict(self.live.state_dict())
                self.twin.load_state_dict(self.ltwin.state_dict())
            self.probe()
        return True

    @torch.no_grad()
    def probe(self):
        rows = [f for f in self.hforced if f["y"] >= 0][:8] or self.hforced[:8]
        if not rows:
            return self.log("learn.jsonl", {"kind": "update", "steps": self.steps, "loss": round(self.loss, 5), "rows": self.nrows, "tries": len(self.train)})
        futs = torch.as_tensor(np.stack([r["futs"] for r in rows]), device=self.dev).long()
        h0, g = (torch.as_tensor(np.stack([r[k] for r in rows]), device=self.dev).float() for k in ("h0", "g"))
        d = torch.as_tensor(np.stack([r["d"] for r in rows]), device=self.dev).float()
        with self.hlock:
            p = torch.sigmoid(self.head(pooled(self.dyn, h0, futs), g[:, None]))
        w = float((d.amax(1) - d.amin(1)).median() / (p.amax(1) - p.amin(1)).median().clamp_min(1e-6))
        pick = torch.as_tensor([r["pick"] for r in rows], device=self.dev)
        self.log("learn.jsonl", {"kind": "update", "steps": self.steps, "loss": round(self.loss, 5), "rows": self.nrows, "tries": len(self.train), "w_matched": round(w, 3), "w": self.w,
                                 "probes": [{"t": r["t"], "body": r["body"], "try": r["try"], "y": r["y"], "pick": r["pick"], "best_d": int(d[m].argmin()), "best_dp": int((d[m] - w * p[m]).argmin()),
                                             "rank_pick_d": int(ranks(d[m:m + 1], pick[m:m + 1])), "rank_pick_dp": int(ranks((d - w * p)[m:m + 1], pick[m:m + 1])), "p_pick": round(float(p[m, r["pick"]]), 5)}
                                            for m, r in enumerate(rows)]})

    def mark(self, m):
        with self.hlock:
            head, twin = copy.deepcopy(self.head), copy.deepcopy(self.twin)
        res = gate(list(self.hforced), head, twin, self.dyn, self.dev) | {"mark_body_hours": m, "t": int(self.t)}
        if res["pass"]:
            self.w = res["w"]
        self.gates.append(res)
        self.log("learn.jsonl", {"kind": "gate"} | res | {"w_now": self.w})
        if self.dir is not None:
            self.save(self.dir / f"ckpt_{m}h.pt")

    def save(self, path):
        if not self.learn:
            return
        path = Path(path)
        with self.hlock:
            torch.save({"dyn": {k: v.detach().cpu() for k, v in self.dyn.state_dict().items()}, "foot": self.foot.state_dict(), "flow": self.flow.state_dict(), "reflex": self.pointer.head.state_dict(),
                        "head": self.head.state_dict(), "twin": self.twin.state_dict(), "w": self.w, "learner": "two", "manifest": self.meta.get("manifest"), "t": self.t, "steps": self.steps,
                        "body_hours": round(self.t * self.n / 36000, 3), "gates": self.gates, "shuffle": self.shuffle}, path)
        if self.th is not None and not self.th.read:
            dst, tmp = path.with_suffix(".notebook"), path.with_suffix(".notebook.tmp")
            self.th.flush()
            with self.th.book.lock:
                shutil.rmtree(tmp, ignore_errors=True)
                shutil.copytree(self.th.book.root, tmp)
            shutil.rmtree(dst, ignore_errors=True)
            tmp.rename(dst)

    def stop(self):
        self.halt = True
        if self.thread is not None:
            self.thread.join(30)
        if self.th is not None:
            self.th.stop()
        for i in range(self.n):
            if self.cur[i] is not None:
                self.cur[i] |= {"end": int(self.t), "why": "censored", "outcome": "censored", "gap": round(float(self.gap[i]), 1)}
                self.log("tries.jsonl", self.cur[i])
            for r in self.pend[i]:
                self.log("tries.jsonl", r | {"outcome": "censored"})
        self.disk.shutdown(wait=True)

    def stats(self):
        c, self.counts = self.counts, collections.Counter()
        T = max(c["ticks"], 1)
        out = {"learner": "two", "tries": c["tries"], "forced": c["forced"], "steps": self.steps, "loss": round(self.loss, 5), "rows": self.nrows, "w": self.w,
               "try_share": round(c["mode_try"] / T, 4), "edge_share": round(c["mode_edge"] / T, 4), "reflex_share": round(c["mode_reflex"] / T, 4)}
        out |= {k: v for k, v in c.items() if k.startswith(("try_", "answer_", "fade_", "reflex_", "cuts"))}
        return out | (self.th.stats() if self.th is not None else {})


def load(path, n, factors, device="cuda", goals=None, samples=256, seed=0, learn=True, train_device=None, run=None, brief=None, shuffle=False, hw=(240, 320), buttons=(), camera=(), points=0.0, notebook=None, **kw):
    dev = torch.device(device)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    man = sd["manifest"]
    model = man.get("model")
    if model not in MODELS:
        raise ValueError(f"the checkpoint's thinker model {model!r} is not one of {MODELS}")
    want = frozen(hint_buttons(buttons), model)
    bad = [k for k in want if man.get(k) != want[k]]
    if bad or (brief is not None and man.get("brief") != digest(brief)):
        raise ValueError(f"the checkpoint was frozen with other {bad or ['brief']}: a new parent and a fresh read of frozen")
    if learn and run is not None and (Path(run) / "two" / "tries.jsonl").exists():
        raise ValueError("couch.agent.two cannot resume a learning run (its clock, try ids, marks and stored rows would restart): start a fresh run directory")
    if goals not in ("think", "reflex"):
        raise ValueError("couch.agent.two takes --goals think (the thinker on) or reflex (the f5_sol head only)")
    dyn, foot, flow, reflex = Dyn(factors).to(dev).eval(), Foot().to(dev).eval(), Flow(factors).to(dev).eval(), Head().to(dev).eval()
    dyn.load_state_dict(grow(dyn.state_dict(), sd["dyn"]), strict=False)
    foot.load_state_dict(sd["foot"])
    flow.load_state_dict(sd["flow"])
    reflex.load_state_dict(sd["reflex"])
    head, twin = Chunk(), Chunk()
    head.load_state_dict(sd["head"])
    twin.load_state_dict(sd["twin"])
    th, src = None, None
    if goals == "think":
        from couch.agent.s2 import S2
        src = Path(notebook) if notebook else Path(path).with_suffix(".notebook") if Path(path).with_suffix(".notebook").is_dir() else Path(path).parent / "notebook"
        dst = Path(run) / "notebook"
        if not dst.exists():
            shutil.copytree(src, dst)
        if not learn and book_sha(dst) != book_sha(src):
            raise ValueError(f"a read starts from an untouched copy of {src}")
        s2 = S2(model=model, effort=EFFORT, workers=n + 4, timeout=CADENCE["wait_s"] + 30, log=str(Path(run) / "two" / "s2_raw.jsonl"), max_weekly=99, base=player.BASE, instructions=QUIET, cool=COOL)
        if s2.weekly is None:
            s2.close()
            raise RuntimeError("the Codex weekly meter cannot be read")
        if not points or points <= 0:
            s2.close()
            raise ValueError("--points: the card's Codex points above the meter at launch")
        cap = s2.weekly + points
        s2.max_weekly = cap
        (Path(run) / "two").mkdir(parents=True, exist_ok=True)
        player.jlog(Path(run) / "two" / "meter.jsonl", {"time": round(time.time(), 1), "weekly": s2.weekly, "start": True, "cap": cap, "points": points})
        th = player.Thinker(s2, brief, n, hint_buttons(buttons), player.Notebook(dst), run, hw, read=not learn, reflect=CADENCE["reflect_s"], effort=EFFORT, model=model, wait=CADENCE["wait_s"], cap=cap, slots=Slots(CALLS), space=SPACE)
    print(json.dumps({"two_loaded": {str(path): digest(Path(path).read_bytes())}, "goals": goals, "learn": bool(learn), "shuffle": bool(shuffle), "w": sd.get("w", 0.0), "manifest": man,
                      "notebook": None if src is None else {"from": str(src), "sha": book_sha(src)}}), flush=True)
    return Two(dyn, foot, flow, Proposer(reflex, n), n, factors, dev, hw, samples, seed, th, head, twin, sd.get("w", 0.0), learn, shuffle, run, buttons, camera, train_device,
               meta={"manifest": man})
