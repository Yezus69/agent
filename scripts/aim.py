import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")
from couch.agent.aim import L, MC_H, NB, NEUTRAL, STICK, Graph, Hands, Library, Ring, TwoHot, World, build_library, combo_masks, gather, hands_loss, merge_plans, ridge_above, ridge_fit, sample, search, serve_inputs, world_batch, world_from, world_loss
from couch.agent.judge import BASE, DEV, GAME_RUBRIC, REVIEW, game_review_prompt, game_rubric_prompt, game_zoom_prompt, life_sheets
from squirrel import BUTTONS, HZ, Archive, Frames, Scalars, Senses, Telem, TerraBar, pads, smooth3

TARGET_TEXT = (" Then pick the one frame of this recording that best shows where Mario should go next to work on the next milestone toward the star he is "
               "nearest to winning: Mario standing at the spot where that milestone's move is done (for example on or right beside the thing the move is "
               "done to), with the spot clearly visible. Give its frame number as \"target\" and, in a few words, the move to practise there as \"practise\". "
               "As \"buttons\", list one to four button combinations that perform that move, using only these controller button names: "
               + ", ".join(BUTTONS[:NB]) + "; join buttons pressed in the same move with \"+\" (for example \"A\", \"A+Z\", \"B\"). "
               "Give target 0 if no frame shows such a spot.")
REVIEW_T = {"type": "object", "properties": {"frames": REVIEW["properties"]["frames"], "target": {"type": "integer"}, "practise": {"type": "string"},
                                             "buttons": {"type": "array", "items": {"type": "string"}}},
            "required": ["frames", "target", "practise", "buttons"], "additionalProperties": False}
NOPAD = np.array([NEUTRAL] + [0] * NB, np.uint8)


def jsonl(path, row):
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")


def publish(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def relabel(ring, i, lo, hi, rows, vals, bar, scale=5.0, theta=0.1, remove=True):
    if not (ring.lo() <= lo and hi < ring.t) or len(vals) < 3:
        return None
    s = np.arange(lo, hi + 1)
    dead = ring.dead[s % ring.c, i].copy()
    old = ring.paid(s, i)
    if remove:
        for j in np.flatnonzero((np.abs(old) > 0) & ~dead):
            ring.reward(int(s[j]), i, -float(old[j]))
    sm = smooth3(vals)
    top, paid, writes, at = float(bar), 0.0, 0, []
    for k in range(len(sm)):
        g = (sm[k] - top) / scale
        if g >= theta:
            row = int(rows[k])
            if lo <= row <= hi and not ring.dead[row % ring.c, i]:
                ring.reward(row, i, float(g))
                paid, writes = paid + g, writes + 1
                at.append(row)
            top = sm[k]
    return {"old": round(float(old[(np.abs(old) > 0) & ~dead].sum()), 4) if remove else 0.0, "new": round(paid, 4), "writes": writes, "peak": round(float(sm.max()), 2), "bar": round(float(bar), 2),
            "rows": at}


class Targets:
    def __init__(self, path, active=8):
        self.path, self.n_active, self.items = Path(path), int(active), []
        if self.path.exists():
            self.items = torch.load(self.path, map_location="cpu", weights_only=False)["items"]

    def add(self, x0, x2, a0, a1, meta):
        self.items.append({"x0": np.asarray(x0, np.int8), "x2": np.asarray(x2, np.int8), "a0": np.asarray(a0, np.uint8), "a1": np.asarray(a1, np.uint8), "meta": meta})
        publish({"items": self.items}, self.path)
        return len(self.items) - 1

    def active(self):
        return list(range(max(0, len(self.items) - self.n_active), len(self.items)))

    def stack(self, ids):
        return [np.stack([self.items[j][k] for j in ids]) for k in ("x0", "x2", "a0", "a1")]


class Lives:
    def __init__(self, run, n):
        self.path, self.n = Path(run) / "lives.jsonl", n
        self.lid, self.start, self.paid = np.zeros(n, int), np.zeros(n, int), np.zeros(n)
        self.began, self.spans, self.practiced, self.engaged = {(i, 0): "restart" for i in range(n)}, {}, np.zeros(n, bool), np.zeros(n, bool)

    def end(self, i, t, why):
        jsonl(self.path, {"body": int(i), "start": int(self.start[i]), "end": int(t), "why": why, "paid": round(float(self.paid[i]), 4), "began": self.began.get((int(i), int(self.lid[i])), "restart"),
                          "engaged": bool(self.engaged[i]), "practiced": bool(self.practiced[i])})
        self.spans[(int(i), int(self.lid[i]))] = (int(self.start[i]), int(t), bool(self.engaged[i]), bool(self.practiced[i]))
        self.lid[i] += 1
        self.start[i], self.paid[i], self.practiced[i], self.engaged[i] = t, 0.0, False, False
        self.began[(int(i), int(self.lid[i]))] = why


class Mind:
    def __init__(self, a, n, dev, targets, run, rng):
        self.a, self.n, self.dev, self.T, self.run, self.rng = a, n, dev, targets, Path(run), rng
        self.m = World().to(dev).eval()
        self.version, self.lib, self.graph, self.zt = -1, None, None, None
        self.zl_rows = None
        self.tgt, self.state, self.t_state = np.full(n, -1), np.zeros(n, int), np.zeros(n, int)
        self.plan, self.pos, self.left, self.pmode = np.zeros((n, L, 1 + NB), np.uint8), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
        self.paid = [set() for _ in range(n)]
        self.reps, self.last, self.pmove = np.zeros(n, int), np.zeros(n, int), np.full(n, -1)
        self.rated, self.gate = [], None
        self.z = self.hid = None
        self.acc = self.fresh()
        self.trace, self.dec_log = None, [[] for _ in range(n)]

    @staticmethod
    def fresh():
        return {"engaged": 0, "reached": 0, "paid": 0, "practice_chunks": 0, "search_chunks": 0, "gave_up": 0, "search_ms": 0.0, "decisions": 0, "d_before": [], "d_after": []}

    def load(self, path):
        m, s = world_from(path, self.dev)
        self.m = m.eval()
        self.version = int(s.get("updates", 0))
        return self.version

    @torch.no_grad()
    def encode(self, x0, x2, a0, a1):
        with torch.autocast("cuda", torch.bfloat16):
            z, h = self.m.encode(torch.as_tensor(x0, device=self.dev), torch.as_tensor(x2, device=self.dev), torch.as_tensor(a0, device=self.dev), torch.as_tensor(a1, device=self.dev))
        return z.float(), h

    @torch.no_grad()
    def calibrate(self, ring, n=8192):
        k = len(self.ids)
        self.th_hit, self.th_eng, self.th_stay = np.full(k, self.a.hit), np.full(k, self.a.engage), np.full(k, self.a.stay)
        if ring is None or not k or ring.t - ring.lo() < 2000:
            return
        r = self.rng.integers(max(ring.lo() + 2, ring.t - 36000), ring.t, n * 2)
        b = self.rng.integers(ring.n, size=n * 2)
        ok = ring.lit[r % ring.c, b] & ring.same(r - 2, r, b)
        r, b = r[ok][:n], b[ok][:n]
        k0, k2, k1 = ring.state_rows(r, b)
        rows = [ring.x[k0, b], ring.x[k2, b], ring.a[k0, b], ring.a[k1, b]]
        zs = torch.cat([self.encode(*[v[s:s + 1024] for v in rows])[0] for s in range(0, len(r), 1024)])
        with torch.autocast("cuda", torch.bfloat16):
            d = torch.stack([self.m.dist(zs, self.zt[j][None].expand_as(zs)).float() for j in range(k)]).cpu().numpy()
        q = lambda p: np.quantile(d, p, axis=1)
        self.th_hit = np.clip(q(self.a.q_hit), self.a.hit, None)
        self.th_eng = np.maximum(q(self.a.q_engage), self.th_hit * 2) if self.a.go else q(self.a.q_engage)
        self.th_stay = np.maximum(q(self.a.q_stay), self.th_hit)

    @torch.no_grad()
    def refresh(self, memory=None, ring=None):
        ids = self.T.active() if self.T.items else []
        cal = None
        if ring is None and self.a.frozen and (Path(self.a.ckpt) / "calib.json").exists():
            cal = json.load(open(Path(self.a.ckpt) / "calib.json"))
            ids = [j for j in cal["ids"] if j < len(self.T.items)]
        self.zt = self.encode(*self.T.stack(ids))[0] if ids else None
        self.ids = ids
        if cal is not None and cal["ids"] == ids:
            self.th_hit, self.th_eng, self.th_stay = (np.array(cal[k]) for k in ("th_hit", "th_eng", "th_stay"))
            self.gate = (np.array(cal["gate_w"]), float(cal["gate_bar"])) if cal.get("gate_w") is not None and self.a.gate else None
        else:
            self.calibrate(ring)
            self.fit_gate(ring)
        if ring is not None and ids:
            publish({"cfg": self.m.cfg, "net": self.m.state_dict(), "updates": self.version}, self.run / "world_play.pt")
            json.dump({"ids": ids, "th_hit": self.th_hit.tolist(), "th_eng": self.th_eng.tolist(), "th_stay": self.th_stay.tolist(), "world_v": self.version,
                       "gate_w": self.gate[0].tolist() if self.gate else None, "gate_bar": self.gate[1] if self.gate else None}, open(self.run / "calib.json", "w"))
        if memory is not None:
            self.lib = Library(memory["lib"], wins=memory.get("wins")).to(self.dev)
            self.reps[:] = 0
            self.zl_rows = memory["land"]
        if self.lib is not None and len(self.lib):
            with torch.autocast("cuda", torch.bfloat16):
                self.lib.ce = self.m.chunks(self.lib.t)
            self.allow = [self.lib.allow(combo_masks(self.T.items[j]["meta"].get("buttons"), BUTTONS[:NB])) for j in ids]
        if self.zl_rows is not None and len(self.zl_rows[0]) and self.a.go:
            zl = torch.cat([self.encode(*[v[s:s + 1024] for v in self.zl_rows])[0] for s in range(0, len(self.zl_rows[0]), 1024)])
            self.graph = Graph(self.m, zl, edge=self.a.edge)
            self.graph.plan(self.zt if self.zt is not None else zl[:0])

    @torch.no_grad()
    def fit_gate(self, ring):
        rated = self.rated_src.rated if getattr(self, "rated_src", None) is not None else self.rated
        if not self.a.gate or ring is None or len(rated) < 500:
            return
        r, b, v = (np.array(u) for u in zip(*rated))
        ok = (r >= ring.lo() + 2) & (r < ring.t) & ring.lit[r % ring.c, b]
        r, b, v = r[ok], b[ok], v[ok]
        if len(r) < 500:
            return
        k0, k2, k1 = ring.state_rows(r, b)
        rows = [ring.x[k0, b], ring.x[k2, b], ring.a[k0, b], ring.a[k1, b]]
        z = torch.cat([self.encode(*[u[s:s + 1024] for u in rows])[0] for s in range(0, len(r), 1024)]).cpu().numpy().astype(np.float64)
        w = ridge_fit(z, v)
        self.gate = (w, float(np.quantile(z @ w[:-1] + w[-1], 1.0 - self.a.gate_share)))

    def gated(self, bodies):
        if self.gate is None:
            return np.full(len(bodies), not self.a.gate)
        return ridge_above(self.z[torch.as_tensor(bodies, device=self.dev)].float().cpu().numpy(), *self.gate)

    def tindex(self, tg):
        return np.array([self.ids.index(g) if g in self.ids else -1 for g in tg])

    def assign(self, i):
        self.reps[i], self.pmove[i] = 0, -1
        ids = self.ids if self.zt is not None else []
        self.tgt[i] = int(ids[int(self.rng.integers(len(ids)))]) if ids and self.rng.random() < self.a.p_target else -1
        self.state[i], self.left[i] = 0, 0

    @torch.no_grad()
    def cost(self, bodies):
        j = self.tindex(self.tgt[bodies])
        ok = j >= 0
        out = np.full(len(bodies), np.inf)
        if not ok.any():
            return out, j
        z = self.z[torch.as_tensor(bodies[ok], device=self.dev)]
        out[ok] = self.m.dist(z, self.zt[torch.as_tensor(j[ok], device=self.dev)]).float().cpu().numpy()
        return out, j

    @torch.no_grad()
    def step(self, *args):
        with torch.autocast("cuda", torch.bfloat16):
            return self._step(*args)

    def _step(self, t, lit, first_life, ring_row, body_reward):
        a, n = self.a, self.n
        for i in np.flatnonzero(first_life):
            self.paid[i] = set()
            self.assign(i)
        if self.zt is None or self.lib is None or not len(self.lib):
            return {}
        if not a.go:
            return self.practise(t, lit)
        live = lit & (self.tgt >= 0)
        if not live.any():
            return {}
        if t % 10 == 0:
            free = np.flatnonzero(live & (self.state == 0))
            if len(free):
                c, jf = self.cost(free)
                for i, ci, j in zip(free, c, jf):
                    if j >= 0 and ci <= self.th_eng[j]:
                        self.state[i], self.t_state[i], self.left[i] = 1, t, 0
                        self.acc["engaged"] += 1
        busy = np.flatnonzero(live & (self.state > 0))
        out = {}
        if not len(busy):
            return out
        jj = self.tindex(self.tgt[busy])
        bt = torch.as_tensor(busy, device=self.dev)
        zt = self.zt[torch.as_tensor(np.maximum(jj, 0), device=self.dev)]
        dnow = self.m.dist(self.z[bt], zt).float().cpu().numpy()
        for k, i in enumerate(busy):
            if jj[k] < 0:
                self.state[i] = 0
                continue
            if self.state[i] == 1 and dnow[k] <= self.th_hit[jj[k]]:
                self.acc["reached"] += 1
                if self.tgt[i] not in self.paid[i]:
                    self.paid[i].add(int(self.tgt[i]))
                    body_reward(i, ring_row, a.reach_pay, int(self.tgt[i]), float(dnow[k]))
                    self.acc["paid"] += 1
                self.state[i], self.t_state[i], self.left[i] = 2, t, 0
            elif self.state[i] == 1 and t - self.t_state[i] >= a.go_max:
                self.state[i], self.tgt[i] = 0, -1
                self.acc["gave_up"] += 1
            elif self.state[i] == 2 and t - self.t_state[i] >= a.practice_ticks:
                self.assign(i)
        need = [k for k, i in enumerate(busy) if self.state[i] > 0 and self.left[i] <= 0]
        if need:
            t0 = time.time()
            b = busy[need]
            bt = torch.as_tensor(b, device=self.dev)
            z, h = self.z[bt], self.hid[bt]
            jn = jj[need]
            ztn = self.zt[torch.as_tensor(jn, device=self.dev)]
            if self.graph is not None and self.graph.ctg is not None and self.graph.ctg.shape[1] == len(self.ids):
                wz, _, use = self.graph.waypoint(z, self.zt, jn, lo=a.lo)
            else:
                wz = ztn
            q = search(self.m, z, h, self.lib, wz).float()
            prac_rows = np.array([self.state[i] == 2 and dnow[need[k]] <= 2 * self.th_hit[jn[k]] for k, i in enumerate(b)])
            stay = torch.as_tensor(self.th_stay[jn[prac_rows]], device=self.dev, dtype=torch.float32)[:, None] if prac_rows.any() else None
            allowed = (search(self.m, z[prac_rows], h[prac_rows], self.lib, ztn[prac_rows]).float() <= stay).cpu().numpy() if prac_rows.any() else None
            noise = torch.as_tensor(self.rng.random(q.shape) * a.tie, device=self.dev, dtype=q.dtype)
            best = (q + noise).argmin(1).cpu().numpy()
            qn, top5 = q.cpu().numpy(), torch.topk(-q, 5, dim=1).values.neg().cpu().numpy()
            pi = 0
            for k, i in enumerate(b):
                c, prac = int(best[k]), False
                if prac_rows[k]:
                    cp = self.lib.even(self.rng, allowed[pi])
                    pi += 1
                    if cp >= 0:
                        c, prac = cp, True
                self.plan[i], self.pos[i] = self.lib.pads[c], 0
                if prac:
                    self.left[i], self.pmode[i] = L, 2
                    self.acc["practice_chunks"] += 1
                else:
                    early = (self.lib.pads[c][:a.commit, 1:4] > 0).any()
                    self.left[i], self.pmode[i] = (a.hold if early else a.commit), 1
                    self.acc["search_chunks"] += 1
                    self.acc["d_before"].append(float(dnow[need[k]]))
                    self.acc["d_after"].append(float(qn[k, c]))
                self.dec_log[i] = (self.dec_log[i] + [{"tick": int(t), "mode": int(self.pmode[i]), "chunk": int(c), "key": int(self.lib.keys[c]), "score": round(float(qn[k, c]), 2),
                                                       "top5": [round(float(v), 2) for v in top5[k]], "d_target": round(float(dnow[need[k]]), 2)}])[-12:]
            self.acc["decisions"] += len(b)
            self.acc["search_ms"] += (time.time() - t0) * 1000
        for i in busy:
            if self.state[i] > 0 and self.left[i] > 0:
                out[int(i)] = (self.plan[i][self.pos[i]].copy(), int(self.pmode[i]), False)
                self.pos[i] += 1
                self.left[i] -= 1
        return out

    def practise(self, t, lit):
        a = self.a
        if t % 10 == 0:
            free = np.flatnonzero(lit & (self.state == 0))
            free = free[self.gated(free)] if len(free) else free
            if len(free):
                z = self.z[torch.as_tensor(free, device=self.dev)]
                d = torch.stack([self.m.dist(z, self.zt[j][None].expand_as(z)).float() for j in range(len(self.ids))], 1).cpu().numpy()
                ratio = d / np.maximum(self.th_eng, 1e-6)[None]
                pick = ratio.argmin(1)
                for k, i in enumerate(free):
                    if ratio[k, pick[k]] <= 1.0:
                        self.tgt[i], self.state[i], self.t_state[i], self.left[i] = self.ids[pick[k]], 2, t, 0
                        self.acc["engaged"] += 1
        out = {}
        for i in np.flatnonzero(self.state == 2):
            if not lit[i] or t - self.t_state[i] >= a.practice_ticks or self.tgt[i] not in self.ids:
                self.state[i], self.tgt[i], self.left[i], self.reps[i], self.pmove[i] = 0, -1, 0, 0, -1
                continue
            if self.left[i] <= 0:
                if self.reps[i] > 0:
                    c, self.reps[i] = self.last[i], self.reps[i] - 1
                else:
                    ok = self.allow[self.ids.index(self.tgt[i])]
                    if a.practice_commit and self.pmove[i] >= 0:
                        same = ok & ((self.lib.keys % 2 == 0) == bool(self.pmove[i]))
                        ok = same if same.any() else ok
                    c, self.reps[i] = self.lib.even(self.rng, ok), a.practice_repeat - 1
                    if self.pmove[i] < 0:
                        self.pmove[i] = int(self.lib.keys[c] % 2 == 0)
                self.last[i] = c
                self.plan[i], self.pos[i], self.left[i], self.pmode[i] = self.lib.pads[c], 0, L, 2
                self.acc["practice_chunks"] += 1
                self.acc["decisions"] += 1
                self.dec_log[i] = (self.dec_log[i] + [{"tick": int(t), "mode": 2, "chunk": int(c), "key": int(self.lib.keys[c]), "target": int(self.tgt[i])}])[-12:]
            out[int(i)] = (self.plan[i][self.pos[i]].copy(), 2, bool(self.plan[i][0, 0] != NEUTRAL) or not a.practice_stick)
            self.pos[i] += 1
            self.left[i] -= 1
        return out

    def report(self):
        acc, self.acc = self.acc, self.fresh()
        db, da = acc.pop("d_before"), acc.pop("d_after")
        return acc | {"search_ms": round(acc["search_ms"], 1), "d_before_med": round(float(np.median(db)), 2) if db else None, "d_pred_after_med": round(float(np.median(da)), 2) if da else None,
                      "targets": len(self.ids) if self.zt is not None else 0, "th_hit": [round(float(v), 1) for v in getattr(self, "th_hit", [])], "th_eng": [round(float(v), 1) for v in getattr(self, "th_eng", [])], "lib": len(self.lib) if self.lib is not None else 0, "landmarks": len(self.graph.zl) if self.graph is not None else 0, "edge": round(self.graph.edge, 1) if self.graph is not None else None,
                      "world_v": self.version, "state": {"free": int((self.state == 0).sum()), "go": int((self.state == 1).sum()), "practice": int((self.state == 2).sum())}}


@torch.no_grad()
def memory_from_ring(ring, mind, rng, lib_size, land_n, wins_rows, dev):
    lo, t = ring.lo() + 4, ring.t - L - 2
    if t - lo < 200:
        return None
    r = rng.integers(lo, t, 40000)
    b = rng.integers(ring.n, size=40000)
    fresh = ~ring.h[(r + 1) % ring.c, b]
    ok = fresh & ring.same(r - 2, r + L, b) & ring.lit[r % ring.c, b]
    r, b = r[ok], b[ok]
    if len(r) < 500:
        return None
    wins = [ring.chunk(np.array([w[0] - L]), np.array([w[1]]))[0] for w in wins_rows if ring.lo() + 2 <= w[0] - L and w[0] < ring.t]
    lib = build_library(lambda k: ring.chunk(np.array([r[k]]), np.array([b[k]]))[0], np.arange(len(r)), rng, size=lib_size, wins=wins)
    k = rng.choice(len(r), min(len(r), 8 * land_n), replace=False)
    lr, lb = r[k], b[k]
    k0, k2, k1 = ring.state_rows(lr, lb)
    rows = [ring.x[k0, lb], ring.x[k2, lb], ring.a[k0, lb], ring.a[k1, lb]]
    z = torch.cat([mind.encode(*[v[s:s + 1024] for v in rows])[0] for s in range(0, len(lr), 1024)])
    pick = [int(rng.integers(len(z)))]
    dmin = 1.0 - z @ z[pick[0]]
    for _ in range(land_n - 1):
        j = int(dmin.argmax())
        pick.append(j)
        dmin = torch.minimum(dmin, 1.0 - z @ z[j])
    pick = np.array(pick)
    return {"lib": lib.pads, "wins": lib.wins, "land": [v[pick] for v in rows]}


class Terra:
    def __init__(self, a, run, ring, lives, targets, s2, brief, held):
        self.a, self.run, self.ring, self.lives, self.T, self.s2, self.brief, self.held = a, Path(run), ring, lives, targets, s2, brief, held
        (self.run / "rubrics").mkdir(parents=True, exist_ok=True)
        (self.run / "targets").mkdir(parents=True, exist_ok=True)
        (self.run / "judge_sheets").mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng([a.seed, 7])
        self.ring_jpg, self.zring, self.lid, self.prac = {}, {}, {}, {}
        self.cur, self.born, self.queue, self.pending, self.notes, self.asks = np.full(lives.n, -1), np.zeros(lives.n, int), [], [], {}, {}
        self.tbar = TerraBar(a.relabel_bar, 64)
        self.tbar_t = TerraBar(a.target_bar, 64, need=8)
        self.wins = []
        self.rated = []
        self.t_next = time.time() + a.judge_every
        self.stats = {"rounds": 0, "asked": 0, "answered": 0, "relabelled": 0, "relabel_new": 0.0, "targets": 0, "zoom_asked": 0, "zoomed": 0, "zoom_new": 0.0}

    def book(self, h):
        if h in self.notes:
            return self.notes[h]
        p = self.run / "rubrics" / f"stars{h}.json"
        if p.exists():
            self.notes[h] = json.load(open(p))["stars"]
            return self.notes[h]
        f = self.asks.get(h)
        if f is None:
            self.asks[h] = self.s2.ask(game_rubric_prompt(self.brief, h, fine=True), [], schema=GAME_RUBRIC, key=f"rubric{h}")
        elif f.done():
            ans = f.result() or {}
            del self.asks[h]
            if ans.get("stars"):
                json.dump(ans, open(p, "w"), indent=1)
                self.notes[h] = ans["stars"]
                return self.notes[h]
        return None

    def tick(self, t, frames, dark, practicing):
        if t % 3 == 0:
            self.zring[t] = [cv2.imencode(".jpg", np.ascontiguousarray(cv2.resize(f, (256, 192), interpolation=cv2.INTER_AREA)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1] if p else None
                             for f, p in zip(frames, practicing)]
        if t % 10:
            return
        self.ring_jpg[t] = [cv2.imencode(".jpg", np.ascontiguousarray(cv2.resize(f, (256, 192), interpolation=cv2.INTER_AREA)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1] for f in frames]
        self.lid[t], self.prac[t] = self.lives.lid.copy(), np.asarray(practicing, bool).copy()
        for i in np.flatnonzero(self.lives.lid != self.cur):
            if self.cur[i] >= 0:
                self.queue.append((int(i), int(self.cur[i]), int(self.born[i]), int(t - 10)))
            self.cur[i], self.born[i] = self.lives.lid[i], t
        old = t - 10 * self.a.judge_keep
        for d in (self.ring_jpg, self.lid, self.prac):
            for k in [k for k in d if k < old]:
                d.pop(k)
        for k in [k for k in self.zring if k < old]:
            self.zring.pop(k)

    def frame(self, t, i, life):
        j = self.ring_jpg.get(t)
        if j is None or (t in self.lid and self.lid[t][i] != life):
            return np.zeros((192, 256, 3), np.uint8)
        return cv2.imdecode(j[i], cv2.IMREAD_COLOR)[..., ::-1]

    def step(self, t, off):
        if self.pending and all(p["fut"].done() for p in self.pending):
            self.collect(off)
        if not self.pending and time.time() >= self.t_next:
            self.reviews(t, off)
            self.t_next = time.time() + self.a.judge_every

    def reviews(self, t, off):
        lo = min(self.ring_jpg) if self.ring_jpg else t
        self.queue = [q for q in self.queue if q[2] >= lo]
        cand = [q for q in self.queue if (q[3] - q[2]) // 10 + 1 >= 60]
        if not cand:
            return
        hot = [q for q in cand if self.lives.spans.get((q[0], q[1]), (0, 0, False, False))[2]]
        hot = [hot[j] for j in self.rng.permutation(len(hot))[:self.a.judge_review // 2]]
        rest = [q for q in cand if q not in hot]
        pick = hot + [rest[j] for j in self.rng.permutation(len(rest))[:self.a.judge_review - len(hot)]]
        for q in pick:
            self.queue.remove(q)
            i, life, born, end = q
            ks = [k for k in range(born, end + 1, 10) if k in self.ring_jpg]
            kk = [ks[s] for s in sorted(set(np.linspace(0, len(ks) - 1, min(self.a.judge_frames, len(ks))).round().astype(int).tolist()))]
            h = self.held(i)
            rub = self.book(h)
            if rub is None:
                continue
            imgs = life_sheets([self.frame(k, i, life) for k in kk], [f"#{n + 1}  t={(k - born) // 10}s" for n, k in enumerate(kk)])
            key = f"v{self.stats['rounds']:03d}_{len(self.pending):02d}_b{i}"
            if self.stats["rounds"] < 2:
                for s_, im in enumerate(imgs):
                    cv2.imwrite(str(self.run / "judge_sheets" / f"{key}_{s_}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            text = game_review_prompt(self.brief, h, len(kk), (end - born) // 10, rub, True) + TARGET_TEXT
            pr = sorted({k for k in range(born, end + 1, 10) if k in self.prac and self.prac[k][i]})
            self.pending.append({"key": key, "kind": "review", "body": i, "life": life, "born": born, "end": end, "ticks": kk, "row_off": off, "practice_ticks": pr,
                                 "fut": self.s2.ask(text, imgs, schema=REVIEW_T, key=key, scale=1)})
        self.stats["rounds"] += 1
        self.stats["asked"] += len(pick)

    def collect(self, off):
        ring, zooms = self.ring, []
        for p in self.pending:
            ans = p.pop("fut").result() or {}
            got = {int(f["n"]): float(f["progress"]) for f in ans.get("frames", []) if isinstance(f, dict) and "n" in f and "progress" in f}
            ks = [(k, got[n + 1]) for n, k in enumerate(p["ticks"]) if n + 1 in got]
            i = int(p["body"])
            row = {k: v for k, v in p.items() if k not in ("ticks", "practice_ticks")} | {"frames": len(p["ticks"]), "answered": len(got), "progress": [round(v, 1) for _, v in ks],
                                                                                          "tk": [int(k) for k, _ in ks]}
            if p["kind"] == "zoom":
                self.stats["zoomed"] += bool(got)
                if len(ks) >= 4 and p.get("bar") is not None:
                    res = relabel(ring, i, p["lo"], p["hi"], [k + p["row_off"] for k, _ in ks], [v for _, v in ks], p["bar"], remove=False)
                    row["relabel"] = res
                    self.wins += [(r_, i) for r_ in (res or {}).get("rows", [])]
                    self.stats["zoom_new"] += res["new"] if res else 0.0
                jsonl(self.run / "judge.jsonl", row)
                continue
            self.stats["answered"] += bool(got)
            tb = self.tbar_t.value()
            if len(ks) >= 3:
                vals = np.array([v for _, v in ks], float)
                self.rated = (self.rated + [(int(k + p["row_off"]), i, float(v)) for k, v in ks])[-self.a.gate_keep:]
                bar = self.tbar.value()
                self.tbar.add(vals)
                self.tbar_t.add(vals)
                span = self.lives.spans.get((i, int(p["life"])))
                if bar is not None and span is not None:
                    lo, hi = span[0] + p["row_off"], span[1] + p["row_off"] - 1
                    res = relabel(ring, i, lo, hi, [k + p["row_off"] for k, _ in ks], vals, bar)
                    row["relabel"] = res
                    if p["practice_ticks"]:
                        self.wins += [(r_, i) for r_ in (res or {}).get("rows", []) if ring.mode[r_ % ring.c, i] == 2 or ring.mode[(r_ - L) % ring.c, i] == 2]
                    if res:
                        self.stats["relabelled"] += 1
                        self.stats["relabel_new"] += res["new"]
                        if p["practice_ticks"]:
                            near = lambda k0: min(ks, key=lambda kv: abs(kv[0] - k0))[1]
                            zooms.append((p, max(bar, res["peak"]), near(p["practice_ticks"][0]), near(p["practice_ticks"][-1])))
                else:
                    row["relabel"] = {"skipped": "warm" if bar is None else "no_span"}
            n = int(ans.get("target", 0) or 0)
            if 1 <= n <= len(p["ticks"]) and (tb is None or got.get(n, -1.0) < tb):
                row["target_refused"] = {"frame": n, "rating": got.get(n), "bar": tb}
                self.stats["targets_refused"] = self.stats.get("targets_refused", 0) + 1
            elif 1 <= n <= len(p["ticks"]):
                k = int(p["ticks"][n - 1])
                r = k + p["row_off"]
                if ring.lo() + 2 <= r < ring.t and ring.lit[r % ring.c, i]:
                    k0, k2, k1 = ring.state_rows(np.array([r]), np.array([i]))
                    meta = {"key": p["key"], "body": i, "tick": k, "row": int(r), "frame": n, "rating": got.get(n), "practise": ans.get("practise", ""), "buttons": list(ans.get("buttons", []))[:4],
                            "place": next((f.get("place", "") for f in ans.get("frames", []) if isinstance(f, dict) and f.get("n") == n), "")}
                    tid = self.T.add(ring.x[k0[0], i], ring.x[k2[0], i], ring.a[k0[0], i], ring.a[k1[0], i], meta)
                    img = self.frame(k, i, int(p["life"]))
                    cv2.imwrite(str(self.run / "targets" / f"t{tid:04d}.jpg"), img[..., ::-1])
                    row["target"] = tid
                    self.stats["targets"] += 1
            jsonl(self.run / "judge.jsonl", row)
        self.pending = []
        for p, bar, r0, r1 in zooms[:self.a.judge_zoom]:
            i, pr = int(p["body"]), p["practice_ticks"]
            lo_k, hi_k = max(int(p["born"]), pr[0] - 30), min(int(p["end"]), pr[-1] + 30)
            ks = [k for k in range(lo_k - lo_k % 3, hi_k + 1, 3) if k in self.zring and self.zring[k][i] is not None][:96]
            if len(ks) < 8:
                continue
            rub = self.book(self.held(i))
            if rub is None:
                continue
            imgs = life_sheets([cv2.imdecode(self.zring[k][i], cv2.IMREAD_COLOR)[..., ::-1] for k in ks], [f"#{n + 1}  t={(k - p['born']) / 10:.1f}s" for n, k in enumerate(ks)])
            key = f"z{self.stats['rounds']:03d}_b{i}"
            text = game_zoom_prompt(self.brief, self.held(i), len(ks), (ks[-1] - ks[0]) / 10, rub, r0, r1)
            span = self.lives.spans.get((i, int(p["life"])))
            if span is None:
                continue
            self.pending.append({"key": key, "kind": "zoom", "body": i, "life": p["life"], "born": p["born"], "end": p["end"], "ticks": ks, "row_off": p["row_off"], "bar": bar,
                                 "lo": span[0] + p["row_off"], "hi": span[1] + p["row_off"] - 1, "fut": self.s2.ask(text, imgs, schema=REVIEW, key=key, scale=1)})
            self.stats["zoom_asked"] += 1


class Budget:
    def __init__(self, ring, u0, ratio, bs, warm):
        self.ring, self.u0, self.t0, self.ratio, self.bs, self.warm = ring, int(u0), ring.t, float(ratio), int(bs), int(warm)

    def ok(self, updates):
        return (updates - self.u0) * self.bs <= (self.ring.t - self.t0) * self.ring.n * self.ratio + self.warm * self.bs


def world_learner(cfg, arrays):
    a = argparse.Namespace(**cfg)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(8)
    dev = torch.device(a.world_device)
    torch.cuda.set_device(dev)
    run = Path(a.run)
    ring = Ring(a.cap, a.envs, arrays)
    m, s = world_from(a.world, dev)
    updates = int(s.get("updates", s.get("step", 0)))
    opt = torch.optim.AdamW(m.parameters(), a.world_lr, weight_decay=1e-4)
    if s.get("opt"):
        opt.load_state_dict(s["opt"])
    X, A = torch.from_numpy(ring.x), torch.from_numpy(ring.a)
    q = queue.Queue(4)
    rngs = [np.random.default_rng([a.seed, 11, k]) for k in range(3)]

    def work(k):
        while True:
            b = world_batch(ring, X, A, rngs[k], a.world_bs, dev) if ring.t > 400 else None
            if b is None:
                time.sleep(0.5)
                continue
            q.put(b)
    for k in range(3):
        threading.Thread(target=work, args=(k,), daemon=True).start()
    save = lambda path: publish({"cfg": m.cfg, "net": m.state_dict(), "updates": updates, "opt": opt.state_dict()}, path)
    save(run / "world_pub.pt")
    t0 = t_pub = t_log = t_keep = time.time()
    last = (updates, ring.t, t0)
    budget = Budget(ring, updates, a.world_ratio, a.world_bs, a.warm_updates)
    parent = torch.multiprocessing.parent_process()
    while not (run / "STOP_LEARN").exists() and (parent is None or parent.is_alive()):
        if not budget.ok(updates):
            time.sleep(0.05)
            continue
        try:
            x0, x2, a0, a1, ch, gdt, grp, rows, _ = q.get(timeout=5)
        except queue.Empty:
            continue
        with torch.autocast("cuda", torch.bfloat16):
            loss, st = world_loss(m, x0, x2, a0, a1, ch, gdt, grp, rows, nce_mode=a.nce)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
        opt.step()
        updates += 1
        now = time.time()
        if now - t_pub >= a.pub_every:
            save(run / "world_pub.pt")
            t_pub = now
        if now - t_log >= a.log_every:
            u, t, w = last
            jsonl(run / "learn.jsonl", {"phase": "world", "minutes": round((now - t0) / 60, 2), "updates": updates, "updates_per_s": round((updates - u) / (now - w), 2),
                                        "replayed_per_new_step": round((updates - u) * a.world_bs / max(1, (ring.t - t) * ring.n), 2), "loss": round(float(loss), 4),
                                        "g": round(float(g), 3)} | {k: round(v, 3) for k, v in st.items()})
            last, t_log = (updates, ring.t, now), now
        if a.keep_min and now - t_keep >= a.keep_min * 60:
            save(run / f"world_u{updates}.pt")
            t_keep = now
    save(run / "world.pt")


def hands_learner(cfg, arrays):
    a = argparse.Namespace(**cfg)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(8)
    dev = torch.device(a.hands_device)
    torch.cuda.set_device(dev)
    run = Path(a.run)
    ring = Ring(a.cap, a.envs, arrays)
    hd, th = Hands().to(dev), TwoHot().to(dev)
    updates = 0
    opt = torch.optim.Adam(hd.parameters(), a.hands_lr, eps=1e-5)
    if a.hands and Path(a.hands).exists():
        s = torch.load(a.hands, map_location=dev, weights_only=False)
        hd.load_state_dict(s["net"])
        updates = int(s.get("updates", 0))
        if s.get("opt"):
            opt.load_state_dict(s["opt"])
    X, A = torch.from_numpy(ring.x), torch.from_numpy(ring.a)
    tg_x, tg_n, t_tg = None, -1, 0.0
    rng = np.random.default_rng([a.seed, 13])
    save = lambda path: publish({"net": hd.state_dict(), "updates": updates, "opt": opt.state_dict()}, path)
    save(run / "hands_pub.pt")
    if not (run / "hands_init.pt").exists():
        save(run / "hands_init.pt")
    t0 = t_pub = t_log = t_keep = time.time()
    last = (updates, ring.t, t0)
    budget = Budget(ring, updates, a.hands_ratio, a.hands_bs, a.warm_updates)
    parent = torch.multiprocessing.parent_process()
    st = {}
    while not (run / "STOP_LEARN").exists() and (parent is None or parent.is_alive()):
        if not budget.ok(updates):
            time.sleep(0.05)
            continue
        if time.time() - t_tg > 60 and (run / "targets.pt").exists():
            items = torch.load(run / "targets.pt", map_location="cpu", weights_only=False)["items"]
            if len(items) != tg_n:
                tg_x, tg_n = torch.as_tensor(np.stack([it["x0"] for it in items]), device=dev), len(items)
            t_tg = time.time()
        hi = ring.t - max(MC_H, L) - 2
        if hi - ring.lo() < 2000:
            time.sleep(1.0)
            continue
        r = rng.integers(ring.lo() + 6, hi, a.hands_bs * 3)
        b = rng.integers(ring.n, size=a.hands_bs * 3)
        ok = ~ring.h[(r + 1) % ring.c, b] & ring.lit[r % ring.c, b] & ring.same(r - 4, r + 1, b)
        r, b = r[ok][:a.hands_bs], b[ok][:a.hands_bs]
        if len(r) < 64:
            time.sleep(0.2)
            continue
        ks = [np.where(ring.same(r - o, r, b), r - o, r) % ring.c for o in Hands.STACK]
        xs = [gather(X, k, b, dev) for k in ks]
        a0, a1 = gather(A, ks[0], b, dev), gather(A, np.where(ring.same(r - 1, r, b), r - 1, r) % ring.c, b, dev)
        nxt = (r + 1) % ring.c
        act = torch.as_tensor(ring.a[nxt, b], device=dev)
        G = torch.as_tensor(ring.G[r % ring.c, b], device=dev, dtype=torch.float32)
        tg = ring.tg[nxt, b].astype(np.int64)
        gm = torch.as_tensor((tg >= 0) & (tg < max(tg_n, 0)), device=dev)
        xg = tg_x[torch.as_tensor(np.clip(tg, 0, max(tg_n - 1, 0)), device=dev)] if tg_x is not None else torch.zeros_like(xs[0])
        prac = torch.as_tensor(ring.mode[nxt, b] == 2, device=dev)
        with torch.autocast("cuda", torch.bfloat16):
            lpi, lv, st = hands_loss(hd, th, xs, a0, a1, xg, gm, act, G, prac)
        loss = lpi + lv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(hd.parameters(), 100.0)
        opt.step()
        updates += 1
        now = time.time()
        if now - t_pub >= a.pub_every * 4:
            save(run / "hands_pub.pt")
            t_pub = now
        if now - t_log >= a.log_every:
            u, t, w = last
            jsonl(run / "learn.jsonl", {"phase": "hands", "minutes": round((now - t0) / 60, 2), "updates": updates, "updates_per_s": round((updates - u) / (now - w), 2),
                                        "replayed_per_new_step": round((updates - u) * a.hands_bs / max(1, (ring.t - t) * ring.n), 2), "pi": round(float(lpi), 4), "v_loss": round(float(lv), 4),
                                        "g": round(float(g), 3), "goal_rows": int(gm.sum()), "practice_rows": int(prac.sum())} | {k: round(v, 4) for k, v in st.items()})
            last, t_log = (updates, ring.t, now), now
        if a.keep_min and now - t_keep >= a.keep_min * 60:
            save(run / f"hands_u{updates}.pt")
            t_keep = now
    save(run / "hands.pt")


def save_memory(path, memory):
    tmp = Path(str(path) + ".tmp.npz")
    np.savez(tmp, lib=memory["lib"], wins=memory["wins"], l0=memory["land"][0], l2=memory["land"][1], a0=memory["land"][2], a1=memory["land"][3])
    os.replace(tmp, path)


def snapshot(run, name):
    import shutil
    d = Path(run) / name
    d.mkdir(parents=True, exist_ok=True)
    for src, dst in (("world_play.pt" if (Path(run) / "world_play.pt").exists() else "world_pub.pt", "world.pt"), ("hands_pub.pt", "hands.pt"), ("targets.pt", "targets.pt"), ("memory.npz", "memory.npz"), ("calib.json", "calib.json")):
        if (Path(run) / src).exists():
            shutil.copy(Path(run) / src, d / dst)
    return d


def from_old_replay(path, ring):
    from aim_fit import from_old
    old, off = from_old(path)
    for k in ("x", "a", "r", "G", "f", "dead", "h", "lit", "seg"):
        getattr(ring, k)[:] = getattr(old, k)
    ring.cnt[:], ring.mode[:], ring.tg[:] = 0.0, 0, -1
    ring.t = old.t
    del old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--hours", type=float, default=0.0, help="game body-hours (frozen reads)")
    ap.add_argument("--frozen", type=int, default=0)
    ap.add_argument("--rt", type=int, default=0)
    ap.add_argument("--ckpt", default="", help="frozen: a run directory (world.pt or world_pub.pt, targets.pt, memory.npz) or a squirrel learner.pt for a habit-only read")
    ap.add_argument("--habit", default="/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn/learner.pt")
    ap.add_argument("--world", default="", help="initial world model (aim_fit output)")
    ap.add_argument("--hands", default="", help="initial hands (optional)")
    ap.add_argument("--hands-act", type=int, default=0, help="frozen: the hands play every body (no habit, no search)")
    ap.add_argument("--replay", default="", help="run dir whose old-format learner_replay.npz seeds the ring")
    ap.add_argument("--cap", type=int, default=900_000)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--gpus", default="2")
    ap.add_argument("--world-device", default="cuda:0")
    ap.add_argument("--hands-device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stick", type=float, default=0.75)
    ap.add_argument("--size", default="S")
    ap.add_argument("--restart-every", type=float, default=6.0)
    ap.add_argument("--reader", default="/home/yezus/agent/runs/lab/L0-hud2/20261031-182235/fit/reader.pt")
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--archive", type=int, default=0)
    ap.add_argument("--log-every", type=float, default=60.0)
    ap.add_argument("--pub-every", type=float, default=30.0)
    ap.add_argument("--keep-min", type=float, default=30.0)
    ap.add_argument("--world-bs", type=int, default=512)
    ap.add_argument("--world-lr", type=float, default=1e-4)
    ap.add_argument("--nce", default="life", choices=("life", "batch", "off"))
    ap.add_argument("--hands-bs", type=int, default=512)
    ap.add_argument("--hands-lr", type=float, default=1e-4)
    ap.add_argument("--world-ratio", type=float, default=48.0, help="world-model anchors trained per new ring row, at most (after --warm-updates)")
    ap.add_argument("--hands-ratio", type=float, default=24.0, help="hands samples trained per new ring row, at most (after --warm-updates)")
    ap.add_argument("--warm-updates", type=int, default=3000, help="updates each learner may take on the starting ring before the ratio caps apply")
    ap.add_argument("--search", type=int, default=1)
    ap.add_argument("--p-target", type=float, default=0.75)
    ap.add_argument("--engage", type=float, default=300.0, help="ticks: a body pursues its target once the planned cost is at most this")
    ap.add_argument("--hit", type=float, default=10.0, help="ticks: the target is reached at this world-model distance")
    ap.add_argument("--stay", type=float, default=25.0, help="ticks: practice draws chunks predicted to end at most this far from the target (floor; calibrated per target)")
    ap.add_argument("--q-hit", type=float, default=0.003, help="a target is reached when the body is nearer it than this share of its own recent moments (at least --hit)")
    ap.add_argument("--q-engage", type=float, default=0.05, help="a body pursues its target once it is nearer than this share of its recent moments")
    ap.add_argument("--q-stay", type=float, default=0.01)
    ap.add_argument("--edge", type=float, default=50.0)
    ap.add_argument("--lo", type=float, default=10.0)
    ap.add_argument("--commit", type=int, default=4)
    ap.add_argument("--hold", type=int, default=8)
    ap.add_argument("--tie", type=float, default=0.5)
    ap.add_argument("--go-max", type=int, default=600)
    ap.add_argument("--practice-ticks", type=int, default=150)
    ap.add_argument("--practice", type=int, default=1)
    ap.add_argument("--practice-repeat", type=int, default=1, help="each drawn practice chunk is played this many times in a row")
    ap.add_argument("--practice-stick", type=int, default=1, help="0: practice never takes the stick (buttons only, on the habit's stick)")
    ap.add_argument("--practice-commit", type=int, default=0, help="1: a practice period keeps the stick mode of its first chunk (stand and try, or move and try)")
    ap.add_argument("--world-reload", type=int, default=1, help="0: the player keeps its starting world model, so a gate fitted at the start stays valid when no new ratings arrive")
    ap.add_argument("--gate", type=int, default=0, help="1: practise only where a linear readout of the world model's state on the thinker's frame ratings is in the top --gate-share of the thinker's rated frames")
    ap.add_argument("--gate-share", type=float, default=0.12)
    ap.add_argument("--gate-keep", type=int, default=16000, help="newest rated frames the readout is fitted on")
    ap.add_argument("--go", type=int, default=1, help="0: no search; a body practises the thinker's buttons wherever it is near one of the thinker's targets, keeping the habit's stick while moving")
    ap.add_argument("--lib", type=int, default=1024)
    ap.add_argument("--landmarks", type=int, default=1024)
    ap.add_argument("--memory-every", type=float, default=300.0)
    ap.add_argument("--reach-pay", type=float, default=1.0)
    ap.add_argument("--death-cost", type=float, default=0.25)
    ap.add_argument("--coin-pay", type=float, default=0.1)
    ap.add_argument("--star-pay", type=float, default=50.0)
    ap.add_argument("--relabel-bar", type=float, default=50.0)
    ap.add_argument("--target-bar", type=float, default=75.0, help="a named target is admitted only if Terra rated its frame at least this percentile of recent reviewed lives' peaks (its own scale), so targets sit on the frontier")
    ap.add_argument("--judge-every", type=float, default=120.0)
    ap.add_argument("--judge-review", type=int, default=12)
    ap.add_argument("--judge-frames", type=int, default=96)
    ap.add_argument("--judge-keep", type=int, default=900)
    ap.add_argument("--judge-zoom", type=int, default=2)
    ap.add_argument("--judge-effort", default="high")
    ap.add_argument("--judge-model", default="gpt-6.1-terra")
    ap.add_argument("--judge-cap", type=int, default=80)
    ap.add_argument("--judge-rubric-dir", default="/home/yezus/agent/runs/lab/L9-run/20261101-053858/front/rubrics")
    ap.add_argument("--targets-from", default="", help="a targets.pt to start the pool from")
    ap.add_argument("--rated-from", default="", help="a judge.jsonl whose rated frames start the gate (rows in the --replay ring's numbering)")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    rng = np.random.default_rng([a.seed, 3])
    n = a.envs
    from couch.agent.squirrel import load as habit_load
    habit_path = a.ckpt if (a.frozen and a.ckpt.endswith(".pt")) else a.habit
    habit = None if a.hands_act else habit_load(habit_path, n, dev, learn=False, replay=False)
    if habit is not None and a.stick is not None:
        habit.stick = float(a.stick)
    aim_dir = Path(a.ckpt) if (a.frozen and a.ckpt and not a.ckpt.endswith(".pt")) else run
    if a.targets_from and not (run / "targets.pt").exists():
        torch.save(torch.load(a.targets_from, map_location="cpu", weights_only=False), run / "targets.pt")
    targets = Targets(aim_dir / "targets.pt")
    mind = None
    if a.search and not (a.frozen and a.ckpt.endswith(".pt")) and not a.hands_act:
        mind = Mind(a, n, dev, targets, run, np.random.default_rng([a.seed, 5]))
        wsrc = next((p for p in ([aim_dir / "world_play.pt", aim_dir / "world.pt", aim_dir / "world_pub.pt"] if a.frozen else [Path(a.world)]) if p.exists()), None)
        if wsrc is None:
            raise SystemExit("no world model")
        mind.load(wsrc)
    hands = None
    if a.hands_act:
        hands = Hands().to(dev).eval()
        hsrc = next(p for p in [aim_dir / "hands.pt", aim_dir / "hands_pub.pt"] if p.exists())
        hands.load_state_dict(torch.load(hsrc, map_location=dev, weights_only=False)["net"])
    learn = not a.frozen
    ring = Ring(a.cap if learn else n * 4000, n)
    if learn and a.replay:
        from_old_replay(a.replay, ring)
    procs = []
    if learn:
        arrays = ring.share()
        ctx = torch.multiprocessing.get_context("spawn")
        cfg = vars(a)
        if not Path(a.world).exists():
            raise SystemExit("--world is required for a learning run")
        for fn in (world_learner, hands_learner):
            p = ctx.Process(target=fn, args=(cfg, arrays), daemon=True)
            p.start()
            procs.append(p)
    json.dump(vars(a) | {"ring_t0": ring.t}, open(run / "config.json", "w"), indent=1)
    memory = None
    if mind is not None:
        if a.frozen and (aim_dir / "memory.npz").exists():
            with np.load(aim_dir / "memory.npz") as z:
                memory = {"lib": z["lib"], "wins": z["wins"], "land": [z["l0"], z["l2"], z["a0"], z["a1"]]}
        elif learn and ring.t > 1000:
            memory = memory_from_ring(ring, mind, rng, a.lib, a.landmarks, [], dev)
            if memory is not None:
                save_memory(run / "memory.npz", memory)
        if learn and a.rated_from:
            mind.rated = [(int(k + r["row_off"]), int(r["body"]), float(v)) for r in map(json.loads, open(a.rated_from)) if r.get("kind") == "review"
                          for k, v in zip(r.get("tk", []), r.get("progress", []))][-a.gate_keep:]
        mind.refresh(memory, ring if learn else None)
    from couch.adapter.fleet import make
    gpus = tuple(int(g) for g in a.gpus.split(","))
    env = make(n, run / "sims", a.seed, shards=min(8, n), buttons=BUTTONS, gpus=gpus, restart_every=round(a.restart_every * 600))
    senses = Senses(n, dev, a.reader)
    from couch.agent.hud import Ledger
    counters = Ledger(n) if a.reader else None
    telem, frames_cap, archive = Telem(run), Frames(run) if a.frames else None, Archive(run) if a.archive else None
    lives = Lives(run, n)
    scal = Scalars(n, round(a.restart_every * 600)) if habit is not None and getattr(habit, "use_sc", False) else None
    wins_rows = []
    s2 = terra = None
    if learn and a.judge_every > 0:
        from couch.agent.s2 import S2
        from couch.configs import load as game_config
        brief = game_config("sm64")["brief"]
        s2 = S2(model=a.judge_model, effort=a.judge_effort, log=run / "s2.jsonl", max_weekly=a.judge_cap, base=BASE, instructions=DEV, timeout=900.0, workers=8)
        (run / "rubrics").mkdir(parents=True, exist_ok=True)
        for q in sorted(Path(a.judge_rubric_dir).glob("stars*.json")) if a.judge_rubric_dir else []:
            if not (run / "rubrics" / q.name).exists():
                (run / "rubrics" / q.name).write_text(q.read_text())
        terra = Terra(a, run, ring, lives, targets, s2, brief, counters.held if counters is not None else (lambda i: 0))
        terra.wins = wins_rows
        if mind is not None:
            terra.rated = list(mind.rated)
            mind.rated_src = terra
    t, t0_ring = 0, ring.t
    off = ring.t - t
    stop_t = (lambda tt, wall: (a.hours and tt * n / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60))
    prev_pad = np.tile(NOPAD, (n, 1))
    prev_h, prev_mode, prev_tg = np.zeros(n, bool), np.zeros(n, np.uint8), np.full(n, -1, np.int16)
    hist_x = None
    hist_a = np.tile(NOPAD, (2, n, 1))
    age = np.zeros(n, int)
    frames = env.step(pads(prev_pad, n))
    t_wall = t_log = t_mem = t_snap = time.time()
    if learn:
        import shutil
        shutil.copy(a.world, snapshot(run, "snap_m000") / "world.pt")
    w_mtime, last_reload = 0, 0.0
    acc = {"death": 0, "coin": 0, "star": 0, "written": 0, "late": 0, "press": np.zeros(NB), "ticks": 0, "stick": np.zeros(STICK), "held": 0, "reach_pay": 0.0, "death_pay": 0.0, "modes": np.zeros(3)}
    trace = {"events": []}

    def body_reward(i, row, v, tid, d):
        ok = ring.reward(row, int(i), float(v), counter=True) if learn else True
        lives.paid[i] += v
        acc["reach_pay"] += v
        wins_rows.append((row, int(i)))
        ev = {"kind": "reach", "tick": int(t), "body": int(i), "row": int(row), "target": tid, "d": round(d, 2), "pay": v, "written": bool(ok), "decisions": mind.dec_log[i][-6:] if mind else []}
        jsonl(run / "events.jsonl", ev)
        if len(trace["events"]) < 5:
            trace["events"].append(ev | {"target_meta": targets.items[tid]["meta"] if tid < len(targets.items) else None, "pads": [prev_pad[i].tolist()]})
            json.dump(trace, open(run / "trace.json", "w"), indent=1)

    try:
        while not stop_t(t, time.time() - t_wall):
            first = env.dones()
            tok, lives_seen, dark, events = senses(t, frames, first)
            tok_np = tok.cpu().numpy() if torch.is_tensor(tok) else np.asarray(tok)
            lit = ~np.asarray(dark, bool)
            new_life = np.asarray(first, bool).copy()
            for i in np.flatnonzero(first):
                lives.end(i, t, "restart")
            row = ring.add(tok_np, prev_pad, first, lit, prev_h, prev_mode, prev_tg)
            if hist_x is None:
                hist_x = np.repeat(tok_np[None], 5, 0)
            hist_x = np.concatenate([hist_x[1:], tok_np[None]], 0)
            hist_a = np.concatenate([hist_a[1:], prev_pad[None]], 0)
            cut = (ring.seg[row % ring.c] != ring.seg[(row - 1) % ring.c]) if row > ring.lo() else np.ones(n, bool)
            age = np.where(cut, 0, age + 1)
            restart = np.zeros(n, bool)
            for e in events:
                if e.get("gameover"):
                    restart[e["body"]] = True
                if e["kind"] == "death":
                    acc["death"] += 1
                    r_ = e["a"] + off
                    ok = ring.reward(r_, e["body"], -a.death_cost, death=True) if learn else True
                    acc["written" if ok else "late"] += 1
                    acc["death_pay"] -= a.death_cost
                    lives.end(e["body"], t, "death")
                    new_life[e["body"]] = True
                jsonl(run / "events.jsonl", {"kind": e["kind"], "tick": int(t)} | {k: (v.item() if isinstance(v, np.generic) else v) for k, v in e.items()})
            if counters is not None and senses.read is not None:
                rd = senses.read
                for i, tick, kind, cnt in counters.step(t, rd["coins"], rd["stars"], rd["shown"][:, 1] & ~np.asarray(dark, bool), dark):
                    v = a.coin_pay * cnt if kind == "coin" else a.star_pay
                    ok = ring.reward(tick + off, int(i), float(v), counter=True) if learn else True
                    acc[kind] += cnt
                    acc["written" if ok else "late"] += 1
                    lives.paid[i] += v
                    if kind == "star":
                        jsonl(run / "events.jsonl", {"kind": "star", "tick": int(t), "body": int(i), "at": int(tick), "written": bool(ok)})
                        lives.end(int(i), t, "star")
                        new_life[int(i)] = True
                        wins_rows.append((tick + off, int(i)))
            if habit is not None:
                sensed = habit.read_health(tok) if scal is not None and bool(habit.health_ok) else None
                sc = scal.step(t, first, dark, sensed, lives_seen, counters, None) if scal is not None else None
                habit.observe(tok, np.zeros(n, np.float32), first, sc=sc, sensed=sensed)
                hp = habit.act()
                held = habit.held.copy()
            else:
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    sx, sa0, sa1 = serve_inputs(hist_x, hist_a, age, Hands.STACK)
                    xs = [torch.as_tensor(v, device=dev) for v in sx]
                    f_ = hands.feat(xs, torch.as_tensor(sa0, device=dev), torch.as_tensor(sa1, device=dev))
                    lg = hands.logits(f_, torch.zeros(n, 256, device=dev), torch.zeros(n, device=dev))
                    hp = sample(lg).cpu().numpy()
                held = rng.random(n) < a.stick
                hp[held] = prev_pad[held]
            mode = np.zeros(n, np.uint8)
            tgs = np.full(n, -1, np.int16)
            if mind is not None:
                now = time.time()
                src = aim_dir / "world_pub.pt"
                if learn and a.world_reload and src.exists() and now - last_reload >= 120:
                    mt = src.stat().st_mtime_ns
                    if mt != w_mtime:
                        mind.load(src)
                        w_mtime = mt
                        if now - t_mem >= a.memory_every or memory is None:
                            memory = memory_from_ring(ring, mind, rng, a.lib, a.landmarks, wins_rows[-64:], dev) or memory
                            if memory is not None:
                                save_memory(run / "memory.npz", memory)
                            t_mem = now
                        mind.refresh(memory, ring)
                    last_reload = now
                (wx0, wx2), wa0, wa1 = serve_inputs(hist_x, hist_a, age, (0, 2))
                mind.z, mind.hid = mind.encode(wx0, wx2, wa0, wa1)
                plans = mind.step(t, lit, new_life, row, body_reward)
                hp, held, mode = merge_plans(hp, held, mode, {i: p for i, p in plans.items() if a.practice or p[1] != 2})
                tgs = np.where(mind.state > 0, mind.tgt, -1).astype(np.int16)
                lives.engaged |= mind.state > 0
                lives.practiced |= mind.state == 2
            if habit is not None:
                habit.prev, habit.held = hp.copy(), held.copy()
            if terra is not None:
                terra.tick(t, frames, dark, mode == 2)
                terra.step(t, off)
            if archive is not None:
                archive.add(t, frames, hp, lives_seen, first)
            if restart.any():
                env.restart(restart)
                for i in np.flatnonzero(restart):
                    jsonl(run / "events.jsonl", {"kind": "reset", "env": int(i), "tick": int(t), "why": "game over (own sense)"})
            frames = env.step(pads(hp, n))
            telem.add(t, env.telem())
            if frames_cap is not None:
                frames_cap.add(t, frames)
            prev_pad, prev_h, prev_mode, prev_tg = hp.copy(), held.copy(), mode, tgs
            acc["press"] += hp[:, 1:].sum(0)
            acc["held"] += int(held.sum())
            acc["stick"] += np.bincount(hp[:, 0], minlength=STICK)
            acc["modes"] += np.bincount(mode, minlength=3)
            acc["ticks"] += n
            t += 1
            for p in procs:
                if not p.is_alive():
                    raise RuntimeError(f"a learner process exited with code {p.exitcode}")
            if time.time() - t_log >= a.log_every:
                now = time.time()
                p = acc["stick"] / max(acc["stick"].sum(), 1)
                rowl = {"tick": t, "minutes": round((now - t_wall) / 60, 3), "body_hours": round(t * n / 36000, 4), "env_steps_per_s": round(acc["ticks"] / (now - t_log), 1),
                        "death": acc["death"], "coin": acc["coin"], "star": acc["star"], "written": acc["written"], "late": acc["late"], "held": round(acc["held"] / max(acc["ticks"], 1), 4),
                        "press": dict(zip(BUTTONS[:NB], (acc["press"] / max(acc["ticks"], 1)).round(4).tolist())), "stick_entropy": round(float(-(p[p > 0] * np.log(p[p > 0])).sum()), 3),
                        "modes": (acc["modes"] / max(acc["ticks"], 1)).round(4).tolist(), "reach_pay": round(acc["reach_pay"], 3), "death_pay": round(acc["death_pay"], 3),
                        "lives": np.asarray(lives_seen).tolist()}
                if mind is not None:
                    rowl["aim"] = mind.report()
                if terra is not None:
                    rowl["terra"] = dict(terra.stats) | {"s2": s2.stats(), "targets": len(targets.items), "bar": terra.tbar.value()}
                jsonl(run / "log.jsonl", rowl)
                print(json.dumps(rowl), flush=True)
                t_log = now
                acc = {k: (np.zeros_like(v) if isinstance(v, np.ndarray) else 0 if isinstance(v, int) else 0.0) for k, v in acc.items()}
            if learn and a.keep_min and time.time() - t_snap >= a.keep_min * 60:
                t_snap = time.time()
                snapshot(run, f"snap_m{round((t_snap - t_wall) / 60):03d}")
            if (run / "STOP").exists():
                break
    finally:
        if procs:
            (run / "STOP_LEARN").touch()
        telem.flush()
        if frames_cap is not None:
            frames_cap.close()
        if archive is not None:
            archive.close()
        if s2 is not None:
            s2.close()
        env.close()
        for p in procs:
            p.join(900)
    if learn:
        ring.save(run / "learner_replay.npz")
    json.dump({"ticks": t, "body_hours": round(t * n / 36000, 4), "ring_t": ring.t, "off": off}, open(run / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
