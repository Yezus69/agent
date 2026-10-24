import collections
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.motor import Chunks
from couch.agent.player import ANSWER, Ledger, arrival, program
from couch.agent.verify import word

FLOOR, CEIL, RUN, RUN_WHITE, SETTLE, WINDOW = 24.0, 250.0, 5, 4, 5, 30
SPAWN, MENU, SCENE, STEADY, CALM, STILL, HOLD, PUSH = 0.99, 0.95, 0.9, 0.995, 0.95, 0.97, 30, 0.935
EVERY, SEEN, OUTS, MARGIN = 10, 300, 256, 0.05
PLAYER, PROPOSER, CHAIN = 0, 1, 2
ID, CLS, EX, EY, EW, EH, EVX, EVY, EAGE, ECONF, EVIS = range(11)
AVATAR, TOP, BAND, SIDE, WIDE, AW, AH, BASE = 1, 0.2, 0.45, 0.25, 1.0, 12.0, 24.0, 0.25
REL = {"top": "on_top", "side": "touching", "near": "near"}
ON = {v: k for k, v in REL.items()}



def compiled(steps, cycles, buttons, factors, d=None):
    pads, reps = program(steps or [], list(buttons), list(factors), d=d), min(8, max(1, int(cycles or 1)))
    if reps > 1 and len(pads):
        gap = np.array([[pads[-1, 0]] + [0] * (len(factors) - 1)], np.int64)
        pads = np.concatenate([np.concatenate([pads, gap], 0)] * reps, 0)[:300]
    return (pads if len(pads) else None), reps


def load(path, buttons, factors):
    c = json.loads(Path(path).read_text())
    out = []
    for w in c["waypoints"]:
        pads, reps = compiled(w.get("program"), w.get("cycles"), buttons, factors)
        arms = list(dict.fromkeys([w["phrase"]] + [v for v in w.get("variants") or [] if v]))[:4]
        out.append({"id": str(w["id"]), "arms": arms, "expect": w.get("expect", ""), "milestone": bool(w.get("milestone")), "pads": pads, "program": w.get("program") or None, "cycles": reps, "timeout": int(10 * min(60.0, max(20.0, float(w.get("timeout_s") or 45)))),
                    "entity": int(w["entity"]) if w.get("entity") is not None and int(w["entity"]) > AVATAR else None, "on": w.get("on") if w.get("on") in REL else "near", "until": 1,
                    "strike": list(w.get("strike") or next((p["buttons"] for p in reversed(w.get("program") or []) if p.get("buttons")), []))})
        out[-1]["relation"] = REL[out[-1]["on"]]
    p = c.get("practice") or {}
    if p.get("entity") is not None:
        e, on = int(p["entity"]), ON.get(p.get("relation") or "on_top", "near")
        j = next((k for k, w in enumerate(out) if w["entity"] == e and w["on"] == on), None)
        at = next((k for k, w in enumerate(out) if w["id"] == p.get("at")), j - 1 if j else None)
        if at is not None:
            out[at] |= {"entity": e, "on": on, "relation": REL[on], "until": max(1, int(p.get("until") or 1)), "expect": str(p.get("expect") or out[at]["expect"])}
    pads = program(c.get("restart") or [], list(buttons), list(factors))
    return c.get("objective", ""), out, pads if len(pads) else None


def gap(a, b):
    return float(np.hypot(max(0.0, abs(a[0] - b[0]) - (a[2] + b[2]) / 2), max(0.0, abs(a[1] - b[1]) - (a[3] + b[3]) / 2)))


def aim(b, on):
    return (float(b[0]), float(b[1] - b[3] / 2 + TOP * b[3])) if on == "top" else (float(b[0]), float(b[1] + b[3] / 2))


def contact(a, feet, ground, b, on):
    if on == "top":
        d = float(np.hypot(feet[0] - aim(b, on)[0], feet[1] - aim(b, on)[1])) if feet is not None else np.inf
        return feet is not None and ground and abs(feet[0] - b[0]) <= b[2] / 2 and b[1] - b[3] / 2 <= feet[1] <= b[1] - b[3] / 2 + BAND * b[3], d
    y = feet[1] if feet is not None else a[1] + a[3] / 2
    d = gap(a, b) + max(0.0, float(abs(y - b[1] - b[3] / 2) - BASE * b[3]))
    return d <= (SIDE if on == "side" else WIDE) * min(b[2], b[3]) + 2, d


def pick(e, eid):
    m = (e[:, ID] == eid) & (e[:, EVIS] > 0.5) & (e[:, EW] > 0) & (e[:, EH] > 0)
    return e[np.flatnonzero(m)[np.argmax(e[m, ECONF])], EX:EH + 1] if m.any() else None


def avatar(e, f):
    a = None if e is None else pick(e, AVATAR)
    feet = f[:2] if f is not None and f[2] > 0.5 else None if a is None else np.array([a[0], a[1] + a[3] / 2])
    if a is None and feet is not None:
        a = np.array([feet[0], feet[1] - AH / 2, AW, AH])
    return a, feet, f is not None and f[3] > 0.5


def curve(done, cut):
    t, d = np.r_[done, cut].astype(float), np.r_[np.ones(len(done), bool), np.zeros(len(cut), bool)]
    u, dj = np.unique(t[d], return_counts=True)
    return u, np.cumprod(1 - dj / (t[None, :] >= u[:, None]).sum(1)), float(t.max()) if len(t) else 0.0


def remaining(u, s, tmax, a):
    if not len(u) or u[-1] <= a:
        return np.inf
    j = int(np.searchsorted(u, a, "right"))
    sa = s[j - 1] if j else 1.0
    if sa <= 0:
        return np.inf
    return float((np.r_[sa, s[j:]] * np.diff(np.r_[a, u[j:], tmax])).sum() / sa)


def clock(r, c, T):
    k, t = r["kind"], int(r["tick"])
    if k == "enter":
        if c.get("left") is not None:
            T["back"].append(t - c["left"])
        if c.get("inside") and c.get("wp") is not None:
            T["cut"].setdefault(c["wp"], []).append(t - c["since"])
        c.update(inside=True, born=t, since=t, wp=None, left=None)
    elif not c.get("inside"):
        return
    elif k == "draw" and r["wp"] != c["wp"]:
        c["wp"] = r["wp"]
        T["reach"].setdefault(r["wp"], []).append(t - c["born"])
    elif k in ("advance", "timeout_advance"):
        T["done" if k == "advance" else "cut"].setdefault(r["wp"], []).append(t - c["since"])
        c.update(since=t, wp=None)
    elif k == "leave":
        if c["wp"] is not None:
            T["cut"].setdefault(c["wp"], []).append(t - c["since"])
        c.update(inside=False, left=t, wp=None)


def timings(paths):
    T = {"back": [], "reach": {}, "done": {}, "cut": {}}
    for path in paths:
        cs, last = collections.defaultdict(dict), None
        for line in open(path):
            r = json.loads(line)
            if last is not None and r["tick"] < last:
                cs = collections.defaultdict(dict)
            last = r["tick"]
            if r.get("env", -1) >= 0:
                clock(r, cs[r["env"]], T)
        for c in cs.values():
            if c.get("inside") and c.get("wp") is not None:
                T["cut"].setdefault(c["wp"], []).append(last - c["since"])
    return T


def reached(info, phrases, ph, t0, t1):
    j = phrases.index(ph)
    ft, ok, skip = ((x.get(ph) if isinstance(x, dict) else x[j] if isinstance(x, (list, tuple)) else x) for x in ((info or {}).get(k) for k in ("first_tick", "reached", "abstain")))
    if skip:
        return None
    if not ok:
        return 0.0
    return None if ft is None or int(ft) < 0 else float(t0 <= int(ft) <= t1)


def moments(t0, t1, switches, claims, k=16, near=20):
    out = sorted({t0, t1} | {int(t) for t in switches if t0 < t < t1})
    out = [out[j] for j in np.linspace(0, len(out) - 1, k).round().astype(int)] if len(out) > k else out
    for t in [t + d for t in claims for d in (-near, near)]:
        if len(out) < k and t0 < t < t1 and t not in out:
            out = sorted(out + [t])
    while len(out) < k and max(np.diff(out), default=0) >= 2:
        j = int(np.argmax(np.diff(out)))
        out.insert(j + 1, (out[j] + out[j + 1]) // 2)
    return out


def practice(st, waiting):
    row = {"practice_rounds": st["rounds"], "practice_waiting": waiting, "practice_alarms": st["alarms"]}
    for a in ("L", "P"):
        if a in st:
            row |= {f"practice_{a}_{k}": st[a][k] for k in ("decisions", "ended", "released", "abandoned")} | {f"practice_{a}_updates": st["updates"][a], f"practice_{a}_beta": round(st["beta"][a], 4)}
            row |= {f"practice_{a}_{k}": st[a]["last"][k] for k in ("kl", "ent", "ent0", "ppo") if k in st[a].get("last", {})}
    return row


def cosine(a, b):
    return F.normalize(a.float().flatten(1), dim=1) @ F.normalize(b.float().flatten(1), dim=1).T


def luma(j):
    return float(cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8).mean())


ARRIVE = 30


class ChainPointer:
    def __init__(self, chain_path, n, proposer, hw, words=None, spawn_ref=None, seed=0, log=None, arms=None, mode="student", student=None, player=None, buttons=(), factors=()):
        self.n, self.proposer, self.hw, self.words, self.mode, self.net, self.player = n, proposer, hw, words, mode, student, player
        self.names, self.factors, self.seed, self.policy, self.verifier = list(buttons), list(factors), seed, None, None
        self.seg, self.life, self.born, self.lives, self.psaved = [None] * n, [[] for _ in range(n)], np.zeros(n, int), {}, 0
        self.instant = player is None
        self.run = Path(log) if log is not None else None
        self.objective, self.wps, self.exit_pads = load(chain_path, buttons, factors) if chain_path else ("", [], None)
        self.path, self.mtime = (Path(chain_path), os.stat(chain_path).st_mtime_ns) if chain_path else (None, None)
        self.armfile = Path(arms) if arms is not None else self.run / "chain_arms.json" if self.run is not None else None
        self.reffile = Path(spawn_ref) if spawn_ref is not None else self.run / "spawn.npz" if self.run is not None else None
        if player is None:
            self.fut, self.asked, self.lat = [None] * n, np.full(n, -10 ** 9), 60
            self.last = [collections.deque(maxlen=3) for _ in range(n)]
            self.ledger = Ledger(self.run / "ledger.json") if self.run is not None else None
        self.tok3 = self.foot3 = self.frames = self.arrive = None
        self.confirm, self.luna, self.shots, self.past = {}, None, {}, collections.deque(maxlen=11)
        self.emits, self.vec, self.limit, self.pool = [], {}, n, ThreadPoolExecutor(8)
        self.k, self.v, self.start, self.inside, self.entered = np.full(n, -1), np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool), np.zeros(n, bool)
        self.reach, self.busy, self.decided, self.sent, self.trying = [collections.deque(maxlen=3) for _ in range(n)], np.zeros(n, int), np.full(n, -10 ** 9), [None] * n, [None] * n
        self.lost = [None] * n
        self.owner = np.full(n, PLAYER if player is not None else PROPOSER)
        self.lum, self.dark, self.white, self.settle, self.win = np.full(n, 128.0), np.zeros(n, int), np.zeros(n, bool), np.zeros(n, int), np.zeros(n, int)
        self.pre, self.cand, self.post, self.at, self.still = [None] * n, [None] * n, [None] * n, np.full(n, -10 ** 9), np.zeros(n, int)
        self.calm, self.calmed, self.anchor, self.fstill = np.zeros(n, bool), np.zeros(n, bool), np.zeros((n, 2)), np.zeros(n, int)
        self.ema, self.ended, self.exiting, self.faded = np.zeros(n), [], np.full(n, -10 ** 9), np.full(n, -10 ** 9)
        self.refs, self.cands, self.outs, self.nout, self.seen = [], [], [], 0, [collections.deque(maxlen=SEEN) for _ in range(n)]
        self.orng = np.random.default_rng(seed + 11)
        self.rng, self.chunks = np.random.default_rng(seed), Chunks(1, factors or [25], seed + 7)
        self.draws, self.tick, self.dirty = 0, 0, False
        self.arms = {}
        self.counts = collections.Counter()
        self.tries, self.hold, self.exits = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
        self.times, self.clk, self.curves, self.timed = {"back": [], "reach": {}, "done": {}, "cut": {}}, [{} for _ in range(n)], {}, False
        self.over, self.ostart, self.coached = [None] * n, np.zeros(n, int), [None] * n
        self.restore()

    def __getattr__(self, k):
        p = self.__dict__.get("player")
        if p is None or k.startswith("__"):
            raise AttributeError(k)
        return getattr(p, k)

    def __setattr__(self, k, v):
        if k in ("options", "concrete_intents", "trigger") and self.__dict__.get("player") is not None:
            setattr(self.player, k, v)
        object.__setattr__(self, k, v)

    @property
    def answers(self):
        return (self.player.answers if self.player is not None else []) + self.proposer.answers + self.emits

    def cap(self, k):
        self.limit = self.n if not k else int(k)

    def offer(self, jpgs):
        self.lum = np.array(list(self.pool.map(luma, jpgs)))
        if self.player is not None:
            self.player.offer(jpgs)

    def drop(self, i):
        if self.inside[i]:
            self.leave(i, "reset")
        self.dark[i], self.settle[i], self.win[i], self.white[i], self.at[i], self.still[i], self.calm[i] = 0, 0, 0, False, -10 ** 9, 0, False
        self.pre[i] = self.cand[i] = self.post[i] = None
        self.proposer.drop(i)
        if self.player is not None:
            self.player.drop(i)

    def report(self, i, what):
        if self.player is not None and self.owner[i] == PLAYER:
            self.player.report(i, what)

    def same(self, a, b):
        if not a or not b:
            return False
        x, y = Ledger.words(a), Ledger.words(b)
        return len(x & y) / max(1, len(x | y)) >= 0.6

    def attempt(self, phrase, kind, secs=0.0, env=0):
        if self.player is not None:
            self.player.attempt(phrase, kind, secs, env)
        elif self.ledger is not None:
            self.ledger.event(phrase, kind, secs)
        if kind == "tries":
            self.trying[env] = phrase
        if kind in ("reached", "verified") and self.inside[env] and self.over[env] is None and 0 <= self.k[env] < len(self.wps):
            j = next((j for j in range(self.k[env], len(self.wps)) if any(self.same(phrase, p) for p in self.wps[j]["arms"])), None)
            if j is not None:
                self.note("claim", env, source="grounder" if self.owner[env] == CHAIN else "player", wp=self.wps[j]["id"], phrase=phrase)
                while self.k[env] <= j:
                    self.advance(env, "reached", self.k[env] == j)

    def cur(self, i):
        if self.over[i] is not None:
            return self.over[i]
        return self.wps[self.k[i]] if self.inside[i] and 0 <= self.k[i] < len(self.wps) else None

    def phrase(self, i):
        return self.over[i]["arms"][0] if self.over[i] is not None else self.wps[self.k[i]]["arms"][self.v[i]]

    def coach(self, bodies):
        for i in range(self.n):
            e = bodies.get(str(i))
            key = None if e is None else json.dumps(e, sort_keys=True)
            if key == self.coached[i]:
                continue
            if self.over[i] is not None:
                self.uncoach(i, "thinker" if e is None else "replaced")
            self.coached[i] = None
            g = None if e is None else e.get("goal")
            if g is None:
                continue
            if isinstance(g, str) and self.index(g) < len(self.wps) and self.inside[i] and self.k[i] >= 0:
                self.note("coach", i, goal=g, note=str(e.get("note") or "")[:200])
                self.jump(i, self.index(g))
            elif isinstance(g, dict) and str(g.get("phrase") or "").strip():
                ent = int(g["entity"]) if isinstance(g.get("entity"), int) and g["entity"] > AVATAR else None
                on = (g.get("on") if g.get("on") in REL else "near") if ent is not None else "near"
                self.over[i] = {"id": f"coach_{i}_{self.tick}", "arms": [str(g["phrase"]).strip()], "expect": str(g.get("expect") or ""), "milestone": False, "pads": None, "cycles": 1, "timeout": 10 ** 9,
                                "entity": ent, "on": on, "relation": REL[on], "until": 1, "strike": []}
                self.ostart[i], self.sent[i] = self.tick, None
                self.confirm.pop(i, None)
                self.reach[i].clear()
                self.note("coach", i, goal=g, id=self.over[i]["id"], note=str(e.get("note") or "")[:200], inside=bool(self.inside[i]))
            else:
                self.note("coach_skip", i, goal=g, why="outside" if isinstance(g, str) and self.index(g) < len(self.wps) else "bad")
                continue
            self.coached[i] = key
            self.dirty = True

    def jump(self, i, j):
        if 0 <= self.k[i] < j:
            return self.goto(i, j)
        if j < self.k[i]:
            self.end(i)
            self.k[i], self.start[i], self.sent[i] = j, self.tick, None
            self.reach[i].clear()
            self.confirm.pop(i, None)
            self.draw(i)
            self.begin(i)
            self.dirty = True

    def uncoach(self, i, why):
        o, self.over[i] = self.over[i], None
        self.confirm.pop(i, None)
        self.start[i], self.sent[i] = self.tick, None
        self.reach[i].clear()
        self.note("uncoach", i, goal=o["id"], why=why, secs=(self.tick - self.ostart[i]) / 10)
        self.dirty = True

    def waypoint(self, i):
        w = self.cur(i)
        if w is None:
            return None
        R = self.ret(w["id"])
        return {"id": w["id"], "k": int(self.k[i]), "phrase": self.phrase(i), "pads": w["pads"], "program": w.get("program"), "cycles": w["cycles"], "expect": w["expect"], "milestone": w["milestone"], "ret": None if R is None else R / 10, "entity": w["entity"], "on": w["on"],
                "relation": w["relation"], "until": w["until"], "strike": w["strike"]}

    def prime(self, paths):
        if not self.timed and paths:
            self.times, self.timed = timings(paths), True
            self.note("timings", -1, files=list(map(str, paths)), back=len(self.times["back"]), reach={k: len(v) for k, v in self.times["reach"].items()}, done={k: len(v) for k, v in self.times["done"].items()}, cut={k: len(v) for k, v in self.times["cut"].items()})

    def ret(self, wid):
        back, reach = self.times["back"], self.times["reach"].get(wid, [])
        return float(np.median(back) + np.median(reach)) if len(back) >= 5 and len(reach) >= 5 else None

    def age(self, i):
        return self.tick - self.clk[i]["since"] if self.clk[i].get("inside") else None

    def expect(self, wid, a):
        done, cut = self.times["done"].get(wid, []), self.times["cut"].get(wid, [])
        if self.curves.get(wid, (None,))[0] != (len(done), len(cut)):
            self.curves[wid] = ((len(done), len(cut)), curve(done, cut))
        return remaining(*self.curves[wid][1], a)

    def stale(self, i):
        if not (self.exits[i] and self.inside[i] and self.over[i] is None and self.owner[i] == CHAIN and self.busy[i] <= self.tick and i not in self.confirm and self.tries[i] == 0 and self.tick >= self.hold[i] and 0 <= self.k[i] < len(self.wps)):
            return None
        wid, a = self.wps[self.k[i]]["id"], self.age(i)
        R = self.ret(wid)
        if R is None or a is None or a < R:
            return None
        M = self.expect(wid, a)
        return (wid, a, R, M) if M > R else None

    def restart(self, out):
        if self.exit_pads is None:
            if self.exits.any() and not self.counts["restart_inert"]:
                self.note("restart_inert", -1)
            return
        for i in np.flatnonzero(self.exits & self.inside & (self.tries > 0) & (self.tick - self.exiting > 150) & (self.busy <= self.tick)):
            foot = [round(float(x), 2) for x in self.foot3[i, -1]] if self.foot3 is not None else None
            if self.tries[i] > 3:
                self.note("restart_failed", i, foot=foot)
                self.note("holdoff", i, until=int(self.tick + 600))
                self.tries[i], self.hold[i] = 0, self.tick + 600
                continue
            self.note("retry", i, n=int(self.tries[i]), foot=foot)
            self.program(out, i, self.exit_pads, "exits")
            self.exiting[i], self.tries[i] = self.tick, self.tries[i] + 1
        for i in range(self.n):
            got = self.stale(i)
            if got is not None:
                wid, a, R, M = got
                self.note("restart", i, wp=wid, age=int(a), R=round(R, 1), M=None if M == np.inf else round(M, 1))
                self.program(out, i, self.exit_pads, "exits")
                self.exiting[i], self.tries[i] = self.tick, 1

    def in_course(self, i):
        return bool(self.inside[i])

    def spawn_view(self, tok):
        if not self.refs:
            return 0.0
        return float(cosine(torch.as_tensor(tok)[None], torch.stack(self.refs).to(torch.as_tensor(tok).device)).max())

    def note(self, kind, i, **kw):
        self.counts[kind] += 1
        if self.run is not None:
            with open(self.run / "chain.jsonl", "a") as fh:
                fh.write(json.dumps({"kind": kind, "tick": int(self.tick), "env": int(i)} | kw) + "\n")
        if 0 <= i < self.n:
            clock({"kind": kind, "tick": self.tick} | kw, self.clk[i], self.times)

    def arm(self, wid):
        w = next(w for w in self.wps if w["id"] == wid)
        return self.arms.setdefault(wid, {"arms": list(w["arms"]), "a": [1.0] * len(w["arms"]), "b": [1.0] * len(w["arms"])})

    def draw(self, i):
        if not 0 <= self.k[i] < len(self.wps):
            return
        wid = self.wps[self.k[i]]["id"]
        a = self.arm(wid)
        s = np.random.default_rng((self.seed, self.draws)).beta(a["a"], a["b"], (4096, len(a["a"])))
        p = np.bincount(s.argmax(1), minlength=len(a["a"])) / len(s)
        self.v[i], self.draws = int(self.rng.choice(len(p), p=p)), self.draws + 1
        self.note("draw", i, wp=wid, variant=int(self.v[i]), p=[float(x) for x in p])

    def score(self, i, ok):
        if 0 <= self.k[i] < len(self.wps):
            a = self.arm(self.wps[self.k[i]]["id"])
            a["a" if ok else "b"][self.v[i]] += 1.0
            self.dirty = True

    def reset(self, i, why):
        self.k[i], self.start[i], self.sent[i] = 0, self.tick, None
        self.reach[i].clear()
        self.draw(i)
        self.note("reset", i, why=why)
        self.dirty = True

    def advance(self, i, why, credit=True):
        w = self.waypoint(i)
        if w is None:
            return
        if credit:
            self.score(i, True)
        secs = (self.tick - self.start[i]) / 10
        if self.player is None and self.ledger is not None:
            self.ledger.event(w["phrase"], "chain_reached", secs)
        self.end(i, why)
        self.k[i], self.start[i], self.sent[i] = self.k[i] + 1, self.tick, None
        self.reach[i].clear()
        self.note("advance", i, why=why, wp=w["id"], variant=int(self.v[i]), secs=secs, depth=int(self.k[i]))
        self.draw(i)
        self.begin(i)
        self.dirty = True

    def enter(self, i, c):
        if self.over[i] is not None:
            self.uncoach(i, "entered")
        if self.inside[i]:
            self.end(i)
            self.judge(i)
        self.inside[i], self.entered[i] = True, True
        self.seen[i].clear()
        self.note("enter", i, cos=round(c, 5))
        self.save_refs()
        self.ended.append((i, "enter", self.tick))
        self.reset(i, "entry")
        self.life[i], self.born[i] = [], self.tick
        self.begin(i)

    def leave(self, i, why, **kw):
        if self.over[i] is not None:
            self.uncoach(i, "left")
        self.score(i, False)
        self.end(i)
        self.judge(i, why == "fade")
        self.inside[i], self.k[i], self.tries[i] = False, -1, 0
        self.seen[i].clear()
        self.note("leave", i, why=why, **kw)
        self.ended.append((i, why, self.tick))
        self.dirty = True

    def reload(self):
        try:
            m = os.stat(self.path).st_mtime_ns
            if m == self.mtime:
                return
            self.mtime = m
            objective, wps, pads = load(self.path, self.names, self.factors)
            bodies = json.loads(self.path.read_text()).get("bodies") or {}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            self.note("reload_failed", -1, error=str(e)[:200])
            return
        old, ids = self.wps, [w["id"] for w in wps]
        for w in wps:
            a = self.arms.get(w["id"])
            if a is not None and a["arms"] != w["arms"]:
                had = {p: (x, y) for p, x, y in zip(a["arms"], a["a"], a["b"])}
                self.arms[w["id"]] = {"arms": list(w["arms"]), "a": [had.get(p, (1.0, 1.0))[0] for p in w["arms"]], "b": [had.get(p, (1.0, 1.0))[1] for p in w["arms"]]}
        self.objective, self.wps, self.exit_pads = objective, wps, pads
        self.confirm = {i: (k if k < 0 else self.index(old[k]["id"]), due) for i, (k, due) in self.confirm.items() if k < 0 or (k < len(old) and old[k]["id"] in ids)}
        for i in np.flatnonzero(self.inside & (self.k >= 0)):
            wid, ph = (old[self.k[i]]["id"], old[self.k[i]]["arms"][self.v[i]]) if self.k[i] < len(old) else (None, None)
            k = self.index(wid) if wid in ids else len(wps) if wid is None else 1 + max([self.index(w["id"]) for w in old[:self.k[i]] if w["id"] in ids], default=-1)
            if self.seg[i] is not None:
                self.policy.close(self.seg[i]["sid"], None, self.tick)
                self.seg[i] = None
                self.counts["reload_void"] += 1
            self.k[i], self.sent[i] = k, None
            self.reach[i].clear()
            if wid in ids and ph in wps[k]["arms"]:
                self.v[i] = wps[k]["arms"].index(ph)
            else:
                self.start[i] = self.tick
                self.draw(i)
            self.begin(i)
        self.note("reload", -1, objective=objective, ids=ids, old=[w["id"] for w in old])
        self.dirty = True
        self.coach(bodies if isinstance(bodies, dict) else {})

    def index(self, wid):
        return next((k for k, w in enumerate(self.wps) if w["id"] == wid), len(self.wps) + 1)

    def where(self, mid):
        i, _, _, wid = mid.split(":", 3)
        return int(i), self.index(wid), wid

    def live(self, i, k, wid):
        o = self.over[i]
        return o["id"] == wid if o is not None else bool(self.inside[i]) and self.k[i] <= k < len(self.wps) and self.wps[k]["entity"] is None

    def begin(self, i):
        if self.policy is None or not self.inside[i] or not 0 <= self.k[i] < len(self.wps):
            return
        w = self.wps[self.k[i]]
        self.seg[i] = {"sid": self.policy.open(i, self.tick, w["id"]), "wp": w["id"], "phrase": w["arms"][self.v[i]], "t0": int(self.tick)}

    def end(self, i, why=""):
        if self.seg[i] is not None:
            self.life[i].append(self.seg[i] | {"t1": int(self.tick), "why": why})
            self.seg[i] = None

    def judge(self, i, ask=True):
        segs, self.life[i] = self.life[i], []
        if not segs:
            return
        if ask and hasattr(self.verifier, "life"):
            phrases = list(dict.fromkeys(s["phrase"] for s in segs))
            ticks = moments(int(self.born[i]), int(self.tick), [s["t1"] for s, q in zip(segs, segs[1:]) if s["wp"] != q["wp"]], [s["t1"] for s in segs if s["why"] in ("done", "reached")])
            cid = self.verifier.life(i, ticks, phrases)
            self.lives[cid] = (phrases, segs)
            self.note("life", i, cid=str(cid), born=int(self.born[i]), segs=[[s["wp"], s["t0"], s["t1"]] for s in segs])
            return
        for s in segs:
            self.policy.close(s["sid"], None, s["t1"])
        self.counts["life_void"] += 1

    def verdicts(self, rows):
        rest = []
        for row in rows:
            cid, i, kind, verdict, info = row
            if kind != "life" or cid not in self.lives:
                rest.append(row)
                continue
            phrases, segs = self.lives.pop(cid)
            got = []
            for s in segs:
                r = None if verdict == "abstain" else reached(info, phrases, s["phrase"], s["t0"], s["t1"])
                self.policy.close(s["sid"], r, s["t1"])
                got.append(r)
            self.counts["life_" + verdict] += 1
            self.counts["seg_reward"] += sum(r == 1.0 for r in got)
            self.note("life_verdict", i, cid=str(cid), verdict=verdict, rewards=got, first=info.get("first_tick") if isinstance(info, dict) else None)
        return rest

    def detect(self):
        tok = self.tok3[:, -1]
        steady = torch.nn.functional.cosine_similarity(tok.float().flatten(1), self.tok3[:, -2].float().flatten(1), dim=1).cpu().numpy()
        self.still, self.ema = np.where(steady >= STILL, self.still + 1, 0), self.ema + (steady - self.ema) / HOLD
        if self.foot3 is not None:
            f = self.foot3[:, -1, :2].float().cpu().numpy()
            moved = np.abs(f - self.anchor).max(1) >= 6
            self.anchor[moved], self.fstill = f[moved], np.where(moved, 0, self.fstill + 1)
        refs = torch.stack(self.refs).to(tok.device) if self.refs else None
        for i in range(self.n):
            l = self.lum[i]
            if l < FLOOR or l > CEIL:
                if self.dark[i] == 0:
                    self.faded[i] = self.tick
                    if self.win[i]:
                        self.event(i, self.tok3[i, -2].clone() if self.cand[i] is None else self.cand[i])
                    self.pre[i], self.white[i], self.calmed[i] = self.tok3[i, 0].clone(), False, self.calm[i]
                self.dark[i] += 1
                self.white[i] |= l > CEIL
                self.win[i] = self.settle[i] = 0
                continue
            if self.dark[i]:
                if self.dark[i] >= (RUN_WHITE if self.white[i] else RUN):
                    self.settle[i], self.win[i], self.cand[i] = SETTLE, WINDOW, None
                self.dark[i] = 0
                continue
            if self.settle[i]:
                self.settle[i] -= 1
                self.calm[i] = self.settle[i] == 0
                continue
            self.calm[i] &= steady[i] >= CALM
            if not self.win[i]:
                if self.tick % EVERY == 0:
                    self.view(i, tok[i])
                continue
            self.win[i] -= 1
            if self.cand[i] is None and steady[i] >= STEADY:
                self.cand[i] = tok[i].clone()
            c = float(cosine(tok[i:i + 1], refs).max()) if refs is not None else 0.0
            if c >= SPAWN:
                self.win[i] = 0
                self.post[i], self.at[i] = tok[i].clone(), self.tick
                self.enter(i, c)
            elif not self.win[i]:
                self.event(i, tok[i].clone() if self.cand[i] is None else self.cand[i])

    def event(self, i, post):
        moved = float(cosine(self.pre[i][None], post[None])) < SCENE
        menu = self.calmed[i] and self.post[i] is not None and self.tick - self.at[i] <= 600 and float(cosine(self.pre[i][None], self.post[i][None])) >= MENU
        self.post[i], self.at[i] = post, self.tick
        if menu and moved:
            self.spawned(post)
            self.enter(i, 0.0)
        elif moved and self.inside[i]:
            if self.tick - self.exiting[i] <= 150:
                return self.leave(i, "exit")
            c = self.nearest(i, post)
            if c is not None and c[0] > c[1] + MARGIN:
                return self.note("leave_cancelled", i, cin=round(c[0], 4), cout=round(c[1], 4))
            self.leave(i, "fade", **({} if c is None else {"cin": round(c[0], 4), "cout": round(c[1], 4)}))

    def view(self, i, tok):
        if self.inside[i]:
            self.seen[i].append(tok.cpu())
            return
        self.nout += 1
        j = len(self.outs) if len(self.outs) < OUTS else int(self.orng.integers(self.nout))
        if j < len(self.outs):
            self.outs[j] = tok.cpu()
        elif j < OUTS:
            self.outs.append(tok.cpu())

    def nearest(self, i, post):
        if not self.seen[i] or not self.outs:
            return None
        x = post.cpu()[None]
        return float(cosine(x, torch.stack(list(self.seen[i]))).max()), float(cosine(x, torch.stack(self.outs)).max())

    def spawned(self, tok):
        for c in self.cands:
            if float(cosine(c[0][None], tok[None])) >= SPAWN:
                c[1] += 1
                if c[1] == 2:
                    self.refs.append(c[0].cpu())
                    self.note("spawn_ref", -1, refs=len(self.refs))
                    self.save_refs()
                return
        self.cands.append([tok, 1])

    def mux(self):
        if self.player is None:
            new = np.where((self.inside & (len(self.wps) > 0)) | np.array([o is not None for o in self.over]), CHAIN, PROPOSER)
        else:
            want = [i for i in range(self.n) if not self.entered[i] or self.inside[i]]
            gets = set(sorted(want, key=lambda i: (not self.inside[i], -int(self.k[i]), self.owner[i] != PLAYER, i))[:self.limit])
            spare = CHAIN if self.net is not None and self.wps else PROPOSER
            new = np.array([PLAYER if i in gets else spare if self.inside[i] else PROPOSER for i in range(self.n)])
        for i in np.flatnonzero(new != self.owner):
            if self.owner[i] == PLAYER:
                self.player.drop(i)
            if new[i] == PLAYER:
                self.player.asked[i] = -10 ** 9
            if new[i] == PROPOSER:
                self.proposer.drop(i)
            self.sent[i], self.busy[i] = None, 0
            if self.player is not None:
                self.note("switch", i, frm=int(self.owner[i]), to=int(new[i]))
        self.owner = new

    def queue(self, i):
        if self.owner[i] != CHAIN or self.cur(i) is None:
            return []
        if self.over[i] is not None:
            return [self.phrase(i)]
        return [self.wps[self.k[i]]["arms"][self.v[i]]] + [w["arms"][0] for w in self.wps[self.k[i] + 1:self.k[i] + 3]]

    def hop(self, i, q):
        f0 = self.foot3[i, -1, :2]
        dx, dy = float(q[0] - f0[0]), float(q[1] - f0[1])
        g, r = int(round(np.sqrt(self.factors[0]))), max(abs(dx), abs(dy), 1e-6)
        cell = (g // 2 + int(round(-dy / r * (g // 2)))) * g + (g // 2 + int(round(dx / r * (g // 2))))
        hold, double = int(self.rng.integers(3, 11)), bool(self.rng.random() < 0.1)
        pads = np.zeros((hold + 4 + (hold + 4 if double else 0), len(self.factors)), np.int64)
        pads[:, 0], pads[:hold, 1 + self.names.index("A")] = cell, 1
        if double:
            pads[hold + 4:2 * hold + 4, 1 + self.names.index("A")] = 1
        return pads

    def program(self, out, i, pads, kind):
        out[i] = ("program", pads, 1, self.queue(i))
        self.busy[i], self.asked[i] = self.tick + len(pads) + 2, self.tick
        self.counts[kind] += 1

    def __call__(self, tick, ready):
        self.tick, out = tick, [None] * self.n
        if self.path is not None and tick % 600 == 0:
            self.reload()
        if self.tok3 is not None:
            self.detect()
        self.mux()
        if self.player is not None:
            self.player.tok3, self.player.foot3 = self.tok3, self.foot3
            got = self.player(tick, ready, self.owner == PLAYER)
            for i in np.flatnonzero(self.owner == PLAYER):
                out[i] = got[i]
        free = (self.owner == PROPOSER) & (self.busy <= tick)
        if free.any() and self.tok3 is not None:
            self.proposer.tok3 = self.tok3
            got = self.proposer(tick, ready, free)
            for i in np.flatnonzero(free):
                a = got[i]
                if a is not None:
                    out[i], self.asked[i] = a if self.instant or a[0] != "goal" else ("goal", a[1], a[2], a[3], None, True), tick
        for i in np.flatnonzero(((self.still >= HOLD) | ((self.fstill >= HOLD) & (self.ema >= PUSH) & (self.owner == PROPOSER))) & (self.owner != PLAYER) & (self.busy <= tick)):
            self.program(out, i, self.chunks.seq(1, int(self.rng.integers(20, 41)))[0], "release")
            self.still[i] = self.fstill[i] = 0
        mine = [i for i in np.flatnonzero((self.owner == CHAIN) & (self.busy <= tick)) if self.cur(i) is not None]
        for i in mine:
            if self.over[i] is None and tick - self.start[i] > self.wps[self.k[i]]["timeout"]:
                self.score(i, False)
                self.attempt(self.wps[self.k[i]]["arms"][self.v[i]], "chain_timeout", env=i)
                last = self.arrive is not None or self.k[i] == len(self.wps) - 1 or self.wps[self.k[i]]["pads"] is not None
                self.note("timeout" if last else "timeout_advance", i, wp=self.wps[self.k[i]]["id"], variant=int(self.v[i]), depth=int(self.k[i]) + (not last))
                self.end(i)
                self.k[i], self.start[i], self.sent[i] = self.k[i] + (not last), tick, None
                self.reach[i].clear()
                self.draw(i)
                self.begin(i)
        self.restart(out)
        mine = [i for i in mine if self.busy[i] <= tick]
        self.arrived()
        mine = [i for i in mine if self.busy[i] <= tick and self.cur(i) is not None]
        if self.mode == "qwen":
            for i in mine:
                w, ph = self.cur(i), self.phrase(i)
                if self.sent[i] != (w["id"], self.v[i]) or not self.same(self.trying[i], ph):
                    out[i], self.sent[i], self.asked[i] = ("goal", 0, 0, None, w["pads"], "lost", self.queue(i)), (w["id"], self.v[i]), tick
                    self.emits.append({"env": int(i), "t": int(tick), "wp": w["id"], "phrase": ph})
                    self.counts["sent"] += 1
        elif self.net is not None and self.tok3 is not None:
            self.student(out, [i for i in mine if tick - self.decided[i] >= 5])
        if self.dirty and tick % 50 == 0:
            self.save()
        if self.policy is not None and tick - self.psaved >= 3000:
            self.policy.save()
            self.psaved = tick
        return out

    def look(self, i, k, stage):
        w = self.over[i] if k < 0 else self.wps[k]
        mid, ph = f"{i}:{k}:{self.tick}:{w['id']}", w["arms"][self.v[i] if 0 <= k == self.k[i] else 0]
        self.arrive.check(mid, stage, self.frames[i], ph)
        if self.luna is not None and stage != 1:
            old = np.array(self.past[0][i]) if len(self.past) == self.past.maxlen and len(self.past[0]) > i else None
            self.shots[mid] = (np.array(self.frames[i]), ph, old, w["expect"])

    def arrived(self):
        if self.arrive is None or self.frames is None:
            return
        if not self.past or self.past[-1] is not self.frames:
            self.past.append(self.frames)
        for mid, stage, yes in self.arrive.verdicts():
            i, k, wid = self.where(mid)
            shot = self.shots.pop(mid, None)
            self.counts[f"arrive{stage}_" + ("yes" if yes else "no")] += 1
            if not (yes and self.live(i, k, wid)):
                continue
            k = -1 if self.over[i] is not None else k
            if stage == 0:
                lun = self.luna is not None and shot is not None and self.luna.ask("arrive", mid, i, self.tick, *arrival(shot[0], shot[1], shot[3], shot[2]), schema=ANSWER)
                self.confirm[i] = (k, 10 ** 18 if lun else self.tick + 10)
            else:
                self.reached(i, k, wid)
        for mid, kind, yes in self.luna.verdicts(("arrive",)) if self.luna is not None else ():
            i, k, wid = self.where(mid)
            self.counts[f"luna_{kind}_" + word(yes)] += 1
            k = -1 if self.over[i] is not None and self.over[i]["id"] == wid else k
            if self.confirm.get(i) != (k, 10 ** 18):
                continue
            del self.confirm[i]
            if yes is None:
                self.confirm[i] = (k, self.tick)
            elif yes is True and self.live(i, k, wid):
                self.reached(i, k, wid)
        for i, (k, due) in list(self.confirm.items()):
            if self.tick >= due:
                del self.confirm[i]
                if (self.over[i] is not None) if k < 0 else (self.over[i] is None and self.inside[i] and self.k[i] <= k < len(self.wps)):
                    self.look(i, k, 1)
        for i in np.flatnonzero((self.inside | np.array([o is not None for o in self.over])) & (self.owner == CHAIN) & ((self.tick + 7 * np.arange(self.n)) % ARRIVE == 0)):
            w = self.cur(i)
            if i in self.confirm or w is None or (w["entity"] is not None and self.over[i] is None):
                continue
            if self.over[i] is not None:
                self.look(i, -1, 0)
            else:
                self.look(i, int(self.k[i]) + int((self.tick // ARRIVE + i) % 2 and self.k[i] + 1 < len(self.wps) and self.wps[self.k[i] + 1]["entity"] is None), 0)
            self.counts["arrive_asks"] += 1

    def goto(self, i, j):
        if self.inside[i] and 0 <= self.k[i] <= j < len(self.wps):
            if self.over[i] is not None:
                self.uncoach(i, "objective")
            if self.k[i] < j:
                self.note("skip", i, frm=self.wps[self.k[i]]["id"], to=self.wps[j]["id"])
            while self.k[i] < j:
                self.advance(i, "skip", False)

    def reached(self, i, k, wid=None):
        if self.over[i] is not None:
            if wid == self.over[i]["id"]:
                self.note("arrived", i, wp=wid, coach=True, secs=(self.tick - self.ostart[i]) / 10)
                self.uncoach(i, "arrived")
            return
        self.note("arrived", i, wp=self.wps[k]["id"], skip=int(k - self.k[i]), secs=(self.tick - self.start[i]) / 10)
        while self.k[i] <= k:
            self.advance(i, "verified", self.k[i] == k)

    def student(self, out, due):
        if not due:
            return
        from couch.agent.student import step
        texts = [[self.phrase(i)] if self.over[i] is not None else [self.wps[k]["arms"][self.v[i] if k == self.k[i] else 0] for k in range(self.k[i], min(self.k[i] + 3, len(self.wps)))] for i in due]
        flat = [t for ts in texts for t in ts]
        for ph in set(flat) - set(self.vec):
            self.vec[ph] = self.words.embed([ph])[0].float()
        dev = self.tok3.device
        sel = [i for i, ts in zip(due, texts) for _ in ts]
        xy, pj, pd, conf, vis, _ = step(self.net, self.tok3[sel], self.foot3[sel], torch.stack([self.vec[t] for t in flat]).to(dev))
        first = np.cumsum([0] + [len(ts) for ts in texts])[:-1]
        xy, pj, conf, vis = xy[first], pj[first], conf[first], vis[first].cpu().numpy()
        pd = pd.cpu().numpy()
        go = []
        for j, i in enumerate(due):
            self.decided[i] = self.tick
            hit = np.flatnonzero(pd[first[j]:first[j] + len(texts[j])] > 0.5)
            if self.over[i] is None:
                self.reach[i].append(int(hit.max()) if len(hit) else -1)
            if len(self.reach[i]) == 3 and min(self.reach[i]) >= 0:
                skip = min(self.reach[i])
                w = self.wps[self.k[i] + skip]
                self.note("claim", i, source="student", wp=w["id"], phrase=texts[j][skip], skip=skip, done=round(float(pd[first[j] + skip]), 3))
                for s in range(next((s for s in range(skip + 1) if self.wps[self.k[i] + s]["entity"] is not None), skip + 1)):
                    self.advance(i, "done", s == 0)
                self.reach[i].clear()
            elif self.mode != "hybrid" or vis[j] >= 0.5:
                if self.lost[i] is not None:
                    self.lost[i] = None
                    self.counts["found"] += 1
                go.append(j)
            elif self.lost[i] != (self.k[i], self.v[i], self.start[i]):
                self.lost[i] = (self.k[i], self.v[i], self.start[i])
                out[i], self.asked[i] = ("goal", 0, 0, None, self.cur(i)["pads"], "lost", self.queue(i)), self.tick
                self.counts["lost"] += 1
        if not go:
            return
        idx = [due[j] for j in go]
        if self.policy is not None:
            pxy, _, ex = self.policy.act(idx, self.tok3[idx], self.foot3[idx], [texts[j][0] for j in go], tick=self.tick)
            xy, jump, conf = torch.as_tensor(pxy, device=dev), ex["jump"], np.ones(len(go))
        else:
            xy, jump, conf = xy[go], (pj[go] > 0.5).cpu().numpy(), conf[go].cpu().numpy()
        H, W = self.hw
        far = ((xy - self.foot3[idx, -1, :2].float()).norm(dim=-1) >= 15).cpu().numpy() | (self.policy is not None)
        xy = xy.cpu().numpy()
        for q, (j, i) in enumerate(zip(go, idx)):
            x, y = min(W - 1.0, max(0.0, float(xy[q, 0]))), min(H - 1.0, max(0.0, float(xy[q, 1])))
            if jump[q] and far[q]:
                self.program(out, i, self.hop(i, (x, y)), "hops")
            elif conf[q] >= 0.3 and far[q]:
                out[i], self.asked[i] = ("goal", x, y, None, None, True, [texts[j][0]]), self.tick
                self.counts["goals"] += 1

    def grounding(self):
        return np.array([x is not None for x in self.lost]) & self.inside & (self.owner == CHAIN) if self.mode == "hybrid" else None

    def stats(self):
        row = {"chain_" + k: int(v) for k, v in self.counts.items()} | (practice(self.policy.stats(), len(self.lives)) if self.policy is not None else {}) | {"chain_in": int(self.inside.sum()), "chain_depth": int(self.k.max()), "chain_refs": len(self.refs), "chain_coached": sum(o is not None for o in self.over),
                                                                         "chain_owner": [int((self.owner == o).sum()) for o in (PLAYER, PROPOSER, CHAIN)]}
        return (self.player.stats() if self.player is not None else {}) | row

    def state(self):
        return {"k": self.k.tolist(), "v": self.v.tolist(), "start": self.start.tolist(), "inside": self.inside.tolist(), "entered": self.entered.tolist(), "draws": self.draws, "tick": self.tick,
                "rng": self.rng.bit_generator.state, "chunks": self.chunks.rng.bit_generator.state, "counts": dict(self.counts),
                "times": self.times, "clk": self.clk, "exiting": self.exiting.tolist(), "tries": self.tries.tolist(), "hold": self.hold.tolist(), "over": self.over, "ostart": self.ostart.tolist(), "coached": self.coached}

    def save(self):
        self.dirty = False
        if self.run is None:
            return
        for path, obj in ((self.run / "chain_state.json", self.state()), (self.armfile, self.arms)):
            with open(path.with_suffix(".tmp"), "w") as fh:
                json.dump(obj, fh)
            os.replace(path.with_suffix(".tmp"), path)
        if self.player is None and self.ledger is not None:
            self.ledger.save()

    def save_refs(self):
        if self.reffile is not None and (self.refs or self.outs):
            stack = lambda x: torch.stack(x).cpu().numpy() if x else np.zeros((0, 15, 20, 64), np.int8)
            np.savez(self.reffile.with_suffix(".tmp.npz"), refs=stack(self.refs), outs=stack(self.outs), nout=self.nout)
            os.replace(self.reffile.with_suffix(".tmp.npz"), self.reffile)

    def restore(self):
        if self.armfile is not None and self.armfile.exists():
            self.arms = json.loads(self.armfile.read_text())
        if self.reffile is not None and self.reffile.exists():
            z = np.load(self.reffile)
            self.refs = [torch.as_tensor(r) for r in z["refs"]]
            if "outs" in z:
                self.outs, self.nout = [torch.as_tensor(r) for r in z["outs"]], int(z["nout"])
        path = self.run / "chain_state.json" if self.run is not None else None
        if path is None or not path.exists():
            return
        s = json.loads(path.read_text())
        if len(s["k"]) != self.n:
            raise ValueError("chain resume body count changed")
        self.k, self.v, self.start, self.inside, self.entered = (np.array(s[x]) for x in ("k", "v", "start", "inside", "entered"))
        self.draws, self.tick, self.counts = s["draws"], s["tick"], collections.Counter(s["counts"])
        self.rng.bit_generator.state, self.chunks.rng.bit_generator.state = s["rng"], s["chunks"]
        if "times" in s:
            self.times, self.clk, self.timed = s["times"], s["clk"], True
            self.exiting, self.tries, self.hold = (np.array(s[x]) for x in ("exiting", "tries", "hold"))
        if "over" in s:
            self.over, self.ostart, self.coached = s["over"], np.array(s["ostart"]), s["coached"]
