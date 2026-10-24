import collections
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from couch.agent.chain import CLS, EAGE, ECONF, EH, EVIS, EW, EX, EY, ID, aim, avatar, compiled, contact, gap
from couch.agent.motor import H
from couch.perception.entities import CELL, SLOTS
from couch.perception.prototype import near as beside

RELS = {"on_top": "standing on top of the named object (supported by it, feet on its top surface), not beside, behind or in front of it and not in the air above it",
        "touching": "touching the named object", "near": "standing right next to the named object", "inside": "inside the named object", "away_from": "far away from the named object"}
JUDGE = ("These are five frames of a video game in time order, one attempt by the player's character{who}: frame 1 at the start of the attempt, frames 2, 3, 4 and 5 at 0.3, 0.6, 1 and 2 seconds "
         "after it. The attempt: \"{expect}\". The named object is: \"{phrase}\". In frame {mark} a magenta rectangle marks the thing the character went for. target_visible: is the named object itself "
         "visible in at least one frame? A different object (a platform, block, pillar, bar, rock, tree, fence, sign or wall) is not it; say false if you cannot point to it. landed: in frame 5, is "
         "the character {rel}? miss: if landed is false, one line on what the character did and where it ended relative to the named object; empty if landed is true. evidence_frame: the frame "
         "(1 to 5) that best shows your landed answer. marked: is the thing inside the magenta rectangle in frame {mark} the named object itself, and not a similar-looking different object? quadrant: "
         "the quadrant of frame {mark} that holds the named object (none if it is not in frame {mark}). If target_visible is false, landed and marked are false.")
QUADS = ("top_left", "top_right", "bottom_left", "bottom_right")
SCHEMA = {"type": "object", "properties": {"target_visible": {"type": "boolean"}, "landed": {"type": "boolean"}, "miss": {"type": "string", "maxLength": 240}, "evidence_frame": {"type": "integer", "minimum": 1, "maximum": 5},
                                           "marked": {"type": "boolean"}, "quadrant": {"type": "string", "enum": list(QUADS) + ["none"]}},
          "required": ["target_visible", "landed", "miss", "evidence_frame", "marked", "quadrant"], "additionalProperties": False}
STRICT = ("These are four frames of a video game in time order, the last one 2 seconds after an attempt by the player's character{who}. In the last frame, is the character {rel}, the object clearly "
          "and fully visible? Answer yes only if certain. object: say which object you see under or at the character in the last frame.")
ONTOP = "standing ON TOP of the named object, feet on its top surface"
CHECK = {"type": "object", "properties": {"yes": {"type": "boolean"}, "object": {"type": "string", "maxLength": 160}}, "required": ["yes", "object"], "additionalProperties": False}
MINBOX = (8.0, 16.0, 320, 240)
SHOTS, OFFSETS, LEAD, RING = (0, 3, 6, 10, 20), (0, 3, 6, 10), 6, 32
ENEMY, CALM, STEP, NEARH, TALL, BACKH, BACKT, OVER, KEEP, SURE = 2, 5, 1.0, 2.0, 0.9, 3.0, 15, 0.5, 30, 0.3
VERIFY, RADIUS, KNOW, SAME, BLIND, EVERY, HOLDCAP, PAD, AIR = 2, 6.0, 0.85, 0.85, 2, 300, 300, 4, 2
RESCORE, FIND, SPELL, REFIRE, GROW = 10, 20, 100, 30, 2.5


def cover(b, a):
    w = min(b[0] + b[2] / 2, a[0] + a[2] / 2) - max(b[0] - b[2] / 2, a[0] - a[2] / 2)
    h = min(b[1] + b[3] / 2, a[1] + a[3] / 2) - max(b[1] - b[3] / 2, a[1] - a[3] / 2)
    return max(w, 0) * max(h, 0) / max(b[2] * b[3], 1e-6)


def signature(tok, b):
    t = np.asarray(tok.cpu() if torch.is_tensor(tok) else tok, np.float32)
    gy, gx = t.shape[:2]
    x0, x1 = int(np.clip((b[0] - b[2] / 2) // CELL, 0, gx - 1)), int(np.clip((b[0] + b[2] / 2) // CELL, 0, gx - 1))
    y0, y1 = int(np.clip((b[1] - b[3] / 2) // CELL, 0, gy - 1)), int(np.clip((b[1] + b[3] / 2) // CELL, 0, gy - 1))
    loc, glo = t[y0:y1 + 1, x0:x1 + 1].reshape(-1, t.shape[-1]).mean(0), t.reshape(-1, t.shape[-1]).mean(0)
    return np.concatenate([loc / (np.linalg.norm(loc) + 1e-6), glo / (np.linalg.norm(glo) + 1e-6)])


def sims(s, mem):
    if s is None or not len(mem):
        return np.zeros(0)
    m, k = np.asarray(mem, np.float32), len(s) // 2
    return np.minimum(m[:, :k] @ s[:k], m[:, k:] @ s[k:])


def quads(b, hw):
    H_, W = hw
    xs = [q for q, ok in ((0, b[0] - b[2] / 2 < W / 2), (1, b[0] + b[2] / 2 >= W / 2)) if ok]
    ys = [q for q, ok in ((0, b[1] - b[3] / 2 < H_ / 2), (2, b[1] + b[3] / 2 >= H_ / 2)) if ok]
    return {QUADS[x + y] for x in xs for y in ys}


def marked(frame, b):
    f = np.ascontiguousarray(frame).copy()
    p = max(PAD, 0.3 * max(b[2], b[3]))
    x0, y0, x1, y1 = (int(round(v)) for v in (b[0] - b[2] / 2 - p, b[1] - b[3] / 2 - p, b[0] + b[2] / 2 + p, b[1] + b[3] / 2 + p))
    cv2.rectangle(f, (x0, y0), (x1, y1), (255, 0, 255), 1)
    return f


def identity(a, b, hw):
    if not isinstance(a, dict) or "marked" not in a:
        return None
    return bool(a.get("target_visible") and a.get("marked") and a.get("quadrant") in quads(b, hw))


def family(pads, factors):
    out = []
    for o in OFFSETS:
        f = np.zeros((H, len(factors)), np.int64)
        f[:, 0] = factors[0] // 2
        k = min(len(pads), H - o)
        f[o:o + k] = np.asarray(pads, np.int64)[:k]
        out.append(f)
    return np.stack(out)


def floor(hw):
    return [round(MINBOX[0] * hw[1] / MINBOX[2], 1), round(MINBOX[1] * hw[0] / MINBOX[3], 1)]


def jpg(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]


class Loop:
    def __init__(self, run, n, chain, judge, factors, proto=None):
        self.run, self.n, self.judge, self.factors, self.proto, self.look = Path(run), n, judge, list(factors), proto, None
        (self.run / "loop" / "shots").mkdir(parents=True, exist_ok=True)
        c = json.loads(Path(chain).read_text())
        ents = {int(x["id"]): x for x in c.get("entities") or []}
        self.phrase = {k: str(x["phrase"]) for k, x in ents.items()}
        self.who = next((x["phrase"] for x in ents.values() if x.get("kind") == "avatar"), "")
        p = c.get("practice") or {}
        self.focus = int(p["entity"]) if p.get("entity") is not None else None
        ph = getattr(proto, "phrase", "")
        self.pid = next((k for k, x in ents.items() if ph and x["phrase"] == ph), self.focus) if proto is not None else None
        low = self.phrase.get(self.pid, "").lower()
        self.cids = {k for k, x in ents.items() if k != self.pid and x.get("kind") != "avatar" and x["phrase"].lower() in low}
        (self.run / "loop.json").write_text(json.dumps({"share": 1.0 / max(1, int(p.get("until") or 1)), "focus": self.focus, "minbox": MINBOX}))
        z = lambda v=0: np.full(n, v)
        self.enat, self.backat, self.last, self.air, self.up, self.visit, self.seen, self.blind = z(-10 ** 9), z(-10 ** 9), z(-10 ** 9), z(), z(), z(), z(), z()
        self.enemy, self.src, self.key, self.cur, self.speed = [None] * n, [None] * n, [None] * n, [None] * n, np.zeros(n)
        self.dh, self.ring = [collections.deque(maxlen=CALM) for _ in range(n)], [collections.deque(maxlen=RING) for _ in range(n)]
        self.yes, self.no, self.came, self.was = [set() for _ in range(n)], [set() for _ in range(n)], [set() for _ in range(n)], [(False, False)] * n
        self.wins, self.ins, self.confirmed = [collections.Counter() for _ in range(n)], np.zeros(n, bool), np.zeros(n, bool)
        self.queue, self.wait, self.marks, self.counts, self.mem, self.tick = [], {}, [], collections.Counter(), [], 0
        self.pscore, self.cbox, self.found, self.fat, self.famat, self.fired, self.farat = [{} for _ in range(n)], [{} for _ in range(n)], [], z(-10 ** 9), z(-10 ** 9), z(-10 ** 9), z(-10 ** 9)
        state = self.run / "loop" / "state.json"
        if state.exists():
            self.mem = [[np.array(x, np.float32), bool(ok), int(k)] for x, ok, k in json.loads(state.read_text()).get("mem", [])]
        self.M = np.stack([m[0] for m in self.mem]) if self.mem else np.zeros((0, 0), np.float32)

    def log(self, i, kind, **kw):
        self.counts[kind] += 1
        with open(self.run / "loop" / "log.jsonl", "a") as fh:
            fh.write(json.dumps({"kind": kind, "tick": int(self.tick), "env": int(i)} | kw) + "\n")

    def recall(self, s):
        if s is None or not self.mem:
            return None
        sm = sims(s, self.M)
        y = sum(m[2] for m, x in zip(self.mem, sm) if m[1] and x >= KNOW)
        n = sum(m[2] for m, x in zip(self.mem, sm) if not m[1] and x >= SAME)
        return True if y > n else False if n > y else None

    def remember(self, s, ok):
        if s is None:
            return
        sm = sims(s, self.M)
        j = next((j for j in np.argsort(-sm) if sm[j] >= KNOW and self.mem[j][1] == ok), None)
        if j is not None:
            self.mem[j][2] += 1
            return
        self.mem.append([np.asarray(s, np.float32), bool(ok), 1])
        self.M = np.stack([m[0] for m in self.mem])

    def target(self, i, e, a, tok, eid):
        best = (None, None, None, False)
        m = (e[:, ID] == eid) & (e[:, EVIS] > 0.5) & (e[:, EW] > 0) & (e[:, EH] > 0)
        for k in np.flatnonzero(m)[np.argsort(-e[m, ECONF])]:
            b = e[k, EX:EH + 1].copy()
            if a is not None and cover(b, a) > OVER:
                continue
            key = (int(k), int(round(self.tick - e[k, EAGE])))
            if key in self.no[i]:
                continue
            if key in self.yes[i]:
                self.doubt(i, eid, key, b)
            if eid == self.pid and self.look is not None and key not in self.yes[i] and self.pscore[i].get(key, (-9.0,))[0] < self.proto.thr:
                self.counts["proto_no"] += 1
                continue
            s = signature(tok, b) if tok is not None else None
            if key not in self.yes[i]:
                v = self.recall(s)
                if v is False:
                    self.no[i].add(key)
                    self.counts["memory_no"] += 1
                    continue
                if v:
                    self.yes[i].add(key)
                    self.cbox[i][key] = b
                    self.counts["memory_yes"] += 1
            if key in self.yes[i]:
                return b, s, key, True
            if best[0] is None:
                best = (b, s, key, False)
        return best

    def doubt(self, i, eid, key, b):
        c, v = self.cbox[i].setdefault(key, b), self.pscore[i].get(key, (None,))[0]
        r = b[2] * b[3] / max(c[2] * c[3], 1e-6)
        why = "proto" if eid == self.pid and self.look is not None and v is not None and v < self.proto.thr else "box" if max(r, 1 / max(r, 1e-6)) > GROW else None
        if why is not None:
            self.yes[i].discard(key)
            self.came[i].discard(key)
            del self.cbox[i][key]
            self.log(i, "unconfirm", key=list(key), why=why, score=None if v is None else round(v, 3), box=[round(float(x), 1) for x in b], was=[round(float(x), 1) for x in c])

    def threat(self, i, e, a, prev, c):
        keys, sp = np.full(SLOTS, -1.0), np.zeros(SLOTS)
        if e is not None and a is not None:
            m = (e[:, CLS] == ENEMY) & (e[:, EVIS] > 0.5) & (e[:, EW] > 0) & (e[:, EH] > 0) & (e[:, ECONF] >= SURE)
            m &= np.array([cover(e[k, EX:EH + 1], a) <= OVER for k in range(len(e))])
            born = np.rint(self.tick - e[:, EAGE])
            keys = np.where(m, e[:, ID] * 1e6 + born, -1.0)
            if prev is not None and c is not None:
                same = m & (prev[:, ID] == e[:, ID]) & (np.rint(self.tick - 1 - prev[:, EAGE]) == born)
                u = a[None, :2] - e[:, EX:EY + 1]
                u = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-6)
                sp = np.where(same, ((e[:, EX:EY + 1] - c) * u).sum(1), 0.0)
            if m.any():
                k = np.flatnonzero(m)[np.argmin(np.hypot(e[m, EX] - a[0], e[m, EY] - a[1]))]
                self.enemy[i], self.enat[i] = e[k, EX:EY + 1].copy(), self.tick
        self.dh[i].append((keys, sp))
        if len(self.dh[i]) < CALM or a is None:
            return None
        tot = sum(np.where(k == keys, s, 0.0) for k, s in self.dh[i])
        cnt = sum((k == keys).astype(int) for k, _ in self.dh[i])
        close = [k for k in np.flatnonzero((keys >= 0) & (cnt == CALM) & (tot > STEP * a[3])) if gap(a, e[k, EX:EH + 1]) <= NEARH * a[3]]
        k = max(close, key=lambda k: tot[k]) if close else None
        self.speed[i] = 0.0 if k is None else tot[k] / a[3]
        return None if k is None else e[k, EX:EY + 1].copy()

    def away(self, p, src, hw, ah):
        v = np.asarray(p, float) - np.asarray(src, float)
        n = np.linalg.norm(v)
        v = v / n if n > 1e-3 else np.array([0.0, 1.0])
        H_, W = hw
        for u in (v, np.array([v[1], -v[0]]), np.array([-v[1], v[0]])):
            q = np.clip(np.asarray(p, float) + u * BACKH * ah, 0, [W - 1, H_ - 1])
            if np.linalg.norm(q - p) >= ah:
                break
        return float(q[0]), float(q[1])

    def reset(self, i, why):
        if self.cur[i] is not None:
            self.event(self.cur[i], why)
            self.cur[i] = None
        for q in (self.yes, self.no, self.came, self.dh, self.ring, self.pscore, self.cbox):
            q[i].clear()
        self.was[i], self.air[i], self.seen[i], self.key[i], self.confirmed[i], self.blind[i], self.famat[i] = (False, False), 0, 0, None, False, 0, -10 ** 9
        self.visit[i] += 1

    def step(self, tick, ent, foot, frames, jpgs, tok, hurt, dead, ptr=None, gapx=None, has=None, still=None, patches=None):
        self.tick = tick
        out, fams, runs = [None] * self.n, [None] * self.n, [None] * self.n
        self.heard(ptr)
        hw = np.shape(frames)[1:3]
        fl = floor(hw)
        if self.look is not None and ent is not None:
            self.identify(ent, foot, frames, patches, dead, ptr)
        for i in range(self.n):
            inside = bool(ptr is not None and ptr.inside[i])
            if dead[i] or (self.ins[i] and not inside):
                self.reset(i, "death" if dead[i] else "left")
            self.ins[i] = inside and not dead[i]
            if dead[i]:
                continue
            e = None if ent is None else np.asarray(ent[i], np.float32)
            prev = self.ring[i][-1][2] if self.ring[i] and self.ring[i][-1][0] == tick - 1 else None
            self.ring[i].append((tick, jpgs[i], None if e is None else e.copy()))
            a, feet, ground = avatar(e, foot[i])
            p = feet if feet is not None else None if a is None else np.array([a[0], a[1] + a[3] / 2])
            ah = a[3] if a is not None else 24.0
            near = self.threat(i, e, a, prev, None if still is None else still[i])
            if near is not None or (hurt[i] and tick - self.enat[i] <= KEEP):
                if tick - self.backat[i] >= BACKT:
                    self.log(i, "back", why="hit" if near is None else "approach", enemy=[round(float(x), 1) for x in (self.enemy[i] if near is None else near)], speed=round(float(self.speed[i]), 2), inside=inside)
                self.backat[i], self.src[i] = tick, self.enemy[i] if near is None else near
            if tick - self.backat[i] < BACKT and p is not None and self.src[i] is not None:
                out[i] = ("back", *self.away(p, self.src[i], hw, ah), BACKT + 1)
                self.counts["ticks_back"] += 1
            airborne = foot[i][4] > 0.5
            if airborne:
                self.up[i] = tick if self.air[i] == 0 else self.up[i]
                self.air[i] += 1
            landed = ground and self.air[i] >= AIR
            if ground or not airborne:
                self.air[i] = 0
            w = ptr.waypoint(i) if ptr is not None else None
            self.confirmed[i] = False
            if w is None or e is None:
                self.collect(i)
                continue
            got, f = None, self.focus if inside and any(x["entity"] == self.focus for x in ptr.wps[w["k"]:]) else None
            for eid in dict.fromkeys(x for x in (f, w["entity"]) if x is not None):
                b, s, key, ok = self.target(i, e, a, tok[i] if tok is not None else None, eid)
                if b is not None and got is None:
                    got = (eid, b, s, key, ok)
            k0, fg = w["k"], None
            if got is not None and got[0] != w["entity"]:
                j = next((k for k in range(w["k"], len(ptr.wps)) if ptr.wps[k]["entity"] == got[0]), None)
                if j is not None:
                    w = ptr.wps[j] | {"k": j, "ahead": True}
            if got is not None and got[0] == w["entity"]:
                eid, b, s, key, ok = got
                self.seen[i] = self.seen[i] + 1 if self.key[i] == key else 1
                self.key[i] = key
                stable, reach = self.seen[i] >= VERIFY, a is not None and gap(a, b) <= RADIUS * max(b[2], b[3])
                if ok and stable and w.get("ahead") and b[2] >= fl[0] and b[3] >= fl[1]:
                    self.log(i, "goto", frm=int(k0), to=int(w["k"]), box=[round(float(x), 1) for x in b], score=None if self.pscore[i].get(key) is None else round(self.pscore[i][key][0], 3))
                    ptr.goto(i, w["k"])
                    w = ptr.waypoint(i)
                if ok and stable and not w.get("ahead"):
                    self.confirmed[i] = True
                    if out[i] is None:
                        out[i] = ("goal", *aim(b, w["on"]), 200)
                    pads = self.steered(w, ptr, None if p is None else np.subtract(aim(b, w["on"]), p))
                    if reach and pads is not None:
                        fams[i], fg = family(pads, self.factors), gap(a, b)
                    if pads is not None and a is not None and gap(a, b) <= NEARH * ah:
                        r = float(b[3] / ah)
                        if r < TALL and tick - self.farat[i] >= SPELL:
                            self.farat[i] = tick
                            self.log(i, "far", wid=w["id"], gap=round(float(gap(a, b) / ah), 2), ratio=round(r, 2))
                        if r >= TALL and out[i][0] != "back" and not airborne and tick - self.fired[i] >= REFIRE and ptr.busy[i] <= tick:
                            self.fired[i] = tick
                            ptr.program(runs, i, pads, "fires")
                            self.log(i, "fire", wid=w["id"], gap=round(float(gap(a, b) / ah), 2), ratio=round(r, 2), cycles=int(w["cycles"]))
                if stable and reach and a is not None:
                    on, side = contact(a, feet, ground, b, w["on"])[0], contact(a, feet, ground, b, "side")[0]
                    why = ("arrive" if key not in self.came[i] else None) if not ok else "landing" if landed and gap(a, b) <= NEARH * ah else "on" if on and not self.was[i][0] else "contact" if side and not self.was[i][1] else "hit" if hurt[i] else None
                    if why is not None:
                        self.claim(i, why, int(self.up[i]) if why == "landing" else tick - LEAD, w, eid, b, s, key, ok, gap(a, b) / max(b[2], b[3]))
                    self.came[i].add(key)
                    self.was[i] = (on, side)
                else:
                    self.was[i] = (False, False)
            elif w["entity"] is None and w["pads"] is not None and has is not None and has[i] and gapx is not None and gapx[i] <= NEARH * ah:
                fams[i], fg = family(w["pads"], self.factors), float(gapx[i])
            if fams[i] is not None:
                if tick - self.famat[i] > SPELL:
                    self.log(i, "fam", wid=w["id"], gap=round(float(fg / ah), 2))
                self.famat[i] = tick
            self.collect(i)
        self.send()
        return out, fams, runs

    def steered(self, w, ptr, d):
        if w["pads"] is None or not any(s.get("stick") == "toward" for s in w.get("program") or []):
            return w["pads"]
        return compiled(w["program"], w["cycles"], ptr.names, self.factors, d)[0]

    def identify(self, ent, foot, frames, patches, dead, ptr):
        P, todo, wins = self.proto, [], []
        for i in range(self.n):
            if dead[i] or (ptr is not None and not ptr.inside[i]):
                continue
            e = np.asarray(ent[i], np.float32)
            a = avatar(e, foot[i])[0]
            m = (e[:, ID] == self.pid) & (e[:, EVIS] > 0.5) & (e[:, EW] > 0) & (e[:, EH] > 0)
            for k in np.flatnonzero(m):
                key = (int(k), int(round(self.tick - e[k, EAGE])))
                if key not in self.no[i] and self.tick - self.pscore[i].get(key, (0, -10 ** 9))[1] >= RESCORE:
                    todo.append((i, key, e[k, EX:EH + 1].copy(), a))
            if patches is not None and not m.any() and self.tick - self.fat[i] >= FIND:
                self.fat[i] = self.tick
                g = patches[i].float().cpu().numpy() if torch.is_tensor(patches) else np.asarray(patches[i], np.float32)
                g = g.reshape(np.shape(frames)[1] // CELL, np.shape(frames)[2] // CELL, -1)
                wins += [(i, w, a) for w in P.windows(P.cells(g), a)]
        if not todo and not wins:
            return
        rows = [(i, b, a) for i, _, b, a in todo] + wins
        en = lambda i: [list(x[EX:EH + 1]) + [x[ECONF]] for x in np.asarray(ent[i], np.float32) if int(x[ID]) in self.cids and x[EVIS] > 0.5]
        sc = P.score(self.look([frames[i] for i, _, _ in rows], [b for _, b, _ in rows]), [beside(b, en(i), a) for i, b, a in rows])
        for (i, key, b, _), v in zip(todo, sc[:len(todo)]):
            self.pscore[i][key] = (float(v), self.tick)
            self.counts["proto_looks"] += 1
            self.log(i, "proto", track=list(key), box=[round(float(x), 1) for x in b], score=round(float(v), 3))
        best = {}
        for (i, w, _), v in zip(wins, sc[len(todo):]):
            self.counts["find_looks"] += 1
            if v >= P.fthr and v > best.get(i, (None, -9.0))[1]:
                best[i] = (w, float(v))
        for i, (w, v) in best.items():
            self.found.append((i, self.pid, w, v))
            self.log(i, "found", box=[round(float(x), 1) for x in w], score=round(v, 3))

    def claim(self, i, why, t0, w, eid, b, s, key, ok, close):
        if self.cur[i] is not None:
            self.counts["salient_busy"] += 1
            return
        if ok and self.tick - self.last[i] < EVERY:
            self.counts["salient_budget"] += 1
            return
        self.last[i] = self.tick if ok else self.last[i]
        t0 = max(int(t0), self.ring[i][0][0])
        self.cur[i] = {"mid": f"{i}:l:{self.tick}", "env": int(i), "kind": "attempt" if ok else "identify", "why": why, "t0": t0, "ticks": [t0 + d for d in SHOTS], "jpgs": {}, "box": [round(float(x), 1) for x in b],
                       "sig": s, "track": list(key), "confirmed": bool(ok), "entity": int(eid), "wid": w["id"], "k": int(w["k"]), "until": int(w["until"]), "visit": int(self.visit[i]), "close": round(float(close), 2),
                       "proto": None if self.pscore[i].get(key) is None else round(self.pscore[i][key][0], 3),
                       "text": JUDGE.format(who=f" ({self.who})" if self.who else "", expect=w["expect"], phrase=self.phrase.get(eid, "the named object"), rel=RELS.get(w["relation"], RELS["near"]), mark="{mark}"), "at": int(self.tick)}
        ph = self.phrase.get(eid, "the named object")
        self.cur[i]["text2"] = STRICT.format(who=f" ({self.who})" if self.who else "", rel=(ONTOP if w["relation"] == "on_top" else RELS.get(w["relation"], RELS["near"])).replace("the named object", f"the named object \"{ph}\""))
        self.counts["claims_" + why] += 1
        self.collect(i)

    def collect(self, i):
        r = self.cur[i]
        if r is None:
            return
        for t, j, e in self.ring[i]:
            if t in r["ticks"] and t not in r["jpgs"]:
                r["jpgs"][t] = (j, e)
        if self.tick < r["ticks"][-1]:
            return
        have = sorted(r["jpgs"])
        if not have:
            self.event(r, "lost")
            self.cur[i] = None
            return
        near_ = [min(have, key=lambda t: abs(t - x)) for x in r["ticks"]]
        pick = [r["jpgs"][t] for t in near_]
        k, born = r["track"]
        j = next((j for j, (t, (_, e)) in enumerate(zip(near_, pick)) if e is not None and e[k, ID] == r["entity"] and int(round(t - e[k, EAGE])) == born and e[k, EVIS] > 0.5), None)
        if j is None:
            j, b = int(np.argmin([abs(t - r["at"]) for t in near_])), r["box"]
        else:
            b = [float(x) for x in pick[j][1][k, EX:EH + 1]]
        raw = [jpg(x[0]) for x in pick]
        shots = list(raw)
        shots[j], r["box0"], r["hw"], r["mark"] = marked(raw[j], b), [round(float(x), 1) for x in b], list(raw[0].shape[:2]), j + 1
        r["text"] = r["text"].replace("{mark}", str(j + 1))
        r["minbox"] = floor(r["hw"])
        np.savez_compressed(self.run / "loop" / "shots" / f"{r['mid'].replace(':', '_')}.npz", frames=np.stack(shots), ticks=np.array(r["ticks"]))
        r["shots"], r["raw"], r["asked"] = shots, raw, None
        del r["jpgs"]
        self.queue.append(r)
        self.cur[i] = None

    def send(self):
        room = getattr(self.judge, "room", lambda kind: None)
        left = []
        for r in sorted(self.queue, key=lambda r: (not r["confirmed"], r["close"])):
            if self.tick - r.get("heard", r["ticks"][-1]) > HOLDCAP:
                if "first" in r:
                    self.event(r, "unverified", answer=r["first"], identity=r["idv"], success=False, secs=r["secs"], refuse=["skip"])
                else:
                    self.event(r, "skip")
            elif room(r["kind"]) is None and self.judge.ask(r["kind"], r["mid"], r["env"], self.tick, r["shots"], r["text"], schema=CHECK if "first" in r else SCHEMA):
                r["asked"] = self.tick
                self.wait[r["mid"]] = r
                self.counts["asks_" + ("strict" if "first" in r else r["kind"])] += 1
            else:
                left.append(r)
        self.queue = left

    def heard(self, ptr):
        for mid, _, _ in self.judge.verdicts(("attempt", "identify")):
            r = self.wait.pop(mid, None)
            if r is None:
                continue
            i, a = r["env"], self.judge.answers.pop(mid, None) or {}
            cost, secs2 = getattr(self.judge, "took", {}).pop(mid, None), None
            here, key = r["visit"] == self.visit[i], tuple(r["track"])
            if "first" in r:
                ok, second, a, idv, cost, secs2 = a.get("yes") is True, a, r["first"], r["idv"], r["secs"], cost
                v, refuse = ("landed", []) if ok else ("unverified", ["strict"])
            else:
                v = "none" if "target_visible" not in a else "invisible" if not a["target_visible"] else "landed" if a.get("landed") else "miss"
                idv = None if r["confirmed"] else identity(a, r["box0"], r["hw"])
                if idv is not None:
                    self.remember(r["sig"], idv)
                    if here:
                        (self.yes if idv else self.no)[i].add(key)
                        self.cbox[i][key] = r["box0"]
                if r["confirmed"] and here and v in ("invisible", "landed", "miss"):
                    self.blind[i] = self.blind[i] + 1 if v == "invisible" else 0
                    if self.blind[i] >= BLIND:
                        self.yes[i].discard(key)
                        self.no[i].add(key)
                        self.remember(r["sig"], False)
                        self.blind[i] = 0
                        self.log(i, "refuse", track=r["track"], box=r["box"])
                small = min(r["box"][2], r["box0"][2]) < r["minbox"][0] or min(r["box"][3], r["box0"][3]) < r["minbox"][1]
                refuse = [x for x, bad in (("identity", not r["confirmed"] or (here and key in self.no[i])), ("box", small)) if bad] if v == "landed" else []
                if v == "landed" and not refuse:
                    self.queue.append(r | {"mid": r["mid"] + ":s", "first": a, "idv": idv, "secs": cost, "heard": self.tick, "shots": r["raw"][1:], "text": r["text2"]})
                    continue
                ok, second, v = False, None, "unverified" if refuse else v
            done = False
            if ok:
                ev = a.get("evidence_frame") if isinstance(a.get("evidence_frame"), int) and 1 <= a["evidence_frame"] <= 5 else 5
                self.marks.append((i, max(self.tick - r["ticks"][ev - 1], 0)))
                self.wins[i][r["wid"]] += 1
                w = ptr.waypoint(i) if ptr is not None else None
                if self.wins[i][r["wid"]] >= r["until"] and w is not None and w["id"] == r["wid"]:
                    ptr.reached(i, w["k"], r["wid"])
                    self.wins[i][r["wid"]], done = 0, True
            self.event(r, v, answer=a, second=second, identity=idv, success=ok, done=done, wins=int(self.wins[i][r["wid"]]), secs=cost, secs2=secs2, late=not here, refuse=refuse)
            self.save()

    def event(self, r, verdict, **kw):
        self.counts["v_" + verdict] += 1
        with open(self.run / "events.jsonl", "a") as fh:
            fh.write(json.dumps({"tick": int(r["ticks"][-1]), "seen": int(self.tick), "env": int(r["env"]), "kind": "attempt", "verdict": verdict} | {k: v for k, v in r.items() if k not in ("shots", "raw", "text", "text2", "sig", "env", "jpgs", "kind", "first", "idv")} | {"ask": r["kind"]} | kw) + "\n")

    def save(self):
        p = self.run / "loop" / "state.json"
        p.with_suffix(".tmp").write_text(json.dumps({"mem": [[[round(float(x), 4) for x in s], ok, k] for s, ok, k in self.mem]}))
        p.with_suffix(".tmp").replace(p)

    def close(self):
        self.save()

    def stats(self):
        return {"loop_" + k: int(v) for k, v in self.counts.items()} | {"loop_confirmed": int(self.confirmed.sum()), "loop_wait": len(self.wait) + len(self.queue), "loop_mem": len(self.mem),
                                                                      "loop_mem_yes": sum(m[2] for m in self.mem if m[1]), "loop_mem_no": sum(m[2] for m in self.mem if not m[1])}
