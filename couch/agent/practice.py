import collections
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from couch.agent.chain import CLS, EAGE, EH, EVIS, EW, EX, EY, ID, ECONF, aim, avatar, contact, gap, load
from couch.agent.player import program
from couch.perception.entities import CELL, SLOTS

RELS = {"on_top": "standing on top of the named object (supported by it, feet on its top surface), not beside, behind or in front of it and not in the air above it",
        "touching": "touching the named object", "near": "standing right next to the named object", "inside": "inside the named object", "away_from": "far away from the named object"}
JUDGE = ("These are five frames of a video game in time order, one attempt by the player's character{who}: frame 1 at the start of the attempt, frames 2, 3, 4 and 5 at 0.3, 0.6, 1 and 2 seconds "
         "after it. The attempt: \"{expect}\". The named object is: \"{phrase}\". target_visible: is the named object itself visible in at least one frame? A different object (a platform, block, "
         "pillar, bar, rock, tree, fence or wall) is not it; say false if you cannot point to it. landed: in frame 5, is the character {rel}? miss: if landed is false, one line on what the "
         "character did and where it ended relative to the named object; empty if landed is true. evidence_frame: the frame (1 to 5) that best shows your landed answer. If target_visible is "
         "false, landed is false.")
SCHEMA = {"type": "object", "properties": {"target_visible": {"type": "boolean"}, "landed": {"type": "boolean"}, "miss": {"type": "string", "maxLength": 240}, "evidence_frame": {"type": "integer", "minimum": 1, "maximum": 5}},
          "required": ["target_visible", "landed", "miss", "evidence_frame"], "additionalProperties": False}
IDENT = ("These are two frames of a video game one second apart, frame 1 earlier and frame 2 now{who}. In frame 2 a magenta rectangle marks a candidate for the named object: \"{phrase}\". "
         "seen: one line naming what is inside the magenta rectangle. in_view: is the named object itself visible anywhere in frame 2? quadrant: the quadrant of frame 2 that holds the named object "
         "(none if it is not in view). marked: is the thing inside the magenta rectangle the named object itself, and not a similar-looking different object (a sign, another post, a stump, a block, "
         "a pillar, a platform, a rock, a tree, a wall)? Say false if you are not sure.")
QUADS = ("top_left", "top_right", "bottom_left", "bottom_right")
ISCHEMA = {"type": "object", "properties": {"seen": {"type": "string", "maxLength": 200}, "in_view": {"type": "boolean"}, "quadrant": {"type": "string", "enum": list(QUADS) + ["none"]}, "marked": {"type": "boolean"}},
           "required": ["seen", "in_view", "quadrant", "marked"], "additionalProperties": False}
SHOTS, OFFSETS, EPS, FIRST = (0, 3, 6, 10, 20), (0, 3, 6, 10), 0.2, 2
IDEVERY, KNOW, BACKF, PAD, STALE = 600, 0.85, 10, 4, 30
VERIFY, RADIUS, REACH, OVER, LOST, SLOW, HOLDCAP, BLIND = 2, 6.0, 12.0, 0.5, 100, 600, 300, 2
ENEMY, CALM, STEP, NEARH, BACKH, BACKT, SAME, REEL = 2, 5, 2.0, 2.0, 3.0, 15, 0.75, 600
IDLE, APPROACH, ATTEMPT, BACK = range(4)
ON = {"on_top": "top", "touching": "side", "near": "near"}


def cover(b, a):
    w = min(b[0] + b[2] / 2, a[0] + a[2] / 2) - max(b[0] - b[2] / 2, a[0] - a[2] / 2)
    h = min(b[1] + b[3] / 2, a[1] + a[3] / 2) - max(b[1] - b[3] / 2, a[1] - a[3] / 2)
    return max(w, 0) * max(h, 0) / max(b[2] * b[3], 1e-6)


def parse(spec):
    if spec in ("", "1", "chain"):
        return None
    kv = dict(x.split("=", 1) for x in spec.split(","))
    return {k: v if k in ("relation", "at", "expect") else float(v) if k == "radius" else int(v) for k, v in kv.items()}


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


def same(s, mem):
    return bool((sims(s, mem) >= SAME).any())


def quads(b, hw):
    H, W = hw
    xs = [q for q, ok in ((0, b[0] - b[2] / 2 < W / 2), (1, b[0] + b[2] / 2 >= W / 2)) if ok]
    ys = [q for q, ok in ((0, b[1] - b[3] / 2 < H / 2), (2, b[1] + b[3] / 2 >= H / 2)) if ok]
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
    return bool(a.get("in_view") and a.get("marked") and a.get("quadrant") in quads(b, hw))


def options(crl, dyn, tok3, prev, foot3, i, x, y):
    dev = foot3.device
    k = crl.toward(torch.tensor([[x, y]], device=dev, dtype=torch.float32) - foot3[i:i + 1, -1, :2].float())
    m = torch.arange(len(crl.fam), device=dev)
    futs, _ = crl.chunk(m, k.expand(len(m)))
    pix = dyn.rollout(tok3[i:i + 1], prev[i:i + 1], foot3[i:i + 1], futs[None])
    return futs.cpu().numpy(), pix[0].float().cpu().numpy()


class Practice:
    def __init__(self, run, n, chain, judge, names, factors, spec="chain", seed=0, hands=None):
        self.run, self.n, self.path, self.judge, self.names, self.factors, self.fixed, self.hands = Path(run), n, Path(chain), judge, list(names), list(factors), parse(spec), hands
        for d in ("shots", "film"):
            (self.run / "practice" / d).mkdir(parents=True, exist_ok=True)
        self.rng, self.goal, self.mtime, self.tick = np.random.default_rng(seed + 53), None, None, 0
        z = lambda v=0: np.full(n, v)
        self.mode, self.since, self.seen, self.cool, self.boxat, self.act, self.calm, self.life, self.enat, self.visit = z(), z(), z(), z(), z(-10 ** 9), z(), z(), z(), z(-10 ** 9), z()
        self.box, self.sig, self.cur, self.prev, self.enemy = [None] * n, [None] * n, [None] * n, [None] * n, [None] * n
        self.wins, self.blind, self.own, self.done, self.hit = z(), z(), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        self.dh, self.blinds, self.reel, self.idat = [collections.deque(maxlen=CALM + 1) for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)], z(-10 ** 9)
        self.yes, self.no, self.track, self.ring = [set() for _ in range(n)], [set() for _ in range(n)], [None] * n, [collections.deque(maxlen=BACKF + 1) for _ in range(n)]
        self.table, self.tries, self.mem, self.queue, self.idq, self.wait, self.marks, self.counts = {}, {}, [], [], [], {}, [], collections.Counter()
        state = self.run / "practice" / "state.json"
        if state.exists():
            s = json.loads(state.read_text())
            self.table, self.tries, self.mem = s.get("table", {}), s["tries"], [[np.array(x, np.float32), bool(ok), int(k)] for x, ok, k in s.get("mem", [])]
        self.M = np.stack([m[0] for m in self.mem]) if self.mem else np.zeros((0, 0), np.float32)
        self.reload()

    def reload(self):
        try:
            m = self.path.stat().st_mtime_ns
            if m == self.mtime:
                return
            c = json.loads(self.path.read_text())
            g = self.fixed or c.get("practice")
            self.mtime, self.goal = m, self.resolve(c, g) if g else None
        except (OSError, ValueError, KeyError, TypeError) as e:
            self.log(-1, "reload_failed", error=str(e)[:200])
            return
        self.log(-1, "goal", goal=None if self.goal is None else {k: v for k, v in self.goal.items() if k != "pads"})

    def resolve(self, c, g):
        _, wps, _, _ = load(self.path, self.names, self.factors)
        e, rel = int(g["entity"]), str(g.get("relation") or "on_top")
        j = next((k for k, w in enumerate(wps) if w["entity"] == e and w["on"] == ON.get(rel, w["on"])), None)
        at = next((k for k, w in enumerate(wps) if w["id"] == g.get("at")), j - 1 if j else None)
        pads = wps[at]["pads"] if at is not None and wps[at]["pads"] is not None else program([{"stick": "none", "ticks": 2}, {"stick": "up", "tilt": "half", "buttons": self.names[:1], "ticks": 3}, {"stick": "none", "ticks": 12}], self.names, self.factors)
        ents = {int(x["id"]): x for x in c.get("entities") or []}
        who = next((x["phrase"] for x in ents.values() if x.get("kind") == "avatar"), "")
        return {"entity": e, "relation": rel, "until": int(g.get("until") or 3), "radius": float(g.get("radius") or RADIUS), "at": None if at is None else wps[at]["id"], "next": None if j is None else wps[j]["id"], "pads": pads,
                "expect": str(g.get("expect") or (wps[at]["expect"] if at is not None else "")), "phrase": str(ents.get(e, {}).get("phrase", "the named object")), "who": who, "spot": f"{e}:{rel}"}

    def engaged(self):
        return self.mode != IDLE

    def log(self, i, kind, **kw):
        self.counts[kind] += 1
        with open(self.run / "practice" / "log.jsonl", "a") as fh:
            fh.write(json.dumps({"kind": kind, "tick": int(self.tick), "env": int(i)} | kw) + "\n")

    def event(self, r, verdict, **kw):
        self.counts["v_" + verdict] += 1
        with open(self.run / "events.jsonl", "a") as fh:
            fh.write(json.dumps({"tick": int(r["ticks"][-1]), "seen": int(self.tick), "env": int(r["env"]), "kind": "attempt", "verdict": verdict} | {k: v for k, v in r.items() if k not in ("shots", "text", "sig", "env")} | kw) + "\n")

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

    def target(self, i, e, a, tok):
        best = (None, None, None, False)
        if e is None:
            return best
        m = (e[:, ID] == self.goal["entity"]) & (e[:, EVIS] > 0.5) & (e[:, EW] > 0) & (e[:, EH] > 0)
        for k in np.flatnonzero(m)[np.argsort(-e[m, ECONF])]:
            b = e[k, EX:EH + 1].copy()
            if a is not None and cover(b, a) > OVER:
                continue
            key = (int(k), int(round(self.tick - e[k, EAGE])))
            if key in self.no[i]:
                continue
            s = signature(tok, b) if tok is not None else None
            if key in self.yes[i]:
                return b, s, key, True
            v = self.recall(s)
            if v is not None:
                (self.yes if v else self.no)[i].add(key)
                self.counts["identify_memory_" + ("yes" if v else "no")] += 1
                self.log(i, "identify", how="memory", track=list(key), box=[round(float(x), 1) for x in b], answer=v, verdict=v, cost=None)
                if v:
                    return b, s, key, True
                continue
            if best[0] is None:
                best = (b, s, key, False)
        return best

    def identify(self, i, tick, frame, b, s, key):
        if tick - self.idat[i] < IDEVERY or any(r["env"] == i for r in self.idq) or any(r["env"] == i and r.get("kind") == "identify" for r in self.wait.values()):
            return
        g, box = self.goal, [round(float(x), 1) for x in b]
        t1, old = self.ring[i][0] if self.ring[i] else (tick, np.array(frame))
        self.idq.append({"kind": "identify", "mid": f"{i}:i:{tick}", "env": int(i), "tick": int(tick), "ticks": [int(t1), int(tick)], "track": list(key), "box": box, "sig": s, "visit": int(self.visit[i]), "hw": list(np.shape(frame)[:2]),
                         "shots": [old, marked(frame, b)], "text": IDENT.format(who=f" (the player's character is {g['who']})" if g["who"] else "", phrase=g["phrase"])})
        self.log(i, "identify_ask", track=list(key), box=box)

    def threat(self, i, e, a):
        ids, d = np.zeros(SLOTS), np.full(SLOTS, np.nan)
        if e is not None and a is not None:
            m = (e[:, CLS] == ENEMY) & (e[:, EVIS] > 0.5) & (e[:, EW] > 0) & (e[:, EH] > 0)
            ids[m], d[m] = e[m, ID], np.hypot(e[m, EX] - a[0], e[m, EY] - a[1])
            if m.any():
                k = np.flatnonzero(m)[np.nanargmin(d[m])]
                self.enemy[i], self.enat[i] = e[k, EX:EY + 1].copy(), self.tick
        self.dh[i].append((ids, d))
        if len(self.dh[i]) <= CALM:
            self.calm[i] += 1
            return None
        oi, od = self.dh[i][0]
        with np.errstate(invalid="ignore"):
            toward = (ids == oi) & (ids > 0) & (d < od - STEP)
        self.calm[i] = 0 if toward.any() else self.calm[i] + 1
        close = [k for k in np.flatnonzero(toward) if gap(a, e[k, EX:EH + 1]) <= NEARH * a[3]]
        return e[min(close, key=lambda k: d[k]), EX:EY + 1].copy() if close else None

    def away(self, p, src, hw, ah):
        v = np.asarray(p, float) - np.asarray(src, float)
        n = np.linalg.norm(v)
        v = v / n if n > 1e-3 else np.array([0.0, 1.0])
        H, W = hw
        for u in (v, np.array([v[1], -v[0]]), np.array([-v[1], v[0]])):
            q = np.clip(np.asarray(p, float) + u * BACKH * ah, 0, [W - 1, H - 1])
            if np.linalg.norm(q - p) >= ah:
                break
        return ("goal", float(q[0]), float(q[1]))

    def pending(self, i):
        return any(r["env"] == i for r in self.queue) or any(r["env"] == i and r.get("kind") != "identify" for r in self.wait.values())

    def step(self, tick, ent, foot, inside, frames, hurt, dead, busy, tok=None, jpgs=None):
        self.tick = tick
        if tick % 600 == 0:
            self.reload()
        out = [None] * self.n
        self.heard(out)
        self.send()
        g = self.goal
        for i in range(self.n):
            if dead[i] or not inside[i] or g is None:
                if self.mode[i] != IDLE:
                    self.off(i, "death" if dead[i] else "left" if not inside[i] else "withdrawn")
                if self.wins[i] or self.done[i] or self.seen[i] or self.prev[i] is not None:
                    self.visit[i] += 1
                self.done[i], self.wins[i] = self.done[i] and not dead[i] and bool(inside[i]), 0
                self.own[i] &= g is not None
                self.seen[i], self.calm[i], self.prev[i], self.hit[i], self.track[i] = 0, 0, None, False, None
                for q in (self.dh, self.yes, self.no, self.ring):
                    q[i].clear()
                self.film(i)
                continue
            self.ring[i].append((tick, np.array(frames[i])))
            e = None if ent is None else ent[i]
            a, feet, ground = avatar(e, foot[i])
            b, s, key, ok = self.target(i, e, a, None if tok is None else tok[i])
            self.seen[i] = self.seen[i] + 1 if b is not None else 0
            if self.seen[i] >= VERIFY and ok:
                self.box[i], self.boxat[i], self.sig[i], self.track[i] = b, tick, s, key
            if self.mode[i] != IDLE:
                self.counts["ticks_engaged"] += 1
                self.counts["ticks_unconfirmed"] += self.track[i] not in self.yes[i]
            reach = a is not None and b is not None and self.seen[i] >= VERIFY and gap(a, b) <= g["radius"] * max(b[2], b[3])
            if reach and not ok and not self.done[i]:
                self.identify(i, tick, frames[i], b, s, key)
            near = self.threat(i, e, a)
            if self.own[i] and jpgs is not None:
                self.reel[i].append((tick, jpgs[i], int(self.mode[i])))
                if len(self.reel[i]) >= REEL:
                    self.film(i)
            if out[i] is not None:
                continue
            m = self.mode[i]
            if m == IDLE:
                if self.done[i] or tick < self.cool[i] or busy[i] or not (reach and ok):
                    continue
                self.mode[i], self.since[i], self.act[i], self.blind[i], self.life[i], m = APPROACH, tick, tick, 0, self.life[i] + 1, APPROACH
                self.blinds[i] = []
                self.log(i, "on", gap=round(gap(a, b), 1), box=[round(float(x), 1) for x in b], spot=g["spot"], resume=bool(self.own[i]), life=int(self.life[i]), track=list(key))
                self.own[i] = True
            hw = np.shape(frames[i])[:2]
            p = feet if feet is not None else None if a is None else np.array([a[0], a[1] + a[3] / 2])
            ah = a[3] if a is not None else 24.0
            if hurt[i]:
                if m == ATTEMPT and self.cur[i] is not None:
                    self.event(self.cur[i], "hit")
                    self.cur[i], out[i] = None, ("clear",)
                self.hit[i] = True
                self.mode[i], self.since[i] = BACK, tick
                self.log(i, "back", why="hit")
                continue
            if m == ATTEMPT:
                self.shoot(i, tick, frames[i])
                continue
            if near is not None and p is not None:
                if m != BACK or tick - self.since[i] >= BACKT:
                    self.log(i, "back", why="approach", enemy=[round(float(x), 1) for x in near])
                self.mode[i], self.since[i], out[i] = BACK, tick, self.away(p, near, hw, ah)
                continue
            if m == BACK:
                if tick - self.since[i] < BACKT and p is not None:
                    src = self.enemy[i] if tick - self.enat[i] <= 30 else self.box[i][:2] if self.box[i] is not None else p - np.array([0.0, 1.0])
                    out[i] = self.away(p, src, hw, ah)
                    continue
                self.mode[i], self.since[i] = APPROACH, tick
            if tick - self.boxat[i] > LOST or tick - self.act[i] > SLOW:
                why = "lost" if tick - self.boxat[i] > LOST else "slow"
                self.off(i, why)
                self.cool[i] = tick + (20 if why == "lost" else 300)
                continue
            bx = self.box[i]
            top = a is not None and contact(a, feet, ground, bx, "top")[0]
            if top and self.pending(i):
                if self.boxat[i] == tick:
                    out[i] = ("goal",) + aim(bx, "top")
                continue
            x, y = aim(bx, "near")
            if feet is not None and ground and not busy[i] and not top and self.calm[i] >= CALM and np.hypot(feet[0] - x, feet[1] - y) <= max(REACH, bx[2] / 2):
                out[i] = ("pads", self.attempt(i, tick, frames[i], bx, feet))
                self.shoot(i, tick, frames[i])
            elif self.boxat[i] == tick:
                out[i] = ("goal", float(x), float(y))
        return out

    def off(self, i, why):
        if self.mode[i] == ATTEMPT and self.cur[i] is not None:
            self.event(self.cur[i], why)
        self.log(i, "off", why=why, wins=int(self.wins[i]), life=int(self.life[i]))
        self.mode[i], self.cur[i] = IDLE, None

    def pick(self, i, b, feet):
        g = self.goal
        n = self.tries.get(f"{i}:{g['spot']}", 0)
        if n <= FIRST:
            return "p", 0, g["pads"], 0, None
        cands = {"p": g["pads"]}
        x, y = aim(b, ON.get(g["relation"], "near"))
        if self.hands is not None:
            futs, pix = self.hands(i, x, y)
            d0 = float(np.hypot(feet[0] - x, feet[1] - y))
            dmin = np.hypot(pix[..., 0] - x, pix[..., 1] - y).min(1)
            cands |= {int(k): futs[k] for k in np.flatnonzero(dmin < d0 - max(4.0, 0.25 * min(b[2], b[3])))}
        keys = [(f, o) for f in cands for o in OFFSETS]
        tab = self.table.get(g["spot"], {})
        val = np.array([tab[f"{f}:{o}"][1] / tab[f"{f}:{o}"][0] if tab.get(f"{f}:{o}", [0])[0] else 0.0 for f, o in keys])
        greedy = self.rng.random() >= EPS
        pool = np.flatnonzero(val == val.max()) if greedy else np.arange(len(keys))
        f, o = keys[int(self.rng.choice(pool))]
        return f, o, cands[f], len(cands) - 1, "greedy" if greedy else "explore"

    def attempt(self, i, tick, frame, b, feet):
        g = self.goal
        key = f"{i}:{g['spot']}"
        self.tries[key] = self.tries.get(key, 0) + 1
        f, o, chunk, k, how = self.pick(i, b, feet)
        wait = np.zeros((o, len(self.factors)), np.int64)
        wait[:, 0] = self.factors[0] // 2
        pads = np.concatenate([wait, np.asarray(chunk, np.int64)])
        t0 = tick + o
        self.cur[i] = {"mid": f"{i}:a:{tick}", "env": int(i), "spot": g["spot"], "n": self.tries[key], "key": f"{f}:{o}", "family": f, "offset": int(o), "eligible": int(k), "how": how, "t0": int(t0), "len": len(pads),
                       "ticks": [int(t0 + s) for s in SHOTS], "shots": [], "track": list(self.track[i]), "life": int(self.life[i]), "visit": int(self.visit[i]), "prev": self.prev[i], "after_hit": bool(self.hit[i]), "calm": int(self.calm[i]), "sig": self.sig[i],
                       "box": [round(float(x), 1) for x in b], "feet": [round(float(x), 1) for x in feet],
                       "text": JUDGE.format(who=f" ({g['who']})" if g["who"] else "", expect=g["expect"], phrase=g["phrase"], rel=RELS.get(g["relation"], RELS["on_top"])), "until": g["until"], "next": g["next"]}
        self.prev[i], self.hit[i], self.act[i] = self.cur[i]["mid"], False, tick
        self.mode[i], self.since[i] = ATTEMPT, tick
        self.counts["attempts"] += 1
        self.counts["attempts_" + ("program" if f == "p" else "pool")] += 1
        self.save()
        return pads

    def shoot(self, i, tick, frame):
        r = self.cur[i]
        if len(r["shots"]) < len(SHOTS) and tick >= r["ticks"][len(r["shots"])]:
            r["shots"].append(np.array(frame))
        if len(r["shots"]) < len(SHOTS):
            return
        np.savez_compressed(self.run / "practice" / "shots" / f"{r['mid'].replace(':', '_')}.npz", frames=np.stack(r["shots"]), ticks=np.array(r["ticks"]))
        self.queue.append(r)
        self.cur[i], self.mode[i], self.since[i] = None, APPROACH, tick
        self.send()

    def send(self):
        left = []
        for r in self.queue:
            late = self.tick - r["ticks"][-1]
            if late % 10 == 0 and self.judge.ask("attempt", r["mid"], r["env"], self.tick, list(r["shots"]), r["text"], schema=SCHEMA):
                self.wait[r["mid"]] = r
                self.counts["asks"] += 1
            elif late >= HOLDCAP:
                self.event(r, "skip")
            else:
                left.append(r)
        self.queue, left, room = left, [], getattr(self.judge, "room", lambda kind: None)
        for r in self.idq:
            if self.tick - r["tick"] > STALE:
                self.log(r["env"], "identify_skip", track=r["track"], asked=r["tick"])
            elif not room("identify") and self.judge.ask("identify", r["mid"], r["env"], self.tick, r["shots"], r["text"], schema=ISCHEMA):
                self.wait[r["mid"]], self.idat[r["env"]] = r, self.tick
                self.counts["identify_calls"] += 1
                np.savez_compressed(self.run / "practice" / "shots" / f"{r['mid'].replace(':', '_')}.npz", frames=np.stack(r["shots"]), ticks=np.array(r["ticks"]))
            else:
                left.append(r)
        self.idq = left

    def told(self, r):
        i, a = r["env"], self.judge.answers.pop(r["mid"], None)
        cost = getattr(self.judge, "took", {}).pop(r["mid"], None)
        v, here = identity(a, r["box"], r["hw"]), r["visit"] == self.visit[i]
        if v is not None:
            self.remember(r["sig"], v)
            if here:
                (self.yes if v else self.no)[i].add(tuple(r["track"]))
        self.counts["identify_" + {True: "yes", False: "no", None: "none"}[v]] += 1
        self.log(i, "identify", how="call", mid=r["mid"], asked=r["tick"], track=r["track"], box=r["box"], answer=a, verdict=v, late=not here, cost={"secs": cost})
        self.save()

    def heard(self, out):
        for mid, _, _ in self.judge.verdicts(("attempt", "identify")):
            r = self.wait.pop(mid, None)
            if r is None:
                continue
            if r.get("kind") == "identify":
                self.told(r)
                continue
            i, a = r["env"], self.judge.answers.pop(mid, None) or {}
            v = "none" if "target_visible" not in a else "invisible" if not a["target_visible"] else "landed" if a.get("landed") else "miss"
            if v in ("landed", "miss"):
                c = self.table.setdefault(r["spot"], {}).setdefault(r["key"], [0, 0])
                c[0], c[1] = c[0] + 1, c[1] + (v == "landed")
            mine, here = r["life"] == self.life[i], r["visit"] == self.visit[i]
            if v == "landed":
                self.marks.append((i, max(self.tick - r["ticks"][-1], 0)))
                self.wins[i] += here
            if mine and v != "none":
                self.blind[i] = self.blind[i] + 1 if v == "invisible" else 0
                self.blinds[i] = self.blinds[i] + [r["sig"]] if v == "invisible" else []
            self.event(r, v, answer=a, wins=int(self.wins[i]), late=not (mine and here))
            self.save()
            if not (mine and here):
                continue
            if v == "landed" and self.wins[i] >= r["until"] and self.mode[i] != IDLE:
                if self.cur[i] is not None:
                    self.event(self.cur[i], "cut")
                    self.cur[i] = None
                self.done[i] = True
                self.off(i, "done")
                out[i] = ("done", r["next"])
                with open(self.run / "events.jsonl", "a") as fh:
                    fh.write(json.dumps({"tick": int(self.tick), "env": int(i), "kind": "practice_done", "spot": r["spot"], "wins": int(self.wins[i]), "tries": int(r["n"])}) + "\n")
            elif self.blind[i] >= BLIND:
                new = [s for s in self.blinds[i] if s is not None]
                for s in new:
                    self.remember(s, False)
                self.yes[i].discard(tuple(r["track"]))
                self.no[i].add(tuple(r["track"]))
                self.log(i, "practice_false_target", what="remember", n=len(new), memory=len(self.mem), box=r["box"], track=r["track"])
                self.blinds[i], self.blind[i] = [], 0
                if self.mode[i] != IDLE:
                    self.off(i, "false")
                self.save()

    def film(self, i):
        if not self.reel[i]:
            return
        r, self.reel[i] = self.reel[i], []
        jp = [x[1] for x in r]
        np.savez(self.run / "practice" / "film" / f"b{i:02d}_{r[0][0]:08d}.npz", tick=np.array([x[0] for x in r], np.int64), mode=np.array([x[2] for x in r], np.int8),
                 jpg=np.frombuffer(b"".join(jp), np.uint8), off=np.cumsum([0] + [len(x) for x in jp]))

    def save(self):
        p = self.run / "practice" / "state.json"
        p.with_suffix(".tmp").write_text(json.dumps({"table": self.table, "tries": self.tries, "mem": [[[round(float(x), 4) for x in s], ok, k] for s, ok, k in self.mem]}))
        p.with_suffix(".tmp").replace(p)

    def close(self):
        for i in range(self.n):
            self.film(i)
        self.save()

    def stats(self):
        return {"practice_" + k: int(v) for k, v in self.counts.items()} | {"practice_now": int(self.engaged().sum()), "practice_own": int(self.own.sum()), "practice_wait": len(self.wait) + len(self.queue),
                                                                            "practice_mem_yes": sum(m[2] for m in self.mem if m[1]), "practice_mem_no": sum(m[2] for m in self.mem if not m[1]), "practice_mem": len(self.mem)}
