import collections
import json
from pathlib import Path

import numpy as np

from couch.agent.chain import aim, avatar, gap, load, pick
from couch.agent.player import program

RELS = {"on_top": "standing on top of the named object (supported by it, feet on its top surface), not beside, behind or in front of it and not in the air above it",
        "touching": "touching the named object", "near": "standing right next to the named object", "inside": "inside the named object", "away_from": "far away from the named object"}
MISS = ("none", "beside_left", "beside_right", "behind", "short", "over", "unknown")
JUDGE = ("These are three frames of a video game in time order: frame 1 just before the player's character{who} started an attempt, frame 2 half a second after its jump or button press, "
         "frame 3 two seconds after it. The attempt: \"{expect}\". The named object is: \"{phrase}\". First, visible: is the named object itself visible in frame 1 or frame 3? A different "
         "object (a platform, block, pillar, bar, rock, tree, fence or wall) is not it; say false if you cannot point to it. In seen, say in one line what the character does. Then landed: "
         "in frame 3, is the character {rel}? Then miss: if landed is false, where the character is in frame 3 relative to the named object, as seen on screen: beside_left or beside_right "
         "(to its left or right), short (in front of it, it did not reach it), over (it went over the top and came down past it), behind (on its far side), or unknown; none if landed is true. "
         "If visible is false, landed is false and miss is unknown.")
SCHEMA = {"type": "object", "properties": {"visible": {"type": "boolean"}, "seen": {"type": "string", "maxLength": 240}, "landed": {"type": "boolean"}, "miss": {"type": "string", "enum": list(MISS)}},
          "required": ["visible", "seen", "landed", "miss"], "additionalProperties": False}
TIMING, TURN, RUNUP = (-10, -5, 0, 5, 10), (-2, -1, 0, 1, 2), (0, 5, 10, 15, 20)
ARMS = np.array([(t, d, r) for t in TIMING for d in TURN for r in RUNUP])
G = ARMS / np.array([5.0, 1.0, 5.0])
DEFAULT = int(np.flatnonzero((ARMS == 0).all(1))[0])
BIAS = {"short": (1, 0, 1), "over": (-1, 0, -1), "behind": (-1, 0, 0), "beside_left": (0, 1, 0), "beside_right": (0, -1, 0)}
A0, B0, SIG, LAM, NEAR, FIRST = 0.2, 1.0, 0.7, 1.0, 1.75, 2
IDLE, APPROACH, ATTEMPT, WAIT, RECOVER = range(5)
VERIFY, RADIUS, REACH, OVER, LOST, SLOW, WAITCAP, HOLDCAP, RECOVERY, BLIND, COOL = 2, 6.0, 12.0, 0.5, 50, 400, 150, 300, 15, 2, 600
AFTER = (5, 20)
ON = {"on_top": "top", "touching": "side", "near": "near"}


def ring(c, k):
    dy, dx = (v - 2 for v in divmod(int(c), 5))
    r = max(abs(dy), abs(dx))
    if not r or not k:
        return int(c)
    cells = sorted(((a, b) for a in range(-r, r + 1) for b in range(-r, r + 1) if max(abs(a), abs(b)) == r), key=lambda p: np.arctan2(p[1], p[0]) % (2 * np.pi))
    a, b = cells[(cells.index((dy, dx)) + k) % len(cells)]
    return 12 + 5 * a + b


def full(c):
    dy, dx = (v - 2 for v in divmod(int(c), 5))
    r = max(abs(dy), abs(dx))
    return 22 if not r else 12 + 5 * int(round(2 * dy / r)) + int(round(2 * dx / r))


def chunk(pads, t, d, r):
    p = np.array(pads, np.int64)
    p[:, 0] = [ring(c, d) for c in p[:, 0]]
    on = p[:, 1:].any(1)
    k = int(np.argmax(on)) if on.any() else len(p)
    f = full(next((c for c in p[:, 0] if c != 12), ring(22, d)))
    run = np.zeros((2 * r, p.shape[1]), np.int64)
    run[:r, 0], run[r:, 0] = 24 - f, f
    p, k = np.concatenate([run, p]), k + 2 * r
    if t > 0:
        move = np.zeros((t, p.shape[1]), np.int64)
        move[:, 0] = p[k, 0] if k < len(p) and p[k, 0] != 12 else f
        return np.concatenate([p[:k], move, p[k:]]), k + t
    c = min(-t, k)
    return np.concatenate([p[:k - c], p[k:]]), k - c


def choose(hist, rng):
    if len(hist) < FIRST:
        return DEFAULT
    a, b = np.full(len(ARMS), A0), np.full(len(ARMS), B0)
    for k, ok, _ in hist:
        w = np.exp(-((G - G[k]) ** 2).sum(1) / (2 * SIG ** 2))
        a, b = a + w * ok, b + w * (1 - ok)
    k, ok, miss = hist[-1]
    if ok:
        return int(k)
    wins = [h[0] for h in hist if h[1]]
    c = int(max(wins, key=lambda j: a[j] / (a[j] + b[j]))) if wins else int(k)
    dl = G - G[c]
    n = np.linalg.norm(dl, axis=1)
    th = rng.beta(a, b)
    v = np.array(BIAS.get(miss, (0, 0, 0)), float)
    if v.any():
        th = th + LAM * np.clip(dl @ v / np.maximum(n, 1e-9) / np.linalg.norm(v), 0, None) * np.exp(-(n - 1) ** 2 / 2)
    return int(np.argmax(np.where(n <= NEAR, th, -np.inf)))


def cover(b, a):
    w = min(b[0] + b[2] / 2, a[0] + a[2] / 2) - max(b[0] - b[2] / 2, a[0] - a[2] / 2)
    h = min(b[1] + b[3] / 2, a[1] + a[3] / 2) - max(b[1] - b[3] / 2, a[1] - a[3] / 2)
    return max(w, 0) * max(h, 0) / max(b[2] * b[3], 1e-6)


def parse(spec):
    if spec in ("", "1", "chain"):
        return None
    kv = dict(x.split("=", 1) for x in spec.split(","))
    return {k: v if k in ("relation", "at", "expect") else float(v) if k == "radius" else int(v) for k, v in kv.items()}


class Practice:
    def __init__(self, run, n, chain, judge, names, factors, spec="chain", seed=0):
        self.run, self.n, self.path, self.judge, self.names, self.factors, self.fixed = Path(run), n, Path(chain), judge, list(names), list(factors), parse(spec)
        (self.run / "practice" / "shots").mkdir(parents=True, exist_ok=True)
        self.rng, self.goal, self.mtime, self.tick = np.random.default_rng(seed + 53), None, None, 0
        self.mode, self.since, self.seen, self.cool, self.boxat = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.full(n, -10 ** 9)
        self.box, self.cur, self.wins, self.blind, self.fails, self.done = [None] * n, [None] * n, np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
        self.hist, self.tries, self.queue, self.wait, self.marks, self.counts = {}, {}, [], {}, [], collections.Counter()
        state = self.run / "practice" / "state.json"
        if state.exists():
            s = json.loads(state.read_text())
            self.hist, self.tries = s["hist"], s["tries"]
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

    def still(self):
        return (self.mode == WAIT) | (self.mode == RECOVER)

    def log(self, i, kind, **kw):
        self.counts[kind] += 1
        with open(self.run / "practice" / "log.jsonl", "a") as fh:
            fh.write(json.dumps({"kind": kind, "tick": int(self.tick), "env": int(i)} | kw) + "\n")

    def event(self, r, verdict, **kw):
        self.counts["v_" + verdict] += 1
        with open(self.run / "events.jsonl", "a") as fh:
            fh.write(json.dumps({"tick": int(r["ticks"][-1]), "seen": int(self.tick), "env": int(r["env"]), "kind": "attempt", "mid": r["mid"], "spot": r["spot"], "n": r["n"], "arm": int(r["arm"]),
                                 "params": r["params"], "t0": r["t0"], "press": r["press"], "ticks": r["ticks"], "verdict": verdict} | kw) + "\n")

    def step(self, tick, ent, foot, inside, frames, hurt, dead, busy):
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
                self.done[i] &= g is not None and not dead[i] and bool(inside[i])
                self.fails[i] *= g is not None and not dead[i] and bool(inside[i])
                continue
            e = None if ent is None else ent[i]
            b = None if e is None else pick(e, g["entity"])
            a, feet, ground = avatar(e, foot[i])
            self.seen[i] = self.seen[i] + 1 if b is not None and (a is None or cover(b, a) <= OVER) else 0
            if self.seen[i] >= VERIFY:
                self.box[i], self.boxat[i] = b, tick
            if out[i] is not None:
                continue
            m = self.mode[i]
            if m == IDLE:
                if self.done[i] or tick < self.cool[i] or busy[i] or self.seen[i] < VERIFY or a is None or gap(a, b) > g["radius"] * max(b[2], b[3]):
                    continue
                self.mode[i], self.since[i], self.wins[i], self.blind[i], m = APPROACH, tick, 0, 0, APPROACH
                self.log(i, "on", gap=round(gap(a, b), 1), box=[round(float(x), 1) for x in b], spot=g["spot"])
            if hurt[i] and m != RECOVER:
                if m == ATTEMPT:
                    self.event(self.cur[i], "hit")
                    self.cur[i], out[i] = None, ("clear",)
                self.mode[i], self.since[i] = RECOVER, tick
                continue
            if m == RECOVER:
                if tick - self.since[i] >= RECOVERY:
                    self.mode[i], self.since[i] = APPROACH, tick
                continue
            if m == WAIT:
                if tick - self.since[i] > WAITCAP:
                    self.mode[i], self.since[i], self.cur[i] = APPROACH, tick, None
                    self.counts["wait_cap"] += 1
                continue
            if m == ATTEMPT:
                self.shoot(i, tick, frames[i])
                continue
            if tick - self.boxat[i] > LOST or tick - self.since[i] > SLOW:
                why = "lost" if tick - self.boxat[i] > LOST else "slow"
                self.off(i, why)
                self.cool[i] = tick + (50 if why == "lost" else 300)
                continue
            x, y = aim(self.box[i], "near")
            if feet is not None and ground and not busy[i] and np.hypot(feet[0] - x, feet[1] - y) <= max(REACH, self.box[i][2] / 2):
                out[i] = ("pads", self.attempt(i, tick, frames[i]))
            else:
                out[i] = ("goal", float(x), float(y))
        return out

    def off(self, i, why):
        if self.mode[i] == ATTEMPT and self.cur[i] is not None:
            self.event(self.cur[i], why)
        self.log(i, "off", why=why, wins=int(self.wins[i]))
        self.mode[i], self.cur[i] = IDLE, None

    def attempt(self, i, tick, frame):
        g = self.goal
        key = f"{i}:{g['spot']}"
        k = choose(self.hist.setdefault(key, []), self.rng)
        t, d, r = (int(x) for x in ARMS[k])
        pads, press = chunk(g["pads"], t, d, r)
        self.tries[key] = self.tries.get(key, 0) + 1
        self.cur[i] = {"mid": f"{i}:a:{tick}", "env": int(i), "key": key, "spot": g["spot"], "n": self.tries[key], "arm": k, "params": {"timing": t, "turn": d, "runup": r}, "t0": int(tick), "press": int(press),
                       "len": len(pads), "ticks": [int(tick)] + [int(tick + press + x) for x in AFTER], "shots": [np.array(frame)], "text": JUDGE.format(who=f" ({g['who']})" if g["who"] else "", expect=g["expect"], phrase=g["phrase"], rel=RELS.get(g["relation"], RELS["on_top"])),
                       "until": g["until"], "next": g["next"]}
        self.mode[i], self.since[i] = ATTEMPT, tick
        self.counts["attempts"] += 1
        return pads

    def shoot(self, i, tick, frame):
        r = self.cur[i]
        if len(r["shots"]) < 3 and tick >= r["ticks"][len(r["shots"])]:
            r["shots"].append(np.array(frame))
        if len(r["shots"]) < 3:
            return
        np.savez_compressed(self.run / "practice" / "shots" / f"{r['mid'].replace(':', '_')}.npz", frames=np.stack(r["shots"]), ticks=np.array(r["ticks"]))
        self.queue.append(r)
        self.mode[i], self.since[i] = WAIT, tick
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
                if self.cur[r["env"]] is r:
                    self.mode[r["env"]], self.since[r["env"]], self.cur[r["env"]] = APPROACH, self.tick, None
            else:
                left.append(r)
        self.queue = left

    def heard(self, out):
        for mid, _, _ in self.judge.verdicts(("attempt",)):
            r = self.wait.pop(mid, None)
            if r is None:
                continue
            i, a = r["env"], self.judge.answers.pop(mid, None) or {}
            seen, miss = str(a.get("seen", ""))[:240], str(a.get("miss", "unknown"))
            if "visible" not in a:
                verdict = "none"
            elif not a["visible"]:
                verdict = "invisible"
            else:
                verdict = "landed" if a.get("landed") else "miss"
                self.hist.setdefault(r["key"], []).append([int(r["arm"]), int(verdict == "landed"), "none" if verdict == "landed" else miss])
            mine = self.cur[i] is r and self.mode[i] == WAIT
            if verdict == "landed":
                self.marks.append((i, max(self.tick - r["ticks"][-1], 0)))
                self.wins[i] += mine
            self.blind[i] = self.blind[i] + 1 if verdict == "invisible" else 0
            self.fails[i] *= verdict in ("invisible", "none")
            self.event(r, verdict, visible=a.get("visible"), miss=miss, said=seen, wins=int(self.wins[i]), late=not mine)
            self.save()
            if not mine:
                continue
            self.cur[i] = None
            if verdict == "landed" and self.wins[i] >= r["until"]:
                self.done[i] = True
                self.off(i, "done")
                out[i] = ("done", r["next"])
                with open(self.run / "events.jsonl", "a") as fh:
                    fh.write(json.dumps({"tick": int(self.tick), "env": int(i), "kind": "practice_done", "spot": r["spot"], "wins": int(self.wins[i]), "tries": self.tries[r["key"]]}) + "\n")
            elif self.blind[i] >= BLIND:
                self.off(i, "invisible")
                self.cool[i], self.fails[i] = self.tick + COOL * 2 ** min(self.fails[i], 4), self.fails[i] + 1
            else:
                self.mode[i], self.since[i] = APPROACH, self.tick

    def save(self):
        p = self.run / "practice" / "state.json"
        p.with_suffix(".tmp").write_text(json.dumps({"hist": self.hist, "tries": self.tries}))
        p.with_suffix(".tmp").replace(p)

    def stats(self):
        return {"practice_" + k: int(v) for k, v in self.counts.items()} | {"practice_now": int(self.engaged().sum()), "practice_wait": len(self.wait) + len(self.queue)}
