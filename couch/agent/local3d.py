import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from couch.agent.atlas_view import Atlas, frame
from couch.agent.hands3d import PREDICTED, UNKNOWN, blank, wdtype
from couch.agent.map3d import Keyframe, Map, h4, inv
from couch.perception.entities import SLOTS

ID, CLS, EX, EY, EW, EH = range(6)
HARMS = {"hit": "hit", "death": "death", "entry": "arrival", "attempt_ok": "attempt"}


def move(t):
    M = np.eye(4)
    M[:3, 3] = t
    return M


class Source:
    def step(self, tick: int, feet: "(n, 3) px x, px y, visible", shift: "(n, 2) px the camera moved the last feet point", ents: "(n, SLOTS, 11) tracker rows | None",
             cut: "(n,) bool continuity cut or episode end", desc: "(n, D) global image descriptor | None" = None, rgb: "(n, H, W, 3) uint8 | None" = None) -> None:
        raise NotImplementedError

    def __call__(self, tick: int) -> "(n,) hands3d.wdtype records: the window state the hands store for this tick":
        raise NotImplementedError

    def frame(self, i: int) -> "(submap id, (4, 4) window frame -> submap, unc) of body i's current window | None":
        raise NotImplementedError

    def submap(self, i: int) -> "submap id body i is in now (a new one after every cut) | None":
        raise NotImplementedError

    def cam(self, i: int) -> "(3,) this tick's camera centre in the current window frame | None":
        raise NotImplementedError

    def closed(self) -> "[(i, map3d.Keyframe, (3,) avatar feet in the keyframe camera | None)] windows closed since the last call":
        raise NotImplementedError

    def links(self) -> "[(i, tick, window, prev window, (4, 4) window -> prev, unc)] window changes since the last call":
        raise NotImplementedError


class Stub(Source):
    def __init__(self, n, hw, ids, factors, f=None, unc=0.05, grow=0.01, every=5, length=10, link=0.05, grid=8, slots=SLOTS, version="stub-plane-1"):
        self.n, self.H, self.W, self.ids, self.every, self.length, self.link, self.grid, self.version = n, hw[0], hw[1], list(ids), every, length, link, grid, version
        self.f, self.unc, self.grow, self.dt = float(f or hw[1] / 2), unc, grow, wdtype(len(factors), slots)
        self.C, self.F, self.prev = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 2))
        self.k, self.born, self.wt, self.sub = np.full(n, -1, np.int64), np.zeros(n, np.int64), np.full(n, -1, np.int64), [None] * n
        self.hist = [[] for _ in range(n)]
        self.rec, self.tick, self.out, self.chg = blank(self.dt, n), -1, [], []
        yy, xx = np.mgrid[grid // 2:self.H:grid, grid // 2:self.W:grid]
        self.px = np.stack([xx, yy], -1).astype(np.float64)

    def lift(self, p):
        p = np.asarray(p, np.float64)
        return np.concatenate([(p[..., :1] - self.W / 2) / self.f, (p[..., 1:2] - self.H / 2) / self.f, np.ones(p.shape[:-1] + (1,))], -1)

    def step(self, tick, feet, shift, ents, cut, desc=None, rgb=None):
        feet, shift, cut = np.asarray(feet, np.float64), np.asarray(shift, np.float64), np.asarray(cut, bool)
        r, new = blank(self.dt, self.n), cut | np.array([s is None for s in self.sub])
        self.C = np.where(new[:, None], 0.0, self.C + self.lift(feet[:, :2]) - self.lift(self.prev + shift))
        self.prev = feet[:, :2].copy()
        for i in range(self.n):
            if new[i]:
                self.sub[i], self.born[i], self.hist[i], self.wt[i] = f"{self.ids[i]}/s{tick}", tick, [], -1
            self.hist[i] = (self.hist[i] + [self.C[i].copy()])[-self.length:]
            age = tick - self.born[i]
            if age >= self.length - 1 and (age - self.length + 1) % self.every == 0:
                F0, w0 = self.F[i].copy(), self.k[i] if self.wt[i] >= 0 else -1
                self.F[i], self.wt[i], self.k[i] = self.hist[i][0], tick - self.length + 1, self.k[i] + 1
                if w0 >= 0:
                    S = move(self.F[i] - F0)
                    r["pwin"][i], r["S"][i], r["sunc"][i] = w0, S, self.link
                    self.chg.append((i, tick, int(self.k[i]), int(w0), S, self.link))
                self.out.append((i, self.keyframe(i, tick, feet[i], ents, desc, rgb), self.lift(feet[i, :2]) if feet[i, 2] > 0.5 else None))
            if self.wt[i] < 0:
                continue
            u = self.unc + self.grow * (tick - self.wt[i])
            r["win"][i], r["unc"][i] = self.k[i], u
            if feet[i, 2] > 0.5:
                r["xyz"][i], r["status"][i] = self.C[i] + self.lift(feet[i, :2]) - self.F[i], PREDICTED
            if ents is not None:
                for j, e in enumerate(np.asarray(ents[i], np.float64)[:r["eid"].shape[1]]):
                    if e[ID] > 0:
                        r["eid"][i, j], r["eunc"][i, j], r["estatus"][i, j] = int(e[ID]), u, PREDICTED
                        r["exyz"][i, j] = self.C[i] + self.lift([e[EX], e[EY] + e[EH] / 2]) - self.F[i]
        r["tick"], r["t"][:, 1] = tick, time.time()
        self.rec, self.tick = r, tick

    def keyframe(self, i, tick, feet, ents, desc, rgb):
        mask = np.ones(self.px.shape[:2], bool)
        boxes = [(feet[0], feet[1] - 24, 32, 48)] if feet[2] > 0.5 else []
        boxes += [(e[EX], e[EY], e[EW], e[EH]) for e in (np.asarray(ents[i], np.float64) if ents is not None else ()) if e[ID] > 0]
        for x, y, w, h in boxes:
            mask &= ~((np.abs(self.px[..., 0] - x) <= w / 2) & (np.abs(self.px[..., 1] - y) <= h / 2))
        g = self.grid
        return Keyframe(kid=f"{self.ids[i]}/{tick}", instance=self.ids[i].rsplit("/", 1)[0], body=self.ids[i], tick=int(tick), submap=self.sub[i], T=move(self.C[i]),
                        points=self.lift(self.px), conf=np.ones(self.px.shape[:2]), mask_static=mask, unc=float(self.unc + self.grow * (tick - self.born[i])),
                        times={"capture": None, "publish": time.time()}, model_version=self.version, desc=None if desc is None else np.asarray(desc[i], np.float32),
                        rgb=None if rgb is None else np.ascontiguousarray(np.asarray(rgb[i])[g // 2::g, g // 2::g][:self.px.shape[0], :self.px.shape[1]]))

    def __call__(self, tick):
        if tick != self.tick:
            r = blank(self.dt, self.n)
            r["tick"] = tick
            return r
        return self.rec.copy()

    def frame(self, i):
        return None if self.wt[i] < 0 else (self.sub[i], move(self.F[i]), float(self.unc + self.grow * (self.tick - self.wt[i])))

    def submap(self, i):
        return self.sub[i]

    def cam(self, i):
        return None if self.wt[i] < 0 else self.C[i] - self.F[i]

    def closed(self):
        out, self.out = self.out, []
        return out

    def links(self):
        out, self.chg = self.chg, []
        return out


def derange(keys, seed):
    keys = sorted(keys)
    if len(keys) < 2:
        return {}
    o = np.random.default_rng(seed).permutation(len(keys))
    return {keys[o[k]]: keys[o[(k + 1) % len(keys)]] for k in range(len(keys))}


def shuffle(m, seed):
    g, groups = m.graph(), defaultdict(list)
    for p in m.places():
        k = g["kf"].get(p["anchor"]["kid"])
        if k is not None:
            groups[(k["instance"], p["scene"])].append(p["pid"])
    out = {}
    for (inst, sc), pids in sorted(groups.items()):
        out |= derange(pids, [seed, *map(ord, f"{inst}|{sc}")])
    return out


class World:
    def __init__(self, run, n, arms, source, root, ids, hands=None, store=None, hz=10.0, every=0.0, log=True, thinker=False, seed=0, cos=0.9, extent=0.05,
                 horizon=200, age=(30.0, 120.0), film=20, save=300.0, dev="cpu", fit=None):
        self.run, self.n, self.arms, self.src, self.hands, self.store, self.ids = Path(run), n, list(arms), source, hands, store, list(ids)
        self.hz, self.every, self.log, self.thinker, self.seed, self.cos, self.extent, self.horizon = hz, every, log, thinker, seed, cos, extent, horizon
        self.age, self.film, self.save_every, self.dev, self.root, self.fit = (int(age[0] * hz), int(age[1] * hz)), film, save, dev, Path(root), fit
        self.maps, self.perm, self.atlas = {}, {}, {}
        for arm in sorted(set(self.arms) - {"J"}):
            p = self.root / arm
            self.maps[arm] = Map.load(p) if (p / "state.json").exists() else Map(arm, stride=2, tick_s=1 / hz)
            self.perm[arm] = shuffle(self.maps[arm], seed) if arm == "S" else {}
            self.atlas[arm] = Atlas(self.maps[arm], self.ids, load=frame)
            (p / "frames").mkdir(parents=True, exist_ok=True)
        self.kf, self.me, self.mine, self.desc = {}, {}, [[] for _ in range(n)], {arm: [np.zeros((0, 1), np.float32), []] for arm in self.maps}
        for arm, m in self.maps.items():
            for kid, e in m.graph()["kf"].items():
                self.kf[kid] = (e["submap"], h4(e["T"]), float(e["unc"]), e["body"], int(e["tick"]))
        self.aimw, self.trial, self.busy, self.next = [None] * n, [None] * n, np.full(n, -1), np.zeros(n, np.int64)
        self.last, self.jpg, self.jsub, self.oat, self.pairs, self.rng = [None] * n, np.full(n, -10 ** 9), [None] * n, np.zeros(n, np.int64), set(), np.random.default_rng(seed + 53)
        self.count = defaultdict(int)
        self.saved, self.tick = time.time(), 0
        self.fh = {k: open(self.run / f"{k}.jsonl", "a") for k in ("goal3d", "local3d")} if log else {}

    def arm(self, i):
        return self.maps.get(self.arms[i])

    def write(self, kind, row):
        if kind in self.fh:
            self.fh[kind].write(json.dumps(row) + "\n")

    def xp(self, kind, i, **kw):
        with open(self.run / "experiments.jsonl", "a") as fh:
            fh.write(json.dumps({"kind": kind, "env": int(i), "tick": int(self.tick)} | kw, default=str) + "\n")

    def step(self, tick, feet, shift, ents, cut, desc=None, rgb=None, jpgs=None):
        self.tick = tick
        self.busy[(self.busy >= 0) & (tick - self.busy >= self.horizon)] = -1
        self.src.step(tick, feet, shift, ents, cut, desc, rgb)
        for i in np.flatnonzero(cut):
            if self.trial[i] is not None:
                self.xp("goal3_cut", i, trial=self.trial[i]["trial"])
            m, sub = self.arm(i), self.src.submap(i)
            if m is not None and sub is not None:
                m.add({"kind": "cut", "body": self.ids[i], "tick": int(tick), "submap": sub})
                self.count["cuts"] += 1
        for i, k, off in self.src.closed():
            self.keyframe(i, k, off, jpgs)
        for i, t, w, p, S, u in self.src.links():
            self.write("local3d", {"kind": "link3d", "body": int(i), "tick": int(t), "window": w, "prev": p, "S": S.tolist(), "unc": u})
        rec = self.src(tick)
        for i in range(self.n):
            self.resolve(i, rec[i])
            if self.log and rec["win"][i] >= 0:
                c, g = self.src.cam(i), self.trial[i]
                self.write("local3d", dict(kind="local3d", body=i, tick=int(tick), window=int(rec["win"][i]), status="prediction" if rec["status"][i] == PREDICTED else "measurement" if rec["status"][i] else "unknown",
                                           cam=None if c is None else np.asarray(c).tolist(), self=None if rec["status"][i] == UNKNOWN else rec["xyz"][i].tolist(),
                                           ents={str(int(e)): x.tolist() for e, x, s in zip(rec["eid"][i], rec["exyz"][i], rec["estatus"][i]) if e >= 0 and s},
                                           goal=None if g is None or self.aimw[i] is None else {"trial": g["trial"], "xyz": self.aimw[i].tolist()},
                                           times={"capture": None, "publish": float(rec["t"][i, 1]), "decision": time.time()}))
        if time.time() - self.saved >= self.save_every:
            self.save()

    def keyframe(self, i, k, off, jpgs):
        m = self.arm(i)
        if jpgs is not None and m is not None and (k.tick - self.jpg[i] >= self.film or self.jsub[i] != k.submap):
            p = self.root / self.arms[i] / "frames" / f"{i}_{k.tick}.jpg"
            p.write_bytes(jpgs[i])
            k.frame_ref, self.jpg[i], self.jsub[i] = str(p), k.tick, k.submap
        self.kf[k.kid] = (k.submap, h4(k.T), float(k.unc), k.body, int(k.tick))
        self.mine[i] = [x for x in self.mine[i] if x[1] >= k.tick - self.age[1]] + [(k.kid, k.tick, k.submap)]
        if off is not None:
            self.me[k.kid] = off
        self.last[i] = k.kid
        if m is None:
            return
        m.add_keyframe(k)
        self.count["keyframes"] += 1
        if off is not None:
            m.observe_self(k.body, k.instance, k.tick, {"kid": k.kid, "offset": off.tolist()}, unc=k.unc, status="prediction")
        if k.desc is None:
            return
        d = (k.desc / max(float(np.linalg.norm(k.desc)), 1e-12)).astype(np.float32)
        D, who = self.desc[self.arms[i]]
        if D.shape[1] != len(d) or len(who) == len(D):
            D = self.desc[self.arms[i]][0] = np.concatenate([D if D.shape[1] == len(d) else np.zeros((0, len(d)), np.float32), np.zeros((max(256, len(who)), len(d)), np.float32)])
        if who:
            c = D[:len(who)] @ d
            other = np.array([b != k.body for b, _, _ in who])
            if other.any():
                j = int(np.argmax(np.where(other, c, -np.inf)))
                b, kid, sub = who[j]
                if c[j] >= self.cos and (sub, k.submap) not in self.pairs:
                    self.pairs.add((sub, k.submap))
                    m.add({"kind": "constraint_add", "id": f"{k.kid}/c", "submap_a": sub, "submap_b": k.submap, "S_ab": np.eye(4), "unc": 1e6,
                           "evidence": {"kids": [kid, k.kid], "residual": None, "n_views": 1, "cos": float(c[j]), "verified": False}, "tick": int(k.tick)})
                    self.count["candidates"] += 1
        D[len(who)] = d
        who.append((k.body, k.kid, k.submap))

    def anchor(self, i):
        kid = self.last[i]
        if kid is None or kid not in self.kf:
            return None
        sub, T, u, _, _ = self.kf[kid]
        fr, x = self.src.frame(i), self.src(self.tick)[i]
        if fr is None or fr[0] != sub or x["status"] == UNKNOWN:
            return {"kid": kid, "offset": np.asarray(self.me.get(kid, [0.0, 0.0, 1.0])).tolist()}
        return {"kid": kid, "offset": (inv(T) @ (fr[1] @ np.r_[x["xyz"], 1.0]))[:3].tolist()}

    def resolve(self, i, x):
        g, term = self.trial[i], getattr(self.hands, "term", None)
        if g is None:
            self.aimw[i] = None
            return
        kid, fr = g["aim"]["kid"], self.src.frame(i)
        hit = self.kf.get(kid)
        if hit is None or fr is None or hit[0] != fr[0] or x["status"] == UNKNOWN:
            self.aimw[i] = None
            if term is not None:
                term.clear(i)
            if fr is not None and g.get("routed") != fr[0]:
                g["routed"] = fr[0]
                self.route(i, g)
            return
        sub, T, u, _, _ = hit
        self.aimw[i] = (inv(fr[1]) @ (T @ np.r_[g["aim"]["offset"], 1.0]))[:3]
        if term is not None:
            term.set(i, self.aimw[i] - x["xyz"], u + float(x["unc"]))

    def route(self, i, g):
        m, here = self.arm(i), self.anchor(i)
        r = m.path(here, g["anchor"]) if m is not None and here is not None else {"status": "no current keyframe", "routes": []}
        hop = None
        if r["routes"] and len(r["routes"][0]["surfaces"]) > 1:
            nxt = r["routes"][0]["surfaces"][1]
            hop = next((p["anchor"] for p in m.places() if p.get("surface_now") == nxt), None)
        if hop is None and (g.get("route") or {}).get("hops"):
            hop = g["route"]["hops"][0]["entry"]
        ok = hop is not None and self.kf.get(hop["kid"], (None,))[0] == (self.src.frame(i) or (None,))[0]
        if ok:
            g["aim"] = {"kid": hop["kid"], "offset": [float(v) for v in hop["offset"]]}
        self.xp("goal3_route", i, trial=g["trial"], status=r["status"], hop=hop, used=ok)

    def take(self, i, g, tick, source="thinker", frame=False):
        m = self.arm(i)
        if m is None or not isinstance(g, dict) or not g.get("anchor"):
            return None
        L = getattr(self.atlas.get(self.arms[i]), "views", {}).get(i, {}).get("legend", {}).get("nodes", {})
        node = L.get(g.get("node") or "", {})
        pid = node.get("map") if g.get("kind") == "place" and node.get("kind") == "place" else g.get("pid")
        a, why = dict(g["anchor"]), None
        if pid is not None and pid in self.perm.get(self.arms[i], {}):
            a, why = dict(m.log[f"place:{self.perm[self.arms[i]][pid]}"]["anchor"]), {"shuffled_from": pid, "to": self.perm[self.arms[i]][pid]}
        elif g.get("shuffled"):
            a, why = dict(g["shuffled"]), {"shuffled_from": g["anchor"]["kid"], "to": g["shuffled"]["kid"]}
        hit = self.kf.get(g["anchor"]["kid"])
        place = m.log.get(f"place:{pid}") if pid is not None else None
        self.count[f"goal_{source}"] += 1
        trial = f"{self.ids[i]}/{tick}/g{self.count['goal_' + source]}"
        self.trial[i] = {"trial": trial, "anchor": g["anchor"], "aim": a, "route": g.get("route"), "pid": pid}
        m.add({"kind": "goal", "id": trial, "anchor": a, "author": source, "tick": int(tick)})
        ref = None if hit is None else {"body": hit[3], "tick": int(place["tick"]) if place is not None else hit[4]}
        self.write("goal3d", {"kind": "goal3d", "trial": trial, "arm": self.arms[i], "body": int(i), "tick": int(tick), "identity": pid or (g.get("entity") or g["anchor"]["kid"]),
                              "goal": {"anchor": g["anchor"], "kind": g.get("kind"), "node": g.get("node")} | ({"resolved": a} | why if why else {}), "ref": ref, "source": source, "thinker": bool(self.thinker)})
        self.resolve(i, self.src(tick)[i])
        return self.frame(i, a, tick) if frame else None

    def frame(self, i, a, tick, left=200):
        hit = self.kf.get(a["kid"])
        if self.store is None or hit is None:
            return None
        rows = np.asarray(self.store.view("tick")[:, 0])
        r = int(np.searchsorted(rows, hit[4]))
        b = int(hit[3].rsplit("/b", 1)[-1])
        if r < 2 or r >= len(rows) or rows[r] != hit[4] or b >= self.n:
            return None
        tok = torch.as_tensor(np.array(self.store.view("tok")[r - 2:r + 1, b]), device=self.dev)
        foot = torch.as_tensor(np.array(self.store.view("foot")[r - 2:r + 1, b]), dtype=torch.float32, device=self.dev)
        return ("frame", tok, foot, left)

    def due(self, tick, outs, held):
        for i in range(self.n):
            if self.busy[i] >= 0 and outs[i] is not None:
                outs[i] = None
                self.count["dropped"] += 1
        if not self.every:
            return
        for i in np.flatnonzero(tick >= self.next):
            pool = [x for x in self.mine[i] if self.age[0] <= tick - x[1] <= self.age[1] and x[2] == self.src.submap(i) and x[0] in self.me]
            if len(pool) < 2:
                self.next[i] = tick + int(self.hz)
                continue
            self.next[i] = tick + int(self.every * self.hz)
            j = int(self.rng.integers(len(pool)))
            kid = pool[j][0]
            anchor = {"kid": kid, "offset": self.me[kid].tolist()}
            g = {"kind": "moment", "anchor": anchor, "keyframe": kid}
            if self.arms[i] == "S" and len(pool) > 1:
                o = pool[(j + 1 + int(self.rng.integers(len(pool) - 1))) % len(pool)][0]
                g["shuffled"] = {"kid": o, "offset": self.me[o].tolist()}
            if self.arms[i] == "J":
                fr = self.frame(i, anchor, tick)
                if fr is None:
                    continue
                self.count["goal_schedule"] += 1
                b, t = self.kf[kid][3], self.kf[kid][4]
                self.write("goal3d", {"kind": "goal3d", "trial": f"{self.ids[i]}/{tick}/g{self.count['goal_schedule']}", "arm": "J", "body": int(i), "tick": int(tick), "identity": kid,
                                      "goal": {"anchor": anchor, "kind": "moment"}, "ref": {"body": b, "tick": t}, "source": "schedule", "thinker": bool(self.thinker)})
                outs[i] = fr
            else:
                outs[i] = ("atlas", g, [], "schedule")
            held[i], self.busy[i] = None, tick

    def after(self, plan):
        for i, b0, b1 in getattr(plan, "flip", ()):
            self.count["flips"] += 1
            if self.count["flips"] <= 200:
                self.xp("goal3_flip", i, off=int(b0), on=int(b1), trial=(self.trial[i] or {}).get("trial"))
        if hasattr(plan, "flip"):
            plan.flip = []

    def attempt(self, i, phrase, kind):
        m = self.arm(i)
        if m is None or not phrase:
            return
        a = self.anchor(i)
        if kind in ("reached", "verified") and a is not None:
            pid = f"{self.ids[i]}/p{self.tick}"
            if f"place:{pid}" not in m.log:
                m.add({"kind": "place", "pid": pid, "name": str(phrase)[:80], "author": "judge" if kind == "verified" else "thinker", "confidence": 1.0 if kind == "verified" else 0.5,
                       "anchor": a, "extent": [self.extent] * 3, "tick": int(self.tick)})
                self.count["places"] += 1
        if kind == "tries":
            self.outcome(i, "attempt", self.tick)

    def outcome(self, i, kind, tick, back=0):
        m, a = self.arm(i), self.anchor(i)
        if m is None or a is None:
            return
        self.count[f"out_{kind}"] += 1
        m.add({"kind": "outcome", "id": f"{self.ids[i]}/o{tick}/{kind}{self.count['out_' + kind]}", "outcome": kind, "anchor": a, "tick": int(tick - back),
               "chunk": {"body": int(i), "tick": int(tick - back)}, "exposure": float(max(tick - self.oat[i], 0) / self.hz), "censored": False})
        self.oat[i] = tick

    def events(self, rows):
        for env, kind, bit, tick, back in rows:
            if kind in HARMS:
                self.outcome(int(env), HARMS[kind], tick, back)

    def done(self, d):
        for i in np.flatnonzero(d):
            self.trial[i], self.aimw[i], self.busy[i] = None, None, -1
            if getattr(self.hands, "term", None) is not None:
                self.hands.term.clear(i)

    def show(self, i, t):
        at = self.atlas.get(self.arms[i])
        return ([], "") if at is None else at.show(i, t)

    def goal(self, i, a):
        at = self.atlas.get(self.arms[i])
        return {"kind": a.get("kind"), "error": "this body plays without an atlas"} if at is None else at.goal(i, a)

    def stats(self):
        fit = {} if self.fit is None else {"w3_fit_steps": self.fit.steps, "w3_fit_loss": round(self.fit.loss, 5), "w3_fit_records": len(self.fit.src.ok), "w3_goal3_steps": int(self.fit.model.steps)}
        return {"w3_" + k: v for k, v in sorted(self.count.items())} | {"w3_rev_" + arm: m.rev for arm, m in self.maps.items()} | fit

    def save(self):
        self.saved = time.time()
        for arm, m in self.maps.items():
            m.save(self.root / arm)
        for f in self.fh.values():
            f.flush()

    def close(self):
        self.save()
        for f in self.fh.values():
            f.close()
