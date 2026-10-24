import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from couch.agent.motor import DEATH, EXIT, THUMB, layout, unjpeg
from couch.agent.scorer import ACTIVE, CONTROL, ROW, XP

H, GAMMA, SETTLE, RECENT, DEBOUNCE, DARK = 600, 0.999, 32, 72000, 3, 400
DONE, CUT, DIED = 1, 2, 4
COMMANDED, FUTURE, INDEPENDENT = 0, 1, 2
EXCLUDE = ("ev", "ms", "meter")
CORE = ("tok", "pad", "flag", "tick")
CLEAN = ("s4/full/run", "s4/gbR", "s4/gbN", "s4/n1") + tuple(f"s5/loop/run{k}/run" for k in range(40, 47))
CHUNK = np.dtype([("store", "<i4"), ("body", "<i2"), ("row", "<i8"), ("tick", "<i8"), ("len", "<i4"), ("planned", "<i4"), ("control", "u1"), ("active", "u1")])


def stores(root="/home/yezus/agent/runs", names=None):
    listed = Path(root) / "s5/learner/CLEAN_STORES.json"
    if names is None and listed.exists():
        return [Path(root).parent / e["store"] for e in json.load(open(listed))["clean"] if (Path(root).parent / e["store"] / "tok.bin").exists()]
    return [Path(root) / x / "store" for x in (CLEAN if names is None else names) if (Path(root) / x / "store" / "tok.bin").exists()]


def heldout(root, body):
    return body % 6 == 5


def lives_deaths(count, debounce=DEBOUNCE, dark=DARK):
    R, n = count.shape[:2]
    out = np.zeros((R, n), bool)
    lives, blk = count[..., 2].astype(np.int64), (count < 0).all(-1)
    for b in range(n):
        idx = np.flatnonzero(lives[:, b] >= 0)
        if len(idx) < 2:
            continue
        v = lives[idx, b]
        ch = np.r_[0, np.flatnonzero(np.diff(v) != 0) + 1]
        keep = np.diff(np.r_[ch, len(v)]) >= debounce
        vals, st = v[ch[keep]], idx[ch[keep]]
        m = np.r_[True, vals[1:] != vals[:-1]]
        vals, st = vals[m], st[m]
        r = st[np.flatnonzero(vals[1:] < vals[:-1]) + 1]
        cd = np.r_[0, np.cumsum(blk[:, b])]
        out[r[cd[r] - cd[np.maximum(r - dark, 0)] > 0], b] = True
    return out


def nextpos(x):
    R = len(x)
    i = np.where(x, np.arange(R, dtype=np.int32)[:, None], np.int32(R))
    return np.minimum.accumulate(i[::-1], 0)[::-1]


def goal_targets(seq, goals, deadlines):
    row, term, cut = np.asarray(seq["row"]), np.asarray(seq["term"], bool), np.asarray(seq["cut"], bool)
    B, L = row.shape
    g = np.asarray(goals).reshape(B, 3)
    same = (np.asarray(seq["store"]).reshape(B) == g[:, 0]) & (np.asarray(seq["body"]).reshape(B) == g[:, 2])
    at = same[:, None] & (row == g[:, 1:2])
    nxt = np.zeros((B, L), bool)
    nxt[:, :-1] = at[:, 1:]
    r = (nxt & ~term & ~cut).astype(np.float32)
    c = (~term).astype(np.float32)
    mask = (np.asarray(deadlines).reshape(B, 1) - np.arange(L) >= 1) & ~cut & ~(same[:, None] & (row >= g[:, 1:2]))
    mask[:, -1] = False
    return r, c, mask


def retrace_targets(q_next, probs_behaviour, probs_pi, r, c, n=5, gamma=GAMMA, lam=1.0, mask=None):
    q, v = q_next
    k = (lam * torch.nan_to_num(probs_pi / probs_behaviour, nan=0.0, posinf=1.0)).clamp(0.0, 1.0)
    d = gamma * (1 - r) * c
    one = r + d * v
    chain = torch.zeros_like(one, dtype=torch.bool)
    chain[..., :-1] = True if mask is None else mask[..., 1:].bool()
    g = one
    for _ in range(n - 1):
        nx = torch.zeros_like(g)
        nx[..., :-1] = g[..., 1:]
        g = torch.where(chain, r + d * (v + k * (nx - q)), one)
    return g


class Run:
    def __init__(self, root, exclude=EXCLUDE, settle=SETTLE):
        self.root, self.exclude, self.settle = Path(root), set(exclude), settle
        meta = json.load(open(self.root / "meta.json"))
        self.n, self.factors = meta["n"], meta["factors"]
        vp = self.root / "version.json"
        self.version = json.load(open(vp)) if vp.exists() else {"version": 1}
        self.cols = {c: v for c, v in layout(self.factors).items() if c != "ent" and c not in self.exclude}
        self.R = -1
        self.index()

    def col(self, c):
        p = self.root / f"{c}.bin"
        if c not in self.cols or not p.exists():
            return None
        dt, shape = self.cols[c]
        k = p.stat().st_size // (self.n * np.dtype(dt).itemsize * int(np.prod(shape)))
        return np.memmap(p, dt, "r", shape=(k, self.n, *shape)) if k else None

    def size(self):
        return max(min(len(x) if (x := self.col(c)) is not None else 0 for c in CORE) - self.settle, 0)

    def index(self):
        R = self.size()
        if R == self.R:
            return False
        self.v, self.R, n = {c: self.col(c) for c in self.cols}, R, self.n
        bp = self.root / "thumb.dat"
        self.blob = np.memmap(bp, np.uint8, "r") if self.v.get("thumb") is not None and bp.exists() and bp.stat().st_size else None
        tick, flag = (np.asarray(self.v["tick"][:R, 0]), np.asarray(self.v["flag"][:R])) if R else (np.zeros(0, np.int64), np.zeros((0, n), np.uint8))
        brk = np.zeros((R, n), bool)
        brk[:1] = True
        brk[1:] |= (np.diff(tick) != 1)[:, None]
        if (self.root / "continuity_id.bin").exists():
            cid = np.memmap(self.root / "continuity_id.bin", np.int64, "r")
            cid = np.asarray(cid[:len(cid) // n * n]).reshape(-1, n)[:R]
            brk[1:len(cid)] |= np.diff(cid, axis=0) != 0
        self.since = min(self.version.get("since", 0) if self.version["version"] >= 2 else R, R)
        start = (flag & DONE) > 0
        start[self.since:] |= (flag[self.since:] & DIED) > 0
        if self.v.get("count") is not None and self.since:
            start[:self.since] |= lives_deaths(np.asarray(self.v["count"][:self.since]))
        term = np.zeros((R, n), bool)
        term[:-1] = start[1:] & ~brk[1:]
        if self.v.get("ev") is not None:
            e = np.asarray(self.v["ev"][:R])
            term[:len(e)] |= (e & (DEATH | EXIT)) > 0
        cut = np.zeros((R, n), bool)
        cut[:-1], cut[-1:] = brk[1:], True
        self.term, self.cut, self.scene, self.deaths = term, cut, (flag & CUT) > 0, int(start.sum())
        self.first = brk | np.r_[np.zeros((1, n), bool), term[:-1]]
        self.lend, self.send = nextpos(term | cut), nextpos(cut)
        self.lbeg = np.maximum.accumulate(np.where(self.first, np.arange(R, dtype=np.int32)[:, None], np.int32(0)), 0)
        return True

    def thumb(self, r, b):
        ix = self.v.get("thumb")
        x = None if ix is None or self.blob is None else unjpeg(self.blob, ix[r, b])
        return (np.zeros((*THUMB, 3), np.uint8), False) if x is None else (np.ascontiguousarray(x), True)

    def hud(self, r, b):
        out = np.full(np.shape(r) + (4,), -1, np.int16)
        if self.v.get("hud") is not None:
            new = np.asarray(self.v["hud"][r, b]).astype(np.int16)
            if np.all(np.asarray(r) >= self.since):
                return new
            out = np.where((np.asarray(r) >= self.since)[..., None], new, out)
        old = np.asarray(r) < self.since
        if self.v.get("count") is not None:
            x = np.asarray(self.v["count"][r, b])
            out[..., 1:] = np.where(old[..., None], x[..., [2, 0, 1]], out[..., 1:])
        if self.v.get("meter") is not None:
            m = np.asarray(self.v["meter"][r, b]).astype(np.int16)
            out[..., 0] = np.where(old, np.where(m == 255, -1, m), out[..., 0])
        return out

    def prob(self, r, b):
        p = np.full(np.shape(r), np.nan, np.float32)
        if self.v.get("prob") is not None:
            p = np.asarray(self.v["prob"][r, b]).astype(np.float32)
        if self.v.get("ack") is not None:
            p = np.where(np.asarray(self.v["ack"][r, b])["ok"] == 1, p, np.nan)
        return p

    def ack(self, r, b):
        if self.v.get("ack") is not None:
            return np.asarray(self.v["ack"][r, b])
        a = np.zeros(np.shape(r), self.cols["ack"][0])
        a["ok"], a["late"], a["obs_ns"], a["act_ns"], a["seq"] = 255, 255, -1, -1, -1
        return a


class Archive:
    def __init__(self, stores, exclude=EXCLUDE, recent=RECENT, settle=SETTLE, horizon=H, gamma=GAMMA, seed=0, threads=8, held=heldout):
        self.runs = [Run(*(s if isinstance(s, tuple) else (s, exclude)), settle=settle) for s in stores]
        self.recent, self.H, self.gamma = recent, horizon, gamma
        self.rng, self.pool = np.random.default_rng(seed), ThreadPoolExecutor(threads)
        self.where = {str(r.root.resolve()): i for i, r in enumerate(self.runs)}
        out = [np.array([bool(held(r.root, b)) for b in range(r.n)]) for r in self.runs]
        self.bodies = {"train": [np.flatnonzero(~o) for o in out], "held": [np.flatnonzero(o) for o in out]}
        self.stats = {"kinds": [0, 0, 0], "fallback": 0, "rejected": 0}
        self.timeline()

    def refresh(self):
        if any([r.index() for r in self.runs]):
            self.timeline()

    def timeline(self):
        self.off = {k: np.r_[0, np.cumsum([r.R if len(b[i]) else 0 for i, r in enumerate(self.runs)])] for k, b in self.bodies.items()}
        cmd = []
        for i, run in enumerate(self.runs):
            p = run.root / "commands.jsonl"
            for line in open(p) if p.exists() else ():
                try:
                    j = json.loads(line)
                    g = j["goal"]
                    gs = self.where.get(str(Path(g["store"]).resolve()), -1)
                    x = (i, int(j["body"]), int(j["row"]), int(j["deadline"]), gs, int(g["row"]), int(g["body"]))
                except (ValueError, KeyError, TypeError):
                    continue
                if 0 <= x[1] < run.n and 0 <= x[2] < run.R and x[3] > 0 and gs >= 0 and 0 <= x[5] < self.runs[gs].R and 0 <= x[6] < self.runs[gs].n:
                    if x[1] in self.bodies["train"][i] and x[6] in self.bodies["train"][gs]:
                        cmd.append(x)
        self.cmd = np.array(cmd, np.int64).reshape(-1, 7)
        self.cpos = self.off["train"][self.cmd[:, 0]] + self.cmd[:, 2] if len(self.cmd) else np.zeros(0, np.int64)

    def frames(self, k, recent, split="train"):
        off = self.off[split]
        T = int(off[-1])
        if T == 0:
            raise ValueError(f"the {split} split is empty")
        pos = self.rng.integers(max(T - self.recent, 0) if recent else 0, T, k)
        s = np.searchsorted(off, pos, "right") - 1
        return s, pos - off[s], np.array([self.rng.choice(self.bodies[split][i]) for i in s], np.int64)

    def window(self, L, recent, split="train"):
        for _ in range(256):
            s, t0, b = (int(x[0]) for x in self.frames(1, recent, split))
            if self.runs[s].send[t0, b] >= t0 + L - 1:
                return s, t0, b
            self.stats["rejected"] += 1
        raise ValueError(f"no window of {L} rows fits in the {split} split")

    def rows(self, key, L, thumbs):
        B, j = len(key), np.arange(L)
        rows = key[:, 1:2] + j
        g = lambda f: np.stack([f(self.runs[s], rows[i], key[i, 2]) for i, s in enumerate(key[:, 0])])
        out = {"tok": g(lambda run, r, b: np.asarray(run.v["tok"][r[0]:r[-1] + 1, b])), "pad": g(lambda run, r, b: np.asarray(run.v["pad"][r[0]:r[-1] + 1, b]).astype(np.int64)),
               "hud": g(Run.hud), "prob": g(Run.prob), "cut": g(lambda run, r, b: run.cut[r, b]), "term": g(lambda run, r, b: run.term[r, b]),
               "first": g(lambda run, r, b: run.first[r, b] | (r == r[0])), "scene": g(lambda run, r, b: run.scene[r, b]), "key": key, "row": rows}
        a = g(Run.ack)
        out |= {f"ack_{f}": a[f].astype(np.int64) for f in a.dtype.names}
        if thumbs:
            th = list(self.pool.map(lambda x: self.runs[x[0]].thumb(x[1], x[2]), [(s, r, key[i, 2]) for i, s in enumerate(key[:, 0]) for r in rows[i]]))
            out["thumb"], out["has_thumb"] = np.stack([x[0] for x in th]).reshape(B, L, *THUMB, 3), np.array([x[1] for x in th]).reshape(B, L)
        return out

    def sample(self, batch, seq_len, hist=150, split="train", thumbs=True):
        recent = np.arange(batch) < batch // 2
        key = np.array([self.window(hist + seq_len, recent[i], split) for i in range(batch)], np.int64).reshape(batch, 3)
        out = self.rows(key, hist + seq_len, thumbs) | {"recent": recent, "hist": np.int64(hist)}
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}

    def commanded(self, L, recent):
        lo = max(int(self.off["train"][-1]) - self.recent, 0) if recent else 0
        ok = np.flatnonzero(self.cpos >= lo)
        for _ in range(64 if len(ok) else 0):
            s, b, cs, dl, *g = self.cmd[self.rng.choice(ok)]
            hi = min(cs + dl - 1, self.runs[s].send[cs, b] - L + 1)
            if hi >= cs:
                t0 = int(self.rng.integers(cs, hi + 1))
                return int(s), t0, int(b), np.array(g, np.int64), int(cs + dl - t0)
        return None

    def goals(self, batch, seq_len, mix=(1.0, 1.0, 1.0), split="train", thumbs=True):
        L, w = seq_len, np.asarray(mix, np.float64)
        w = w * np.r_[len(self.cmd) > 0 and split == "train", 1.0, 1.0]
        kinds = self.rng.choice(3, batch, p=w / w.sum())
        recent = np.arange(batch) < batch // 2
        key, goal, dead = np.zeros((batch, 3), np.int64), np.zeros((batch, 3), np.int64), np.zeros(batch, np.int64)
        for i in range(batch):
            c = self.commanded(L, recent[i]) if kinds[i] == COMMANDED else None
            if c is not None:
                s, t0, b, goal[i], dead[i] = c
            else:
                self.stats["fallback"] += int(kinds[i] == COMMANDED)
                s, t0, b = self.window(L, recent[i], split)
                dead[i] = self.rng.integers(1, self.H + 1)
                room = int(self.runs[s].lend[t0, b]) - t0
                if kinds[i] != INDEPENDENT and room >= 1:
                    goal[i] = s, t0 + self.rng.integers(1, min(self.H, room) + 1), b
                    kinds[i] = FUTURE
                else:
                    self.stats["fallback"] += int(kinds[i] == FUTURE)
                    kinds[i] = INDEPENDENT
                    gs, gr, gb = self.frames(1, False, split)
                    goal[i] = gs[0], gr[0], gb[0]
            key[i] = s, t0, b
            self.stats["kinds"][kinds[i]] += 1
        return self.assemble(key, goal, dead, kinds, recent, L, thumbs)

    def assemble(self, key, goal, dead, kinds, recent, L, thumbs):
        out = self.rows(key, L, thumbs)
        seq = {"store": key[:, 0], "body": key[:, 2], "row": out["row"], "term": out["term"], "cut": out["cut"]}
        r, c, mask = goal_targets(seq, goal, dead)
        censor, mc = self.outcome(key, goal, dead, L)
        out |= {"r": r, "c": c, "mask": mask, "censor": censor, "mc": mc, "h": dead[:, None] - np.arange(L), "deadline": dead, "kind": kinds, "recent": recent, "goal_key": goal,
                "goal_tok": np.stack([np.asarray(self.runs[s].v["tok"][gr, gb]) for s, gr, gb in goal]), "goal_hud": np.stack([self.runs[s].hud(gr, gb) for s, gr, gb in goal])}
        if thumbs:
            th = [self.runs[s].thumb(gr, gb) for s, gr, gb in goal]
            out["goal_thumb"], out["goal_has_thumb"] = np.stack([x[0] for x in th]), np.array([x[1] for x in th])
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}

    def outcome(self, key, goal, dead, L):
        B = len(key)
        censor, mc = np.zeros((B, L), bool), np.full((B, L), np.nan, np.float32)
        for i, (s, t0, b) in enumerate(key):
            run, t, h = self.runs[s], t0 + np.arange(L), dead[i] - np.arange(L)
            end = run.lend[t, b].astype(np.int64)
            e = goal[i, 1] if goal[i, 0] == s and goal[i, 2] == b else -1
            hit = (e > t) & (e <= end) & (e - t <= h)
            seen = (t + h <= end) | run.term[end, b]
            censor[i] = ~hit & ~seen & (h >= 1)
            v = np.where(hit, self.gamma ** (e - t - 1.0), np.where(seen, 0.0, np.nan))
            mc[i] = np.where((h >= 1) & ~((e >= 0) & (t >= e)), v, np.nan)
        return censor, mc

    def hits(self, batch, seq_len, mix=(1.0, 1.0, 1.0), split="train", thumbs=True):
        out = self.goals(batch, seq_len, mix, split, thumbs)
        at = (out["key"][:, 0:1] == out["goal_key"][:, 0:1]) & (out["key"][:, 2:3] == out["goal_key"][:, 2:3]) & (out["row"] == out["goal_key"][:, 1:2])
        return out | {"hit": torch.full(at.shape, float("nan")).masked_fill(at, 1.0)}

    def tokens(self, keys):
        x = torch.from_numpy(np.stack([np.asarray(self.runs[s].v["tok"][r, b]) for s, r, b in keys])).float()
        return torch.nn.functional.normalize(x, dim=-1)

    def audit(self, goals, k=2048, clip=5, split="train"):
        pool = np.stack(self.frames(k, False, split), 1)
        P = self.tokens(pool)
        out = []
        for gs, gr, gb in np.asarray(goals).reshape(-1, 3):
            run = self.runs[gs]
            own = [(gs, x, gb) for x in range(max(int(run.lbeg[gr, gb]), gr - clip), min(int(run.lend[gr, gb]), gr + clip) + 1) if x != gr]
            if not own:
                continue
            G = self.tokens([(gs, gr, gb)])
            floor = float((G * self.tokens(own)).sum(-1).mean((-2, -1)).min())
            sim = (G * P).sum(-1).mean((-2, -1)).numpy()
            mine = (pool[:, 0] == gs) & (pool[:, 2] == gb) & (np.abs(pool[:, 1] - gr) <= clip)
            for i in np.flatnonzero((sim >= floor) & ~mine):
                out.append({"goal": [int(gs), int(gr), int(gb)], "frame": pool[i].tolist(), "sim": round(float(sim[i]), 4), "floor": round(floor, 4)})
        return out

    def xp(self):
        out = []
        for si, run in enumerate(self.runs):
            p = run.root.parent / "plan.bin"
            if not p.exists() or p.stat().st_size < ROW.itemsize * run.n or not run.R:
                continue
            pl = np.memmap(p, ROW, "r", shape=(p.stat().st_size // (ROW.itemsize * run.n), run.n))
            flag, ptick = np.asarray(pl["flag"]), np.asarray(pl["tick"][:, 0]).astype(np.int64)
            u, first, cnt = np.unique(np.asarray(run.v["tick"][:run.R, 0]), return_index=True, return_counts=True)
            on = (flag & XP) > 0
            r, b = np.nonzero(on & ~np.r_[np.zeros((1, run.n), bool), on[:-1]])
            log = {}
            ep = run.root.parent / "experiments.jsonl"
            for line in open(ep) if ep.exists() else ():
                if '"xp"' in line:
                    try:
                        j = json.loads(line)
                        if j.get("kind") == "xp":
                            log[(int(j["tick"]), int(j["env"]))] = int(j.get("len", -1))
                    except (ValueError, KeyError, TypeError):
                        continue
            i = np.clip(np.searchsorted(u, ptick[r]), 0, len(u) - 1)
            c = np.zeros(len(r), CHUNK)
            c["store"], c["body"], c["tick"] = si, b, ptick[r]
            c["row"] = np.where((u[i] == ptick[r]) & (cnt[i] == 1), first[i], -1)
            c["len"] = [np.argmin(np.r_[on[x:, y], False]) for x, y in zip(r, b)]
            c["planned"] = [log.get((int(t), int(e)), log.get((int(t) - 1, int(e)), -1)) for t, e in zip(ptick[r], b)]
            c["control"], c["active"] = (flag[r, b] & CONTROL) > 0, (flag[r, b] & ACTIVE) > 0
            out.append(c)
        return np.concatenate(out) if out else np.zeros(0, CHUNK)

    def state(self):
        return {"rng": self.rng.bit_generator.state, "stats": json.loads(json.dumps(self.stats)), "rows": [r.R for r in self.runs]}

    def load(self, state):
        self.rng.bit_generator.state, self.stats = state["rng"], json.loads(json.dumps(state["stats"]))
