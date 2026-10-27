import collections
import contextlib
import inspect
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from couch.agent.attempts import Attempts, number as att_number
from couch.agent.ledger import GOAL, Ledger, patch, readings
from couch.agent.motor import ACK, ACTIVE, ROW, THUMB, XP
from couch.agent.novelty import jpeg
from couch.agent.player import toward
from couch.agent.policy import start_pad
from couch.perception.encoder import Eyes

PIECE, KEY = 9000, 600
EVERY, SHOW, MISS, RATE = 50, 24, 100.0, (1 / 60, 1 / 6)


def append(path, b):
    with open(path, "ab") as fh:
        fh.write(b)


def pack(path, items, j):
    dump(path, tick=np.array([x[0] for x in items], np.int32), jpg=np.frombuffer(b"".join(x[j] for x in items), np.uint8), off=np.cumsum([0] + [len(x[j]) for x in items]))


def dump(path, **cols):
    with open(path.with_suffix(".tmp"), "wb") as fh:
        np.savez(fh, **cols)
    os.replace(path.with_suffix(".tmp"), path)


class Recorder:
    def __init__(self, run, n, film, stride=1, keep=40):
        self.path, self.stars, self.now = Path(run) / "episodes", Path(run) / "stars", Path(run) / "now"
        self.path.mkdir(parents=True, exist_ok=True)
        self.now.mkdir(exist_ok=True)
        self.keys = [[] for _ in range(n)]
        self.film, self.stride, self.keep, self.off = film, stride, keep, False
        self.saver = ThreadPoolExecutor(1)
        self.ep = np.array([1 + max([int(p.stem.split("_")[1]) for p in self.path.glob(f"e{i:02d}_?????.npz")], default=-1) for i in range(n)])
        self.rows, self.frames, self.since = [[] for _ in range(n)], [[] for _ in range(n)], [0] * n

    def add(self, i, tick, label, pad, jpg):
        if self.off:
            return
        if tick % 10 == 0:
            self.rows[i].append((tick, label, jpg))
        if tick % KEY == 0:
            self.keys[i] = self.keys[i][-2:] + [(tick, jpg)]
            self.saver.submit(pack, self.now / f"e{i:02d}.npz", list(self.keys[i]), 1)
            rows, self.since[i] = self.rows[i][self.since[i]:], len(self.rows[i])
            self.saver.submit(pack, self.now / f"e{i:02d}_open_{tick:09d}.npz", rows, 2)
        if i < self.film and tick % self.stride == 0:
            self.frames[i].append((tick, pad.copy(), jpg))

    def close(self, i, outcome):
        rows, frames, path = self.rows[i], self.frames[i], self.path / f"e{i:02d}_{self.ep[i]:05d}.npz"
        self.rows[i], self.frames[i], self.ep[i], self.since[i] = [], [], self.ep[i] + 1, 0
        if rows:
            self.saver.submit(self.save, rows, frames, path, outcome, i)

    def save(self, rows, frames, path, outcome, i):
        jp, fj = [r[2] for r in rows], [r[2] for r in frames]
        dump(path, tick=np.array([r[0] for r in rows], np.int32), scene=np.array([r[1] for r in rows], "U24"), target=np.array(["" for _ in rows], "U24"),
             jpg=np.frombuffer(b"".join(jp), np.uint8), off=np.cumsum([0] + [len(x) for x in jp]), film_tick=np.array([r[0] for r in frames], np.int32),
             film_pad=np.array([r[1] for r in frames] or np.zeros((0, 0)), np.int8), film_jpg=np.frombuffer(b"".join(fj), np.uint8),
             film_off=np.cumsum([0] + [len(x) for x in fj]), outcome=np.array(json.dumps(outcome)))
        for f in self.now.glob(f"e{i:02d}_open*.npz"):
            f.unlink(missing_ok=True)
        for old in sorted(self.path.glob(f"e{i:02d}_?????.npz"))[:-self.keep]:
            old.unlink(missing_ok=True)

    def star(self, replay, i, a, z):
        self.stars.mkdir(exist_ok=True)
        self.saver.submit(lambda: dump(self.stars / f"e{i:02d}_{z:09d}.npz", **replay.life(i, a, z)))


def bodies(spec, n):
    spec, i = str(spec).strip(), np.arange(n)
    if spec in ("", "none", "all"):
        return i >= 0 if spec == "all" else i < 0
    if spec in ("even", "odd"):
        return i % 2 == (spec == "odd")
    m = i < 0
    m[[int(b) for b in spec.split(",")]] = True
    return m


def log(run, row):
    try:
        print(json.dumps(row), flush=True)
        with open(Path(run) / "log.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
    except OSError:
        pass


def thumbs(fr):
    x = torch.nn.functional.interpolate(fr.permute(0, 3, 1, 2).float(), THUMB, mode="area")
    return x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def unjpeg(b):
    return np.ascontiguousarray(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1])


def frame_at(run, body, tick, slack=5):
    run, best = Path(run), (None, None, slack + 1)

    def look(ticks, get):
        nonlocal best
        if len(ticks):
            j = int(np.abs(np.asarray(ticks, np.int64) - tick).argmin())
            if abs(int(ticks[j]) - tick) < best[2]:
                best = (get(j), int(ticks[j]), abs(int(ticks[j]) - tick))
    keys = sorted(run.glob("keys/k*.npz"))
    for f in [k for k in keys if int(k.stem[1:]) <= tick][-1:] + [k for k in keys if int(k.stem[1:]) > tick][:1]:
        z = np.load(f)
        m = np.flatnonzero(z["body"] == body)
        look(z["tick"][m], lambda j: unjpeg(z["jpg"][z["off"][m[j]]:z["off"][m[j] + 1]]))
    for f in sorted(run.glob(f"episodes/e{body:02d}_*.npz")) + sorted(run.glob(f"now/e{body:02d}_open*.npz")) + [run / "now" / f"e{body:02d}.npz"]:
        if best[2] == 0 or not f.exists():
            continue
        try:
            z = np.load(f)
            if "film_tick" in z.files:
                look(z["film_tick"], lambda j: unjpeg(z["film_jpg"][z["film_off"][j]:z["film_off"][j + 1]]))
            look(z["tick"], lambda j: unjpeg(z["jpg"][z["off"][j]:z["off"][j + 1]]))
        except (OSError, ValueError, KeyError):
            continue
    return best[0], best[1]


class Keys:
    def __init__(self, run, n, every=EVERY, cap=6000):
        self.run, self.n, self.every, self.cap = Path(run), n, every, cap
        (self.run / "keys").mkdir(parents=True, exist_ok=True)
        self.rows, self.buf, self.saver = collections.OrderedDict(), [], ThreadPoolExecutor(1)

    def add(self, tick, jp, emb):
        for i, (j, e) in enumerate(zip(jp, emb)):
            self.rows[f"b{i}-{tick}"] = (i, tick, j, e)
            self.buf.append(f"b{i}-{tick}")
        while len(self.rows) > self.cap:
            self.rows.popitem(last=False)
        if len(self.buf) >= 12 * self.n:
            self.flush()

    def flush(self):
        rows, self.buf = [(k,) + self.rows[k] for k in self.buf if k in self.rows], []
        if rows:
            jp = [r[3] for r in rows]
            self.saver.submit(dump, self.run / "keys" / f"k{rows[0][2]:09d}.npz", id=np.array([r[0] for r in rows]), body=np.array([r[1] for r in rows], np.int32), tick=np.array([r[2] for r in rows], np.int64),
                 jpg=np.frombuffer(b"".join(jp), np.uint8), off=np.cumsum([0] + [len(x) for x in jp]), emb=np.stack([r[4] for r in rows]).astype(np.float16))

    def restore(self, files=8):
        for f in sorted((self.run / "keys").glob("k*.npz"))[-files:]:
            z = np.load(f)
            for j, k in enumerate(z["id"]):
                self.rows[str(k)] = (int(z["body"][j]), int(z["tick"][j]), z["jpg"][z["off"][j]:z["off"][j + 1]].tobytes(), z["emb"][j])
        return self

    def get(self, key):
        r = self.rows.get(key)
        if r is not None:
            return unjpeg(r[2])
        try:
            b, t = key[1:].split("-")
            return frame_at(self.run, int(b), int(t), 0)[0]
        except ValueError:
            return None

    def pick(self, i, k=SHOW):
        rows = list(self.rows.items())
        own = [key for key, r in rows if r[0] == i][-4:]
        rest = [(key, r[3]) for key, r in rows[-3000:] if key not in own]
        out = list(own)
        if rest:
            E = np.stack([e for _, e in rest]).astype(np.float32)
            E /= np.linalg.norm(E, axis=1, keepdims=True).clip(1e-6)
            got, dmin = [len(rest) - 1], 1 - E @ E[-1]
            while len(got) < min(k - len(own), len(rest)):
                j = int(dmin.argmax())
                got.append(j)
                dmin = np.minimum(dmin, 1 - E @ E[j])
            out += [rest[j][0] for j in sorted(got)]
        return out


def sheet(tiles, cols=6):
    out = []
    for key, im in tiles:
        im = cv2.resize(im, (160, 120)) if im is not None else np.zeros((120, 160, 3), np.uint8)
        band = np.zeros((18, 160, 3), np.uint8)
        cv2.putText(band, str(key)[:22], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        out.append(np.vstack([band, im]))
    out += [np.zeros((138, 160, 3), np.uint8)] * (-len(out) % cols)
    return np.vstack([np.hstack(out[j:j + cols]) for j in range(0, len(out), cols)]) if out else None


class Library:
    def __init__(self, keys, sets=(), root=".", seed=0):
        self.keys, self.sets, self.root, self.rng = keys, {s["name"]: s for s in sets}, Path(root), np.random.default_rng(seed)

    def where(self, run):
        return Path(run) if Path(run).is_absolute() else self.root / run

    def exemplars(self, name):
        s = self.sets[name]
        return list(s["exemplars"]) + [{"run": c["run"], "body": c["body"], "tick": c["tick1"]} for c in s.get("temporal", [])]

    def resolve(self, ref, offsets=(0,), mem=None):
        if str(ref) in self.sets:
            ex = self.exemplars(str(ref))
            ref = ex[int(self.rng.integers(len(ex)))]
        if not isinstance(ref, dict):
            try:
                b, t = (int(x) for x in str(ref)[1:].split("-"))
            except ValueError:
                return None, ref
            ref = {"run": str(self.keys.run), "body": b, "tick": t, "id": str(ref)}
        run, b, t = self.where(ref["run"]), int(ref["body"]), int(ref["tick"])
        own = mem is not None and run.resolve() == self.keys.run.resolve()

        def get(tt, slack):
            if own and (x := mem(b, tt)) is not None:
                return x
            if tt == t and "id" in ref and (x := self.keys.get(ref["id"])) is not None:
                return x
            return frame_at(run, b, tt, slack)[0]
        c = get(t, 5)
        if c is None:
            return None, ref
        return [c if o == 0 else (get(t + o, 0) if (x := get(t + o, 0)) is not None else c) for o in offsets], ref

    def show(self, i):
        if self.sets:
            ids = sorted(self.sets)
            return ids, sheet([(k, (self.resolve(self.exemplars(k)[0])[0] or [None])[0]) for k in ids])
        ids = self.keys.pick(i)
        return ids, sheet([(k, self.keys.get(k)) for k in ids])


def stick(seg, d, cells):
    s, half = seg.get("stick", "none"), seg.get("tilt") == "half"
    if s in (None, "none"):
        return cells // 2
    if s == "toward":
        return toward(d, half, cells)
    a = math.radians(float(s))
    return toward((math.sin(a), -math.cos(a)), half, cells)


class Tries:
    def __init__(self, run, n, buttons, factors, hw, seed=0, k=3, pre=30, post=30):
        self.root, self.n, self.buttons, self.factors, self.hw = Path(run) / "clips", n, list(buttons), list(factors), hw
        self.root.mkdir(parents=True, exist_ok=True)
        self.rng, self.k, self.pre, self.post = np.random.default_rng(seed + 11), k, pre, post
        self.fam, self.on, self.pt = [None] * n, [None] * n, np.full((n, 2), np.nan, np.float32)
        self.ring, self.open, self.count, self.made, self.hours = [collections.deque(maxlen=pre) for _ in range(n)], [], collections.Counter(), [], 0

    def set(self, i, fam):
        self.fam[i] = fam if isinstance(fam, dict) and fam.get("segments") else None
        if self.fam[i] is None:
            self.on[i] = None

    def busy(self):
        return np.array([r is not None for r in self.on])

    def rate(self, sim, hz):
        lo, hi = np.array([(f or {}).get("rate", RATE)[0] for f in self.fam], float), np.array([(f or {}).get("rate", RATE)[1] for f in self.fam], float)
        return (lo + (hi - lo) * sim) / hz

    def start(self, i, tick, goal):
        i, tick, f = int(i), int(tick), self.fam[i]
        segs = f["segments"][:16]
        rng = [(max(1, int(min(s["ticks"]))), max(1, int(max(s["ticks"])))) if isinstance(s.get("ticks"), list) else (max(1, int(s.get("ticks", 1))),) * 2 for s in segs]
        ticks = [int(round(math.exp(self.rng.uniform(math.log(lo), math.log(hi))))) for lo, hi in rng]
        p = f.get("point")
        self.pt[i] = (p[0] * self.hw[1] / 1000, p[1] * self.hw[0] / 1000) if isinstance(p, list) and len(p) == 2 else (np.nan, np.nan)
        self.count[goal] += 1
        a = self.count[goal]
        self.on[i] = {"segs": segs, "ticks": ticks, "pos": 0}
        params = {"ticks": ticks, "point": None if np.isnan(self.pt[i]).any() else [round(float(x), 1) for x in self.pt[i]]}
        self.open.append({"body": i, "goal": goal, "attempt": a, "tick": tick, "len": sum(ticks), "params": params, "frames": list(self.ring[i]), "until": tick + sum(ticks) + self.post})
        return a, params

    def pad(self, i, feet):
        r = self.on[i]
        k = int(np.searchsorted(np.cumsum(r["ticks"]), r["pos"], "right"))
        seg = r["segs"][min(k, len(r["segs"]) - 1)]
        d = None if np.isnan(self.pt[i]).any() or feet is None else (float(self.pt[i][0] - feet[0]), float(self.pt[i][1] - feet[1]))
        out = [stick(seg, d, self.factors[0])] + [0] * (len(self.factors) - 1)
        for b in seg.get("buttons") or []:
            if b in self.buttons:
                out[1 + self.buttons.index(b)] = 1
        r["pos"] += 1
        if r["pos"] >= sum(r["ticks"]):
            self.on[i] = None
        return out

    def frames(self, tick, jp, pads, err):
        for i in range(self.n):
            if jp[i] is not None and (self.fam[i] is not None or any(o["body"] == i for o in self.open)):
                self.ring[i].append((tick, jp[i], pads[i].copy(), float(err[i])))
        for o in [o for o in self.open if o["body"] < self.n]:
            i = o["body"]
            if jp[i] is not None:
                o["frames"].append((tick, jp[i], pads[i].copy(), float(err[i])))
            if tick >= o["until"]:
                self.save(o)

    def clip(self, goal, body, attempt):
        return self.root / f"{''.join(c if c.isalnum() else '_' for c in str(goal))[:60]}_b{body}_a{attempt:04d}.npz"

    def save(self, o):
        self.open.remove(o)
        fr = o.pop("frames")
        e = np.array([x[3] for x in fr if x[0] >= o["tick"]], np.float32)
        o["surprise"] = float(np.nanmax(e)) if np.isfinite(e).any() else None
        o["file"] = str(self.clip(o["goal"], o["body"], o["attempt"]))
        jp = [x[1] for x in fr]
        dump(Path(o["file"]), tick=np.array([x[0] for x in fr], np.int64), jpg=np.frombuffer(b"".join(jp), np.uint8), off=np.cumsum([0] + [len(x) for x in jp]),
             pad=np.array([x[2] for x in fr], np.int8).reshape(len(fr), -1), err=np.array([x[3] for x in fr], np.float32), meta=np.array(json.dumps({k: v for k, v in o.items() if k != "file"})))
        self.made.append(o)

    def manifest(self, tick):
        if not self.made:
            return None
        by, out = collections.defaultdict(list), []
        for o in self.made:
            by[(o["body"], o["goal"])].append(o)
        for (_, _), os_ in by.items():
            top = sorted([o for o in os_ if o["surprise"] is not None], key=lambda o: -o["surprise"])[:self.k]
            rest = [o for o in os_ if o not in top]
            pick = [rest[j] for j in self.rng.permutation(len(rest))[:2]]
            out += [o | {"why": "surprise"} for o in top] + [o | {"why": "random"} for o in pick]
        self.hours += 1
        path = self.root / f"manifest_{self.hours:04d}.json"
        path.write_text(json.dumps({"until_tick": tick, "attempts": len(self.made), "clips": out}, indent=1))
        self.made = []
        return path


class Plan:
    def __init__(self, run, chain, n, deadlines, tries=None, stake=None):
        self.path, self.chain, self.n, self.dl, self.tries, self.stake = Path(run) / "chain_state.json", list(chain), n, deadlines, tries, stake
        self.pos = np.zeros(n, np.int64)
        if self.path.exists():
            st = json.loads(self.path.read_text())
            if len(st["pos"]) == n and st["chain"] == self.chain:
                self.pos = np.asarray(st["pos"], np.int64)
        self.counts = collections.Counter()

    def __call__(self, tick, has, room):
        out = []
        for i in np.flatnonzero(~np.asarray(has, bool))[:max(room, 0)]:
            name = self.chain[self.pos[i]]
            c = {"body": int(i), "goal": name, "id": name, "name": name, "deadline": int(self.dl[name]), "source": "chain"}
            if self.tries and name == self.stake:
                c["try"] = self.tries
            out.append(c)
        return out

    def ended(self, i, gid, name, why, ticks, tick, deadline):
        self.counts[why] += 1
        if why == "arrived":
            self.pos[i] = min(self.pos[i] + 1, len(self.chain) - 1)
        self.path.write_text(json.dumps({"chain": self.chain, "pos": self.pos.tolist()}))

    def stats(self):
        return {"chain_pos": np.bincount(self.pos, minlength=len(self.chain)).tolist()} | {"goal_" + k: v for k, v in self.counts.items()}


TRACE = np.dtype([("tick", "<i8"), ("body", "<i2"), ("src", "u1"), ("ptick", "<i8"), ("pver", "<i4"), ("ver", "<i4"), ("pad", "i1", (9,))])


def pads_at(store, body, ticks):
    store = Path(store)
    if not (store / "meta.json").exists() or not (store / "pad.bin").exists():
        return None
    meta = json.load(open(store / "meta.json"))
    n, F = meta["n"], len(meta["factors"])
    t, pads = np.memmap(store / "tick.bin", np.int64, "r"), np.memmap(store / "pad.bin", np.int8, "r")
    R = min(len(t) // n, len(pads) // (n * F))
    t, pads = t[:R * n].reshape(R, n)[:, body], pads[:R * n * F].reshape(R, n, F)[:, body]
    out = np.tile(np.r_[meta["factors"][0] // 2, np.zeros(F - 1, np.int64)], (len(ticks), 1))
    for j, tt in enumerate(ticks):
        r = np.flatnonzero(t == int(tt))
        if len(r):
            out[j] = pads[r[0]]
    return out


def rowof(store, body, tick):
    store = Path(store)
    if not (store / "meta.json").exists() or not (store / "tick.bin").exists():
        return None
    n = json.load(open(store / "meta.json"))["n"]
    t = np.memmap(store / "tick.bin", np.int64, "r")
    j = np.flatnonzero(t[:len(t) // n * n].reshape(-1, n)[:, body] == tick)
    return int(j[0]) if len(j) else None


def live(env, run, minutes, tokens, agent, hud, foot=None, store=None, thinker=None, library=None, seed=0, film=4, hz=0.0, watch=None, horizon=600, share=0.5, tick0=0, save=None, snap=10.0, learn=True, device="cuda", flow=None, hour=3600.0, judge=None, arrive=-1):
    run, dev, n = Path(run), torch.device(device), env.n
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    if not bool(tokens.ready):
        raise ValueError("the learner loop needs fitted PCA tokens")
    eyes, rec, pool = Eyes(dev, env.frame_hw, batch_size=n), Recorder(run, n, film, 1, 40), ThreadPoolExecutor(8)
    lib = library or Library(Keys(run, n))
    keys, lock = lib.keys, getattr(agent, "lock", None) or contextlib.nullcontext()
    moment = getattr(agent, "moment", None)
    offsets = tuple(moment) if moment else (0,)
    wants_pad = "pad" in inspect.signature(agent.encode_goal).parameters
    rng, cap, names = np.random.default_rng(seed + 7), max(1, int(n * share)), list(getattr(env, "buttons", ()))
    start = np.array(start_pad(env.factors))
    st = torch.as_tensor(start, device=dev)
    pads, exe, aim = np.tile(start, (n, 1)), np.tile(start, (n, 1)), torch.zeros(n, 2)
    left, goal, gid = torch.zeros(n, dtype=torch.long, device=dev), None, [None] * n
    gat, gdl, gname, gsrc = np.zeros(n, np.int64), np.zeros(n, np.int64), [""] * n, [""] * n
    presses, applied, sticks = np.zeros(len(env.factors) - 1, np.int64), np.zeros(len(env.factors) - 1, np.int64), np.zeros(env.factors[0], np.int64)
    stats, ftp, rtl, row, tok3, lastjump, lat, game = collections.Counter(), [], [], None, None, np.zeros(n), collections.defaultdict(list), {}
    cfile, queue, recent = run / "commands.jsonl", [], [collections.deque(maxlen=17) for _ in range(n)]
    cpos = int((run / "commands.pos").read_text()) if (run / "commands.pos").exists() else 0
    tick, base, pend, late_by = tick0, store.rows if store is not None else 0, collections.deque(), getattr(hud, "back", 0)
    tries, feet, hist2, errn, tmade = Tries(run, n, names, env.factors, env.frame_hw, seed), None, np.tile(start, (2, n, 1)), np.full(n, np.nan, np.float32), time.time()
    att = Attempts(run, n, base, tick0, late_by, judge, hz or 10.0)
    tries.count.update(att_number(run))
    led, lstate = Ledger(n), run / "ledger_state.json"
    if lstate.exists():
        led.load(json.loads(lstate.read_text()))
    if hasattr(agent, "plog"):
        agent.plog = str(run / "plans.jsonl")
    trace, payr, pays = open(run / "trace.bin", "ab"), np.zeros(n, np.float32), np.zeros(n, np.uint8)

    writer, wrote, llock, rstats = ThreadPoolExecutor(1), collections.deque(), threading.Lock(), collections.Counter()

    def settle(rw):
        store.add(**rw)
        rix = store.rows - 1
        val, dk = readings(np.asarray(rw["count"])[None], np.asarray(rw["hud"])[None])
        with llock:
            evs = list(led.step(rix, val[0], dk[0], rw["flag"]))
        for e in evs:
            if e["r"]:
                patch(store.root, "r", e["tick"], e["body"], n, e["r"])
            patch(store.root, "rsrc", e["tick"], e["body"], n, e["src"])
            jlog("ledger.jsonl", e | {"row": e["tick"], "tick": int(e["tick"] - base + tick0), "seen_tick": int(rw["tick"][0])})
            with llock:
                rstats["r_" + e["field"]] += 1

    def jlog(name, r):
        with open(run / name, "a") as fh:
            fh.write(json.dumps(r) + "\n")

    def end(i, why, p=None):
        jlog("goals.jsonl", {"kind": "end", "body": int(i), "tick": tick, "goal": gid[i], "name": gname[i], "source": gsrc[i], "why": why, "ticks": int(tick - gat[i]), "deadline": int(gdl[i])} | ({"p": round(float(p), 4)} if p is not None else {}))
        stats["end_" + why] += 1
        if thinker is not None and hasattr(thinker, "ended"):
            thinker.ended(int(i), gid[i], gname[i], why, int(tick - gat[i]), tick, int(gdl[i]))
        att.cut(i, why)
        left[i], gid[i] = 0, None
        goal[i] = 0
        tries.set(i, None)

    def due():
        nonlocal cpos, queue
        if cfile.exists() and cfile.stat().st_size > cpos:
            with open(cfile, "rb") as fh:
                fh.seek(cpos)
                data = fh.read()
            data = data[:data.rfind(b"\n") + 1]
            cpos += len(data)
            for line in data.decode(errors="replace").splitlines():
                try:
                    queue.append(json.loads(line))
                except ValueError:
                    stats["bad_command"] += 1
        now = [c for c in queue if int(c.get("tick", -1)) <= tick]
        queue = [c for c in queue if int(c.get("tick", -1)) > tick]
        return now

    def mem(b, t):
        if not 0 <= b < n:
            return None
        got = [j for tt, j in recent[b] if tt == t] or [r[2] for r in rec.rows[b] if r[0] == t]
        return unjpeg(got[0]) if got else None

    def archived(ref):
        if isinstance(ref, str) and ref.startswith("b") and "-" in ref:
            ref = {"run": str(run), "body": int(ref[1:].split("-")[0]), "tick": int(ref.split("-")[1])}
        if not isinstance(ref, dict) or "tick" not in ref:
            return None
        r = lib.where(ref["run"])
        own = r.resolve() == run.resolve() and int(ref["tick"]) >= tick0
        return {"store": str(r / "store"), "row": base + int(ref["tick"]) - tick0 if own else rowof(r / "store", int(ref["body"]), int(ref["tick"])), "body": int(ref["body"])}

    def command(cs):
        has, todo = (left > 0).cpu().numpy(), []
        for c in cs:
            b = c.get("body", "all")
            room = cap - int(has.sum())
            for i in ([int(b)] if not isinstance(b, str) else [int(x) for x in rng.permutation(n) if not has[x]]):
                if not 0 <= i < n:
                    continue
                if gid[i] is not None and gsrc[i] == "schedule" and c.get("source") != "schedule":
                    stats["kept_schedule"] += 1
                    continue
                if not has[i] and room <= 0:
                    stats["capped"] += 1
                    jlog("goals.jsonl", {"kind": "capped", "body": i, "tick": tick, "goal": str(c.get("goal")), "source": c.get("source", "file")})
                    continue
                if gid[i] is not None and "try" in c and str(c.get("id", c["goal"])) == gid[i]:
                    tries.set(i, c["try"])
                    jlog("goals.jsonl", {"kind": "family", "body": i, "tick": tick, "goal": gid[i], "try": c["try"], "source": c.get("source", "file")})
                    continue
                g = c["goal"]
                g = {"run": str(run), "body": int(g.get("of", i)), "tick": tick - int(g["lag"]), "lag": int(g["lag"])} if isinstance(g, dict) and "lag" in g else g
                frame, ref = lib.resolve(g, offsets, mem)
                if frame is None:
                    stats["unresolved"] += 1
                    jlog("goals.jsonl", {"kind": "unresolved", "body": i, "tick": tick, "goal": str(c.get("goal")), "source": c.get("source", "file")})
                    continue
                room -= not has[i]
                has[i] = True
                todo.append((i, c, frame, ref))
        if not todo:
            return
        fr = torch.from_numpy(np.stack([f if f.shape[:2] == tuple(env.frame_hw) else cv2.resize(f, env.frame_hw[::-1]) for _, _, fs, _ in todo for f in fs])).to(dev)
        with lock, torch.no_grad():
            gt = tokens.encode(eyes(fr)[0])
            gh, k = torch.as_tensor(hud.once(fr.cpu().numpy(), fr, gt), device=dev), len(offsets)
            args = [x.view(len(todo), k, *x.shape[1:]) if moment else x for x in (gt, thumbs(fr), gh)]
            if wants_pad:
                gp = [pads_at(lib.where(r["run"]) / "store", int(r["body"]), [int(r["tick"]) + o for o in offsets]) if isinstance(r, dict) else None for _, _, _, r in todo]
                gp = np.stack([x if x is not None else np.tile(np.r_[env.factors[0] // 2, np.zeros(len(env.factors) - 1, np.int64)], (k, 1)) for x in gp])
                args.append(torch.as_tensor(gp if moment else gp[:, 0], device=dev))
            gv = agent.encode_goal(*args)
        for (i, c, fs, ref), v in zip(todo, gv):
            if gid[i] is not None:
                end(i, "replaced")
            goal[i], left[i], gid[i], gat[i] = v, max(1, min(int(c.get("deadline", horizon)), horizon)), str(c.get("id", c["goal"])), tick
            gdl[i], gname[i], gsrc[i] = int(left[i]), str(c.get("name", "")), str(c.get("source", "file"))
            tries.set(i, c.get("try"))
            att.goal(i, gid[i], gname[i], c.get("note") or (ref.get("note") if isinstance(ref, dict) else None) or (c.get("try") or {}).get("note"), fs[offsets.index(0)] if 0 in offsets else fs[len(fs) // 2])
            stats["commands"] += 1
            jlog("goals.jsonl", {"kind": "command", "body": int(i), "tick": tick, "goal": gid[i], "ref": ref, "name": gname[i], "deadline": int(gdl[i]), "source": gsrc[i]} | {k: c[k] for k in ("shown", "trial", "asked", "from", "target", "try") if k in c})
            if store is not None:
                with open(store.root / "commands.jsonl", "a") as fh:
                    fh.write(json.dumps({"body": int(i), "row": base + tick + 1 - tick0, "deadline": int(gdl[i]), "goal": archived(ref), "tick": tick, "source": gsrc[i], "name": gname[i]}) + "\n")

    zero = np.zeros((n, *env.frame_hw, 3), np.uint8)
    with torch.no_grad():
        zt, zf = tokens.encode(eyes(zero)[0]), torch.from_numpy(zero).to(dev)
        thumbs(zf)
        hud(zero, zf, zt, np.ones(n, bool))
        if foot is not None:
            foot(zt[:, None].repeat(1, 3, 1, 1, 1), zf)
    frames = env.step(pads).copy()
    d, t_obs, t0 = env.dones(), time.perf_counter_ns(), time.time()
    if getattr(agent, "cold", False):
        d = np.ones(n, bool)
    last = snapped = t0
    if hasattr(agent, "prepare"):
        agent.prepare(tick0)
    if learn and hasattr(agent, "start"):
        agent.live_store = store
        agent.start()
    if judge is not None:
        judge.start(run)
    try:
        while time.time() - t0 < minutes * 60 and not (run / "STOP").exists():
            if watch is not None: watch(env.telem(), d, (left > 0).cpu().numpy(), aim, None)
            exe = env.executed_actions() if hasattr(env, "executed_actions") else exe
            seen = env.frame_times_ns() if hasattr(env, "frame_times_ns") else np.full(n, t_obs, np.int64)
            info = env.stats() if hasattr(env, "stats") else {}
            intervals = env.action_intervals() if hasattr(env, "action_intervals") else None
            if intervals is not None:
                wrote.append(writer.submit(append, run / "action_intervals.jsonl", (json.dumps({"tick": tick, "intervals": intervals}) + "\n").encode()))
            if "missed_deadlines" in info and not game:
                game = {k: int(info[k].astype(np.int64).sum()) for k in ("missed_deadlines", "missed_actions")}
            lv = env.live()
            fr = torch.from_numpy(frames).to(dev, non_blocking=True)
            dm = torch.as_tensor(d, device=dev)
            patches, _ = eyes(frames)
            tok = tokens.encode(patches)
            th = thumbs(fr)
            hv, meter, count, died = hud(frames, fr, tok, d)
            att.sense(tick, d, died, meter)
            hvt = torch.as_tensor(hv, device=dev)
            prev = torch.where(dm[:, None], st, torch.as_tensor(exe, device=dev))
            continuous = np.zeros(n, bool)
            if row is not None:
                row["pad"], row["ack"]["ok"] = exe, (exe == row.pop("sampled")).all(1)
                continuous = row["ack"]["ok"].astype(bool) & ~row["ack"]["late"].astype(bool)
                if "applied_action_seq" in info:
                    continuous &= info["applied_action_seq"].astype(np.int64) == row["ack"]["seq"]
                    complete = env.action_intervals_complete() if hasattr(env, "action_intervals_complete") else np.zeros(n, bool)
                    continuous &= np.asarray(complete, bool)
                    if intervals is not None:
                        continuous &= np.array([h is not None and h["from_ns"] == int(row["ack"]["obs_ns"][i]) and
                                                all(np.array_equal(s["pad"], exe[i]) for s in h["segments"])
                                                for i, h in enumerate(intervals)])
                    interval = 1e9 / float(env.deadline_stats()["tick_hz"])
                    elapsed = seen - row["ack"]["obs_ns"]
                    continuous &= (elapsed > 0) & (elapsed <= 1.5 * interval)
                applied += (exe[:, 1:] > 0).sum(0)
                if "applied_action_seq" in info:
                    got = info["applied_action_seq"].astype(np.int64) >= row["ack"]["seq"]
                    lat["ack"] += ((seen - row["ack"]["obs_ns"])[got] / 1e6).tolist()
                    on = seen + np.ceil((row["ack"]["act_ns"] - seen) / (1e9 / 30)) * (1e9 / 30)
                    lat["applied"] += ((on - row["ack"]["obs_ns"])[got] / 1e6).tolist()
                    stats["unacked"] += int((~got).sum())
                    lat["age"] += info["frame_age_ms"].tolist()
                pend.append(row)
            while len(pend) > late_by:
                wrote.append(writer.submit(settle, pend.popleft()))
            while wrote and wrote[0].done():
                wrote.popleft().result()
            if hasattr(agent, "see"):
                agent.see(fr)
            with lock, torch.no_grad():
                if hasattr(agent, "acknowledge"):
                    agent.acknowledge(tick - 1, exe, continuous)
                if hasattr(agent, "acknowledge_intervals") and intervals is not None:
                    agent.acknowledge_intervals(tick - 1, intervals)
                h, z = agent.observe(tok, th, hvt, prev, dm)
                e = getattr(agent, "err", None)
                errn = e.float().cpu().numpy().reshape(n) if torch.is_tensor(e) else np.asarray(e, np.float32).reshape(n) if e is not None else np.full(n, np.nan, np.float32)
                if goal is None:
                    goal = torch.zeros(n, agent.encode_goal(tok[:1], th[:1], hvt[:1]).shape[-1], device=dev)
                for i in np.flatnonzero((d | died) & (left > 0).cpu().numpy()):
                    end(i, "death")
                want = getattr(agent, "want", None)
                if want is not None and want.any() and hasattr(env, "restart"):
                    env.restart(want.copy())
                    for i in np.flatnonzero(want):
                        jlog("events.jsonl", {"tick": tick, "env": int(i), "kind": "restart_asked"})
                    stats["restarts_asked"] += int(want.sum())
                    want[:] = False
                if hasattr(agent, "context"):
                    agent.context([f"{i}|{gid[i]}" in led.paid for i in range(n)], count)
                dist = agent.act(h, z, goal, left)
                act = dist.sample()
                logp = dist.log_prob(act)
                xp = own = tries.busy()
                psrc = np.array(getattr(agent, "src", np.zeros(n, np.uint8)), np.uint8)
                for i in np.flatnonzero(xp):
                    act[i] = torch.as_tensor(tries.pad(i, feet[i] if feet is not None else None), device=dev)
                    psrc[i] = 4
                axp = getattr(agent, "xp", None)
                if axp is not None:
                    xp = xp | np.asarray(axp.cpu() if torch.is_tensor(axp) else axp, bool).reshape(n)
                logp = torch.where(torch.as_tensor(xp, device=dev), torch.full_like(logp, float("nan")), logp)
            act = torch.where(torch.as_tensor(lv, device=dev)[:, None], act, st)
            pads = act.cpu().numpy()
            env.send(pads)
            psrc[~np.asarray(lv, bool)] = 5
            tr = np.zeros(n, TRACE)
            tr["tick"], tr["body"], tr["src"], tr["pad"] = tick, np.arange(n), psrc, pads
            if hasattr(agent, "ptick"):
                tr["ptick"], tr["pver"], tr["ver"] = agent.ptick.cpu().numpy(), agent.pver_of.cpu().numpy(), agent.version
            wrote.append(writer.submit(trace.write, tr.tobytes()))
            t_act = time.perf_counter_ns()
            ftp.append((t_act - t_obs) / 1e6)
            lat["cap"] += ((t_act - seen) / 1e6).tolist()
            late = env.late_actions() if hasattr(env, "late_actions") else np.zeros(n, bool)
            seq = env.submitted_sequences() if hasattr(env, "submitted_sequences") else np.full(n, tick, np.int64)
            ms = env.latency_ms() if hasattr(env, "latency_ms") else None
            if ms is not None and np.isfinite(ms).any():
                rtl.append(float(np.nanmax(ms)))
            presses += (pads[:, 1:] > 0).sum(0)
            sticks += np.bincount(pads[:, 0], minlength=len(sticks))
            cmd = left > 0
            with lock, torch.no_grad():
                p = agent.hit(h, z, goal)
            matched = cmd & (p >= agent.level)
            fam = torch.as_tensor([f is not None for f in tries.fam], device=dev)
            sim = p.float().clamp(0, 1).cpu().numpy()
            for i in np.flatnonzero((cmd & fam).cpu().numpy() & ~tries.busy() & (rng.random(n) < tries.rate(sim, hz or 10.0))):
                a, params = tries.start(i, tick, gid[i])
                att.begin(i, tick, gid[i], a, sim[i], tries.clip(gid[i], i, a), sum(params["ticks"]))
                jlog("goals.jsonl", {"kind": "try", "body": int(i), "tick": tick, "goal": gid[i], "attempt": a, "params": params, "p": round(float(p[i]), 4)})
                jlog("experiments.jsonl", {"kind": "xp", "tick": tick + 1, "env": int(i), "len": sum(params["ticks"]), "goal": gid[i], "attempt": a, "params": params})
                stats["tries"] += 1
            reached, held = matched & ~fam, cmd.cpu().numpy()
            left -= cmd.long()
            payr[:], pays[:], came = 0.0, 0, np.zeros(n, bool)
            if arrive >= 0 and hasattr(agent, "route"):
                rt = np.asarray(agent.route)
                for i in np.flatnonzero(held & (rt >= 0) & (rt <= arrive)):
                    if gid[i] is None:
                        continue
                    with llock:
                        pr = led.pay(i, gid[i])
                    payr[i], pays[i] = payr[i] + pr, pays[i] | (GOAL if pr else 0)
                    jlog("ledger.jsonl", {"body": int(i), "tick": tick, "field": "goal", "goal": gid[i], "route_ticks": int(rt[i]), "r": round(float(pr), 4), "src": int(GOAL) if pr else 0})
                    stats["arrived"] += 1
                    stats["goal_paid"] += pr > 0
                    end(i, "arrived")
                    came[i] = True
                    with llock:
                        lstate.write_text(json.dumps(led.state()))
            for i in np.flatnonzero(reached.cpu().numpy()):
                end(i, "reached", p[i])
            for i in np.flatnonzero((cmd & ~reached & (left <= 0)).cpu().numpy() & ~came):
                end(i, "deadline", p[i])
            stats["commanded"] += int((left > 0).sum())
            stats["ticks"] += n
            if thinker is not None:
                command(thinker(tick, (left > 0).cpu().numpy(), cap - int((left > 0).sum())))
            command(due())
            jump = np.zeros(n) if tok3 is None else (1 - torch.nn.functional.cosine_similarity(tok3[:, 2].float().flatten(1), tok.float().flatten(1), dim=1)).cpu().numpy()
            cuts, lastjump = (lastjump > 0.35) & (jump < 0.15) & ~d, jump
            tok3 = tok[:, None].repeat(1, 3, 1, 1, 1) if tok3 is None else torch.where(dm[:, None, None, None, None], tok[:, None], torch.cat([tok3[:, 1:], tok[:, None]], 1))
            hist2 = np.stack([hist2[1], exe])
            if flow is not None and np.isfinite(tries.pt).all(1).any():
                with torch.no_grad():
                    moved, _ = flow.carry(torch.as_tensor(np.nan_to_num(tries.pt), device=dev)[:, None], tok3[:, 1], tok3[:, 2], torch.as_tensor(hist2.transpose(1, 0, 2), device=dev))
                tries.pt = np.where(np.isfinite(tries.pt), moved[:, 0].float().cpu().numpy(), np.nan).astype(np.float32)
            undated = died.copy()
            for i in np.flatnonzero(died):
                hit = [r for r in pend if r["tick"][0] == tick - late_by] if late_by else []
                if hit:
                    hit[0]["flag"][i] |= 4
                    undated[i] = False
            for kind, m in (("reset", d), ("death", died), ("cut", cuts)):
                for i in np.flatnonzero(m):
                    jlog("events.jsonl", {"tick": tick, "env": int(i), "kind": kind})
                stats[kind] += int(m.sum())
            jp, want = [None] * n, np.flatnonzero((np.arange(n) < film) | (tick % 10 == 0) | (tick % EVERY == 0) | np.array([f is not None for f in tries.fam]) | np.isin(np.arange(n), [o["body"] for o in tries.open]))
            for i, j in zip(want, pool.map(jpeg, frames[want])):
                jp[i] = j
            if tick % EVERY == 0:
                keys.add(tick, jp, tok.float().mean((1, 2)).cpu().numpy())
            tries.frames(tick, jp, pads, errn)
            if xp.any() or any(f is not None for f in tries.fam):
                pl = np.zeros(n, ROW)
                pl["tick"], pl["i"], pl["flag"], pl["cell"], pl["gx"], pl["gy"] = tick, -1, np.where(xp, XP | ACTIVE, 0), pads[:, 0], np.nan_to_num(tries.pt[:, 0]), np.nan_to_num(tries.pt[:, 1])
                wrote.append(writer.submit(append, run / "plan.bin", pl.tobytes()))
            for i in range(n):
                if d[i]:
                    recent[i].clear()
                if tick % 10 == 0:
                    recent[i].append((tick, jp[i]))
            if thinker is not None and hasattr(thinker, "offer") and tick % 10 == 0:
                thinker.offer(jp)
            for i in np.flatnonzero(d | ((tick % PIECE == 0) & (tick > tick0))):
                rec.close(i, {"ticks": int(tick), "piece": True})
            for i in range(n):
                rec.add(i, tick, "", pads[i], jp[i])
            if store is not None or foot is not None:
                with torch.no_grad():
                    ft = foot(tok3, fr).float().cpu().numpy() if foot is not None else np.zeros((n, 5), np.float32)
                feet = ft[:, :2] if foot is not None else None
            if store is not None:
                row = {"tok": tok.cpu().numpy(), "foot": ft, "y": np.full((n, 4, 2), np.inf, np.float16), "flag": (d * 1 | cuts * 2 | undated * 4).astype(np.uint8), "count": count, "tick": np.full(n, tick), "ev": np.zeros(n, np.uint8),
                       "meter": meter, "ms": np.zeros(n, np.uint8), "thumb": th.cpu().numpy(), "hud": hv, "prob": logp.float().cpu().numpy(), "err": errn.astype(np.float16), "sampled": pads.copy(), "r": payr.astype(np.float16), "rsrc": pays.copy(),
                       "ack": np.array([(0, x, c, t_act, s) for x, c, s in zip(late, seen, seq)], ACK)}
            att.step(tick, own, tries.busy(), pads, errn, ft if foot is not None else None, hv, sim, held, gid)
            exe = pads
            tick += 1
            if hz:
                slack = t0 + (tick - tick0) / hz - time.time()
                stats["late"] += int(slack < -0.05)
                time.sleep(max(0.0, slack))
            if time.time() - last >= 60:
                last, f = time.time(), np.asarray(ftp)
                r = {"minutes": round((last - t0) / 60, 1), "tick": tick, "start_tick": tick0, "tps": round((tick - tick0) * n / (last - t0), 1), "ftp_p50": round(float(np.percentile(f, 50)), 2), "ftp_p99": round(float(np.percentile(f, 99)), 2),
                     "ftp_max": round(float(f.max()), 2), "misses": int((f > MISS).sum()), "timed": len(f), "commanded": round(stats["commanded"] / max(1, stats["ticks"]), 4), "uncommanded": round(1 - stats["commanded"] / max(1, stats["ticks"]), 4),
                     "presses": dict(zip(names or map(str, range(len(presses))), presses.tolist())), "executed": dict(zip(names or map(str, range(len(applied))), applied.tolist())), "sticks_used": int((sticks > 0).sum()), "vram_gb": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2) if dev.type == "cuda" else 0.0, "vram_reserved_gb": round(torch.cuda.max_memory_reserved(dev) / 2 ** 30, 2) if dev.type == "cuda" else 0.0}
                r |= {k: v for k, v in stats.items() if k not in ("commanded", "ticks")} | ({"rt_latency_p99": round(float(np.percentile(rtl, 99)), 2)} if rtl else {})
                r |= {f"{k}_{q}": round(float(np.percentile(v, q) if q != "max" else np.max(v)), 2) for k, v in lat.items() if v for q in (50, 95, 99, "max")}
                r |= {"cap_misses": int((np.asarray(lat["cap"]) > MISS).sum())} if lat["cap"] else {}
                if "missed_deadlines" in info:
                    now = {k: int(info[k].astype(np.int64).sum()) for k in ("missed_deadlines", "missed_actions")}
                    r |= {"game_" + k: v - game.get(k, v) for k, v in now.items()}
                    game = now
                r |= (env.deadline_stats() if hasattr(env, "deadline_stats") else {}) | ({"store_rows": store.rows} if store is not None else {})
                r |= (agent.stats() if hasattr(agent, "stats") else {}) | (thinker.stats() if thinker is not None and hasattr(thinker, "stats") else {}) | att.stats() | (judge.stats() if judge is not None else {})
                with llock:
                    r |= {"ledger": led.count, "paid": len(led.paid)} | dict(rstats)
                    rstats.clear()
                    lstate.write_text(json.dumps(led.state()))
                wrote.append(writer.submit(trace.flush))
                ftp, rtl, stats, lat = [], [], collections.Counter(), collections.defaultdict(list)
                log(run, r)
                (run / "commands.pos").write_text(str(cpos))
                if last - tmade >= hour:
                    tmade = last
                    tries.manifest(tick)
                if save and last - snapped >= snap * 60:
                    snapped = last
                    with lock:
                        agent.save(save)
            frames = env.recv().copy()
            d, t_obs = env.dones(), time.perf_counter_ns()
    finally:
        if hasattr(agent, "stop"):
            agent.stop()
        writer.shutdown(wait=True)
        for f in wrote:
            f.result()
        if store is not None:
            if row is not None:
                row["pad"] = row.pop("sampled")
                pend.append(row)
            for r in pend:
                settle(r)
            store.close()
        lstate.write_text(json.dumps(led.state()))
        trace.close()
        keys.flush()
        keys.saver.shutdown(wait=True)
        for o in list(tries.open):
            tries.save(o)
        tries.manifest(tick)
        att.flush(tick)
        if judge is not None:
            judge.close()
        for i in range(n):
            if gid[i] is not None:
                end(i, "censored")
            rec.close(i, {"ticks": int(tick), "censored": True})
        rec.saver.shutdown()
        pool.shutdown()
        (run / "commands.pos").write_text(str(cpos))
        if save:
            agent.save(save)
    return {"ticks": tick, "start_tick": tick0, "presses": dict(zip(names or map(str, range(len(presses))), presses.tolist())), "executed": dict(zip(names or map(str, range(len(applied))), applied.tolist()))}
