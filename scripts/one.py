import argparse
import collections
import json
import math
import os
import queue
import re
import signal
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import CHUNK, NA, NMEM, NPLACE, NSC, STICK, Net, TwoHot, densify, fetch, fit_state, live, mem_gb, mem_tick, move_code, npz_memmap, own_pay, publish, ring_gb, spread, train_loss, windows

CORE = Path("/home/yezus/agent/runs/core")


def jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def weights_for(a):
    return {"rec": 1.0, "cons": a.cons_w, "dec": 0.25, "v": 1.0, "rew": 1.0, "dead": 1.0, "pain": 1.0, "prog": getattr(a, "prog_w", 1.0), "imag": 0.25, "pi": getattr(a, "pi", 10.0),
            "hold": getattr(a, "hold", 1.0), "hold_taught": getattr(a, "hold_taught", 0.0), "out": 1.0, "unit": a.coin_pay, "worth": a.star_pay / a.coin_pay, "goal": 1.0, "gpi": 1.0, "place": 0.5, "inv": 0.5,
            "step": getattr(a, "step_w", 0.0), "estart": float(getattr(a, "event_starts", 0)),
            "mem": getattr(a, "mem", 0.0), "cf": getattr(a, "cf", 0.0), "cf_neg": getattr(a, "cf_neg", 4), "cf_tau": getattr(a, "cf_tau", 0.05), "cf_hard": getattr(a, "cf_hard", 0.0),
            "ent_floor": getattr(a, "ent_floor", 0.0)}


def finite_step(net, opt, loss, clip=10.0):
    if not torch.isfinite(loss):
        opt.zero_grad(set_to_none=True)
        return None
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
    if not math.isfinite(float(gn)):
        opt.zero_grad(set_to_none=True)
        return None
    opt.step()
    return float(gn)


def load_net(path, dev):
    if str(path).startswith("fresh:"):
        net = Net(str(path)[6:]).to(dev)
        return net.eval(), {"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": 0}
    s = torch.load(path, map_location=dev, weights_only=False)
    net = Net(s["cfg"]["size"], ctx=s["cfg"]["ctx"]).to(dev)
    missing, bad = fit_state(net, s["net"])
    if bad:
        raise SystemExit(f"{path} does not fit the one network: missing {bad}")
    if any(not k.startswith(("screen_delta", "steer_", "intent_stick", "intent_folded", "retry.", "verbs.")) for k in missing):
        s = dict(s, opt=None)
    return net.eval(), s


def words_of(sentences, brief):
    from transformers import AutoModel, AutoTokenizer
    p = Path.home() / "models" / "embeddinggemma-2"
    tok, m = AutoTokenizer.from_pretrained(p), AutoModel.from_pretrained(p).eval()
    ref = [x.strip(" -") for x in brief.splitlines() if len(x.strip(" -")) > 20]
    with torch.no_grad():
        b = tok(list(sentences) + ref, return_tensors="pt", padding=True, truncation=True, max_length=128)
        h, k = m(**b).last_hidden_state.float(), b["attention_mask"][..., None].float()
    e = torch.nn.functional.normalize((h * k).sum(1) / k.sum(1), dim=-1)
    return torch.nn.functional.normalize(e[:len(sentences)] - e[len(sentences):].mean(0), dim=-1)


def tell(net, known, sentences, brief, words=words_of):
    new = [g for g in dict.fromkeys(sentences) if g not in known]
    if new:
        with torch.no_grad():
            encoded = words(new, brief).to(net.words)
            net.grow_words(len(known) + len(new))
            net.words[len(known):len(known) + len(new)] = encoded
    known = list(known) + new
    return known, np.array([known.index(g) for g in sentences])


BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
NB = 7
NOPAD = np.array([12] + [0] * NB, np.uint8)
ZT = 3
PERIOD = 3600.0


def pads(act, n):
    out = np.zeros((n, 1 + len(BUTTONS)), np.int64)
    out[:, :1 + NB] = act
    return out


def smooth3(v):
    v = np.asarray(v, np.float64)
    return np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3, mode="valid")


def combo_masks(texts, names):
    idx = {n.upper().replace("-", "_"): j for j, n in enumerate(names)}
    out = []
    for s in texts or []:
        steps = []
        clean = re.sub(r"\b(STICK|HOLD|HELD|STILL|STAND|STANDING|NEUTRAL)\b", " ", str(s).upper().replace("-", "_"))
        for step in re.split(r",|\bTHEN\b|;|->", clean):
            parts = [p for p in re.split(r"\+|\s+", step) if p]
            bits = [idx[p] for p in parts if p in idx]
            if parts and bits and len(bits) == len(parts):
                steps.append(sum(1 << b for b in set(bits)))
            elif parts:
                steps = []
                break
        if steps:
            out.append(tuple(steps[:4]))
    return sorted(set(out))


def says_still(texts):
    return any(re.search(r"\b(still|neutral|stand(ing)? still|no direction)\b", str(s).lower()) for s in texts or [])


class TerraBar:
    def __init__(self, q=50.0, w=64, need=24):
        self.q, self.w, self.need, self.hist = float(q), int(w), int(need), []

    def value(self):
        return float(np.percentile(self.hist[-self.w:], self.q)) if len(self.hist) >= self.need else None

    def add(self, vals):
        self.hist.append(float(smooth3(vals).max()))


class Senses:
    def __init__(self, n, device, reader):
        from couch.agent.climb import Sense
        from couch.agent.hud import Reader
        from couch.agent.replay import Tokens
        from couch.perception.encoder import Eyes
        self.n, self.dev = n, torch.device(device)
        self.eyes = Eyes(self.dev, batch_size=n)
        self.tokens = Tokens().to(self.dev)
        self.tokens.load_state_dict({k[7:]: v for k, v in torch.load(CORE / "senses" / "tokens_start.pt", map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
        self.lives = Reader(str(CORE / "senses" / "lives_head.pt"), self.dev)
        self.counters = Reader(reader, self.dev) if reader else None
        self.sense = Sense(n, 0.1252)
        self.read = None

    @torch.no_grad()
    def __call__(self, t, frames, first):
        tok = self.tokens.encode(self.eyes(frames)[0])
        lum = frames[:, ::4, ::4].reshape(self.n, -1).mean(1)
        dark = (lum < 24) | (lum > 250)
        lives = np.where(dark, -1, self.lives(frames)["lives"])
        mt = tok.float().mean((1, 2)).cpu().numpy()
        self.read = self.counters(frames) if self.counters is not None else None
        return tok, lives, dark, self.sense.step(t, dark, lives, mt, first)


class Scalars:
    def __init__(self, n):
        self.n = n
        self.health, self.lives, self.t_restart, self.life0 = np.full(n, -1.0), np.full(n, -1.0), np.zeros(n), np.full(n, -1)

    def step(self, t, first, dark, sensed, lives, counters, start):
        first, dark = np.asarray(first, bool), np.asarray(dark, bool)
        self.t_restart[first] = t
        new = first | (np.asarray(start) != self.life0)
        self.health[new], self.life0 = -1.0, np.asarray(start).copy()
        s = np.asarray(sensed, float)
        self.health = np.where((s >= 0) & ~dark, s, self.health)
        lv = np.asarray(lives, float)
        self.lives = np.where((lv >= 0) & ~dark, lv, self.lives)
        sc = np.zeros((self.n, NSC), np.float32)
        sc[:, 0], sc[:, 1] = np.clip(self.health, 0, 8) / 8.0, self.health >= 0
        sc[:, 2], sc[:, 3] = np.clip(self.lives, 0, 8) / 8.0, self.lives >= 0
        if counters is not None:
            sc[:, 4], sc[:, 5] = np.clip(counters.coin_ref, 0, 100) / 100.0, np.clip(counters.star_ref, 0, 120) / 120.0
        sc[:, 6] = np.clip(t - self.t_restart, 0, PERIOD) / PERIOD
        sc[:, 7] = np.clip(t - np.asarray(start), 0, PERIOD) / PERIOD
        return sc


class Telem:
    COLS = ("level", "pos", "health", "action", "stars", "cam_yaw")

    def __init__(self, run):
        self.dir, self.rows, self.k0 = Path(run) / "telem", [], 0
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, tel):
        if not self.rows:
            self.k0 = t
        row = (tel["level"].astype(np.int16), np.stack([tel["x"], tel["y"], tel["z"]], 1).astype(np.float32),
               tel["health"].astype(np.int16), tel["action"].astype(np.uint32), tel["stars"].astype(np.int16))
        names = tel.keys() if isinstance(tel, dict) else tel.dtype.names
        if "cam_yaw" in names:
            row += (tel["cam_yaw"].astype(np.int16),)
        self.rows.append(row)
        if len(self.rows) >= 600:
            self.flush()

    def flush(self):
        if self.rows:
            cols = self.COLS[:len(self.rows[0])]
            np.savez(self.dir / f"t{self.k0:08d}.npz", **{c: np.stack([r[j] for r in self.rows]) for j, c in enumerate(cols)})
            self.rows = []


class Archive:
    def __init__(self, run, every=1000, size=96, stride=1):
        self.dir, self.every, self.buf, self.t0, self.threads, self.size, self.stride = Path(run) / "archive", every if size else 100, [], 0, [], size, max(1, int(stride))
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, frames, act, lives, first):
        import cv2
        if t % self.stride:
            return
        if not self.buf:
            self.t0 = t
        self.buf.append(([cv2.resize(f, (self.size, self.size * 3 // 4), interpolation=cv2.INTER_AREA) if self.size else f.copy() for f in frames], act, lives, first))
        if len(self.buf) >= self.every:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        buf, t0, self.buf = self.buf, self.t0, []
        th = threading.Thread(target=self._write, args=(buf, t0), daemon=True)
        th.start()
        self.threads = [x for x in self.threads if x.is_alive()] + [th]

    def _write(self, buf, t0):
        import cv2
        jp = [cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1] for row in buf for f in row[0]]
        off = np.cumsum([0] + [len(j) for j in jp])
        np.savez(self.dir / f"a{t0:08d}.npz", jpg=np.concatenate(jp), off=off, act=np.stack([r[1] for r in buf]), lives=np.stack([r[2] for r in buf]),
                 first=np.stack([r[3] for r in buf]), n=len(buf[0][0]), stride=self.stride)

    def close(self):
        self.flush()
        for th in self.threads:
            th.join()


def pick_reviews(cand, spans, k, rng, new_only=False):
    sp = [spans.get((q[0], q[1]), (0, 0, -1e9, "", -1e9, 0)) for q in cand]
    claim = np.array([x[4] if len(x) > 4 else x[2] for x in sp])
    new = np.array([x[5] if len(x) > 5 else 0 for x in sp])
    order = np.argsort(-claim, kind="stable")
    hot = [cand[j] for j in order[:k // 2] if not new_only or claim[j] > 0 or new[j] > 0]
    nov = [cand[j] for j in sorted(order[k // 2:], key=lambda j: -new[j])[:k // 4] if new[j] > 0]
    rest = [] if new_only else [q for q in cand if q not in hot and q not in nov]
    return hot, nov, hot + nov + [rest[j] for j in rng.permutation(len(rest))[:k - len(hot) - len(nov)]]


class FrontierPay:
    def __init__(self, n, need=20, keep=400):
        self.need, self.keep = need, keep
        self.best, self.peak, self.claim, self.lay = np.zeros(n), np.full(n, -np.inf), np.zeros(n), np.zeros(n, int)
        self.all, self.hist = [], {}

    def ref_of(self, L):
        h = self.hist.get(int(L), [])
        if len(h) >= self.need:
            return np.asarray(h, np.float64)
        return np.asarray(self.all, np.float64) if int(L) <= 0 and len(self.all) >= self.need else None

    @property
    def ref(self):
        return self.ref_of(-1)

    def level(self):
        r = self.ref
        return float(np.median(r)) if r is not None else None

    def thr(self, q):
        out = np.full(len(self.best), np.nan)
        for L in np.unique(self.lay):
            r = self.ref_of(L)
            if r is not None:
                out[self.lay == L] = np.quantile(r, q)
        return out

    def phi(self, p, r):
        return float(np.maximum(0.0, p - r).mean())

    def reset(self, i):
        if np.isfinite(self.peak[i]):
            L = int(self.lay[i])
            self.hist[L] = (self.hist.get(L, []) + [float(self.peak[i])])[-self.keep:]
            self.all = (self.all + [float(self.peak[i])])[-self.keep:]
            for j in np.flatnonzero(np.isfinite(self.peak)):
                r = self.ref_of(self.lay[j])
                if r is not None:
                    self.best[j] = self.phi(self.peak[j], r)
        self.best[i], self.peak[i], self.claim[i] = 0.0, -np.inf, 0.0

    def __call__(self, phis, lit):
        out = []
        for i in np.flatnonzero(lit):
            p = float(phis[i])
            if p <= self.peak[i]:
                continue
            first = not np.isfinite(self.peak[i])
            self.peak[i] = p
            r = self.ref_of(self.lay[i])
            if r is None:
                continue
            v = self.phi(p, r)
            g = 0.0 if first else min(v - self.best[i], 10.0 - self.claim[i])
            self.best[i] = v
            if g > 1e-4:
                self.claim[i] += g
                out.append((int(i), g))
        return out


class Dump:
    def __init__(self, run, stride=3, every=1000):
        self.dir, self.stride, self.every, self.rows, self.toks, self.pays, self.t0, self.threads = Path(run) / "dump", stride, every, [], [], [], 0, []
        self.screens, self.exec_ok = [], []
        self.dir.mkdir(parents=True, exist_ok=True)

    def pay(self, row, i, v, kind):
        self.pays.append((int(row), int(i), float(v), int(kind)))

    def add(self, t, tok, h, pad, lid, lit, first, sc, phi, phis, fresh, peak, screen=None, exec_ok=None):
        if not self.rows:
            self.t0 = t
        if self.stride > 0 and (t - self.t0) % self.stride == 0:
            self.toks.append(tok.copy())
        if screen is not None:
            if (t - self.t0) % CHUNK == 0:
                self.screens.append(screen.detach().half().cpu().numpy())
            self.exec_ok.append(exec_ok.copy())
        self.rows.append((h.astype(np.float16), pad.astype(np.uint8), np.asarray(lid, np.int32).copy(), np.asarray(lit, bool).copy(), np.asarray(first, bool).copy(), sc.astype(np.float16),
                          np.asarray(phi, np.float32).copy(), np.asarray(phis, np.float32).copy(), np.asarray(fresh, bool).copy(), np.asarray(peak, np.float32).copy()))
        if len(self.rows) >= self.every:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        rows, toks, pays, t0 = self.rows, self.toks, self.pays, self.t0
        self.rows, self.toks, self.pays = [], [], []
        screens, ok = self.screens, self.exec_ok
        self.screens, self.exec_ok = [], []
        th = threading.Thread(target=self._write, args=(rows, toks, pays, t0, screens, ok), daemon=True)
        th.start()
        self.threads = [x for x in self.threads if x.is_alive()] + [th]

    def _write(self, rows, toks, pays, t0, screens, ok):
        cols = ("h", "pad", "lid", "lit", "first", "sc", "phi", "phis", "fresh", "peak")
        tmp = self.dir / f".d{t0:08d}.tmp.npz"
        screen_data = {"e": np.stack(screens), "e_stride": CHUNK, "exec_ok": np.stack(ok)} if screens else {}
        np.savez(tmp, tok=np.stack(toks) if toks else np.zeros(0, np.int8), stride=self.stride, pay=np.asarray(pays, np.float64).reshape(-1, 4), **screen_data, **{c: np.stack([r[j] for r in rows]) for j, c in enumerate(cols)})
        tmp.replace(self.dir / f"d{t0:08d}.npz")

    def close(self):
        self.flush()
        for th in self.threads:
            th.join()


class Lives:
    def __init__(self, run, n, lid0=0):
        self.path, self.n = Path(run) / "lives.jsonl", n
        self.lid, self.start, self.paid, self.vpeak = np.full(n, int(lid0)), np.zeros(n, int), np.zeros(n), np.full(n, -1e9)
        self.claim, self.new, self.fires, self.peak = np.zeros(n), np.zeros(n, int), np.zeros(n, int), np.full(n, -1.0)
        self.spans, self.star_at, self.coins = {}, {}, np.zeros(n, int)

    def end(self, i, t, why, lay=0, plan=1):
        jsonl(self.path, {"body": int(i), "life": int(self.lid[i]), "start": int(self.start[i]), "end": int(t), "why": why, "plan": int(plan), "paid": round(float(self.paid[i]), 4), "coins": int(self.coins[i]),
                          "vpeak": round(float(self.vpeak[i]), 4), "claim": round(float(self.claim[i]), 4), "new_places": int(self.new[i]), "fires": int(self.fires[i]),
                          "peak": round(float(self.peak[i]), 4), "lay": int(lay)})
        star = 1e6 if why == "star" else 0.0
        self.spans[(int(i), int(self.lid[i]))] = (int(self.start[i]), int(t), float(self.vpeak[i]) + star, why, float(self.claim[i]) + star, int(self.new[i]))
        self.lid[i] += 1
        self.start[i], self.paid[i], self.vpeak[i], self.claim[i], self.new[i], self.fires[i], self.peak[i], self.coins[i] = t, 0.0, -1e9, 0.0, 0, 0, -1.0, 0

    def mark_star(self, i, t):
        for k, s in self.spans.items():
            if k[0] == i and s[0] <= t < s[1] and s[3] != "star":
                self.spans[k] = (s[0], s[1], s[2] + 1e6, "star", s[4] + 1e6, s[5])
                self.star_at[k] = int(t)


def label(ring, i, row, lo, hi, j):
    if ring is None or not (ring.lo() <= row < ring.t):
        return 0
    rs = np.arange(max(int(lo), ring.lo()), min(int(hi), ring.t - 1) + 1)
    k, r0 = rs % ring.c, row % ring.c
    m = (ring.lit[k, i] == ring.lit[r0, i]) & (ring.lid[k, i] == ring.lid[r0, i])
    ring.pl[k[m], i] = j
    return int(m.sum())


TOUR = {"type": "object", "properties": {"best": {"type": "array", "items": {"type": "integer"}}}, "required": ["best"], "additionalProperties": False}
PLAN = {"type": "object", "properties": {"steps": {"type": "array", "items": {"type": "object", "properties": {"n": {"type": "integer"}, "places": {"type": "array", "items": {"type": "integer"}}},
        "required": ["n", "places"], "additionalProperties": False}}}, "required": ["steps"], "additionalProperties": False}
CHECK = {"type": "object", "properties": {"frames": {"type": "array", "items": {"type": "object", "properties": {"n": {"type": "integer"}, "progress": {"type": "number"}},
         "required": ["n", "progress"], "additionalProperties": False}}, "done": {"type": "boolean"}, "milestone": {"type": "string"}, "other": {"type": "boolean"},
         "frame": {"type": "integer"}, "what": {"type": "string"}}, "required": ["frames", "done", "milestone", "other", "frame", "what"], "additionalProperties": False}


def key_of(s):
    return " ".join(str(s or "").lower().split())


def star_key(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", "", str(s or "").lower().replace("\u2019", "'")).split())


def same_star(a, b):
    a, b = star_key(a), star_key(b)
    if not a or not b:
        return False
    short, long_ = sorted((a, b), key=len)
    return a == b or (len(short.split()) >= 2 and long_.endswith(" " + short))


def by_name(miles, rubrics, canon=star_key):
    plans = [json.load(open(f)).get("stars", []) for f in sorted(Path(rubrics).glob("stars*.json"), key=lambda f: int(f.stem[5:]) if f.stem[5:].isdigit() else 10 ** 6)]
    out = {}
    for (st, nm), mid in sorted(miles.items(), key=lambda kv: kv[1]):
        if len(st) <= 2:
            j = ord((st.upper() or "?")[0]) - 65
            hit = [pl[j]["star"] for pl in plans if 0 <= j < len(pl) and any(key_of(x.get("name")) == key_of(nm) for x in pl[j].get("milestones", []))]
            first = [pl[j]["star"] for pl in plans[:1] if 0 <= j < len(pl)]
            st = (hit or first or [st])[0]
        out.setdefault((canon(st), key_of(nm)), mid)
    return out


def unique_ids(miles):
    out, seen, top = {}, set(), max(miles.values(), default=-1)
    for k, v in miles.items():
        if v in seen:
            top += 1
            v = top
        seen.add(v)
        out[k] = v
    return out


class Places:
    SCHEMA = {"type": "object", "properties": {"canon": {"type": "array", "items": {"type": "string"}}, "map": {"type": "array", "items": {"type": "object", "properties": {
              "name": {"type": "string"}, "index": {"type": "integer"}}, "required": ["name", "index"], "additionalProperties": False}}}, "required": ["canon", "map"], "additionalProperties": False}

    def __init__(self, run, path="", most=NPLACE - 1, every=60.0):
        self.run, self.most, self.every = Path(run), most, every
        self.canon, self.map, self.pending, self.fut, self.t_next = [], {}, {}, None, 0.0
        if path and Path(path).exists():
            d = json.load(open(path))
            self.canon, self.map = list(d.get("canon", []))[:most], {k: int(v) for k, v in d.get("map", {}).items() if 0 <= int(v) < most}
        self.stats = {"named": 0, "labelled": 0, "mapped": 0, "asks": 0}

    @staticmethod
    def key(name):
        return " ".join(re.findall(r"[a-z0-9']+", str(name).lower()))

    def add(self, i, row, name, ring, lo=None, hi=None):
        k = self.key(name)
        if not k:
            return -1
        self.stats["named"] += 1
        lo, hi = (row, row) if lo is None else (lo, hi)
        j = self.map.get(k)
        if j is None:
            rows = self.pending.setdefault(k, [])
            if len(rows) < 200:
                rows.append((int(i), int(row), int(lo), int(hi)))
            if len(self.pending) > 20000:
                for q in sorted(self.pending, key=lambda q: len(self.pending[q]))[:5000]:
                    self.pending.pop(q)
            return -1
        self.stats["labelled"] += label(ring, i, row, lo, hi, j)
        return j

    def prompt(self, names, fixed=False):
        canon = "; ".join(f"{j}: {c}" for j, c in enumerate(self.canon)) or "(none yet)"
        how = ("Use only these canonical places and keep the list exactly as it is; give index -1 to a name that fits none of them. " if fixed else
               "When none fits, add a new canonical place with a short name of your own after the existing ones, keeping their order and indices. ")
        return ("You named the places shown in frames of an agent's own play of a video game. Group the names into canonical places a player would recognise, "
                f"at most {self.most} in all. The canonical places so far (index: name): {canon}. New names: " + "; ".join(names) + ". For every new name give the index of "
                "the canonical place it belongs to. " + how + "Answer with JSON {\"canon\": [<every canonical place name, the existing ones first, in order>], \"map\": "
                "[{\"name\": <a new name exactly as given>, \"index\": <its canonical index>}, ...]}.")

    def apply(self, ans, ring=None):
        canon = [str(c) for c in (ans or {}).get("canon") or []][:self.most]
        if canon[:len(self.canon)] == self.canon:
            self.canon = canon
        n = 0
        for m in (ans or {}).get("map") or []:
            k, j = self.key(m.get("name", "")), m.get("index")
            if k and isinstance(j, int) and 0 <= j < len(self.canon):
                self.map[k] = j
                for q in self.pending.pop(k, []):
                    self.stats["labelled"] += label(ring, q[0], q[1], q[2] if len(q) > 2 else q[1], q[3] if len(q) > 3 else q[1], j)
                n += 1
        self.stats["mapped"] += n
        self.save()
        return n

    def step(self, s2, ring, batch=300):
        if self.fut is not None and self.fut.done():
            ans, self.fut = self.fut.result(), None
            self.apply(ans, ring)
        if self.fut is None and self.pending and s2 is not None and time.time() >= self.t_next and not getattr(s2, "capped", False):
            names = sorted(self.pending, key=lambda k: -len(self.pending[k]))[:batch]
            self.fut = s2.ask(self.prompt(names), [], schema=self.SCHEMA, key=f"places{self.stats['asks']:04d}")
            self.stats["asks"] += 1
            self.t_next = time.time() + self.every

    def save(self):
        tmp = self.run / "places.json.tmp"
        json.dump({"canon": self.canon, "map": self.map}, open(tmp, "w"))
        os.replace(tmp, self.run / "places.json")


class Thinker:
    def __init__(self, a, run, ring, lives, s2, brief, held, places=None):
        from concurrent.futures import ThreadPoolExecutor
        from couch.agent.judge import REVIEW, ZOOM_EVENTS
        self.a, self.run, self.ring, self.lives, self.s2, self.brief, self.held, self.places = a, Path(run), ring, lives, s2, brief, held, places
        for d in ("rubrics", "judge_sheets"):
            (self.run / d).mkdir(parents=True, exist_ok=True)
        self.schema = {"type": "object", "properties": {"frames": REVIEW["properties"]["frames"], "buttons": {"type": "array", "items": {"type": "string"}},
                       "events": ZOOM_EVENTS["properties"]["events"], "star": {"type": "string"}, "milestone": {"type": "string"}, "at": {"type": "array", "items": {"type": "integer"}},
                       "still": {"type": "boolean"}}, "required": ["frames", "buttons", "events", "star", "milestone", "at", "still"],
                       "additionalProperties": False}
        self.rng = np.random.default_rng([a.seed, 7])
        self.goal_of, self.gvotes, self.taught, self.filed = (lambda i: ""), {}, (lambda i: True), (lambda i, lo, hi, name: None)
        self.pool = ThreadPoolExecutor(8)
        self.jpg, self.lid = {}, {}
        self.cur, self.born = np.full(lives.n, -1), np.zeros(lives.n, int)
        self.queue, self.pending, self.notes, self.asks = [], [], {}, {}
        self.tbar = TerraBar(50.0, 64, need=a.bar_need)
        if a.bar_from and Path(a.bar_from).exists():
            rows = [json.loads(x) for x in open(a.bar_from) if x.strip()]
            self.tbar.hist = [float(smooth3(r["progress"]).max()) for r in rows if r.get("kind") == "review" and len(r.get("progress") or []) >= 3][-64:]
        self.t_next, self.t_meter = time.time() + 30.0, 0.0
        self.stats = {"rounds": 0, "asked": 0, "answered": 0, "relabelled": 0, "relabel_new": 0.0, "zoom_asked": 0, "zoomed": 0, "judged": 0, "rated_rows": 0, "filled_rows": 0,
                      "tours": 0, "tour_won": 0, "clips": 0, "checks": 0, "check_answered": 0, "check_done": 0, "check_paid": 0.0, "check_reverted": 0, "check_dropped": 0}
        self.clipbuf = [collections.deque(maxlen=64) for _ in range(lives.n)]
        self.anchors, self.cq, self.checking, self.t_check, self.ev_rows, self.pins_out, self.off = {}, [], [], 0.0, {}, [], 0
        self.rec, self.prec = collections.deque(maxlen=40), collections.deque(maxlen=40)
        self.pays, self.res, self.vault, self.advice, self.note = [], None, None, [], None
        self.paid_rows, self.mtry, self.miles, self.mile_hist, self.cur_mile, self.mile_text = {}, {}, {}, [], -1, {}
        self.star_ids = next((json.load(open(p)) for p in (self.run / "star_ids.json", self.run / "task_ids.json") if p.exists()), {})
        p0 = self.run / "rubrics" / "stars0.json"
        for st in json.load(open(p0)).get("stars", []) if p0.exists() else []:
            self.canon(st.get("star"))
        self.saves = Path(getattr(a, "saves", "") or self.run / "sims")
        self.held_names = {int(k): list(v) for k, v in json.load(open(self.saves / "held.json")).items()} if (self.saves / "held.json").exists() else {}
        self.bm, self.bm_done, self.bm_life, self.t_live = np.full(lives.n, -1), np.full(lives.n, -1), np.full(lives.n, -1), np.zeros(lives.n)
        self.plc, self.phit, self.pcf = {}, {}, {}
        mp = self.run / "milestones.json"
        if mp.exists():
            self.miles = unique_ids(by_name({tuple(k.split("|", 1)): int(v) for k, v in json.load(open(mp)).items()}, self.run / "rubrics", self.canon))
            json.dump({f"{k[0]}|{k[1]}": v for k, v in self.miles.items()}, open(mp, "w"), indent=1)
        hp = self.run / "mile_hist.json"
        if hp.exists():
            self.mile_hist = [(int(x[0]), float(x[1]), int(x[2]) if len(x) > 2 else -1) for x in json.load(open(hp))][-96:]
        elif a.bar_from and Path(a.bar_from).exists():
            rows = [json.loads(x) for x in open(a.bar_from) if x.strip()]
            self.mile_hist = [(int(r["mile"]), float(smooth3(r["progress"]).max()), int(r.get("held", -1))) for r in rows if r.get("kind") == "review" and int(r.get("mile", -1)) >= 0
                              and len(r.get("progress") or []) >= 3][-96:]
        self.regroup()
        for q in sorted((self.run / "rubrics").glob("stars*.json")):
            if q.stem[5:].isdigit():
                self.notes[int(q.stem[5:])] = json.load(open(q)).get("stars", [])
        if (self.run / "rubrics" / "stars0.json").exists():
            for (st, nm), mid in self.miles.items():
                self.name_mile(mid, st, nm, 0)

    def book(self, h, names=()):
        from couch.agent.judge import GAME_RUBRIC, game_rubric_prompt
        if h in self.notes:
            return self.notes[h]
        p = self.run / "rubrics" / f"stars{h}.json"
        if p.exists():
            self.notes[h] = json.load(open(p))["stars"]
            return self.notes[h]
        f = self.asks.get(h)
        if f is None:
            self.asks[h] = self.s2.ask(game_rubric_prompt(self.brief, h, most=8, fine=True), [], schema=GAME_RUBRIC, key=f"rubric{h}")
        elif f.done():
            ans = f.result() or {}
            del self.asks[h]
            if ans.get("stars"):
                json.dump(ans, open(p, "w"), indent=1)
                self.notes[h] = ans["stars"]
                return self.notes[h]
        return None

    def mkey(self, m):
        return next((k for k, v in self.miles.items() if v == m), None)

    def mile_id(self, star, name, held):
        key = (self.canon(star), key_of(name))
        if not key[1] or not key[0]:
            return -1
        if key not in self.miles:
            self.miles[key] = max(self.miles.values(), default=-1) + 1
            json.dump({f"{k[0]}|{k[1]}": v for k, v in self.miles.items()}, open(self.run / "milestones.json", "w"), indent=1)
        m = self.miles[key]
        if m not in self.mile_text:
            self.name_mile(m, key[0], name, held)
        return m

    def after(self, m, held, most=1):
        k = self.mkey(m)
        if k is None or m not in self.mile_text:
            return []
        return [q for q in (self.mile_id(k[0], n, held) for n, _ in self.ladder(m, held, most + 1)[1:]) if q >= 0]

    def vote_miles(self):
        return np.array([self.gvotes[self.goal_of(i)] if self.goal_of(i) in self.gvotes else self.votes.get(tuple(sorted(self.held_names.get(i, []))), self.cur_mile) for i in range(self.lives.n)])

    def current(self):
        return list(dict.fromkeys(m for m in [self.cur_mile] + sorted(self.votes.values()) if m >= 0))

    def body_miles(self):
        return self.vote_miles()

    def canon(self, name):
        k = star_key(name)
        if not k:
            return ""
        known = next((q for q in self.star_ids if same_star(q, k)), None)
        if known is None and len(self.star_ids) < 160:
            self.star_ids[k] = len(self.star_ids)
            json.dump(self.star_ids, open(self.run / "star_ids.json", "w"), indent=1)
            known = k
        return known or k

    def star_of(self, letter, plan):
        j = ord((str(letter or "?").strip().upper() or "?")[0]) - 65
        return self.canon(plan[j].get("star")) if 0 <= j < len(plan) else ""

    def plan_for(self, i, h):
        mine = self.held_names.get(int(i), [])[:max(0, int(h))]
        rub = self.book(h, mine)
        if rub is None:
            return None
        rub = [x for x in rub if not any(same_star(x.get("star"), q) for q in mine)] or rub
        return [x for x in rub if same_star(x.get("star"), self.goal_of(int(i)))] or rub

    def took(self, i):
        name = self.canon(self.mile_text.get(int(self.body_miles()[i]), ("",))[0])
        if name and not any(same_star(name, q) for q in self.held_names.setdefault(int(i), [])):
            self.held_names[int(i)].append(name)
            json.dump({str(k): v for k, v in self.held_names.items()}, open(self.saves / "held.json", "w"), indent=1)
            self.regroup()

    def named(self, i, name, h):
        name = self.canon(name)
        v = self.held_names.setdefault(int(i), [])
        if name and len(v) > h and not same_star(v[h], name) and not any(same_star(name, q) for q in v[:h]):
            v[h] = name
            json.dump({str(k): w for k, w in self.held_names.items()}, open(self.saves / "held.json", "w"), indent=1)
            self.regroup()
            self.stats["star_renamed"] = self.stats.get("star_renamed", 0) + 1

    def unheld(self, i, k):
        v = self.held_names.get(int(i), [])
        if len(v) <= k:
            return 0
        self.held_names[int(i)] = v[:k]
        json.dump({str(q): w for q, w in self.held_names.items()}, open(self.saves / "held.json", "w"), indent=1)
        self.regroup()
        return len(v) - k

    @staticmethod
    def frames_for(ks, k, tries, span=30):
        if not ks:
            return []
        even = lambda q, m: [q[s] for s in sorted(set(np.linspace(0, len(q) - 1, m).round().astype(int).tolist()))] if q and m > 0 else []
        near = [t for t in ks if any(0 <= t - s <= span for s in tries)]
        if not near:
            return even(ks, k)
        m = min(k // 2, len(near))
        return sorted(set(even(ks, k - m)) | set(even(near, m)))

    def name_mile(self, mid, star, name, held):
        sname = star
        for st in (self.book(held) or []) + [x for v in self.notes.values() for x in v]:
            if same_star(st.get("star"), sname):
                looks = next((m.get("looks", "") for m in st.get("milestones", []) if key_of(m.get("name")) == key_of(name)), "")
                self.mile_text[mid] = (st.get("star", ""), str(name), looks)
                return

    def milestone(self, star, name, peak=0.0, h=-1):
        key = (self.canon(star), key_of(name))
        if not key[1] or not key[0]:
            return self.cur_mile
        if key not in self.miles:
            self.miles[key] = max(self.miles.values(), default=-1) + 1
            json.dump({f"{k[0]}|{k[1]}": v for k, v in self.miles.items()}, open(self.run / "milestones.json", "w"), indent=1)
        mid = self.miles[key]
        self.mile_hist = (self.mile_hist + [(mid, max(float(peak), 0.0), int(h))])[-96:]
        json.dump(self.mile_hist, open(self.run / "mile_hist.json", "w"))
        self.regroup()
        return mid

    def rank(self, m):
        key = next((k for k, v in self.miles.items() if v == m), None)
        p = self.run / "rubrics" / "stars0.json"
        if key is None or not p.exists():
            return key, -1
        sname = key[0]
        for st in (self.notes.get(0) or json.load(open(p)).get("stars", [])) + [x for v in self.notes.values() for x in v]:
            if same_star(st.get("star"), sname):
                return key, next((q for q, x in enumerate(st.get("milestones", [])) if key_of(x.get("name")) == key_of(key[1])), -1)
        return key, -1

    def vote(self, held=(), need=3, goal=""):
        star_of = lambda m: (self.rank(m)[0] or ("?",))[0]
        hist = [(m, q) for m, q, h in self.mile_hist if (same_star(star_of(m), goal) if goal else h in (-1, len(held)) and not any(same_star(star_of(m), s) for s in held))][-24:]
        if not hist:
            return -1
        star = collections.Counter()
        for m, q in hist:
            star[star_of(m)] += (1.0 + q) ** 2
        s = max(star, key=star.get)
        cnt, wt = collections.Counter(), collections.Counter()
        for m, q in hist:
            if star_of(m) == s:
                cnt[m] += 1
                wt[m] += (1.0 + q) ** 2
        ok = [m for m, k in cnt.items() if k >= need or wt[m] >= 0.25 * sum(wt.values())] or list(cnt)
        return max(ok, key=lambda m: (self.rank(m)[1], wt[m]))

    def regroup(self):
        keys = {()} | {tuple(sorted(v)) for i, v in self.held_names.items() if 0 <= int(i) < self.lives.n}
        self.votes = {k: self.vote(k) for k in keys}
        self.cur_mile = self.votes[()]
        self.gvotes = {g: self.vote(goal=g) for g in {self.goal_of(i) for i in range(self.lives.n)} if g}

    @staticmethod
    def enc(f):
        import cv2
        return cv2.imencode(".jpg", np.ascontiguousarray(cv2.resize(f, (256, 192), interpolation=cv2.INTER_AREA)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1]

    def frame(self, k, i):
        import cv2
        return cv2.imdecode(self.jpg[k][i].result(), cv2.IMREAD_COLOR)[..., ::-1]

    @staticmethod
    def raw(f):
        import cv2
        return cv2.imencode(".jpg", np.ascontiguousarray(f[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]

    def anchor(self, i, t, kind, near=0.0):
        if not self.taught(int(i)):
            return
        a, life = self.anchors.get(i), int(self.lives.lid[i])
        if a is not None and (a["life"] != life or t - a["last"] > 20 or t - a["first"] > 40):
            self.clip(i, self.anchors.pop(i))
            a = None
        if a is None:
            self.anchors[i] = {"first": int(t), "last": int(t), "kind": int(kind), "life": life, "near": float(near), "mile": int(self.body_miles()[i])}
        else:
            a["last"], a["kind"], a["near"] = int(t), max(a["kind"], int(kind)), max(a["near"], float(near))

    def sense(self, ev):
        for i, a in self.anchors.items():
            a["sev"] = max(a.get("sev", 0.0), float(ev[i]))

    def ask(self, kind):
        h = self.prec if kind else self.rec
        p = max(float(self.a.ask_min), 1.0 - (float(np.mean(h)) if len(h) >= 10 else 0.0))
        self.stats["ask_p_" + ("claim" if kind else "quiet")] = round(p, 3)
        return self.rng.random() < p

    def lift(self, i, v, kind=1):
        a = self.anchors.get(int(i))
        if a is not None and a["life"] == int(self.lives.lid[i]):
            a["kind"], a["ev"] = max(a["kind"], int(kind)), max(a.get("ev", 0.0), float(v))

    def clog(self, c, what, **kw):
        jsonl(self.run / "clips.jsonl", {"what": what, "body": c["body"], "life": c["life"], "first": c["first"], "last": c["last"], "kind": c["kind"], "near": round(float(c["near"]), 3),
                                         "mile": c["mile"]} | kw)

    def clip(self, i, a):
        own = [(k, f) for k, lf, f in self.clipbuf[i] if lf == a["life"]]
        buf = [(k, f) for k, f in own if a["first"] - 10 <= k <= a["last"] + 30]
        ctx = [(k, f) for k, f in own if a["first"] - 40 <= k <= a["first"] - 20][:1]
        if len(buf) < 6 or a["mile"] not in self.mile_text:
            self.stats["check_dropped"] += 1
            self.clog(a | {"body": int(i)}, "dropped", why="frames" if len(buf) < 6 else "milestone")
            return
        m = int(self.a.check_frames)
        if len(buf) > m:
            buf = [buf[j] for j in sorted(set(np.linspace(0, len(buf) - 1, m).round().astype(int).tolist()))]
        pre = [float(v[i]) for k, v in self.phit.items() if a["first"] - 30 <= k < a["first"] and self.lid.get(k, [None] * (i + 1))[i] == a["life"]]
        post = [float(v[i]) for k, v in self.phit.items() if a["last"] <= k <= a["last"] + 30 and self.lid.get(k, [None] * (i + 1))[i] == a["life"]]
        rise = round(max(post) - float(np.mean(pre)), 3) if pre and post else None
        if a["kind"] == 0 and any(same_star(self.mile_text.get(a["mile"], ("",))[0], q) for q in self.held_names.get(int(i), [])):
            self.stats["held_skip"] = self.stats.get("held_skip", 0) + 1
            self.clog(a | {"body": int(i)}, "screened", rise=rise, why="held")
            return
        if getattr(self.a, "ask_gate", 0) and not self.ask(a["kind"]):
            self.stats["unasked"] = self.stats.get("unasked", 0) + 1
            self.clog(a | {"body": int(i)}, "screened", rise=rise, why="student")
            return
        screen = getattr(self.a, "screen", 0.0)
        if screen > 0 and a["kind"] == 0 and rise is not None and rise < screen and self.rng.random() >= getattr(self.a, "audit", 0.1):
            self.stats["screened"] = self.stats.get("screened", 0) + 1
            self.clog(a | {"body": int(i)}, "screened", rise=rise)
            return
        self.cq.append({"body": int(i), "life": a["life"], "ticks": [k for k, _ in ctx + buf], "jpg": [f for _, f in ctx + buf], "first": a["first"], "last": a["last"], "kind": a["kind"], "sev": float(a.get("sev", 0.0)),
                        "near": a["near"], "mile": a["mile"], "held": int(self.held(i)), "ctx": len(ctx), "born": time.time()})
        self.stats["clips"] += 1
        self.clog(self.cq[-1], "made", frames=len(self.cq[-1]["ticks"]), rise=rise, audit=bool(screen > 0 and a["kind"] == 0 and rise is not None and rise < screen))
        if len(self.cq) > 48:
            self.cq.sort(key=lambda c: (c["kind"], c["near"], c["born"]))
            self.stats["check_dropped"] += len(self.cq) - 40
            for c in self.cq[:-40]:
                self.clog(c, "dropped", why="queue")
            self.cq = self.cq[-40:]

    def ladder(self, m, held, most=4):
        star, name, looks = self.mile_text[m]
        for s in (self.book(held) or []) + [x for v in self.notes.values() for x in v]:
            if same_star(s.get("star"), star):
                ms = s.get("milestones", [])
                j = next((q for q, x in enumerate(ms) if key_of(x.get("name")) == key_of(name)), None)
                if j is not None:
                    return [(str(x.get("name", "")), str(x.get("looks", ""))) for x in ms[j:j + most]]
        return [(name, looks)]

    def check_text(self, c):
        star, name, _ = self.mile_text[c["mile"]]
        lad, bar = self.ladder(c["mile"], c["held"]), self.tbar.value()
        return ("What the game's manual and its own screens tell a player:\n" + self.brief + "\n"
                f"An agent learning to play this game from its own experience is going for the star \"{star}\". Its next milestones toward that star, starting with the one it works on now: "
                + "; ".join(f"{j + 1}. {n}: {lk}" for j, (n, lk) in enumerate(lad)) + "\n"
                f"The image shows {len(c['ticks'])} frames of one try by the agent at the place where it works on \"{name}\", in time order, each labelled with its number and its time in seconds "
                "from the try's first button press" + (", and frame 1 is from a little earlier, to show the world before the try" if c["ctx"] else "") + ". Look closely, frame by frame, at what "
                "Mario's move does to the world. Did this try complete one of those milestones - did the move do what the milestone needs, so that the world changed and stays changed? A move that "
                "misses, lands beside the thing it should be made on, or is cut short does not count, and neither does only getting near. Reaching, entering or crossing a place is not a step "
                "here: only a move that changes the world and lasts counts. If it completed none of them, say as \"other\" whether it "
                "completed a step toward some other star that changes the world and lasts - something pounded, pressed, broken, opened, freed, beaten, grabbed, thrown or collected that a star needs. "
                "Also rate every frame, as \"frames\", from 0 (the start of a life) to 100 (touching a new star) on the same scale as your reviews of whole lives" + (f" (lives that get this far "
                f"usually peak near {bar:.0f})" if bar is not None else "") + ": a frame with Mario right where the move must be made, ready to make it, gets a clearly higher number than frames with "
                "him only nearby, and a frame after the move did what the milestone needs gets a higher number still. Use one decimal place. Answer with JSON {\"frames\": [{\"n\": <frame number>, "
                "\"progress\": <0-100>}, ...], \"done\": <true or false>, \"milestone\": \"<the furthest of those milestones completed in these frames, named exactly as above, or empty>\", "
                "\"other\": <true or false>, \"frame\": <the number of the first frame that shows the step completed, or 0>, \"what\": \"<a few words: what Mario did and what changed in the "
                "world>\"}, one frames entry per frame, in order.")

    def checks(self):
        import cv2
        from couch.agent.judge import life_sheets
        for c in [c for c in self.checking if c["fut"].done()]:
            self.checking.remove(c)
            try:
                ans = c.pop("fut").result() or {}
            except Exception:
                ans = {}
            self.verdict(c, ans)
        now = time.time()
        for c in [c for c in self.cq if now - c["born"] > 180.0]:
            self.stats["check_dropped"] += 1
            self.clog(c, "dropped", why="age")
        self.cq = [c for c in self.cq if now - c["born"] <= 180.0]
        if self.s2 is None or not self.cq or len(self.checking) >= int(self.a.check_inflight) or now < self.t_check or self.stats.get("capped"):
            return
        self.cq.sort(key=lambda c: (c["kind"], c["near"], c["born"]))
        c = self.cq.pop()
        self.t_check = now + 60.0 / float(self.a.check_rate)
        t0 = c["first"]
        labels = [f"#{n + 1}  {(k - t0) / 10:+.1f}s" + (" (before)" if n < c["ctx"] else "") for n, k in enumerate(c["ticks"])]
        imgs = life_sheets([cv2.imdecode(f.result(), cv2.IMREAD_COLOR)[..., ::-1] for f in c["jpg"]], labels, cols=4, rows=4, size=(400, 300))
        c["key"] = f"c{self.stats['checks']:04d}_b{c['body']}"
        if self.stats["checks"] < 6:
            for s_, im in enumerate(imgs):
                cv2.imwrite(str(self.run / "judge_sheets" / f"{c['key']}_{s_}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        c["sheet"] = cv2.imencode(".jpg", np.ascontiguousarray(imgs[0][..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
        c.pop("jpg")
        self.clog(c, "checked", key=c["key"])
        c["fut"] = self.s2.ask(self.check_text(c), imgs, schema=CHECK, key=c["key"], scale=1)
        self.checking.append(c)
        self.stats["checks"] += 1

    def verdict(self, c, ans):
        from couch.agent.one import keep
        ring, off, i, life = self.ring, self.off, c["body"], c["life"]
        lad = [key_of(n) for n, _ in self.ladder(c["mile"], c["held"])]
        fr = int(ans["frame"]) if isinstance(ans.get("frame"), (int, float)) else 0
        ladder = bool(ans.get("done")) and key_of(ans.get("milestone")) in lad
        done = (ladder or bool(ans.get("other"))) and c["ctx"] < fr <= len(c["ticks"])
        if ans:
            if ladder:
                self.rec.append(c.get("sev", 0.0) > 0.5)
            if c["kind"]:
                self.prec.append(bool(ladder))
            self.stats["recall"] = round(float(np.mean(self.rec)), 3) if self.rec else None
            self.stats["precision"] = round(float(np.mean(self.prec)), 3) if self.prec else None
        target = float(self.a.check_pay) if ladder else float(self.a.event_pay)
        self.stats["check_answered"] += bool(ans)
        rows = np.arange(max(c["ticks"][c["ctx"]] + off, ring.lo()), min(c["ticks"][-1] + off, ring.t - 1) + 1)
        rows = rows[ring.lid[rows % ring.c, i] == life] if len(rows) else rows
        evr, full = self.ev_rows.setdefault((i, life), set()), self.paid_rows.setdefault((i, life), {})
        pay, rev, r_ = 0.0, 0, None
        got = sorted((int(f["n"]), float(f["progress"])) for f in ans.get("frames") or [] if isinstance(f, dict) and isinstance(f.get("n"), (int, float))
                     and isinstance(f.get("progress"), (int, float)) and 1 <= int(f["n"]) <= len(c["ticks"]))
        ks = [(int(c["ticks"][n - 1] + off), v) for n, v in got if ring.lo() <= c["ticks"][n - 1] + off < ring.t and ring.lid[(c["ticks"][n - 1] + off) % ring.c, i] == life]
        if len(ks) >= 3 and len(rows):
            self.rate(i, [r for r, _ in ks], [v for _, v in ks], rows[0], rows[-1])
            self.stats["check_rated"] = self.stats.get("check_rated", 0) + len(ks)
        if done:
            r_ = int(c["ticks"][fr - 1] + off)
            if ring.lo() <= r_ < ring.t and ring.lid[r_ % ring.c, i] == life:
                prov = [q for q in evr if abs(r_ - q) <= 30]
                pay = max(0.0, target - sum(v for q, v in full.items() if abs(r_ - q) <= 30) - (float(self.a.ev_pay) if prov else 0.0))
                evr.difference_update(prov)
                full.update({q: float(self.a.ev_pay) for q in prov})
                if pay > 0 and not ring.dead[r_ % ring.c, i] and ring.reward(r_, i, pay):
                    full[r_] = full.get(r_, 0.0) + pay
                else:
                    pay = 0.0
                hit = np.arange(r_ - 2, r_ + 4)
                hit = hit[(hit >= ring.lo()) & (hit < ring.t)]
                ring.ev[hit % ring.c, i] = np.maximum(ring.ev[hit % ring.c, i], 2 if ladder else 1)
                if len(rows):
                    ring.kw[rows % ring.c, i] = 1.0
                store = self.vault if ladder else self.res
                if store is not None:
                    self.stats["vaulted" if ladder else "kept"] = self.stats.get("vaulted" if ladder else "kept", 0) + int(keep(store, ring, r_ - 300, r_ + 120, i) > 0)
                if ladder:
                    if c.get("sheet") is not None:
                        (self.run / "judge_sheets" / f"{c.get('key')}_done.jpg").write_bytes(c["sheet"].tobytes())
                self.stats["check_done" if ladder else "check_other"] = self.stats.get("check_done" if ladder else "check_other", 0) + 1
                self.stats["check_paid"] += pay
            else:
                done = False
        if len(rows):
            k = rows % ring.c
            ring.ev[k[ring.ev[k, i] < 1], i] = 0
        if not done and len(rows):
            for q in [q for q in evr if rows[0] <= q <= rows[-1]]:
                if ring.lo() <= q < ring.t:
                    ring.reward(q, i, -float(self.a.ev_pay))
                evr.discard(q)
                rev += 1
            self.stats["check_reverted"] += rev
        jsonl(self.run / "judge.jsonl", {"key": c.get("key"), "kind": "check", "body": i, "life": life, "ticks": c["ticks"], "ctx": c["ctx"], "first": c["first"], "last": c["last"],
                                         "anchor": c["kind"], "near": round(c["near"], 3), "mile": c["mile"], "row_off": off, "done": done, "ladder": ladder, "answer": ans, "row": r_, "paid": round(pay, 3),
                                         "reverted": rev})

    def tick(self, t, frames, place=None, phi=None, conf=None):
        if t % 2 == 0:
            for i, f in enumerate(frames):
                self.clipbuf[i].append((int(t), int(self.lives.lid[i]), self.pool.submit(self.raw, np.array(f))))
        if t % ZT == 0:
            self.jpg[t] = [self.pool.submit(self.enc, np.array(f)) for f in frames]
            self.lid[t] = self.lives.lid.copy()
            if place is not None:
                self.plc[t] = np.asarray(place).copy()
            if phi is not None:
                self.phit[t] = np.asarray(phi, np.float32).copy()
            if conf is not None:
                self.pcf[t] = np.asarray(conf, np.float32).copy()
        for i in np.flatnonzero(self.lives.lid != self.cur):
            if self.cur[i] >= 0 and self.taught(int(i)):
                why = self.lives.spans.get((int(i), int(self.cur[i])), (0, 0, 0, ""))[3]
                self.queue.append((int(i), int(self.cur[i]), int(self.born[i]), int(t - 1), max(0, int(self.held(i)) - (why == "star"))))
            elif self.cur[i] >= 0:
                self.unpaid((int(i), int(self.cur[i])), self.off)
            self.cur[i], self.born[i] = self.lives.lid[i], t
        old = t - 10 * self.a.judge_keep
        for k in [k for k in self.jpg if k < old]:
            self.jpg.pop(k)
            self.lid.pop(k, None)
            self.plc.pop(k, None)
            self.phit.pop(k, None)
            self.pcf.pop(k, None)
        for q in [q for q in self.mtry if q not in self.lives.spans and q[1] < self.lives.lid[q[0]] - 64]:
            self.mtry.pop(q)
        for q in [q for q in self.paid_rows if q[1] < self.lives.lid[q[0]] - 64]:
            self.paid_rows.pop(q)
        for q in [q for q in self.ev_rows if q[1] < self.lives.lid[q[0]] - 64]:
            self.ev_rows.pop(q)

    def ticks(self, i, life, lo, hi):
        return [k for k in range(lo - lo % ZT, hi + 1, ZT) if k >= lo and k in self.lid and self.lid[k][i] == life]

    def step(self, t, off):
        self.off = off
        for i in [i for i, a in self.anchors.items() if t - a["last"] >= 30 or a["life"] != int(self.lives.lid[i])]:
            self.clip(i, self.anchors.pop(i))
        self.checks()
        if getattr(self.s2, "capped", False) and time.time() >= self.t_meter:
            self.t_meter = time.time() + 1800.0
            w = self.s2.meter()
            if w is not None and w < self.s2.max_weekly and not self.s2.spent():
                self.s2.capped = False
        self.stats["capped"] = bool(getattr(self.s2, "capped", False))
        if self.pending and all(p["fut"].done() for p in self.pending):
            self.collect()
        if not self.pending and time.time() >= self.t_next and not self.stats.get("capped"):
            self.reviews(off)
            self.t_next = time.time() + self.a.judge_every
        if self.places is not None:
            self.places.step(self.s2, self.ring)

    def unpaid(self, q, off):
        span = self.lives.spans.get((q[0], q[1]))
        if span is not None:
            self.judged(q[0], span[0] + off, span[1] + off - 1, 0.0, [], star=span[3] == "star")

    def reviews(self, off):
        import cv2
        from couch.agent.judge import EVENTS, game_review_prompt, life_sheets
        lo = min(self.jpg) if self.jpg else 0
        for q in [q for q in self.queue if q[2] < lo]:
            self.unpaid(q, off)
        self.queue = [q for q in self.queue if q[2] >= lo]
        cand = [q for q in self.queue if q[3] - q[2] >= 10 * self.a.min_life]
        if not cand:
            return
        hot, nov, pick = pick_reviews(cand, self.lives.spans, self.a.judge_review, self.rng, bool(getattr(self.a, "judge_new", 0)))
        self.stats["picked_claim"] = self.stats.get("picked_claim", 0) + len(hot)
        self.stats["picked_new"] = self.stats.get("picked_new", 0) + len(nov)
        sent = 0
        for q in pick:
            i, life, born, end, h = q
            rub = self.plan_for(i, h)
            if rub is None:
                continue
            self.queue.remove(q)
            ks = self.ticks(i, life, born, end)
            if len(ks) < 8:
                self.unpaid(q, off)
                continue
            sent += 1
            secs = (end - born) // 10
            kk = self.frames_for(ks, int(min(self.a.judge_frames, max(8, secs))), [self.mtry[(i, life)]] if (i, life) in self.mtry else [])
            imgs = life_sheets([self.frame(k, i) for k in kk], [f"#{n + 1}  t={(k - born) // 10}s" for n, k in enumerate(kk)])
            key = f"v{self.stats['rounds']:03d}_{len(self.pending):02d}_b{i}"
            if self.stats["rounds"] < 2:
                for s_, im in enumerate(imgs):
                    cv2.imwrite(str(self.run / "judge_sheets" / f"{key}_{s_}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            note = self.note(i, life) if self.note is not None else ""
            tried = (" In this life the agent also practised at one spot of its frontier, trying a move there again and again. Over all its lives it has tried these "
                     "moves at that spot (tries, and the best pay that followed a try - the agent pays itself for new progress and for steps a star needs): " + note + ".") if note else ""
            text = game_review_prompt(self.brief, h, len(kk), secs, rub, True).rsplit(" Answer with JSON:", 1)[0] + tried + EVENTS.replace("in the stretch", "in this life") + self.advice_text(bool(note))
            self.pending.append({"key": key, "kind": "review", "body": i, "life": life, "born": born, "end": end, "ticks": kk, "row_off": off, "held": h, "plan": rub,
                                 "fut": self.s2.ask(text, imgs, schema=self.schema, key=key, scale=1)})
        self.stats["rounds"] += 1
        self.stats["asked"] += sent

    def advice_text(self, noted):
        return (" Also give, as \"buttons\", one to four controller button combinations for the next move that would get nearer the star nearest to being won"
                + (" - moves it has not tried enough at that spot, or the ones that paid" if noted else "") + ", using only "
                "these button names: " + ", ".join(BUTTONS[:NB]) + "; join buttons pressed together with \"+\" (for example \"A\", \"A+Z\", \"B\") and the steps of a move made of "
                "several presses in a row with \" then \" (for example \"A then Z\"). Say also which star you would go for next, as \"star\" (its letter in your list above); the name "
                "of its next milestone - the next step this agent has not done yet - as \"milestone\"; the numbers of one to four frames of this recording that show where Mario "
                "should be when he makes that move, as \"at\"; and as \"still\" whether he should hold the stick still (no direction) while pressing the buttons. Answer with JSON: "
                "{\"frames\": [{\"n\": <frame number>, \"place\": \"<a few words>\", \"progress\": <0-100>}, ...], \"buttons\": [\"<combination>\", ...], \"events\": [{\"n\": <frame number>, "
                "\"what\": \"<a few words>\"}, ...], \"star\": \"<letter>\", \"milestone\": \"<name>\", \"at\": [<frame number>, ...], \"still\": <true or false>}, one "
                "frames entry per frame, in order.")

    def rate(self, i, rows, vals, lo=None, hi=None):
        ring = self.ring
        for r_, v in zip(rows, vals):
            if ring.lo() <= r_ < ring.t:
                ring.rt[r_ % ring.c, i] = np.float16(v)
                self.stats["rated_rows"] += 1
        if lo is None:
            return
        lo, hi = max(int(lo), ring.lo()), min(int(hi), ring.t - 1)
        keep_ = [(int(r_) - lo, float(v)) for r_, v in zip(rows, vals) if lo <= r_ <= hi]
        if hi <= lo or not keep_:
            return
        k = np.arange(lo, hi + 1) % ring.c
        pos, val = spread([q[0] for q in keep_], [q[1] for q in keep_], ring.lit[k, i], ring.lid[k, i])
        ring.rt[k[pos], i] = val.astype(np.float16)
        self.stats["filled_rows"] += len(pos)

    def name(self, i, p, ans, near=25):
        if self.places is None:
            return
        tk, off = p["ticks"], p["row_off"]
        for fr in ans.get("frames", []) or []:
            if isinstance(fr, dict) and isinstance(fr.get("n"), (int, float)) and "place" in fr and 1 <= int(fr["n"]) <= len(tk):
                n_ = int(fr["n"]) - 1
                k = tk[n_]
                lo = max(k - near, (tk[n_ - 1] + k) // 2 + 1) if n_ > 0 else k - near
                hi = min(k + near, (k + tk[n_ + 1]) // 2) if n_ + 1 < len(tk) else k + near
                self.places.add(i, k + off, str(fr["place"]), self.ring, lo + off, hi + off)

    def judged(self, i, lo, hi, total, rows, star=False, events=0):
        from couch.agent.one import keep
        self.ring.judge(lo, hi, i)
        self.stats["judged"] += 1
        self.pays = (self.pays + [float(total)])[-200:]
        if self.res is None:
            return
        cut = np.percentile(self.pays, 80) if len(self.pays) >= 20 else np.inf
        if star or events or (total > 0 and total >= cut):
            rows = sorted(int(r) for r in rows)
            r0, r1 = (rows[0], rows[-1]) if rows else (hi, hi)
            m = keep(self.res, self.ring, max(lo, r0 - 600), min(hi, r1 + 100), i)
            self.stats["kept"] = self.stats.get("kept", 0) + int(m > 0)
            self.stats["kept_rows"] = self.stats.get("kept_rows", 0) + m

    def events(self, i, p, ans, wide, dense=False):
        ring, off = self.ring, p["row_off"]
        evs = sorted({int(e["n"]) for e in ans.get("events") or [] if isinstance(e, dict) and isinstance(e.get("n"), (int, float)) and 1 <= int(e["n"]) <= len(p["ticks"])})
        if dense:
            k = np.arange(max(int(p["lo"]), ring.lo()), min(int(p["hi"]), ring.t - 1) + 1) % ring.c
            k = k[ring.lit[k, i] & (ring.ev[k, i] < 1)]
            ring.ev[k, i] = 0
        for k in p["ticks"]:
            r_ = k + off
            if ring.lo() <= r_ < ring.t and ring.ev[r_ % ring.c, i] < 1:
                ring.ev[r_ % ring.c, i] = 0
        done = self.paid_rows.setdefault((int(i), int(p["life"])), {})
        evr = self.ev_rows.setdefault((int(i), int(p["life"])), set())
        paid, named = [], []
        for n_ in evs[:self.a.events_max]:
            r_ = p["ticks"][n_ - 1] + off
            named.append(int(r_))
            for d in range(-wide, wide + 1):
                if ring.lo() <= r_ + d < ring.t:
                    ring.ev[(r_ + d) % ring.c, i] = max(int(ring.ev[(r_ + d) % ring.c, i]), 1)
            seen = [q for q in evr if abs(r_ - q) <= 30]
            if seen:
                evr.difference_update(seen)
                done.update({q: float(self.a.ev_pay) for q in seen})
                continue
            if any(abs(r_ - q) <= 30 for q in done):
                continue
            if self.a.event_pay > 0 and ring.lo() <= r_ < ring.t and not ring.dead[r_ % ring.c, i] and ring.reward(r_, i, self.a.event_pay):
                paid.append(int(r_))
                done[int(r_)] = float(self.a.event_pay)
        self.stats["ev_labelled"] = self.stats.get("ev_labelled", 0) + len(p["ticks"])
        self.stats["events"] = self.stats.get("events", 0) + len(paid)
        return paid, named

    def collect(self):
        ring, zooms = self.ring, []
        for p in self.pending:
            ans = p.pop("fut").result() or {}
            got = {int(f["n"]): float(f["progress"]) for f in ans.get("frames", []) if isinstance(f, dict) and "n" in f and "progress" in f}
            ks = [(k, got[n + 1]) for n, k in enumerate(p["ticks"]) if n + 1 in got]
            i = int(p["body"])
            row = {k: v for k, v in p.items() if k not in ("ticks", "coarse")} | {"frames": len(p["ticks"]), "answered": len(got), "progress": [round(v, 1) for _, v in ks],
                                                                                 "tk": [int(k) for k, _ in ks]}
            self.name(i, p, ans)
            if p["kind"] == "zoom":
                self.stats["zoomed"] += bool(got)
                if p.get("star") and ans.get("took"):
                    took = self.star_of(ans.get("took"), p.get("plan") or [])
                    self.named(i, took, int(p["held"]))
                    self.filed(i, p["jlo"], p["jhi"], took)
                self.rate(i, [k + p["row_off"] for k, _ in ks], [v for _, v in ks], p["lo"], p["hi"])
                paid, named = self.events(i, p, ans, 2, dense=True) if got else ([], [])
                row["events_paid"], row["events_named"] = paid, named
                cnew, crows = p["coarse"]
                self.judged(i, p["jlo"], p["jhi"], cnew + self.a.event_pay * len(paid), crows + named, star=p.get("star", False), events=len(named))
                jsonl(self.run / "judge.jsonl", row)
                continue
            self.stats["answered"] += bool(got)
            mile = -1
            if got:
                still = bool(ans.get("still")) or says_still(ans.get("buttons", []))
                row |= {"buttons": list(ans.get("buttons", []))[:4], "star": ans.get("star"), "milestone": ans.get("milestone"), "at": ans.get("at"), "still": still}
                codes = sorted({move_code(m, still) for m in combo_masks(ans.get("buttons", []), BUTTONS[:NB])})
                star = self.star_of(ans.get("star"), p.get("plan") or self.book(p["held"]) or [])
                mile = self.milestone(star, ans.get("milestone"), float(smooth3([v for _, v in ks]).max()) if ks else 0.0, int(p["held"])) if star else -1
                row["mile"] = mile
                if mile >= 0:
                    self.name_mile(mile, star, ans.get("milestone"), p["held"])
                at = sorted({int(q) for q in ans.get("at") or [] if isinstance(q, (int, float)) and 1 <= int(q) <= len(p["ticks"])})[:4]
                if codes and ks:
                    rows_at = [int(p["ticks"][q - 1] + p["row_off"]) for q in at]
                    if not rows_at:
                        sm = smooth3([v for _, v in ks])
                        rows_at = [int(ks[int(np.argmax(sm))][0] + p["row_off"])]
                    self.advice.append((i, int(p["life"]), rows_at, codes, mile))
            span = self.lives.spans.get((i, int(p["life"])))
            if len(ks) >= 3 and span is not None:
                vals = np.array([v for _, v in ks], float)
                lo, hi = span[0] + p["row_off"], span[1] + p["row_off"] - 1
                self.rate(i, [k + p["row_off"] for k, _ in ks], vals, lo, hi)
                ev_paid, ev_named = self.events(i, p, ans, 3)
                row["events_paid"], row["events_named"] = ev_paid, ev_named
                bar = self.tbar.value()
                self.tbar.add(vals)
                sm = smooth3(vals)
                res = {"old": 0.0, "new": round(max(0.0, float(sm.max()) - bar) / 5.0, 4), "writes": 0, "peak": round(float(sm.max()), 2), "bar": round(float(bar), 2),
                       "rows": [int(ks[int(np.argmax(sm))][0] + p["row_off"])] + ev_named} if bar is not None else None
                row["relabel"] = res if bar is not None else {"skipped": "warm"}
                star = span[3] == "star"
                practised = (i, int(p["life"])) in self.mtry
                if res is not None:
                    self.stats["relabelled"] += 1
                    self.stats["relabel_new"] += res["new"]
                    if (res["peak"] >= bar or star or practised) and self.a.judge_zoom > 0:
                        zooms.append((res["peak"] + (1e6 if star else 0.0) + (100.0 if practised else 0.0), p | {"star": star, "coarse": (res["new"], list(res["rows"])), "mile": mile}, ks, bar, lo, hi))
                    else:
                        self.judged(i, lo, hi, res["new"], res["rows"], star=star, events=len(ev_named))
                else:
                    self.judged(i, lo, hi, 0.0, ev_named, star=star, events=len(ev_named))
            else:
                self.unpaid((i, int(p["life"])), p["row_off"])
            jsonl(self.run / "judge.jsonl", row)
        self.pending = []
        zooms.sort(key=lambda z: -z[0])
        for _, p, ks, bar, lo, hi in zooms[self.a.judge_zoom:]:
            self.judged(int(p["body"]), lo, hi, p["coarse"][0], p["coarse"][1], star=p["star"])
        for _, p, ks, bar, lo, hi in zooms[:self.a.judge_zoom]:
            self.zoom(p, ks, bar, lo, hi)

    def zoom(self, p, ks, bar, lo, hi):
        from couch.agent.judge import ZOOM_EVENTS, game_zoom_events_prompt, life_sheets
        i, life, born, end = int(p["body"]), int(p["life"]), int(p["born"]), int(p["end"])
        sm = smooth3([v for _, v in ks])
        kpk = self.lives.star_at.get((i, life), end) if p.get("star") else int(self.mtry.get((i, life), ks[int(np.argmax(sm))][0]))
        zk = self.ticks(i, life, max(born, kpk - int(10 * self.a.zoom_before)), min(end, kpk + int(10 * self.a.zoom_after)))[-96:]
        if len(zk) < 8:
            self.judged(i, lo, hi, p["coarse"][0], p["coarse"][1], star=p["star"])
            return
        zbar = max([bar] + [float(v) for (k, _), v in zip(ks, sm) if k < zk[0]])
        near = lambda k0: min(ks, key=lambda kv: abs(kv[0] - k0))[1]
        imgs = life_sheets([self.frame(k, i) for k in zk], [f"#{n + 1}  t={(k - born) / 10:.1f}s" for n, k in enumerate(zk)])
        key = f"z{self.stats['rounds']:03d}_{self.stats['zoom_asked']:04d}_b{i}"
        plan = (self.book(p["held"]) if p.get("star") else self.plan_for(i, p["held"])) or []
        text = game_zoom_events_prompt(self.brief, p["held"], len(zk), (zk[-1] - zk[0]) / 10, plan, near(zk[0]), near(zk[-1]))
        schema = ZOOM_EVENTS
        if p.get("star"):
            text = text.rsplit(" Answer with JSON:", 1)[0] + (" Mario touches a star in these frames. Say which star it is, as \"took\": its letter in the list of stars above. Answer with JSON: "
                                                              "{\"frames\": [{\"n\": <frame number>, \"place\": \"<a few words>\", \"progress\": <0-100>}, ...], \"events\": [{\"n\": <frame number>, "
                                                              "\"what\": \"<a few words>\"}, ...], \"took\": \"<letter>\"}, one frames entry per frame, in order.")
            schema = {"type": "object", "properties": dict(ZOOM_EVENTS["properties"], took={"type": "string"}), "required": ZOOM_EVENTS["required"] + ["took"], "additionalProperties": False}
        self.pending.append({"key": key, "kind": "zoom", "body": i, "life": life, "born": born, "end": end, "ticks": zk, "row_off": p["row_off"], "bar": zbar,
                             "lo": zk[0] + p["row_off"], "hi": zk[-1] + p["row_off"], "jlo": lo, "jhi": hi, "star": p["star"], "coarse": p["coarse"], "mile": p.get("mile", -1), "plan": plan,
                             "fut": self.s2.ask(text, imgs, schema=schema, key=key, scale=1)})
        self.stats["zoom_asked"] += 1

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def ignored(e, start, t):
    return bool(e.get("gameover")) or e.get("a", t) < start[e["body"]]


def unstick(blind, lives_seen, first, limit):
    blind = np.where(np.asarray(lives_seen) < 0, blind + 1, 0)
    stuck = (blind >= limit) & ~np.asarray(first, bool)
    return np.where(stuck, 0, blind), stuck


def plan_mask(kind, n):
    return np.full(n, kind == "all")


def frontier_tries(phis, thr, lit, busy, p, rng):
    if p <= 0:
        return np.zeros(len(phis), bool)
    return np.asarray(lit, bool) & (phis >= thr) & ~np.asarray(busy, bool) & (rng.random(len(phis)) < p)


def lost_bodies(phis, best, t_best, t, thr, lit, first, limit):
    up = np.asarray(lit, bool) & (phis > best)
    best, t_best = np.where(first, phis, np.where(up, phis, best)), np.where(first | up, t, t_best)
    lost = np.asarray(lit, bool) & ~np.asarray(first, bool) & (t - t_best >= limit) & (phis < thr)
    return lost, np.where(lost, phis, best), np.where(lost, t, t_best)


def arrived(goal, anchor, cos, close1, close3, pmatch, fine, wide, ahead=None, hold=None, loose=None, tight=None):
    vic = (cos >= wide) | (close3 >= 0.5)
    ahead = np.zeros(len(goal), bool) if ahead is None else np.asarray(ahead, bool)
    hold = np.ones(len(goal), bool) if hold is None else np.asarray(hold, bool)
    loose = np.zeros(len(goal), bool) if loose is None else np.asarray(loose, bool)
    tight = np.zeros(len(goal), bool) if tight is None else np.asarray(tight, bool)
    arrive = (goal >= 0) & ~anchor & ((cos >= fine) | (~tight & ((close1 >= 0.5) | (pmatch & (cos >= wide)) | ((ahead | loose) & vic))))
    near = (anchor | arrive) & (vic | arrive) & hold
    return arrive, near


def learner(cfg, arrays, rarrays=None, varrays=None):
    from couch.agent.one import Ring, front_rows, front_windows, res_windows, step_rows, step_windows
    a = argparse.Namespace(**cfg)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(8)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    dev = torch.device(a.learn_device)
    torch.cuda.set_device(dev)
    run = Path(a.run)
    ring = Ring(a.cap, a.envs, arrays)
    res = Ring(a.reserve, 1, rarrays) if rarrays is not None else None
    vault = Ring(a.vault, 1, varrays) if varrays is not None else None
    net, s = load_net(a.ckpt, dev)
    goals = list(s.get("goals", []))
    if (run / "goals.pt").exists():
        g = torch.load(run / "goals.pt", map_location=dev, weights_only=False)
        net.set_words(g["words"])
        goals = list(g["goals"])
    net.train()
    elder = None
    if getattr(a, "hold", 0.0) > 0:
        elder = load_net(a.ckpt, dev)[0]
        elder.set_words(net.words)
        for p_ in elder.parameters():
            p_.requires_grad_(False)
    th = TwoHot().to(dev)
    if getattr(a, "train_only", ""):
        for name, p_ in net.named_parameters():
            p_.requires_grad_(name.startswith(tuple(a.train_only.split(","))))
    params = [p_ for p_ in net.parameters() if p_.requires_grad]
    lin = [p_ for name, p_ in net.named_parameters() if p_.requires_grad and name.startswith(("fast_", "win."))]
    opt = torch.optim.AdamW([{"params": [p_ for p_ in params if all(p_ is not q for q in lin)]}, {"params": lin, "lr": 10 * a.lr}], lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01, eps=1e-6)
    warm = a.lr_warm
    if s.get("opt") and s.get("kind") == "one" and s.get("live") and [len(g["params"]) for g in s["opt"]["param_groups"]] == [len(g["params"]) for g in opt.param_groups]:
        opt.load_state_dict(s["opt"])
        warm = 0
    updates = int(s.get("updates", 0))
    u0, rows0 = updates, ring.t
    rng = np.random.default_rng([a.seed, 13])
    w = weights_for(a) | {"taught": [k for k, g in enumerate(goals) if a.judge_every > 0 and a.judge_tokens > 0 and (not a.teach.strip() or g in [x.strip() for x in a.teach.split("|")])]}
    calibration = {k: s[k] for k in ("screen_fit", "token_goal", "retry_sources", "opportunity_sources", "retry_fit", "verb_fit") if k in s}
    save = lambda path, full=False: publish({"kind": "one", "live": True, "cfg": net.cfg, "net": net.state_dict(), "updates": updates, "goals": goals} | calibration | ({"opt": opt.state_dict()} if full else {}), path)
    save(run / "pub.pt")
    save(run / f"ckpt_u{updates}.pt")
    t0 = t_pub = t_log = t_keep = time.time()
    acc, cnt, skips = {}, 0, 0
    parent = torch.multiprocessing.parent_process()
    T = a.P + a.T
    n_res = int(a.bs * a.reserve_share) if res is not None else 0
    n_vlt = max(1, int(round(a.bs * a.vault_share))) if vault is not None and a.vault_share > 0 else 0
    n_fr, frows, vrows = int(round(a.bs * a.front_share)), None, None
    while not (run / "STOP_LEARN").exists() and (parent is None or parent.is_alive()):
        if a.ratio > 0 and (updates - u0) * a.bs * a.T > max(0, ring.t - rows0) * ring.n * a.ratio:
            time.sleep(0.05)
            continue
        if frows is None or updates % 500 == 0:
            frows = front_rows(ring, a.front_q) if n_fr else None
            vrows = step_rows(vault) if n_vlt else None
        rb = res_windows(res, rng, n_res, T) if n_res and res.meta[2] >= 4 else None
        vb = (step_windows(vault, rng, n_vlt, T, a.P, vrows) or res_windows(vault, rng, n_vlt, T)) if n_vlt and vault.meta[2] >= 1 else None
        fb = front_windows(ring, rng, n_fr, T, a.P, frows, tau=a.front_tau) if n_fr else None
        sb = windows(ring, rng, a.bs - sum(len(x[0]) for x in (rb, vb, fb) if x), T)
        if sb is None:
            time.sleep(1.0)
            continue
        bt = fetch(ring, *sb, T, dev, rng=rng)
        for src, wb in ((ring, fb), (res, rb), (vault, vb)):
            if wb is not None:
                b2 = fetch(src, *wb, T, dev, vm=1.0, rng=rng)
                if src is not ring:
                    b2["pp"].zero_()
                bt = {k: torch.cat([bt[k], b2[k]]) for k in bt}
        for g, lr in zip(opt.param_groups, (a.lr, 10 * a.lr)):
            g["lr"] = lr * min(1.0, (updates - u0 + 1) / warm) if warm else lr
        with torch.autocast("cuda", torch.bfloat16):
            loss, st = train_loss(net, th, bt, a.P, w, S=a.S, KD=a.KD, pi_on=updates - u0 >= a.pi_warm, parent=elder)
        gn = finite_step(net, opt, loss)
        if gn is None:
            skips += 1
            jsonl(run / "learn.jsonl", {"skipped": skips, "updates": updates, "loss": float(loss.detach()) if torch.is_tensor(loss) else None})
            if skips > 50:
                raise SystemExit("50 updates in a row with a non-finite loss or gradient")
            continue
        skips = 0
        updates += 1
        cnt += 1
        for k, v in (st | {"g": gn, "loss": float(loss.detach()), "res_rows": float(len(bt["x"]) - len(sb[0]))}).items():
            acc[k] = acc.get(k, 0.0) + v
        now = time.time()
        if now - t_pub >= a.pub_every:
            save(run / "pub.pt")
            t_pub = now
        if now - t_log >= a.log_every:
            jsonl(run / "learn.jsonl", {"minutes": round((now - t0) / 60, 2), "updates": updates, "updates_per_s": round(cnt / (now - t_log), 2), "judged_rows": int(ring.meta[1]),
                                        "reserve_lives": int(res.meta[2]) if res is not None else 0, "vault_lives": int(vault.meta[2]) if vault is not None else 0,
                                        } | {k: round(v / cnt, 5) for k, v in acc.items()})
            acc, cnt, t_log = {}, 0, now
        if a.keep_min and now - t_keep >= a.keep_min * 60:
            save(run / f"ckpt_u{updates}.pt", full=True)
            t_keep = now
    save(run / "net.pt", full=True)
    save(run / f"ckpt_u{updates}.pt")


RL_NAMES = ("pi.", "eff.", "fast_", "v.", "best_")


def rl_state(net):
    return {k: v.detach().cpu() for k, v in net.state_dict().items() if k.startswith(RL_NAMES)}


def calibrated_screen(net, checkpoint):
    from couch.agent.steer_goal import screen_basis
    fit = checkpoint.get("screen_fit")
    if fit is None:
        return None
    span = fit["moments"]["span"]
    if fit["basis"] != screen_basis(net) or span != int(net.steer_chunks) * CHUNK:
        raise ValueError("screen calibration disagrees with the current state, dynamics or action horizon")
    return {"basis": fit["basis"], "span": span}


def update_screen(net, fit, tape, lag, limit):
    from couch.agent.steer_goal import fit_screen_effect
    if tape.screen is None:
        return 0
    if tape.screen["basis"] != fit["basis"] or tape.screen["span"] != fit["moments"]["span"]:
        raise ValueError("screen tape belongs to a different representation or action horizon")
    cursors = fit.setdefault("tapes", {})
    key = tape.screen["recording"]
    cursor, batch = tape.screen_windows(cursors.get(key, 0), lag, max(2, limit))
    if batch is not None:
        read, moments = fit_screen_effect(net, *batch, fit["moments"])
        net.load_state_dict(read, strict=False)
        fit["moments"] = moments
    cursors[key] = cursor
    return len(batch[0]) if batch is not None else 0


def screen_receipts(env, submitted):
    accepted = env.live() & ~env.late_actions() & ~env.dones()
    for i, (history, sequence) in enumerate(zip(env.action_intervals(), env.submitted_sequences(), strict=True)):
        if accepted[i]:
            steps = [s for s in history["segments"] if s["iterations"]] if history and history["complete"] else []
            accepted[i] = bool(steps and steps[-1]["seq"] == sequence and all(np.array_equal(s["pad"][:submitted.shape[1]], submitted[i]) for s in steps))
    return accepted


def rl_optimizer(net, checkpoint, a):
    saved = checkpoint.get("rl_opt")
    groups = []
    for prefixes, rate, default in ((("pi.", "eff.", "fast_"), a.rl_lr, 5e-5), (("v.", "best_"), a.rl_vlr, 3e-4)):
        named = {n: p for n, p in net.named_parameters() if n.startswith(prefixes)}
        groups.append({"params": list(named.values()), "param_names": list(named), "lr": default if rate is None else rate})
    opt = torch.optim.Adam(groups, eps=1e-6)
    if saved is not None:
        if [g["param_names"] for g in groups] != [g.get("param_names") for g in saved["param_groups"]]:
            raise ValueError("checkpoint RL optimizer groups do not match the policy and value parameters")
        opt.load_state_dict(saved)
        for group, rate in zip(opt.param_groups, (a.rl_lr, a.rl_vlr), strict=True):
            if rate is not None:
                group["lr"] = rate
    fresh = saved is None if a.rl_fresh_v is None else bool(a.rl_fresh_v)
    if fresh:
        with torch.no_grad():
            for p in net.v[-1].parameters():
                p.zero_()
                opt.state.pop(p, None)
    resume_scale = saved is not None and not fresh
    return opt, float(checkpoint["rl_scale"]) if resume_scale else 1.0, resume_scale


def rl_learn(a):
    import copy
    from couch.agent.one import EFF, Read, Tape, Vault, logp, relabel_life, returns, rl_batch, rl_loss, sil_loss, tape_windows
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(a.learn_device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    run, pool = Path(a.run), Path(a.rl_pool)
    run.mkdir(parents=True, exist_ok=True)
    pool.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    net, s0 = load_net(a.ckpt, dev)
    screen = calibrated_screen(net, s0) if "screen_fit" in s0 else None
    prior = (load_net(a.rl_prior, dev)[0] if a.rl_prior else copy.deepcopy(net)).eval()
    for p_ in prior.parameters():
        p_.requires_grad_(False)
    for name, p_ in net.named_parameters():
        p_.requires_grad_(name.startswith(RL_NAMES))
    opt, scale, resume_scale = rl_optimizer(net, s0, a)
    th = TwoHot().to(dev)
    rng = np.random.default_rng([a.seed, 29])
    P, T, B = EFF, a.rl_T, a.rl_bs
    tapes, t0s, scan, vault = {}, {}, {}, Vault(a.rl_vault)
    if a.rl_vault_from:
        vault.lives = torch.load(a.rl_vault_from, weights_only=False)[:a.rl_vault]
    read_mt = None

    def rescore():
        nonlocal read_mt
        if not a.read or not Path(a.read).exists() or Path(a.read).stat().st_mtime_ns == read_mt:
            return
        read_mt = Path(a.read).stat().st_mtime_ns
        rd = Read(a.read, dev)
        before = [round(s_, 2) for s_, _ in vault.lives[:3]]
        vault.lives = sorted((relabel_life(l, rd, a.rl_w, a.rl_gamma, a.star_pay, dev) for _, l in vault.lives), key=lambda x: -x[0])
        jsonl(run / "learn.jsonl", {"vault_rescored": len(vault.lives), "top_before": before, "top_after": [round(s_, 2) for s_, _ in vault.lives[:5]]})
    rescore()
    updates, t_scan, skips = 0, 0.0, 0
    bc_h, refs_mt, t_refs = None, None, 0.0
    json.dump(vars(a), open(run / "config.json", "w"), indent=1)

    def pub():
        tmp = pool / "policy.tmp"
        weights = rl_state(net)
        if screen is not None:
            weights.update({k: getattr(net, k).detach().cpu() for k in ("screen_delta", "steer_metric", "steer_chunks")})
        torch.save({"rl": weights, "updates": updates, "scale": scale} | ({"screen": screen} if screen is not None else {}), tmp)
        tmp.replace(pool / "policy.pt")
    pub()
    t0 = t_pub = t_log = time.time()
    acc, cnt = collections.Counter(), 0
    while not (run / "STOP").exists() and not (a.minutes and time.time() - t0 >= a.minutes * 60):
        if time.time() - t_scan >= 20:
            t_scan = time.time()
            rescore()
            for m in sorted(pool.glob("*/meta.json")):
                if m.parent.name not in tapes:
                    tp = Tape(str(m.parent))
                    tapes[m.parent.name], t0s[m.parent.name], scan[m.parent.name] = tp, tp.t, [tp.t, np.full(tp.n, -1, np.int64), tp.lid[(tp.t - 1) % tp.c].copy() if tp.t else np.full(tp.n, -1)]
            for name, tp in tapes.items():
                if screen is not None:
                    rows_used = update_screen(net, s0["screen_fit"], tp, a.rl_lag, B)
                    if rows_used:
                        jsonl(run / "learn.jsonl", {"screen_tape": name, "screen_rows": rows_used, "screen_total": s0["screen_fit"]["moments"]["n"]})
                s_, start, lid0 = scan[name]
                hi = tp.t - a.rl_lag
                if hi <= s_:
                    continue
                rows = np.arange(s_, hi)
                L = tp.lid[rows % tp.c]
                for b in range(tp.n):
                    ch = np.flatnonzero(np.diff(np.r_[lid0[b], L[:, b]]) != 0)
                    for c_ in ch:
                        end_row = rows[c_] - 1
                        if start[b] >= 0 and start[b] > tp.t - tp.c + 1 and end_row - start[b] > P + T + 2:
                            k = np.arange(start[b], end_row + 1) % tp.c
                            life = {key: np.asarray(getattr(tp, key)[k, b]).copy() for key in ("h", "pad", "mu", "rew", "lid", "fresh", "lit", "cut", "ok", "best")}
                            score = float(life["best"].max()) + 100.0 * float((life["rew"] >= 0.5 * a.star_pay).any())
                            if score > a.rl_vault_min:
                                life["ret"] = returns(life["rew"], life["cut"], life["lid"], a.rl_gamma)
                                if vault.offer(score, life):
                                    jsonl(run / "vault.jsonl", {"tape": name, "body": int(b), "start": int(start[b]), "end": int(end_row), "score": round(score, 4), "peak_row": int(start[b] + int(np.argmax(life["best"])))})
                        start[b] = rows[c_]
                    if len(L):
                        lid0[b] = L[-1, b]
                scan[name][0] = hi
        if not tapes:
            time.sleep(2.0)
            continue
        new = sum((tp.t - t0s[name]) * tp.n for name, tp in tapes.items())
        if updates * B * T > new * a.rl_ratio:
            time.sleep(0.05)
            continue
        bt = tape_windows(list(tapes.values()), rng, B, T, P, a.rl_lag)
        if bt is None:
            time.sleep(1.0)
            continue
        loss, st, vs, valid = rl_loss(net, prior, th, rl_batch(bt, dev), P, a.rl_gamma, a.rl_lam, scale, a.rl_ent, a.rl_kl, pi_on=updates >= a.rl_warm)
        if a.rl_sil > 0 and updates >= a.rl_warm:
            vb = vault.windows(rng, max(1, B // 4), T, P)
            if vb is not None:
                l_sil, s_sil = sil_loss(net, th, rl_batch(vb, dev), P, scale)
                loss = loss + a.rl_sil * l_sil
                st |= s_sil
        if a.rl_bc > 0 and a.rl_refs and updates >= a.rl_warm:
            if time.time() - t_refs >= 60 and Path(a.rl_refs).exists() and Path(a.rl_refs).stat().st_mtime_ns != refs_mt:
                refs_mt, t_refs = Path(a.rl_refs).stat().st_mtime_ns, time.time()
                rs_ = [r for r in torch.load(a.rl_refs, map_location="cpu", weights_only=False)["refs"] if "h" in r and "ef" in r and "score" in r]
                if rs_:
                    sc_ = np.array([r["score"] for r in rs_])
                    wr_ = np.exp((sc_ - sc_.max()) / a.rl_bc_tau)
                    bc_h = torch.as_tensor(np.concatenate([r["h"] for r in rs_]), device=dev)
                    bc_f = torch.as_tensor(np.concatenate([r["ef"].reshape(len(r["ef"]), -1) for r in rs_]), device=dev).float()
                    bc_p = torch.as_tensor(np.concatenate([r["pad"] for r in rs_]), device=dev)
                    bc_w = np.concatenate([np.full(len(r["h"]), w_ / len(r["h"])) for r, w_ in zip(rs_, wr_)])
                    bc_w = bc_w / bc_w.sum()
                    jsonl(run / "learn.jsonl", {"bc_refs": len(rs_), "bc_rows": int(len(bc_h)), "bc_top": [round(float(x), 2) for x in sorted(sc_)[::-1][:5]]})
            if bc_h is not None:
                q = torch.as_tensor(rng.choice(len(bc_w), size=B, p=bc_w), device=dev)
                l_bc = -logp(net.act(bc_h[q].float(), bc_f[q]).float(), bc_p[q]).mean()
                loss = loss + a.rl_bc * l_bc
                st["bc"] = float(l_bc)
        gn = finite_step(net, opt, loss, clip=a.rl_clip)
        if gn is None:
            skips += 1
            if skips > 50:
                raise SystemExit("50 updates in a row with a non-finite loss or gradient")
            continue
        skips = 0
        updates += 1
        cnt += 1
        if valid.any():
            q = torch.quantile(vs[valid].float(), torch.tensor([0.05, 0.95], device=dev))
            spread = float(q[1] - q[0])
            scale = max(1.0, 0.99 * scale + 0.01 * spread if updates > 1 or resume_scale else spread)
        for k, v in (st | {"g": gn}).items():
            acc[k] += v
        now = time.time()
        if now - t_pub >= a.pub_every:
            pub()
            t_pub = now
        if now - t_log >= a.log_every:
            row = {"minutes": round((now - t0) / 60, 2), "updates": updates, "updates_per_s": round(cnt / (now - t_log), 2), "scale": round(scale, 4), "tapes": len(tapes),
                   "new_rows": int(new), "vault": len(vault.lives), "vault_top": [round(s_, 2) for s_, _ in vault.lives[:5]]} | {k: round(v / cnt, 5) for k, v in acc.items()}
            jsonl(run / "learn.jsonl", row)
            print(json.dumps(row), flush=True)
            acc, cnt, t_log = collections.Counter(), 0, now
    pub()
    publish({"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": int(s0.get("updates", 0)),
             "rl_updates": int(s0.get("rl_updates", 0)) + updates, "goals": s0.get("goals", []),
             "rl_opt": opt.state_dict(), "rl_scale": scale,
             **{k: s0[k] for k in ("screen_fit", "token_goal", "retry_sources", "opportunity_sources", "retry_fit", "verb_fit") if k in s0}}, run / "net_rl.pt")
    torch.save(vault.lives, run / "vault.pt")


@torch.no_grad()
def rebuild(net, cache, ring, dev, group=4):
    from couch.agent.one import Cache
    L = min(len(net.blocks) * net.ctx, ring.t - ring.lo())
    fresh = Cache(net, ring.n, dev, cache.k.dtype)
    fresh.t = cache.t
    if L <= 0:
        return fresh
    rows = np.arange(ring.t - L, ring.t) % ring.c
    m = min(L, net.ctx)
    slots = torch.arange(cache.t - m, cache.t, device=fresh.tick.device) % net.ctx
    for b0 in range(0, ring.n, group):
        bs = slice(b0, min(ring.n, b0 + group))
        g = lambda k: torch.as_tensor(np.ascontiguousarray(np.swapaxes(getattr(ring, k)[rows, bs], 0, 1))).to(dev)
        keep = []
        with torch.autocast("cuda", torch.bfloat16):
            net(g("x"), g("a"), g("sc"), g("f"), keep=keep)
        for l, (k, v) in enumerate(keep):
            fresh.k[l][bs][:, :, slots] = k[:, :, -m:].to(fresh.k.dtype)
            fresh.v[l][bs][:, :, slots] = v[:, :, -m:].to(fresh.v.dtype)
    fresh.tick[slots] = torch.arange(cache.t - m, cache.t, device=fresh.tick.device)
    return fresh


def atomic(save, path):
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    save(tmp)
    os.replace(tmp, path)


def file_star(ring, known, i, lo, hi, name):
    k = next((j for j, g in enumerate(known) if same_star(g, name)), None)
    rows = np.arange(max(int(lo), ring.lo()), min(int(hi), ring.t - 1) + 1)
    if k is None or not len(rows):
        return 0
    rows = rows[ring.won[rows % ring.c, i]]
    ring.gid[rows % ring.c, i] = k
    return len(rows)


def own_terms(ring, star_pay):
    if not np.isfinite(ring.wp).any():
        ring.vp[:], ring.pp[:] = np.nan, 0.0
    ring.won[:] = False
    n = 0
    for s, b in np.argwhere(ring.cnt >= 0.8 * star_pay):
        row = ring.lo() + (int(s) - ring.lo()) % ring.c
        n += ring.win(row, int(b)) > 0
    return n


def relabel_steps(ring, check_pay, near=5):
    n = 0
    for b in range(ring.n):
        r = ring.r[:, b].astype(np.float32)
        big = np.flatnonzero(r >= check_pay - 1.05)
        for k in big:
            w = np.arange(k - near, k + near + 1) % ring.c
            hit = w[ring.ev[w, b] == 1]
            ring.ev[hit, b] = 2
            n += len(hit)
    return n


def reprice(ring, cost):
    rows = np.arange(ring.lo(), ring.t)
    k, n = rows % ring.c, 0
    for b in range(ring.n):
        for q in rows[ring.dead[k, b] & (ring.r[k, b] > -cost + 1e-3)]:
            n += int(ring.reward(int(q), b, -float(cost) - min(float(ring.r[q % ring.c, b]), 0.0)))
    return n


def seed_pay(fpay, path):
    if path and Path(path).exists():
        rows = [r for r in (json.loads(x) for x in open(path) if x.strip()) if float(r.get("peak", -1.0)) > -1.0]
        fpay.all = [float(r["peak"]) for r in rows][-fpay.keep:]
        for r in rows:
            fpay.hist.setdefault(int(r.get("lay", 0)), []).append(float(r["peak"]))
        fpay.hist = {L: v[-fpay.keep:] for L, v in fpay.hist.items()}


class ControlTrials:
    def __init__(self, n, duration, floor, seed, run, *, intent=False, axis="side", learned=False):
        self.duration, self.floor = duration, floor
        self.axis = axis if intent else None
        if intent:
            name, self.field, self.measure = "intent_trials", "side", "sensitivity"
        else:
            name, self.field, self.measure = "learned_sticks" if learned else "stick_trials", "stick", "score"
        self.path = run / f"{name}.jsonl"
        self.values = np.array([-1, 1]) if intent else np.arange(STICK + 1)
        self.rng = np.random.default_rng([seed, 3022 if intent else 3021])
        self.until = np.zeros(n, int)
        self.next = self.rng.integers(1, 8 * duration, n)
        self.lid = np.full(n, -1)
        self.draw = np.zeros(n, int)

    def sample(self, t, lids, lit, score, proposals=None):
        self.until[(lids != self.lid) | ~lit] = t
        self.lid[:] = lids
        ready = lit & (score >= self.floor) & (t >= self.next)
        if proposals is not None:
            ready &= proposals >= 0
        due = np.flatnonzero(ready)
        if len(due):
            self.draw[due] = self.rng.choice(self.values, len(due)) if proposals is None else proposals[due]
            self.until[due] = t + self.duration
            self.next[due] = t + self.rng.integers(6 * self.duration, 10 * self.duration, len(due))
            for i in due:
                jsonl(self.path, {"body": int(i), "tick": t, "life": int(lids[i]), self.field: int(self.draw[i]),
                                  "duration": self.duration, self.measure: float(score[i]), **({"axis": self.axis} if self.axis else {})})
        return t < self.until


class Steering:
    def __init__(self, a, net, dev, run, grid_ticks=0):
        if not a.frozen or a.plan != "off" or getattr(a, "follow", "") or a.rl_pool:
            raise ValueError("screen steering uses a frozen policy with --plan off")
        self.grid_ticks = grid_ticks if net.steer_grid_count.item() and not a.steer_trials else 0
        self.grid_goal = None
        if not self.grid_ticks and not net.screen_delta.count_nonzero().item():
            raise ValueError("screen steering requires a fitted screen_delta in the checkpoint")
        self.span = self.grid_ticks or int(net.steer_chunks) * CHUNK
        self.past = np.tile(NOPAD, (a.envs, self.span, 1)) if self.span else None
        self.trials = None
        if a.steer_trials:
            from couch.agent.steer_trial import SteerTrial
            self.trials = SteerTrial(a.steer_trials, a.envs, a.seed, run)
        elif not self.span and not net.steer_scale[0].item():
            raise ValueError("autonomous steering requires a fitted goal selector in the checkpoint")
        self.gen = torch.Generator(device=dev).manual_seed(a.seed + 314159)
        self.goal = torch.zeros(a.envs, net.d, device=dev)
        self.until = np.zeros(a.envs, int)
        self.next_pad = np.zeros(a.envs, int)
        self.nominal = np.tile(NOPAD, (a.envs, 1))
        self.goal_pad = self.nominal.copy() if getattr(a, "steer_nominal", False) else None
        self.lid = np.full(a.envs, -1)
        self.stats = collections.Counter()

    @torch.no_grad()
    def step(self, t, net, frames, e, h, logits, lids, lit, previous, hp, held, fresh, kind, late=None, executed=None, tokens=None):
        from couch.agent.steer import steer_pad
        reset = ~lit | (lids != self.lid)
        self.until[reset], self.next_pad[reset] = 0, 0
        self.lid[:] = lids
        if self.span:
            self.past[:, :-1] = self.past[:, 1:]
            self.past[:, -1] = previous if executed is None else executed
            self.past[reset] = NOPAD
            self.nominal[reset] = NOPAD
            self.nominal[fresh] = hp[fresh]
            if self.grid_ticks:
                return self.grid_step(t, net, e, h, tokens, lids, lit, previous, hp, held, fresh, kind)
            return self.effect_step(t, net, frames, e, h, lids, lit, previous, hp, held, fresh, kind, late)
        if self.trials is not None:
            goal, mask = self.trials.step(t, frames, e, lids, lit, late=late)
            active = mask.cpu().numpy() & lit
        else:
            from couch.agent.steer_goal import proposed_screen
            goal = self.goal
            self.nominal[reset] = previous[reset]
            self.nominal[fresh] = hp[fresh]
            due = np.flatnonzero(lit & (t >= self.until))
            if len(due):
                proposal = torch.as_tensor(self.nominal[due], device=e.device)
                if self.goal_pad is not None:
                    self.goal_pad[due] = self.nominal[due]
                with torch.autocast(e.device.type, torch.bfloat16, enabled=e.is_cuda):
                    goal[due] = proposed_screen(net, h[due], e[due], proposal)
                self.until[due] = t + 3 * CHUNK
            active = lit & (t < self.until)
        self.next_pad[~active] = 0
        choose = np.flatnonzero(active & (t >= self.next_pad))
        hp[active] = previous[active]
        held[active], fresh[active], kind[active] = True, False, 0
        if len(choose):
            p = torch.as_tensor(previous[choose], device=e.device)
            with torch.autocast(e.device.type, torch.bfloat16, enabled=e.is_cuda):
                anchor = torch.as_tensor(self.goal_pad[choose], device=e.device) if self.goal_pad is not None else None
                picked = steer_pad(net, net.screen_delta, h[choose], e[choose], goal[choose], logits[choose], p, self.gen, nominal=anchor)
            hp[choose] = picked.cpu().numpy()
            held[choose], fresh[choose], kind[choose] = False, True, 6
            self.next_pad[choose] = t + CHUNK
        self.stats.update(active_ticks=int(active.sum()), decision_ticks=len(choose), lit_ticks=int(lit.sum()))
        return active

    def requested_grid(self, t, net, h, tokens, lids, lit):
        from couch.agent.steer_goal import imagined_tokens
        if self.grid_goal is None:
            self.grid_goal = torch.zeros_like(tokens)
        due = np.flatnonzero(lit & (t >= self.until))
        if len(due):
            proposal = torch.as_tensor(self.past[due, -1], device=h.device)
            proposal[:, 0] = torch.as_tensor(self.nominal[due, 0], device=h.device)
            self.grid_goal[due] = imagined_tokens(net, h[due], proposal, self.grid_ticks)
            self.until[due] = t + self.grid_ticks
        return self.grid_goal, lit

    def grid_step(self, t, net, e, h, tokens, lids, lit, previous, hp, held, fresh, kind):
        from couch.agent.steer_goal import token_goal_scores
        with torch.autocast(h.device.type, torch.bfloat16, enabled=h.is_cuda):
            goal, active = self.requested_grid(t, net, h, tokens, lids, lit)
            self.next_pad[~active] = 0
            choose = np.flatnonzero(active & (t >= self.next_pad))
            hp[active, 0] = previous[active, 0]
            if len(choose):
                scores = token_goal_scores(net, tokens[choose], goal[choose], e[choose])
                hp[choose, 0] = scores.argmax(1).cpu().numpy()
                self.next_pad[choose] = t + CHUNK
        held[active] = np.all(hp[active] == previous[active], axis=1)
        fresh[active], kind[active] = ~held[active], 6
        self.stats.update(active_ticks=int(active.sum()), decision_ticks=len(choose), lit_ticks=int(lit.sum()))
        return active

    def effect_step(self, t, net, frames, e, h, lids, lit, previous, hp, held, fresh, kind, late):
        from couch.agent.steer_goal import stick_effects
        active, goal = lit, self.goal
        if self.trials is not None:
            goal, active = self.trials.step(t, frames, e, lids, lit, late=late)
            active = active.cpu().numpy() & lit
        self.next_pad[~active] = 0
        indices = np.flatnonzero(active & (t >= self.next_pad))
        hp[active & (t < self.next_pad), 0] = previous[active & (t < self.next_pad), 0]
        if len(indices):
            idx = torch.as_tensor(indices, device=h.device)
            with torch.autocast(h.device.type, torch.bfloat16, enabled=h.is_cuda):
                effect = stick_effects(net, h[idx], torch.as_tensor(self.past[indices], device=h.device))
            if self.trials is None:
                renew = np.flatnonzero(t >= self.until[indices])
                b = indices[renew]
                r = torch.as_tensor(renew, device=h.device)
                proposed = torch.as_tensor(self.nominal[b, 0].astype(int), device=h.device)
                goal[b] = e[b].float() + effect[r, proposed]
                self.until[b] = t + self.span
            error = (effect - (goal[idx].float() - e[idx].float())[:, None]) @ net.steer_metric
            hp[indices, 0] = error.square().sum(-1).argmin(1).cpu().numpy()
            self.next_pad[indices] = t + CHUNK
        held[active] = np.all(hp[active] == previous[active], axis=1)
        fresh[active], kind[active] = ~held[active], 6
        self.stats.update(active_ticks=int(active.sum()), decision_ticks=len(indices), lit_ticks=int(lit.sum()))
        return active


def play(a):
    from couch.agent.one import EDGE, EFF, MOVE, NA as NA_, OWN, WANDER, Cache, Read, keep, Frontier, Health, Pain, Ring, Way, move_name, move_prior, move_quick, move_still, pick_move, plan, probs, q_ready, reach, sample, schedules, step, symexp
    norm = torch.nn.functional.normalize
    need, (ram, shm) = ring_gb(a.envs * 512 if a.frozen else a.cap + a.reserve + a.vault), mem_gb()
    if ram - need - 0.17 * a.envs < a.mem_floor or shm - need < 4:
        raise SystemExit(f"not started: this run needs {need:.0f} GB of shared memory for its replay and about {0.17 * a.envs:.0f} GB for its games and senses; the box has {ram:.0f} GB available and /dev/shm {shm:.0f} GB free, and {a.mem_floor:.0f} GB must stay available")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    for name in ("STOP", "STOP_LEARN"):
        (run / name).unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    n, dev = a.envs, torch.device(a.device)
    learn = not a.frozen
    if a.frozen and (a.resume_from or a.places_from or a.pay_from):
        raise SystemExit("a frozen read starts from the weights alone (H7): no --resume-from, --places-from or --pay-from; --way-from is the agent's own states and pads and holds no teacher's label")
    rng = np.random.default_rng(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    net, s0 = load_net(a.ckpt, dev)
    steering = Steering(a, net, dev, run, s0.get("token_goal", {}).get("horizon_ticks", 0)) if a.steer or a.steer_trials else None
    probes = ControlTrials(n, a.probe_stick, a.probe_min_read, a.seed, run) if a.probe_stick else None
    intent = ControlTrials(n, 20, a.intent_trials, a.seed, run, intent=True, axis=a.intent_axis) if a.intent_trials is not None else None
    intent_dim = 2 if a.intent_axis == "depth" else 1
    skill = ControlTrials(n, int(a.intent_hold[0]), a.intent_hold[1], a.seed, run, learned=True) if a.intent_hold else None
    if (intent is not None or skill is not None) and not net.intent_stick[intent_dim].count_nonzero().item():
        raise ValueError("intent control requires a checkpoint with trained weights for the selected axis")
    known, gid = list(s0.get("goals", [])), np.full(n, -1)
    if a.goal:
        from couch.configs import load as game_config
        known, ids = tell(net, known, [g.strip() for g in a.goal.split("|") if g.strip()], game_config("sm64")["brief"])
        gid = ids[np.arange(n) % len(ids)]
    torch.save({"words": net.words.cpu(), "goals": known}, run / "goals.pt")
    gid_t = torch.as_tensor(gid, device=dev)
    retry = None
    slots = {goal: i for i, goal in enumerate(net.verbs.ids.tolist())}
    verb_slots = np.array([slots.get(k, -1) for k in gid])
    collecting = a.retry_probes or a.retry_opportunity
    if collecting or net.retry.armed.item() or (verb_slots >= 0).any():
        from couch.agent.retry import Retry
        retry = Retry(net, n, s0.get("token_goal", {}).get("horizon_ticks", 0), a.seed, run,
                      collecting, continuation=a.retry_opportunity, verb_slots=verb_slots)
    use_transitions = bool(a.goal and len(net.steer_task_edges))
    th = TwoHot().to(dev)
    ring = Ring(a.cap if learn else n * 512, n)
    dump = Dump(run, a.dump) if a.dump else None
    if dump is not None:
        paid_d = ring.reward

        def dumped(row, i, v, death=False, counter=False):
            dump.pay(row, i, v, 2 if death else 1 if counter else 0)
            return paid_d(row, i, v, death=death, counter=counter)
        ring.reward = dumped
    tape = None
    screen_tape = None
    if a.rl_pool:
        from couch.agent.one import TAPE, Tape
        if not a.frozen or not a.read or a.ev_pay > 0:
            raise SystemExit("--rl-pool plays with --frozen 1 (the learning process is rl_learn), a taught --read for the progress pay, and --ev-pay 0")
        path = Path(a.rl_pool) / run.name
        if "screen_fit" in s0:
            import tempfile
            screen_tape = calibrated_screen(net, s0)
            span = screen_tape["span"]
            row_bytes = sum((net.d if k == "h" else int(np.prod(shape))) * np.dtype(dt).itemsize for k, (shape, dt) in TAPE.items())
            need = n * (a.rl_cap * (row_bytes + 1) + 2 * net.d * ((a.rl_cap + span - 1) // span)) / 2**30
            ram, shm = mem_gb()
            if ram - need < a.mem_floor or shm - need < 4:
                raise SystemExit(f"the calibrated actor's complete tape needs {need:.2f} GiB")
            path.parent.mkdir(parents=True, exist_ok=True)
            path = Path(tempfile.mkdtemp(dir=path.parent, prefix=run.name + "-"))
        tape = Tape(str(path), n, net.d, a.rl_cap, create=True, screen=screen_tape)
        paid_t, off_t = ring.reward, ring.t

        def taped(row, i, v, death=False, counter=False):
            tape.pay(row - off_t, i, v)
            return paid_t(row, i, v, death=death, counter=counter)
        ring.reward = taped
        rl_s, rl_m, rl_mt, rl_up, read_mt = np.zeros(n, np.float32), np.zeros(n, np.float32), 0, -1, Path(a.read).stat().st_mtime_ns
    teach_read = Read(a.read, dev) if a.read else None
    reads = np.zeros(n, np.float32)
    reserve = Ring(a.reserve, 1) if learn and a.reserve else None
    vault = Ring(a.vault, 1) if learn and a.vault else None
    src = Path(a.resume_from) if a.resume_from else None
    if reserve is not None and a.reserve_from:
        reserve.load(a.reserve_from)
        reserve.meta[2] = int(reserve.seg.max()) + 1
    if src is not None and learn:
        for r_, name in ((ring, "learner_replay.npz"), (reserve, "reserve.npz"), (vault, "vault.npz")):
            if r_ is not None and (src / name).exists():
                r_.load(src / name)
                if r_ is not ring:
                    r_.meta[2] = int(r_.seg.max()) + 1
    if learn and a.densify:
        filled = {name: densify(r_, by_seg=r_ is not ring) for r_, name in ((ring, "replay"), (reserve, "reserve"), (vault, "vault")) if r_ is not None}
        print(json.dumps({"densified": filled}), flush=True)
    if learn and src is not None:
        print(json.dumps({"star_steps_relabelled": {name: relabel_steps(r_, a.check_pay) for r_, name in ((ring, "replay"), (reserve, "reserve"), (vault, "vault")) if r_ is not None},
                          "star_lives": {name: own_terms(r_, a.star_pay) for r_, name in ((ring, "replay"), (reserve, "reserve"), (vault, "vault")) if r_ is not None}}), flush=True)
    if learn and a.death_cost > 0:
        print(json.dumps({"repriced_deaths": {name: reprice(r_, a.death_cost) for r_, name in ((ring, "replay"), (reserve, "reserve"), (vault, "vault")) if r_ is not None}}),
              flush=True)
    procs = []
    if learn:
        arrays = ring.share()
        rarrays = reserve.share() if reserve is not None else None
        varrays = vault.share() if vault is not None else None
        ctx = torch.multiprocessing.get_context("spawn")
        p = ctx.Process(target=learner, args=(vars(a), arrays, rarrays, varrays), daemon=True)
        p.start()
        procs.append(p)
    json.dump(vars(a) | {"init_updates": s0.get("updates")}, open(run / "config.json", "w"), indent=1)
    from couch.adapter.fleet import SAVE, merge_saves
    sims = Path(a.saves) if a.saves else run / "sims"
    if a.lineage:
        print(json.dumps({"lineage_stars": [merge_saves([a.lineage, sims / f"sim{i}" / SAVE], sims / f"sim{i}" / SAVE) for i in range(n)]}), flush=True)
    if a.rt:
        from couch.adapter.sm64_rt import RtFleet
        env = RtFleet(n, sims, a.seed, gpus=tuple(int(g) for g in a.gpus.split(",")), buttons=BUTTONS)
    else:
        from couch.adapter.fleet import make
        env = make(n, sims, a.seed, shards=min(8, n), buttons=BUTTONS, gpus=tuple(int(g) for g in a.gpus.split(",")),
                   restart_every=round(a.restart_every * 600))
    senses = Senses(n, dev, a.reader)
    health = Health().to(dev).eval()
    hs = torch.load(CORE / "senses" / "health.pt", map_location=dev, weights_only=False)
    health.load_state_dict({"gate": torch.zeros(())} | dict(hs["health"]))
    pain = Pain(n)
    from couch.agent.hud import Ledger
    counters = Ledger(n) if a.reader else None
    telem, archive = Telem(run), Archive(run, size=getattr(a, "archive_size", 96), stride=getattr(a, "archive_stride", 1)) if a.archive else None
    lid0 = int(ring.lid[: min(ring.t, ring.c)].max()) + 1 if ring.t else 0
    lives, scal = Lives(run, n, lid0), Scalars(n)
    s2 = thinker = places = None
    if learn and a.judge_every > 0 and a.judge_tokens > 0:
        from couch.agent.s2 import S2
        from couch.agent.judge import BASE, DEV
        from couch.configs import load as game_config
        s2 = S2(model=a.judge_model, effort=a.judge_effort, log=run / "s2.jsonl", max_weekly=a.judge_cap, base=BASE, instructions=DEV, timeout=900.0, workers=a.judge_workers, budget=int(a.judge_tokens * 1e6))
        (run / "rubrics").mkdir(parents=True, exist_ok=True)
        rub_dir = src / "rubrics" if src is not None and (src / "rubrics").exists() else Path(a.judge_rubric_dir) if a.judge_rubric_dir else None
        for q in sorted(rub_dir.glob("stars*.json")) if rub_dir else []:
            if not (run / "rubrics" / q.name).exists():
                (run / "rubrics" / q.name).write_text(q.read_text())
        for name in ("milestones.json", "mile_hist.json", "mile_places.json", "star_ids.json", "task_ids.json"):
            if src is not None and (src / name).exists() and not (run / name).exists():
                (run / name).write_text((src / name).read_text())
        places = Places(run, str(src / "places.json") if src is not None and (src / "places.json").exists() else a.places_from, every=max(60.0, a.judge_every))
        thinker = Thinker(a, run, ring, lives, s2, game_config("sm64")["brief"], counters.held if counters is not None else (lambda i: 0), places)
        thinker.res, thinker.vault = reserve, vault
        thinker.goal_of = lambda i: known[gid[i]] if gid[i] >= 0 else ""
        teach = {g.strip() for g in a.teach.split("|") if g.strip()}
        thinker.taught = lambda i: not teach or thinker.goal_of(i) in teach
        thinker.filed = lambda i, lo, hi, name: file_star(ring, known, i, lo, hi, name)
        thinker.regroup()
    cache = Cache(net, n, dev)
    way, way_h, way_l, way_p, fits, t_fit = Way(n, net.d, a.way_cap) if a.way else None, None, None, np.zeros((n, CHUNK, 1 + NB), np.uint8), 0, -1e9
    if way is not None and a.way_from:
        for f_ in a.way_from.split(","):
            way.load(f_)
        way.due |= {int(x) for c in way.past for x in np.unique(c["lay"])}
    mem_on = a.mem > 0 or live(net.mem_out)
    mem_now = torch.zeros(n, NMEM, device=dev)
    front = Frontier(a.front_cap)
    front.q_fine = a.front_fine
    if a.front_from:
        front.load(a.front_from)
    front.refresh(net, dev)
    follow, f_acc = None, collections.Counter()
    if a.follow:
        import cv2
        from couch.agent.one import Follow
        refs = torch.load(a.follow, map_location="cpu", weights_only=False)["refs"]
        follow = Follow(refs[:a.follow_n] if a.follow_n else refs, n, dev, k=a.follow_k, win=a.follow_win, thr=a.follow_thr, miss=a.follow_miss, mix=a.follow_mix)
        f_E, f_T, f_J, f_P, f_lid, f_chk, f_mt = [[] for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)], lives.lid.copy(), time.time(), Path(a.follow).stat().st_mtime_ns
        f_H, f_F = [[] for _ in range(n)], [[] for _ in range(n)]
        cdir = Path(a.follow).parent / "cand"
        cdir.mkdir(parents=True, exist_ok=True)

        def cand_out(i):
            from_sc, ended = float(follow.sc[follow.r[i]]), bool(follow.ended[i])
            if len(f_E[i]) < 20:
                return 0
            E_ = np.stack(f_E[i])
            nov = follow.novel(E_) < a.follow_nov
            follow.remember(E_)
            if nov.sum() < a.follow_cand:
                return 0
            last = int(np.flatnonzero(nov)[-1])
            tl = f_T[i][last]
            js = [x for x in f_J[i] if x[0] <= tl]
            if not js:
                return 0
            jp = next((x for x in reversed(js) if x[0] <= js[-1][0] - 50), js[0])
            strip = [next((x for x in reversed(js) if x[0] <= js[-1][0] - d), js[0])[1] for d in (150, 50, 0)]
            pads_ = np.stack(f_P[i])
            torch.save({"e": torch.as_tensor(E_[:last + 1]), "pad": pads_[:last + 1], "h": np.stack(f_H[i][:last + 1]), "ef": np.stack(f_F[i][:last + 1]), "ticks": np.asarray(f_T[i][:last + 1]), "n_novel": int(nov.sum()), "end_tick": int(tl), "jpg_end": js[-1][1], "jpg_prev": jp[1], "jpg_strip": strip,
                        "src": [str(run), int(i), int(f_lid[i])], "born": time.time(), "from_score": from_sc, "ended": ended, "id": f"{run.name}_{i}_{int(f_lid[i])}", "parent": follow.ids[follow.r[i]]},
                       cdir / f"{run.name}_{i}_{int(f_lid[i])}.pt")
            return 1
    goal, t_goal, prac, t_anc, t_near = np.full(n, -1), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    anchor, phis, p_anc = np.zeros(n, bool), np.zeros(n), np.zeros(n)
    a_code, a_j, a_len, a_row, a_spot, a_born = np.full(n, -1), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.full(n, -1), np.zeros(n, int)
    a_s = np.zeros((n, a.horizon, MOVE + 2), np.uint8)
    prac_life, kinds_seen = {}, {}
    fpay = FrontierPay(n, need=a.pay_need)
    seed_pay(fpay, a.pay_from or (str(src / "lives.jsonl") if src is not None else ""))
    last_fire, n_still, last_att = np.full(n, -10 ** 9), np.zeros(n, int), {}
    a_ev, win, streak = np.zeros(n), [None] * n, np.zeros(n, int)
    ev_hi, ev_rise = np.zeros(n, bool), [[] for _ in range(n)]
    best_phi, t_best = np.full(n, -np.inf), np.zeros(n, int)
    e_old = None
    if thinker is not None:
        thinker.note = lambda i, life: front.note(prac_life.get((i, life)), ring)
    gx = np.zeros((n, *ring.x.shape[2:]), np.int8)
    gvec = torch.zeros(n, net.d, device=dev)
    mgoal = mrun = None
    mode = plan_mask(a.plan, n)
    since = np.full(n, CHUNK)
    blind = np.zeros(n, int)
    t, off = 0, ring.t
    delays = collections.Counter() if a.rt else None
    stop_t = (lambda tt, wall: (a.hours and tt * n / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60))
    prev_pad, prev_h, prev_kind = np.tile(NOPAD, (n, 1)), np.zeros(n, bool), np.zeros(n, np.uint8)
    hist, lid_seen, t_dark, claims = np.zeros((n, EFF, NB), np.float32), lives.lid.copy(), np.full(n, -10 ** 9), []
    frames = env.step(pads(prev_pad, n))
    t_wall = t_log = t_load = t_front = t_save = t_ring = time.time()
    rt_epoch, minute_ticks = time.monotonic(), []
    m_pub = llm0 = tok0 = 0
    saver, t_star = None, None
    zero_acc = lambda: {"death": 0, "coin": 0, "star": 0, "pain": 0, "late": 0, "ticks": 0, "press": np.zeros(NB), "stick": np.zeros(STICK), "held": 0, "plans": 0, "spread": 0.0,
                        "best_gap": 0.0, "w_max": 0.0, "gain": 0.0, "unc": 0.0, "v": 0.0, "stuck": 0, "ignored": 0, "goals": 0, "reached": 0, "ret_timeout": 0,
                        "anchor_lost": 0, "ret_plans": 0, "far_plans": 0, "att": 0, "att_end": 0, "att_hit": 0, "att_good": 0, "att_still": 0,
                        "att_gain": 0.0, "own_up": 0.0, "ev_fires": 0, "adv_head": 0, "adv_rows": 0, "still_pick": 0.0, "moved": 0,
                        "att_quick": 0, "jammed": 0, "att_front": 0, "q_go": 0, "lost": 0, "att_own": 0, "att_wander": 0, "att_wins": 0, "att_stay": 0,
                        "pad_ms": [], "late_pads": 0, "down": 0}
    acc = zero_acc()
    secs = collections.Counter()

    def layer(i):
        return int(gid[i]) if gid[i] >= 0 else int(counters.held(i)) if counters is not None else 0

    def finish(i, r1, why):
        r0, j = int(a_row[i]), int(a_spot[i])
        lo_ = max(r0, ring.lo())
        o = own_pay(ring, lo_, r1, i) if r1 >= lo_ else 0.0
        base = front.baseline(ring, j) if 0 <= j < front.n else 0.0
        front.record(j, int(a_code[i]), int(i), r0, int(r1), o, int(a_born[i]))
        good = o > base + 1e-3
        if learn and not good and r1 >= lo_:
            ring.kw[np.arange(lo_, r1 + 1) % ring.c, i] = 0.0
        acc["att_end"] += 1
        acc["att_hit"] += int(why == "hit")
        acc["att_gain"] += o
        acc["att_good"] += int(good)
        last_att[int(i)] = (r0, int(r1), int(a_code[i]))
        win[i] = (int(a_code[i]), a_s[i].copy(), j, int(lives.lid[i])) if a_ev[i] >= a.win_ev and why != "hit" else None
        acc["att_wins"] += int(win[i] is not None)
        a_code[i], a_ev[i] = -1, 0.0

    def end(i, why):
        if learn:
            ring.judge(lives.start[i] + off, t + off - 1, int(i))
        lives.claim[i] = fpay.claim[i] + lives.fires[i]
        if learn and reserve is not None and (thinker is None or thinker.stats.get("capped")):
            claims.append(float(lives.claim[i]))
            if len(claims) >= 20 and claims[-1] > 0 and claims[-1] >= np.percentile(claims[-200:], 80):
                keep(reserve, ring, lives.start[i] + off, t + off - 1, int(i))
        lives.peak[i] = fpay.peak[i] if np.isfinite(fpay.peak[i]) else -1.0
        lives.end(int(i), t, why, int(fpay.lay[i]), int(mode[i]))
        fpay.reset(int(i))

    def save_state(final=False):
        nonlocal saver
        try:
            atomic(lambda p: front.save(p, ring), run / "frontier.npz")
        except Exception as e:
            print(json.dumps({"save_failed": "frontier", "error": repr(e)}), flush=True)
        if a.lineage:
            try:
                print(json.dumps({"t": t, "lineage_stars": merge_saves([a.lineage] + sorted(sims.glob(f"sim*/{SAVE}")), a.lineage)}), flush=True)
            except Exception as e:
                print(json.dumps({"save_failed": "lineage", "error": repr(e)}), flush=True)
        if not learn:
            return
        jobs = [(reserve, "reserve.npz"), (vault, "vault.npz")] + ([(ring, "learner_replay.npz")] if final or time.time() - t_ring >= a.ring_every * 60 else [])

        def work():
            for r_, name in jobs:
                if r_ is not None:
                    try:
                        atomic(r_.save, run / name)
                    except Exception as e:
                        print(json.dumps({"save_failed": name, "error": repr(e)}), flush=True)
        if final:
            work()
        elif saver is None or not saver.is_alive():
            saver = threading.Thread(target=work, daemon=True)
            saver.start()
            return any(name == "learner_replay.npz" for _, name in jobs)
        return False

    try:
        while not stop_t(t, time.time() - t_wall):
            c0 = time.perf_counter()
            first = env.dones()
            tok, lives_seen, dark, events = senses(t, frames, first)
            tok_np = tok.cpu().numpy()
            c1 = time.perf_counter()
            secs["sense"] += c1 - c0
            for i in np.flatnonzero(first if t > 0 else np.zeros(n, bool)):
                end(i, "restart")
            sensed = health.read(tok).cpu().numpy()
            sc = scal.step(t, first, dark, sensed, lives_seen, counters, lives.start).astype(np.float16)
            row = ring.add(tok_np, prev_pad, first, ~np.asarray(dark, bool), prev_h, prev_kind, lives.lid.astype(np.int32), sc)
            ring.gid[row % ring.c] = gid
            if tape is not None:
                tape.open(t)
            hist = np.concatenate([hist[:, 1:], (prev_pad[:, None, 1:1 + NB] > 0).astype(np.float32)], 1)
            ef = torch.as_tensor(hist.reshape(n, -1), device=dev)
            blind, stuck = unstick(blind, lives_seen, first, a.stuck)
            acc["stuck"] += int(stuck.sum())
            for e in events:
                if ignored(e, lives.start, t):
                    acc["ignored"] += 1
                    continue
                if e["kind"] == "death":
                    acc["death"] += 1
                    ok = ring.reward(e["a"] + off, e["body"], -a.death_cost, death=True)
                    acc["late"] += int(not ok)
                    if way is not None:
                        way.pay(int(e["a"]), int(e["body"]), -a.death_cost, death=True)
                    if tape is not None:
                        tape.end(int(e["a"]), t, int(e["body"]))
                    end(e["body"], "death")
                jsonl(run / "events.jsonl", {"kind": e["kind"], "tick": int(t)} | {k: (v.item() if isinstance(v, np.generic) else v) for k, v in e.items()})
            if counters is not None and senses.read is not None:
                rd = senses.read
                for i, tick, kind, c_ in counters.step(t, rd["coins"], rd["stars"], rd["shown"][:, 1] & ~np.asarray(dark, bool), dark):
                    v = a.coin_pay * c_ if kind == "coin" else a.star_pay
                    ring.reward(tick + off, int(i), float(v), counter=True)
                    if way is not None and kind == "coin":
                        way.pay(int(tick), int(i), float(v))
                    acc[kind] += c_
                    lives.paid[i] += v
                    lives.coins[i] += c_ if kind == "coin" else 0
                    if kind == "star":
                        if learn:
                            ring.win(tick + off, int(i), int(gid[i]) if gid[i] >= 0 else None)
                            hit = np.arange(tick + off - 2, tick + off + 4)
                            ring.ev[hit[(hit >= ring.lo()) & (hit < ring.t)] % ring.c, int(i)] = 2
                        if thinker is not None:
                            thinker.took(int(i))
                        t_star = t_star or time.time()
                        jsonl(run / "events.jsonl", {"kind": "star", "tick": int(t), "body": int(i), "at": int(tick), "held": int(counters.star_ref[i])})
                        if learn and vault is not None:
                            keep(vault, ring, tick + off - 300, tick + off + 120, int(i))
                        if way is not None and way.success(int(i), int(tick)):
                            way.due.add(int(way.past[-1]["lay"][-1]))
                        if lives.start[i] <= tick:
                            lives.star_at[(int(i), int(lives.lid[i]))] = int(tick)
                            if tape is not None:
                                tape.end(int(tick), t, int(i))
                            end(int(i), "star")
                        else:
                            lives.mark_star(int(i), int(tick))
                        if thinker is not None:
                            thinker.book(int(counters.star_ref[i]))
            lost, back = pain.step(sensed, first, dark)
            for i in np.flatnonzero(lost):
                acc["pain"] += int(lost[i])
                if learn:
                    ring.hurt(row - int(back[i]), int(i), int(lost[i]))
                if tape is not None and a.rl_pain > 0:
                    tape.pay(t - int(back[i]), int(i), -a.rl_pain * float(lost[i]))
                    lives.paid[i] -= a.rl_pain * float(lost[i])
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                h = step(net, cache, tok.to(torch.int8), torch.as_tensor(prev_pad, device=dev), torch.as_tensor(sc, device=dev), torch.as_tensor(first, device=dev))
                if mem_on:
                    ring.mem[row % ring.c] = mem_now.cpu().numpy()
                    h, mem_now = mem_tick(net, h, mem_now)
                gs = net.told(gid_t).to(h.dtype)
                lg = net.act(h + gs, ef).float()
                vv = net.values(h, th).float()
                vt = vv.min(-1).values
                if learn:
                    fo = net.out(h + gs).float()
                    ring.vp[row % ring.c] = symexp(fo[:, 0].clamp(0.0, 8.0)).cpu().numpy().astype(np.float16)
                    ring.wp[row % ring.c] = torch.sigmoid(net.win(h + gs).float()[:, 0]).cpu().numpy().astype(np.float16)
                e_now = norm(net.gemb(tok.to(torch.int8)).float(), dim=-1)
                phi = teach_read(h) if a.read else net.prog(h + gs).float()[:, 0]
                evp = torch.sigmoid(net.ev(h).float()[:, 0])
                plq, pli = net.place(h).float().softmax(-1).max(-1)
                gp = net.gout(h, gvec)[..., NA_:].float().softmax(-1)
            vt_np, phi_np, ev_np = vt.cpu().numpy(), phi.cpu().numpy(), evp.cpu().numpy()
            if follow is not None:
                fg, fm, fst = follow.step(e_now, lives.lid, ~np.asarray(dark, bool), rng)
                for i, r_, j_ in fst.pop("ends", []):
                    jsonl(run / "events.jsonl", {"kind": "follow_end", "tick": int(t), "body": i, "ref": r_, "id": follow.ids[r_], "at": j_})
                f_acc.update(fst)
                f_acc["on"] += int(fm.sum())
                lg = follow.nudge(lg, a.follow_kappa)
                if a.follow_temp != 1.0 and (follow.ended & ~follow.on).any():
                    lg[torch.as_tensor(follow.ended & ~follow.on, device=dev)] /= a.follow_temp
                lit_f = ~np.asarray(dark, bool)
                for i in range(n):
                    if f_T[i] and f_T[i][-1] == t - 1:
                        f_P[i][-1] = prev_pad[i].copy()
                for i in np.flatnonzero(lives.lid != f_lid):
                    f_acc["cands"] += cand_out(i)
                    f_E[i], f_T[i], f_J[i], f_P[i], f_H[i], f_F[i] = [], [], [], [], [], []
                f_lid = lives.lid.copy()
                if t % 3 == 0:
                    en, hn = e_now.half().cpu().numpy(), h.half().cpu().numpy()
                    for i in np.flatnonzero(lit_f):
                        f_E[i].append(en[i])
                        f_P[i].append(np.array([12] + [0] * NB, np.uint8))
                        f_H[i].append(hn[i])
                        f_F[i].append(hist[i].astype(np.uint8))
                        f_T[i].append(t)
                if t % 15 == 0:
                    for i in np.flatnonzero(lit_f):
                        f_J[i].append((t, cv2.imencode(".jpg", np.ascontiguousarray(frames[i][..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()))
                if time.time() - f_chk >= 30:
                    f_chk = time.time()
                    mt = Path(a.follow).stat().st_mtime_ns
                    if mt != f_mt:
                        try:
                            follow.load(torch.load(a.follow, map_location="cpu", weights_only=False)["refs"])
                            f_mt = mt
                            f_acc["reloads"] += 1
                        except Exception as e_:
                            print(json.dumps({"follow_load_failed": repr(e_)}), flush=True)
            a_ev[:] = np.where(a_code >= 0, np.maximum(a_ev, ev_np), 0.0)
            hi = ev_np >= a.win_ev
            for i in np.flatnonzero(hi & ~ev_hi):
                ev_rise[i] = [t] + [x for x in ev_rise[i] if t - x <= 100]
            ev_hi = hi
            if thinker is not None:
                thinker.sense(ev_np)
                for i in np.flatnonzero(hi):
                    thinker.lift(i, ev_np[i], 2 if len(ev_rise[i]) >= 2 else 1)
            c2 = time.perf_counter()
            secs["net"] += c2 - c1
            pconf = plq.cpu().numpy()
            place_now = np.where(pconf >= 0.5, pli.cpu().numpy(), -1)
            lit_now = ~np.asarray(dark, bool)
            lay_now = np.array([layer(i) for i in range(n)])
            stars_now = np.asarray(counters.star_ref) if counters is not None else np.zeros(n)
            if way is not None:
                if t % CHUNK == 0:
                    way_h, way_l = h.float().cpu().numpy(), (lives.lid.copy(), lay_now.copy(), lit_now.copy(), t)
                for L, r_ in list(way.reads.items()):
                    del way.reads[L]
                    if isinstance(r_, Exception):
                        print(json.dumps({"way_failed": repr(r_)}), flush=True)
                    else:
                        if r_[1]:
                            with torch.no_grad():
                                for name, sd_ in r_[1].items():
                                    getattr(net, name).load_state_dict({k_: v_.to(getattr(net, name).state_dict()[k_].dtype) for k_, v_ in sd_.items()})
                            torch.save({k_: {n_: v_.cpu() for n_, v_ in sd_.items()} for k_, sd_ in r_[1].items()} | {"tick": int(t)}, run / "world_model.pt")
                        fits += 1
                        jsonl(run / "events.jsonl", {"kind": "way", "tick": int(t), "lay": L} | r_[0])
                if time.time() - t_fit >= a.way_every:
                    way.due |= {int(x) for x in np.unique(lay_now)}
                if way.due and (way.job is None or not way.job.is_alive()):
                    way.due.clear()
                    way.start(dev, net, wm=a.wm_steps, val=a.val_steps, runs=a.val_steps if a.wander > 1 else 0, k=a.horizon, star=a.star_pay)
                    t_fit = time.time()
            if t % 10 == 0 and lit_now.any() and front.ready:
                li = np.flatnonzero(lit_now)
                got = front.see(e_now[li], tok_np[li], phi_np[li], stars_now[li], t, layer=lay_now[li], place=place_now[li])
                np.add.at(lives.new, li[front.born[got] == t], 1)
            born = np.asarray(first, bool) | (lives.lid != lid_seen)
            if a.plan == "all" and a.plan_share < 1:
                mode = np.where(born, rng.random(n) < a.plan_share, mode)
            lid_seen = lives.lid.copy()
            phis = np.where(born, phi_np, 0.9 * phis + 0.1 * phi_np)
            rd_np = teach_read(h).cpu().numpy() if teach_read is not None and not a.read else phi_np
            reads = np.where(born, rd_np, np.where(lit_now | (teach_read is None), 0.9 * reads + 0.1 * rd_np, reads))
            fpay.lay = lay_now
            for i, v in fpay(phis, lit_now):
                if tape is not None:
                    continue
                lives.paid[i] += v
                acc["own_up"] += v
                ring.reward(row, i, v)
            if tape is not None:
                rl_s = np.where(born, phi_np, np.where(lit_now, 0.9 * rl_s + 0.1 * phi_np, rl_s)).astype(np.float32)
                rl_m = np.where(born, rl_s, rl_m)
                rl_best = rl_m.copy()
                gain = np.where(lit_now & ~born, np.maximum(rl_s - rl_m, 0.0), 0.0)
                rl_m = np.maximum(rl_m, np.where(lit_now, rl_s, rl_m))
                for i in np.flatnonzero(gain > 1e-4):
                    tape.pay(t, int(i), float(a.rl_w * gain[i]))
                    lives.paid[i] += float(a.rl_w * gain[i])
                    acc["own_up"] += float(a.rl_w * gain[i])
            t_dark[~lit_now] = t
            astray, best_phi, t_best = lost_bodies(phis, best_phi, t_best, t, fpay.thr(a.lost_q), lit_now, born, 10 * a.lost_s)
            astray &= t - t_dark > 100
            for i in np.flatnonzero(astray):
                acc["lost"] += 1
                ring.reward(row, int(i), -a.death_cost)
                if tape is not None:
                    tape.end(t, t, int(i))
                lives.paid[i] -= a.death_cost
                jsonl(run / "events.jsonl", {"kind": "reset", "env": int(i), "tick": int(t), "why": "lost", "phi": round(float(phis[i]), 3)})
            if a.ev_pay > 0:
                fire = lit_now & (ev_np >= a.ev_fire) & (t - last_fire >= a.ev_gap) & (lives.fires < a.ev_cap)
                for i in np.flatnonzero(fire):
                    last_fire[i] = t
                    lives.fires[i] += 1
                    acc["ev_fires"] += 1
                    ring.reward(row, int(i), a.ev_pay)
                    lives.paid[i] += a.ev_pay
                    if thinker is not None:
                        thinker.ev_rows.setdefault((int(i), int(lives.lid[i])), set()).add(int(row))
                        thinker.anchor(int(i), t, 1, 1.0)
            lives.claim[:] = fpay.claim + lives.fires
            trying = a_code >= 0
            close3, close1 = gp[:, :7].sum(-1).cpu().numpy(), gp[:, :2].sum(-1).cpu().numpy()
            cos = (e_now * gvec).sum(-1).cpu().numpy()
            gi = np.clip(goal, 0, None)
            gpl = np.where(goal >= 0, front.pl[gi], -1)
            pmatch = (gpl >= 0) & (place_now == gpl)
            arrive, near = arrived(goal, anchor, cos, close1, close3, pmatch, front.fine, front.wide, tight=(goal >= 0) & front.tight[gi])
            np.add.at(front.hits, goal[arrive], 1)
            acc["reached"] += int(arrive.sum())
            anchor[arrive], t_anc[arrive], t_near[arrive], p_anc[arrive] = True, t, t, phis[arrive]
            t_near[near] = t
            if t % 100 == 0:
                if e_old is not None:
                    sim = (e_now * e_old).sum(-1).cpu().numpy()
                    n_still = np.where((sim >= front.fine) & (goal >= 0) & ~anchor, n_still + 1, 0)
                e_old = e_now.clone()
            jam = (n_still >= 2) & (goal >= 0) & ~anchor
            acc["jammed"] += int(jam.sum())
            late = ((goal >= 0) & ~anchor & (t - t_goal >= 10 * a.return_max)) | jam
            gone = anchor & ~near & (t - t_near >= 10 * a.away_max)
            acc["ret_timeout"] += int(late.sum())
            acc["anchor_lost"] += int(gone.sum())
            prac[anchor & near] += 1
            moved = anchor & (goal >= 0) & (phis > p_anc + a.moved)
            acc["moved"] += int(moved.sum())
            done = np.asarray(first, bool) | late | gone | moved | (anchor & ((prac >= 10 * a.practise) | (t - t_anc >= 20 * a.practise))) | ((goal < 0) & (t - t_goal >= 10 * a.practise))
            for i in np.flatnonzero((done | (lost > 0)) & trying):
                finish(i, row, "hit" if lost[i] > 0 and not done[i] else "cut")
            for i in np.flatnonzero(done):
                w_ = None
                if mode[i] and front.n:
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                        r_ = reach(net.gout(h[i:i + 1].expand(front.n, -1), front.e[:front.n])[..., NA_:]).float().cpu().numpy()
                    w_ = front.gains(phis[i], r_ / max(float(r_.max()), 1e-9) + 1e-3)
                    if jam[i]:
                        w_[goal[i]] = 0.0
                n_still[i] = 0
                g = front.pick(rng, w_, layer=lay_now[i], rank=False) if mode[i] and a.goals else -1
                goal[i], t_goal[i], prac[i], anchor[i] = g, t, 0, False
                if g >= 0:
                    front.tried(g)
                    gx[i], gvec[i] = front.x[g], front.e[g]
                    acc["goals"] += 1
            at0 = anchor & near
            busy = at0 | ((a_code >= 0) & (a_j < a_len))
            tries = frontier_tries(phis, fpay.thr(a.try_q), lit_now, busy, a.try_p if a.goals else 0.0, rng)
            if a.q_go > 0:
                with torch.autocast("cuda", torch.bfloat16):
                    qg = q_ready(net, h, a.adv_min, a.q_go) & lit_now & ~busy & mode
                acc["q_go"] += int(qg.sum())
                tries |= qg
            at = at0 | tries
            toward = (goal >= 0) & ~at
            hp, held, kind = prev_pad.copy(), np.ones(n, bool), np.zeros(n, np.uint8)
            pp = np.zeros((n, NA_), np.float16)
            if intent is not None or skill is not None:
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    basis = net.intent_basis(h + gs, ef).float()
                effect = basis[:, intent_dim]
                sensitivity = effect.std(-1).cpu().numpy()
            if intent is not None:
                active = intent.sample(t, lives.lid, lit_now, sensitivity)
                sides = torch.as_tensor(np.where(active, intent.draw, 0), device=dev)
                lg[:, :STICK] += basis[:, 0] * torch.as_tensor(active, device=dev)[:, None] + effect * sides[:, None]
            planner, steer_lit = mode, lit_now
            if use_transitions:
                previous = env.executed_actions()[:, :1 + NB] if a.rt else prev_pad
                with torch.no_grad():
                    lg, recognized = net.transition_policy(lg, h, torch.as_tensor(previous, device=dev), gid_t)
                recognized = recognized.cpu().numpy() & lit_now
                planner, steer_lit = mode & ~recognized, lit_now & ~recognized
            fresh = ~planner & (rng.random(n) >= a.stick)
            if fresh.any():
                pa = sample(lg, gen).cpu().numpy()
                hp[fresh], held[fresh], kind[fresh] = pa[fresh], False, 5
                pp[fresh] = probs(lg).cpu().numpy()[fresh].astype(np.float16)
            due = planner & (since >= CHUNK)
            c3 = time.perf_counter()
            secs["decide"] += c3 - c2
            if due.any():
                for i in np.flatnonzero(due & (a_code >= 0) & (a_j >= a_len)):
                    finish(i, row, "end")
                trying = a_code >= 0
                start, cont = due & at & ~trying, due & trying
                far = close3 < a.far_close
                groups = ((start, "start"), (cont, "cont"), (due & toward & ~trying & ~far, "back"), (due & toward & ~trying & far, "far"), (due & (goal < 0) & ~trying & ~at, "free"))
                for grp, how in groups:
                    if not grp.any():
                        continue
                    ids = np.flatnonzero(grp)
                    idx = torch.as_tensor(ids, device=dev)
                    F, codes, spots, own = None, [], None, np.zeros(len(ids), bool)
                    if how == "start":
                        F = np.zeros((len(ids) * a.cands, a.horizon, MOVE + 2), np.uint8)
                        spots = np.where((goal[ids] >= 0) & ~tries[ids], goal[ids], front.nearest(e_now[idx], layer=lay_now[ids]))
                        acc["att_front"] += int(tries[ids].sum())
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                            ap = net.adv(h[idx]).float().softmax(-1).cpu().numpy()
                            qv = net.q(h[idx]).float().cpu().numpy()
                        for r_, i in enumerate(ids):
                            sp = int(spots[r_])
                            tm = [int(c) for c in np.argsort(-ap[r_])[:4] if c and ap[r_, c] >= a.adv_min]
                            acc["adv_head"] += int(bool(tm))
                            w, win[i] = win[i], None
                            if w is not None and w[3] == int(lives.lid[i]) and w[2] == sp and streak[i] < 4:
                                c = w[0]
                                F[r_ * a.cands:(r_ + 1) * a.cands] = w[1]
                                streak[i] += 1
                                acc["att_stay"] += 1
                            else:
                                streak[i] = 0
                                c = pick_move(move_prior(tm, wander=bool(a.wander)), qv[r_], rng, a.q_mix, a.q_temp)
                                if c == WANDER:
                                    c = WANDER + 1 + (way.stick(h[int(i)], rng, a.q_mix, a.q_temp) if way is not None and a.wander > 1 else int(rng.choice(EDGE)))
                                    F[r_ * a.cands:(r_ + 1) * a.cands, :, MOVE + 1] = c - WANDER
                                else:
                                    F[r_ * a.cands:(r_ + 1) * a.cands, :, :MOVE + 1] = schedules(c, a.cands, a.horizon, rng, a.tail)
                            codes.append(c)
                            own[r_] = c >= OWN
                            acc["att"] += 1
                            acc["att_own"] += int(c == OWN)
                            acc["att_wander"] += int(c > WANDER)
                            acc["att_still"] += int(move_still(c))
                            acc["att_quick"] += int(move_quick(c))
                            kinds_seen[c] = kinds_seen.get(c, 0) + 1
                            if thinker is not None and tries[i]:
                                thinker.mtry[(int(i), int(lives.lid[i]))] = t
                    elif how == "cont":
                        F = np.zeros((len(ids) * a.cands, a.horizon, MOVE + 2), np.uint8)
                        own = a_code[ids] >= OWN
                        for r_, i in enumerate(ids):
                            seg = a_s[i, a_j[i]:]
                            F[r_ * a.cands:(r_ + 1) * a.cands, :len(seg)] = seg
                    by_goal = how == "back"
                    dvec = torch.full((len(ids),), float(a.plan_death_cost), device=dev)
                    with torch.autocast("cuda", torch.bfloat16):
                        pad_p, _, pst = plan(net, th, h[idx], n=a.cands, k=a.horizon, kappa=a.kappa, m=mgoal if by_goal else mrun, eff=ef[idx],
                                               goal=gvec[idx] if how != "free" else None, score_goal=by_goal, gen=gen,
                                               force=None if F is None else torch.as_tensor(F, device=dev), pw=0.0 if by_goal else a.pw,
                                               still=a.still if how in ("start", "cont") else a.still_travel, cdmg=a.cdmg, death=dvec,
                                               free=torch.as_tensor(np.repeat(own, a.cands), device=dev) if own.any() else None, opt=a.opt, say=gs[idx], fw=0.0 if by_goal else a.fw * a.coin_pay,
                                               read=teach_read if a.read else None)
                    hp[grp], held[grp], kind[grp] = pad_p.cpu().numpy(), False, {"start": 3, "cont": 3, "back": 2, "far": 2, "free": 1}[how]
                    acc["still_pick"] += pst["still"] * len(ids)
                    if by_goal:
                        mgoal = pst["m"] if mgoal is None else 0.99 * mgoal + 0.01 * pst["m"]
                        acc["ret_plans"] += len(ids)
                        continue
                    acc["far_plans"] += len(ids) if how == "far" else 0
                    mrun = pst["m"] if mrun is None else 0.99 * mrun + 0.01 * pst["m"]
                    pp[grp] = probs(lg[idx]).cpu().numpy().astype(np.float16)
                    acc["plans"] += len(ids)
                    for key in ("spread", "best_gap", "w_max", "gain", "unc"):
                        acc[key] += pst[key] * len(ids)
                    if how == "start":
                        pick = pst["pick"].cpu().numpy()
                        for r_, i in enumerate(ids):
                            a_s[i] = F[r_ * a.cands + pick[r_]]
                            pressed = np.flatnonzero(a_s[i][:, :MOVE].any(-1))
                            a_len[i] = a.horizon if own[r_] else min(a.horizon, (int(pressed[-1]) + 1 if len(pressed) else 0) + a.tail)
                            a_code[i], a_j[i], a_row[i], a_spot[i], a_born[i] = codes[r_], 0, row, spots[r_], front.born[spots[r_]] if spots[r_] >= 0 else -1
                            if learn:
                                ring.att[row % ring.c, i] = codes[r_]
                            prac_life[(int(i), int(lives.lid[i]))] = int(spots[r_])
                a_j[start | cont] += 1
                since[due] = 0
            if probes is not None or skill is not None:
                controller = probes if probes is not None else skill
                chosen = np.where(fresh, hp[:, 0].astype(int), -1) if skill is not None else None
                score = sensitivity if skill is not None else phis
                active = controller.sample(t, lives.lid, lit_now, score, chosen) & (controller.draw < STICK)
                hp[active, 0] = controller.draw[active]
                held[active] = np.all(hp[active] == prev_pad[active], axis=1)
                fresh[active], kind[active] = False, 6
            if retry is not None:
                applied = env.executed_actions()[:, :hp.shape[1]] if a.rt else prev_pad
                received = screen_receipts(env, prev_pad) if a.rt else ~np.asarray(env.dones(), bool)
                endpoint = env.action_intervals_complete() & env.live() & ~env.late_actions() & ~first if a.rt and not retry.collect else None
                context = h + gs if retry.op or retry.continuation else h
                recovering = retry.step(t, net, tok, frames, context, applied, received, lit_now, lives.lid, hp, held, fresh, kind,
                                        available=steer_lit & ~(mode | stuck | astray), endpoint=endpoint, verb_context=h)
                steer_lit = steer_lit & ~recovering
            if steering is not None:
                steer_active = steering.step(t, net, frames, e_now, h, lg, lives.lid, steer_lit, prev_pad, hp, held, fresh, kind,
                                             late=env.late_actions() if a.rt and steering.trials is not None else None,
                                             executed=env.executed_actions()[:, :hp.shape[1]] if a.rt and steering.span else None, tokens=tok)
            since += 1
            c4 = time.perf_counter()
            secs["plan"] += c4 - c3
            if learn:
                ring.pp[row % ring.c] = pp
            if tape is not None and screen_tape is None:
                tape.fill(t, h.float().cpu().numpy().astype(np.float16), hp, pp, fresh, lit_now, lives.lid.astype(np.int32), rl_best)
            lives.vpeak = np.maximum(lives.vpeak, vt_np)
            acc["v"] += float(vt_np.mean())
            if thinker is not None:
                press = ((hp[:, 1:1 + MOVE] > 0) & (prev_pad[:, 1:1 + MOVE] == 0)).any(-1)
                aim = (np.maximum(phi_np, phis) >= fpay.thr(a.check_q)) & lit_now
                for i in np.flatnonzero(aim & press):
                    thinker.anchor(int(i), t, 0, float(phis[i]))
            if thinker is not None:
                thinker.tick(t, frames, place_now, phi_np, pconf)
                thinker.step(t, off)
                while thinker.advice:
                    i, life, rows_at, codes, mile = thinker.advice.pop()
                    for r_ in rows_at:
                        if not ring.lo() <= r_ < ring.t:
                            continue
                        rows_ = np.arange(max(ring.lo(), r_ - 30), min(ring.t, r_ + 31))
                        rows_ = rows_[ring.lid[rows_ % ring.c, i] == ring.lid[r_ % ring.c, i]]
                        ring.adv[rows_ % ring.c, i] = (list(codes) + [-1] * 4)[:4]
                        acc["adv_rows"] += len(rows_)
            if way is not None and way_h is not None:
                way_p[:, t % CHUNK] = hp
                if t % CHUNK == CHUNK - 1:
                    way.add(way_h, way_p, way_l[0] * n + np.arange(n), way_l[1], way_l[2], way_l[3])
            if archive is not None:
                archive.add(t + off, frames, hp, lives_seen, first)
            if dump is not None and steering is None:
                dump.add(t + off, tok_np, h.float().cpu().numpy(), hp, lives.lid, lit_now, first, sc, phi_np, phis, fresh, reads)
            if (stuck | astray).any():
                env.restart(stuck | astray)
                for i in np.flatnonzero(stuck):
                    jsonl(run / "events.jsonl", {"kind": "reset", "env": int(i), "tick": int(t), "why": "lives unreadable"})
            c5 = time.perf_counter()
            secs["think"] += c5 - c4
            frames = env.step(pads(hp, n))
            secs["env"] += time.perf_counter() - c5
            if screen_tape is not None:
                received = screen_receipts(env, hp) if a.rt else ~env.dones()
                received &= ~(stuck | astray)
                applied_pad = env.executed_actions()[:, :hp.shape[1]] if a.rt else hp
                observed = e_now.half().cpu().numpy() if t % screen_tape["span"] == 0 else None
                tape.fill(t, h.detach().half().cpu().numpy(), applied_pad, pp, fresh & received, lit_now, lives.lid, rl_best,
                          observed=observed, received=received)
            if a.rt:
                minute = int((time.monotonic() - rt_epoch) // 60)
                if minute > len(minute_ticks):
                    minute_ticks.extend([t + off] * (minute - len(minute_ticks)))
                lat = env.latency_ms()
                delays.update(np.rint(lat[np.isfinite(lat)] * 10).astype(np.int64))
                if steering is not None:
                    sent = steer_active & env.live()
                    applied = env.executed_actions()[:, :hp.shape[1]]
                    matched = (applied == hp).all(1)
                    exec_ok = env.live() & ~env.late_actions() & matched
                    steering.stats.update(submitted_live=int(sent.sum()), observed_matching_pad=int((sent & matched).sum()))
                acc["pad_ms"].append(lat[np.isfinite(lat)])
                acc["late_pads"] += int(env.late_actions().sum())
                acc["down"] += int((~env.live()).sum())
            if dump is not None and steering is not None:
                dump.add(t + off, tok_np, h.float().cpu().numpy(), hp, lives.lid, lit_now, first, sc, phi_np, phis, fresh, reads,
                         screen=e_now, exec_ok=exec_ok if a.rt else np.ones(n, bool))
            telem.add(t + off, env.telem())
            prev_pad, prev_h, prev_kind = applied_pad if screen_tape is not None and a.rt else hp, held, kind
            acc["press"] += hp[:, 1:].sum(0)
            acc["held"] += int(held.sum())
            acc["stick"] += np.bincount(hp[:, 0], minlength=STICK)
            acc["ticks"] += n
            t += 1
            for p in procs:
                if not p.is_alive():
                    raise RuntimeError(f"a learning process exited with code {p.exitcode}")
            if time.time() - t_load >= a.pub_every:
                if tape is not None and Path(a.read).stat().st_mtime_ns != read_mt:
                    try:
                        teach_read, read_mt = Read(a.read, dev), Path(a.read).stat().st_mtime_ns
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                            rl_s = teach_read(h).float().cpu().numpy()
                        rl_m = rl_s.copy()
                        jsonl(run / "events.jsonl", {"kind": "read", "tick": int(t), "mean": round(float(rl_s.mean()), 3)})
                    except Exception as e_:
                        print(json.dumps({"read_load_failed": repr(e_)}), flush=True)
                pol_f = Path(a.rl_pool) / "policy.pt" if tape is not None else None
                if pol_f is not None and pol_f.exists() and pol_f.stat().st_mtime_ns != rl_mt:
                    try:
                        rl_mt = pol_f.stat().st_mtime_ns
                        got = torch.load(pol_f, map_location=dev, weights_only=False)
                        if got.get("screen") != screen_tape:
                            raise ValueError("published weights and actor use different screen calibrations")
                        net.load_state_dict(got["rl"], strict=False)
                        rl_up = int(got["updates"])
                    except Exception as e_:
                        print(json.dumps({"policy_load_failed": repr(e_)}), flush=True)
                if learn and (run / "pub.pt").exists():
                    mt = (run / "pub.pt").stat().st_mtime_ns
                    if mt != m_pub:
                        net.load_state_dict(torch.load(run / "pub.pt", map_location=dev, weights_only=False)["net"])
                        cache = rebuild(net, cache, ring, dev)
                        m_pub = mt
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    front.refresh(net, dev, ring, rng)
                    gvec = norm(net.gemb(torch.as_tensor(gx, device=dev)).float(), dim=-1)
                t_load = time.time()
            if time.time() - t_save >= a.save_every * 60:
                if save_state():
                    t_ring = time.time()
                t_save = time.time()
            if time.time() - t_log >= a.log_every:
                now = time.time()
                if thinker is not None and counters is not None:
                    for i in np.flatnonzero(counters.steady()):
                        k = thinker.unheld(int(i), int(counters.star_ref[i]))
                        if k:
                            jsonl(run / "events.jsonl", {"kind": "unheld", "tick": int(t), "body": int(i), "held": int(counters.star_ref[i]), "dropped": k})
                steps = max(acc["ticks"] // n, 1)
                pr = acc["stick"] / max(acc["stick"].sum(), 1)
                rowl = {"tick": t, "row": t + off, "minutes": round((now - t_wall) / 60, 3), "body_hours": round(t * n / 36000, 4), "env_steps_per_s": round(acc["ticks"] / (now - t_log), 1),
                        "death": acc["death"], "coin": acc["coin"], "star": acc["star"], "pain_units": acc["pain"], "late": acc["late"], "stuck": acc["stuck"], "ignored": acc["ignored"],
                        "held": round(acc["held"] / max(acc["ticks"], 1), 4), "press": dict(zip(BUTTONS[:NB], (acc["press"] / max(acc["ticks"], 1)).round(4).tolist())),
                        "stick_entropy": round(float(-(pr[pr > 0] * np.log(pr[pr > 0])).sum()), 3), "still_share": round(float(pr[12]), 4), "v": round(acc["v"] / steps, 4),
                        "plans": acc["plans"], "plan_spread": round(acc["spread"] / max(acc["plans"], 1), 4), "plan_best_gap": round(acc["best_gap"] / max(acc["plans"], 1), 4),
                        "plan_w_max": round(acc["w_max"] / max(acc["plans"], 1), 4), "plan_gain": round(acc["gain"] / max(acc["plans"], 1), 4), "plan_unc": round(acc["unc"] / max(acc["plans"], 1), 5),
                        "plan_still_pick": round(acc["still_pick"] / max(acc["plans"] + acc["ret_plans"], 1), 4),
                        "pay": {"level": fpay.level(), "up": round(acc["own_up"], 3), "ev_fires": acc["ev_fires"]}, "plan_m": None if mrun is None else round(mrun, 5),
                        "lives": np.asarray(lives_seen).tolist(), "ms_per_tick": {k: round(1000 * v / steps, 2) for k, v in secs.items()}}
                if follow is not None:
                    rowl["follow"] = {"on_share": round(f_acc["on"] / max(acc["ticks"], 1), 4)} | {k: int(v) for k, v in f_acc.items() if k != "on"}
                    f_acc = collections.Counter()
                if way is not None:
                    rowl["memory"] = {"decisions": int(way.t), "kept_lives": len(way.past), "fits": fits}
                if tape is not None:
                    rowl["rl"] = {"tape_t": tape.t, "rl_updates": rl_up, "best_mean": round(float(rl_m.mean()), 3), "best_max": round(float(rl_m.max()), 3), 
                                  "read_mean": round(float(rl_s.mean()), 3)}
                rowl["front"] = {"n": front.n, "delta": round(front.delta, 4), "fine": round(front.fine, 4), "goals": acc["goals"], "reached": acc["reached"],
                                 "ret_timeout": acc["ret_timeout"], "anchor_lost": acc["anchor_lost"], "returning": int(toward.sum()), "at_goal": int(at.sum()), "anchored": int(anchor.sum()),
                                 "ret_plans": acc["ret_plans"], "far_plans": acc["far_plans"], "attempts": acc["att"], "att_ended": acc["att_end"],
                                 "att_hit": acc["att_hit"], "att_good": acc["att_good"], "att_still": acc["att_still"], "att_quick": acc["att_quick"], "att_pay": round(acc["att_gain"] / max(acc["att_end"], 1), 4),
                                 "moves": {move_name(c): k for c, k in sorted(kinds_seen.items(), key=lambda kv: -kv[1])[:6]}, "spots_tried": len(front.kinds),
                                 "adv_head": acc["adv_head"], "adv_rows": acc["adv_rows"], "moved": acc["moved"], "jammed": acc["jammed"], "att_front": acc["att_front"], "q_go": acc["q_go"], "lost": acc["lost"],
                                 "att_own": acc["att_own"], "att_wander": acc["att_wander"], "att_wins": acc["att_wins"], "att_stay": acc["att_stay"], "top_prog": round(float(front.prog[:front.n].max()), 3) if front.n else None}
                if steering is not None:
                    rowl["steering"] = dict(steering.stats)
                if a.rt:
                    ms = np.concatenate([np.zeros(0)] + acc["pad_ms"])
                    rowl["rt"] = {"frame_to_pad_ms": {q: round(float(np.percentile(ms, p)), 1) for q, p in (("p50", 50), ("p95", 95), ("max", 100))} if ms.size else None,
                                  "late_pads": round(acc["late_pads"] / max(acc["ticks"], 1), 4), "booting": round(acc["down"] / max(acc["ticks"], 1), 4),
                                  "dropped_frames": int(env.stats()["dropped_frames"].sum()), "deadlines": env.deadline_stats()}
                if s2 is not None:
                    rowl["llm_calls_per_body_hour"] = round((s2.count - llm0) / max(acc["ticks"] / 36000, 1e-9), 1)
                    rowl["llm_tokens_per_body_hour"], rowl["llm_tokens"] = round((s2.tokens - tok0) / max(acc["ticks"] / 36000, 1e-9)), s2.tokens
                    llm0, tok0 = s2.count, s2.tokens
                if thinker is not None:
                    rowl["thinker"] = dict(thinker.stats) | {"s2": s2.stats(), "bar": thinker.tbar.value(), "queue": len(thinker.queue), "cur_mile": thinker.cur_mile,
                                                             "check_queue": len(thinker.cq), "checking": len(thinker.checking), "miles": len(thinker.miles),
                                                             "votes": {str(len(k)) + ":" + "|".join(k): int(m) for k, m in thinker.votes.items()}}
                    if places is not None:
                        rowl["places"] = dict(places.stats) | {"canon": len(places.canon), "pending": len(places.pending)}
                rowl["ram_gb_available"] = round(mem_gb()[0], 1)
                jsonl(run / "log.jsonl", rowl)
                print(json.dumps(rowl), flush=True)
                if rowl["ram_gb_available"] < a.mem_floor / 2:
                    print(json.dumps({"stopping": "the box is short of memory", "ram_gb_available": rowl["ram_gb_available"]}), flush=True)
                    (run / "STOP").touch()
                t_log = now
                acc = zero_acc()
                secs = collections.Counter()
                kinds_seen = {}
            if (run / "STOP").exists() or (a.after_star and t_star is not None and time.time() - t_star >= a.after_star * 60):
                break
    finally:
        if steering is not None and steering.trials is not None:
            steering.trials.close(t)
        if delays:
            ms = np.array(sorted(delays), dtype=np.int64)
            counts = np.cumsum([delays[k] for k in ms])
            latency = {k: float(ms[np.searchsorted(counts, q * counts[-1])] / 10) for k, q in (("p50", .5), ("p95", .95), ("p99", .99))}
            with (run / "rt.json").open("w") as f:
                json.dump({"frame_to_pad_ms": latency, "frames": int(counts[-1]), "deadlines": env.deadline_stats(), "minute_ticks": minute_ticks,
                           "steering": dict(steering.stats) if steering is not None else {}}, f)
        if procs:
            (run / "STOP_LEARN").touch()
        if way is not None and way.job is not None:
            way.job.join(600)
        for fn in (telem.flush, (retry.close if retry is not None else None), (archive.close if archive is not None else None), (dump.close if dump is not None else None), (thinker.close if thinker is not None else None),
                   ((lambda: atomic(way.save, run / "way.npz")) if way is not None else None)):
            if fn is not None:
                try:
                    fn()
                except Exception as e:
                    print(json.dumps({"close_failed": repr(e)}), flush=True)
        if saver is not None:
            saver.join(1800)
        save_state(final=True)
        try:
            json.dump({"ticks": t, "body_hours": round(t * n / 36000, 4), "ring_t": ring.t, "off": off}, open(run / "meta.json", "w"), indent=1)
        except Exception:
            pass
        for p in procs:
            p.join(900)
        for fn in ((s2.close if s2 is not None else None), env.close):
            if fn is not None:
                try:
                    fn()
                except Exception as e:
                    print(json.dumps({"close_failed": repr(e)}), flush=True)


def play_args(argv):
    ap = argparse.ArgumentParser(description="one plays: every part of the network learns together from its own lives, Terra reviews them, and the agent plans with its own world model",
                                 epilog="For an offline native intent fit, use: one.py fit-intent --help")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True, help="a one network: net.pt of an offline fit, or pub.pt / ckpt_u<k>.pt / net.pt of a live run")
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--hours", type=float, default=0.0, help="game body-hours (frozen reads)")
    ap.add_argument("--frozen", type=int, default=0)
    ap.add_argument("--steer", action="store_true", help="choose pads for the visual goal predicted by the checkpoint")
    ap.add_argument("--steer-nominal", action="store_true", help="include the pad that supplied the current autonomous goal among its candidates")
    ap.add_argument("--steer-trials", default="", help="evaluate randomly requested visual outcomes at natural starts using an own-play trial file")
    ap.add_argument("--intent-hold", type=float, nargs=2, metavar=("TICKS", "SENSITIVITY"), help="play the native network's chosen stick for the duration used to learn its effect at sufficiently sensitive views")
    ap.add_argument("--intent-axis", choices=("side", "depth"), default="side", help="screen axis for goal trials or sensitivity-gated stick holds")
    ap.add_argument("--intent-trials", type=float, help="test opposite two-second goals when their learned stick-logit sensitivity exceeds this value")
    ap.add_argument("--probe-stick", type=int, default=0, help="collect training footage with randomized stick holds of this many ticks, including an ordinary-policy control")
    retries = ap.add_mutually_exclusive_group()
    retries.add_argument("--retry-probes", action="store_true", help="measure randomized changes followed by an exact retry")
    retries.add_argument("--retry-opportunity", action="store_true", help="compare temporary changes of one input with continuing ordinary play")
    ap.add_argument("--probe-min-read", type=float, default=-1e9, help="minimum smoothed screen score at which to start a training probe")
    ap.add_argument("--rt", type=int, default=0)
    ap.add_argument("--size", default="")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--gpus", default="2")
    ap.add_argument("--learn-device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stick", type=float, default=0.75, help="policy bodies repeat their previous pad with this probability")
    ap.add_argument("--plan", default="all", choices=("all", "off"), help="every body plans, or none (the policy alone, for frozen reads)")
    ap.add_argument("--cands", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=10, help="imagined chunks of 0.3 s per plan")
    ap.add_argument("--kappa", type=float, default=2.0, help="search sharpness: imagined score gaps are read in units of kappa times the agent's own typical spread")
    ap.add_argument("--still", type=float, default=0.25, help="share of the planner's candidates that hold the stick still during practice")
    ap.add_argument("--still-travel", type=float, default=0.0, help="the same while travelling (11-06 audit: a degraded network stood still 0.548 with them vs 0.453 without)")
    ap.add_argument("--cdmg", type=float, default=0.1, help="the planner's cost per wedge of imagined damage (damage is never paid)")
    ap.add_argument("--restart-every", type=float, default=60.0)
    ap.add_argument("--saves", default="")
    ap.add_argument("--lineage", default="", help="the lineage's game save (sm64_save_file.bin): every star and door any body of the lineage has saved; it is merged into each body's save before the games boot, and every body's save is merged back into it at each --save-every and at the end, so the stars the agent took stay taken in every later run (empty: each run starts from blank saves)")
    ap.add_argument("--stuck", type=int, default=250, help="ticks with the lives count unreadable (a game over) before the game restarts")
    ap.add_argument("--reader", default=str(CORE / "senses" / "reader.pt"))
    ap.add_argument("--archive", type=int, default=0)
    ap.add_argument("--archive-size", type=int, default=96, help="width of the archived frames (0: the full frame, for perception probes)")
    ap.add_argument("--dump", type=int, default=0, help="record what the agent itself had each tick under <run>/dump: its trunk state, executed pad, life, senses and every pay it was given, and its frame tokens every this many ticks (0: off; -1: no tokens)")
    ap.add_argument("--log-every", type=float, default=60.0)
    ap.add_argument("--pub-every", type=float, default=30.0)
    ap.add_argument("--keep-min", type=float, default=30.0)
    ap.add_argument("--save-every", type=float, default=15.0, help="minutes between saves of the frontier, the reserve and the success store")
    ap.add_argument("--ring-every", type=float, default=60.0, help="minutes between saves of the whole replay")
    ap.add_argument("--resume-from", default="", help="a run directory whose replay, reserve, success store, frontier, places and lives this run continues")
    ap.add_argument("--after-star", type=float, default=0.0, help="live minutes to keep playing after the first star, then stop (0: no stop)")
    ap.add_argument("--cap", type=int, default=1_800_000)
    ap.add_argument("--reserve", type=int, default=200_000)
    ap.add_argument("--reserve-share", type=float, default=0.25)
    ap.add_argument("--reserve-from", default="")
    ap.add_argument("--vault", type=int, default=100_000, help="rows of the success store: lives with events or stars, never overwritten by ordinary kept lives")
    ap.add_argument("--vault-share", type=float, default=0.1)
    ap.add_argument("--front-share", type=float, default=0.25, help="share of each training batch drawn from windows around moments Terra rated in the top of its progress scale")
    ap.add_argument("--front-q", type=float, default=0.9)
    ap.add_argument("--front-tau", type=float, default=5.0, help="those windows favour the highest ratings: a moment rated this many points higher on Terra's 0-100 scale is drawn e times as often, so a new best-rated situation is learned within minutes")
    ap.add_argument("--mem", type=float, default=0.0, help="give each body a recurrent memory the network reads every tick, beyond its 25.6-s attention window: a gated state updated from the network's own state, stored in the replay so the learner unrolls it through each window; its read-out starts at zero (0: off)")
    ap.add_argument("--step-w", type=float, default=1.0, help="weight of ranking the progress sense by verified steps: within a life, moments after a step rank above those before it, and the last seconds before a step rise")
    ap.add_argument("--event-starts", type=int, default=1, help="half of the imagined roll-outs in a window with an event start in the 3 s before it")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--P", type=int, default=128)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--S", type=int, default=16)
    ap.add_argument("--KD", type=int, default=17)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-warm", type=int, default=2000, help="updates over which the learning rate rises from zero when the optimizer starts without its saved state (any checkpoint that gained or lost a parameter): on 11-11 a cold start moved the policy and the teacher-taught senses 33 units from the start network in 10 updates and 204 in 300, a warm-up 0.04 and 1.0")
    ap.add_argument("--ratio", type=float, default=32.0, help="rows trained per new row, at most")
    ap.add_argument("--pi-warm", type=int, default=1000, help="updates before the outcome loss moves the policy (the values re-fit to the new pay first)")
    ap.add_argument("--pi", type=float, default=10.0, help="weight of the one rule that moves the policy: imitate the pad it played, in proportion to how much more of the game's own counter events really followed than it forecast before (coins in coin units, discounted 0.97 a tick; a life that took the star, by the star's worth times how little the star was expected); zero when nothing followed, when a death followed within 6 s, and on rows without a play-time forecast")
    ap.add_argument("--hold", type=float, default=1.0, help="weight of holding what was learned before this run: on every row of current play the policy, the progress sense, the event sense, the advice and the place sense are pulled to what the network this run started from reads there (a frozen copy in the learner), on imagined states too; a confirming outcome moves the policy's linear layer against it and a fresh answer of the teacher moves a sense, nothing else does; the progress sense of a sentence the teacher is asked about in this run is held at a quarter of the weight, so it starts from what is known and moves where it is told (0: off - on 11-11 a run without it lost the route within 64 body-hours)")
    ap.add_argument("--hold-taught", type=float, default=0.0, help="share of the hold that applies to the progress sense under a sentence the teacher is being asked about: at 0.25 (C5-summit, 11-11) the sense under the new sentence moved a tenth of the way to the teacher's ratings in 75 minutes and search kept walking to the old star's spot; a new sentence has no earlier answers to hold")
    ap.add_argument("--fw", type=float, default=0.0, help="what search gives for one counter event its forecast sees along an imagined future, in units of the event's pay (0: search does not read the forecast; at 5 it changed nothing in frozen play, R564)")
    ap.add_argument("--way", type=int, default=0, help="1: keep the agent's own states, pads, coins and deaths as it plays (every third tick, lives with a star kept for good); every --way-every seconds the world model (--wm-steps) and the value (--val-steps) learn from them; stars, coins and deaths are the pay (no teacher's label)")
    ap.add_argument("--way-from", default="", help="way.npz files of earlier runs, comma-separated: their remembered lives continue here (the agent's own states and pads, no teacher's label)")
    ap.add_argument("--way-cap", type=int, default=400_000, help="remembered decisions of lives without the star (0.3 s each, 0.8 KB); lives with the star are always kept")
    ap.add_argument("--way-every", type=float, default=120.0, help="seconds between two rounds of learning from the memory, so the next try sees the last ones")
    ap.add_argument("--wm-steps", type=int, default=0, help="steps of the world model's own learning at each round of learning from the memory: both dynamics are fitted again to the trunk's remembered states 3 s on and the pads played between, and replace the ones search imagines with (0: off; the world model then never learns during a frozen read)")
    ap.add_argument("--val-steps", type=int, default=0, help="steps of the value's own learning at each round of learning from the memory: the value head search reads at the end of every imagined future is fitted to the discounted pay that really followed each remembered moment in its own life, as a distribution over its two-hot bins tilted to the upper expectile over alike moments (what the better of them got: bounded by the best return really seen, with no bootstrap to drift), on real states and on the states the world model imagines from them (0: off)")
    ap.add_argument("--read", default="", help="a read of the trunk state taught by the teacher (teach/fit: a file holding w and b, or small heads with the state's scaling) that takes the place of the progress sense wherever the loop uses it: the rise search scores along its imagined futures, the lost-restart, the frontier, the dump's phi and, with --rl-pool, the progress pay (empty: the network's own progress head)")
    ap.add_argument("--goals", type=int, default=1, help="0: bodies that plan take no goal from the frontier and start no practice try, so every plan is a free one: search over the world model scored by the pay, the value and the rise of the progress sense (1: the frontier's goals and practice tries)")
    ap.add_argument("--mem-floor", type=float, default=16.0, help="GB of memory the box must keep available: a run whose replay would leave less does not start, and a run stops itself when half of it is left (11-11: a second learning run beside the first took the box to 8 GB and cut the owner's ssh)")
    ap.add_argument("--plan-share", type=float, default=1.0, help="share of lives played with search; the others play the policy's own samples, so the lives log reads what search adds in real outcomes")
    ap.add_argument("--cons-w", type=float, default=20.0, help="weight of the world model's consistency with the trunk's own next states")
    ap.add_argument("--cf", type=float, default=0.0, help="weight of counterfactual contrast: from the same moment, the future imagined under the executed presses must match the real next frames better than futures imagined under other presses (0: off)")
    ap.add_argument("--cf-neg", type=int, default=4, help="other press sequences per moment in the counterfactual contrast")
    ap.add_argument("--cf-tau", type=float, default=0.05)
    ap.add_argument("--cf-hard", type=float, default=0.0, help="share of the other press sequences that keep the executed stick and press other A/B/Z, so the contrast is won only by modelling what the buttons do")
    ap.add_argument("--ent-floor", type=float, default=0.0, help="the policy's stick choice keeps at least this entropy in nats on its own decisions (0: off)")
    ap.add_argument("--train-only", default="", help="comma-separated parameter-name prefixes the learner updates; the rest stay frozen (empty: all)")
    ap.add_argument("--prog-w", type=float, default=1.0)
    ap.add_argument("--death-cost", type=float, default=1.0, help="a sensed death costs this much (owner D032: a death costs something even before any progress)")
    ap.add_argument("--plan-death-cost", type=float, default=1.0, help="price of an imagined death in search and dreams everywhere: the pay of a real death stays low near the frontier (R385), the actions that lead to one are still avoided")
    ap.add_argument("--coin-pay", type=float, default=0.1)
    ap.add_argument("--star-pay", type=float, default=50.0)
    ap.add_argument("--front-from", default="", help="frontier.npz of an earlier run: its remembered spots continue here")
    ap.add_argument("--min-life", type=float, default=20.0)
    ap.add_argument("--tail", type=int, default=3, help="chunks of 0.3 s a practice move holds the stick still after its last press, to see what it did")
    ap.add_argument("--q-mix", type=float, default=0.5, help="share of the advice prior (Terra's distilled proposals) when practice picks a move; the rest follows the act values learned from each attempt's real return")
    ap.add_argument("--q-temp", type=float, default=0.2, help="temperature of the act values (symlog return units) when practice picks a move")
    ap.add_argument("--front-fine", type=float, default=0.0, help="frontier spots in this top share of the frontier's own progress are kept 1-s apart instead of 5-s, and arriving at one needs a 1-s frame match (0: off)")
    ap.add_argument("--q-go", type=float, default=0.0, help="a body starts a try wherever its own act values give some move an advantage above this (0: off)")
    ap.add_argument("--pw", type=float, default=1.0, help="weight of the imagined rise of the progress sense in the planner's score")
    ap.add_argument("--opt", type=float, default=-1.0, help="how the planner reads its two imaginations: -1 the worse (pessimism, the old rule), 0 their mean, 1 the better (optimism about what it has not tried)")
    ap.add_argument("--pay-need", type=int, default=20, help="lives before own pay starts: each new step of a life's progress pays the share of recent lives that never reached it")
    ap.add_argument("--pay-from", default="", help="a lives.jsonl whose peaks seed the frontier level")
    ap.add_argument("--win-ev", type=float, default=0.7, help="a practice try during which the event sense reached this, not ended by a hit, is played again at once at the same spot with the same timing (win-stay); else the next move is chosen as usual")
    ap.add_argument("--ev-fire", type=float, default=0.95, help="the event head pays when its probability crosses this")
    ap.add_argument("--ev-pay", type=float, default=0.3, help="provisional pay of one event-head firing; Terra's close-up check of the try tops it up to --check-pay or takes it back")
    ap.add_argument("--ev-gap", type=int, default=30, help="ticks between two pays of the event head in one body")
    ap.add_argument("--ev-cap", type=int, default=3, help="event-head pays per life at most")
    ap.add_argument("--adv-min", type=float, default=0.15, help="the advice head proposes a move at a spot without Terra's advice when it gives the move at least this probability")
    ap.add_argument("--wander", type=int, default=0, help="1: a practice try may also hold one full stick direction, drawn at random, for the whole imagined horizon with the buttons left to the policy (a wander try); practice picks it as often as the eight one-press moves together, so the agent's own play at its frontier holds walks as well as presses; 2: its direction is no longer only drawn: each round of learning from the memory fits a value of held sticks to the agent's own held runs (the pay during the run plus the change across it of a value tilted to its best lives, the 0.99 expectile; --val-steps steps each, ten times that for that value's first fit: it says nothing before about ten rounds, R600) and the try takes its direction from that value mixed with the uniform draw as practice mixes its other moves (--q-mix, --q-temp); uniform until the first fit (0: every try is a button schedule; the stick is the policy's or still)")
    ap.add_argument("--practise", type=float, default=30.0, help="seconds of practice after reaching a frontier moment, then the next goal; a moment Terra picked for a step on the way is a waypoint, left on arrival")
    ap.add_argument("--moved", type=float, default=2.0, help="practice at a spot ends once the body's progress sense has risen this far since it arrived there (the milestone moved on)")
    ap.add_argument("--densify", type=int, default=1, help="spread the resumed replay's Terra ratings over the rows between them, as new reviews do")
    ap.add_argument("--return-max", type=float, default=180.0, help="seconds allowed to reach a goal; then a new goal")
    ap.add_argument("--away-max", type=float, default=20.0, help="seconds a body may stay away from the spot it practises at; then a new goal")
    ap.add_argument("--try-q", type=float, default=0.9, help="a body whose own progress sense is at least this quantile of recent lives' peaks is at the frontier and tries Terra's moves there, wherever its goal is")
    ap.add_argument("--try-p", type=float, default=0.7, help="chance per decision that a body at the frontier starts a try")
    ap.add_argument("--check-q", type=float, default=0.5, help="Terra checks a body's presses only while its progress sense, raw or smoothed, is at least this quantile of recent lives' peaks")
    ap.add_argument("--lost-q", type=float, default=0.1, help="a body below this quantile of recent lives' peaks that has not passed its own life's best for --lost-s is lost: the game restarts, costing a death")
    ap.add_argument("--lost-s", type=float, default=90.0)
    ap.add_argument("--far-close", type=float, default=0.3, help="returns travel by their own progress and value (which knows the moat) while the goal head gives the goal less than this chance of being within 3.3 s; a body whose view barely changes for 20 s gives up the goal")
    ap.add_argument("--front-cap", type=int, default=4096)
    ap.add_argument("--places-from", default="", help="Terra's canonical places (places.json) to start the place book with")
    ap.add_argument("--judge-every", type=float, default=240.0)
    ap.add_argument("--judge-review", type=int, default=16)
    ap.add_argument("--judge-frames", type=int, default=64)
    ap.add_argument("--judge-keep", type=float, default=1500.0)
    ap.add_argument("--judge-zoom", type=int, default=3)
    ap.add_argument("--judge-workers", type=int, default=20)
    ap.add_argument("--check-pay", type=float, default=3.0, help="pay of a try that Terra's close-up check finds completed one of its next milestones toward the star")
    ap.add_argument("--check-rate", type=float, default=30.0, help="close-up checks of tries at Terra's frontier spots per live minute at most")
    ap.add_argument("--ask-gate", type=int, default=0, help="1: send a try to Terra only while the agent's own event sense still misses the steps Terra verifies (quiet tries) or its own claims still fail (claimed tries); calls fall as the sense learns")
    ap.add_argument("--ask-min", type=float, default=0.05, help="share of tries still sent to Terra once the agent senses steps itself, to keep measuring")
    ap.add_argument("--screen", type=float, default=0.0, help="a try whose event sense never fired and across which the agent's own progress sense rose less than this is not sent to Terra (0: every try is sent)")
    ap.add_argument("--audit", type=float, default=0.1, help="share of screened tries still sent to Terra, to measure the steps screening misses")
    ap.add_argument("--check-inflight", type=int, default=16)
    ap.add_argument("--check-frames", type=int, default=15, help="frames of a try shown at full resolution, 0.2 s apart, after one frame from before it")
    ap.add_argument("--judge-model", default="gpt-6.1-terra")
    ap.add_argument("--judge-effort", default="high")
    ap.add_argument("--judge-cap", type=float, default=98.0)
    ap.add_argument("--judge-tokens", type=float, default=0.0, help="the teacher's token budget for this run, in millions, input and output together; the teacher is asked nothing once it is spent, and nothing at all at 0")
    ap.add_argument("--judge-new", type=int, default=0, help="1: only lives that claim progress beyond their peers or found new places are sent for review, none at random")
    ap.add_argument("--teach", default="", help="the goal sentences whose lives may be shown to the teacher, joined by | (empty: every life); a star the agent already takes has its own outcomes to learn from")
    ap.add_argument("--goal", default="", help="the goal sentences of this run, joined by |, each the name of a star as the game prints it; body i takes sentence i modulo their number, its policy, progress sense, whole-life forecast and search read it, and a life that takes a star is filed under that sentence (empty: no goal)")
    ap.add_argument("--judge-rubric-dir", default=str(CORE / "terra" / "rubrics"))
    ap.add_argument("--bar-from", default=str(CORE / "terra" / "judge.jsonl"))
    ap.add_argument("--bar-need", type=int, default=24)
    ap.add_argument("--zoom-before", type=float, default=15.0)
    ap.add_argument("--zoom-after", type=float, default=5.0)
    ap.add_argument("--event-pay", type=float, default=0.3, help="pay of a step toward another star (Terra's check or review); the current star's steps pay --check-pay")
    ap.add_argument("--events-max", type=int, default=4)
    ap.add_argument("--archive-stride", type=int, default=1, help="keep the archive's frames only on ticks divisible by this")
    ap.add_argument("--follow", default="", help="training only: a file of the agent's own best lives (frame embeddings and pads in order); each body follows one, matched by what it sees over several frames, and the pad that life pressed there gets --follow-kappa more logit; past the life's end the plain policy explores. The trained agent plays without it")
    ap.add_argument("--follow-kappa", type=float, default=0.0, help="when a body sees what its followed life saw, the pad that life pressed there gets this much more logit (the agent's own episodic memory; 0: off)")
    ap.add_argument("--follow-k", type=int, default=10)
    ap.add_argument("--follow-win", type=int, default=40)
    ap.add_argument("--follow-thr", type=float, default=0.88)
    ap.add_argument("--follow-miss", type=int, default=30)
    ap.add_argument("--follow-n", type=int, default=0)
    ap.add_argument("--follow-max", type=int, default=96)
    ap.add_argument("--follow-mix", type=float, default=0.5, help="share of the choice of which life to follow that is uniform over the kept lives, the rest by the teacher's place")
    ap.add_argument("--curate", type=int, default=0, help="1: this process is the curator of --follow: it takes the lives the play processes offer, has the teacher place each life's furthest point on the way to its own goal, and publishes the best --follow-max lives")
    ap.add_argument("--curate-goal", default="/home/yezus/agent/runs/lab/I1-rl/20261116/teach/goal.json")
    ap.add_argument("--curate-model", default="gpt-6.1-terra")
    ap.add_argument("--curate-tokens", type=float, default=150000)
    ap.add_argument("--curate-batch", type=int, default=7)
    ap.add_argument("--curate-every", type=float, default=120.0)
    ap.add_argument("--curate-min", type=int, default=5)
    ap.add_argument("--curate-runs", default="", help="the play runs whose follow ends the curator counts for its reviews (comma-separated)")
    ap.add_argument("--curate-review", type=float, default=20.0, help="every this many minutes the teacher reviews the furthest points the player keeps reaching without going further, marks dead ends and corrects its own milestones (0: off)")
    ap.add_argument("--curate-weekly", type=float, default=98.0, help="stop teacher calls when the Codex weekly meter reaches this percent")
    ap.add_argument("--curate-step", type=float, default=0.25, help="a life that finished the life it followed and then went where no offered life had been is kept at once, one step above the life it followed; the teacher places it later")
    ap.add_argument("--curate-seen", type=int, default=400000, help="the curator's memory of states already seen in any offered life; a life is new only where it leaves that memory")
    ap.add_argument("--curate-wait", type=float, default=480.0)
    ap.add_argument("--follow-temp", type=float, default=1.0, help="the plain policy's temperature for a body past the end of the life it followed (its own exploration at the frontier)")
    ap.add_argument("--follow-nov", type=float, default=0.88, help="a life's state is new when no entry of any followed life is this similar")
    ap.add_argument("--follow-cand", type=int, default=10, help="a finished life with at least this many new entries is offered to the curator")
    ap.add_argument("--rl-refs", default="", help="the curated file of the agent's best lives (--follow); with --rl-bc the policy learns to press what those lives pressed, weighted by the teacher's place of each life's furthest point")
    ap.add_argument("--rl-bc", type=float, default=0.0)
    ap.add_argument("--rl-bc-tau", type=float, default=1.0)
    ap.add_argument("--rl-pain", type=float, default=0.0, help="pay per wedge of health the agent's own health sense sees lost (a hit costs something, so the policy learns to avoid it)")
    ap.add_argument("--rl-pool", default="", help="a shared folder (on /dev/shm) where every play process writes its tape of trunk states, pads, policy probabilities and pays, and from which it loads the policy rl_learn publishes")
    ap.add_argument("--rl-learn", type=int, default=0, help="1: this process is the learner of the pool: it plays no game and trains the network's policy and value heads by V-trace on every tape in --rl-pool")
    ap.add_argument("--rl-cap", type=int, default=16384, help="tape rows per body")
    ap.add_argument("--rl-w", type=float, default=1.0, help="pay per unit of the taught read by which a life beats its own best so far")
    ap.add_argument("--rl-T", type=int, default=80)
    ap.add_argument("--rl-bs", type=int, default=96)
    ap.add_argument("--rl-lr", type=float, help="policy learning rate (resume the saved rate, initially 5e-5)")
    ap.add_argument("--rl-vlr", type=float, help="value learning rate (resume the saved rate, initially 3e-4)")
    ap.add_argument("--rl-gamma", type=float, default=0.995)
    ap.add_argument("--rl-lam", type=float, default=0.95)
    ap.add_argument("--rl-ent", type=float, default=0.0, help="entropy bonus; 0 by default because a bonus on seven button probabilities pushes every button toward pressed half the time (C-up rose 0.098 to 0.117 offline in 100 updates); the KL to the starting policy keeps it from collapsing")
    ap.add_argument("--rl-kl", type=float, default=0.05, help="weight of the KL from the starting policy to the learning one")
    ap.add_argument("--rl-sil", type=float, default=0.5, help="weight of self-imitation on the vault of the best lives")
    ap.add_argument("--rl-vault", type=int, default=64)
    ap.add_argument("--rl-vault-min", type=float, default=0.5, help="a life enters the vault when the furthest point of the taught read it reached (plus 100 for a star) is above this")
    ap.add_argument("--rl-ratio", type=float, default=4.0, help="transitions trained per transition played")
    ap.add_argument("--rl-lag", type=int, default=400, help="rows a tape row waits before training, so late pays (stars after 300 ticks, deaths after 60+) land first")
    ap.add_argument("--rl-warm", type=int, default=300, help="value-only updates before the policy moves")
    ap.add_argument("--rl-clip", type=float, default=1.0)
    ap.add_argument("--rl-fresh-v", type=int, choices=(0, 1), help="reset the last value layer (default: only for a new RL optimizer)")
    ap.add_argument("--rl-prior", default="", help="the network whose policy the KL holds the learner near (empty: --ckpt); a resumed learner keeps the first start network here")
    ap.add_argument("--rl-vault-from", default="", help="a vault.pt of an earlier learner: its best lives are kept and imitated from the start")
    a = ap.parse_args(argv)
    if not np.isfinite(a.probe_min_read) or (a.intent_trials is not None and not np.isfinite(a.intent_trials)):
        ap.error("control trial thresholds must be finite")
    if a.intent_hold and (not a.intent_hold[0].is_integer() or a.intent_hold[0] < 1 or not np.isfinite(a.intent_hold[1])):
        ap.error("--intent-hold needs a positive integer duration and finite sensitivity")
    if a.probe_stick < 0 or sum((bool(a.probe_stick), a.intent_trials is not None, bool(a.intent_hold))) > 1:
        ap.error("choose one control trial mode with a positive hold duration")
    if (a.probe_stick or a.intent_trials is not None or a.intent_hold) and (not a.frozen or a.plan != "off" or a.rl_pool or a.steer or a.steer_trials or a.follow):
        ap.error("control trials require a fixed policy with --frozen 1 --plan off")
    if a.steer_nominal and (not a.steer or a.steer_trials):
        ap.error("--steer-nominal requires autonomous --steer")
    if (a.retry_probes or a.retry_opportunity) and (not a.frozen or a.plan != "off" or a.rl_pool or a.steer or a.steer_trials or a.probe_stick or a.intent_trials is not None or a.intent_hold or a.follow):
        ap.error("randomized retry collection needs one fixed native policy with --plan off")
    if a.rt and not a.frozen:
        raise SystemExit("real-time play is for frozen reads (H5); training runs lock-step")
    return a


RANK_LIVES = {"type": "object", "properties": {"frames": {"type": "array", "items": {"type": "object", "properties": {"n": {"type": "integer"}, "seen": {"type": "boolean"}, "place": {"type": "string"},
              "mile": {"type": "integer"}}, "required": ["n", "seen", "place", "mile"], "additionalProperties": False}}, "order": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}}},
              "required": ["frames", "order"], "additionalProperties": False}


def strip_sheets(lives, per=4, size=(256, 192)):
    import cv2
    rows = []
    for k, r in enumerate(lives):
        fs = [cv2.resize(cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)[..., ::-1], size, interpolation=cv2.INTER_AREA) for j in r["jpg_strip"]]
        fs[-1] = cv2.copyMakeBorder(fs[-1][4:-4, 4:-4], 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 210, 0))
        line = np.concatenate(sum([[f, np.full((size[1], 8, 3), 255, np.uint8)] for f in fs], [])[:-1], 1)
        bar = np.zeros((28, line.shape[1], 3), np.uint8)
        cv2.putText(bar, f"Life {k + 1}", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append(np.concatenate([bar, line], 0))
    out = []
    for i in range(0, len(rows), per):
        g = rows[i:i + per]
        out.append(np.concatenate(sum([[x, np.full((10, x.shape[1], 3), 255, np.uint8)] for x in g], [])[:-1], 0))
    return out


REVIEW_LIVES = {"type": "object", "properties": {"lives": {"type": "array", "items": {"type": "object", "properties": {"n": {"type": "integer"}, "dead_end": {"type": "boolean"},
                "why": {"type": "string"}, "mile": {"type": "integer"}}, "required": ["n", "dead_end", "why", "mile"], "additionalProperties": False}},
                "milestones": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "looks": {"type": "string"}}, "required": ["name", "looks"],
                "additionalProperties": False}}}, "required": ["lives", "milestones"], "additionalProperties": False}


def review(s2, goal, lives, stats, key):
    from couch.agent import judge
    miles = "\n".join(f"{i}. {m['name']}: {m['looks']}" for i, m in enumerate(goal["milestones"]))
    rows = "\n".join(f"Life {k + 1}: the player has reached this furthest point {st[0]} times and gone further from it {st[1]} times." for k, st in enumerate(stats))
    text = (f"The game is Super Mario 64. The player's goal is the star \"{goal['star']}\". Your milestones on the way, in order, from the start of a life:\n{miles}\n"
            "The player keeps repeating the lives shown in the images, one life per row: three frames in time order, about 15 and 5 seconds before its furthest point and the "
            "furthest point itself (rightmost, framed in yellow). What the player's own play says about each:\n" + rows + "\nA furthest point the player reaches again and "
            "again without ever going further may be a dead end, a closed way, or a place where the next step is hard. Look carefully at each life: for each say whether its "
            "furthest point is a dead end or off the way to the goal (dead_end), why in one sentence (why), and the last milestone reached there (mile). Then, using what these "
            "lives show about the course, write your milestones again from the start of a life to holding the star, each with a short name and what the screen looks like there, "
            "correcting any that the player's play shows to be wrong or misplaced. Answer with JSON {\"lives\": [{\"n\": ..., \"dead_end\": ..., \"why\": ..., \"mile\": ...}, "
            "...], \"milestones\": [{\"name\": ..., \"looks\": ...}, ...]}.")
    return s2.ask(text, strip_sheets(lives), schema=REVIEW_LIVES, key=key, scale=1, timeout=900).result(), text


def curate(a):
    from couch.agent import judge
    from couch.agent.s2 import S2
    run, refs_f = Path(a.run), Path(a.follow)
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    cdir = refs_f.parent / "cand"
    cdir.mkdir(parents=True, exist_ok=True)
    goal = json.load(open(a.curate_goal))["answer"]

    def text_of(goal):
        miles = "\n".join(f"{i}. {m['name']}: {m['looks']}" for i, m in enumerate(goal["milestones"]))
        return (f"The game is Super Mario 64. The player's goal is the star \"{goal['star']}\". The milestones on the way, in order, from the start of a life:\n{miles}\n"
                "The images show lives of the player's own play, one life per row, numbered Life 1, Life 2 and so on. Each row shows three frames of that life in time order: about 15 "
            "seconds before its furthest point, about 5 seconds before it, and the furthest point itself (the rightmost frame, framed in yellow). Use all three frames to tell where "
            "Mario is and where he has been going: whether he is climbing, on level ground or going down, and what is around him. For every life say whether Mario is visible enough "
            "in the rightmost frame to judge where he is (seen), where he is at the furthest point in two to four words (place), and the number of the last milestone he has reached "
            "there (mile, -1 if none yet). Then put all the lives in order from least to most progress toward that star at their furthest point: order is a list of groups from least "
            "to most progress, each group the life numbers that are at about the same point of progress; every life appears in exactly one group. Judge where Mario is in the game and "
            "what he has done, not the camera angle, his health or his lives; a place off the way, such as a pit or a side area, is no further along than the part of the way it opens "
            "off, and a life that is back in the castle has made no progress in the course. Answer with JSON {\"frames\": [{\"n\": <life number>, \"seen\": ..., \"place\": ..., "
            "\"mile\": ...}, ...], \"order\": [[...], [...], ...]}.")
    text = text_of(goal)
    from couch.agent.one import shortcut

    def cut(r):
        if r.get("short") or len(r["e"]) < 8:
            return r
        k = shortcut(r["e"])
        for key in ("e", "pad", "h", "ef", "ticks"):
            if key in r:
                r[key] = r[key][torch.as_tensor(k)] if torch.is_tensor(r[key]) else np.asarray(r[key])[k]
        r["short"] = True
        return r
    refs = [cut(r) for r in torch.load(refs_f, map_location="cpu", weights_only=False)["refs"]]
    for r in refs:
        if "mile" in r and abs(r["score"] - r["mile"]) > 1.0:
            r["score"] = r["mile"] + 0.15
    s2 = S2(model=a.curate_model, effort="high", base=judge.BASE, instructions=judge.DEV, log=run / "s2.jsonl", budget=int(a.curate_tokens), timeout=900, workers=2, max_weekly=a.curate_weekly)
    t_rev = time.time()

    def reviewed():
        nonlocal goal, text
        ends, more = collections.Counter(), collections.Counter()
        for d in (x for x in a.curate_runs.split(",") if x):
            ev = Path(d) / "events.jsonl"
            for line in open(ev) if ev.exists() else ():
                if '"follow_end"' in line:
                    ends[json.loads(line).get("id", "?")] += 1
        for r in refs:
            if r.get("auto"):
                more[str(r.get("parent", ""))] += 1
        good = [r for r in refs if r.get("score", -9) >= max(x.get("score", -9) for x in refs) - 4.0]
        stall = sorted([r for r in good if ends.get(str(r.get("id")), 0) >= 10], key=lambda r: -ends[str(r.get("id"))])[:7]
        rare = sorted([r for r in good if all(r is not x for x in stall)], key=lambda r: (ends.get(str(r.get("id")), 0), -r["score"]))[:5]
        pick = stall + rare
        if len(stall) < 2:
            return None
        ans, _ = review(s2, goal, pick, [(ends.get(str(r.get("id")), 0), more.get(str(r.get("id")), 0)) for r in pick], f"review{calls}")
        if not ans:
            return None
        out = []
        for k, r in enumerate(pick):
            v = next((x for x in ans["lives"] if int(x["n"]) == k + 1), None)
            if v is None:
                continue
            r["mile"], r["score"], r["dead"] = int(v["mile"]), int(v["mile"]) + 0.15 - (3.0 if v["dead_end"] else 0.0), bool(v["dead_end"])
            out.append({"id": r.get("id"), "ends": ends.get(str(r.get("id")), 0), "dead_end": bool(v["dead_end"]), "mile": int(v["mile"]), "why": v["why"]})
        if len(ans.get("milestones", [])) >= 5:
            goal = dict(goal, milestones=ans["milestones"])
            json.dump({"answer": goal}, open(run / f"goal_r{calls}.json", "w"), indent=1)
            text = text_of(goal)
        return out
    names, pend, t_call, calls, t0, seen, cdev, admitted = set(), [], 0.0, 0, time.time(), None, torch.device(a.device), []
    json.dump(vars(a), open(run / "config.json", "w"), indent=1)
    while not (run / "STOP").exists() and not (a.minutes and time.time() - t0 >= a.minutes * 60):
        for f in sorted(cdir.glob("*.pt")):
            if f.name in names:
                continue
            try:
                c = torch.load(f, map_location="cpu", weights_only=False)
            except Exception:
                continue
            names.add(f.name)
            c["file"] = f.name
            pend.append(c)
        if a.curate_review and time.time() - t_rev >= a.curate_review * 60:
            t_rev = time.time()
            out_r = reviewed()
            if out_r is not None:
                refs = sorted(refs, key=lambda r: -r.get("score", -9))[:a.follow_max]
                tmp = refs_f.with_suffix(".tmp")
                torch.save({"refs": [r for r in refs if r.get("score", -9) >= max(x.get("score", -9) for x in refs) - 4.0], "curated": calls}, tmp)
                tmp.replace(refs_f)
                jsonl(run / "curate.jsonl", {"review": out_r, "goal": [m["name"] for m in goal["milestones"]], "tokens": s2.tokens})
                print(json.dumps({"review": len(out_r), "dead": sum(x["dead_end"] for x in out_r), "tokens": s2.tokens}), flush=True)
        if seen is None:
            seen = torch.cat([r["e"] for r in refs]).to(cdev, torch.float16)
        fresh_c, pend = [c for c in pend if "nres" not in c], [c for c in pend if "nres" in c]
        for c in sorted(fresh_c, key=lambda c: c.get("born", 0.0)):
            e_ = c["e"].to(cdev, torch.float16)
            mx = torch.cat([(e_ @ seen[k:k + 65536].T).float().max(1).values[None] for k in range(0, len(seen), 65536)]).max(0).values
            nv = (mx < a.follow_nov).cpu()
            c["nres"] = int(nv.sum())
            seen = torch.cat([seen, e_[::3]])[-a.curate_seen:]
            if c["nres"] >= a.follow_cand and bool(nv[-1]) | bool(nv[-a.follow_cand:].any()):
                if c.get("ended", False):
                    c["score"], c["auto"] = float(c.get("from_score", 0.0)) + a.curate_step, True
                    refs.append(cut(c))
                    admitted.append(c["file"])
                else:
                    pend.append(c)
        if admitted:
            refs = sorted(refs, key=lambda r: -r.get("score", -9))[:a.follow_max]
            tmp = refs_f.with_suffix(".tmp")
            torch.save({"refs": [r for r in refs if r.get("score", -9) >= max(x.get("score", -9) for x in refs) - 4.0], "curated": calls}, tmp)
            tmp.replace(refs_f)
            jsonl(run / "curate.jsonl", {"admitted": admitted, "refs": len(refs), "top": [(round(r.get("score", -9), 2), r.get("place", "auto" if r.get("auto") else "")) for r in refs[:8]]})
            print(json.dumps({"admitted": len(admitted), "refs": len(refs)}), flush=True)
            admitted = []
        todo = [r for r in refs if "mile" not in r][:a.curate_batch]
        if not todo and pend:
            pend = sorted(pend, key=lambda c: (-int(c.get("ended", False)), -c["nres"], -float(c.get("from_score", 0.0))))[:300]
            todo, pend = pend[:a.curate_batch], pend[a.curate_batch:]
        if not todo or time.time() - t_call < a.curate_every or s2.spent() or (len(todo) < a.curate_min and time.time() - t_call < a.curate_wait and any("mile" in r for r in refs)):
            if todo and "file" in todo[0]:
                pend = todo + pend
            time.sleep(10)
            continue
        lab = sorted([r for r in refs if "mile" in r], key=lambda r: -r["score"])
        anc = [lab[k] for k in sorted({int(round(q * (len(lab) - 1))) for q in (0.0, 0.15, 0.5)})] if len(lab) >= 3 else []
        items = todo + anc
        imgs = strip_sheets(items)
        t_call = time.time()
        ans = s2.ask(text, imgs, schema=RANK_LIVES, key=f"curate{calls}", scale=1, timeout=900).result()
        calls += 1
        if not ans:
            jsonl(run / "curate.jsonl", {"call": calls, "failed": True, "tokens": s2.tokens})
            pend = [r for r in todo if "file" in r] + pend
            continue
        by = {int(e["n"]): e for e in ans["frames"]}
        G = max(len(ans["order"]) - 1, 1)
        grp = {int(n): k for k, g_ in enumerate(ans["order"]) for n in g_}
        out, aid, rid = [], {id(x) for x in anc}, {id(x) for x in refs}
        for j, r in enumerate(items):
            e_ = by.get(j + 1, {})
            mile = int(e_.get("mile", -1)) if e_.get("seen", False) else -1
            sc_ = mile + 0.3 * max(grp.get(j + 1, 0), 0) / G
            if id(r) in aid:
                r["score"], r["mile"] = 0.5 * r["score"] + 0.5 * sc_, mile
                continue
            r["mile"], r["place"], r["score"] = mile, str(e_.get("place", "")), sc_
            out.append({"file": r.get("file", "init"), "mile": mile, "place": r["place"], "score": round(r["score"], 3), "n_novel": int(r.get("nres", r.get("n_novel", 0))), "ended": bool(r.get("ended", False))})
            if "file" in r and id(r) not in rid:
                refs.append(cut(r))
        refs = sorted(refs, key=lambda r: -r.get("score", -9))[:a.follow_max]
        tmp = refs_f.with_suffix(".tmp")
        torch.save({"refs": [r for r in refs if r.get("score", -9) >= max(x.get("score", -9) for x in refs) - 4.0], "curated": calls}, tmp)
        tmp.replace(refs_f)
        jsonl(run / "curate.jsonl", {"call": calls, "tokens": s2.tokens, "labelled": out, "anchors": [round(r["score"], 3) for r in anc], "refs": len(refs),
                                    "top": [(round(r.get("score", -9), 2), r.get("place", "")) for r in refs[:8]], "pending": len(pend)})
        print(json.dumps({"call": calls, "tokens": s2.tokens, "refs": len(refs), "top": [round(r.get("score", -9), 2) for r in refs[:8]]}), flush=True)
    s2.close()


def fit_control_command(cmd, argv):
    import hashlib
    import io
    import tempfile

    from couch.agent.steer import fit_native_intent

    token_goal = cmd == "fit-token-goal"
    opportunity = cmd == "fit-opportunity"
    retry_fit = opportunity or cmd == "fit-retry"
    keys = {"fit-screen": ("hidden_states", "start", "end", "pads"),
            "fit-verbs": ("h", "ordinary_pad", "assigned_control", "observed", "body", "randomized", "names", "goal_words"),
            "fit-retry": ("h", "original_pad", "detour_pad", "before", "after", "body", "randomized"),
            "fit-opportunity": ("h", "original_pad", "pre_response", "arm", "outcome", "body", "start", "stream", "randomized"),
            "fit-intent": ("hidden_states", "button_histories", "chosen_directions", "support_gate", "stick_outcomes"),
            "fit-transition": ("hidden_states", "observed_goal", "names", "goal_words", "start_gid", "end_gid",
                               "previous_pad", "drawn_pad", "body", "stick_vectors"),
            "fit-token-goal": ("start_tokens", "goal_tokens", "assigned_sticks", "stick_vectors")}[cmd]
    ap = argparse.ArgumentParser(prog=f"one.py {cmd}", description="Fit One's native control from recorded own play.")
    ap.add_argument("--ckpt", type=Path, required=True, help="native One checkpoint to resume")
    if retry_fit:
        ap.add_argument("--batch", nargs="+", type=Path, required=True, help="native retry receipt directories to combine")
        if not opportunity:
            ap.add_argument("--pool-actuators", action="store_true", help="learn the shared recovery effect of varying each type of controller input")
            ap.add_argument("--shuffle-seed", type=int, help="shuffle actuator family assignments within player for a matched control")
    else:
        ap.add_argument("--batch", type=Path, required=True,
                        help=("complete replay batch to refit from: " if token_goal else "NPZ containing ") + ", ".join(keys))
    ap.add_argument("--sha256", help="verify the batch against an expected SHA-256 digest")
    ap.add_argument("--out", type=Path, required=True, help="new native checkpoint path")
    if cmd == "fit-intent":
        ap.add_argument("--scale", type=float, help="reuse the gain of a matched fit; default calibrates it from support")
    if token_goal:
        ap.add_argument("--horizon-ticks", type=int, help="elapsed game decisions from the starting screen to its target")
    if cmd in ("fit-transition", "fit-verbs"):
        ap.add_argument("--shuffle-seed", type=int, help="shuffle observed outcomes within player")
    args = ap.parse_args(argv)
    if token_goal and args.horizon_ticks is not None and (args.horizon_ticks < CHUNK or args.horizon_ticks % CHUNK):
        ap.error("the goal horizon must be a positive whole number of controller chunks")
    if os.path.lexists(args.out):
        ap.error(f"output already exists: {args.out}")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net = Net(**checkpoint["cfg"]).eval()
    missing, bad = fit_state(net, checkpoint["net"])
    if bad:
        ap.error(f"checkpoint is missing native weights: {bad}")
    if checkpoint.get("opt") is not None and set(missing).intersection(dict(net.named_parameters())):
        ap.error("checkpoint optimizer cannot be resumed with missing trainable parameters")
    result = {}
    if retry_fit:
        from couch.agent.retry import load_trials
        source_key = "opportunity_sources" if opportunity else "retry_sources"
        old = checkpoint.get(source_key, [])
        sources = list(dict.fromkeys([*old, *(str(path.resolve()) for path in args.batch)]))
        rows, digest, result["receipts"] = load_trials([Path(p) for p in sources], net,
                                                    checkpoint.get("token_goal", {}).get("horizon_ticks", 0), opportunity=opportunity)
        checkpoint[source_key] = sources
    else:
        payload = args.batch.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        with np.load(io.BytesIO(payload), allow_pickle=False) as batch:
            missing = set(keys).difference(batch.files)
            if missing:
                ap.error(f"fit batch is missing {sorted(missing)}")
            rows = {key: batch[key] for key in keys}
            previous = batch["previous_delta"] if "previous_delta" in batch else None
        del payload
    if args.sha256 is not None and digest != args.sha256.lower():
        ap.error("fit batch SHA-256 does not match the expected digest")
    if retry_fit:
        if opportunity:
            from couch.agent.control_retry import fit_opportunity
            weights, result["fit"] = fit_opportunity(**rows)
        else:
            from couch.agent.control_retry import fit_retry
            if args.shuffle_seed is not None and not args.pool_actuators:
                ap.error("retry family shuffling requires --pool-actuators")
            weights, result["fit"] = fit_retry(**rows, pool_actuators=args.pool_actuators, shuffle_seed=args.shuffle_seed)
        net.retry.install(weights)
        if weights:
            with args.ckpt.open("rb") as parent:
                checkpoint["retry_fit"] = {"parent_sha256": hashlib.file_digest(parent, "sha256").hexdigest(),
                                           "batch_sha256": digest, "fit": result["fit"]}
        result["checkpoint_armed"] = bool(net.retry.armed)
    elif cmd == "fit-verbs":
        from couch.agent.control_verb import fit_verbs
        if not net.steer_grid_count.item() or checkpoint.get("token_goal", {}).get("horizon_ticks", 0) < 2:
            ap.error("verb trials require a native calibrated action read and horizon")
        names = rows["names"].tolist()
        if (not isinstance(names, list) or not all(isinstance(s, str) and s.strip() for s in names)
                or len(set(names)) != len(names) or rows["observed"].shape[1:] != (len(names),)):
            ap.error("provide one distinct request per observed outcome")
        words = torch.as_tensor(rows["goal_words"])
        if words.shape != (len(names), net.words.shape[1]) or not words.isfinite().all():
            ap.error("goal embeddings must match the native vocabulary")
        known, goal_ids = tell(net, checkpoint.get("goals", []), names, "",
                               words=lambda new, _: words[[names.index(s) for s in new]])
        basis, read = fit_verbs(*(rows[k] for k in keys[:6]), shuffle_seed=args.shuffle_seed)
        net.verbs.install(torch.as_tensor(goal_ids), basis, read)
        checkpoint["goals"] = known
        checkpoint["verb_fit"] = dict(batch_sha256=digest, shuffle_seed=args.shuffle_seed)
        result.update(goal_ids=goal_ids.tolist(), randomized=int(rows["randomized"].sum()))
    elif cmd == "fit-transition":
        from couch.agent.goal_transition import fit_observations
        checkpoint["goals"] = fit_observations(net, checkpoint.get("goals", []), rows, args.shuffle_seed)
        result.update(edges=len(net.steer_task_edges), decisions=len(rows["drawn_pad"]))
    elif token_goal:
        from couch.agent.steer_goal import fit_token_goal
        fit_token_goal(net, **rows)
        checkpoint["token_goal"] = {"horizon_ticks": args.horizon_ticks or 0, "batch_sha256": digest}
    elif cmd == "fit-screen":
        from couch.agent.steer_goal import fit_screen_effect, screen_basis
        key = screen_basis(net)
        saved = checkpoint.get("screen_fit", {"basis": key, "batches": [], "moments": None})
        if saved["basis"] != key:
            ap.error("the screen or world model changed since calibration; refit on re-encoded play")
        if digest not in saved["batches"]:
            fitted, moments = fit_screen_effect(net, rows["hidden_states"], rows["start"], rows["end"], rows["pads"], saved["moments"])
            net.load_state_dict(fitted, strict=False)
            saved = {**saved, "batches": [*saved["batches"], digest], "moments": moments}
        checkpoint["screen_fit"] = saved
        result["total_transitions"] = saved["moments"]["n"]
    else:
        result["scale"] = fit_native_intent(net, **rows, scale=args.scale, previous_delta=previous)
    rl_opt = checkpoint.get("rl_opt")
    if rl_opt is not None and cmd == "fit-intent":
        for group in rl_opt["param_groups"]:
            for name, idx in zip(group["param_names"], group["params"], strict=True):
                if name in ("pi.2.weight", "pi.2.bias"):
                    changed = checkpoint["net"][name] != net.get_parameter(name).detach()
                    for key, moment in rl_opt["state"].get(idx, {}).items():
                        if key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                            moment.masked_fill_(changed, 0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent) as staging:
        torch.save(dict(checkpoint, net=net.state_dict()), staging)
        staging.flush()
        try:
            os.link(staging.name, args.out)
        except FileExistsError:
            ap.error(f"output already exists: {args.out}")
    print(json.dumps({"checkpoint": str(args.out), "rows": len(rows[keys[0]]), **result,
                      "batch_sha256": digest}))


def main():
    if sys.argv[1:2] in (["fit-intent"], ["fit-screen"], ["fit-token-goal"], ["fit-transition"], ["fit-retry"], ["fit-opportunity"], ["fit-verbs"]):
        return fit_control_command(sys.argv[1], sys.argv[2:])
    a = play_args(sys.argv[1:])
    curate(a) if a.curate else rl_learn(a) if a.rl_learn else play(a)


if __name__ == "__main__":
    main()
