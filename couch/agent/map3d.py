import hashlib
import heapq
import json
import math
import threading
from collections import defaultdict, deque, namedtuple
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

HARM = ("hit", "death", "fall", "drown")
OUTCOMES = HARM + ("success", "attempt", "arrival")
AUTHORS = ("thinker", "judge")
Seg = namedtuple("Seg", "s rev light mats")


def _merge_key(e):
    return f"merge:{e['tick']}:{'+'.join(sorted(e['components']))}"


SPEC = {
    "keyframe": (("kid", "instance", "body", "tick", "submap", "T", "unc", "version", "digest"), lambda e: f"{e['kid']}#v{e['version']}", ("kid", "submap", "body")),
    "cut": (("body", "tick", "submap"), lambda e: f"cut:{e['submap']}", ("body", "submap")),
    "pose_update": (("kid", "version", "T", "unc", "tick"), lambda e: f"pose:{e['kid']}#v{e['version']}", ("kid",)),
    "constraint_add": (("id", "submap_a", "submap_b", "S_ab", "unc", "evidence", "tick"), lambda e: f"add:{e['id']}", ("id", "submap_a", "submap_b")),
    "constraint_retract": (("id", "reason", "tick"), lambda e: f"retract:{e['id']}", ("id",)),
    "merge": (("components", "tick"), _merge_key, ("components",)),
    "split": (("component", "reason", "tick"), lambda e: f"split:{e['tick']}:{e['component']}", ("component",)),
    "relocalised": (("body", "tick", "submap", "T", "hypotheses"), lambda e: f"reloc:{e['body']}:{e['tick']}", ("body", "submap")),
    "place": (("pid", "name", "author", "confidence", "anchor", "extent", "tick"), lambda e: f"place:{e['pid']}", ("pid",)),
    "note": (("id", "anchor", "text", "author", "tick"), lambda e: f"note:{e['id']}", ("id",)),
    "outcome": (("id", "outcome", "anchor", "tick", "chunk", "exposure", "censored"), lambda e: f"outcome:{e['id']}", ("id",)),
    "traversal": (("id", "start", "end", "ok", "tick", "tick_end"), lambda e: f"traversal:{e['id']}", ("id",)),
    "goal": (("id", "anchor", "author", "tick"), lambda e: f"goal:{e['id']}", ("id",)),
}


def nid(*parts):
    return "/".join(str(p) for p in parts)


def arm_of(i):
    p = str(i).split("/")
    return p[1] if len(p) > 1 else None


def jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (tuple, set)):
        return list(x)
    raise TypeError(type(x))


def canon(e):
    return json.loads(json.dumps(e, sort_keys=True, default=jsonable))


def h4(x):
    return np.asarray(x, np.float64).reshape(4, 4)


def inv(S):
    return np.linalg.inv(S)


def scale(S):
    return float(abs(np.linalg.det(S[:3, :3])) ** (1 / 3))


def apply(S, p):
    return np.asarray(p, np.float64) @ S[:3, :3].T + S[:3, 3]


def unit(x):
    x = np.asarray(x, np.float64)
    return x / max(float(np.linalg.norm(x)), 1e-12)


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class Pick(ValueError):
    def __init__(self, reason, surfaces=()):
        super().__init__(reason)
        self.reason, self.surfaces = reason, list(surfaces)


@dataclass
class Keyframe:
    kid: str
    instance: str
    body: str
    tick: int
    submap: str
    T: np.ndarray
    points: np.ndarray
    conf: np.ndarray
    mask_static: np.ndarray
    unc: float = 0.0
    version: int = 0
    times: dict = field(default_factory=dict)
    frame_ref: str = ""
    K: object = None
    resize: object = None
    model_version: str = ""
    validity: float = 1.0
    desc: object = None
    grid: object = None
    rgb: object = None
    fg_depth: object = None
    fg_mask: object = None


@dataclass
class Track:
    eid: str
    instance: str
    episode: str
    cls: str
    hist: deque
    extent: list
    desc: object
    seen: int
    occluded: object = None
    innov: list = field(default_factory=lambda: [0, 0.0])


def normals(P):
    dx, dy = np.full_like(P, np.nan), np.full_like(P, np.nan)
    dx[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dy[1:-1] = P[2:] - P[:-2]
    with np.errstate(invalid="ignore", divide="ignore"):
        n = np.cross(dx, dy)
        n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    return np.where(((n * P).sum(-1) > 0)[..., None], -n, n)


def contributions(kf, stride):
    P = np.asarray(kf.points, np.float32)
    H, W = P.shape[:2]
    C = np.asarray(kf.conf, np.float32)
    N = normals(P)
    ok = np.asarray(kf.mask_static, bool) & (C > 0) & np.isfinite(P).all(-1) & np.isfinite(N).all(-1)
    gap = np.linalg.norm(P[:, 1:] - P[:, :-1], axis=-1)
    g = gap[ok[:, 1:] & ok[:, :-1] & np.isfinite(gap)]
    yy, xx = np.mgrid[stride // 2:H:stride, stride // 2:W:stride]
    k = ok[yy, xx]
    y, x = yy[k], xx[k]
    o = {"p": P[y, x], "c": C[y, x], "n": N[y, x].astype(np.float32), "px": np.stack([x, y], 1).astype(np.int16),
         "foot": np.float64(np.median(g) * stride if len(g) else np.nan),
         "rgb": np.asarray(kf.rgb, np.uint8)[y, x] if kf.rgb is not None else np.zeros((len(y), 3), np.uint8),
         "has_rgb": np.bool_(kf.rgb is not None)}
    if kf.desc is not None:
        o["desc"] = unit(np.asarray(kf.desc, np.float32).ravel()).astype(np.float32)
    if kf.grid is not None:
        G = np.asarray(kf.grid, np.float32)
        gh, gw = G.shape[:2]
        o["grid"] = G.reshape(gh * gw, -1).astype(np.float16)
        o["cell"] = ((y * gh // H) * gw + x * gw // W).astype(np.int16)
    return o


def upward(Ms, roll):
    X = np.array([unit(M[:3, 0]) for M in Ms])
    b = -np.array([unit(M[:3, 1]) for M in Ms]).mean(0)
    return unit(np.linalg.solve(X.T @ X / len(X) + roll * np.eye(3), b))


OFF, MASK = 1 << 20, (1 << 21) - 1
FIELDS = ("code", "pi", "slot", "c", "q", "nb", "rgb", "hr", "u")
STATS = ("code", "w", "n", "nk", "q", "nrm", "rgb", "wrgb", "unc", "best")


def encode(c):
    if len(c) and np.abs(c).max() >= OFF:
        raise ValueError("scene extent exceeds the voxel code range")
    c = c + OFF
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


def decode(k):
    return np.stack([(k >> 42) - OFF, ((k >> 21) & MASK) - OFF, (k & MASK) - OFF], 1)


def spans(lo, hi):
    n = hi - lo
    if not len(n):
        return np.zeros(0, np.int64)
    return np.repeat(lo - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())


def agreement(points, normals, up, prm):
    sel = [p[n @ up >= prm["flat"]] for p, n in zip(points, normals)]
    rng, d = np.random.default_rng(prm["seed"]), []
    for i, p in enumerate(sel):
        ref = [q for j, q in enumerate(sel) if j != i and len(q)]
        if len(p) and ref:
            x = p[np.sort(rng.choice(len(p), min(prm["probe"], len(p)), replace=False))]
            d.append(torch.cdist(torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.concatenate(ref)),
                                 compute_mode="donot_use_mm_for_euclid_dist").min(1).values.numpy())
    if not d:
        return None, {"voxel_source": "no cross-view pairs among the first keyframes"}
    d = np.concatenate(d)
    return float(np.median(d)), {"voxel_source": "cross-view agreement: median nearest distance between upward observations of different keyframes",
                                 "pairs": int(len(d)), "q25": float(np.quantile(d, 0.25)), "q75": float(np.quantile(d, 0.75))}


def reduce(P, idx, rank, ac):
    code, r = P["code"][idx], rank[P["slot"][idx]]
    o = np.lexsort((P["pi"][idx], r, code))
    idx, r = idx[o], r[o]
    iv, K = np.searchsorted(ac, code[o]), len(ac)
    C, q, nb, rgb, hr, u = (P[f][idx] for f in ("c", "q", "nb", "rgb", "hr", "u"))

    def bc(x):
        return np.bincount(iv, x, K)
    w = bc(C)
    nr = np.stack([bc(C * nb[:, j]) for j in range(3)], 1)
    wr = bc(C * hr)
    m = int(r.max()) + 1 if len(r) else 1
    pairs, pv = np.unique(iv * m + r, return_inverse=True)
    wk = np.bincount(pv.ravel(), C, len(pairs))
    pv, pk = pairs // m, pairs % m
    nk = np.bincount(pv, minlength=K)
    s = np.lexsort((pk, -wk, pv))
    s = s[np.r_[True, pv[s][1:] != pv[s][:-1]]]
    best = np.zeros(K, np.int64)
    best[pv[s]] = pk[s]
    return {"code": ac, "w": w, "n": np.bincount(iv, minlength=K), "nk": nk, "q": np.stack([bc(C * q[:, j]) for j in range(3)], 1) / w[:, None],
            "nrm": nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-12), "wrgb": wr, "unc": bc(C * u) / w / np.sqrt(nk), "best": best,
            "rgb": np.round(np.stack([bc(C * hr * rgb[:, j]) for j in range(3)], 1) / np.maximum(wr, 1e-12)[:, None]).astype(np.uint8)}


def merge(V, ac, new, remap):
    pos = np.searchsorted(V["code"], ac)
    hit = pos < len(V["code"])
    hit[hit] = V["code"][pos[hit]] == ac[hit]
    add = ac[~hit]
    opos = np.arange(len(V["code"])) + np.searchsorted(add, V["code"])
    npos = pos + np.searchsorted(add, ac)
    out = {}
    for f in STATS:
        a = remap[V[f]] if f == "best" else V[f]
        b = np.empty((len(V["code"]) + len(add),) + a.shape[1:], a.dtype)
        b[opos], b[npos] = a, new[f]
        out[f] = b
    return out


class Cells:
    def __init__(self, frame):
        self.frame, self.slot, self.sig, self.kids, self.n, self.P = frame, {}, {}, [], 0, None
        self.scode, self.sref = np.zeros(0, np.int64), np.zeros(0, np.int64)
        z = lambda *s, d=np.float64: np.zeros((0,) + s, d)
        self.V = {"code": z(d=np.int64), "w": z(), "n": z(d=np.int64), "nk": z(d=np.int64), "q": z(3), "nrm": z(3), "rgb": z(3, d=np.uint8),
                  "wrgb": z(), "unc": z(), "best": z(d=np.int64)}

    def add(self, items):
        R, v, old, rows = self.frame["R"], self.frame["v"], list(self.kids), []
        for kid, sig, o, M, u in items:
            s, sk, k = len(self.slot), scale(M), len(o["p"])
            self.slot[kid], self.sig[kid] = s, sig
            q = apply(M, o["p"]) @ R.T
            rows.append({"code": encode(np.floor(q / v).astype(np.int64)), "pi": np.arange(k), "slot": np.full(k, s), "c": o["c"].astype(np.float64), "q": q,
                         "nb": o["n"].astype(np.float64) @ (M[:3, :3] / sk).T @ R.T, "rgb": o["rgb"].astype(np.float64), "hr": np.full(k, float(bool(o["has_rgb"]))),
                         "u": np.full(k, u + (float(o["foot"]) * sk if np.isfinite(o["foot"]) else 0.0))})
        self.kids = sorted(self.slot)
        rank = {k: i for i, k in enumerate(self.kids)}
        self.rank = np.array([rank[k] for k in sorted(self.slot, key=self.slot.get)], np.int64)
        new = {f: np.concatenate([r[f] for r in rows]) for f in FIELDS}
        ids = np.arange(self.n, self.n + len(new["code"]))
        if self.P is None or self.n + len(ids) > len(self.P["code"]):
            cap = max(self.n + len(ids), 2 * (0 if self.P is None else len(self.P["code"])))
            self.P = {f: np.concatenate([self.P[f][:self.n] if self.P else new[f][:0], np.zeros((cap - self.n,) + new[f].shape[1:], new[f].dtype)]) for f in FIELDS}
        for f in FIELDS:
            self.P[f][ids] = new[f]
        self.n += len(ids)
        o = np.argsort(new["code"], kind="stable")
        at = np.searchsorted(self.scode, new["code"][o], "right")
        self.scode, self.sref = np.insert(self.scode, at, new["code"][o]), np.insert(self.sref, at, ids[o])
        ac = np.unique(new["code"])
        idx = self.sref[spans(np.searchsorted(self.scode, ac, "left"), np.searchsorted(self.scode, ac, "right"))]
        self.V = merge(self.V, ac, reduce(self.P, idx, self.rank, ac), np.array([rank[k] for k in old] or [0], np.int64))


def surfaces_of(s):
    vox, prm = s.vox, s.prm
    same = np.all(vox[1:, :2] == vox[:-1, :2], 1)
    dz = np.r_[np.where(same, vox[1:, 2] - vox[:-1, 2], np.iinfo(np.int64).max), np.iinfo(np.int64).max]
    tk = np.flatnonzero((dz > prm["clear"]) & (s.nrm[:, 2] >= prm["flat"]))
    tz, tv = s.q[tk, 2], vox[tk]
    vl, zl, step = tv.tolist(), tz.tolist(), prm["step"]
    cols = defaultdict(list)
    for j, (x, y, _) in enumerate(vl):
        cols[(x, y)].append(j)
    for c in cols.values():
        c.sort(key=lambda j: -zl[j])
    lab, L = [-1] * len(vl), 0
    for a in np.lexsort((tv[:, 1], tv[:, 0], tv[:, 2])).tolist():
        if lab[a] >= 0:
            continue
        lab[a] = L
        seen, dq = {(vl[a][0], vl[a][1])}, deque([a])
        while dq:
            x, y, z = vl[dq.popleft()]
            for cc in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if cc in seen:
                    continue
                for j in cols.get(cc, ()):
                    if lab[j] < 0 and abs(vl[j][2] - z) <= step:
                        lab[j] = L
                        seen.add(cc)
                        dq.append(j)
                        break
        L += 1
    tl = np.array(lab, np.int64)
    cc = ((tv[:, 0] + OFF) << 21) | (tv[:, 1] + OFF)
    o = np.argsort(cc, kind="stable")
    src, dst, r = [], [], prm["reach"]
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            if dx or dy:
                nc = ((tv[:, 0] + dx + OFF) << 21) | (tv[:, 1] + dy + OFF)
                lo, hi = np.searchsorted(cc[o], nc, "left"), np.searchsorted(cc[o], nc, "right")
                src.append(np.repeat(np.arange(len(tk)), hi - lo))
                dst.append(o[spans(lo, hi)])
    src, dst = np.concatenate(src), np.concatenate(dst)
    keep = tl[src] != tl[dst]
    src, dst = src[keep], dst[keep]
    pairs, pi = np.unique(tl[src] * max(L, 1) + tl[dst], return_inverse=True)
    d = tz[dst] - tz[src]
    lo, hi = np.full(len(pairs), np.inf), np.full(len(pairs), -np.inf)
    np.minimum.at(lo, pi, d)
    np.maximum.at(hi, pi, d)
    n = np.bincount(pi, minlength=len(pairs))
    adj = {"a": pairs // max(L, 1), "b": pairs % max(L, 1), "lo": lo, "hi": hi, "n": n}
    return {"tk": tk, "tz": tz, "tl": tl, "cols": dict(cols), "sid": [f"{s.scene}#{l}" for l in range(L)], "adj": adj}


class Summary:
    def __init__(self, scene, key, kids, frame, V, prm):
        self.scene, self.key, self.kids, self.R, self.v, self.prov, self.prm = scene, key, kids, frame["R"], frame["v"], frame["prov"], prm
        self.code, self.w, self.n, self.nk, self.q, self.nrm, self.rgb, self.wrgb, self.unc, self.best = (V[f] for f in STATS)
        self._vox, self._s, self._desc, self._t = None, None, None, None

    @property
    def vox(self):
        if self._vox is None:
            self._vox = decode(self.code)
        return self._vox

    def surf(self):
        if self._s is None:
            self._s = surfaces_of(self)
        return self._s

    @property
    def tk(self):
        return self.surf()["tk"]

    @property
    def tz(self):
        return self.surf()["tz"]

    @property
    def tl(self):
        return self.surf()["tl"]

    @property
    def cols(self):
        return self.surf()["cols"]

    @property
    def sid(self):
        return self.surf()["sid"]

    @property
    def adj(self):
        return self.surf()["adj"]

    def digest(self):
        return digest([self.R, np.float64(self.v), self.code, self.w, self.n, self.nk, self.q, self.nrm, self.rgb, self.unc, self.best, self.tk, self.tl, self.tz,
                       np.array(self.kids, dtype=str), np.array(self.sid, dtype=str)])

    def has(self, cells):
        ok = (np.abs(cells) < OFF).all(1)
        k = encode(cells[ok])
        p = np.minimum(np.searchsorted(self.code, k), max(len(self.code) - 1, 0))
        out = np.zeros(len(cells), bool)
        out[ok] = self.code[p] == k
        return out

    def table(self):
        if self._t is None:
            o = np.argsort(self.tl, kind="stable")
            t, st = self.tk[o], np.r_[0, np.flatnonzero(np.diff(self.tl[o])) + 1] if len(o) else np.zeros(0, np.int64)
            n = np.diff(np.r_[st, len(o)])
            red = lambda f, a: f.reduceat(a, st) if len(st) else a[:0]
            nr, v = red(np.add, self.nrm[t]), self.vox[t]
            nr = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-12)
            el, un = red(np.add, self.tz[o]) / np.maximum(n, 1), red(np.add, self.unc[t]) / np.maximum(n, 1)
            lo, hi = red(np.minimum, v), red(np.maximum, v)
            self._t = {sid: {"id": sid, "cells": int(n[l]), "elev": float(el[l]), "normal": nr[l].tolist(), "box": [int(lo[l, 0]), int(lo[l, 1]), int(hi[l, 0]), int(hi[l, 1])],
                             "unc": float(un[l])} for l, sid in enumerate(self.sid)}
        return self._t

    def surfaces(self):
        return list(self.table().values())

    def out(self, sid):
        A, l = self.adj, int(sid.rsplit("#", 1)[1])
        i, j = np.searchsorted(A["a"], l, "left"), np.searchsorted(A["a"], l, "right")
        return [(self.sid[b], {"dz": [lo, hi], "contacts": n}) for b, lo, hi, n in zip(*(A[f][i:j].tolist() for f in ("b", "lo", "hi", "n")))]


def constant_velocity(view, dt):
    return np.asarray(view["xyz"]) + np.asarray(view["vel"]) * dt, math.hypot(view["unc"], view["sv"] * dt)


def ramp(t, lo, hi):
    t = np.clip((t - lo) / max(hi - lo, 1e-12), 0, 1)
    k = np.array([[48, 18, 59], [40, 120, 220], [30, 200, 160], [210, 220, 50], [240, 90, 30]], np.float64)
    i = np.clip((t * (len(k) - 1)).astype(int), 0, len(k) - 2)
    f = (t * (len(k) - 1) - i)[..., None]
    return (k[i] * (1 - f) + k[i + 1] * f).astype(np.uint8)


def layers(snap, x, y):
    L, c = snap["_layers"], ((x + OFF) << 21) | (y + OFF)
    lo, hi = np.searchsorted(L["cc"], c, "left"), np.searchsorted(L["cc"], c, "right")
    return [{"surface": snap["surfaces"][L["tl"][i]], "elev": float(L["elev"][i]), "xyz": L["xyz"][i].tolist(), "kid": L["kids"][L["kid"][i]]} for i in range(lo, hi)]


class Map:
    def __init__(self, arm, voxel=None, first=8, probe=256, stride=4, clear=1, step=1, flat=0.5, up=None, roll=1e-4, reach=1, prior=(1.0, 1.0), k=4,
                 budget=20000, gate=3.0, app=0.5, vel_unc=None, tick_s=None, hist=8, seed=0, live=False, scorer=None, predictor=None, sizer=None):
        self.arm = arm
        self.params = dict(arm=arm, voxel=voxel, first=first, probe=probe, stride=stride, clear=clear, step=step, flat=flat, up=None if up is None else [float(a) for a in up], roll=roll,
                           reach=reach, prior=[float(a) for a in prior], k=k, budget=budget, gate=gate, app=app, vel_unc=vel_unc, tick_s=tick_s,
                           hist=hist, seed=seed, live=live)
        self.scorer, self.predictor, self.sizer = scorer, predictor or constant_velocity, sizer or agreement
        self.log, self.obs, self.rev = {}, {}, 0
        self._g, self._sum, self._cells, self._frames, self.fusions = None, {}, {}, {}, defaultdict(int)
        self._seg, self._lock, self._fuse, self._busy, self.worker = {}, threading.Lock(), threading.RLock(), threading.Lock(), None
        self.tracks, self.episode, self.count, self.now = defaultdict(dict), {}, defaultdict(int), {}
        self.stats = defaultdict(lambda: [0, 0.0])
        self.me, self.trail = {}, defaultdict(list)
        self.snaps = 0
        self.z = np.random.default_rng(seed).standard_normal((512, 3))

    def key(self, e):
        return SPEC[e["kind"]][1](e)

    def add(self, e, obs=None):
        e = canon(e)
        kind = e.get("kind")
        if kind not in SPEC or any(f not in e for f in SPEC[kind][0]):
            raise ValueError(f"bad record {kind}: needs {SPEC.get(kind, ((),))[0]}")
        names = [e[f] for f in SPEC[kind][2]]
        names = [x for n in names for x in (n if isinstance(n, list) else [n])]
        if any(arm_of(x) != self.arm for x in names):
            raise ValueError(f"{names} not in arm {self.arm}")
        if (kind == "outcome" and e["outcome"] not in OUTCOMES) or (kind == "place" and e["author"] not in AUTHORS):
            raise ValueError(f"bad {kind}: outcome in {OUTCOMES}, author in {AUTHORS}")
        if kind == "keyframe" and (obs is None or digest([obs[k] for k in sorted(obs)]) != e["digest"]):
            raise ValueError("keyframe without its observations")
        k = self.key(e)
        with self._lock:
            if k in self.log:
                if self.log[k] != e:
                    raise ValueError(f"{k} is immutable")
                return False
            if obs is not None:
                self.obs[k] = obs
            self.log[k] = e
            self.rev += 1
        return True

    def add_keyframe(self, kf):
        o = contributions(kf, self.params["stride"])
        e = {"kind": "keyframe", "kid": kf.kid, "instance": kf.instance, "body": kf.body, "tick": int(kf.tick), "submap": kf.submap,
             "T": h4(kf.T), "unc": float(kf.unc), "version": int(kf.version), "times": kf.times, "frame_ref": kf.frame_ref,
             "K": None if kf.K is None else np.asarray(kf.K, np.float64), "resize": kf.resize, "model_version": kf.model_version,
             "validity": float(kf.validity), "hw": list(np.shape(kf.conf)), "digest": digest([o[k] for k in sorted(o)])}
        return self.add(e, o)

    def graph(self):
        g = self._g
        if g is not None and g["rev"] == self.rev:
            return g
        with self._lock:
            ev, rev = sorted(self.log.items(), key=lambda x: (x[1]["tick"], x[0])), self.rev
        kf, pose, born, cons, gone, joins, reloc, inst = {}, {}, {}, {}, set(), [], {}, {}

        def seen(s, t):
            born[s] = min(born.get(s, t), t)
        for k, e in ev:
            t = e["kind"]
            if t == "keyframe":
                if e["kid"] not in kf or e["version"] > kf[e["kid"]]["version"]:
                    kf[e["kid"]] = dict(e, key=k)
                seen(e["submap"], e["tick"])
                inst[e["body"]] = e["instance"]
            elif t == "cut":
                seen(e["submap"], e["tick"])
            elif t == "pose_update":
                if e["kid"] not in pose or e["version"] > pose[e["kid"]]["version"]:
                    pose[e["kid"]] = dict(e, key=k)
            elif t == "constraint_add":
                cons[e["id"]] = e
            elif t == "constraint_retract":
                gone.add(e["id"])
            elif t in ("merge", "split"):
                joins.append(e)
            elif t == "relocalised":
                reloc[e["body"]] = e
                seen(e["submap"], e["tick"])
        for c in sorted(cons.values(), key=lambda c: (c["tick"], c["id"])):
            if c["id"] not in gone:
                born.setdefault(c["submap_a"], c["tick"])
                born.setdefault(c["submap_b"], c["tick"])
        live = []
        for e in joins:
            if e["kind"] == "merge":
                live.append(e)
            else:
                grp = groups(born, live)
                g = grp.get(e["component"], e["component"])
                live = [m for m in live if not any(grp.get(s, s) == g for s in m["components"])]
        grp = groups(born, live)
        used = sorted((c for c in cons.values() if c["id"] not in gone and grp.get(c["submap_a"], c["submap_a"]) == grp.get(c["submap_b"], c["submap_b"])), key=lambda c: c["id"])
        par = {s: s for s in born}

        def find(s):
            while par[s] != s:
                par[s] = par[par[s]]
                s = par[s]
            return s
        adj = defaultdict(list)
        for c in used:
            a, b = c["submap_a"], c["submap_b"]
            par[find(a)] = find(b)
            S = h4(c["S_ab"])
            adj[a].append((float(c["unc"]), c["id"], b, S))
            adj[b].append((float(c["unc"]), c["id"], a, inv(S)))
        comp = defaultdict(list)
        for s in sorted(born):
            comp[find(s)].append(s)
        S_of, cu, scene = {}, {}, {}
        for members in comp.values():
            root = min(members, key=lambda s: (born[s], s))
            S_of[root], cu[root], heap = np.eye(4), 0.0, [(0.0, root)]
            while heap:
                d, s = heapq.heappop(heap)
                if d > cu[s]:
                    continue
                for u, _, t, St in sorted(adj[s], key=lambda x: (x[0], x[1], x[2])):
                    if t not in cu or d + u < cu[t]:
                        cu[t], S_of[t] = d + u, S_of[s] @ St
                        heapq.heappush(heap, (d + u, t))
            for s in members:
                scene[s] = root
        g = {"rev": rev, "kf": kf, "pose": pose, "born": born, "cons": cons, "gone": gone, "used": [c["id"] for c in used],
             "merges": [_merge_key(m) for m in live], "S": S_of, "cu": cu, "scene": scene, "reloc": reloc, "inst": inst, "light": {}}
        if self._g is None or self._g["rev"] < rev:
            self._g = g
        return g

    def scenes(self):
        return sorted(set(self.graph()["scene"].values()))

    def cam(self, kid, g=None):
        g = g or self.graph()
        e, p = g["kf"][kid], g["pose"].get(kid)
        T, u = (h4(p["T"]), float(p["unc"])) if p else (h4(e["T"]), float(e["unc"]))
        s = e["submap"]
        S = g["S"][s]
        return S @ T, scale(S) * u + g["cu"][s], g["scene"][s]

    def frame(self, scene, kids, mats, g):
        prm = self.params
        first = sorted(kids, key=lambda k: (g["kf"][k]["tick"], k))[:prm["first"]]
        key = tuple((k, g["kf"][k]["key"], mats[k][0].tobytes()) for k in first)
        hit = self._frames.get(scene)
        if hit is not None and hit["key"] == key:
            return hit
        Ms, obs = [mats[k][0] for k in first], [self.obs[g["kf"][k]["key"]] for k in first]
        up = unit(prm["up"]) if prm["up"] is not None else upward(Ms, prm["roll"])
        e1 = unit(Ms[0][:3, 0] - up * (Ms[0][:3, 0] @ up))
        if prm["voxel"] is not None:
            v, pv = float(prm["voxel"]), {"voxel_source": "param"}
        else:
            v, pv = self.sizer([apply(M, o["p"]) for M, o in zip(Ms, obs)], [o["n"].astype(np.float64) @ (M[:3, :3] / scale(M)).T for M, o in zip(Ms, obs)], up, prm)
            if v is None:
                v = float(np.median([float(o["foot"]) * scale(M) for M, o in zip(Ms, obs) if np.isfinite(o["foot"])]))
                pv = dict(pv, voxel_source=f"single-view sample footprint ({pv['voxel_source']})")
        prov = dict(pv, voxel=v, first=first, up=up.tolist(), up_source="param" if prm["up"] is not None else "roll-free camera x-axes, ridge toward camera up")
        self._frames[scene] = {"key": key, "R": np.stack([e1, np.cross(up, e1), up]), "v": v, "prov": prov}
        return self._frames[scene]

    def fused(self, scene, g):
        return sorted(k for k, e in g["kf"].items() if g["scene"][e["submap"]] == scene and e.get("validity", 1) and len(self.obs[e["key"]]["p"]))

    def summary(self, scene, g=None):
        with self._fuse:
            g = g or self.graph()
            kids = self.fused(scene, g)
            if not kids:
                raise ValueError(f"scene {scene} has no fused observations")
            mats = {k: self.cam(k, g) for k in kids}
            sig = {k: (g["kf"][k]["key"], mats[k][0].tobytes() + np.float64(mats[k][1]).tobytes()) for k in kids}
            key = tuple(sig[k] for k in kids)
            hit = self._sum.get(scene)
            if hit is not None and hit.key == key:
                return hit
            fr = self.frame(scene, kids, mats, g)
            c = self._cells.get(scene)
            if c is None or c.frame is not fr or any(sig.get(k) != v for k, v in c.sig.items()):
                c = self._cells[scene] = Cells(fr)
                self.fusions["full"] += 1
            else:
                self.fusions["incremental"] += 1
            c.add([(k, sig[k], self.obs[g["kf"][k]["key"]], mats[k][0], mats[k][1]) for k in kids if k not in c.sig])
            self._sum[scene] = Summary(scene, key, list(c.kids), fr, c.V, self.params)
            return self._sum[scene]

    def light(self, scene, g):
        if scene not in g["light"]:
            g["light"][scene] = {k: (g["kf"][k]["key"], (g["pose"].get(k) or {}).get("key"), g["S"][g["kf"][k]["submap"]].tobytes(), g["cu"][g["kf"][k]["submap"]])
                                 for k in self.fused(scene, g)}
        return g["light"][scene]

    def behind(self, scene, rev, light):
        g = self.graph()
        now = self.light(scene, g)
        n = sum(now.get(k) != v for k, v in light.items()) + sum(k not in light for k in now)
        return {"revision": rev, "stale": n > 0, "keyframes_behind": n, "revisions_behind": g["rev"] - rev}

    def segment(self, scene):
        with self._fuse:
            g = self.graph()
            s = self.summary(scene, g)
            sg = Seg(s, g["rev"], self.light(scene, g), {k: self.cam(k, g)[0] for k in s.kids})
        s.surf(), s.table()
        self._seg[scene] = sg
        return sg

    def refresh(self, scenes=None, wait=False):
        if not self._busy.acquire(blocking=wait):
            return None

        def run():
            try:
                for sc in scenes or self.scenes():
                    try:
                        self.segment(sc)
                    except ValueError:
                        pass
            finally:
                self._busy.release()
        if wait:
            run()
            return True
        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()
        return self.worker

    def seg(self, scene):
        sg = self._seg.get(scene)
        stale = sg is not None and self.behind(scene, sg.rev, sg.light)["stale"]
        if sg is None or (stale and not self.params["live"]):
            self.refresh([scene], wait=True)
            sg = self._seg.get(scene)
            if sg is None:
                raise ValueError(f"scene {scene} has no fused observations")
        elif stale:
            self.refresh([scene])
        return sg

    def status(self, scene, sg):
        return self.behind(scene, sg.rev, sg.light)

    def voxel_desc(self, scene):
        sg = self.seg(scene)
        s = sg.s
        if s._desc is None:
            g, acc = self.graph(), None
            for k in s.kids:
                o = self.obs[g["kf"][k]["key"]]
                if "grid" in o:
                    D = o["grid"].astype(np.float64)[o["cell"]] * o["c"][:, None]
                    acc = np.zeros((len(s.vox), D.shape[1])) if acc is None else acc
                    np.add.at(acc, np.searchsorted(s.code, encode(np.floor(apply(sg.mats[k], o["p"]) @ s.R.T / s.v).astype(np.int64))), D)
            s._desc = None if acc is None else (acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        return s._desc

    def surface_at(self, scene, xyz, sg=None):
        try:
            s = (sg or self.seg(scene)).s
        except ValueError:
            return None
        q = s.R @ np.asarray(xyz, np.float64)
        cx, cy = int(np.floor(q[0] / s.v)), int(np.floor(q[1] / s.v))
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            js = [j for j in s.cols.get((cx + dx, cy + dy), ()) if s.tz[j] <= q[2] + s.v * self.params["step"]]
            if js:
                return s.sid[s.tl[js[0]]]
        return None

    def resolve(self, a, surface=True):
        g = self.graph()
        if a is None or a.get("kid") not in g["kf"]:
            return None
        M, u, sc = self.cam(a["kid"], g)
        xyz = apply(M, a["offset"])
        r = {"scene": sc, "xyz": xyz.tolist(), "unc": u + scale(M) * float(a.get("unc", 0.0)), "scale": scale(M), "surface": None, "revision": g["rev"]}
        if surface:
            try:
                sg = self.seg(sc)
                r["surface"], r["segmentation"] = self.surface_at(sc, xyz, sg), self.status(sc, sg)
            except ValueError:
                pass
        return r

    def anchor(self, scene, xyz, kid=None):
        if kid is None:
            s = self.seg(scene).s
            q = s.R @ np.asarray(xyz, np.float64)
            kid = s.kids[s.best[int(np.argmin(np.linalg.norm(s.q - q, axis=1)))]]
        return {"kid": kid, "offset": apply(inv(self.cam(kid)[0]), xyz).tolist()}

    def labels(self, kind):
        out = []
        for k, e in sorted(((k, e) for k, e in self.log.items() if e["kind"] == kind), key=lambda x: (x[1]["tick"], x[0])):
            r = self.resolve(e["anchor"] if "anchor" in e else e["start"])
            d = dict(e, scene=None) if r is None else dict(e, scene=r["scene"], xyz=r["xyz"], unc=r["unc"], surface_now=r["surface"])
            if kind == "place" and r is not None:
                d["extent_scene"] = (np.asarray(e["extent"], np.float64) * r["scale"]).tolist()
            out.append(d)
        return out

    def places(self):
        return self.labels("place")

    def notes(self):
        return self.labels("note")

    def outcomes(self):
        return self.labels("outcome")

    def goals(self):
        return self.labels("goal")

    def observe_self(self, body, instance, tick, anchor, unc=0.0, status="measurement", t=None, extent=None):
        self.me[body] = canon({"body": body, "instance": instance, "tick": int(tick), "t": t, "anchor": dict(anchor, unc=unc), "status": status, "extent": extent})
        self.trail[body].append([int(tick), self.me[body]["anchor"]])

    def where(self, body):
        g = self.graph()
        c = []
        if body in self.me:
            c.append((self.me[body]["tick"], 2, self.me[body]))
        ks = [e for e in g["kf"].values() if e["body"] == body]
        if ks:
            e = max(ks, key=lambda e: (e["tick"], e["kid"]))
            c.append((e["tick"], 0, {"tick": e["tick"], "anchor": {"kid": e["kid"], "offset": [0.0, 0.0, 0.0]}, "status": "camera"}))
        if body in g["reloc"]:
            e = g["reloc"][body]
            c.append((e["tick"], 1, {"tick": e["tick"], "submap": e["submap"], "T": e["T"], "status": "relocalised", "hypotheses": e["hypotheses"], "unc": e.get("unc", 0.0)}))
        if not c:
            return None
        r = max(c, key=lambda x: (x[0], x[1]))[2]
        if "anchor" in r:
            x = self.resolve(r["anchor"])
            if x is None:
                return None
        else:
            S = g["S"][r["submap"]]
            M = S @ h4(r["T"])
            sc = g["scene"][r["submap"]]
            x = {"scene": sc, "xyz": M[:3, 3].tolist(), "unc": scale(S) * float(r["unc"]) + g["cu"][r["submap"]], "surface": self.surface_at(sc, M[:3, 3])}
            try:
                x["segmentation"] = self.status(sc, self.seg(sc))
            except ValueError:
                pass
        inst = r.get("instance") or g["inst"].get(body)
        return {"body": body, "instance": inst, "tick": r["tick"], "scene": x["scene"], "xyz": x["xyz"], "unc": x["unc"], "surface": x["surface"],
                "status": r["status"], "extent": r.get("extent"), "hypotheses": r.get("hypotheses"), "revision": g["rev"], "segmentation": x.get("segmentation")}

    self = where

    def _t(self, tick, t):
        if t is not None:
            return float(t)
        if self.params["tick_s"] is None:
            raise ValueError("no capture time and no tick_s")
        return tick * self.params["tick_s"]

    def _view(self, tr, t):
        r1 = self.resolve(tr.hist[-1][2], surface=False)
        if r1 is None:
            return None
        v, x1 = np.zeros(3), np.asarray(r1["xyz"])
        if len(tr.hist) > 1:
            r0 = self.resolve(tr.hist[-2][2], surface=False)
            if r0 is not None and r0["scene"] == r1["scene"] and tr.hist[-1][0] > tr.hist[-2][0]:
                v = (x1 - np.asarray(r0["xyz"])) / (tr.hist[-1][0] - tr.hist[-2][0])
        st = self.stats[tr.cls]
        if self.params["vel_unc"] is not None:
            sv, src = float(self.params["vel_unc"]), "param"
        elif tr.innov[0] >= 2:
            sv, src = math.sqrt(tr.innov[1] / tr.innov[0]), "track"
        elif st[0] >= 2:
            sv, src = math.sqrt(st[1] / st[0]), "class"
        else:
            sv, src = float(np.linalg.norm(v)), "own speed"
        base = {"eid": tr.eid, "cls": tr.cls, "instance": tr.instance, "episode": tr.episode, "scene": r1["scene"], "xyz": x1.tolist(), "vel": v.tolist(),
                "extent": tr.extent, "unc": r1["unc"], "sv": sv, "sv_source": src, "last_seen": tr.seen, "t_seen": tr.hist[-1][0],
                "occluded_since": tr.occluded, "status": "measurement", "age": 0.0, "revision": self.rev}
        dt = (tr.hist[-1][0] if t is None else t) - tr.hist[-1][0]
        if dt > 0:
            p = self.predictor(base, dt)
            base.update(xyz=np.asarray(p[0]).tolist(), unc=float(p[1]), status="prediction", age=dt)
        return base

    def observe(self, instance, episode, tick, dets, t=None):
        t = self._t(tick, t)
        self.episode[instance], self.now[instance] = episode, t
        live = sorted((tr for tr in self.tracks[instance].values() if tr.episode == episode), key=lambda tr: tr.eid)
        views = {tr.eid: self._view(tr, t) for tr in live}
        meas = [(d, self.resolve(d["anchor"], surface=False)) for d in dets]
        cand = []
        for i, (d, r) in enumerate(meas):
            for j, tr in enumerate(live):
                w = views[tr.eid]
                if r is None or w is None or tr.cls != d.get("cls") or w["scene"] != r["scene"]:
                    continue
                m = float(np.linalg.norm(np.asarray(r["xyz"]) - w["xyz"])) / max(math.hypot(r["unc"], w["unc"]), 1e-9)
                cos = None if d.get("desc") is None or tr.desc is None else float(unit(d["desc"]) @ unit(tr.desc))
                if m <= self.params["gate"] and (cos is None or cos >= self.params["app"]):
                    cand.append((m - (cos or 0.0), i, j))
        di, dj, out = set(), set(), []
        for _, i, j in sorted(cand):
            if i in di or j in dj:
                continue
            di.add(i), dj.add(j)
            tr, (d, r), w = live[j], meas[i], views[live[j].eid]
            if t > tr.hist[-1][0]:
                vn = (np.asarray(r["xyz"]) - np.asarray(self.resolve(tr.hist[-1][2], surface=False)["xyz"])) / (t - tr.hist[-1][0])
                e2 = float(np.sum((vn - np.asarray(w["vel"])) ** 2)) if len(tr.hist) > 1 else None
                if e2 is not None:
                    tr.innov[0], tr.innov[1] = tr.innov[0] + 1, tr.innov[1] + e2
                    st = self.stats[tr.cls]
                    st[0], st[1] = st[0] + 1, st[1] + e2
            tr.hist.append((t, int(tick), canon(d["anchor"])))
            if d.get("desc") is not None:
                tr.desc = unit(unit(d["desc"]) + (unit(tr.desc) if tr.desc is not None else 0)).tolist()
            tr.extent, tr.seen, tr.occluded = d.get("extent", tr.extent), int(tick), None
            out.append(tr.eid)
        for i, (d, r) in enumerate(meas):
            if i in di or r is None:
                continue
            n = self.count[(instance, episode)]
            self.count[(instance, episode)] = n + 1
            tr = Track(f"{instance}/{episode}/e{n}", instance, episode, d.get("cls"), deque([(t, int(tick), canon(d["anchor"]))], maxlen=self.params["hist"]),
                       d.get("extent"), None if d.get("desc") is None else unit(d["desc"]).tolist(), int(tick))
            self.tracks[instance][tr.eid] = tr
            out.append(tr.eid)
        for j, tr in enumerate(live):
            if j not in dj and tr.occluded is None:
                tr.occluded = int(tick)
        return out

    def entity(self, eid, t=None):
        inst = next((i for i, d in self.tracks.items() if eid in d), None)
        if inst is None:
            return None
        return self._view(self.tracks[inst][eid], self.now.get(inst) if t is None else t)

    def entities(self, instance, t=None):
        ep = self.episode.get(instance)
        return [self._view(tr, self.now.get(instance) if t is None else t) for e, tr in sorted(self.tracks[instance].items()) if tr.episode == ep]

    def predict(self, eid, horizons=(0.5, 1.0, 2.0), body=None, t=None):
        w = self.entity(eid, t)
        if w is None:
            return []
        inst = next(i for i, d in self.tracks.items() if eid in d)
        base = self._view(self.tracks[inst][eid], None)
        me = self.where(body) if body is not None else None
        out = []
        for h in horizons:
            p = self.predictor(base, w["age"] + h)
            xyz, u = np.asarray(p[0]), float(p[1])
            c = p[2] if len(p) > 2 else None
            if c is None and me is not None and me["scene"] == w["scene"]:
                r = float(np.linalg.norm(w["extent"] or 0)) + float(np.linalg.norm(me["extent"] or 0))
                s = math.hypot(u, me["unc"])
                c = float(np.mean(np.linalg.norm(xyz + s * self.z - np.asarray(me["xyz"]), axis=1) <= r))
            out.append({"h": h, "xyz": xyz.tolist(), "unc": u, "contact": c, "status": "prediction"})
        return out

    def localise(self, desc, points=None, k=None):
        g, d = self.graph(), unit(np.asarray(desc, np.float64).ravel())
        rows = sorted((float(self.obs[e["key"]]["desc"] @ d), kid) for kid, e in g["kf"].items() if "desc" in self.obs[e["key"]])
        out = []
        for cos, kid in sorted(rows, key=lambda x: (-x[0], x[1]))[:k or self.params["k"]]:
            M, u, sc = self.cam(kid)
            h = {"kid": kid, "submap": g["kf"][kid]["submap"], "scene": sc, "T": M.tolist(), "unc": u, "score": cos, "evidence": {"kid": kid, "cos": cos}}
            if points is not None:
                P = np.asarray(points, np.float64).reshape(-1, 3)
                P = P[np.isfinite(P).all(1)]
                s = self.seg(sc).s
                f = float(s.has(np.floor(apply(M, P) @ s.R.T / s.v).astype(np.int64)).mean()) if len(P) else 0.0
                h["evidence"]["inliers"], h["score"] = f, cos * f
            out.append(h)
        return sorted(out, key=lambda h: (-h["score"], h["kid"]))

    def frontier(self, scene):
        sg = self.seg(scene)
        s = sg.s
        occ = set(map(tuple, s.vox[:, :2].tolist()))
        by = defaultdict(list)
        for j, t in enumerate(s.tk):
            x, y = int(s.vox[t, 0]), int(s.vox[t, 1])
            if any((x + dx, y + dy) not in occ for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                by[int(s.tl[j])].append(j)
        out = []
        for l, js in by.items():
            c = s.q[s.tk[js]].mean(0)
            j = js[int(np.argmin(np.linalg.norm(s.q[s.tk[js]] - c, axis=1)))]
            xyz = s.q[s.tk[j]] @ s.R
            kid = s.kids[s.best[s.tk[j]]]
            a = {"kid": kid, "offset": apply(inv(sg.mats[kid]), xyz).tolist()}
            out.append({"surface": s.sid[l], "cells": len(js), "xyz": self.resolve(a, surface=False)["xyz"], "anchor": a, "segmentation": self.status(scene, sg)})
        return sorted(out, key=lambda f: (-f["cells"], f["surface"]))

    def node(self, x):
        if isinstance(x, dict):
            r = self.resolve(x.get("anchor", x))
            return None if r is None else (r["scene"], r["surface"], r["xyz"])
        if isinstance(x, str) and "#" in x and x.rsplit("#", 1)[0] in self.scenes():
            return (x.rsplit("#", 1)[0], x, None)
        p = self.log.get(f"place:{x}")
        if p is not None:
            return self.node(p["anchor"])
        w = self.entity(x)
        if w is not None:
            return (w["scene"], self.surface_at(w["scene"], w["xyz"]), w["xyz"])
        return None

    def edges(self, scene, sg):
        s = sg.s
        ev = defaultdict(lambda: {"ok": 0, "fail": 0, "dur": [], "tried": [], "ids": []})
        for k, e in sorted((k, e) for k, e in self.log.items() if e["kind"] == "traversal"):
            ra, rb = self.resolve(e["start"]), self.resolve(e["end"])
            rg = self.resolve(e.get("goal"))
            if ra is None or ra["scene"] != scene or ra["surface"] is None:
                continue
            d = e["tick_end"] - e["tick"]
            if rb is not None and rb["scene"] == scene and rb["surface"] not in (None, ra["surface"]) and e["ok"]:
                x = ev[(ra["surface"], rb["surface"])]
                x["ok"], x["dur"], x["ids"] = x["ok"] + 1, x["dur"] + [d], x["ids"] + [e["id"]]
            if rg is not None and rg["scene"] == scene and rg["surface"] not in (None, ra["surface"]) and (not e["ok"] or rb is None or rb["surface"] != rg["surface"]):
                x = ev[(ra["surface"], rg["surface"])]
                x["fail"], x["tried"], x["ids"] = x["fail"] + 1, x["tried"] + [d], x["ids"] + [e["id"]]
        evo = defaultdict(list)
        for a, b in ev:
            evo[a].append(b)
        table, cache = s.table(), {}

        def nbr(a):
            if a not in cache:
                tos = dict(s.out(a))
                for b in evo.get(a, ()):
                    tos.setdefault(b, None)
                known, unknown = {}, []
                for b in sorted(tos):
                    e = self.edge(a, b, tos[b], ev.get((a, b)), table)
                    if e["status"] == "unknown":
                        unknown.append(e)
                    else:
                        known[b] = e
                cache[a] = (known, unknown)
            return cache[a]
        return nbr

    def edge(self, a, b, geo, x, table):
        m = self.scorer({"from": table[a], "to": table[b], "geometry": geo, "revision": self.rev}) if self.scorer else None
        if m is None and x is None:
            return {"from": a, "to": b, "status": "unknown", "geometry": geo}
        x = x or {"ok": 0, "fail": 0, "dur": [], "tried": [], "ids": []}
        a0, b0 = m["p"] if m is not None else self.params["prior"]
        al, be = a0 + x["ok"], b0 + x["fail"]
        p = {"mean": al / (al + be), "a": al, "b": be, "sd": math.sqrt(al * be / ((al + be) ** 2 * (al + be + 1)))}
        if x["dur"]:
            dur = {"mean": float(np.mean(x["dur"])), "sd": float(np.std(x["dur"])), "n": len(x["dur"]), "source": "evidence"}
        elif m is not None and m.get("dur") is not None:
            dur = {"mean": float(m["dur"][0]), "sd": float(m["dur"][1]), "n": 0, "source": "model"}
        elif x["tried"]:
            dur = {"mean": float(np.mean(x["tried"])), "sd": float(np.std(x["tried"])), "n": len(x["tried"]), "source": "attempts"}
        else:
            dur = None
        st = "+".join(n for n, f in (("evidence", x["ok"] + x["fail"]), ("model", m is not None)) if f)
        return {"from": a, "to": b, "status": st, "p": p, "dur": dur, "unc": p["sd"], "geometry": geo, "evidence": {"ok": x["ok"], "fail": x["fail"], "ids": x["ids"]},
                "version": None if m is None else m.get("version"), "cost": math.inf if dur is None else dur["mean"] / p["mean"]}

    def path(self, a, b, k=None):
        A, B = self.node(a), self.node(b)
        out = {"from": A, "to": B, "routes": [], "unknown": [], "revision": self.rev, "status": "unknown endpoint"}
        if A is None or B is None or A[1] is None or B[1] is None:
            return out
        if A[0] != B[0]:
            return dict(out, status="different scenes; no known transition")
        sg = self.seg(A[0])
        nbr = self.edges(A[0], sg)
        heap, pops, rng = [(0.0, [A[1]])], 0, np.random.default_rng(self.params["seed"])
        reach = {A[1]}
        while heap and len(out["routes"]) < (k or self.params["k"]) and pops < self.params["budget"]:
            c, nodes = heapq.heappop(heap)
            pops += 1
            if nodes[-1] == B[1]:
                es = [nbr(x)[0][y] for x, y in zip(nodes, nodes[1:])]
                sm = np.prod([rng.beta(e["p"]["a"], e["p"]["b"], 1000) for e in es], 0) if es else np.ones(1)
                ds = [e["dur"] for e in es]
                out["routes"].append({"surfaces": nodes, "edges": es, "cost": c, "p": {"mean": float(np.prod([e["p"]["mean"] for e in es])),
                                      "q10": float(np.quantile(sm, 0.1)), "q50": float(np.quantile(sm, 0.5)), "q90": float(np.quantile(sm, 0.9))},
                                      "dur": None if any(d is None for d in ds) else {"mean": float(sum(d["mean"] for d in ds)), "sd": math.sqrt(sum(d["sd"] ** 2 for d in ds))},
                                      "versions": sorted({e["version"] for e in es if e["version"]})})
                continue
            for y, e in nbr(nodes[-1])[0].items():
                if y not in nodes:
                    reach.add(y)
                    heapq.heappush(heap, (c + e["cost"], nodes + [y]))
        out["unknown"] = [u for x in sorted(reach) for u in nbr(x)[1]]
        out["status"] = "known routes" if out["routes"] else "no known route; unknown edges listed"
        out["segmentation"] = self.status(A[0], sg)
        return out

    def render(self, scene, body=None, layers=None, size=512):
        sg = self.seg(scene)
        s = sg.s
        lo, hi = layers if layers is not None else (-math.inf, math.inf)
        x0, x1 = int(s.vox[:, 0].min()), int(s.vox[:, 0].max())
        y0, y1 = int(s.vox[:, 1].min()), int(s.vox[:, 1].max())
        nx, ny = x1 - x0 + 1, y1 - y0 + 1
        c = max(1, size // max(nx, ny))
        g = self.graph()
        sel = np.flatnonzero((s.tz >= lo) & (s.tz <= hi))
        cx, cy = s.vox[s.tk[sel], 0] - x0, y1 - s.vox[s.tk[sel], 1]
        key = cy * nx + cx
        o = np.lexsort((s.tz[sel], key))
        last = o[np.r_[key[o][1:] != key[o][:-1], True]] if len(o) else o
        nl = np.bincount(key, minlength=nx * ny).reshape(ny, nx)
        sidb, elev, unc = np.full((ny, nx), -1, np.int32), np.full((ny, nx), np.nan), np.full((ny, nx), np.nan)
        rgb = np.zeros((ny, nx, 3), np.uint8)
        j = sel[last]
        sidb[cy[last], cx[last]] = s.tl[j]
        elev[cy[last], cx[last]] = s.tz[j]
        unc[cy[last], cx[last]] = s.unc[s.tk[j]]
        ez = s.tz[sel] if len(sel) else np.zeros(1)
        shade = 0.55 + 0.45 * np.clip((s.tz[j] - ez.min()) / max(ez.max() - ez.min(), 1e-12), 0, 1)
        has = s.wrgb[s.tk[j]] > 0
        col = np.where(has[:, None], s.rgb[s.tk[j]] * shade[:, None], ramp(s.tz[j], ez.min(), ez.max()))
        rgb[cy[last], cx[last]] = np.clip(col, 0, 255).astype(np.uint8)
        edge = np.zeros((ny, nx), bool)
        edge[:, 1:] |= sidb[:, 1:] != sidb[:, :-1]
        edge[1:] |= sidb[1:] != sidb[:-1]
        rgb[edge & (sidb >= 0)] //= 3
        explored = np.zeros((ny, nx), bool)
        explored[y1 - s.vox[:, 1], s.vox[:, 0] - x0] = True
        h, E = np.zeros((ny, nx)), np.zeros((ny, nx))
        for e in self.outcomes():
            if e["scene"] != scene:
                continue
            q = s.R @ np.asarray(e["xyz"])
            i, k = y1 - int(np.floor(q[1] / s.v)), int(np.floor(q[0] / s.v)) - x0
            if 0 <= i < ny and 0 <= k < nx:
                h[i, k] += e["outcome"] in HARM and not e["censored"]
                E[i, k] += float(e["exposure"])
        a0, b0 = self.params["prior"]
        danger = np.where(E > 0, (h + a0) / (E + a0 + b0), np.nan)
        up = lambda a: np.repeat(np.repeat(a, c, 0), c, 1)
        img = up(rgb)
        ii, kk = np.mgrid[0:ny * c, 0:nx * c]
        img[(up(nl) > 1) & ((ii + kk) % 4 == 0)] = 0
        px = lambda xyz: [(float((s.R[0] @ np.asarray(xyz)) / s.v) - x0) * c, (y1 + 1 - float((s.R[1] @ np.asarray(xyz)) / s.v)) * c]
        js = sel[np.lexsort((-s.tz[sel], s.vox[s.tk[sel], 1], s.vox[s.tk[sel], 0]))]
        t = s.tk[js]
        lay = {"cc": ((s.vox[t, 0] + OFF) << 21) | (s.vox[t, 1] + OFF), "tl": s.tl[js], "elev": s.tz[js], "xyz": s.q[t] @ s.R, "kid": s.best[t], "kids": list(s.kids)}
        Ms = {s.kids[i]: sg.mats[s.kids[i]] for i in np.unique(lay["kid"])}
        me = self.where(body) if body is not None else None
        inst = (me or {}).get("instance") or g["inst"].get(body)
        ents = [dict(w, px=px(w["xyz"])) for w in (self.entities(inst) if inst in self.tracks else []) if w and w["scene"] == scene]
        pls = [dict(p, px=px(p["xyz"])) for p in self.places() if p["scene"] == scene]
        trail = [px(r["xyz"]) for r in (self.resolve(a, surface=False) for _, a in self.trail.get(body, [])) if r and r["scene"] == scene]
        self.snaps += 1
        return {"id": f"{self.arm}/snap/{sg.rev}/{self.snaps}", "revision": sg.rev, "segmentation": self.status(scene, sg), "_light": sg.light, "scene": scene, "body": body, "layers": [lo, hi],
                "origin": [x0, y1], "cell_px": c, "voxel": s.v, "R": s.R.tolist(), "rgb": img, "elev": up(elev), "depth": up(np.nanmax(elev) + s.v - elev),
                "surface": up(sidb), "surfaces": list(s.sid), "explored": up(explored), "danger": up(danger), "unc": up(unc),
                "entities": ents, "places": pls, "self": None if me is None or me["scene"] != scene else dict(me, px=px(me["xyz"])), "trail": trail,
                "_layers": lay, "_M": Ms}

    def click(self, snap, px, surface=None):
        c = snap["cell_px"]
        x0, y1 = snap["origin"]
        h, w = snap["surface"].shape
        if not (0 <= px[0] < w and 0 <= px[1] < h):
            raise Pick("outside the snapshot")
        lay = layers(snap, x0 + int(px[0]) // c, y1 - int(px[1]) // c)
        if not lay:
            raise Pick("no surface under the pixel")
        under = [{"surface": l["surface"], "elev": l["elev"]} for l in lay]
        if surface is None and len(lay) > 1:
            raise Pick("ambiguous", under)
        hit = lay[0] if surface is None else next((l for l in lay if l["surface"] == surface), None)
        if hit is None:
            raise Pick("surface not under the pixel", under)
        a = {"kid": hit["kid"], "offset": apply(inv(snap["_M"][hit["kid"]]), hit["xyz"]).tolist()}
        r = self.resolve(a)
        stale = self.behind(snap["scene"], snap["revision"], snap["_light"])["stale"]
        if r is None or (stale and r["surface"] is None):
            raise Pick("stale snapshot: the anchored point has no surface now", under)
        return {"anchor": a, "surface": r["surface"], "picked": hit["surface"], "scene": r["scene"], "xyz": r["xyz"], "unc": r["unc"],
                "revision": r["revision"], "segmentation": r.get("segmentation"), "snapshot": snap["id"], "snapshot_revision": snap["revision"], "stale": stale,
                "moved": float(np.linalg.norm(np.asarray(r["xyz"]) - hit["xyz"])) if stale else 0.0}

    def arrived(self, body, pid):
        me, p = self.where(body), next((p for p in self.places() if p["pid"] == pid), None)
        if me is None or p is None or p["scene"] != me["scene"]:
            return False
        R = self.seg(me["scene"]).s.R
        return bool(np.all(np.abs(R @ (np.asarray(me["xyz"]) - p["xyz"])) <= p["extent_scene"]) and me["surface"] == p["surface_now"])

    def digest(self):
        return hashlib.sha256(json.dumps(sorted(self.log.items()), sort_keys=True).encode()).hexdigest()

    def save(self, path):
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        with self._lock:
            log, obs, rev = dict(self.log), dict(self.obs), self.rev
        ids = sorted(obs)
        (p / "log.json").write_text(json.dumps([e for _, e in sorted(log.items(), key=lambda x: (x[1]["tick"], x[0]))], sort_keys=True))
        np.savez(p / "obs.npz", **{f"o{i}_{k}": v for i, n in enumerate(ids) for k, v in obs[n].items()})
        tracks = [{"eid": t.eid, "instance": t.instance, "episode": t.episode, "cls": t.cls, "hist": list(t.hist), "extent": t.extent, "desc": t.desc,
                   "seen": t.seen, "occluded": t.occluded, "innov": t.innov} for d in self.tracks.values() for t in d.values()]
        st = {"revision": rev, "params": self.params, "obs": ids, "tracks": tracks, "episode": self.episode, "now": self.now,
              "count": [[k[0], k[1], v] for k, v in self.count.items()], "frames": {k: f["prov"] for k, f in self._frames.items()}, "stats": dict(self.stats), "me": self.me, "trail": dict(self.trail)}
        (p / "state.json").write_text(json.dumps(st, sort_keys=True, default=jsonable))

    @classmethod
    def load(cls, path, scorer=None, predictor=None, sizer=None):
        p = Path(path)
        st = json.loads((p / "state.json").read_text())
        m = cls(**st["params"], scorer=scorer, predictor=predictor, sizer=sizer)
        z = np.load(p / "obs.npz")
        obs = defaultdict(dict)
        for f in z.files:
            i, k = f[1:].split("_", 1)
            obs[st["obs"][int(i)]][k] = z[f]
        for e in json.loads((p / "log.json").read_text()):
            m.add(e, obs.get(m.key(e)) if e["kind"] == "keyframe" else None)
        m.rev = st["revision"]
        for t in st["tracks"]:
            m.tracks[t["instance"]][t["eid"]] = Track(t["eid"], t["instance"], t["episode"], t["cls"], deque([tuple(h) for h in t["hist"]], maxlen=m.params["hist"]),
                                                     t["extent"], t["desc"], t["seen"], t["occluded"], t["innov"])
        m.episode, m.now, m.me = st["episode"], st["now"], st["me"]
        for a, b, v in st["count"]:
            m.count[(a, b)] = v
        for k, v in st["stats"].items():
            m.stats[k] = v
        for k, v in st["trail"].items():
            m.trail[k] = v
        return m


def groups(born, merges):
    par = {}

    def find(s):
        par.setdefault(s, s)
        while par[s] != s:
            par[s] = par[par[s]]
            s = par[s]
        return s
    for m in merges:
        a = m["components"][0]
        for b in m["components"][1:]:
            par[find(b)] = find(a)
    return {s: find(s) for s in set(par) | set(born)}
