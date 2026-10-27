import collections
import hashlib
import math
import threading

import numpy as np
import torch
import torch.nn as nn

from couch.agent.motor import Res, decode, soft

HIT, JUMP, EMA, BATCH, RATIO, MEMORY, MIN, GAIN, PREC, FRAMES, SYNC, HELD, LAST = 32.0, 48.0, 0.5, 64, 16, 18000, 30, 0.15, 0.5, 8000, 50, 4, 3000
CONST = {"hit_px": HIT, "jump_px": JUMP, "ema": EMA, "batch": BATCH, "ratio": RATIO, "memory": MEMORY, "min": MIN, "gain": GAIN, "precision": PREC, "held": HELD, "last": LAST}
ROW = np.dtype([("f", np.int32), ("x", np.float32), ("y", np.float32), ("c", np.int32), ("did", np.int32), ("body", np.int16), ("t", np.int32), ("held", np.bool_), ("k", np.int8)])


class Ground(nn.Module):
    def __init__(self, k=64, w=128, e=256, drop=0.5):
        super().__init__()
        self.drop, self.inp = nn.Dropout(drop), nn.Conv2d(k + 2, w, 1)
        self.body = nn.Sequential(Res(w, 1), Res(w, 2))
        self.key = nn.Conv2d(w, w, 1)
        self.q = nn.Sequential(nn.Linear(e, w), nn.GELU(), nn.Linear(w, w))
        self.register_buffer("pos", torch.stack(torch.meshgrid(torch.linspace(-1, 1, 15), torch.linspace(-1, 1, 20), indexing="ij"))[None])

    def forward(self, x, p):
        h = self.body(self.inp(torch.cat([self.drop(x), self.pos.expand(len(x), -1, -1, -1)], 1)))
        return (self.key(h) * self.q(p)[..., None, None]).sum(1).flatten(1) / self.key.out_channels ** 0.5


def locate(p):
    pp, k = p.view(-1, 15, 20), p.argmax(1)
    i, j, n = k // 20, k % 20, torch.arange(len(p), device=p.device)
    num, den = torch.zeros(len(p), 2, device=p.device), torch.zeros(len(p), device=p.device)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            ii, jj = i + di, j + dj
            w = pp[n, ii.clamp(0, 14), jj.clamp(0, 19)] * ((ii >= 0) & (ii < 15) & (jj >= 0) & (jj < 20))
            num += w[:, None] * torch.stack([jj * 16 + 8, ii * 16 + 8], 1).float()
            den += w
    return num / den[:, None], den


def point(p):
    return locate(p)[0]


def xent(logits, y):
    return -(soft(y) * logits.log_softmax(1)).sum(1).mean()


def tokens(tok):
    return decode(tok).permute(0, 3, 1, 2)


def boot(d, cl, B=500, seed=0):
    u, inv = np.unique(cl, return_inverse=True)
    if len(u) < 5:
        return None
    s, c = np.bincount(inv, d), np.bincount(inv)
    k = np.random.default_rng(seed).integers(0, len(u), (B, len(u)))
    return round(float(np.percentile(s[k].sum(1) / c[k].sum(1), 5)), 4)


def calibrate(mass, hit, k=10):
    o = np.argsort(-mass)
    m = np.arange(1, len(o) + 1)
    ok = np.flatnonzero((np.cumsum(hit[o]) / m >= PREC) & (m >= k))
    if not len(ok):
        return math.inf, None, 0.0
    j = ok[-1]
    return float(mass[o[j]]), round(float(hit[o[:j + 1]].mean()), 4), round(float((j + 1) / len(o)), 4)


class Pointer:
    def __init__(self, words, dev, tdev=None, shuffle=False, train=True, seed=0, state=None, log=None, lr=1e-3, wd=0.05):
        self.words, self.dev, self.tdev, self.shuffle, self.log = words, torch.device(dev), torch.device(tdev or dev), shuffle, log or (lambda r: None)
        self.net, self.lock, self.rng = Ground().to(self.dev).eval(), threading.Lock(), np.random.default_rng(seed + 503)
        self.inbox, self.open, self.thr, self.checks, self.steps, self.used, self.loss, self.full, self.nets, self.last = collections.deque(), False, math.inf, [], 0, 0, {}, 0, None, None
        self.cover, self.ho = None, np.zeros(0, np.float32)
        if train:
            self.nets = {k: Ground().to(self.tdev).train() for k in ("live", "base", "blind")}
            self.init = {k: v.detach().cpu().clone() for k, v in self.nets["live"].state_dict().items()}
            self.net.load_state_dict(self.nets["live"].state_dict())
            self.opt = torch.optim.AdamW([p for m in self.nets.values() for p in m.parameters()], lr, weight_decay=wd)
            self.frames, self.rows, self.nf, self.nr = np.zeros((FRAMES, 15, 20, 64), np.int8), np.zeros(3 * FRAMES, ROW), 0, 0
        if state is not None:
            self.net.load_state_dict(state["live"])
            self.open, self.thr, self.cover = bool(state["open"]), float(state["thr"]), state.get("cover")

    def add(self, tok, rows):
        self.inbox.append((tok, rows))

    def drain(self, inbox=None):
        inbox = self.inbox if inbox is None else inbox
        while inbox:
            tok, rows = inbox.popleft()
            if self.nf >= FRAMES or self.nr + len(rows) > len(self.rows):
                self.full += 1
                continue
            f = tok.cpu().numpy() if torch.is_tensor(tok) else np.asarray(tok)
            self.frames[self.nf] = f
            for r in rows:
                self.rows[self.nr] = (self.nf, r["x"], r["y"], r["c"], r["did"], r["body"], r["t"], r["body"] % HELD == HELD - 1, len(rows))
                self.nr += 1
            self.log({"kind": "stored", "did": int(rows[0]["did"]), "body": int(rows[0]["body"]), "t": int(rows[0]["t"]), "f": self.nf, "rows": [self.nr - len(rows), self.nr], "sha": hashlib.sha1(f.tobytes()).hexdigest()[:12]})
            self.nf += 1

    def others(self, tr, b, now):
        r = self.rows
        pool = tr[r["t"][tr] >= now - MEMORY]
        pool = pool if len(pool) else tr
        o = pool[self.rng.integers(0, len(pool), len(b))]
        for _ in range(4):
            same = r["did"][o] == r["did"][b]
            if not same.any():
                break
            o[same] = pool[self.rng.integers(0, len(pool), int(same.sum()))]
        return o

    def xy(self, idx):
        return torch.as_tensor(np.stack([self.rows["x"][idx], self.rows["y"][idx]], 1), device=self.tdev)

    def inputs(self, idx):
        return tokens(torch.as_tensor(self.frames[self.rows["f"][idx]], device=self.tdev)), self.phrases(idx)

    def phrases(self, idx):
        return self.words.vectors(self.rows["c"][idx].tolist()).to(self.tdev)

    def train(self, now):
        self.drain()
        tr = np.flatnonzero(~self.rows["held"][:self.nr])
        if len(tr) < 16 or self.used + BATCH > RATIO * len(tr):
            return False
        self.used += BATCH
        b = tr[self.rng.integers(0, len(tr), BATCH)]
        sy, sp = self.others(tr, b, now), self.others(tr, b, now)
        X, P = self.inputs(b)
        Y, Ys = self.xy(b), self.xy(sy)
        Ya = Ys if self.shuffle else Y
        Pb = self.phrases(sp)
        L = {"live": xent(self.nets["live"](X, P), Ya), "base": xent(self.nets["base"](X, P), Ys), "blind": xent(self.nets["blind"](X, Pb), Ya)}
        self.opt.zero_grad()
        sum(L.values()).backward()
        self.opt.step()
        self.steps += 1
        self.last = (b, sy, sp)
        for k, v in L.items():
            x = float(v.detach())
            self.loss[k] = 0.98 * self.loss.get(k, x) + 0.02 * x
        if self.steps % SYNC == 0 or self.steps in (1, 10):
            self.sync()
        return True

    def sync(self):
        if self.nets is None:
            return
        sd = self.nets["live"].state_dict()
        with self.lock:
            self.net.load_state_dict(sd)

    @torch.no_grad()
    def predict(self, net, idx):
        xy, mass = [], []
        for s in range(0, len(idx), 256):
            X, P = self.inputs(idx[s:s + 256])
            a, m = locate(net(X, P).softmax(1))
            xy.append(a)
            mass.append(m)
        return torch.cat(xy).cpu().numpy(), torch.cat(mass).cpu().numpy()

    def check(self, now):
        self.drain()
        r = self.rows[:self.nr]
        ho = np.flatnonzero(r["held"])[-LAST:]
        out = {"kind": "point", "t": int(now), "things": int(self.nr), "frames": int(self.nf), "train_things": int((~r["held"]).sum()), "n": int(len(ho)), "steps": self.steps, "full": self.full,
               "loss": {k: round(v, 4) for k, v in self.loss.items()}}
        if len(ho):
            y, hit = np.stack([r["x"][ho], r["y"][ho]], 1), {}
            for k, m in self.nets.items():
                m.eval()
                xy, ms = self.predict(m, ho)
                m.train()
                hit[k] = np.linalg.norm(xy - y, axis=1) <= HIT
                mass = ms if k == "live" else mass
            gain = float(hit["live"].mean() - hit["base"].mean())
            p5 = boot(hit["live"].astype(np.float64) - hit["base"], r["did"][ho])
            ok = bool(len(ho) >= MIN and gain >= GAIN and p5 is not None and p5 > 0)
            self.open = self.open or ok
            own = calibrate(mass, hit["live"])[0]
            self.ho = np.sort(mass)[::-1].copy()
            self.thr = own if self.cover is None else self.match(self.cover)
            on = mass >= self.thr
            prec, cover = round(float(hit["live"][on].mean()), 4) if on.any() else None, round(float(on.mean()), 4)
            multi = r["k"][ho] >= 2
            out |= {f"hit_{k}": round(float(v.mean()), 4) for k, v in hit.items()}
            out |= {"gain": round(gain, 4), "gain_p5": p5, "pass": ok, "open": self.open, "clusters": int(len(np.unique(r["did"][ho]))), "thr": None if math.isinf(self.thr) else round(self.thr, 4),
                    "precision_at_thr": prec, "coverage_at_thr": cover, "thr_own": None if math.isinf(own) else round(own, 4), "yoked_cover": self.cover,
                    "by_k": {name: {"n": int(m.sum())} | {k: round(float(v[m].mean()), 4) if m.any() else None for k, v in hit.items()} for name, m in (("1", ~multi), ("2-3", multi))}}
        self.checks.append(out)
        self.sync()
        return out

    def match(self, cover):
        k = int(round(float(cover or 0.0) * len(self.ho)))
        return float(self.ho[k - 1]) if k >= 1 else math.inf

    def yoke(self, cover):
        self.cover = float(cover or 0.0)
        self.thr = self.match(self.cover)

    @torch.no_grad()
    def infer(self, tok, cids):
        P = self.words.vectors(list(cids)).to(self.dev)
        with self.lock:
            p = self.net(tokens(tok), P).softmax(1)
        return locate(p)

    def state(self):
        out = {"open": self.open, "thr": self.thr, "cover": self.cover, "checks": self.checks, "steps": self.steps}
        if self.nets is None:
            with self.lock:
                return out | {"live": {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}}
        return out | {k: {n: v.detach().cpu().clone() for n, v in m.state_dict().items()} for k, m in self.nets.items()} | {"init": self.init}

    def resume_state(self, drain=True):
        if drain:
            self.drain()
        with self.lock:
            net = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        return self.state() | {"net": net, "opt": self.opt.state_dict(), "frames": self.frames[:self.nf].copy(), "rows": self.rows[:self.nr].copy(),
                               "used": self.used, "loss": dict(self.loss), "full": self.full, "ho": self.ho.copy(), "last": self.last, "rng": self.rng.bit_generator.state}

    def restore(self, state):
        frames, rows = state["frames"], state["rows"]
        if frames.dtype != self.frames.dtype or frames.shape[1:] != self.frames.shape[1:] or rows.dtype != ROW or len(frames) > len(self.frames) or len(rows) > len(self.rows):
            raise ValueError("incompatible pointer replay")
        if len(rows) and ((rows["f"] < 0).any() or (rows["f"] >= len(frames)).any() or (rows["c"] < 0).any() or (rows["c"] >= len(self.words.texts)).any()):
            raise ValueError("invalid pointer replay references")
        self.net.load_state_dict(state["net"])
        for k, net in self.nets.items():
            net.load_state_dict(state[k])
        self.opt.load_state_dict(state["opt"])
        if state["steps"] and not state["opt"]["state"]:
            raise ValueError("pointer optimizer state is missing after training")
        self.nf, self.nr = len(frames), len(rows)
        self.frames[:self.nf], self.rows[:self.nr] = frames, rows
        for k in ("init", "open", "thr", "cover", "checks", "steps", "used", "loss", "full", "ho", "last"):
            setattr(self, k, state[k])
        self.rng.bit_generator.state = state["rng"]
