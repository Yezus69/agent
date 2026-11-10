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
from couch.agent.one import CHUNK, NA, NMEM, NPLACE, NSC, STICK, Net, TwoHot, densify, fetch, fit_state, live, mem_tick, move_code, own_pay, publish, spread, train_loss, windows

SC_KEEP = [0, 1, 2, 3, 4, 5, 8, 9]
CORE = Path("/home/yezus/agent/runs/core")


def jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def npz_memmap(path, key):
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(key + ".npy")
        assert info.compress_type == 0, f"{key} is compressed in {path}"
        with open(path, "rb") as f:
            f.seek(info.header_offset)
            h = f.read(30)
            off = info.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little")
            f.seek(off)
            version = np.lib.format.read_magic(f)
            shape, fortran, dtype = getattr(np.lib.format, f"read_array_header_{version[0]}_{version[1]}")(f)
            data = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=data, shape=shape, order="F" if fortran else "C")


def sensed_pain(sc, lid, order, need=3):
    hp = np.where(sc[..., 1].astype(np.float32) > 0.5, np.rint(sc[..., 0].astype(np.float32) * 8), -1).astype(np.int16)
    out = np.zeros(hp.shape, np.float32)
    for b in range(hp.shape[1]):
        ref, ref_lid, run_v, run_n = -1, None, -1, 0
        for k in order:
            v, l = int(hp[k, b]), int(lid[k, b])
            if l != ref_lid:
                ref, ref_lid, run_v, run_n = -1, l, -1, 0
            if v < 0:
                run_n = 0
                continue
            run_n = run_n + 1 if v == run_v else 1
            run_v = v
            if run_n >= need:
                if 0 <= v < ref:
                    out[k, b] = ref - v
                ref = v
    return out


class Frozen:
    def __init__(self, path, pp=None, final=1500, pl=None):
        z = np.load(path)
        self.x = npz_memmap(path, "x")
        self.c, self.n = self.x.shape[:2]
        self.meta = np.array([int(z["t"]), 0, 0, 0])
        for k in ("a", "r", "G", "f", "dead", "h"):
            setattr(self, k, np.ascontiguousarray(z[k]))
        live = "jd" in z.files
        sc = np.asarray(z["sc"]) if "sc" in z.files else np.zeros((self.c, self.n, NSC), np.float16)
        self.sc = (sc if live or sc.shape[-1] == NSC else sc[..., SC_KEEP]).astype(np.float16)
        self.lit = np.asarray(z["lit"]) if live else np.ones((self.c, self.n), bool)
        self.lid = np.asarray(z["lid"]) if live else np.zeros((self.c, self.n), np.int32)
        self.rt = np.asarray(z["rt"]) if live else np.full((self.c, self.n), np.nan, np.float16)
        self.pp = np.asarray(z["pp"]) if live else np.load(pp) if pp and pp != "-" else np.zeros((self.c, self.n, NA), np.float16)
        self.tg = np.asarray(z["tg"]) if live else np.tile(np.arange(self.n, dtype=np.int16), (self.c, 1))
        self.adv = np.asarray(z["adv"]) if "adv" in z.files else np.full((self.c, self.n, 4), -1, np.int16)
        self.ev = np.asarray(z["ev"]) if "ev" in z.files else np.full((self.c, self.n), -1, np.int8)
        self.mem = np.asarray(z["mem"]) if "mem" in z.files else np.zeros((self.c, self.n, NMEM), np.float16)
        self.att = np.asarray(z["att"]) if "att" in z.files else np.full((self.c, self.n), -1, np.int16)
        self.pl = np.load(pl).astype(np.int16) if pl and pl != "-" else np.asarray(z["pl"]) if "pl" in z.files else np.full((self.c, self.n), -1, np.int16)
        mode = np.asarray(z["mode"]) if "mode" in z.files else None
        self.kw = np.where(mode == 3, 0.0, 1.0).astype(np.float16) if mode is not None and "kw" not in z.files else np.asarray(z["kw"]) if "kw" in z.files else np.ones((self.c, self.n), np.float16)
        self.vp = np.full((self.c, self.n), np.nan, np.float16)
        order = (self.t + np.arange(self.c)) % self.c if self.t >= self.c else np.arange(self.t)
        if not live:
            o2 = (self.t + np.arange(self.c)) % self.c
            self.lid[o2] = np.cumsum(self.f[o2], 0).astype(np.int32)
        pain = np.asarray(z["pain"], np.float32) if "pain" in z.files else np.zeros((self.c, self.n), np.float32)
        self.pain = np.abs(pain) if np.abs(pain).sum() > 0 else sensed_pain(self.sc, self.lid, order)
        if live:
            self.jd = np.asarray(z["jd"])
        else:
            o2 = (self.t + np.arange(self.c)) % self.c
            self.jd = np.zeros((self.c, self.n), bool)
            self.jd[o2[: self.c - final]] = True

    @property
    def t(self):
        return int(self.meta[0])

    def lo(self):
        return max(0, self.t - self.c)


def prefetcher(rings, weights, seed, B, T, bodies, dev, depth=3):
    q = queue.Queue(depth)

    def work(k):
        rng = np.random.default_rng([seed, k])
        while True:
            i = rng.choice(len(rings), p=weights)
            s, b = windows(rings[i], rng, B, T, bodies=bodies[bodies < rings[i].n])
            q.put(fetch(rings[i], s, b, T, "cpu", rng=rng))

    for k in range(2):
        threading.Thread(target=work, args=(k,), daemon=True).start()
    while True:
        bt = q.get()
        yield {k: v.to(dev, non_blocking=True) for k, v in bt.items()}


def weights_for(a):
    return {"rec": 1.0, "cons": a.cons_w, "dec": 0.25, "v": 1.0, "rew": 1.0, "dead": 1.0, "pain": 1.0, "prog": getattr(a, "prog_w", 1.0), "imag": 0.25, "awr": getattr(a, "awr", 1.0),
            "kl": a.kl, "sig": getattr(a, "sig", 0.5), "beta": getattr(a, "beta", 1.0), "goal": 1.0, "gpi": 1.0, "place": 0.5, "inv": 0.5,
            "sil": getattr(a, "sil", 1.0), "sil_other": getattr(a, "sil_other", 0.1), "step": getattr(a, "step_w", 0.0), "estart": float(getattr(a, "event_starts", 0)),
            "mem": getattr(a, "mem", 0.0), "cf": getattr(a, "cf", 0.0), "cf_neg": getattr(a, "cf_neg", 4), "cf_tau": getattr(a, "cf_tau", 0.05), "cf_hard": getattr(a, "cf_hard", 0.0),
            "re": getattr(a, "re", 0.0), "re_n": getattr(a, "re_n", 16), "re_k": getattr(a, "re_k", 10), "pw": getattr(a, "pw", 1.0), "cdmg": getattr(a, "cdmg", 0.1),
            "plan_death": getattr(a, "plan_death_cost", 1.0), "awr_pos": float(getattr(a, "awr_pos", 0)), "ent_floor": getattr(a, "ent_floor", 0.0)}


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
    if missing:
        s = dict(s, opt=None)
    return net.eval(), s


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
        self.patches = self.eyes(frames)[0]
        tok = self.tokens.encode(self.patches)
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


KSENSE = 13


def pad_stats(s, d, nf, k):
    k0 = s["Av"].shape[0] - d - 1
    if k0 == k:
        return s
    assert k0 == 0, "statistics with another sense width"
    ic = torch.as_tensor(list(range(d)) + [d + k])
    dc, da = d + k + 1, d + nf + k
    out = dict(s)
    out["Av"] = torch.zeros(dc, dc, dtype=s["Av"].dtype)
    out["Av"][ic[:, None], ic[None, :]] = s["Av"].cpu()
    for key in ("bv", "w"):
        out[key] = torch.zeros(dc, dtype=s[key].dtype)
        out[key][ic] = s[key].cpu()
    out["Ga"] = torch.zeros(da, da, dtype=s["Ga"].dtype)
    out["Ga"][:d + nf, :d + nf] = s["Ga"].cpu()
    out["Bc"] = torch.zeros(s["Bc"].shape[0], da, dtype=s["Bc"].dtype)
    out["Bc"][:, :d + nf] = s["Bc"].cpu()
    out["T"] = torch.zeros(s["T"].shape[0], da, dc, dtype=s["T"].dtype)
    out["T"][:, :d + nf][:, :, ic] = s["T"].cpu()
    return out


class Writer:
    def __init__(self, net, n, dev, a):
        from couch.agent.one import GAMMA
        d, nf = net.d, a.write_feats
        self.net, self.n, self.dev, self.a, self.d, self.nf, self.g = net, n, dev, a, d, nf, GAMMA
        self.k = KSENSE if getattr(a, "star_sense", 0) else 0
        self.dc, self.da = d + self.k + 1, d + nf + self.k
        f64 = dict(device=dev, dtype=torch.float64)
        self.s1, self.s2, self.nb, self.ready, self.warm = torch.zeros(d, **f64), torch.zeros(d, d, **f64), 0, False, []
        self.buf, self.rew = collections.deque(), collections.defaultdict(lambda: np.zeros(n))
        self.Av, self.bv = torch.zeros(self.dc, self.dc, **f64), torch.zeros(self.dc, **f64)
        self.Ga, self.Fa, self.Bc = torch.zeros(self.da, self.da, **f64), torch.zeros(NA, **f64), torch.zeros(NA, self.da, **f64)
        self.T = torch.zeros(NA, self.da, self.dc, device=dev)
        self.z, self.E = torch.zeros(n, self.dc, device=dev), torch.zeros(n, NA, self.da, device=dev)
        self.w, self.N, self.rows = torch.zeros(self.dc, **f64), 0, 0
        rng = np.random.default_rng(a.seed + 7)
        perm = rng.permutation(n)
        while n > 1 and (perm == np.arange(n)).any():
            perm = rng.permutation(n)
        self.perm = torch.as_tensor(perm, device=dev)
        self.stats = {"rows": 0, "decisions": 0, "pay": 0.0, "solves": 0, "fast_norm": 0.0, "logit_rms": 0.0, "v_sd": 0.0}
        if getattr(a, "write_from", ""):
            s = pad_stats(torch.load(a.write_from, map_location="cpu", weights_only=False), d, nf, self.k)
            for k in ("Av", "bv", "Ga", "Fa", "Bc", "T", "w"):
                setattr(self, k, s[k].to(dev, getattr(self, k).dtype))
            self.N, self.rows, self.ready = int(s["N"]), int(s["rows"]), True
            assert net.fast_rf.shape == (d, nf), "--write-from needs --ckpt of the net.pt its writer.pt was saved with"

    def keys(self, h, s=None):
        x = (h.float() - self.net.fast_mu) / self.net.fast_sd
        r = torch.relu(x @ self.net.fast_rf + self.net.fast_rb) - self.net.fast_rmu
        if not self.k:
            return x, torch.cat([x, r], -1)
        s = torch.zeros(len(x), self.k, device=x.device) if s is None else s.float()
        return torch.cat([x, s], -1), torch.cat([x, r, s], -1)

    @torch.no_grad()
    def see(self, row, h, pad, lg, made, drawn=None, lid=None, sense=None):
        from couch.agent.one import pad32, probs
        m, p = torch.as_tensor(made, device=self.dev), probs(lg).float()
        if drawn is not None:
            b = torch.as_tensor(np.asarray(drawn, np.float32), device=self.dev)
            p = torch.where((b.sum(-1) > 0.5)[:, None], b, p)
        if not self.ready:
            if int(m.sum()):
                km = h.float()[m].double()
                self.s1 += km.sum(0)
                self.s2 += km.T @ km
                self.nb += int(m.sum())
                self.warm = (self.warm + [km.float()])[-64:]
            if self.nb >= self.a.write_warm:
                mu = self.s1 / self.nb
                self.net.fast_mu.copy_(mu.float())
                self.net.fast_sd.copy_((self.s2.diagonal() / self.nb - mu ** 2).clamp(min=1e-6).sqrt().float())
                g = torch.Generator(device="cpu").manual_seed(int(self.a.seed) + 11)
                self.net.fast_rf = (torch.randn(self.d, self.nf, generator=g) / self.d ** 0.5).to(self.dev)
                self.net.fast_rb = (0.5 * torch.randn(self.nf, generator=g)).to(self.dev)
                self.net.fast_rmu = torch.zeros(self.nf, device=self.dev)
                self.net.fast_rmu = self.keys(torch.cat(self.warm))[1][:, self.d:self.d + self.nf].mean(0)
                self.net.fast_w2 = torch.zeros(NA, self.nf, device=self.dev)
                self.ready, self.warm = True, []
            return
        x = self.keys(h, sense)
        psi = (pad32(torch.as_tensor(pad, device=self.dev).long()[:, :1 + NB]) - p) * m[:, None]
        lid = torch.as_tensor(np.zeros(self.n, np.int64) if lid is None else np.asarray(lid, np.int64), device=self.dev)
        self.buf.append((int(row), x, psi, m, lid))
        while len(self.buf) >= 2 and row - self.buf[0][0] >= self.a.write_keep:
            self.step()

    def outcome(self, row, i, v, death=False, counter=False):
        if not self.ready or v == 0 or not (death or counter or self.a.write_progress):
            return
        if self.buf and row < self.buf[0][0]:
            return
        self.rew[int(row)][int(i)] += float(v)
        self.stats["pay"] = round(self.stats["pay"] + float(v), 3)

    def flush(self):
        pass

    def step(self):
        (r0, (x0, a0), psi, m, lid0), (r1, (x1, _), _, _, lid1) = self.buf[0], self.buf[1]
        self.buf.popleft()
        g, live = self.g, (lid0 == lid1).float()[:, None]
        r = torch.as_tensor(sum((self.rew.pop(k, 0.0) for k in range(r0, r1)), np.zeros(self.n)), device=self.dev, dtype=torch.float32)
        one = torch.ones(self.n, 1, device=self.dev)
        c0, c1 = torch.cat([x0, one], -1), torch.cat([x1, one], -1) * live
        self.z = g * self.a.write_lam_v * self.z + c0
        self.Av += (self.z.T @ (c0 - g * c1)).double()
        self.bv += (self.z.T @ r).double()
        self.z = self.z * live
        self.E = g * self.a.write_lam * self.E + psi[:, :, None] * a0[:, None, :]
        am = a0[m]
        self.Ga += (am.T @ am).double()
        self.Fa += (psi[m] ** 2).sum(0).double()
        E = self.E[self.perm] if self.a.write_shuffle else self.E
        self.Bc += torch.einsum("bij,b->ij", E, r).double()
        self.T += torch.einsum("bij,bk->ijk", E, g * c1 - c0)
        self.E = self.E * live[:, :, None]
        self.N += int(m.sum())
        self.rows += self.n
        self.stats["rows"], self.stats["decisions"] = self.rows, self.N

    @torch.no_grad()
    def solve(self):
        if not self.ready or self.N < 100:
            return
        eye = lambda k: torch.eye(k, device=self.dev, dtype=torch.float64)
        self.w = torch.linalg.solve(self.Av + (1e-5 * self.rows + 10.0 * self.dc) * eye(self.dc), self.bv)
        B = self.Bc + torch.einsum("ijk,k->ij", self.T.double(), self.w)
        W = torch.linalg.solve(self.Ga + self.a.write_ridge * self.N * eye(self.da), B.T).T
        F = (self.a.write * W / (self.Fa / self.N + 0.01)[:, None]).float()
        if self.buf:
            xs = torch.cat([b[1][1][b[3]] for b in list(self.buf)[-64:]])
            if len(xs):
                rms = float((xs @ F.T).pow(2).mean().sqrt())
                if rms > self.a.write_cap:
                    F = F * (self.a.write_cap / rms)
                self.stats["logit_rms"] = round(min(rms, self.a.write_cap), 4)
                v = torch.cat([xs[:, :self.d], xs[:, self.d + self.nf:], torch.ones(len(xs), 1, device=self.dev)], -1).double() @ self.w
                self.stats["v_sd"] = round(float(v.std()), 4)
        self.net.fast_w.copy_(F[:, :self.d])
        self.net.fast_w2 = F[:, self.d:self.d + self.nf].contiguous()
        self.net.fast_w3 = F[:, self.d + self.nf:].contiguous()
        self.stats["solves"] += 1
        self.stats["fast_norm"] = round(float(F.norm()), 4)
        self.stats["sense_norm"] = round(float(F[:, self.d + self.nf:].norm()), 4)

    def save(self, path):
        torch.save({k: getattr(self, k).cpu() for k in ("Av", "bv", "Ga", "Fa", "Bc", "T", "w")} | {"N": self.N, "rows": self.rows, "stats": self.stats}, path)


def merge_into(w, base, parts):
    s0 = pad_stats(torch.load(base, map_location="cpu", weights_only=False), w.d, w.nf, w.k)
    for path in parts:
        s = pad_stats(torch.load(path, map_location="cpu", weights_only=False), w.d, w.nf, w.k)
        for k in ("Av", "bv", "Ga", "Fa", "Bc", "T"):
            setattr(w, k, getattr(w, k) + (s[k] - s0[k]).to(w.dev, getattr(w, k).dtype))
        w.N, w.rows = w.N + int(s["N"]) - int(s0["N"]), w.rows + int(s["rows"]) - int(s0["rows"])


class Surprise:
    def __init__(self, n, gamma):
        self.v, self.r, self.lit, self.fast, self.size, self.k, self.g = np.zeros(n), np.zeros(n), np.zeros(n, bool), np.zeros(n), 0.0, 0, gamma

    def __call__(self, v, pay, lit, born, warm=300):
        lit, born = np.asarray(lit, bool), np.asarray(born, bool)
        ok = lit & self.lit & ~born
        td = np.where(ok, self.r + self.g * v - self.v, 0.0)
        self.fast = np.where(born, 0.0, 0.8 * self.fast + 0.2 * td)
        if ok.any():
            m = float(np.abs(td[ok]).mean())
            self.size, self.k = (m if self.k == 0 else 0.999 * self.size + 0.001 * m), self.k + 1
        self.v, self.r, self.lit = np.asarray(v, np.float64).copy(), np.asarray(pay, np.float64).copy(), lit.copy()
        return np.clip(self.fast / max(self.size, 1e-12), -3.0, 3.0) if self.k >= warm else np.zeros(len(lit))


def switch_chance(base, tempo, gate, k):
    base = np.asarray(base, np.float64)
    return np.clip(1.0 / (1.0 + np.exp(-(np.log(base / (1.0 - base)) + np.asarray(tempo, np.float64) - k * np.asarray(gate, np.float64)))), 0.01, 0.99)


class Bouts(Writer):
    def __init__(self, net, n, dev, a):
        super().__init__(net, n, dev, a)
        assert not self.k, "held decisions do not take the star sense"
        f64 = dict(device=dev, dtype=torch.float64)
        self.nw, self.da = NA + 1, self.da + 1
        self.ridges, self.eig = [float(v) for v in str(a.write_ridges).split(",")], None
        old = torch.load(a.write_from, map_location="cpu", weights_only=False) if getattr(a, "write_from", "") else {}
        if not self.ready and net.fast_rf.shape == (self.d, self.nf):
            self.ready = True
        idx = torch.arange(n, device=dev)
        self.K = int(old["Bc"].shape[0]) if old.get("bout") else int(a.write_groups)
        self.groups = [idx[idx % self.K == k] for k in range(self.K)]
        self.E = torch.zeros(n, self.nw, self.da, device=dev)
        self.S, self.R, self.cd, self.cf = torch.zeros(n, self.nw, self.da, device=dev), torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        self.Bl, self.nl, self.nls = torch.zeros(self.K, self.nw, self.da, **f64), torch.zeros(self.K, **f64), torch.zeros(self.K, **f64)
        self.past, self.life_need, self.life_min, self.elite_need = collections.deque(old.get("past", []), maxlen=400), 20, 10, 50
        self.E2, self.Bm, self.rbar = torch.zeros(n, self.nw, self.da, device=dev), torch.zeros(self.K, self.nw, self.da, **f64), float(old.get("rbar", 0.0))
        self.cbar, self.tq = dict(old.get("cbar", {})), []
        self.Be, self.ne = torch.zeros(self.nw, self.da, **f64), 0
        self.elite_seen, self.elite_todo, self.elite_n = {int(getattr(a, "pool_id", 0)): (self.Be.clone(), self.ne)}, torch.zeros(self.nw, self.da, **f64), 0
        grow = lambda t, dims: torch.nn.functional.pad(t, [v for q in reversed(range(t.dim())) for v in (0, int(q in dims and t.shape[q] == self.da - 1))])
        self.Ga = grow(self.Ga, (0, 1))
        if old.get("bout"):
            for k, dims in (("Fa", ()), ("Bc", (2,)), ("T", (2,)), ("ng", ()), ("ngs", ()), ("Bl", (2,)), ("nl", ()), ("nls", ()), ("Bm", (2,))):
                setattr(self, k, grow(old[k], dims).to(dev))
            self.nc, self.ns, self.rows, self.lived = float(old["nc"]), float(old["ns"]), float(old["rows"]), int(old["lived"])
        else:
            s = float(a.write_prior) / self.N if self.N else 0.0
            sv = min(1.0, float(a.write_prior_v) / max(float(self.rows), 1.0))
            self.Av, self.bv, self.rows = self.Av * sv, self.bv * sv, float(self.rows) * sv
            self.Ga, self.nc, self.ns = self.Ga * s, float(a.write_prior) if self.N else 0.0, 0.0
            self.Ga[-1, -1] = self.nc
            self.Fa = torch.cat([self.Fa * s, torch.zeros(1, **f64)])
            self.Bc, self.T = torch.zeros(self.K, self.nw, self.da, **f64), torch.zeros(self.K, self.nw, self.da, self.dc, device=dev)
            self.ng, self.ngs, self.rows, self.lived = torch.zeros(self.K, **f64), torch.zeros(self.K, **f64), float(self.rows), 0
        self.stats |= {"agree": 0.0, "agree_tempo": 0.0, "agree_life": 0.0, "agree_life_tempo": 0.0, "agree_long": 0.0, "agree_long_tempo": 0.0, "step_rms": 0.0, "life_rms": 0.0, "long_rms": 0.0, "tempo_rms": 0.0, "steps": 0, "lives": 0}
        self.far, self.far_seen, self.far_acc = None, None, [0.0, 0.0, 0.0, 0]
        if getattr(a, "far", ""):
            self.far_load()

    def far_load(self):
        from couch.agent import far
        f = Path(self.a.far)
        if not f.exists() or f.stat().st_mtime_ns == self.far_seen:
            return
        try:
            net, meta = far.load(f, self.dev)
        except Exception:
            return
        gi = [j for j, g in enumerate(net.gammas) if abs(g - self.g) < 1e-9]
        assert gi, f"the critic has no head at the learner's discount {self.g}: {net.gammas}"
        assert net.d == self.d, "the critic was fit on another trunk"
        self.far, self.far_gi, self.far_seen = net, gi[0], f.stat().st_mtime_ns
        self.stats["far_loads"] = self.stats.get("far_loads", 0) + 1
        self.stats["far_steps"] = int(meta.get("steps", 0))

    def keys(self, h, s=None):
        x, xa = super().keys(h)
        return x, torch.cat([xa, torch.ones(len(xa), 1, device=xa.device)], -1)

    def layer(self):
        hw = self.net.fast_h if self.net.fast_h.numel() else torch.zeros(self.da - 1, device=self.dev)
        return torch.cat([self.net.fast_w, self.net.fast_w2, self.net.fast_b[:, None]], 1), torch.cat([hw, self.net.fast_hb])[None]

    def put(self, F, Fh):
        self.net.fast_w.copy_(F[:, :self.d])
        self.net.fast_w2, self.net.fast_b = F[:, self.d:-1].contiguous(), F[:, -1].contiguous()
        self.net.fast_h, self.net.fast_hb = Fh[0, :-1].contiguous(), Fh[0, -1:].contiguous()

    @torch.no_grad()
    def see(self, row, h, pad, lg, made, drawn=None, lid=None, sense=None, sw=None, p_sw=None, free=None, far_x=None):
        if not self.ready:
            return Writer.see(self, row, h, pad, lg, made, drawn, lid)
        from couch.agent.one import pad32, probs
        m = torch.as_tensor(np.asarray(made, bool), device=self.dev)
        f = torch.as_tensor(np.asarray(free, bool), device=self.dev)
        psi = torch.zeros(self.n, self.nw, device=self.dev)
        psi[:, :NA] = (pad32(torch.as_tensor(pad, device=self.dev).long()[:, :1 + NB]) - probs(lg).float()) * m[:, None]
        psi[:, [STICK + int(j) for j in getattr(self.a, "pad_off", "").split(",") if j]] = 0.0
        psi[:, NA] = (torch.as_tensor(np.asarray(sw, np.float32), device=self.dev) - torch.as_tensor(np.asarray(p_sw, np.float32), device=self.dev)) * f
        lid = torch.as_tensor(np.zeros(self.n, np.int64) if lid is None else np.asarray(lid, np.int64), device=self.dev)
        self.buf.append((int(row), self.keys(h), psi, m, lid, f, None if far_x is None else far_x.half()))
        while len(self.buf) >= 2 and row - self.buf[0][0] >= self.a.write_keep:
            self.step()

    def step(self):
        (r0, (x0, a0), psi, m, lid0, f, fx0), (r1, (x1, _), _, _, lid1, _, fx1) = self.buf[0], self.buf[1]
        self.buf.popleft()
        g, live = self.g, (lid0 == lid1).float()[:, None]
        r = torch.as_tensor(sum((self.rew.pop(k, 0.0) for k in range(r0, r1)), np.zeros(self.n)), device=self.dev, dtype=torch.float32)
        one = torch.ones(self.n, 1, device=self.dev)
        c0, c1 = torch.cat([x0, one], -1), torch.cat([x1, one], -1) * live
        self.z = g * self.a.write_lam_v * self.z + c0
        self.Av += (self.z.T @ (c0 - g * c1)).double()
        self.bv += (self.z.T @ r).double()
        self.z = self.z * live
        lam = torch.where(m, float(self.a.write_lam), 1.0)
        self.E = g * lam[:, None, None] * self.E + psi[:, :, None] * a0[:, None, :]
        am = a0[m]
        self.Ga += (am.T @ am).double()
        self.Fa[:NA] += (psi[m, :NA] ** 2).sum(0).double()
        self.Fa[NA] += float((psi[:, NA] ** 2).sum())
        self.nc, self.ns = self.nc + int(m.sum()), self.ns + int(f.sum())
        E, mm, ff = (self.E[self.perm], m[self.perm], f[self.perm]) if self.a.write_shuffle else (self.E, m, f)
        rc = r
        if self.far is not None:
            v = self.far(torch.cat([fx0, fx1]))[:, self.far_gi]
            rc = r + g * v[self.n:] * live[:, 0] - v[:self.n]
            self.far_acc = [self.far_acc[0] + float(v[:self.n].sum()), self.far_acc[1] + float((v[:self.n] ** 2).sum()), self.far_acc[2] + float(rc.abs().sum()), self.far_acc[3] + self.n]
        elif not getattr(self.a, "far", ""):
            self.tq.append((E, g * c1 - c0))
            if len(self.tq) >= 4:
                self.flush_t()
        for k, i in enumerate(self.groups):
            self.Bc[k] += torch.einsum("bij,b->ij", E[i], rc[i]).double()
            self.ng[k] += int(mm[i].sum())
            self.ngs[k] += int(ff[i].sum())
        self.E = self.E * live[:, :, None]
        if self.a.write_long > 0:
            self.E2 = math.exp(-1.0 / self.a.write_long) * self.E2 + psi[:, :, None] * a0[:, None, :]
            E2 = self.E2[self.perm] if self.a.write_shuffle else self.E2
            for k, i in enumerate(self.groups):
                self.Bm[k] += torch.einsum("bij,b->ij", E2[i], r[i] - self.rbar).double()
            self.E2, self.rbar = self.E2 * live[:, :, None], 0.9999 * self.rbar + 0.0001 * float(r.mean())
        if self.a.write_life > 0:
            self.S += psi[:, :, None] * a0[:, None, :]
            self.R, self.cd, self.cf = self.R + r, self.cd + m.float(), self.cf + f.float()
            for i in torch.nonzero(lid0 != lid1)[:, 0].tolist():
                self.life(i)
        self.N += int(m.sum())
        self.rows += self.n
        self.lived += self.n
        self.stats["rows"], self.stats["decisions"] = self.lived, self.N

    def elite_from(self, pid, Be, ne):
        seen, n0 = self.elite_seen.get(int(pid), (torch.zeros_like(self.Be), 0))
        Be = Be.to(self.Be)
        if int(ne) > n0:
            self.elite_todo += Be - seen
            self.elite_n += int(ne) - n0
        self.elite_seen[int(pid)] = (Be.clone(), int(ne))

    def pooled(self, own, stale=120.0):
        pool = getattr(self.a, "pool", "")
        if not pool or self.a.pool_lead:
            self.elite_from(getattr(self.a, "pool_id", 0), self.Be, self.ne)
        if not pool:
            return own
        d, me = Path(pool), f"part_{int(self.a.pool_id)}.pt"
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f".{me}.tmp"
        torch.save({k: (v.float() if v.dim() > 1 else v).cpu() for k, v in own.items()} | {"time": time.time(), "elite": self.Be.float().cpu(), "ne": self.ne, "id": int(self.a.pool_id)}, tmp)
        tmp.replace(d / me)
        out, n = {k: v.clone() for k, v in own.items()}, 1
        for f in sorted(d.glob("part_*.pt")) if self.a.pool_lead else []:
            if f.name == me:
                continue
            try:
                q = torch.load(f, map_location=self.dev, weights_only=False)
            except Exception:
                continue
            if time.time() - float(q["time"]) <= stale:
                out = {k: torch.cat([out[k], q[k].to(out[k].dtype)]) for k in out}
                self.elite_from(q["id"], q["elite"], q["ne"])
                n += 1
        self.stats["pool"] = n
        return out

    def follow(self, xs):
        f = Path(self.a.pool) / "policy.pt"
        if not f.exists() or f.stat().st_mtime_ns == getattr(self, "policy_seen", None):
            return
        try:
            q = torch.load(f, map_location=self.dev, weights_only=False)
        except Exception:
            return
        self.policy_seen = f.stat().st_mtime_ns
        F, Fh = q["F"].to(self.dev), q["Fh"].to(self.dev)
        self.put(F, Fh)
        if len(xs):
            self.stats["logit_rms"] = round(float((xs @ F.T).pow(2).mean().sqrt()), 4)
        self.stats["steps"] += 1
        self.stats["policy_mark"] = round(float(F.abs().sum() + Fh.abs().sum()), 3)

    def flush_t(self):
        if self.tq:
            for k, i in enumerate(self.groups):
                self.T[k] += torch.einsum("bij,bk->ijk", torch.cat([e[i] for e, _ in self.tq]), torch.cat([v[i] for _, v in self.tq]))
            self.tq = []

    def life(self, i):
        ret, j = float(self.R[i]), int(self.perm[i]) if self.a.write_shuffle else i
        if float(self.cd[i]) >= self.life_min:
            if len(self.past) >= self.life_need:
                past = np.asarray(self.past)
                w = float(np.clip((ret - past.mean()) / max(float(past.std()), 1e-6), -3.0, 10.0))
                self.Bl[i % self.K] += (w * self.S[j]).double()
                self.nl[i % self.K] += float(self.cd[j])
                self.nls[i % self.K] += float(self.cf[j])
                self.stats["lives"] += 1
                if getattr(self.a, "write_elite", 0.0) > 0 and len(past) >= self.elite_need and ret - past.mean() >= self.a.write_elite * max(float(past.std()), self.a.write_elite_floor):
                    self.Be += self.S[j].double()
                    self.ne += 1
                    self.stats["elite"] = self.ne
            self.past.append(ret)
        self.S[i], self.R[i], self.cd[i], self.cf[i] = 0.0, 0.0, 0.0, 0.0

    @torch.no_grad()
    def solve(self):
        if not self.ready or self.rows < 100:
            return
        a, d = self.a, self.d
        self.flush_t()
        eye = lambda k: torch.eye(k, device=self.dev, dtype=torch.float64)
        self.w = torch.linalg.solve(self.Av + (1e-5 * self.rows + 10.0 * self.dc) * eye(self.dc), self.bv)
        self.net.fast_v = self.w.float().contiguous()
        ra, rv = math.exp(-a.write_every / a.write_window), math.exp(-a.write_every / a.write_window_v)
        xs = torch.cat([b[1][1][b[3]] for b in self.buf]) if self.buf else torch.zeros(0, self.da, device=self.dev)
        xt = torch.cat([b[1][1][b[5]] for b in list(self.buf)[-32:]]) if self.buf else xs
        if getattr(a, "far", ""):
            self.far_load()
            s0, s1, s2, k = self.far_acc
            if k:
                self.stats |= {"far_v": round(s0 / k, 5), "far_v_sd": round(max(s1 / k - (s0 / k) ** 2, 0.0) ** 0.5, 5), "far_td": round(s2 / k, 6)}
            self.far_acc = [0.0, 0.0, 0.0, 0]
        if len(xs):
            v = torch.cat([xs[:, :d], torch.ones(len(xs), 1, device=self.dev)], -1).double() @ self.w
            self.stats["v_sd"] = round(float(v.std()), 5) if len(xs) > 1 else 0.0
        pool, lead = getattr(a, "pool", ""), not getattr(a, "pool", "") or bool(a.pool_lead)
        own = None
        if pool or (a.write_step > 0 and len(xs) >= 32 and len(xt) >= 32):
            own = self.pooled({"td": self.Bc if getattr(a, "far", "") else self.Bc + torch.einsum("hijk,k->hij", self.T, self.w.float()).double(), "long": self.Bm, "life": self.Bl,
                               "ng": self.ng, "ngs": self.ngs, "nl": self.nl, "nls": self.nls})
        if pool and not lead:
            self.follow(xs)
        if lead and a.write_step > 0 and len(xs) >= 32 and len(xt) >= 32:
            if self.eig is None or self.stats["solves"] % int(a.write_eig) == 0:
                lam, Q = torch.linalg.eigh(self.Ga / max(self.nc, 1.0))
                self.eig = (lam.clamp(min=0.0), Q)
            lam, Q = self.eig
            den = torch.cat([self.Fa[:NA] / max(self.nc, 1.0), self.Fa[NA:] / max(self.ns, 1.0)]) + 0.01
            lim = a.write_step * (1.0 - ra)
            rc = math.exp(-a.write_every / a.write_agree) if a.write_agree > 0 else 0.0

            def blend(x, B, n, rows, key):
                ok = torch.nonzero(n >= a.write_min / len(n))[:, 0]
                if len(ok) < 2:
                    return torch.zeros(rows.stop - rows.start, self.da, device=self.dev), 0.0, 0.0
                P = (B[ok][:, rows] / n[ok][:, None, None].clamp(min=1.0)) @ Q
                XQ, scale, wk = x.double() @ Q, a.write / den[rows], n[ok] / n[ok].sum()
                up = torch.triu(torch.ones(len(ok), len(ok), dtype=torch.bool, device=self.dev), 1)
                best = None
                for rho in self.ridges:
                    Gp = P / (lam + rho)
                    U = (torch.einsum("se,kre->ksr", XQ, Gp) * scale).flatten(1)
                    Un = U / (U.norm(dim=1, keepdim=True) + 1e-12)
                    pr = (Un @ Un.T)[up]
                    now = float(pr.mean()) - (float(pr.std()) / len(pr) ** 0.5 if len(ok) > 2 else 0.0)
                    c = self.cbar[(key, rho)] = rc * self.cbar.get((key, rho), 0.0) + (1.0 - rc) * now
                    if best is None or c > best[0]:
                        best = (c, rho, Gp, U)
                c, rho, Gp, U = best
                rms = float(torch.einsum("k,ks->s", wk, U).pow(2).mean().sqrt())
                cp = max(0.0, c)
                keep = len(ok) * cp / (len(ok) * cp + 1.0 - cp) * min(1.0, lim / max(rms, 1e-12))
                self.stats[key + "_ridge"] = rho
                return ((torch.einsum("k,kre->re", wk, Gp) @ Q.T) * scale[:, None] * keep).float(), round(c, 4), round(rms * keep, 5)

            def capped(x, F):
                rms = float((x @ F.T).pow(2).mean().sqrt())
                return (F * (a.write_cap / rms) if rms > a.write_cap else F), round(min(rms, a.write_cap), 4)

            F, Fh = self.layer()
            for name, src, n, ns, on in (("agree", "td", "ng", "ngs", True), ("agree_long", "long", "ng", "ngs", a.write_long > 0), ("agree_life", "life", "nl", "nls", a.write_life > 0)):
                if on and float(own[n].sum()) >= a.write_min:
                    s1, self.stats[name], self.stats[{"agree": "step_rms", "agree_long": "long_rms", "agree_life": "life_rms"}[name]] = blend(xs, own[src], own[n], slice(0, NA), name)
                    h1, self.stats[name + "_tempo"], _ = blend(xt, own[src], own[ns], slice(NA, NA + 1), name + "_tempo")
                    F, Fh = F + s1, Fh + h1
            if self.elite_n:
                st = ((((self.elite_todo @ Q) / (lam + a.write_elite_ridge)) @ Q.T) * (a.write / den)[:, None]).float()
                size = a.write_elite_step * min(self.elite_n, 4)
                rms, hrms = float((xs @ st[:NA].T).pow(2).mean().sqrt()), float((xt @ st[NA:].T).pow(2).mean().sqrt())
                F, Fh = F + st[:NA] * (size / max(rms, 1e-12)), Fh + st[NA:] * min(size / max(rms, 1e-12), size / max(hrms, 1e-12))
                self.stats |= {"elite_used": self.stats.get("elite_used", 0) + self.elite_n, "elite_rms": round(size, 4)}
                self.elite_todo.zero_()
                self.elite_n = 0
            F, self.stats["logit_rms"] = capped(xs, F)
            Fh, self.stats["tempo_rms"] = capped(xt, Fh)
            self.put(F, Fh)
            self.stats |= {"fast_norm": round(float(F.norm()), 4), "steps": self.stats["steps"] + 1, "policy_mark": round(float(F.abs().sum() + Fh.abs().sum()), 3),
                           "bias_rms": round(float(F[:, -1].pow(2).mean().sqrt()), 4), "tempo_bias": round(float(Fh[0, -1]), 4)}
            if pool:
                tmp = Path(pool) / ".policy.tmp"
                torch.save({"F": F.cpu(), "Fh": Fh.cpu()}, tmp)
                tmp.replace(Path(pool) / "policy.pt")
        for k in ("Bc", "T", "Fa", "Ga", "ng", "ngs", "Bl", "nl", "nls", "Bm"):
            getattr(self, k).mul_(ra)
        self.Av.mul_(rv)
        self.bv.mul_(rv)
        self.nc, self.ns, self.rows = self.nc * ra, self.ns * ra, self.rows * rv
        self.stats["solves"] += 1
        self.stats["window"], self.stats["groups"] = int(float(self.ng.sum())), self.K

    def save(self, path):
        self.flush_t()
        torch.save({k: getattr(self, k).cpu() for k in ("Av", "bv", "Ga", "Fa", "Bc", "T", "w", "ng", "ngs", "Bl", "nl", "nls", "Bm", "Be")}
                   | {"N": self.N, "rows": self.rows, "lived": self.lived, "nc": self.nc, "ns": self.ns, "past": list(self.past), "rbar": self.rbar, "cbar": self.cbar, "ne": self.ne, "bout": True, "stats": self.stats}, path)


TEMPER = (("kappa", "log", 0.5, 8.0), ("still", "logit", 0.02, 0.8), ("cdmg", "log", 0.02, 0.5), ("plan_death_cost", "log", 0.1, 5.0), ("tail", "add", 0, 8),
          ("q_mix", "logit", 0.05, 0.95), ("q_temp", "log", 0.05, 1.0), ("pw", "log", 0.2, 5.0), ("opt", "add", -1.0, 1.0), ("win_ev", "logit", 0.3, 0.99),
          ("practise", "log", 5.0, 120.0), ("moved", "log", 0.5, 8.0), ("try_p", "logit", 0.05, 0.98))
NT = len(TEMPER)


def knobs(a, T, s):
    out = {}
    for j, (k, kind, lo, hi) in enumerate(TEMPER):
        base, x = float(getattr(a, k)), np.asarray(T, np.float64)[:, j] * s
        if kind == "log":
            v = base * np.exp(x)
        elif kind == "logit":
            b = min(max(base, 1e-4), 1 - 1e-4)
            v = 1.0 / (1.0 + np.exp(-(np.log(b / (1 - b)) + x)))
        else:
            v = base + x * (3.0 if k == "tail" else 1.4)
        v = np.clip(v, lo, hi)
        out[k] = np.rint(v).astype(np.int64) if k == "tail" else v
    return out


class Population:
    def __init__(self, a, n, D, dev):
        from couch.agent.one import NQ
        self.a, self.n, self.D, self.dev, self.r, self.k = a, n, D, dev, a.genomes, a.pop_proc
        self.dir = Path(a.pop_dir) if a.pop_dir else None
        self.rng = np.random.default_rng(a.seed + 101)
        self.V, self.U = torch.zeros(n, D, self.r, device=dev), torch.zeros(n, NA, self.r, device=dev)
        self.Q = torch.zeros(n, NQ + 1, self.r, device=dev)
        self.id, self.parent, self.root = np.zeros(n, np.int64), np.full(n, -1, np.int64), np.zeros(n, np.int64)
        self.born, self.age0, self.stars, self.seq, self.t = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64), 0, 0
        self.births, self.log = 0, []
        self.T = np.zeros((n, NT))
        src = Path(a.pop_from) if a.pop_from else (self.dir / f"state_{self.k}.pt" if self.dir and (self.dir / f"state_{self.k}.pt").exists() else None)
        if src is not None:
            self.load(src, a.pop_offset if a.pop_from else 0)
        else:
            for i in range(n):
                self.fresh(i)
        if self.dir:
            (self.dir / "births" / f"p{self.k}" / "applied").mkdir(parents=True, exist_ok=True)
            self.dump()

    def new_id(self):
        self.seq += 1
        return (int(self.a.seed) * 100 + self.k) * 10 ** 7 + self.seq

    def gene(self):
        a, r = self.a, self.r
        v = self.rng.standard_normal(self.D)
        u = self.rng.standard_normal(NA) * a.genome_scale / r ** 0.5
        q = self.rng.standard_normal(self.Q.shape[1]) * a.genome_qscale / r ** 0.5
        return [torch.as_tensor(x, dtype=torch.float32, device=self.dev) for x in (v, u, q)]

    def fresh(self, i):
        for j in range(self.r):
            self.V[i, :, j], self.U[i, :, j], self.Q[i, :, j] = self.gene()
        self.T[i] = self.rng.standard_normal(NT) if getattr(self.a, "temper", 0.0) > 0 else 0.0
        self.id[i], self.parent[i], self.root[i] = (x := self.new_id()), -1, x
        self.born[i], self.age0[i], self.stars[i] = self.t, 0, 0

    def age(self, i=None):
        g = self.t - self.born + self.age0
        return g if i is None else int(g[i])

    def fitness(self):
        return self.stars / np.maximum(self.age() / 36000.0, 1.0)

    def knobs(self):
        return knobs(self.a, self.T, self.a.temper) if getattr(self.a, "temper", 0.0) > 0 else None

    def g(self, idx=None):
        if idx is None:
            return self.V, self.U, self.Q
        return self.V[idx], self.U[idx], self.Q[idx]

    def qbias(self, net, h, idx):
        from couch.agent.one import gene_out
        v, _, q = self.g(idx)
        return gene_out(net.fast_x(h), v, q).float().cpu().numpy()

    def table(self):
        rows = [(float(f), -int(g), self.k, i) for i, (f, g) in enumerate(zip(self.fitness(), self.age()))]
        for path in sorted(self.dir.glob("state_*.pt")) if self.dir else []:
            k = int(path.stem.split("_")[1])
            if k == self.k:
                continue
            try:
                st = torch.load(path, map_location="cpu", weights_only=False)
            except Exception:
                continue
            fit = st["stars"] / np.maximum(st["age"] / 36000.0, 1.0)
            rows += [(float(f), -int(g), k, i) for i, (f, g) in enumerate(zip(fit, st["age"]))]
        return rows

    def remote(self, k, i):
        st = torch.load(self.dir / f"state_{k}.pt", map_location="cpu", weights_only=False)
        T = np.asarray(st["T"][i]) if "T" in st else np.zeros(NT)
        return st["V"][i].float(), st["U"][i].float(), st["Q"][i].float(), int(st["id"][i]), int(st["root"][i]), T

    def on_star(self, i, t, run):
        self.t = t
        self.stars[i] += 1
        row = {"kind": "pop_star", "tick": int(t), "body": int(i), "id": int(self.id[i]), "root": int(self.root[i]), "stars": int(self.stars[i]), "age_h": round(self.age(i) / 36000, 3)}
        jsonl(run / "events.jsonl", row)
        if self.a.breed <= 0:
            return
        rows = self.table()
        src = (self.k, int(i))
        if self.a.breed_shuffle:
            others = [(k, j) for _, _, k, j in rows if (k, j) != src]
            src = others[int(self.rng.integers(len(others)))]
        minage = self.a.breed_min_age * 36000
        cand = sorted(r for r in rows if -r[1] >= minage and (r[2], r[3]) != (self.k, int(i)) and (r[2], r[3]) != src)
        if src[0] == self.k:
            gv, gu, gq, pid, proot, gt = self.V[src[1]].cpu(), self.U[src[1]].cpu(), self.Q[src[1]].cpu(), int(self.id[src[1]]), int(self.root[src[1]]), self.T[src[1]].copy()
        else:
            gv, gu, gq, pid, proot, gt = self.remote(*src)
        for f_, g_, k, j in cand[:self.a.breed]:
            b = {"target": int(j), "V": gv, "U": gu, "Q": gq, "T": gt, "parent": pid, "root": proot, "src": list(src), "star_by": [self.k, int(i)], "tick_src": int(t),
                 "why": "shuffle" if self.a.breed_shuffle else "star"}
            if k == self.k:
                self.apply(b, run)
            else:
                d = self.dir / "births" / f"p{k}"
                tmp = d / f".{self.k}_{t}_{j}.tmp"
                torch.save(b, tmp)
                tmp.rename(d / f"{self.k}_{t}_{j}_{self.rng.integers(1 << 30)}.pt")
        self.dump()

    def apply(self, b, run):
        j = int(b["target"])
        if self.age(j) < self.a.breed_min_age * 36000:
            fit, age = self.fitness(), self.age()
            ok = np.flatnonzero(age >= self.a.breed_min_age * 36000)
            if not len(ok):
                return
            j = int(ok[np.lexsort((-age[ok], fit[ok]))[0]])
        v, u, q = b["V"].float().to(self.dev), b["U"].float().to(self.dev), b["Q"].float().to(self.dev)
        for c in range(self.r):
            if self.rng.random() < self.a.mutate:
                v[:, c], u[:, c], q[:, c] = self.gene()
            else:
                v[:, c] += self.a.jitter * torch.as_tensor(self.rng.standard_normal(self.D), dtype=torch.float32, device=self.dev)
                u[:, c] += self.a.jitter * float(u[:, c].std()) * torch.as_tensor(self.rng.standard_normal(u.shape[0]), dtype=torch.float32, device=self.dev)
                q[:, c] += self.a.jitter * float(q[:, c].std()) * torch.as_tensor(self.rng.standard_normal(q.shape[0]), dtype=torch.float32, device=self.dev)
        old = int(self.id[j])
        gt = np.array(b["T"], np.float64) if "T" in b else np.zeros(NT)
        if getattr(self.a, "temper", 0.0) > 0:
            new = self.rng.random(NT) < self.a.mutate
            gt = np.where(new, self.rng.standard_normal(NT), gt + self.a.temper_jitter * self.rng.standard_normal(NT))
        self.T[j] = gt
        self.V[j], self.U[j], self.Q[j] = v, u, q
        self.id[j], self.parent[j], self.root[j] = self.new_id(), int(b["parent"]), int(b["root"])
        self.born[j], self.age0[j], self.stars[j] = self.t, 0, 0
        self.births += 1
        jsonl(run / "events.jsonl", {"kind": "birth", "tick": int(self.t), "body": j, "id": int(self.id[j]), "replaced": old, "parent": int(b["parent"]), "root": int(b["root"]),
                                     "src": b["src"], "star_by": b["star_by"], "why": b["why"]})

    def poll(self, t, run):
        self.t = t
        if not self.dir:
            return
        d = self.dir / "births" / f"p{self.k}"
        for path in sorted(d.glob("*.pt")):
            try:
                b = torch.load(path, map_location="cpu", weights_only=False)
            except Exception:
                continue
            self.apply(b, run)
            path.rename(d / "applied" / path.name)

    def state(self):
        return {"V": self.V.cpu(), "U": self.U.cpu(), "Q": self.Q.cpu(), "T": self.T.copy(), "id": self.id.copy(), "parent": self.parent.copy(), "root": self.root.copy(),
                "stars": self.stars.copy(), "age": self.age().copy(), "proc": self.k, "n": self.n, "t": int(self.t), "r": self.r, "D": self.D,
                "scale": self.a.genome_scale, "qscale": self.a.genome_qscale, "temper": getattr(self.a, "temper", 0.0),
                "K": None if self.knobs() is None else np.stack([np.asarray(v, np.float64) for v in self.knobs().values()], 1)}

    def dump(self):
        if self.dir:
            atomic(lambda q: torch.save(self.state(), q), self.dir / f"state_{self.k}.pt")

    def save(self, path):
        torch.save(self.state(), path)

    def load(self, path, offset=0):
        files = sorted(Path(path).glob("state_*.pt"), key=lambda q: int(q.stem.split("_")[1])) if Path(path).is_dir() else [Path(path)]
        sts = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
        cat = lambda key: np.concatenate([np.asarray(st[key]) for st in sts]) if not torch.is_tensor(sts[0][key]) else torch.cat([st[key] for st in sts])
        V, U, Q = cat("V"), cat("U"), cat("Q")
        assert V.shape[1] == self.D and V.shape[2] == self.r, f"population {path} has genomes {tuple(V.shape[1:])}, this net needs ({self.D}, {self.r})"
        N = V.shape[0]
        pick = (offset + np.arange(self.n)) % N
        self.V, self.U, self.Q = V[pick].float().to(self.dev), U[pick].float().to(self.dev), Q[pick].float().to(self.dev)
        self.id, self.parent, self.root = cat("id")[pick], cat("parent")[pick], cat("root")[pick]
        self.stars, self.age0, self.born = cat("stars")[pick], cat("age")[pick], np.zeros(self.n, np.int64)
        self.T = np.concatenate([np.asarray(st["T"]) if "T" in st else np.zeros((len(st["id"]), NT)) for st in sts])[pick].astype(np.float64)
        self.seq = int(max(int(x) % 10 ** 7 for x in self.id)) + 1

    def stats(self):
        age, roots = self.age() / 36000, collections.Counter(self.root.tolist())
        return {"births": self.births, "stars": int(self.stars.sum()), "roots": len(roots), "top_root": roots.most_common(1)[0][1], "age_h_mean": round(float(age.mean()), 3),
                "age_h_min": round(float(age.min()), 3), "with_star": int((self.stars > 0).sum())}


class History:
    def __init__(self, run, n, d, ticks, seed, extra=2):
        self.dir, self.W, self.n, self.extra = Path(run) / "star_windows", int(ticks), n, extra
        self.h, self.a = np.zeros((self.W, n, d), np.float16), np.zeros((self.W, n, 1 + NB), np.uint8)
        self.lid, self.lit = np.zeros((self.W, n), np.int32), np.zeros((self.W, n), bool)
        self.t, self.rng, self.threads, self.dumps = 0, np.random.default_rng(seed + 202), [], 0

    def add(self, h, pad, lid, lit):
        k = self.t % self.W
        self.h[k], self.a[k], self.lid[k], self.lit[k] = h, pad, lid, lit
        self.t += 1

    def window(self, body):
        m = min(self.t, self.W)
        idx = np.arange(self.t - m, self.t) % self.W
        others = self.rng.choice(np.delete(np.arange(self.n), body), size=min(self.extra, self.n - 1), replace=False)
        bodies = np.r_[int(body), others].astype(np.int64)
        sel = np.ix_(idx, bodies)
        return {"h": self.h[sel], "a": self.a[sel], "lid": self.lid[sel], "lit": self.lit[sel], "ticks": np.arange(self.t - m, self.t), "bodies": bodies}

    def dump(self, body, t, at):
        try:
            data = self.window(body) | {"t": int(t), "at": int(at)}
            self.dir.mkdir(parents=True, exist_ok=True)
            th = threading.Thread(target=np.savez, args=(self.dir / f"w{int(t):08d}_b{int(body)}.npz",), kwargs=data, daemon=True)
            th.start()
            self.threads, self.dumps = [x for x in self.threads if x.is_alive()] + [th], self.dumps + 1
        except Exception as e:
            print(json.dumps({"star_window_failed": repr(e)}), flush=True)

    def close(self):
        for th in self.threads:
            th.join(120)


class Precursor:
    def __init__(self, path, n, dev, beta, gamma, yoke=0, seed=0, rand=0):
        st = torch.load(path, map_location=dev, weights_only=False)
        self.w, self.b, self.beta, self.g = st["w"].to(dev).float(), float(st["b"]), float(beta), float(gamma)
        if rand:
            self.w = self.w[torch.randperm(len(self.w), generator=torch.Generator().manual_seed(seed + 404)).to(dev)]
        self.prev, self.lid = np.full(n, np.nan), np.full(n, -1, np.int64)
        self.mu = self.var = None
        self.seen = 0
        rng, self.perm = np.random.default_rng(seed + 303), None
        if yoke and n > 1:
            self.perm = rng.permutation(n)
            while (self.perm == np.arange(n)).any():
                self.perm = rng.permutation(n)

    def __call__(self, net, h, lid, lit):
        with torch.no_grad(), torch.autocast(h.device.type, enabled=False):
            phi = (net.fast_x(h.float()).float() @ self.w + self.b).clamp(0.0, 1.0).cpu().numpy().astype(np.float64)
        lid, lit = np.asarray(lid, np.int64), np.asarray(lit, bool)
        same = (lid == self.lid) & lit & np.isfinite(self.prev)
        pay = np.where(same, self.beta * (self.g * phi - np.nan_to_num(self.prev)), 0.0)
        self.prev, self.lid = np.where(lit, phi, np.nan), lid.copy()
        return phi, (pay if self.perm is None else pay[self.perm])

    def reward(self, phi, lit, k, warm=3000):
        m = np.asarray(lit, bool)
        if m.any():
            self.seen += 1
            x = phi[m]
            self.mu = float(x.mean()) if self.mu is None else 0.999 * self.mu + 0.001 * float(x.mean())
            v = float(((x - self.mu) ** 2).mean())
            self.var = v if self.var is None else 0.999 * self.var + 0.001 * v
        if self.mu is None or self.seen < warm:
            return np.zeros(len(phi))
        return np.where(m, k * (phi - self.mu) / np.sqrt(max(self.var, 1e-8)), 0.0)


class Novelty:
    def __init__(self, n, dev, cap=65536, k=16, every=10, seed=0, yoke=0, scale=10.0, floor=0.0, top=1.0):
        self.n, self.dev, self.cap, self.k, self.every, self.scale, self.floor, self.top = n, dev, cap, k, every, scale, floor, top
        self.R, self.m, self.seen, self.raw = None, 0, 0, collections.deque(maxlen=20000)
        self.lo, self.hi, self.rng, self.perm = None, None, np.random.default_rng(seed + 505), None
        if yoke and n > 1:
            self.perm = self.rng.permutation(n)
            while (self.perm == np.arange(n)).any():
                self.perm = self.rng.permutation(n)

    def add(self, x):
        for v in x:
            self.seen += 1
            j = self.m if self.m < self.cap else int(self.rng.integers(self.cap)) if self.rng.random() < max(self.cap / self.seen, self.floor) else self.cap
            if j < self.cap:
                self.R[j] = v
                self.m = max(self.m, j + 1)

    @torch.no_grad()
    def __call__(self, e, lit, t):
        lit = np.asarray(lit, bool)
        e = e.float()
        if self.R is None:
            self.R = torch.zeros(self.cap, e.shape[1], device=e.device)
        out = np.zeros(len(e))
        if self.m >= 4 * self.k:
            raw = (1.0 - (e @ self.R[:self.m].T).topk(self.k, -1).values.mean(-1)).cpu().numpy()
            self.raw.extend(raw[lit].tolist())
            if self.lo is None or t % 100 == 0:
                self.lo, self.hi = np.quantile(np.asarray(self.raw), [0.01, 0.99])
            out = self.scale * np.clip((raw - self.lo) / max(self.hi - self.lo, 1e-6), 0.0, self.top)
        if t % self.every == 0 and lit.any():
            self.add(e[torch.as_tensor(np.flatnonzero(lit), device=e.device)])
        out = np.where(lit, out, 0.0)
        return out if self.perm is None else out[self.perm]

    def reward(self, v, lit, k, warm=3000):
        m = np.asarray(lit, bool)
        if m.any():
            self.paid_t = getattr(self, "paid_t", 0) + 1
            x = v[m]
            self.mu = float(x.mean()) if getattr(self, "mu", None) is None else 0.999 * self.mu + 0.001 * float(x.mean())
            var = float(((x - self.mu) ** 2).mean())
            self.var = var if getattr(self, "var", None) is None else 0.999 * self.var + 0.001 * var
        if getattr(self, "mu", None) is None or self.paid_t < warm:
            return np.zeros(len(v))
        return np.where(m, k * (v - self.mu) / np.sqrt(max(self.var, 1e-8)), 0.0)

    def save(self, path):
        if self.R is not None:
            torch.save({"R": self.R[:self.m].half().cpu(), "seen": self.seen, "raw": list(self.raw)}, path)

    def load(self, path, dev):
        st = torch.load(path, map_location="cpu", weights_only=False)
        R = st["R"].float()
        self.R = torch.zeros(self.cap, R.shape[1], device=dev)
        self.m = min(len(R), self.cap)
        self.R[:self.m] = R[:self.m].to(dev)
        self.seen, self.raw = max(int(st["seen"]), self.m), collections.deque(st["raw"], maxlen=20000)


class Telem:
    COLS = ("level", "pos", "health", "action", "stars")

    def __init__(self, run):
        self.dir, self.rows, self.k0 = Path(run) / "telem", [], 0
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, tel):
        if not self.rows:
            self.k0 = t
        self.rows.append((tel["level"].astype(np.int16), np.stack([tel["x"], tel["y"], tel["z"]], 1).astype(np.float32), tel["health"].astype(np.int16),
                          tel["action"].astype(np.uint32), tel["stars"].astype(np.int16)))
        if len(self.rows) >= 600:
            self.flush()

    def flush(self):
        if self.rows:
            np.savez(self.dir / f"t{self.k0:08d}.npz", **{c: np.stack([r[j] for r in self.rows]) for j, c in enumerate(self.COLS)})
            self.rows = []


class Archive:
    def __init__(self, run, every=1000, size=96):
        self.dir, self.every, self.buf, self.t0, self.threads, self.size = Path(run) / "archive", every if size else 100, [], 0, [], size
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, frames, act, lives, first):
        import cv2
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
                 first=np.stack([r[3] for r in buf]), n=len(buf[0][0]))

    def close(self):
        self.flush()
        for th in self.threads:
            th.join()


def pick_reviews(cand, spans, k, rng):
    sp = [spans.get((q[0], q[1]), (0, 0, -1e9, "", -1e9, 0)) for q in cand]
    claim = np.array([x[4] if len(x) > 4 else x[2] for x in sp])
    new = np.array([x[5] if len(x) > 5 else 0 for x in sp])
    order = np.argsort(-claim, kind="stable")
    hot = [cand[j] for j in order[:k // 2]]
    nov = [cand[j] for j in sorted(order[k // 2:], key=lambda j: -new[j])[:k // 4] if new[j] > 0]
    rest = [q for q in cand if q not in hot and q not in nov]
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


class OwnRecord:
    def __init__(self, n):
        self.peak = np.full(n, -np.inf)

    def __call__(self, phis, lit, born):
        self.peak[np.asarray(born, bool)] = -np.inf
        up = np.asarray(lit, bool) & (phis > self.peak)
        gain = np.where(up & np.isfinite(self.peak), phis - self.peak, 0.0)
        self.peak = np.where(up, phis, self.peak)
        return gain

    def state(self):
        return np.where(np.isfinite(self.peak), self.peak, 0.0).astype(np.float32)


class Fresh:
    def __init__(self, n, cap=600, k=4, every=10):
        self.mem, self.cnt, self.cap, self.k, self.every = None, np.zeros(n, np.int64), cap, k, every

    @torch.no_grad()
    def __call__(self, e, lit, born, t):
        e, lit = e.float(), np.asarray(lit, bool)
        if self.mem is None:
            self.mem = torch.zeros(len(e), self.cap, e.shape[1], device=e.device)
        self.cnt[np.asarray(born, bool)] = 0
        have = torch.as_tensor(np.minimum(self.cnt, self.cap), device=e.device)
        sims = torch.einsum("nd,ncd->nc", e, self.mem).masked_fill(torch.arange(self.cap, device=e.device)[None] >= have[:, None], -2.0)
        near = sims.topk(self.k, -1).values.mean(-1).cpu().numpy()
        out = np.where(self.cnt >= self.k, np.clip(1.0 - near, 0.0, 2.0), 1.0)
        if t % self.every == 0 and lit.any():
            i = np.flatnonzero(lit)
            self.mem[torch.as_tensor(i, device=e.device), torch.as_tensor(self.cnt[i] % self.cap, device=e.device)] = e[torch.as_tensor(i, device=e.device)]
            self.cnt[i] += 1
        return np.where(lit, out, 0.0).astype(np.float32)


class Nodes:
    def __init__(self, n, cap=8192, same=0.8, every=10):
        self.E, self.N, self.m, self.cap, self.same, self.every = None, None, 0, cap, same, every
        self.seen, self.made, self.paid = np.zeros((n, cap), bool), 0, 0.0

    @torch.no_grad()
    def __call__(self, e, lit, born, t):
        out, lit = np.zeros(len(e), np.float32), np.asarray(lit, bool)
        self.seen[np.asarray(born, bool)] = False
        if t % self.every or not lit.any():
            return out
        e = e.float()
        if self.E is None:
            self.E, self.N = torch.zeros(self.cap, e.shape[1], device=e.device), np.zeros(self.cap)
        for i in np.flatnonzero(lit):
            s, j = (self.E[:self.m] @ e[i]).max(0) if self.m else (-1.0, 0)
            j = int(j)
            if float(s) < self.same and self.m < self.cap:
                j, self.m, self.made = self.m, self.m + 1, self.made + 1
                self.E[j] = e[i]
            self.N[j] += 1
            if not self.seen[i, j]:
                self.seen[i, j] = True
                out[i] = self.N[j] ** -0.5
        self.paid += float(out.sum())
        return out

    def save(self, path):
        torch.save({"E": None if self.E is None else self.E[:self.m].half().cpu(), "N": None if self.N is None else self.N[:self.m].copy()}, path)


class StarSense:
    def __init__(self, key, n, dev, q=0.995, hold=20, win=8, need=5, near=2.0):
        self.key, self.n, self.q, self.hold = torch.nn.functional.normalize(key.float().to(dev), dim=-1), n, q, hold
        self.ema, self.seen, self.thr = None, collections.deque(maxlen=20000), float("inf")
        self.last, self.rc = np.full(n, -10 ** 9), np.zeros((n, 2))
        self.need, self.near = need, near
        self.hits, self.where = np.zeros((win, n), bool), np.zeros((win, n, 2))
        self.bank, self.bank_tb = torch.zeros(0, self.key.shape[1], device=dev), np.zeros((0, 2), np.int64)
        self.f, self.chasing = torch.zeros(n, self.key.shape[1], device=dev), np.zeros(n, bool)

    def habituated(self, x):
        if len(self.bank) < 5:
            return torch.zeros(x.shape[:-1], device=x.device)
        return torch.cat([(x[i:i + 4] @ self.bank.T).topk(5, -1).values.mean(-1) for i in range(0, len(x), 4)])

    def rewarded(self, i, since):
        keep = ~((self.bank_tb[:, 1] == i) & (self.bank_tb[:, 0] >= since))
        self.bank, self.bank_tb = self.bank[torch.as_tensor(keep, device=self.bank.device)], self.bank_tb[keep]

    @torch.no_grad()
    def __call__(self, patches, t, lit):
        x = torch.nn.functional.normalize(patches.float(), dim=-1)
        s = (x @ self.key.T).max(-1).values
        dull = self.habituated(x) > s
        for i in np.flatnonzero(self.chasing & (t - self.last > self.hold)):
            self.chasing[i] = False
            self.bank = torch.cat([self.bank, self.f[i:i + 1]])[-2048:]
            self.bank_tb = np.concatenate([self.bank_tb, [[t, i]]])[-2048:]
        on = torch.as_tensor(np.asarray(lit, bool), device=s.device)
        if on.any():
            m = s[on].mean(0)
            self.ema = m if self.ema is None else 0.998 * self.ema + 0.002 * m
        if self.ema is None:
            return np.zeros(self.n, bool)
        v, j = (s - self.ema).masked_fill(dull, -1.0).max(-1)
        v, j = v.cpu().numpy(), j.cpu().numpy()
        self.v = v
        self.seen.extend(v[np.asarray(lit, bool)].tolist())
        if t % 100 == 0 and len(self.seen) >= 2000:
            self.thr = float(np.quantile(np.asarray(self.seen), self.q))
        hit = np.asarray(lit, bool) & (v > self.thr)
        rc = np.stack(divmod(j, 20), -1).astype(float)
        self.hits, self.where = np.roll(self.hits, 1, 0), np.roll(self.where, 1, 0)
        self.hits[0], self.where[0] = hit, rc
        same = self.hits & (np.abs(self.where - rc[None]).max(-1) <= self.near)
        fire = hit & (same.sum(0) >= self.need)
        self.last[fire] = t
        self.rc[fire] = rc[fire]
        if fire.any():
            idx = torch.as_tensor(np.flatnonzero(fire), device=x.device)
            self.f[idx] = x[idx, torch.as_tensor(j[fire], device=x.device)]
            self.chasing[fire] = True
        return fire

    def active(self, t):
        return t - self.last <= self.hold

    def features(self, t, scale=20.0):
        on = np.flatnonzero(self.active(t))
        f = np.zeros((self.n, KSENSE), np.float32)
        cell = (np.clip(self.rc[:, 0], 0, 14) // 5 * 4 + np.clip(self.rc[:, 1], 0, 19) // 5).astype(int)
        f[on, cell[on]] = scale
        f[on, KSENSE - 1] = scale
        return f

    def cells(self, centre=(7.5, 9.5)):
        dx, dy = self.rc[:, 1] - centre[1], centre[0] - self.rc[:, 0]
        r = np.hypot(dx, dy) + 1e-9
        i = np.where(np.abs(dx / r) > 0.38, 2 * np.sign(dx), 0)
        j = np.where(np.abs(dy / r) > 0.38, 2 * np.sign(dy), 0)
        j = np.where((i == 0) & (j == 0), 2, j)
        return (12 + i + 5 * j).astype(np.uint8)


class Dump:
    def __init__(self, run, stride=3, every=1000):
        self.dir, self.stride, self.every, self.rows, self.toks, self.pays, self.t0, self.threads = Path(run) / "dump", stride, every, [], [], [], 0, []
        self.dir.mkdir(parents=True, exist_ok=True)

    def pay(self, row, i, v, kind):
        self.pays.append((int(row), int(i), float(v), int(kind)))

    def add(self, t, tok, h, pad, lid, lit, first, sc, phi, phis, fresh, peak):
        if not self.rows:
            self.t0 = t
        if self.stride > 0 and (t - self.t0) % self.stride == 0:
            self.toks.append(tok.copy())
        self.rows.append((h.astype(np.float16), pad.astype(np.uint8), np.asarray(lid, np.int32).copy(), np.asarray(lit, bool).copy(), np.asarray(first, bool).copy(), sc.astype(np.float16),
                          np.asarray(phi, np.float32).copy(), np.asarray(phis, np.float32).copy(), np.asarray(fresh, bool).copy(), np.asarray(peak, np.float32).copy()))
        if len(self.rows) >= self.every:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        rows, toks, pays, t0 = self.rows, self.toks, self.pays, self.t0
        self.rows, self.toks, self.pays = [], [], []
        th = threading.Thread(target=self._write, args=(rows, toks, pays, t0), daemon=True)
        th.start()
        self.threads = [x for x in self.threads if x.is_alive()] + [th]

    def _write(self, rows, toks, pays, t0):
        cols = ("h", "pad", "lid", "lit", "first", "sc", "phi", "phis", "fresh", "peak")
        tmp = self.dir / f".d{t0:08d}.tmp.npz"
        np.savez(tmp, tok=np.stack(toks) if toks else np.zeros(0, np.int8), stride=self.stride, pay=np.asarray(pays, np.float64).reshape(-1, 4), **{c: np.stack([r[j] for r in rows]) for j, c in enumerate(cols)})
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

    def end(self, i, t, why, lay=0):
        jsonl(self.path, {"body": int(i), "life": int(self.lid[i]), "start": int(self.start[i]), "end": int(t), "why": why, "paid": round(float(self.paid[i]), 4), "coins": int(self.coins[i]),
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
        return np.array([self.votes.get(tuple(sorted(self.held_names.get(i, []))), self.cur_mile) for i in range(self.lives.n)])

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
        return [x for x in rub if not any(same_star(x.get("star"), q) for q in mine)] or rub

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

    def vote(self, held=(), need=3):
        star_of = lambda m: (self.rank(m)[0] or ("?",))[0]
        hist = [(m, q) for m, q, h in self.mile_hist if h in (-1, len(held)) and not any(same_star(star_of(m), s) for s in held)][-24:]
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
            if self.cur[i] >= 0:
                why = self.lives.spans.get((int(i), int(self.cur[i])), (0, 0, 0, ""))[3]
                self.queue.append((int(i), int(self.cur[i]), int(self.born[i]), int(t - 1), max(0, int(self.held(i)) - (why == "star"))))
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
            if w is not None and w < self.s2.max_weekly:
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
        hot, nov, pick = pick_reviews(cand, self.lives.spans, self.a.judge_review, self.rng)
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
                    self.named(i, self.star_of(ans.get("took"), self.plan_for(i, p["held"]) or []), int(p["held"]))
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
        text = game_zoom_events_prompt(self.brief, p["held"], len(zk), (zk[-1] - zk[0]) / 10, self.plan_for(i, p["held"]) or [], near(zk[0]), near(zk[-1]))
        schema = ZOOM_EVENTS
        if p.get("star"):
            text = text.rsplit(" Answer with JSON:", 1)[0] + (" Mario touches a star in these frames. Say which star it is, as \"took\": its letter in the list of stars above. Answer with JSON: "
                                                              "{\"frames\": [{\"n\": <frame number>, \"place\": \"<a few words>\", \"progress\": <0-100>}, ...], \"events\": [{\"n\": <frame number>, "
                                                              "\"what\": \"<a few words>\"}, ...], \"took\": \"<letter>\"}, one frames entry per frame, in order.")
            schema = {"type": "object", "properties": dict(ZOOM_EVENTS["properties"], took={"type": "string"}), "required": ZOOM_EVENTS["required"] + ["took"], "additionalProperties": False}
        self.pending.append({"key": key, "kind": "zoom", "body": i, "life": life, "born": born, "end": end, "ticks": zk, "row_off": p["row_off"], "bar": zbar,
                             "lo": zk[0] + p["row_off"], "hi": zk[-1] + p["row_off"], "jlo": lo, "jhi": hi, "star": p["star"], "coarse": p["coarse"], "mile": p.get("mile", -1),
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
    if np.all(np.asarray(p) <= 0):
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
    net.train()
    th = TwoHot().to(dev)
    if getattr(a, "train_only", ""):
        for name, p_ in net.named_parameters():
            p_.requires_grad_(name.startswith(tuple(a.train_only.split(","))))
    params = [p_ for p_ in net.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01, eps=1e-6)
    if s.get("opt") and s.get("kind") == "one" and s.get("live") and len(s["opt"]["param_groups"][0]["params"]) == len(params):
        opt.load_state_dict(s["opt"])
        for g in opt.param_groups:
            g["lr"] = a.lr
    updates = int(s.get("updates", 0))
    u0, rows0 = updates, ring.t
    rng = np.random.default_rng([a.seed, 13])
    w = weights_for(a)
    save = lambda path, full=False: publish({"kind": "one", "live": True, "cfg": net.cfg, "net": net.state_dict(), "updates": updates} | ({"opt": opt.state_dict()} if full else {}), path)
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
        with torch.autocast("cuda", torch.bfloat16):
            loss, st = train_loss(net, th, bt, a.P, w, S=a.S, KD=a.KD, pi_on=updates - u0 >= a.pi_warm)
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


def play(a):
    from couch.agent.one import EFF, MOVE, NA as NA_, OWN, Cache, keep, Frontier, Health, Pain, Ring, gene_out, move_name, move_prior, move_quick, move_still, pick_move, plan, probs, q_ready, reach, sample, schedules, step
    norm = torch.nn.functional.normalize
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    for name in ("STOP", "STOP_LEARN"):
        (run / name).unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: (run / "STOP").touch())
    n, dev = a.envs, torch.device(a.device)
    learn = not a.frozen
    if a.frozen and (a.resume_from or a.places_from or a.pay_from):
        raise SystemExit("a frozen read starts from the weights alone (H7): no --resume-from, --places-from or --pay-from")
    rng = np.random.default_rng(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    net, s0 = load_net(a.ckpt, dev)
    th = TwoHot().to(dev)
    ring = Ring(a.cap if learn else n * 512, n)
    if a.bout > 0 and a.plan != "off":
        raise SystemExit("--bout holds the policy's own pads: run it with --plan off")
    writer = (Bouts if a.bout > 0 else Writer)(net, n, dev, a) if a.write > 0 else None
    if writer is not None:
        paid_ = ring.reward

        def written(row, i, v, death=False, counter=False):
            writer.outcome(row, i, v, death, counter)
            return paid_(row, i, v, death=death, counter=counter)
        ring.reward = written
    dump = Dump(run, a.dump) if a.dump else None
    if dump is not None:
        paid_d = ring.reward

        def dumped(row, i, v, death=False, counter=False):
            dump.pay(row, i, v, 2 if death else 1 if counter else 0)
            return paid_d(row, i, v, death=death, counter=counter)
        ring.reward = dumped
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
        print(json.dumps({"star_steps_relabelled": {name: relabel_steps(r_, a.check_pay) for r_, name in ((ring, "replay"), (reserve, "reserve"), (vault, "vault")) if r_ is not None}}), flush=True)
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
    if a.rt:
        from couch.adapter.sm64_rt import RtFleet
        env = RtFleet(n, Path(a.saves) if a.saves else run / "sims", a.seed, gpus=tuple(int(g) for g in a.gpus.split(",")), buttons=BUTTONS)
    else:
        from couch.adapter.fleet import make
        env = make(n, Path(a.saves) if a.saves else run / "sims", a.seed, shards=min(8, n), buttons=BUTTONS, gpus=tuple(int(g) for g in a.gpus.split(",")),
                   restart_every=round(a.restart_every * 600))
    senses = Senses(n, dev, a.reader)
    health = Health().to(dev).eval()
    hs = torch.load(CORE / "senses" / "health.pt", map_location=dev, weights_only=False)
    health.load_state_dict({"gate": torch.zeros(())} | dict(hs["health"]))
    pain = Pain(n)
    from couch.agent.hud import Ledger
    counters = Ledger(n) if a.reader else None
    telem, archive = Telem(run), Archive(run, size=getattr(a, "archive_size", 96)) if a.archive else None
    lid0 = int(ring.lid[: min(ring.t, ring.c)].max()) + 1 if ring.t else 0
    lives, scal = Lives(run, n, lid0), Scalars(n)
    s2 = thinker = places = None
    if learn and a.judge_every > 0:
        from couch.agent.s2 import S2
        from couch.agent.judge import BASE, DEV
        from couch.configs import load as game_config
        s2 = S2(model=a.judge_model, effort=a.judge_effort, log=run / "s2.jsonl", max_weekly=a.judge_cap, base=BASE, instructions=DEV, timeout=900.0, workers=a.judge_workers)
        (run / "rubrics").mkdir(parents=True, exist_ok=True)
        rub_dir = src / "rubrics" if src is not None and (src / "rubrics").exists() else Path(a.judge_rubric_dir) if a.judge_rubric_dir else None
        for q in sorted(rub_dir.glob("stars*.json")) if rub_dir else []:
            if not (run / "rubrics" / q.name).exists():
                (run / "rubrics" / q.name).write_text(q.read_text())
        for name in ("milestones.json", "mile_hist.json", "mile_places.json", "star_ids.json", "task_ids.json"):
            if src is not None and (src / name).exists() and not (run / name).exists():
                (run / name).write_text((src / name).read_text())
        places = Places(run, str(src / "places.json") if src is not None and (src / "places.json").exists() else a.places_from)
        thinker = Thinker(a, run, ring, lives, s2, game_config("sm64")["brief"], counters.held if counters is not None else (lambda i: 0), places)
        thinker.res, thinker.vault = reserve, vault
    cache = Cache(net, n, dev)
    mem_on = a.mem > 0 or live(net.mem_out)
    mem_now = torch.zeros(n, NMEM, device=dev)
    front = Frontier(a.front_cap)
    front.q_fine = a.front_fine
    if a.front_from:
        front.load(a.front_from)
    front.refresh(net, dev)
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
    stop_t = (lambda tt, wall: (a.hours and tt * n / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60))
    prev_pad, prev_h, prev_kind = np.tile(NOPAD, (n, 1)), np.zeros(n, bool), np.zeros(n, np.uint8)
    hist, lid_seen, t_dark, claims = np.zeros((n, EFF, NB), np.float32), lives.lid.copy(), np.full(n, -10 ** 9), []
    gp_was = np.zeros(n, bool)
    star = StarSense(net.fast_star, n, dev, a.star_q, a.star_hold) if (a.star_reflex or a.star_sense) and net.fast_star.shape[0] else None
    star_log = np.full(n, -10 ** 9)
    if (a.star_reflex or a.star_sense) and star is None:
        raise SystemExit("--star-reflex / --star-sense need a net whose fast_star holds a remembered star (scripts/star_key.py)")
    if net.fast_w3.shape[1] and not a.star_sense:
        raise SystemExit("this net learned from its star sense (fast_w3): play it with --star-sense 1")
    sense_t = None
    pop = None
    if a.genomes > 0:
        assert net.fast_rf.shape[1] > 0, "--genomes needs a net with fast features (a written net.pt)"
        pop = Population(a, n, net.fast_rf.shape[0] + net.fast_rf.shape[1], dev)
        print(json.dumps({"population": pop.stats() | {"rank": pop.r, "D": pop.D, "proc": pop.k, "dir": str(pop.dir), "from": a.pop_from}}), flush=True)
    press_body = np.zeros((n, NB))
    hist_w = History(run, n, net.d, a.star_window, a.seed) if a.star_window > 0 else None
    from couch.agent.one import GAMMA as GAMMA_
    prec = Precursor(a.precursor, n, dev, a.precursor_pay, GAMMA_, a.precursor_yoke, a.seed, a.precursor_rand) if a.precursor else None
    prec_plan = (prec.w, prec.b) if prec is not None and a.precursor_plan > 0 else None
    m_prec = None
    prec_acc = [0.0, 0.0, 0]
    nov = Novelty(n, dev, a.novelty_cap, a.novelty_k, seed=a.seed, yoke=a.novelty_yoke, floor=a.novelty_floor, top=a.novelty_top) if a.novelty_progress or a.novelty_reward > 0 else None
    tstat = None
    if a.novelty_space == "where":
        from couch.agent.one import where
        tstat = [v.to(dev) for v in torch.load(a.where, map_location="cpu", weights_only=False).values()]
    still = None
    if a.novelty_space in ("still", "place"):
        from couch.agent.far import Place, Still, pooled
        st = torch.load(a.spot, map_location="cpu", weights_only=False)[a.novelty_space]
        still = (Still if a.novelty_space == "still" else Place)(st["mu"], st["sd"]).to(dev).eval()
        still.load_state_dict(st)
    travel, pooled_was, going = None, collections.deque(maxlen=3), np.ones(n, bool)
    if a.pay_gate:
        assert still is not None, "--pay-gate reads the place sense's pooled statistics: run it with --novelty-space still or place"
        travel = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in torch.load(a.pay_gate, map_location="cpu", weights_only=False).items()}
    if nov is not None and a.novelty_from:
        nov.load(a.novelty_from, dev)
    nov_acc = [0.0, 0]
    surprise, p_sw, free_sw, bacc = Surprise(n, GAMMA_), np.zeros(n), np.zeros(n, bool), collections.Counter()
    haz = np.full(n, max(a.bout, 1e-6))
    own_rec, up_true, landed = OwnRecord(n), np.zeros(n, np.float32), np.zeros(n, bool)
    fresh_mem, nov_med, sense_new = Fresh(n) if a.pay_new > 0 else None, None, np.zeros(n, np.float32)
    nodes = Nodes(n, same=a.pay_nodes_same) if a.pay_nodes > 0 else None
    if (a.pay_new > 0 or a.pay_nodes > 0) and (nov is None or not a.novelty_progress):
        raise SystemExit("--pay-new and --pay-nodes read the rarity memory's place sense: run them with --novelty-progress 1")
    if a.oracle_up:
        from climb_read import SUMMIT
    pad_off, pos_true = [int(j) for j in a.pad_off.split(",") if j], np.zeros((n, 4), np.float32)
    if a.oracle_place > 0:
        from couch.agent.far import true_place
    payw = np.full((max(int(a.pay_window), 1), n), np.nan)
    kn_now = None if pop is None else pop.knobs()
    if kn_now is None and net.fast_gk.numel():
        kn_now = {k: np.full(n, float(v)) if k != "tail" else np.full(n, int(round(float(v)))) for (k, _, _, _), v in zip(TEMPER, net.fast_gk.tolist())}
    kn = lambda k: getattr(a, k) if kn_now is None else kn_now[k]
    kb = lambda k, i: kn(k)[i] if np.ndim(kn(k)) else kn(k)
    kt = lambda k, ids: torch.as_tensor(np.asarray(kn(k), np.float32)[ids], device=dev) if np.ndim(kn(k)) else kn(k)
    if a.oracle_pound > 0:
        from ladder import POST
    frames = env.step(pads(prev_pad, n))
    t_wall = t_log = t_load = t_front = t_save = t_ring = t_wsave = time.time()
    m_pub = llm0 = 0
    saver, t_star = None, None
    zero_acc = lambda: {"death": 0, "coin": 0, "star": 0, "pain": 0, "late": 0, "ticks": 0, "press": np.zeros(NB), "stick": np.zeros(STICK), "held": 0, "plans": 0, "spread": 0.0,
                        "best_gap": 0.0, "w_max": 0.0, "gain": 0.0, "unc": 0.0, "prec_spread": 0.0, "prec_pick": 0.0, "v": 0.0, "stuck": 0, "ignored": 0, "goals": 0, "reached": 0, "ret_timeout": 0,
                        "anchor_lost": 0, "ret_plans": 0, "far_plans": 0, "att": 0, "att_end": 0, "att_hit": 0, "att_good": 0, "att_still": 0,
                        "att_gain": 0.0, "own_up": 0.0, "ev_fires": 0, "adv_head": 0, "adv_rows": 0, "still_pick": 0.0, "moved": 0,
                        "att_quick": 0, "jammed": 0, "att_front": 0, "q_go": 0, "lost": 0, "att_own": 0, "att_wins": 0, "att_stay": 0,
                        "pad_ms": [], "late_pads": 0, "down": 0, "oracle": 0, "star_seen": 0, "star_go": 0}
    acc = zero_acc()
    secs = collections.Counter()

    def layer(i):
        return int(counters.held(i)) if counters is not None else 0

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
        win[i] = (int(a_code[i]), a_s[i].copy(), j, int(lives.lid[i])) if a_ev[i] >= kb("win_ev", i) and why != "hit" else None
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
        lives.end(int(i), t, why, int(fpay.lay[i]))
        fpay.reset(int(i))

    def save_state(final=False):
        nonlocal saver
        try:
            atomic(lambda p: front.save(p, ring), run / "frontier.npz")
            if nov is not None:
                atomic(nov.save, run / "novelty.pt")
            if nodes is not None:
                atomic(nodes.save, run / "nodes.pt")
        except Exception as e:
            print(json.dumps({"save_failed": "frontier", "error": repr(e)}), flush=True)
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
            if star is not None:
                fired = star(senses.patches, t, ~np.asarray(dark, bool))
                acc["star_seen"] += int(fired.sum())
                for i in np.flatnonzero(fired & (t - star_log >= 50)):
                    star_log[i] = t
                    jsonl(run / "events.jsonl", {"kind": "star_seen", "tick": int(t), "body": int(i), "rc": [int(v) for v in star.rc[i]], "dev": round(float(star.v[i]), 4), "thr": round(star.thr, 4), "life": int(lives.lid[i])})
                if a.star_sense:
                    sense_t = torch.as_tensor(star.features(t, a.sense_scale), device=dev)
            tok_np = tok.cpu().numpy()
            c1 = time.perf_counter()
            secs["sense"] += c1 - c0
            for i in np.flatnonzero(first if t > 0 else np.zeros(n, bool)):
                end(i, "restart")
            sensed = health.read(tok).cpu().numpy()
            sc = scal.step(t, first, dark, sensed, lives_seen, counters, lives.start).astype(np.float16)
            row = ring.add(tok_np, prev_pad, first, ~np.asarray(dark, bool), prev_h, prev_kind, lives.lid.astype(np.int32), sc)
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
                    end(e["body"], "death")
                jsonl(run / "events.jsonl", {"kind": e["kind"], "tick": int(t)} | {k: (v.item() if isinstance(v, np.generic) else v) for k, v in e.items()})
            if counters is not None and senses.read is not None:
                rd = senses.read
                for i, tick, kind, c_ in counters.step(t, rd["coins"], rd["stars"], rd["shown"][:, 1] & ~np.asarray(dark, bool), dark):
                    v = a.coin_pay * c_ if kind == "coin" else a.star_pay
                    ring.reward(tick + off, int(i), float(v), counter=True)
                    acc[kind] += c_
                    lives.paid[i] += v
                    lives.coins[i] += c_ if kind == "coin" else 0
                    if kind == "star":
                        if learn:
                            hit = np.arange(tick + off - 2, tick + off + 4)
                            ring.ev[hit[(hit >= ring.lo()) & (hit < ring.t)] % ring.c, int(i)] = 2
                        if thinker is not None:
                            thinker.took(int(i))
                        if star is not None:
                            star.rewarded(int(i), int(tick) - 600)
                        if pop is not None:
                            pop.on_star(int(i), t, run)
                            kn_now = pop.knobs() or kn_now
                        if hist_w is not None:
                            hist_w.dump(int(i), t, int(tick))
                        t_star = t_star or time.time()
                        jsonl(run / "events.jsonl", {"kind": "star", "tick": int(t), "body": int(i), "at": int(tick), "held": int(counters.star_ref[i])})
                        if learn and vault is not None:
                            keep(vault, ring, tick + off - 300, tick + off + 120, int(i))
                        if lives.start[i] <= tick:
                            lives.star_at[(int(i), int(lives.lid[i]))] = int(tick)
                            end(int(i), "star")
                        else:
                            lives.mark_star(int(i), int(tick))
                        if thinker is not None:
                            thinker.book(int(counters.star_ref[i]))
            pay_now = np.zeros(n)
            lost, back = pain.step(sensed, first, dark)
            for i in np.flatnonzero(lost):
                acc["pain"] += int(lost[i])
                if learn:
                    ring.hurt(row - int(back[i]), int(i), int(lost[i]))
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                h = step(net, cache, tok.to(torch.int8), torch.as_tensor(prev_pad, device=dev), torch.as_tensor(sc, device=dev), torch.as_tensor(first, device=dev))
                if mem_on:
                    ring.mem[row % ring.c] = mem_now.cpu().numpy()
                    h, mem_now = mem_tick(net, h, mem_now)
                lg = net.act(h, ef, sense_t, g=None if pop is None else pop.g()).float()
                vv = net.values(h, th).float()
                vt = vv.min(-1).values
                if learn:
                    ring.vp[row % ring.c] = vv.mean(-1).cpu().numpy().astype(np.float16)
                e_now = norm(net.gemb(tok.to(torch.int8)).float(), dim=-1)
                phi = net.prog(h).float()[:, 0]
                evp = torch.sigmoid(net.ev(h).float()[:, 0])
                plq, pli = net.place(h).float().softmax(-1).max(-1)
                gp = net.gout(h, gvec)[..., NA_:].float().softmax(-1)
            vt_np, phi_np, ev_np = vt.cpu().numpy(), phi.cpu().numpy(), evp.cpu().numpy()
            a_ev[:] = np.where(a_code >= 0, np.maximum(a_ev, ev_np), 0.0)
            hi = ev_np >= kn("win_ev")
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
            if hist_w is not None:
                hist_w.add(h.float().cpu().numpy(), prev_pad, lives.lid, lit_now)
            if prec is not None:
                phi_p, pay_p = prec(net, h, lives.lid, lit_now)
                if a.precursor_progress:
                    phi_np = phi_p.astype(np.float32)
                if a.precursor_reward > 0:
                    pay_p = pay_p + prec.reward(phi_p, lit_now, a.precursor_reward)
                for i in np.flatnonzero(pay_p != 0):
                    ring.reward(row, int(i), float(pay_p[i]), counter=True)
                pay_now += pay_p
                prec_acc[0] += float(pay_p.sum())
                prec_acc[1] += float(phi_p[lit_now].sum())
                prec_acc[2] += int(lit_now.sum())
            if nov is not None:
                with torch.no_grad():
                    spot = true_place(torch.as_tensor(pos_true, device=dev), a.oracle_place) if a.oracle_place > 0 else e_now if a.novelty_space == "view" else still(tok.to(torch.int8)) if still is not None else where(tok.to(torch.int8), *tstat) if tstat is not None else norm((h.float() - net.fast_mu) / net.fast_sd, dim=-1)
                nv = nov(spot, lit_now, t).astype(np.float32)
                spot_now, nv_now = spot, nv
                if travel is not None:
                    with torch.no_grad():
                        pq = pooled(tok.to(torch.int8), still.mu, still.sd)
                        was = pooled_was[0] if len(pooled_was) == pooled_was.maxlen else pq
                        going = (((torch.cat([pq, pq - was], -1) - travel["mu"]) @ travel["w"]) > travel["thr"]).cpu().numpy()
                    pooled_was.append(pq)
                    bacc.update(going=int((going & lit_now).sum()))
                if a.novelty_progress:
                    phi_np = nv
                if a.novelty_reward > 0:
                    pay_n = nov.reward(nv, lit_now, a.novelty_reward)
                    for i in np.flatnonzero(pay_n != 0):
                        ring.reward(row, int(i), float(pay_n[i]), counter=True)
                    pay_now += pay_n
                    nov_acc.append(float(pay_n.sum()))
                nov_acc[0] += float(nv[lit_now].sum())
                nov_acc[1] += int(lit_now.sum())
            lay_now = np.array([layer(i) for i in range(n)])
            stars_now = np.asarray(counters.star_ref) if counters is not None else np.zeros(n)
            if t % 10 == 0 and lit_now.any() and front.ready:
                li = np.flatnonzero(lit_now)
                got = front.see(e_now[li], tok_np[li], phi_np[li], stars_now[li], t, layer=lay_now[li], place=place_now[li])
                np.add.at(lives.new, li[front.born[got] == t], 1)
            born = np.asarray(first, bool) | (lives.lid != lid_seen)
            lid_seen = lives.lid.copy()
            if a.pay_quantile >= 0:
                payw[:, born] = np.nan
                payw[t % len(payw)] = np.where(lit_now, phi_np, np.nan)
                full = np.isfinite(payw).sum(0) >= len(payw) // 4
                phis = np.where(full, np.nanquantile(np.where(full, payw, 0.0), a.pay_quantile, axis=0), 0.0)
            else:
                phis = np.where(born, phi_np, a.pay_smooth * phis + (1.0 - a.pay_smooth) * phi_np)
            fpay.lay = lay_now
            for i, v in fpay(phis, lit_now):
                if a.pay_own > 0 or a.pay_new > 0 or a.pay_nodes > 0:
                    continue
                lives.paid[i] += v
                acc["own_up"] += v
                ring.reward(row, i, v)
                pay_now[i] += v if a.write_progress else 0.0
            if a.pay_own > 0:
                gain = a.pay_own * own_rec(up_true if a.oracle_up else phis, lit_now if a.oracle_up or a.pay_quantile < 0 else lit_now & full, born)
                for i in np.flatnonzero(gain > 0):
                    lives.paid[i] += gain[i]
                    acc["own_up"] += gain[i]
                    ring.reward(row, int(i), float(gain[i]))
                    pay_now[i] += gain[i] if a.write_progress else 0.0
            if a.pay_nodes > 0:
                sense_new = nodes(spot_now, lit_now, born, t)
                for i in np.flatnonzero(sense_new > 0):
                    v = a.pay_nodes * float(sense_new[i])
                    lives.paid[i] += v
                    acc["own_up"] += v
                    ring.reward(row, int(i), v)
                    pay_now[i] += v if a.write_progress else 0.0
            elif a.pay_new > 0:
                epi = fresh_mem(spot_now, lit_now, born, t)
                if lit_now.any():
                    nov_med = float(np.median(nv_now[lit_now])) if nov_med is None else 0.999 * nov_med + 0.001 * float(np.median(nv_now[lit_now]))
                sense_new = (epi * going * np.clip(nv_now / max(nov_med or 0.0, 1e-6), 1.0, a.pay_new_top)).astype(np.float32) if nov.m >= 4 * nov.k else np.zeros(n, np.float32)
                for i in np.flatnonzero(sense_new > 0):
                    v = a.pay_new * float(sense_new[i])
                    lives.paid[i] += v
                    acc["own_up"] += v
                    ring.reward(row, int(i), v)
                    pay_now[i] += v if a.write_progress else 0.0
            sense_now = up_true if a.oracle_up else sense_new if a.pay_new > 0 or a.pay_nodes > 0 else phis
            record_now = np.asarray(lives.paid, np.float32) if a.pay_new > 0 or a.pay_nodes > 0 else own_rec.state()
            t_dark[~lit_now] = t
            astray, best_phi, t_best = lost_bodies(phis, best_phi, t_best, t, fpay.thr(a.lost_q), lit_now, born, 10 * a.lost_s)
            astray &= t - t_dark > 100
            for i in np.flatnonzero(astray):
                acc["lost"] += 1
                ring.reward(row, int(i), -a.death_cost)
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
            moved = anchor & (goal >= 0) & (phis > p_anc + kn("moved"))
            acc["moved"] += int(moved.sum())
            done = np.asarray(first, bool) | late | gone | moved | (anchor & ((prac >= 10 * kn("practise")) | (t - t_anc >= 20 * kn("practise")))) | ((goal < 0) & (t - t_goal >= 10 * kn("practise")))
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
                g = front.pick(rng, w_, layer=lay_now[i], rank=False) if mode[i] else -1
                goal[i], t_goal[i], prac[i], anchor[i] = g, t, 0, False
                if g >= 0:
                    front.tried(g)
                    gx[i], gvec[i] = front.x[g], front.e[g]
                    acc["goals"] += 1
            at0 = anchor & near
            busy = at0 | ((a_code >= 0) & (a_j < a_len))
            tries = frontier_tries(phis, fpay.thr(a.try_q), lit_now, busy, kn("try_p"), rng)
            if a.q_go > 0:
                with torch.autocast("cuda", torch.bfloat16):
                    qg = q_ready(net, h, a.adv_min, a.q_go) & lit_now & ~busy & mode
                acc["q_go"] += int(qg.sum())
                tries |= qg
            at = at0 | tries
            toward = (goal >= 0) & ~at
            hp, held, kind = prev_pad.copy(), np.ones(n, bool), np.zeros(n, np.uint8)
            pp = np.zeros((n, NA_), np.float16)
            if a.bout > 0:
                with torch.no_grad():
                    v_now, tempo = net.worth(h).cpu().numpy().astype(np.float64), net.tempo(h).cpu().numpy().astype(np.float64)
                gate = surprise(v_now, pay_now, lit_now, born)
                p_sw = switch_chance(haz, tempo, gate, a.bout_gate)
                free_sw = lit_now & ~born
                fresh = np.where(free_sw, rng.random(n) < p_sw, born)
                haz = np.where(fresh, np.clip(a.bout * a.bout_spread ** rng.uniform(-1.0, 1.0, n), 1e-3, 0.9), haz)
                bacc.update(sw=int((fresh & free_sw).sum()), free=int(free_sw.sum()), p=float(p_sw[free_sw].sum()), gate2=float((gate[free_sw] ** 2).sum()), tempo2=float((tempo[free_sw] ** 2).sum()))
            else:
                fresh = ~mode & (rng.random(n) >= a.stick)
            if fresh.any():
                pa = sample(lg, gen).cpu().numpy()
                pa[:, [1 + j for j in pad_off]] = 0
                hp[fresh], held[fresh], kind[fresh] = pa[fresh], False, 5
                pp[fresh] = probs(lg).cpu().numpy()[fresh].astype(np.float16)
            due = mode & (since >= CHUNK)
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
                            if pop is not None:
                                qv = qv + pop.qbias(net, h[idx], idx)
                            elif net.own_gene() is not None:
                                qv = qv + gene_out(net.fast_x(h[idx]), net.fast_gv[None], net.fast_gq[None]).float().cpu().numpy()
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
                                c = pick_move(move_prior(tm), qv[r_], rng, kb("q_mix", i), kb("q_temp", i))
                                F[r_ * a.cands:(r_ + 1) * a.cands, :, :MOVE + 1] = schedules(c, a.cands, a.horizon, rng, kb("tail", i))
                            codes.append(c)
                            own[r_] = c == OWN
                            acc["att"] += 1
                            acc["att_own"] += int(own[r_])
                            acc["att_still"] += int(move_still(c))
                            acc["att_quick"] += int(move_quick(c))
                            kinds_seen[c] = kinds_seen.get(c, 0) + 1
                            if thinker is not None and tries[i]:
                                thinker.mtry[(int(i), int(lives.lid[i]))] = t
                    elif how == "cont":
                        F = np.zeros((len(ids) * a.cands, a.horizon, MOVE + 2), np.uint8)
                        own = a_code[ids] == OWN
                        for r_, i in enumerate(ids):
                            seg = a_s[i, a_j[i]:]
                            F[r_ * a.cands:(r_ + 1) * a.cands, :len(seg)] = seg
                    by_goal = how == "back"
                    dvec = kt("plan_death_cost", ids) if np.ndim(kn("plan_death_cost")) else torch.full((len(ids),), float(a.plan_death_cost), device=dev)
                    with torch.autocast("cuda", torch.bfloat16):
                        pad_p, tgt, pst = plan(net, th, h[idx], n=a.cands, k=a.horizon, kappa=kt("kappa", ids), m=mgoal if by_goal else mrun, eff=ef[idx],
                                               goal=gvec[idx] if how != "free" else None, score_goal=by_goal, gen=gen,
                                               force=None if F is None else torch.as_tensor(F, device=dev), pw=0.0 if by_goal else kt("pw", ids),
                                               still=kt("still", ids) if how in ("start", "cont") else a.still_travel, cdmg=kt("cdmg", ids), death=dvec,
                                               free=torch.as_tensor(np.repeat(own, a.cands), device=dev) if own.any() else None, opt=kt("opt", ids),
                                               sense=None if sense_t is None else sense_t[idx], g=None if pop is None else pop.g(idx), prec=prec_plan, pf=a.precursor_plan, pm=m_prec)
                    hp[grp], held[grp], kind[grp] = pad_p.cpu().numpy(), False, {"start": 3, "cont": 3, "back": 2, "far": 2, "free": 1}[how]
                    acc["still_pick"] += pst["still"] * len(ids)
                    if by_goal:
                        mgoal = pst["m"] if mgoal is None else 0.99 * mgoal + 0.01 * pst["m"]
                        acc["ret_plans"] += len(ids)
                        continue
                    acc["far_plans"] += len(ids) if how == "far" else 0
                    mrun = pst["m"] if mrun is None else 0.99 * mrun + 0.01 * pst["m"]
                    if prec_plan is not None and pst["prec_raw"] > 0:
                        m_prec = pst["prec_raw"] if m_prec is None else 0.99 * m_prec + 0.01 * pst["prec_raw"]
                    tg = tgt.float().cpu().numpy()
                    if F is not None:
                        tg[~own, STICK:STICK + MOVE] = 0.05 + 0.9 * hp[grp][~own, 1:1 + MOVE]
                    pp[grp] = tg.astype(np.float16)
                    acc["plans"] += len(ids)
                    for key in ("spread", "best_gap", "w_max", "gain", "unc", "prec_spread", "prec_pick"):
                        acc[key] += pst[key] * len(ids)
                    if how == "start":
                        pick = pst["pick"].cpu().numpy()
                        for r_, i in enumerate(ids):
                            a_s[i] = F[r_ * a.cands + pick[r_]]
                            pressed = np.flatnonzero(a_s[i][:, :MOVE].any(-1))
                            a_len[i] = a.horizon if own[r_] else min(a.horizon, (int(pressed[-1]) + 1 if len(pressed) else 0) + kb("tail", i))
                            a_code[i], a_j[i], a_row[i], a_spot[i], a_born[i] = codes[r_], 0, row, spots[r_], front.born[spots[r_]] if spots[r_] >= 0 else -1
                            if learn:
                                ring.att[row % ring.c, i] = codes[r_]
                            prac_life[(int(i), int(lives.lid[i]))] = int(spots[r_])
                a_j[start | cont] += 1
                since[due] = 0
            since += 1
            c4 = time.perf_counter()
            secs["plan"] += c4 - c3
            if learn:
                ring.pp[row % ring.c] = pp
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
            if star is not None and a.star_reflex:
                go = star.active(t) & lit_now
                acc["star_go"] += int(go.sum())
                if go.any():
                    hp[go, 0] = star.cells()[go]
                    pp[go] = probs(lg).cpu().numpy()[go].astype(np.float16)
                    held[go], kind[go] = False, 6
            if archive is not None:
                archive.add(t + off, frames, hp, lives_seen, first)
            if dump is not None:
                dump.add(t + off, tok_np, h.float().cpu().numpy(), hp, lives.lid, lit_now, first, sc, phi_np, sense_now, fresh, record_now)
            if (stuck | astray).any():
                env.restart(stuck | astray)
                for i in np.flatnonzero(stuck):
                    jsonl(run / "events.jsonl", {"kind": "reset", "env": int(i), "tick": int(t), "why": "lives unreadable"})
            if a.press_cost > 0:
                pressed = ((hp[:, 1:1 + NB] > 0) & (prev_pad[:, 1:1 + NB] == 0)).sum(1)
                for i in np.flatnonzero(pressed):
                    ring.reward(row, int(i), -a.press_cost * float(pressed[i]), counter=True)
                bacc.update(cost=float(a.press_cost * pressed.sum()))
            if writer is not None:
                if a.bout > 0:
                    writer.see(row, h, hp, lg, ~held & lit_now, pp, lives.lid, sw=fresh, p_sw=p_sw, free=free_sw,
                               far_x=torch.cat([h.float(), torch.as_tensor(np.stack([record_now, sense_now], -1), device=dev, dtype=torch.float32)], -1) if a.far else None)
                else:
                    writer.see(row, h, hp, lg, ~held & lit_now, pp, lives.lid, sense=sense_t)
                writer.flush()
                if t % a.write_every == 0:
                    writer.solve()
            c5 = time.perf_counter()
            secs["think"] += c5 - c4
            frames = env.step(pads(hp, n))
            secs["env"] += time.perf_counter() - c5
            if a.rt:
                lat = env.latency_ms()
                acc["pad_ms"].append(lat[np.isfinite(lat)])
                acc["late_pads"] += int(env.late_actions().sum())
                acc["down"] += int((~env.live()).sum())
            tl = env.telem()
            telem.add(t + off, tl)
            if a.oracle_place > 0:
                pos_at = np.stack([tl["x"], tl["y"], tl["z"], tl["level"] * 20.0 * a.oracle_place], 1).astype(np.float32)
                pos_true = np.where((((tl["action"] & 0x800) == 0) | (pos_at[:, 3] != pos_true[:, 3]))[:, None], pos_at, pos_true)
            if a.oracle_up:
                c9 = (tl["level"] == 9) & (np.abs(tl["x"]) + np.abs(tl["z"]) > 0)
                landed = c9 & (landed | (tl["y"] <= 50))
                up_at = np.where(landed & (np.hypot(tl["x"] - SUMMIT[0], tl["z"] - SUMMIT[2]) < 5000), np.clip(tl["y"], 0, None) / 1000.0, 0.0).astype(np.float32)
                up_true = up_at if a.oracle_up == 1 else np.where((tl["action"] & 0x800) == 0, up_at, np.minimum(up_true, up_at))
            if a.oracle_pound > 0 and (learn or writer is not None):
                gp = tl["action"] == 0x0080023C
                for i in np.flatnonzero(gp & ~gp_was & (tl["level"] == 9) & (np.hypot(tl["x"] - POST[0], tl["z"] - POST[1]) < 60) & (tl["y"] > 800)):
                    ring.reward(row, int(i), a.oracle_pound, counter=not learn)
                    ring.ev[row % ring.c, int(i)] = 2
                    if vault is not None:
                        keep(vault, ring, row - 300, row, int(i))
                    acc["oracle"] += 1
                gp_was = gp
            prev_pad, prev_h, prev_kind = hp, held, kind
            acc["press"] += hp[:, 1:].sum(0)
            press_body += hp[:, 1:1 + NB] > 0
            if pop is not None:
                pop.t = t
                if t % 100 == 0:
                    pop.poll(t, run)
                    kn_now = pop.knobs() or kn_now
                if t % 600 == 0:
                    pop.dump()
            acc["held"] += int(held.sum())
            acc["stick"] += np.bincount(hp[:, 0], minlength=STICK)
            acc["ticks"] += n
            t += 1
            for p in procs:
                if not p.is_alive():
                    raise RuntimeError(f"a learning process exited with code {p.exitcode}")
            if time.time() - t_load >= a.pub_every:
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
                        "plan_prec": {"spread": round(acc["prec_spread"] / max(acc["plans"], 1), 5), "pick": round(acc["prec_pick"] / max(acc["plans"], 1), 5), "scale": None if m_prec is None else round(m_prec, 6)},
                        "plan_still_pick": round(acc["still_pick"] / max(acc["plans"] + acc["ret_plans"], 1), 4),
                        "pay": {"level": fpay.level(), "up": round(acc["own_up"], 3), "ev_fires": acc["ev_fires"], "oracle": acc["oracle"]}, "star_sense": None if star is None else {"seen": acc["star_seen"], "go": acc["star_go"], "thr": round(star.thr, 4)},"plan_m": None if mrun is None else round(mrun, 5),
                        "lives": np.asarray(lives_seen).tolist(), "ms_per_tick": {k: round(1000 * v / steps, 2) for k, v in secs.items()}}
                pb = press_body / max(steps, 1)
                rowl["press_body_sd"] = dict(zip(BUTTONS[:3], pb[:, :3].std(0).round(4).tolist()))
                press_body[:] = 0
                if pop is not None:
                    rowl["pop"] = pop.stats()
                if prec is not None:
                    rowl["precursor"] = {"pay": round(prec_acc[0], 3), "phi_mean": round(prec_acc[1] / max(prec_acc[2], 1), 4), "progress": bool(a.precursor_progress), "phis_hi": round(float(np.quantile(phis, 0.9)), 4)}
                    prec_acc[:] = [0.0, 0.0, 0]
                if nov is not None:
                    rowl["novelty"] = {"pay": round(sum(nov_acc[2:]), 3), "mean": round(nov_acc[0] / max(nov_acc[1], 1), 4), "memory": nov.m, "seen": nov.seen, "lo": None if nov.lo is None else round(float(nov.lo), 5),
                                       "hi": None if nov.hi is None else round(float(nov.hi), 5), "yoke": nov.perm is not None}
                    nov_acc[:] = [0.0, 0]
                if nodes is not None:
                    rowl["nodes"] = {"places": nodes.m, "made": nodes.made, "paid": round(nodes.paid, 3), "visits_q": [float(v) for v in np.quantile(nodes.N[:max(nodes.m, 1)], [0.1, 0.5, 0.9])] if nodes.N is not None else None}
                    nodes.made, nodes.paid = 0, 0.0
                if a.bout > 0:
                    fr = max(bacc["free"], 1)
                    rowl["bout"] = {"switch": round(bacc["sw"] / fr, 4), "p": round(bacc["p"] / fr, 4), "gate_sd": round((bacc["gate2"] / fr) ** 0.5, 3), "tempo_rms": round((bacc["tempo2"] / fr) ** 0.5, 4),
                                    "td_size": round(surprise.size, 6), "press_cost": round(bacc["cost"], 3), "going": round(bacc["going"] / fr, 4)}
                    bacc.clear()
                if writer is not None:
                    rowl["write"] = dict(writer.stats)
                    if now - t_wsave >= 900:
                        torch.save({"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": s0.get("updates", 0)}, run / f"net_w{int((now - t_wall) / 60):03d}.pt")
                        t_wsave = now
                rowl["front"] = {"n": front.n, "delta": round(front.delta, 4), "fine": round(front.fine, 4), "goals": acc["goals"], "reached": acc["reached"],
                                 "ret_timeout": acc["ret_timeout"], "anchor_lost": acc["anchor_lost"], "returning": int(toward.sum()), "at_goal": int(at.sum()), "anchored": int(anchor.sum()),
                                 "ret_plans": acc["ret_plans"], "far_plans": acc["far_plans"], "attempts": acc["att"], "att_ended": acc["att_end"],
                                 "att_hit": acc["att_hit"], "att_good": acc["att_good"], "att_still": acc["att_still"], "att_quick": acc["att_quick"], "att_pay": round(acc["att_gain"] / max(acc["att_end"], 1), 4),
                                 "moves": {move_name(c): k for c, k in sorted(kinds_seen.items(), key=lambda kv: -kv[1])[:6]}, "spots_tried": len(front.kinds),
                                 "adv_head": acc["adv_head"], "adv_rows": acc["adv_rows"], "moved": acc["moved"], "jammed": acc["jammed"], "att_front": acc["att_front"], "q_go": acc["q_go"], "lost": acc["lost"],
                                 "att_own": acc["att_own"], "att_wins": acc["att_wins"], "att_stay": acc["att_stay"], "top_prog": round(float(front.prog[:front.n].max()), 3) if front.n else None}
                if a.rt:
                    ms = np.concatenate([np.zeros(0)] + acc["pad_ms"])
                    rowl["rt"] = {"frame_to_pad_ms": {q: round(float(np.percentile(ms, p)), 1) for q, p in (("p50", 50), ("p95", 95), ("max", 100))} if ms.size else None,
                                  "late_pads": round(acc["late_pads"] / max(acc["ticks"], 1), 4), "booting": round(acc["down"] / max(acc["ticks"], 1), 4),
                                  "dropped_frames": int(env.stats()["dropped_frames"].sum()), "deadlines": env.deadline_stats()}
                if s2 is not None:
                    rowl["llm_calls_per_body_hour"] = round((s2.count - llm0) / max(acc["ticks"] / 36000, 1e-9), 1)
                    llm0 = s2.count
                if thinker is not None:
                    rowl["thinker"] = dict(thinker.stats) | {"s2": s2.stats(), "bar": thinker.tbar.value(), "queue": len(thinker.queue), "cur_mile": thinker.cur_mile,
                                                             "check_queue": len(thinker.cq), "checking": len(thinker.checking), "miles": len(thinker.miles),
                                                             "votes": {str(len(k)) + ":" + "|".join(k): int(m) for k, m in thinker.votes.items()}}
                    if places is not None:
                        rowl["places"] = dict(places.stats) | {"canon": len(places.canon), "pending": len(places.pending)}
                jsonl(run / "log.jsonl", rowl)
                print(json.dumps(rowl), flush=True)
                t_log = now
                acc = zero_acc()
                secs = collections.Counter()
                kinds_seen = {}
            if (run / "STOP").exists() or (a.after_star and t_star is not None and time.time() - t_star >= a.after_star * 60):
                break
    finally:
        if procs:
            (run / "STOP_LEARN").touch()
        for fn in (telem.flush, (archive.close if archive is not None else None), (dump.close if dump is not None else None), (thinker.close if thinker is not None else None)):
            if fn is not None:
                try:
                    fn()
                except Exception as e:
                    print(json.dumps({"close_failed": repr(e)}), flush=True)
        if saver is not None:
            saver.join(1800)
        if writer is not None:
            writer.solve()
            torch.save({"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": s0.get("updates", 0)}, run / ("net.pt" if not learn else "net_written.pt"))
            writer.save(run / "writer.pt")
        save_state(final=True)
        if pop is not None:
            pop.t = t
            pop.dump()
            pop.save(run / "population.pt")
        if hist_w is not None:
            hist_w.close()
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
    ap = argparse.ArgumentParser(description="one plays: every part of the network learns together from its own lives, Terra reviews them, and the agent plans with its own world model")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True, help="a one network: net.pt of an offline fit, or pub.pt / ckpt_u<k>.pt / net.pt of a live run")
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--hours", type=float, default=0.0, help="game body-hours (frozen reads)")
    ap.add_argument("--frozen", type=int, default=0)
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
    ap.add_argument("--stuck", type=int, default=250, help="ticks with the lives count unreadable (a game over) before the game restarts")
    ap.add_argument("--reader", default=str(CORE / "senses" / "reader.pt"))
    ap.add_argument("--archive", type=int, default=0)
    ap.add_argument("--archive-size", type=int, default=96, help="width of the archived frames (0: the full frame, for perception probes)")
    ap.add_argument("--dump", type=int, default=0, help="record what the agent itself had each tick under <run>/dump: its trunk state, executed pad, life, senses and every pay it was given, and its frame tokens every this many ticks (0: off; -1: no tokens)")
    ap.add_argument("--far", default="", help="held decisions take their credit from this critic (couch/agent/far.py: not linear in the trunk state, sees minutes ahead; re-read whenever the file changes) instead of the linear one")
    ap.add_argument("--pay-own", type=float, default=0.0, help="the learner is paid this times each rise of the life's own record on the pay sense, from the life's first lit tick, in place of the record pay against its peers (0: off)")
    ap.add_argument("--pay-new", type=float, default=0.0, help="the learner is paid this, each lit tick, times how new the place is to this life (one minus the mean cosine to the 4 nearest of the places this life has been, in the rarity memory's space) times how rare it is over all lives (rarity over its running median, between 1 and --pay-new-top); standing pays nothing, ground already walked this life pays nothing (0: off)")
    ap.add_argument("--pay-new-top", type=float, default=5.0)
    ap.add_argument("--pay-nodes", type=float, default=0.0, help="the learner is paid this, once a second, when its body stands at a place new to this life, times one over the root of how many body-seconds all lives of this process have spent at that place (count-based: ground everybody walks pays almost nothing, ground nobody reached pays in full, and what is farmed stops paying); a place is a node - the first reading of the place sense that no earlier node matches at cosine --pay-nodes-same (0: off)")
    ap.add_argument("--pay-nodes-same", type=float, default=0.8)
    ap.add_argument("--pay-gate", default="", help="--pay-new pays only frames this linear reading calls travelling (scripts/travel_fit.py: fit from the agent's own pads - stick still is not travelling, a long pushed run in which the place changed is)")
    ap.add_argument("--oracle-place", type=float, default=0.0, help="DIAGNOSTIC ORACLE (H1, D004; quarantined, never a parent): the place sense of the rarity memory and of --pay-new is the true position of the ground last stood on, from telemetry, as an embedding whose cosine falls with true distance (width in game units; couch/agent/far.py true_place) - the ceiling of a perfect place sense, which no camera can move (0: off)")
    ap.add_argument("--pad-off", default="", help="DIAGNOSTIC (per-game knowledge, never the mechanism): these buttons are never pressed and never credited, by index in A,B,Z,C_LEFT,C_RIGHT,C_UP,C_DOWN (3,4,5,6: the camera) - what a pay teaches when the camera is not there to farm")
    ap.add_argument("--oracle-up", type=int, default=0, help="DIAGNOSTIC ORACLE (H1, D004; quarantined, never a parent): the pay sense of --pay-own is the true height on the mountain from telemetry (thousands of units, after landing, within 5,000 of the summit); 2: the height of the ground stood on - in the air the reading cannot rise (1 paid a jump's apex and a cannon shot, O106-told)")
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
    ap.add_argument("--sil", type=float, default=1.0, help="weight of imitating the pads pressed in the 3 s before each step Terra verified, averaged over those rows alone")
    ap.add_argument("--sil-other", type=float, default=0.1, help="weight of imitating the pads before a verified step toward another star, relative to the current star's steps")
    ap.add_argument("--mem", type=float, default=0.0, help="give each body a recurrent memory the network reads every tick, beyond its 25.6-s attention window: a gated state updated from the network's own state, stored in the replay so the learner unrolls it through each window; its read-out starts at zero (0: off)")
    ap.add_argument("--step-w", type=float, default=1.0, help="weight of ranking the progress sense by verified steps: within a life, moments after a step rank above those before it, and the last seconds before a step rise")
    ap.add_argument("--event-starts", type=int, default=1, help="half of the imagined roll-outs in a window with an event start in the 3 s before it")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--P", type=int, default=128)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--S", type=int, default=16)
    ap.add_argument("--KD", type=int, default=17)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ratio", type=float, default=32.0, help="rows trained per new row, at most")
    ap.add_argument("--pi-warm", type=int, default=1000, help="updates before the outcome loss moves the policy (the values re-fit to the new pay first)")
    ap.add_argument("--awr", type=float, default=1.0)
    ap.add_argument("--kl", type=float, default=0.0, help="weight of copying the planner's choice distribution on decisions whose real outcome was at least as good as expected; off: on far travel its targets held still 0.345 against the policy's 0.254 while real outcomes did not favour still, and the policy matched them in 15 minutes (O23-trace)")
    ap.add_argument("--cons-w", type=float, default=20.0, help="weight of the world model's consistency with the trunk's own next states")
    ap.add_argument("--cf", type=float, default=0.0, help="weight of counterfactual contrast: from the same moment, the future imagined under the executed presses must match the real next frames better than futures imagined under other presses (0: off)")
    ap.add_argument("--cf-neg", type=int, default=4, help="other press sequences per moment in the counterfactual contrast")
    ap.add_argument("--cf-tau", type=float, default=0.05)
    ap.add_argument("--cf-hard", type=float, default=0.0, help="share of the other press sequences that keep the executed stick and press other A/B/Z, so the contrast is won only by modelling what the buttons do")
    ap.add_argument("--awr-pos", type=int, default=0, help="1: the policy is moved only toward decisions that did better than expected; worse outcomes still train the value and danger senses the planner uses, but no longer push the policy's proposals away (R450: those pushes, mostly before deaths, collapsed it)")
    ap.add_argument("--ent-floor", type=float, default=0.0, help="the policy's stick choice keeps at least this entropy in nats on its own decisions (0: off)")
    ap.add_argument("--re", type=float, default=0.0, help="weight of practice in imagination: at remembered moments the learner re-runs the planner's search with the current model and pulls the policy toward the presses whose imagined futures score better (0: off)")
    ap.add_argument("--re-n", type=int, default=16)
    ap.add_argument("--re-k", type=int, default=10)
    ap.add_argument("--train-only", default="", help="comma-separated parameter-name prefixes the learner updates; the rest stay frozen (empty: all)")
    ap.add_argument("--sig", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--prog-w", type=float, default=1.0)
    ap.add_argument("--write", type=float, default=0.0, help="closed-form actor-critic in the policy's fast layer, no gradient step: a least-squares TD critic of every own pay (HUD coins and stars, deaths, own progress records) grades every decision by its advantage, and the solved natural-gradient correction is scaled by this (0: off)")
    ap.add_argument("--write-progress", type=int, default=1, help="the critic also counts own progress records and other own pays; 0: only HUD counters and deaths")
    ap.add_argument("--write-shuffle", type=int, default=0, help="control: every body's decisions are credited with another body's pays and TD errors")
    ap.add_argument("--write-keep", type=int, default=240, help="ticks a decision waits for late pays before it enters the statistics (a sensed death arrives about 6 s after the fade)")
    ap.add_argument("--write-every", type=int, default=100, help="ticks between closed-form solves")
    ap.add_argument("--write-warm", type=int, default=20000, help="decisions that set the key statistics before the first write")
    ap.add_argument("--write-feats", type=int, default=2048, help="random ReLU features of the state beside it in the actor (capacity grows with them)")
    ap.add_argument("--write-lam", type=float, default=0.9, help="credit window of a decision: GAE lambda per tick")
    ap.add_argument("--write-lam-v", type=float, default=0.95, help="LSTD lambda of the critic")
    ap.add_argument("--write-ridge", type=float, default=1.0, help="ridge of the actor solve per decision, in whitened units")
    ap.add_argument("--write-cap", type=float, default=1.0, help="trust region: RMS logit change on recent decisions at most this")
    ap.add_argument("--write-from", default="", help="writer.pt of an earlier run: its lifetime statistics continue here (with --ckpt that run's net.pt)")
    ap.add_argument("--bout", type=float, default=0.0, help="held decisions: the policy's pad is held until a switch, drawn each lit tick with this innate chance, shifted by the learned tempo and by the agent's own surprise; each held decision is credited as one decision and written by steps that independent groups of the bodies agree on (0: off; needs --plan off)")
    ap.add_argument("--bout-gate", type=float, default=1.0, help="how strongly the recent TD error of the agent's own critic, in units of its usual size, lowers (better than expected) or raises (worse) the chance of a switch")
    ap.add_argument("--write-step", type=float, default=0.5, help="held decisions: RMS logit change per --write-window at most, when the groups agree fully (0: the actor and the tempo stay frozen, the critic still learns)")
    ap.add_argument("--write-window", type=float, default=6000.0, help="held decisions: ticks after which a decision's credit has faded to 1/e of the actor's statistics")
    ap.add_argument("--write-window-v", type=float, default=36000.0, help="the same for the critic's statistics")
    ap.add_argument("--write-min", type=float, default=500.0, help="held decisions in each half of the bodies before the first step")
    ap.add_argument("--write-ridges", default="1,3,10,30,100", help="held decisions: ridge strengths of the actor's solve, in whitened units; each solve uses, per credit path, the one whose steps the groups agree on most")
    ap.add_argument("--write-eig", type=int, default=6, help="solves between eigendecompositions of the key statistics")
    ap.add_argument("--write-groups", type=int, default=4, help="held decisions: independent groups of bodies whose credit must agree before a step is written; with more than two, the mean agreement between pairs counts less its own standard error")
    ap.add_argument("--pool", default="", help="held decisions: a directory through which several processes learn as one - each writes the credit its bodies earned, the lead adds the others' to its own, takes the step and writes the policy, the rest play that policy")
    ap.add_argument("--pool-id", type=int, default=0)
    ap.add_argument("--pool-lead", type=int, default=0)
    ap.add_argument("--write-agree", type=float, default=6000.0, help="held decisions: ticks over which the groups' agreement is averaged before it sets how much of a step is written; one solve's agreement is noisy and only its positive side would pass (0: each solve's own agreement)")
    ap.add_argument("--write-long", type=float, default=0.0, help="held decisions: a second credit trace with this memory in ticks and no critic - each decision is credited with the pay that follows it over minutes, against the usual pay per tick (0: off)")
    ap.add_argument("--write-life", type=float, default=0.0, help="held decisions: selection among whole lives - when a life ends, everything it chose is credited with how much more it was paid than its peers' recent lives, in units of their spread; written, like the per-decision credit, only as far as the groups agree (0: off)")
    ap.add_argument("--write-elite", type=float, default=0.0, help="held decisions: a life paid at least this many peer spreads above its peers is also imitated directly - its choices are written by a small fixed step without waiting for other groups to agree, since a rare decisive life cannot replicate at once (0: off)")
    ap.add_argument("--write-elite-floor", type=float, default=1.0, help="the peers' spread counts as at least this much pay, and 50 peer lives must exist: before pay flows, almost any life is many spreads above peers who earned nothing")
    ap.add_argument("--write-elite-step", type=float, default=0.15, help="RMS logit change per imitated life (at most four lives' worth per solve)")
    ap.add_argument("--write-elite-ridge", type=float, default=10.0)
    ap.add_argument("--write-prior-v", type=float, default=200000.0, help="weight, in body-ticks, of the lifetime critic a held-decision learner starts from: a prior the new pay's values soon outweigh")
    ap.add_argument("--write-prior", type=float, default=20000.0, help="weight, in decisions, of the lifetime key statistics a held-decision learner starts from")
    ap.add_argument("--oracle-pound", type=float, default=0.0, help="diagnostic oracle arm only (H1, D004; quarantined): telemetry pays each pound landing on the Chain Chomp post this much and labels it a verified step")
    ap.add_argument("--death-cost", type=float, default=1.0, help="a sensed death costs this much (owner D032: a death costs something even before any progress)")
    ap.add_argument("--plan-death-cost", type=float, default=1.0, help="price of an imagined death in search and dreams everywhere: the pay of a real death stays low near the frontier (R385), the actions that lead to one are still avoided")
    ap.add_argument("--coin-pay", type=float, default=0.1)
    ap.add_argument("--star-reflex", type=int, default=0, help="1: when the eyes see what vanished at a remembered star (net.fast_star), push the stick toward it; buttons stay the policy's")
    ap.add_argument("--star-sense", type=int, default=0, help="1: the star sense's view (where a steady, unhabituated sighting is, 3x4 cells, and whether one is) is an input of the learned layer and its critic; the reflex is separate")
    ap.add_argument("--sense-scale", type=float, default=20.0, help="value of an active sense input, so the actor's ridge does not erase an input active on about 1 percent of decisions")
    ap.add_argument("--star-q", type=float, default=0.98, help="the star sense fires above this quantile of its own recent per-frame scores")
    ap.add_argument("--star-hold", type=int, default=20, help="ticks the reflex keeps going after the star was last seen")
    ap.add_argument("--star-pay", type=float, default=50.0)
    ap.add_argument("--genomes", type=int, default=0, help="rank of each body's own genome: rules 'in situations like this, prefer these presses and practice moves', kept across its lives (0: off, all bodies alike)")
    ap.add_argument("--genome-scale", type=float, default=0.6, help="RMS change of a policy logit by a genome")
    ap.add_argument("--genome-qscale", type=float, default=0.15, help="RMS change of a practice move's act value by a genome")
    ap.add_argument("--breed", type=int, default=0, help="when a body's own HUD star count rises, its genome is copied over this many bodies whose genomes earned the fewest stars per body-hour (0: no copies)")
    ap.add_argument("--breed-shuffle", type=int, default=0, help="control: each star copies the genome of a random other body instead of the star-taker's")
    ap.add_argument("--breed-min-age", type=float, default=1.0, help="body-hours a genome plays before it can be replaced")
    ap.add_argument("--mutate", type=float, default=0.25, help="chance that a copied genome's rule is replaced by a new random one")
    ap.add_argument("--jitter", type=float, default=0.1, help="relative noise on every other copied rule")
    ap.add_argument("--pop-dir", default="", help="directory one population shares across processes: each writes state_<proc>.pt and reads births addressed to it")
    ap.add_argument("--pop-proc", type=int, default=0)
    ap.add_argument("--pop-from", default="", help="population.pt or a population directory to play (frozen reads); body i plays genome (offset + i)")
    ap.add_argument("--pop-offset", type=int, default=0)
    ap.add_argument("--precursor", default="", help="precursor.pt from scripts/precursor.py: a linear sense, learned from the agent's own star windows, of how soon a star follows the current state; its rise pays the learner as potential shaping (gamma * phi' - phi)")
    ap.add_argument("--novelty-progress", type=int, default=0, help="rarity of the current view replaces the progress sense wherever the play loop reads it (frontier spots, goals, practice tries, lost bodies): 1 minus the mean cosine to the 16 nearest of a uniform reservoir of every body's past views, scaled 0-10 by its running 1-99 percent range")
    ap.add_argument("--novelty-reward", type=float, default=0.0, help="the learner is paid this times the rarity of where each body is, each lit tick, centred and scaled by its running mean and spread (places habituate as the memory fills; 0: off)")
    ap.add_argument("--novelty-yoke", type=int, default=0, help="control: each body steers by another body's rarity (a fixed derangement)")
    ap.add_argument("--spot", default="", help="the fitted place senses of scripts/spot_fit.py (spot.pt) for --novelty-space still")
    ap.add_argument("--novelty-space", default="view", choices=("view", "state", "where", "still", "place"), help="place: a small net on the same pooled statistics taught to copy the still sense except where the agent's own play says two frames are one place (couch/agent/far.py Place; R542); still: pooled token statistics whitened by what changes on the screen while the agent's own stick is still and kept where far moments of one life differ (couch/agent/far.py Still, fit from the agent's own pads; R532); view: the whole-frame goal embedding; state: the trunk state standardized by the fast layer's key statistics (R505); where: the frame's own tokens pooled over the screen, each token dimension standardized by --where (nothing fit; tells near from far ground across lives at AUC 0.92-0.94 on held-out play, R519)")
    ap.add_argument("--where", default=str(CORE / "senses" / "token_stats.pt"), help="mean and spread of each token dimension over the agent's own frames (scripts/where_read.py)")
    ap.add_argument("--novelty-top", type=float, default=1.0, help="rarity is read up to this many times its running 1-99 percent range (1: everything beyond the 99th percentile reads the same, so records stop where the scale ends; large: open-ended)")
    ap.add_argument("--pay-smooth", type=float, default=0.9, help="per-tick memory of the sense whose records pay a life (0.9: about 1 s; 0.99: about 10 s, so a moment's view or pose sets no record)")
    ap.add_argument("--pay-quantile", type=float, default=-1.0, help="the sense whose records pay a life is this quantile of its last --pay-window lit ticks instead of a running mean: with a low quantile a place counts as new only while nearly every view of it is, so a turned camera or a first-person look in a known place sets no record (-1: the running mean of --pay-smooth)")
    ap.add_argument("--pay-window", type=int, default=200)
    ap.add_argument("--press-cost", type=float, default=0.0, help="every button press costs this much pay when it starts: a press has to earn its keep (0: off)")
    ap.add_argument("--bout-spread", type=float, default=1.0, help="each held decision draws its own switch chance between --bout divided and multiplied by this, log-uniform: short holds to steer, long holds to carry (1: every hold alike)")
    ap.add_argument("--novelty-floor", type=float, default=0.0, help="a new state replaces a remembered one with at least this chance, so the memory keeps habituating at any age (0: a uniform sample of all history, which habituates ever more slowly)")
    ap.add_argument("--novelty-from", default="", help="novelty.pt of an earlier run: its memory of past views continues here")
    ap.add_argument("--front-from", default="", help="frontier.npz of an earlier run: its remembered spots continue here")
    ap.add_argument("--novelty-cap", type=int, default=65536)
    ap.add_argument("--novelty-k", type=int, default=16)
    ap.add_argument("--precursor-pay", type=float, default=5.0)
    ap.add_argument("--precursor-reward", type=float, default=0.0, help="the learner is paid this times the precursor sense each lit tick, centred and scaled by its running mean and spread over lit bodies (a conditioned reinforcer: being where own stars came from pays; 0: off)")
    ap.add_argument("--precursor-progress", type=int, default=0, help="the precursor sense replaces the progress sense wherever the play loop reads it: frontier spots, goals, practice tries, frontier pay, lost bodies (set --lost-s very large with it; the sense is flat far from stars)")
    ap.add_argument("--precursor-plan", type=float, default=0.0, help="weight of the imagined rise of the precursor sense over each plan in the planner's score (0: off)")
    ap.add_argument("--precursor-rand", type=int, default=0, help="control: the precursor's coefficients shuffled (same size, no learned direction), for both its pay and its plan term")
    ap.add_argument("--precursor-yoke", type=int, default=0, help="control: each body is paid the precursor rise of another body (a fixed derangement), so the pay has the same size but does not follow its own acts")
    ap.add_argument("--star-window", type=int, default=0, help="ticks of each body's own trunk states and pads kept in memory; each own star saves the star-taker's window and two random other bodies' (0: off)")
    ap.add_argument("--temper", type=float, default=0.0, help="spread of each body's temperament genes (log or logit units per standard deviation) over its planning and practice settings: search sharpness, still share, damage and death prices, tail, move choice mix and temperature, progress weight, optimism, win-stay threshold, practice length, move-on rise, try chance (0: every body uses the flags)")
    ap.add_argument("--temper-jitter", type=float, default=0.3, help="noise on each copied temperament gene, in standard deviations")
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
    ap.add_argument("--judge-rubric-dir", default=str(CORE / "terra" / "rubrics"))
    ap.add_argument("--bar-from", default=str(CORE / "terra" / "judge.jsonl"))
    ap.add_argument("--bar-need", type=int, default=24)
    ap.add_argument("--zoom-before", type=float, default=15.0)
    ap.add_argument("--zoom-after", type=float, default=5.0)
    ap.add_argument("--event-pay", type=float, default=0.3, help="pay of a step toward another star (Terra's check or review); the current star's steps pay --check-pay")
    ap.add_argument("--events-max", type=int, default=4)
    a = ap.parse_args(argv)
    if a.rt and not a.frozen:
        raise SystemExit("real-time play is for frozen reads (H5); training runs lock-step")
    return a


def main():
    play(play_args(sys.argv[1:]))


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
