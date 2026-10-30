import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")
from couch.agent.drives import Frontier, Gate, Look, Wander
from couch.agent.squirrel import GAMMA, NB, SCENE_C, STICK, WIN, Novelty, Stores, load, onehot, policy

BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
LIVES = "/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt"
TOKENS = "/home/yezus/agent/runs/n5/start.pt"
CLEAN = "/home/yezus/agent/runs/s5/learner/CLEAN_STORES.json"
HZ = 10
DELAY = 80


class Pays:
    def __init__(self, run):
        self.dir, self.rows = Path(run) / "pays", []
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, info):
        self.rows += [(t, i, v, c0, j) for i, v, c0, j in info]
        if len(self.rows) >= 4096:
            self.flush()

    def flush(self):
        if self.rows:
            a = np.array(self.rows, np.float64)
            np.savez(self.dir / f"p{int(a[0, 0]):08d}.npz", tick=a[:, 0].astype(np.int64), body=a[:, 1].astype(np.int16), pay=a[:, 2].astype(np.float32),
                     count=a[:, 3].astype(np.float32), proto=a[:, 4].astype(np.int32))
            self.rows = []


def place_init(agent, path):
    if path:
        s = torch.load(path, map_location=agent.dev, weights_only=False)
        agent.place.load_state_dict(s["place"])
        agent.place_rho.fill_(float(s["rho"]))


@torch.no_grad()
def prime(nov, rp):
    t0, rows = time.time(), np.arange(max(0, rp.t - rp.c), rp.t)
    dark = np.zeros(nov.n, bool)
    for r in rows:
        s = r % rp.c
        nov.step(rp.x[s], rp.f[s] | (r == rows[0]), dark)
    nov.m[:] = 0
    nov.acc = {k: 0 for k in nov.acc} | {"pay_sum": 0.0}
    return {"prime_rows": int(len(rows)), "protos": nov.N, "exposure_q": [round(float(x), 1) for x in torch.quantile(nov.c[:nov.N], torch.tensor([0.5, 0.9, 0.99], device=nov.dev)).tolist()] if nov.N else None,
            "seconds": round(time.time() - t0, 1)}


class Senses:
    def __init__(self, n, device):
        from couch.agent.climb import Sense
        from couch.agent.hud import Reader
        from couch.agent.replay import Tokens
        from couch.perception.encoder import Eyes
        self.n, self.dev = n, torch.device(device)
        self.eyes = Eyes(self.dev, batch_size=n)
        self.tokens = Tokens().to(self.dev)
        self.tokens.load_state_dict({k[7:]: v for k, v in torch.load(TOKENS, map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
        self.lives = Reader(LIVES, self.dev)
        self.sense = Sense(n, SCENE_C, every=20)

    @torch.no_grad()
    def __call__(self, t, frames, first):
        tok = self.tokens.encode(self.eyes(frames)[0])
        lum = frames[:, ::4, ::4].reshape(self.n, -1).mean(1)
        dark = (lum < 24) | (lum > 250)
        lives = np.where(dark, -1, self.lives(frames)["lives"])
        mt = tok.float().mean((1, 2)).cpu().numpy()
        return tok, lives, dark, self.sense.step(t, dark, lives, mt, first)


def pads(act, n):
    out = np.zeros((n, 1 + len(BUTTONS)), np.int64)
    out[:, :1 + NB] = act
    return out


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
    def __init__(self, run, every=1000):
        self.dir, self.every, self.buf, self.t0, self.threads = Path(run) / "archive", every, [], 0, []
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, frames, act, lives, first):
        if not self.buf:
            self.t0 = t
        self.buf.append(([cv2.resize(f, (96, 72), interpolation=cv2.INTER_AREA) for f in frames], act, lives, first))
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
        jp = [cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1] for row in buf for f in row[0]]
        off = np.cumsum([0] + [len(j) for j in jp])
        np.savez(self.dir / f"a{t0:08d}.npz", jpg=np.concatenate(jp), off=off, act=np.stack([r[1] for r in buf]), lives=np.stack([r[2] for r in buf]),
                 first=np.stack([r[3] for r in buf]), n=len(buf[0][0]))

    def close(self):
        self.flush()
        for th in self.threads:
            th.join()


class Frames:
    def __init__(self, run, every=10, size=(256, 192), chunk=600):
        self.dir, self.every, self.size, self.chunk, self.buf, self.threads = Path(run) / "frames", every, size, chunk, [], []
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, frames):
        if t % self.every == 0:
            self.buf.append((t, [cv2.resize(f, self.size, interpolation=cv2.INTER_AREA) for f in frames]))
            if len(self.buf) * self.every >= self.chunk:
                self.flush()

    def flush(self):
        if self.buf:
            buf, self.buf = self.buf, []
            th = threading.Thread(target=self._write, args=(buf,), daemon=True)
            th.start()
            self.threads = [x for x in self.threads if x.is_alive()] + [th]

    def _write(self, buf):
        jp = [cv2.imencode(".jpg", np.ascontiguousarray(f[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1] for _, fs in buf for f in fs]
        n = len(buf[0][1])
        np.savez(self.dir / f"f{buf[0][0]:08d}.npz", jpg=np.concatenate(jp), off=np.cumsum([0] + [len(j) for j in jp]), tick=np.repeat([t for t, _ in buf], n), body=np.tile(np.arange(n), len(buf)))

    def close(self):
        self.flush()
        for th in self.threads:
            th.join()


class Trace:
    def __init__(self, run, agent, after=200, back=200):
        self.path, self.agent, self.after, self.back, self.rec, self.done, self.ring = Path(run) / "trace.json", agent, after, back, None, False, []

    @torch.no_grad()
    def probs(self, h, z):
        a = self.agent
        with a.amp():
            f = torch.cat([h, z], -1)
            g0, m0 = torch.zeros_like(f), torch.zeros(len(f), device=f.device)
            p, b = policy(a.actor(f, g0, m0))
            r, v = a.twohot.mean(a.rew(f)), a.value(f, g0, m0)
            ph = a.phi(f.float()) if a.depth else None
        return {"stick": p[0].float().cpu().numpy().round(4).tolist(), "buttons": b[0].float().cpu().numpy().round(4).tolist(), "reward_pred": round(float(r[0]), 4), "value": round(float(v[0]), 4)} | (
            {"phi_minutes": round(float(ph[0]), 4)} if ph is not None else {})

    def tick(self, t, frames, act):
        a = self.agent
        self.ring = (self.ring + [(t, a.h.clone(), a.z.clone(), act.copy(), np.stack([cv2.resize(f, (160, 120), interpolation=cv2.INTER_AREA) for f in frames]))])[-(self.back + 1):]
        if self.rec is not None and not self.done and a.updates >= self.rec["updates_at_event"] + self.after:
            self.rec["after"] = self.probs(self.h0, self.z0)
            self.rec["updates_after"] = a.updates
            b, c = np.array(self.rec["before"]["stick"]), np.array(self.rec["after"]["stick"])
            self.rec["stick_tv_distance"] = round(float(0.5 * np.abs(b - c).sum()), 4)
            self.rec["button_change"] = (np.array(self.rec["after"]["buttons"]) - np.array(self.rec["before"]["buttons"])).round(4).tolist()
            self.rec["value_change"] = round(self.rec["after"]["value"] - self.rec["before"]["value"], 4)
            self.path.write_text(json.dumps(self.rec, indent=1))
            self.done = True

    def event(self, e, row, value):
        a = self.agent
        if self.rec is not None or not a.learn or a.online == 0:
            return
        i = e["body"]
        old = [r for r in self.ring if r[0] <= e["a"]]
        if not old:
            return
        t0, h0, z0, a0, f0 = old[max(0, len(old) - 10)]
        slot = row % a.replay.c
        self.rec = {"body": i, "kind": e["kind"], "paid": e.get("paid"), "fade": [e["a"], e["b"]], "state_tick": int(t0), "updates_at_event": a.updates, "reward_written": value,
                    "stored_row": {"row": int(row), "slot": int(slot), "reward": float(a.replay.r[slot, i]), "depth": float(a.replay.d[slot, i]), "return_G": float(a.replay.G[slot, i]),
                                   "return_Gd": float(a.replay.Gd[slot, i]), "elapsed_ticks": int(a.replay.el[slot, i]), "first": bool(a.replay.f[slot, i]), "prev_action": a.replay.a[slot, i].tolist()},
                    "executed_pads": [r[3][i].tolist() for r in old], "before": self.probs(h0[i:i + 1], z0[i:i + 1])}
        self.h0, self.z0 = h0[i:i + 1], z0[i:i + 1]
        tiles = [r[4][i] for r in old[-12:]]
        tiles += [np.zeros_like(tiles[0])] * (12 - len(tiles))
        cv2.imwrite(str(self.path.with_suffix(".jpg")), np.concatenate([np.concatenate(tiles[j:j + 6], 1) for j in (0, 6)], 0)[..., ::-1])


ROUTE, STRIDE, AHEAD, NEAR, EVERY = 1200, 16, 3, 6.0, 5


class Goals:
    def __init__(self, agent, n, stores=None, per_depth=200, retry=150, seed=0):
        self.ag, self.n, self.retry_t, self.rng, self.stores = agent, n, retry, np.random.default_rng(seed), stores
        self.lib, self.depth, self.goal = [], np.zeros(n, int), np.full(n, -1)
        self.since, self.retry, self.budget, self.anchor, self.prog = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.full(n, -1)
        self.route = [None] * n
        self.stats = {"set": 0, "reached": 0, "timeout": 0, "none": 0, "added": 0, "lost": 0}
        if stores is not None:
            by = {}
            for j, row, i, d in stores.arrivals():
                by.setdefault(d, []).append((j, row, i))
            for d, lst in sorted(by.items()):
                for k in self.rng.permutation(len(lst))[:per_depth]:
                    j, row, i = lst[k]
                    it, lo = stores.items[j], max(0, row - ROUTE)
                    back = np.flatnonzero(it["first"][lo:row, i] | (it["r"][lo:row, i] != 0))
                    self.lib.append({"depth": int(d), "src": "store", "ref": (j, lo + int(back[-1]) if len(back) else lo, row, i)})

    def feats(self, e):
        if e["src"] == "store":
            j, s, row, i = e["ref"]
            x, a, _, f = self.stores.seq(j, s, i, row - s + 1)[:4]
        else:
            rp, (s, row, i) = self.ag.replay, e["ref"]
            if not (rp.t - rp.c <= s and row < rp.t):
                return None
            k = np.arange(s, row + 1) % rp.c
            x, a, f = rp.x[k, i], rp.a[k, i], rp.f[k, i]
        f = f.copy()
        f[0] = True
        w = self.ag.window_feat(x[None], a[None], f[None]) if len(x) <= WIN else None
        if w is None:
            with torch.no_grad(), self.ag.amp():
                h, z, _, _ = self.ag.observe_seq(torch.as_tensor(x[None], device=self.ag.dev), onehot(torch.as_tensor(a[None], device=self.ag.dev)), torch.as_tensor(f[None], device=self.ag.dev))
            fe = torch.cat([h[0], z[0]], -1).float()
            idx = sorted(set(range(0, len(fe), STRIDE)) | {len(fe) - 1})
            return fe[idx]
        return w

    def choose(self, i, t):
        c = [k for k, e in enumerate(self.lib) if e["depth"] == self.depth[i] + 1]
        for k in self.rng.permutation(c)[:4] if c else []:
            fe = self.feats(self.lib[k])
            if fe is not None:
                self.route[i], self.goal[i], self.since[i], self.prog[i] = fe, k, 0, -1
                self.budget[i] = 2 * STRIDE * len(fe) + 300
                self.steer(i)
                self.stats["set"] += 1
                return
        self.goal[i], self.route[i], self.retry[i] = -1, None, t + 3 * self.retry_t
        self.ag.clear_goal(i)
        self.stats["none"] += 1

    @torch.no_grad()
    def steer(self, i):
        fe = self.route[i]
        s = torch.cat([self.ag.h[i], self.ag.z[i]], -1).float().expand(len(fe), -1)
        with self.ag.amp():
            d = self.ag.dist(s, fe).float().cpu().numpy()
        near = np.flatnonzero(d <= NEAR)
        p = int(near.max()) if len(near) else int(d.argmin())
        self.stats["lost"] += int(not len(near))
        self.prog[i] = p
        self.ag.set_goal(i, fe[min(p + AHEAD, len(fe) - 1)])

    def life(self, i, t, row):
        self.depth[i], self.anchor[i] = 0, row
        self.choose(i, t)

    def arrival(self, i, row, t):
        self.depth[i] += 1
        if self.ag.learn:
            self.lib.append({"depth": int(self.depth[i]), "src": "live", "ref": (max(int(self.anchor[i]), row - ROUTE), row, i)})
            self.stats["added"] += 1
        self.anchor[i] = row
        self.stats["reached"] += int(self.goal[i] >= 0)
        self.choose(i, t)

    def tick(self, t, first, row):
        for i in np.flatnonzero(first):
            self.life(i, t, row)
        self.since += 1
        for i in np.flatnonzero((self.goal >= 0) & (self.since > self.budget)):
            self.goal[i], self.route[i], self.retry[i] = -1, None, t + self.retry_t
            self.ag.clear_goal(i)
            self.stats["timeout"] += 1
        for i in np.flatnonzero((self.goal < 0) & (self.retry == t)):
            self.choose(i, t)
        if t % EVERY == 0:
            for i in np.flatnonzero(self.goal >= 0):
                self.steer(i)

    def report(self):
        on = [i for i in range(self.n) if self.route[i] is not None]
        out = dict(self.stats) | {"depth_max": int(self.depth.max()), "depth_mean": round(float(self.depth.mean()), 3), "with_goal": len(on),
                                  "route_progress": round(float(np.mean([(self.prog[i] + 1) / len(self.route[i]) for i in on])), 3) if on else None,
                                  "library": {int(d): sum(e["depth"] == d for e in self.lib) for d in sorted({e["depth"] for e in self.lib})}}
        self.stats = {k: 0 for k in self.stats}
        return out


@torch.no_grad()
def effect(agent, k=512):
    x, a, r, f = agent.batch()[:4]
    with agent.amp():
        h, z, _, _ = agent.observe_seq(torch.as_tensor(x[:4], device=agent.dev), onehot(torch.as_tensor(a[:4], device=agent.dev)), torch.as_tensor(f[:4], device=agent.dev))
        h, z = h[:, :-1].flatten(0, 1)[:k], z[:, :-1].flatten(0, 1)[:k]
        real = onehot(torch.as_tensor(a[:4, 1:].reshape(-1, 1 + NB)[:k], device=agent.dev))
        other = real[torch.randperm(len(real), device=agent.dev)]
        p, q = agent.rssm.prior(agent.rssm.step(h, z, real)), agent.rssm.prior(agent.rssm.step(h, z, other))
    return round(float((p * (p.log() - q.log())).sum((-2, -1)).mean()), 5)


def operate(agent, run, rng, tag):
    from couch.agent.surgery import depth_check, live_credit, surgery
    t0 = time.time()
    rep = {"tag": tag, "updates": agent.updates, "online_updates": agent.online} | surgery(agent, agent.stores, rng)
    rep |= {"live_credit": live_credit(agent, rng) if agent.replay is not None else None, "depth": depth_check(agent, rng), "seconds": round(time.time() - t0, 1)}
    with open(Path(run) / "surgery.jsonl", "a") as fh:
        fh.write(json.dumps(rep) + "\n")
    print("SURGERY " + json.dumps(rep), flush=True)
    return rep


def knobs(a):
    return dict(seed=a.seed, shuffle=bool(a.shuffle), beta=a.beta, ratio=a.ratio, cap=a.cap, size=a.size, old=a.old, batch=a.batch, plan=a.plan, plan_h=a.plan_h, explore=a.explore,
                contrast=a.contrast, contrast_mode=a.contrast_mode, goal_p=a.goal_p, kappa=a.kappa, mc=a.mc, sil=a.sil, stick=a.stick, lr=a.lr, plan_q=a.plan_q, plan_prior=a.plan_prior, plan_m=a.plan_m, place=a.place, place_kind=a.place_kind, lp=a.lp, lp_lag=a.lp_lag, lp_every=a.lp_every, lp_pay=a.lp_pay, anchor=a.anchor, actor_wait=a.actor_wait, no_camera=a.no_camera,
                depth=a.depth, depth_q=a.depth_q, hs=a.hs, dgoal=a.practice or None, hs_shuffle=a.hs_shuffle, wm_freeze=a.wm_freeze)


def hands_pre(agent, run, updates, B=32, T=64, log_every=100):
    t0, rng = time.time(), np.random.default_rng(778)
    hs = agent.hs or 1.0
    for u in range(updates):
        x, a, _, f, _, h, _, dead = agent.replay.sample(rng, B, T)
        xt, at = torch.as_tensor(x, device=agent.dev), torch.as_tensor(a, device=agent.dev)
        ft = torch.as_tensor(f, device=agent.dev)
        with torch.no_grad(), agent.amp():
            hh, zz, _, _ = agent.observe_seq(xt, onehot(at), ft)
        feat = torch.cat([hh, zz], -1).float()
        okA = ~ft[:, 1:] & ~torch.as_tensor(h, device=agent.dev)[:, 1:]
        okA[:, :8] = False
        with agent.amp():
            hl, st = agent.hindsight(feat, xt, at.float()[:, 1:], okA, ft | torch.as_tensor(dead, device=agent.dev))
        g = agent.step_opt("hands", hs * hl)
        if (u + 1) % log_every == 0:
            row = {"phase": "hands_pre", "update": u + 1, "minutes": round((time.time() - t0) / 60, 2), "g_hands": round(float(g), 4)} | {k: round(v, 5) for k, v in st.items()}
            with open(Path(run) / "log.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


def depth_pre(agent, run, updates, B=32, T=64, log_every=100):
    t0, rng = time.time(), np.random.default_rng(777)
    for u in range(updates):
        x, a, _, f, _, _, el, _ = agent.replay.sample(rng, B, T)
        with torch.no_grad(), agent.amp():
            h, z, _, _ = agent.observe_seq(torch.as_tensor(x, device=agent.dev), onehot(torch.as_tensor(a, device=agent.dev)), torch.as_tensor(f, device=agent.dev))
        el = torch.as_tensor(el, device=agent.dev).clone()
        el[:, :8] = -1
        with agent.amp():
            loss, st = agent.depth_loss(torch.cat([h, z], -1).float(), el)
        g = agent.step_opt("deep", loss)
        if (u + 1) % log_every == 0:
            row = {"phase": "depth_pre", "update": u + 1, "minutes": round((time.time() - t0) / 60, 2), "g_deep": round(float(g), 4)} | {k: round(v, 5) for k, v in st.items()}
            with open(Path(run) / "log.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


@torch.no_grad()
def depth_fill(agent, run, C=512, burn=32, bodies=16):
    rp, t0 = agent.replay, time.time()
    k = rp.order()
    R = len(k)
    ph = np.zeros((R, rp.n), np.float32)
    for b0 in range(0, rp.n, bodies):
        bs = np.arange(b0, min(rp.n, b0 + bodies))
        for s in range(0, R, C):
            lo, hi = max(0, s - burn), min(R, s + C)
            kk = k[lo:hi][:, None]
            x, a, f = rp.x[kk, bs[None]].swapaxes(0, 1), rp.a[kk, bs[None]].swapaxes(0, 1), rp.f[kk, bs[None]].swapaxes(0, 1).copy()
            f[:, 0] = True
            with agent.amp():
                h, z, _, _ = agent.observe_seq(torch.as_tensor(x, device=agent.dev), onehot(torch.as_tensor(a, device=agent.dev)), torch.as_tensor(f, device=agent.dev))
                p = agent.phi(torch.cat([h, z], -1).float()).float().cpu().numpy()
            ph[s:hi, bs] = p[:, s - lo:].T
    F_, D_ = rp.f[k], rp.dead[k]
    d = np.zeros((R, rp.n), np.float32)
    d[1:] = np.where(F_[1:], 0.0, (ph[1:] - ph[:-1]) * agent.depth)
    Gd, g = np.zeros((R, rp.n), np.float32), np.zeros(rp.n, np.float32)
    for t in range(R - 2, -1, -1):
        g = np.where(F_[t + 1], 0.0, d[t + 1] + GAMMA * g * ~D_[t + 1]).astype(np.float32)
        Gd[t] = g
    rp.d[k], rp.Gd[k] = d, Gd
    out = {"phase": "depth_fill", "rows": int(R * rp.n), "seconds": round(time.time() - t0, 1), "phi_mean": round(float(ph.mean()), 4), "phi_p90": round(float(np.percentile(ph, 90)), 4),
           "d_pos_sum": round(float(d[d > 0].sum()), 3), "d_neg_sum": round(float(d[d < 0].sum()), 3), "Gd_mean": round(float(Gd.mean()), 4)}
    with open(Path(run) / "log.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(json.dumps(out), flush=True)
    return out


def stores_of(a):
    return [s for s in a.stores.split(",") if s] or [str(Path("/home/yezus/agent") / x["store"]) for x in json.load(open(CLEAN))["clean"]]


def publish(agent, run):
    tmp = Path(run) / "pub.tmp"
    torch.save({"model": agent.state_dict(), "updates": agent.updates, "online": agent.online}, tmp)
    os.replace(tmp, Path(run) / "pub.pt")


def learner(cfg, src, arrays):
    a = argparse.Namespace(**cfg)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dev = torch.device(a.learn_device)
    torch.cuda.set_device(dev)
    run = Path(a.run)
    agent = load(src, a.envs, dev, learn=True, replay=False, arrays=arrays, **knobs(a))
    if a.lp_init:
        agent.lp_seed(a.lp_init)
    if agent.anchor > 0:
        agent.set_parent()
    place_init(agent, a.place_init)
    if a.old > 0:
        agent.stores = Stores(stores_of(a), Path(a.labels or run.parent / "labels"), log=lambda s: open(run / "stores.jsonl", "a").write(s + "\n"), focus=a.focus, blind=bool(a.shuffle), seed=a.seed,
                              arrivals=bool(a.store_arrivals))
        if agent.shuffle:
            agent.prefill()
        agent.stores.start(a.seed, agent.T, workers=12)
    rng = np.random.default_rng(54321)
    publish(agent, run)
    t0 = t_pub = t_log = t_op = t_keep = time.time()
    last = (agent.updates, agent.replay.t, t0)
    parent = torch.multiprocessing.parent_process()
    while not (run / "STOP_LEARN").exists() and (parent is None or parent.is_alive()):
        if not agent.due():
            time.sleep(0.01)
            continue
        agent.train_step(log=agent.updates % 25 == 0)
        agent.online += 1
        now = time.time()
        if now - t_pub >= a.pub_every:
            publish(agent, run)
            t_pub = now
        if now - t_log >= a.log_every:
            u, t, w = last
            row = {"phase": "learner", "minutes": round((now - t0) / 60, 2), "updates": agent.updates, "online_updates": agent.online, "replay_t": agent.replay.t,
                   "updates_per_s": round((agent.updates - u) / (now - w), 2), "replayed_per_new_step": round((agent.updates - u) * agent.B * agent.T / max(1, (agent.replay.t - t) * agent.n), 2)}
            row |= {k: round(v, 5) for k, v in agent.stats.items()}
            with open(run / "learn.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            last, t_log = (agent.updates, agent.replay.t, now), now
        if agent.stores is not None and now - t_op >= 300:
            operate(agent, run, rng, f"learner u{agent.updates}")
            t_op = time.time()
        if a.keep_min and now - t_keep >= a.keep_min * 60:
            agent.save(run / f"ckpt_u{agent.updates}.pt")
            t_keep = now
    agent.save(run / "learner.pt")
    publish(agent, run)


def offline(agent, run, updates, log_every=200, every=2000, keep=False):
    t0, last, rng = time.time(), time.time(), np.random.default_rng(12345)
    operate(agent, run, rng, "offline 0")
    for u in range(updates):
        s = agent.train_step(log=(u + 1) % log_every == 0)
        if (u + 1) % log_every == 0:
            now = time.time()
            row = {"phase": "offline", "updates": agent.updates, "minutes": round((now - t0) / 60, 2), "updates_per_s": round(log_every / (now - last), 2)} | {k: round(v, 5) for k, v in s.items()}
            if (u + 1) % (log_every * 5) == 0:
                row["action_effect_kl"] = effect(agent)
            with open(Path(run) / "log.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            last = now
        if (u + 1) % every == 0:
            operate(agent, run, rng, f"offline {u + 1}")
            agent.save(Path(run) / "parent.pt")
            if keep:
                agent.save(Path(run) / f"ckpt_u{agent.updates}.pt")
        if (Path(run) / "STOP").exists():
            break
    operate(agent, run, rng, "offline end")


def loop(env, agent, senses, run, n, stop, telem=None, archive=None, trace=None, marks=(), log_every=60.0, rt=False, goals=None, keep_min=0.0, pub=None, nov=None, arrive=True, fr=None, gate=None, look=None, bored=0, depth=False,
         practice=None, chooser=None, wander=None, capture=None):
    import collections
    run = Path(run)
    t = agent.steps
    off = (agent.replay.t - agent.steps) if agent.learn else 0
    pend, pays = collections.deque(), Pays(run) if (nov is not None or fr is not None) else None
    dpend, prev_ph, acc_d = collections.deque(), np.full(n, -1.0, np.float32), np.zeros(n, np.float32)
    depth = bool(depth and agent.depth)
    if nov is not None:
        nov.refresh()
    if fr is not None:
        fr.refresh()
    since = np.zeros(n, int)
    frames = env.step(pads(np.tile(np.array([12] + [0] * NB, np.uint8), (n, 1)), n))
    t_wall, t_log, last = time.time(), time.time(), {"t": t, "u": agent.updates, "time": time.time()}
    t_op, rng_op, t_keep = time.time(), np.random.default_rng(54321), time.time()
    fresh = lambda: {"death": 0, "arrival": 0, "paid": 0, "unread": 0, "gameover": 0, "bored": 0, "written": 0, "novel_written": 0, "late": 0, "look_ticks": 0, "press": np.zeros(NB), "ticks": 0, "lat": [], "age": [], "stick": np.zeros(STICK),
                     "depth_pos": 0.0, "depth_neg": 0.0, "depth_writes": 0, "depth_late": 0, "phi_sum": 0.0, "phi_max": 0.0, "phi_n": 0, "practice_written": 0}
    acc = fresh()
    while not stop(t, time.time() - t_wall):
        first = env.dones()
        tok, lives, dark, events = senses(t, frames, first)
        restart, why = np.zeros(n, bool), np.zeros(n, bool)
        for e in events:
            acc[e["kind"]] = acc.get(e["kind"], 0) + 1
            v = -1.0 if e["kind"] == "death" else 1.0 if e["kind"] == "arrival" and e.get("paid") and arrive else 0.0
            acc["paid"] += int(bool(e.get("paid")))
            if e.get("gameover"):
                restart[e["body"]] = True
                acc["gameover"] += 1
            if v and agent.learn:
                ok = agent.replay.reward(e["b"] + off, e["body"], v)
                acc["written" if ok else "late"] += 1
                if trace is not None:
                    trace.event(e, e["b"] + off, v)
            if goals is not None:
                if e["kind"] == "death":
                    goals.life(e["body"], t, e["b"] + off)
                elif e["kind"] == "arrival" and e.get("paid"):
                    goals.arrival(e["body"], e["b"] + off, t)
            if practice is not None and e["kind"] == "death":
                practice.death(e["body"], t)
            with open(run / "events.jsonl", "a") as fh:
                fh.write(json.dumps({"kind": "fade", "tick": int(t), "reward": v} | {k: (v_ if not isinstance(v_, np.generic) else v_.item()) for k, v_ in e.items()}) + "\n")
        row = agent.observe(tok, np.zeros(n, np.float32), first)
        if practice is not None:
            if chooser is not None:
                chooser.step(time.time())
            for i, v in practice.step(t, tok, first, dark, row, frames):
                if agent.learn:
                    ok = agent.replay.reward(row, int(i), float(v))
                    acc["practice_written" if ok else "late"] += 1
                    if trace is not None and ok and v >= practice.w_goal:
                        trace.event({"body": int(i), "a": t, "b": t, "kind": "practice", "paid": True}, row, float(v))
            agent.set_goal_desc(practice.gdesc, practice.gmask)
        if depth:
            ph = agent.phi_now()
            dphi = np.where(first | (prev_ph < 0), 0.0, (ph - prev_ph) * agent.depth).astype(np.float32)
            prev_ph = ph
            acc["phi_sum"], acc["phi_max"], acc["phi_n"] = acc["phi_sum"] + float(ph.sum()), max(acc["phi_max"], float(ph.max())), acc["phi_n"] + n
            if agent.learn:
                acc_d += dphi
                for i in np.flatnonzero(np.abs(acc_d) >= 0.005):
                    dpend.append((row, int(i), float(acc_d[i]), t))
                    acc_d[i] = 0.0
                while dpend and dpend[0][0] <= row - DELAY:
                    row_, i_, v_, tick_ = dpend.popleft()
                    ok = agent.replay.depth(row_, i_, v_)
                    acc["depth_writes" if ok else "depth_late"] += 1
                    acc["depth_pos" if v_ > 0 else "depth_neg"] += v_ if ok else 0.0
                    if trace is not None and ok and v_ >= 0.05:
                        trace.event({"body": i_, "a": tick_, "b": tick_, "kind": "depth", "paid": True}, row_, v_)
        if nov is not None:
            _, info = nov.step(tok, first, dark)
            if info:
                pays.add(t, info)
                pend.extend((t + off, i, v_, t) for i, v_, _, _ in info)
            while pend and pend[0][0] <= t + off - DELAY:
                row_, i_, v_, tick_ = pend.popleft()
                if agent.learn:
                    ok = agent.replay.reward(row_, i_, v_)
                    acc["novel_written" if ok else "late"] += 1
                    if trace is not None and ok and v_ >= 0.5 * nov.unit:
                        trace.event({"body": i_, "a": tick_, "b": tick_, "kind": "novel", "paid": True}, row_, v_)
            if pub is None and agent.learn and t % 600 == 0:
                nov.refresh()
        if fr is not None:
            since = np.where(first, 0, since + 1)
            _, info = fr.step(tok, gate.step(agent.prev, first, dark), live=~dark)
            if info:
                pays.add(t, info)
                pend.extend((t + off, i, v_, t) for i, v_, _, _ in info)
                since[[i for i, *_ in info]] = 0
            while pend and pend[0][0] <= t + off - DELAY:
                row_, i_, v_, tick_ = pend.popleft()
                if agent.learn:
                    ok = agent.replay.reward(row_, i_, v_)
                    acc["novel_written" if ok else "late"] += 1
                    if trace is not None and ok:
                        trace.event({"body": i_, "a": tick_, "b": tick_, "kind": "frontier", "paid": True}, row_, v_)
            if bored:
                for i in np.flatnonzero(since > bored):
                    restart[i], since[i], why[i] = True, 0, True
                    acc["bored"] += 1
        if goals is not None:
            goals.tick(t, first, t + off)
        act = agent.act()
        if look is not None:
            act, on = look.apply(act, first)
            agent.prev, agent.held = act.copy(), agent.held | on
            acc["look_ticks"] += int(on.sum())
        if wander is not None:
            wild = practice.wild & ~np.asarray(first, bool)
            act, cont = wander.apply(act, wild)
            agent.prev, agent.held = act.copy(), np.where(wild, cont, agent.held)
        if trace is not None:
            trace.tick(t, frames, act)
        if archive is not None:
            archive.add(t, frames, act, lives, first)
        if restart.any():
            env.restart(restart)
            with open(run / "events.jsonl", "a") as fh:
                for i in np.flatnonzero(restart):
                    fh.write(json.dumps({"kind": "reset", "env": int(i), "tick": int(t), "why": "no new place for the boredom limit (own drive)" if why[i] else "game over (own sense)"}) + "\n")
        frames = env.step(pads(act, n))
        if telem is not None:
            telem.add(t, env.telem())
        if capture is not None:
            capture.add(t, frames)
        acc["press"] += act[:, 1:].sum(0)
        acc["stick"] += np.bincount(act[:, 0], minlength=STICK)
        acc["ticks"] += n
        if rt:
            lat = env.latency_ms()
            acc["lat"] += lat[np.isfinite(lat)].tolist()
            acc["age"] += env.stats()["frame_age_ms"].tolist()
        if agent.learn and pub is None:
            agent.train()
        elif pub is not None and time.time() - pub["check"] >= 5:
            pub["check"] = time.time()
            if not pub["proc"].is_alive():
                raise RuntimeError(f"the learner process exited with code {pub['proc'].exitcode}")
            m = pub["path"].stat().st_mtime_ns if pub["path"].exists() else 0
            if m != pub["mtime"]:
                sd = torch.load(pub["path"], map_location=agent.dev, weights_only=False)
                agent.load_state_dict(sd["model"])
                agent.updates, agent.online, pub["mtime"] = sd["updates"], sd["online"], m
                if nov is not None:
                    nov.refresh()
                if fr is not None:
                    fr.refresh()
        t += 1
        bh = t * n / 36000
        while marks and bh >= marks[0]:
            agent.save(run / f"ckpt_{marks.pop(0):g}h.pt")
        if time.time() - t_log >= log_every:
            now = time.time()
            p = acc["stick"] / max(acc["stick"].sum(), 1)
            row = {"tick": t, "minutes": (now - t_wall) / 60, "body_hours": round(bh, 4), "updates": agent.updates, "online_updates": agent.online,
                   "env_steps_per_s": round((t - last["t"]) * n / (now - last["time"]), 1), "updates_per_s": round((agent.updates - last["u"]) / (now - last["time"]), 2),
                   **{k: acc[k] for k in ("death", "arrival", "paid", "unread", "gameover", "bored", "written", "novel_written", "late", "look_ticks")}, "press": dict(zip(BUTTONS[:NB], (acc["press"] / max(acc["ticks"], 1)).round(4).tolist())),
                   "stick_entropy": round(float(-(p[p > 0] * np.log(p[p > 0])).sum()), 3), "lives": lives.tolist()}
            if depth:
                row |= {"phi_mean": round(acc["phi_sum"] / max(acc["phi_n"], 1), 4), "phi_max": round(acc["phi_max"], 4), "depth_pos": round(acc["depth_pos"], 4), "depth_neg": round(acc["depth_neg"], 4),
                        "depth_writes": acc["depth_writes"], "depth_late": acc["depth_late"]}
            if practice is not None:
                row |= {"practice": practice.report(), "practice_written": acc["practice_written"]} | ({"chooser": chooser.report()} if chooser is not None else {})
                if practice.learn:
                    practice.save(run / "practice.tmp")
                    os.replace(run / "practice.tmp", run / "practice.pt")
            if rt and acc["lat"]:
                row |= {"capture_to_pad_ms_p50": round(float(np.percentile(acc["lat"], 50)), 2), "capture_to_pad_ms_p99": round(float(np.percentile(acc["lat"], 99)), 2),
                        "frame_age_ms_p99": round(float(np.percentile(acc["age"], 99)), 2), "deadline": env.deadline_stats()}
            if goals is not None:
                row["goals"] = goals.report()
                gd = agent.goal_dist()
                row["goal_dist_mean"] = round(float(gd[goals.goal >= 0].mean()), 3) if (goals.goal >= 0).any() else None
            row |= {k: round(v, 4) for k, v in agent.plan_stats.items()}
            if nov is not None:
                row["novelty"] = nov.report()
            if fr is not None:
                row["frontier"] = fr.report()
            if agent.learn and agent.online and pub is None:
                row |= {k: round(v, 5) for k, v in agent.stats.items()} | {"action_effect_kl": effect(agent)}
            with open(run / "log.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            last, t_log, acc = {"t": t, "u": agent.updates, "time": now}, now, fresh()
        if agent.learn and pub is None and agent.stores is not None and time.time() - t_op >= 300:
            operate(agent, run, rng_op, f"online tick {t}")
            t_op = time.time()
        if agent.learn and pub is None and keep_min and time.time() - t_keep >= keep_min * 60:
            agent.save(run / f"ckpt_u{agent.updates}.pt")
            t_keep = time.time()
        if (run / "STOP").exists():
            break
    while dpend:
        row_, i_, v_, _ = dpend.popleft()
        agent.replay.depth(row_, i_, v_)
    if nov is not None or fr is not None:
        while pend:
            row_, i_, v_, _ = pend.popleft()
            if agent.learn:
                agent.replay.reward(row_, i_, v_)
        pays.flush()
    if nov is not None:
        nov.save(run / "novelty.pt")
    if practice is not None and practice.learn:
        practice.save(run / "practice.pt")
    if fr is not None:
        fr.save(run / "frontier.pt")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--hours", type=float, default=0.0, help="stop after this many game body-hours of online play")
    ap.add_argument("--minutes", type=float, default=0.0, help="stop after this many wall minutes of online play")
    ap.add_argument("--rt", type=int, default=0, help="the real-time fleet (frozen reads); 0 = lock-step")
    ap.add_argument("--frozen", type=int, default=0)
    ap.add_argument("--ckpt", default="", help="start from this checkpoint")
    ap.add_argument("--resume", type=int, default=1, help="continue <run>/learner.pt with its replay if present")
    ap.add_argument("--offline", type=int, default=0, help="updates on the clean own-play stores before any new play (sleep); parent.pt is saved after them")
    ap.add_argument("--stores", default="", help="comma-separated stores; default: every store in CLEAN_STORES.json")
    ap.add_argument("--old", type=float, default=0.5, help="share of each online batch drawn from the stored own play")
    ap.add_argument("--shuffle", type=int, default=0, help="the shuffled-reward twin: reward targets and imagined rewards permuted within each batch")
    ap.add_argument("--beta", type=float, default=0.05, help="curiosity weight: its normalised advantage (ensemble disagreement, own critic and scale) is added at this weight to the outcome advantage (-1 per life lost, +1 per new scene)")
    ap.add_argument("--ratio", type=float, default=64.0, help="replayed online steps per online environment step")
    ap.add_argument("--cap", type=int, default=600_000)
    ap.add_argument("--size", default="S")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy-seed", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--gpus", default="2", help="CUDA indices the games render on")
    ap.add_argument("--marks", default="", help="online game body-hours at which ckpt_<h>h.pt is saved")
    ap.add_argument("--restart-every", type=float, default=30.0, help="lock-step: relaunch each game after this many game-minutes, keeping its save (H4 game restart)")
    ap.add_argument("--archive", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--focus", type=float, default=0.25, help="share of stored sequences sampled around a sensed death or new-scene arrival (event-prioritised replay)")
    ap.add_argument("--surgery-every", type=int, default=2000)
    ap.add_argument("--plan", type=int, default=32, help="candidate futures imagined per body per tick; the best first press is taken (1 = act from the actor alone)")
    ap.add_argument("--plan-h", type=int, default=10)
    ap.add_argument("--plan-prior", type=float, default=0.02, help="search adds this weight x the actor's log-probability of each candidate press (presses the agent rarely makes need a larger imagined value gain; R164: camera exploit)")
    ap.add_argument("--log-every", type=float, default=60.0, help="seconds between log rows")
    ap.add_argument("--plan-m", type=int, default=8, help="sampled imagined rollouts averaged per search candidate (the critic is trained on sampled latent states only)")
    ap.add_argument("--plan-q", type=float, default=0.0, help="search ranks end states by this quantile of the outcome head's predicted distribution of real returns (0 = the critic's mean)")
    ap.add_argument("--explore", type=float, default=0.2, help="share of ticks that take the actor's own sample instead of the plan's best")
    ap.add_argument("--sil", type=float, default=1.0, help="weight of self-imitation: each remembered press is imitated in proportion to how far its exact discounted return beat the critic's value of that moment (presses that did no better are not imitated)")
    ap.add_argument("--stick", type=float, default=None, help="each tick, the previous pad is held with this probability instead of the actor's new sample (default: the checkpoint's)")
    ap.add_argument("--learn-device", default="", help="train in a separate process on this device while the play loop runs (shared replay; weights published every --pub-every s)")
    ap.add_argument("--pub-every", type=float, default=15.0)
    ap.add_argument("--load-replay", type=int, default=1, help="when starting from a checkpoint, also load its saved replay (<stem>_replay.npz) if the body count matches")
    ap.add_argument("--mc", type=float, default=1.0, help="weight of the critic loss toward each remembered tick's exact discounted return of sensed rewards (credit along all of remembered time, gamma 0.997)")
    ap.add_argument("--lr", type=float, default=1e-4, help="actor and critic learning rate")
    ap.add_argument("--offline-beta", type=float, default=0.0, help="curiosity weight (on its normalised advantage) while learning offline from stored play")
    ap.add_argument("--fresh-heads", type=int, default=0, help="with --init: re-initialise the reward head, critic and actor (the world model is kept), so the arm learns them only from its own targets")
    ap.add_argument("--keep", type=int, default=0, help="keep a checkpoint ckpt_u<updates>.pt at every surgery point (for frozen gameplay reads during training)")
    ap.add_argument("--keep-min", type=float, default=0.0, help="live play: keep a checkpoint ckpt_u<updates>.pt every this many wall minutes")
    ap.add_argument("--kappa", type=float, default=0.05, help="planner penalty per unit of normalised world-model disagreement (pessimism toward imagined futures the model is unsure of)")
    ap.add_argument("--contrast", type=float, default=1.0, help="weight of the own-command loss: imagined futures under the executed pads must beat swapped pads")
    ap.add_argument("--contrast-mode", choices=("visual", "visual_shuffled", "legacy"), default=None)
    ap.add_argument("--goal-p", type=float, default=0.25, help="share of imagined starts given a hindsight goal (a state the same play reached 4-48 ticks later)")
    ap.add_argument("--goals", type=int, default=1, help="real play pursues remembered arrival states one scene deeper than the body's own life so far")
    ap.add_argument("--labels", default="", help="the own-sense label cache of the stores (default <run>/../labels)")
    ap.add_argument("--init", default="", help="initialise matching weights from this checkpoint (e.g. a world model pretrained by an earlier card), non-strict")
    ap.add_argument("--novel", type=int, default=0, help="the place drive: a body pays itself unit x exp(-e/habit) on reaching a place it has not reached this session, e = ticks any body has spent at that place before (place = the learned place sense within its own radius)")
    ap.add_argument("--novel-unit", type=float, default=0.1)
    ap.add_argument("--novel-floor", type=float, default=0.0)
    ap.add_argument("--novel-shape", default="exp", help="exp: habituation exp(-e/habit); sqrt: 1/sqrt(1 + e/habit)")
    ap.add_argument("--habit", type=float, default=30.0, help="ticks of exposure at which a place's pay has fallen to 1/e")
    ap.add_argument("--novel-cap", type=int, default=65536, help="places kept in the lifelong memory")
    ap.add_argument("--arrive", type=int, default=1, help="pay +1 for a new-scene arrival at a fade (the 10-28 drive); 0 = deaths only from the fade sense")
    ap.add_argument("--store-arrivals", type=int, default=1, help="keep the +1 arrival pays of the stored play and of a loaded replay; 0 = keep only their deaths")
    ap.add_argument("--place", type=float, default=None, help="weight of the place sense's temporal loss in each update (0 = not trained)")
    ap.add_argument("--place-init", default="", help="load the place sense and its radius from this file (scripts/novelty_audit.py output)")
    ap.add_argument("--prime", type=int, default=0, help="before play, build the place memory (places and exposure) from the agent's own loaded replay, its life so far")
    ap.add_argument("--place-kind", default=None, help="v2: the width-pooled place sense trained with reafference positives (couch/agent/drives.py)")
    ap.add_argument("--frontier", type=float, default=0.0, help="the frontier drive: pay this for a place no body of the lineage has reached, only while the efference gate is open (0 = off)")
    ap.add_argument("--gate-window", type=int, default=20, help="the gate stays shut this many ticks after any own camera press and at a life start")
    ap.add_argument("--gate-move", type=int, default=10, help="the gate opens only if the stick was pushed on this many of the last --gate-window ticks")
    ap.add_argument("--look", type=float, default=0.0, help="per-tick chance to start a look-around chunk (stick neutral, three camera taps; logged as held, never imitated)")
    ap.add_argument("--bored", type=float, default=0.0, help="restart a body's game after this many game-minutes without a frontier pay (own drive; 0 = off)")
    ap.add_argument("--frontier-cap", type=int, default=65536)
    ap.add_argument("--lp", type=int, default=None, help="1: the curiosity stream pays learning progress (an older world-model snapshot's k-step prediction error minus the current one's on the freshest own play, learned by a head and paid in imagination) instead of ensemble disagreement")
    ap.add_argument("--lp-lag", type=int, default=None, help="updates between the old snapshot and the current world model")
    ap.add_argument("--lp-every", type=int, default=None, help="updates between snapshots")
    ap.add_argument("--no-camera", type=int, default=None, help="1: the agent has no camera buttons (C bits zeroed in acting, search and imagination); the game's own camera still follows")
    ap.add_argument("--lp-init", default="", help="an earlier checkpoint of the lineage whose world model is the first old snapshot, so learning progress is paid from the first update")
    ap.add_argument("--anchor", type=float, default=None, help="weight of KL(parent actor || actor) on real batch states, the starting policy kept as a leash")
    ap.add_argument("--actor-wait", type=int, default=None, help="updates of this process before the actor starts updating (critic and heads adapt first)")
    ap.add_argument("--lp-pay", type=float, default=None, help="the learner also writes this x the positive normalised learning progress of the freshest own rows back into the replay as a sensed reward (exact returns, critic, self-imitation)")
    ap.add_argument("--depth", type=float, default=None, help="the depth drive: every tick a body earns this x the change of its depth (minutes), depth = the --depth-q quantile of the game time since power-on at which the lineage's own play has reached a state like this one (a learned head on the world model's state); 0 = off")
    ap.add_argument("--depth-q", type=float, default=None, help="quantile of the remembered arrival times that defines depth (0.1: about the fastest the agent has got here)")
    ap.add_argument("--depth-pre", type=int, default=0, help="before play, train the depth head this many updates on the loaded replay and write the replay's depth rewards with it")
    ap.add_argument("--practice", type=int, default=0, help="1: every body always holds a goal from its lineage's own memory (a rarely reached moment that an earlier life reached 3-30 s after a moment that looks like this one), follows that life's route by view-matched waypoints, and pays itself per waypoint and on arrival; the actor reads the next waypoint's view")
    ap.add_argument("--practice-mem", default="", help="load the goal memory from this file (frozen reads: read-only)")
    ap.add_argument("--practice-gate", type=float, default=0.0, help="practise only where the view's cluster was reached by no more distinct lives than this quantile of the memory (0 = everywhere); elsewhere the body acts without a goal")
    ap.add_argument("--practice-far", type=int, default=300, help="ticks after a matched remembered moment within which its life's goal may lie")
    ap.add_argument("--practice-wander", type=int, default=0, help="training only: where practice rests at the frontier (a view whose cluster is under the gate), the body wanders this many ticks instead of handing back to the habit - stick directions drawn at random and held for heavy-tailed spans (a Levy walk), buttons from its own policy; 0 = the habit acts (needs --practice-gate)")
    ap.add_argument("--hs", type=float, default=None, help="weight of weighted hindsight imitation in the actor: every fresh remembered decision is imitated toward the view the same life reached 1-48 ticks later, weighted by how much it closed the reach distance")
    ap.add_argument("--hands-pre", type=int, default=0, help="before play, train the hands (a goal-conditioned copy of the actor, used only while a goal is set) this many updates by weighted hindsight on the loaded replay")
    ap.add_argument("--hs-shuffle", type=int, default=None, help="1: the control - the hands learn from goals drawn from random other rows instead of the same life's future")
    ap.add_argument("--wm-freeze", type=int, default=None, help="1: the world model (encoder, dynamics, decoder, reward and reach heads) never updates, so a frozen actor reads the inputs it was trained on")
    ap.add_argument("--chooser", type=int, default=0, help="1: the thinker sees a sheet of the agent's own rarest remembered moments with the brief every --chooser-every s and picks one to practise; the practice engine favours routes to it (it never scores outcomes)")
    ap.add_argument("--chooser-every", type=float, default=180.0)
    ap.add_argument("--chooser-model", default="gpt-6.1-terra")
    ap.add_argument("--chooser-effort", default="medium")
    ap.add_argument("--chooser-cap", type=int, default=40, help="no thinker call once the weekly Codex meter reaches this percent")
    ap.add_argument("--frames", type=int, default=0, help="1: save one frame per body per game-second at 256x192 (JPEG) under frames/, keyed by the tick of its telemetry row")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    (run / "STOP_LEARN").unlink(missing_ok=True)
    own = run / "learner.pt"
    src = str(own) if a.resume and own.exists() and not a.frozen else a.ckpt
    split = bool(a.learn_device) and not a.frozen
    if split and (a.offline or a.init or a.goals):
        raise SystemExit("--learn-device runs live learning only (no --offline, --init or --goals)")
    agent = load(src, a.envs, dev, learn=not a.frozen, replay=bool(a.load_replay), **knobs(a))
    if not a.frozen and a.lp_init:
        agent.lp_seed(a.lp_init)
    if not a.frozen and agent.anchor > 0:
        agent.set_parent()
    if a.policy_seed is not None:
        torch.manual_seed(a.policy_seed)
        agent.arng = np.random.default_rng([a.policy_seed, 99])
    place_init(agent, a.place_init)
    if not a.frozen and not a.store_arrivals and agent.replay is not None:
        agent.replay.drop_arrivals()
    if a.init and not src:
        sd = torch.load(a.init, map_location=dev, weights_only=False)["model"]
        own_sd = agent.state_dict()
        keep = {k: v for k, v in sd.items() if k in own_sd and own_sd[k].shape == v.shape}
        agent.load_state_dict(keep, strict=False)
        agent.steps, agent.updates = 0, 0
        if a.fresh_heads:
            agent.fresh_heads(a.seed)
        print(json.dumps({"init": a.init, "loaded": len(keep), "skipped": sorted(set(own_sd) - set(keep))[:40], "fresh_heads": a.fresh_heads}), flush=True)
    if not a.frozen and a.depth_pre and agent.depth and agent.replay is not None and agent.replay.t > 0 and src != str(own):
        depth_pre(agent, run, a.depth_pre)
        depth_fill(agent, run)
        agent.save(run / "depth0.pt")
        src = str(run / "depth0.pt")
    if not a.frozen and a.hands_pre and agent.replay is not None and agent.replay.t > 0 and src != str(own):
        hands_pre(agent, run, a.hands_pre)
        agent.save(run / "hands0.pt")
        src = str(run / "hands0.pt")
    practice = None
    if a.practice:
        from couch.agent.practice import Practice
        practice = Practice(a.envs, dev, learn=not a.frozen, seed=a.seed, gate=a.practice_gate, far=a.practice_far, wander=a.practice_wander)
        mem = a.practice_mem or (str(run / "practice.pt") if a.resume and (run / "practice.pt").exists() and not a.frozen else "")
        if mem:
            practice.load(mem)
            print(json.dumps({"practice_loaded": mem, "entries": int(practice.N)}), flush=True)
        elif not a.frozen and agent.replay is not None and agent.replay.t > 0:
            t_p = time.time()
            print(json.dumps({"practice_prime": practice.prime(agent.replay) | {"seconds": round(time.time() - t_p, 1)}}), flush=True)
    chooser = s2 = None
    if a.chooser and practice is not None and not a.frozen:
        from couch.agent.practice import PICK, Chooser
        from couch.agent.s2 import S2
        from couch.configs import load as game_config
        s2 = S2(model=a.chooser_model, effort=a.chooser_effort, log=run / "s2.jsonl", max_weekly=a.chooser_cap)
        chooser = Chooser(practice, lambda text, frames: s2.ask(text, frames, schema=PICK, scale=1), game_config("sm64")["brief"], log=run / "chooser.jsonl", every=a.chooser_every)
    json.dump(vars(a) | {"source": src, "params": sum(p.numel() for p in agent.parameters()), "steps0": agent.steps, "updates0": agent.updates}, open(run / "config.json", "a"), indent=1)
    if not a.frozen and not split and (a.offline or a.old > 0):
        agent.stores = Stores(stores_of(a), Path(a.labels or run.parent / "labels"), log=lambda s: (print(s, flush=True), open(run / "stores.jsonl", "a").write(s + "\n")), focus=a.focus,
                              blind=bool(a.shuffle), seed=a.seed, arrivals=bool(a.store_arrivals))
        if agent.shuffle:
            agent.prefill()
        agent.stores.start(a.seed, agent.T, workers=12)
    if not a.frozen and a.offline and not (a.resume and own.exists()):
        agent.save(run / "birth.pt")
        agent.beta = a.offline_beta
        offline(agent, run, a.offline, every=a.surgery_every, keep=bool(a.keep))
        agent.beta = a.beta
        agent.save(run / "parent.pt")
    if a.hours <= 0 and a.minutes <= 0:
        return
    nov = Novelty(a.envs, agent, a.novel_unit, a.novel_floor, a.habit, a.novel_cap, shape=a.novel_shape) if a.novel and not a.frozen else None
    if nov is not None and (run / "novelty.pt").exists() and a.resume:
        nov.load(run / "novelty.pt")
    elif nov is not None and a.prime and agent.replay is not None and agent.replay.t > 0:
        print(json.dumps({"prime": prime(nov, agent.replay)}), flush=True)
    fr = gate = look = None
    if a.frontier and not a.frozen:
        fr, gate = Frontier(a.envs, agent, a.frontier, a.frontier_cap), Gate(a.envs, a.gate_window, a.gate_move)
        if (run / "frontier.pt").exists() and a.resume:
            fr.load(run / "frontier.pt")
        elif a.prime and agent.replay is not None and agent.replay.t > 0:
            t_p = time.time()
            print(json.dumps({"prime": fr.prime(agent.replay) | {"seconds": round(time.time() - t_p, 1)}}), flush=True)
        look = Look(a.envs, a.look, seed=a.seed) if a.look > 0 else None
    from couch.adapter.fleet import make
    from couch.adapter.sm64_rt import RtFleet
    gpus = tuple(int(g) for g in a.gpus.split(","))
    env = RtFleet(a.envs, run / "sims", a.seed, tick_hz=HZ, buttons=BUTTONS, gpus=gpus) if a.rt else make(a.envs, run / "sims", a.seed, shards=min(8, a.envs), buttons=BUTTONS, gpus=gpus,
                                                                                                restart_every=round(a.restart_every * 600))
    marks = sorted(float(m) for m in a.marks.split(",") if m and float(m) * 36000 / a.envs > agent.steps)
    telem, archive, capture = Telem(run), Archive(run) if a.archive else None, Frames(run) if a.frames else None
    trace = Trace(run, agent) if not a.frozen else None
    goals = None
    if a.goals:
        if agent.stores is None:
            agent.stores = Stores(stores_of(a), Path(a.labels or run.parent / "labels"), log=lambda s: None, focus=a.focus)
        goals = Goals(agent, a.envs, agent.stores, seed=a.seed)
        print(json.dumps({"goal_library": goals.report()["library"]}), flush=True)
    pub = None
    if split:
        (run / "pub.pt").unlink(missing_ok=True)
        arrays = agent.replay.share()
        proc = torch.multiprocessing.get_context("spawn").Process(target=learner, args=(vars(a), src, arrays), daemon=True)
        proc.start()
        pub = {"proc": proc, "path": run / "pub.pt", "mtime": 0, "check": 0.0}
    t0 = agent.steps
    stop = lambda t, wall: bool((a.hours and (t - t0) * a.envs / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60))
    try:
        t = loop(env, agent, Senses(a.envs, dev), run, a.envs, stop, telem, archive, trace, marks, rt=bool(a.rt), goals=goals, keep_min=a.keep_min, log_every=a.log_every, pub=pub,
                 nov=nov, arrive=bool(a.arrive), fr=fr, gate=gate, look=look, bored=round(a.bored * 600), depth=bool(agent.depth), practice=practice, chooser=chooser,
                 wander=Wander(a.envs, STICK, seed=a.seed) if practice is not None and practice.wander and practice.learn else None, capture=capture)
    finally:
        if pub is not None:
            (run / "STOP_LEARN").touch()
        telem.flush()
        if archive is not None:
            archive.close()
        if capture is not None:
            capture.close()
        if s2 is not None:
            s2.close()
        env.close()
        if pub is not None:
            pub["proc"].join(900)
    if split:
        agent.replay.save(run / "learner_replay.npz")
        agent.updates = torch.load(run / "pub.pt", map_location="cpu", weights_only=False)["updates"]
    elif not a.frozen:
        agent.save(own, replay=True)
    res = {"ticks": t - t0, "body_hours": round((t - t0) * a.envs / 36000, 4), "steps": agent.steps, "updates": agent.updates, "online_updates": agent.online} | ({"deadline": env.deadline_stats()} if a.rt else {})
    json.dump(res, open(run / "meta.json", "w"), indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
