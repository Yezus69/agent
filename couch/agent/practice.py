import json
import os
import threading
import traceback
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.student import CELL, load

ARMS = ("L", "P")


def mixture(cell, top, eps):
    lp = cell.float().log_softmax(1)
    on = torch.zeros_like(lp, dtype=torch.bool).scatter_(1, top, True)
    return torch.logaddexp(lp + np.log1p(-eps), torch.where(on, torch.full_like(lp, np.log(eps / top.shape[1])), torch.full_like(lp, -np.inf)))


def logp(cell, jump, top, a, j, eps):
    return mixture(cell, top, eps).gather(1, a[:, None])[:, 0] + torch.where(j, F.logsigmoid(jump.float()), F.logsigmoid(-jump.float()))


def surrogate(cell, jump, b, eps, clip):
    r = (logp(cell, jump, b["top"], b["cell"], b["jump"], eps) - b["lp"]).exp()
    return -torch.min(r * b["adv"], r.clamp(1 - clip, 1 + clip) * b["adv"]), r


def bern(x, y):
    p = torch.sigmoid(x)
    return p * (F.logsigmoid(x) - F.logsigmoid(y)) + (1 - p) * (F.logsigmoid(-x) - F.logsigmoid(-y))


def kl(out, ref):
    p, q = out[0].float().log_softmax(1), ref[0].float().log_softmax(1)
    return (p.exp() * (p - q)).sum(1) + bern(out[2].float(), ref[2].float()) + bern(out[1].float(), ref[1].float())


def ent(cell):
    p = cell.float().softmax(1)
    h = -(p * p.clamp_min(1e-12).log()).sum(1)
    m = p.mean(0)
    g = torch.arange(p.shape[1], device=p.device)
    return h.mean().item(), (-(m * m.clamp_min(1e-12).log()).sum() - h.mean()).item(), (m * (g % 20 * CELL + CELL / 2)).sum().item(), (m * (g // 20 * CELL + CELL / 2)).sum().item()


COLS = ("serial", "foot", "ph", "cell", "top", "jump", "lp", "ver", "seg", "body", "tick", "adv", "uses")


class Ring:
    def __init__(self, path, cap, shape, top):
        path.mkdir(parents=True, exist_ok=True)
        ok = all((path / f).exists() and np.load(path / f, mmap_mode="r").shape[0] == cap for f in ("tok.npy", "serial.npy")) and np.load(path / "tok.npy", mmap_mode="r").shape[1:] == shape
        self.tok = np.lib.format.open_memmap(path / "tok.npy", "r+" if ok else "w+", np.int8, (cap, *shape))
        self.mark = np.lib.format.open_memmap(path / "serial.npy", "r+" if ok else "w+", np.int64, (cap,))
        if not ok:
            self.mark[:] = -1
        self.cap, self.n = cap, 0
        self.serial, self.foot, self.ph, self.cell = np.full(cap, -1, np.int64), np.zeros((cap, shape[0], 5), np.float32), np.zeros(cap, np.int64), np.zeros(cap, np.int64)
        self.top, self.jump, self.lp, self.ver = np.zeros((cap, top), np.int64), np.zeros(cap, bool), np.zeros(cap, np.float32), np.zeros(cap, np.int64)
        self.seg, self.body, self.tick, self.adv, self.uses = np.full(cap, -1, np.int64), np.zeros(cap, np.int64), np.full(cap, -1, np.int64), np.full(cap, np.nan, np.float32), np.zeros(cap, np.int64)

    def put(self, tok, **c):
        s = np.arange(self.n, self.n + len(tok))
        r = s % self.cap
        self.tok[r], self.mark[r] = tok, s
        self.serial[r], self.adv[r], self.uses[r] = s, np.nan, 0
        for k, v in c.items():
            getattr(self, k)[r] = v
        self.n += len(tok)
        return s

    def live(self, s):
        s = np.asarray(s, np.int64)
        return s[self.serial[s % self.cap] == s]

    def state(self):
        self.tok.flush()
        self.mark.flush()
        return {"n": self.n} | {k: getattr(self, k).copy() for k in COLS}

    def load(self, st):
        self.n = st["n"]
        for k in COLS:
            setattr(self, k, st[k].copy())
        bad = (self.serial >= 0) & (np.asarray(self.mark) != self.serial)
        self.serial[bad] = -1
        return int(bad.sum())


class Practice:
    top, eps, clip, window, floor, kl_target, lag, block, cap, mb, steps, epochs, lr, beta0, temp = 16, 0.1, 0.2, 64, 0.1, 0.1, 32, 18000, 1 << 16, 512, 2, 2, 1e-5, 0.1, 1.0

    def __init__(self, student_path, words, run, n, arms, act_dev, learn_dev, seed=0):
        self.words, self.n, self.act_dev, self.learn_dev = words, n, torch.device(act_dev), torch.device(learn_dev)
        self.dir = Path(run) / "practice"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.arm = list(arms)
        self.arms = [a for a in ARMS if a in self.arm]
        self.cfg = torch.load(student_path, map_location="cpu", weights_only=False).get("cfg", {})
        self.sft = load(student_path, self.learn_dev).requires_grad_(False)
        self.net = {a: load(student_path, self.learn_dev) for a in self.arms}
        self.actor = {a: load(student_path, self.act_dev).requires_grad_(False) for a in self.arms}
        self.opt = {a: torch.optim.Adam(self.net[a].parameters(), self.lr) for a in self.arms}
        f = self.sft.frames
        shape = (f, 15, 20, (self.sft.inp.in_channels - f - 2) // f)
        self.ring = {a: Ring(self.dir / a, self.cap, shape, self.top) for a in self.arms}
        self.beta = {a: self.beta0 for a in self.arms}
        self.version, self.updates = {a: 0 for a in self.arms}, {a: 0 for a in self.arms}
        self.on, self.segs = {i: None for i in range(n)}, {}
        self.groups = {a: {} for a in self.arms}
        self.pending, self.pool, self.cur = {a: [] for a in self.arms}, {a: [] for a in self.arms}, {a: -1 for a in self.arms}
        self.phrases, self.index, self.emb = [], {}, torch.zeros(0, 256)
        self.rng, self.lrng = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])
        self.sid, self.rounds, self.tick = 0, 0, 0
        self.count = {a: {"decisions": 0, "ended": 0, "released": 0, "abandoned": 0, "dropped": 0, "lost_rows": 0, "late_rows": 0} for a in self.arms}
        self.hist = deque(maxlen=200)
        self.lock, self.alock, self.llock = threading.Lock(), threading.Lock(), threading.Lock()
        self.halt, self.thread, self.error = threading.Event(), None, None

    def embed(self, phrases):
        new = [p for p in dict.fromkeys(phrases) if p not in self.index]
        if new:
            e = torch.stack([self.words.embed([p])[0].float().cpu() for p in new])
            self.emb = torch.cat([self.emb.reshape(-1, e.shape[1]), e])
            self.index |= {p: len(self.phrases) + k for k, p in enumerate(new)}
            self.phrases += new
        return np.array([self.index[p] for p in phrases], np.int64)

    def act(self, idx, tok3, foot3, phrases, tick=-1):
        idx = np.asarray(idx, np.int64)
        tok3, foot3 = torch.as_tensor(tok3), torch.as_tensor(foot3)
        if len(tok3) != len(idx):
            tok3, foot3 = tok3[torch.as_tensor(idx, device=tok3.device)], foot3[torch.as_tensor(idx, device=foot3.device)]
        if len(phrases) != len(idx):
            phrases = [phrases[i] for i in idx]
        m = len(idx)
        if any(self.arm[i] not in self.arms for i in idx):
            raise ValueError(f"act() is for bodies of arms {self.arms}")
        xy, lp = np.zeros((m, 2), np.float32), np.zeros(m, np.float32)
        extra = {"cell": np.zeros(m, np.int64), "jump": np.zeros(m, bool), "done": np.zeros(m, np.float32), "conf": np.zeros(m, np.float32), "version": np.zeros(m, np.int64)}
        with self.lock:
            self.tick = max(self.tick, int(tick))
            ph = self.embed(phrases)
            emb = self.emb[torch.as_tensor(ph)]
        for a in self.arms:
            sel = np.flatnonzero([self.arm[i] == a for i in idx])
            if not len(sel):
                continue
            st = torch.as_tensor(sel, device=tok3.device)
            t3, f3 = tok3[st].to(self.act_dev), foot3[st].to(self.act_dev).float()
            with self.alock, torch.no_grad():
                cell, done, jump, _, _ = self.actor[a](t3, f3, emb[torch.as_tensor(sel)].to(self.act_dev))
                ver = self.version[a]
                top = cell.float().topk(self.top, 1).indices
                mix = mixture(cell / self.temp, top, self.eps)
            with self.lock:
                p = mix.exp().double().cpu().numpy()
                pj = torch.sigmoid(jump.float()).double().cpu().numpy()
                u = self.rng.random((len(sel), 2))
                c = np.minimum((np.cumsum(p, 1) / p.sum(1, keepdims=True) < u[:, :1]).sum(1), p.shape[1] - 1)
                jb = u[:, 1] < pj
                ct, jt = torch.as_tensor(c, device=self.act_dev), torch.as_tensor(jb, device=self.act_dev)
                l = logp(cell / self.temp, jump, top, ct, jt, self.eps).cpu().numpy()
                sm = cell.float().softmax(1).view(-1, 1, 15, 20)
                conf = (F.avg_pool2d(sm, 5, 1, 2).flatten(1) * 25).gather(1, ct[:, None])[:, 0].cpu().numpy()
                r = self.ring[a]
                segs = [self.on[i] if self.on[i] is not None else -1 for i in idx[sel]]
                s = r.put(t3.cpu().numpy(), foot=f3.cpu().numpy(), ph=ph[sel], cell=c, top=top.cpu().numpy(), jump=jb, lp=l, ver=ver, seg=segs, body=idx[sel], tick=tick)
                for k, i in enumerate(idx[sel]):
                    if self.on[i] is not None:
                        self.segs[self.on[i]]["serials"].append(int(s[k]))
                self.count[a]["decisions"] += len(sel)
            xy[sel] = np.stack([c % 20 * CELL + CELL / 2, c // 20 * CELL + CELL / 2], 1)
            lp[sel] = l
            extra["cell"][sel], extra["jump"][sel], extra["done"][sel], extra["conf"][sel], extra["version"][sel] = c, jb, torch.sigmoid(done.float()).cpu().numpy(), conf, ver
        return xy, lp, extra

    def open(self, i, tick, key):
        a = self.arm[i]
        if a not in self.arms:
            return None
        with self.lock:
            self.tick = max(self.tick, int(tick))
            sid, self.sid = self.sid, self.sid + 1
            self.segs[sid], self.on[i] = {"id": sid, "body": int(i), "key": str(key), "t0": int(tick), "serials": []}, sid
            return sid

    def close(self, sid, reward, end_tick):
        with self.lock:
            s = self.segs.pop(sid, None)
            if s is None:
                return
            a = self.arm[s["body"]]
            if self.on[s["body"]] == sid:
                self.on[s["body"]] = None
            if reward is None or not s["serials"]:
                self.count[a]["abandoned"] += 1
                return
            self.tick = max(self.tick, int(end_tick))
            g = self.groups[a].setdefault(s["key"], deque(maxlen=self.window))
            g.append(float(reward))
            s |= {"t1": int(end_tick), "r": float(reward), "a": float((reward - np.mean(g)) / max(np.std(g), self.floor)), "block": self.tick // self.block}
            if s["block"] != self.cur[a]:
                self.flush(a)
                self.cur[a] = s["block"]
            self.pending[a].append(s)
            self.pool[a].append((s["id"], s["a"]))
            self.count[a]["ended"] += 1
            while len(self.pending[a]) > self.lag:
                self.release(a, self.pending[a].pop(0))

    def segment(self, i, tick, event, reward=None, key=None):
        if event not in ("start", "end"):
            raise ValueError(f"segment event {event!r}")
        if self.arm[i] not in self.arms:
            return
        if event == "start":
            if key is None:
                raise ValueError("segment start needs the waypoint key")
            if self.on[i] is not None:
                self.close(self.on[i], None, tick)
            self.open(i, tick, key)
        elif self.on[i] is not None:
            self.close(self.on[i], reward, tick)

    def draw(self, a, s):
        own = [k for k, (sid, _) in enumerate(self.pool[a]) if sid == s["id"]]
        if a == "L":
            return self.pool[a].pop(own[0])[1]
        other = [k for k, (sid, _) in enumerate(self.pool[a]) if sid != s["id"]]
        if not other:
            self.pool[a].pop(own[0])
            self.count[a]["dropped"] += 1
            return 0.0
        return self.pool[a].pop(other[int(self.rng.integers(len(other)))])[1]

    def flush(self, a):
        while self.pending[a]:
            self.release(a, self.pending[a].pop(0))

    def release(self, a, s):
        v = self.draw(a, s)
        r = self.ring[a]
        live = r.live(s["serials"])
        late = r.tick[live % r.cap] > s["t1"]
        c = self.count[a]
        c["released"] += 1
        c["lost_rows"] += len(s["serials"]) - len(live)
        c["late_rows"] += int(late.sum())
        live = live[~late]
        r.adv[live % r.cap], r.uses[live % r.cap] = v, 0
        rows = live % r.cap
        row = {k: s[k] for k in ("id", "body", "key", "t0", "t1", "r", "a", "block")} | {"arm": a, "used": float(v), "n": len(s["serials"]), "live": int(len(live)),
                                                                                        "ver": [int(r.ver[rows].min()), int(r.ver[rows].max())] if len(rows) else None,
                                                                                        "serial0": int(s["serials"][0]) if s["serials"] else None, "lp": [round(float(x), 5) for x in r.lp[rows]]}
        with open(self.dir / "segments.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")

    def fresh(self, a):
        r = self.ring[a]
        return np.flatnonzero((r.serial >= 0) & np.isfinite(r.adv) & (r.uses < self.epochs))

    def batch(self, a, rows):
        r = self.ring[a]
        return {"tok": np.asarray(r.tok[rows]), "foot": r.foot[rows], "emb": self.emb[torch.as_tensor(r.ph[rows])], "cell": r.cell[rows], "top": r.top[rows], "jump": r.jump[rows],
                "lp": r.lp[rows], "adv": np.nan_to_num(r.adv[rows]), "ver": r.ver[rows]}

    def dev(self, b):
        return {k: v if k == "ver" else torch.as_tensor(v).to(self.learn_dev) for k, v in b.items()}

    def plan(self):
        out = {}
        for a in self.arms:
            r = self.ring[a]
            every = np.flatnonzero(r.serial >= 0)
            steps = []
            for _ in range(self.steps):
                f = self.fresh(a)
                p = np.sort(self.lrng.choice(f, min(self.mb, len(f)), replace=False)) if len(f) else f
                r.uses[p] += 1
                k = np.sort(self.lrng.choice(every, min(self.mb, len(every)), replace=False)) if len(every) else every
                steps.append((self.batch(a, p), self.batch(a, k), len(f)))
            recent = r.live(np.arange(max(r.n - 16, 0), r.n))
            recent = recent[r.ver[recent % r.cap] == self.version[a]] % r.cap
            out[a] = (steps, self.batch(a, recent) if len(recent) else None)
        return out

    def learn(self):
        with self.llock:
            with self.lock:
                if not self.arms or max(len(self.fresh(a)) for a in self.arms) < self.mb:
                    return False
                plan = self.plan()
            row = {"round": self.rounds}
            for a in self.arms:
                steps, recent = plan[a]
                row[a] = self.update(a, [(self.dev(p), self.dev(k), nf) for p, k, nf in steps], self.dev(recent) if recent is not None else None)
            self.rounds += 1
            for a in self.arms:
                with self.alock:
                    self.actor[a].load_state_dict(self.net[a].state_dict())
                    self.version[a] += 1
            with self.lock:
                self.hist.append(row)
            with open(self.dir / "rounds.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            return True

    def update(self, a, steps, recent):
        net, opt = self.net[a], self.opt[a]
        st = {"recon": None}
        if recent is not None:
            with torch.no_grad():
                o = net(recent["tok"], recent["foot"], recent["emb"])
                st["recon"] = [len(recent["lp"]), float((logp(o[0] / self.temp, o[2], recent["top"], recent["cell"], recent["jump"], self.eps) - recent["lp"]).abs().max())]
        kls, m = [], []
        for p, k, nf in steps:
            n = len(p["lp"])
            out = net(torch.cat([p["tok"], k["tok"]]), torch.cat([p["foot"], k["foot"]]), torch.cat([p["emb"], k["emb"]]))
            with torch.no_grad():
                ref = self.sft(k["tok"], k["foot"], k["emb"])
            d = kl([o[n:] for o in out], ref)
            loss = self.beta[a] * d.mean()
            if n:
                term, ratio = surrogate(out[0][:n] / self.temp, out[2][:n], p, self.eps, self.clip)
                loss = loss + term.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            self.updates[a] += 1
            kls.append(d.mean().item())
            if kls[-1] > 1.5 * self.kl_target:
                self.beta[a] *= 1.5
            elif kls[-1] < self.kl_target / 1.5:
                self.beta[a] /= 1.5
            self.beta[a] = float(np.clip(self.beta[a], self.beta0, 1e4))
            with torch.no_grad():
                h, mi, x, y = ent(out[0][n:])
                h0, mi0, x0, y0 = ent(ref[0])
                s = {"fresh": nf, "ppo": n, "kl": kls[-1], "ent": h, "ent0": h0, "mi": mi, "mi0": mi0, "x": x, "x0": x0, "y": y, "y0": y0, "jump": torch.sigmoid(out[2][n:].float()).mean().item(),
                     "jump0": torch.sigmoid(ref[2].float()).mean().item(), "done": torch.sigmoid(out[1][n:].float()).mean().item(), "done0": torch.sigmoid(ref[1].float()).mean().item(),
                     "vis": torch.sigmoid(out[3][n:].float()).mean().item(), "vis0": torch.sigmoid(ref[3].float()).mean().item()}
                if n:
                    s |= {"clipfrac": ((ratio - 1).abs() > self.clip).float().mean().item(), "ratio": ratio.mean().item(), "neg": (-p["adv"].clamp(max=0).sum() / p["adv"].abs().sum().clamp_min(1e-9)).item(),
                          "adv": p["adv"].mean().item(), "lag": float(np.median(self.version[a] - p["ver"]))}
                m.append(s)
        keys = set().union(*m)
        return st | {k: round(float(np.mean([x[k] for x in m if k in x])), 5) for k in keys} | {"beta": self.beta[a], "updates": self.updates[a], "version": self.version[a] + 1}

    def loop(self):
        try:
            while not self.halt.is_set():
                if not self.learn():
                    self.halt.wait(0.05)
        except Exception:
            self.error = traceback.format_exc()
            raise

    def start(self):
        if self.thread is None:
            self.halt.clear()
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()

    def stop(self):
        if self.thread is not None:
            self.halt.set()
            self.thread.join()
            self.thread = None

    def stats(self):
        with self.lock:
            out = {"rounds": self.rounds, "tick": self.tick, "updates": dict(self.updates), "version": dict(self.version), "beta": dict(self.beta), "alarms": []}
            for a in self.arms:
                out[a] = dict(self.count[a]) | {"pending": len(self.pending[a]), "success": {k: [len(g), round(float(np.mean(g)), 3)] for k, g in self.groups[a].items()}}
            last = [h for h in self.hist if all(isinstance(h.get(a), dict) for a in self.arms)][-20:]
        if self.error:
            out["alarms"].append(f"learner thread died: {self.error.strip().splitlines()[-1]}")
        if len(set(self.updates.values())) > 1:
            out["alarms"].append("unequal updates")
        for a in self.arms:
            rs = [h[a] for h in last]
            if not rs:
                continue
            out[a]["last"] = rs[-1]
            ppo = [x.get("ppo", 0) for x in rs]
            if np.median(ppo) < self.mb / 4:
                out["alarms"].append(f"{a}: starved ({np.median(ppo):.0f} rows per update)")
            neg = [x["neg"] for x in rs if x.get("neg")]
            if neg and not 0.1 < np.mean(neg) < 0.9:
                out["alarms"].append(f"{a}: one-signed advantages (negative share of advantage mass {np.mean(neg):.2f})")
            if np.median([x.get("lag", 0) for x in rs]) > 20:
                out["alarms"].append(f"{a}: stale ({np.median([x.get('lag', 0) for x in rs]):.0f} versions)")
            if rs[-1]["mi0"] > 0.05 and rs[-1]["mi"] < 0.5 * rs[-1]["mi0"]:
                out["alarms"].append(f"{a}: state-independent ({rs[-1]['mi']:.3f} vs {rs[-1]['mi0']:.3f} nats)")
            if rs[-1].get("recon") and rs[-1]["recon"][1] > 1e-3:
                out["alarms"].append(f"{a}: logged log-probs do not reconstruct ({rs[-1]['recon'][1]:.2e})")
        return out

    def state(self):
        return {"arms": self.arm, "net": {a: self.net[a].state_dict() for a in self.arms}, "actor": {a: self.actor[a].state_dict() for a in self.arms},
                "opt": {a: self.opt[a].state_dict() for a in self.arms}, "beta": self.beta, "version": self.version, "updates": self.updates,
                "ring": {a: self.ring[a].state() for a in self.arms}, "on": self.on, "segs": self.segs, "groups": {a: {k: list(g) for k, g in v.items()} for a, v in self.groups.items()},
                "pending": self.pending, "pool": self.pool, "cur": self.cur, "phrases": self.phrases, "emb": self.emb,
                "rng": self.rng.bit_generator.state, "lrng": self.lrng.bit_generator.state, "sid": self.sid, "rounds": self.rounds, "tick": self.tick,
                "count": self.count, "hist": list(self.hist)}

    def save(self):
        with self.llock, self.lock:
            st = self.state()
            torch.save(st, self.dir / "state.tmp")
            os.replace(self.dir / "state.tmp", self.dir / "state.pt")
            for a in self.arms:
                torch.save({"net": {k: v.cpu() for k, v in st["net"][a].items()}, "cfg": self.cfg, "version": self.version[a], "updates": self.updates[a]}, self.dir / f"{a}.tmp")
                os.replace(self.dir / f"{a}.tmp", self.dir / f"{a}.pt")

    def load(self):
        if not (self.dir / "state.pt").exists():
            return False
        st = torch.load(self.dir / "state.pt", map_location="cpu", weights_only=False)
        if st["arms"] != self.arm:
            raise ValueError(f"practice state has arms {st['arms']}, not {self.arm}")
        with self.llock, self.lock, self.alock:
            for a in self.arms:
                self.net[a].load_state_dict(st["net"][a])
                self.actor[a].load_state_dict(st["actor"][a])
                self.opt[a].load_state_dict(st["opt"][a])
                self.count[a] = st["count"][a]
                self.count[a]["lost_rows"] += self.ring[a].load(st["ring"][a])
            self.beta, self.version, self.updates, self.on, self.segs = st["beta"], st["version"], st["updates"], st["on"], st["segs"]
            self.groups = {a: {k: deque(g, maxlen=self.window) for k, g in v.items()} for a, v in st["groups"].items()}
            self.pending, self.pool, self.cur, self.phrases, self.emb = st["pending"], st["pool"], st["cur"], st["phrases"], st["emb"]
            self.index = {p: k for k, p in enumerate(self.phrases)}
            self.rng.bit_generator.state, self.lrng.bit_generator.state = st["rng"], st["lrng"]
            self.sid, self.rounds, self.tick, self.hist = st["sid"], st["rounds"], st["tick"], deque(st["hist"], maxlen=200)
        return True
