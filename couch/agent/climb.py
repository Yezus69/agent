import collections
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch.agent import hands, land
from couch.agent.motor import Dyn, Flow, Foot, Head
from couch.agent.policy import grow

DARK, WIN, PRE, LOOK, RUN, SETTLE, SPAN, FLOOR = 3, 60, 10, 600, 3, 5, 25, 0
MEMORY, TOP, REC, RATIO = 18000, 16, 3 * 15 * 20 * 64, 32


def mean(rows, lo, hi):
    if hi <= lo:
        return None
    x = np.mean([r[3] for r in rows[lo:hi]], 0)
    return x / (np.linalg.norm(x) + 1e-6)


class Sense:
    def __init__(self, n, c, cap=None, left=True, every=0, keep=600):
        self.n, self.c, self.cap, self.left, self.every, self.keep = n, c, cap, left, every, keep
        self.rows = [collections.deque(maxlen=2000) for _ in range(n)]
        self.run0, self.open, self.life = np.full(n, -1), [[] for _ in range(n)], np.zeros(n, int)
        self.visited, self.paid, self.s0, self.events, self.old = [[] for _ in range(n)], np.zeros(n, int), np.zeros(n, int), [], [None] * n

    def at(self, i, t):
        return t - self.rows[i][0][0]

    def scene(self, i, b):
        r, j = list(self.rows[i]), self.at(i, b)
        e = j
        while e < min(len(r), j + SPAN) and not r[e][1]:
            e += 1
        return mean(r, j + SETTLE if e > j + SETTLE else j, e)

    def gone(self, i, a):
        r, j = list(self.rows[i]), self.at(i, a)
        s = j
        while s > max(0, j - SPAN) and not r[s - 1][1]:
            s -= 1
        return mean(r, s, j - SETTLE if j - SETTLE > s else j)

    def kind(self, i, a, b, cut):
        r = list(self.rows[i])
        before = [x[2] for x in r[max(0, self.at(i, a - LOOK)):self.at(i, a)] if x[2] >= 0][-PRE:]
        after = np.array([x[2] for x in r[self.at(i, b):self.at(i, min(b + WIN, cut))] if x[2] >= 0])
        ref = int(np.bincount(before).argmax()) if before else None
        if ref == FLOOR and not (after <= FLOOR).any():
            return "gameover"
        if ref is None or len(after) < RUN:
            return "unread"
        one = np.r_[False, after == ref - 1, False]
        s, e = np.flatnonzero(~one[:-1] & one[1:]), np.flatnonzero(one[:-1] & ~one[1:])
        return "death" if len(s) and (e - s).max() >= RUN else "arrival"

    def start(self, i, t):
        if self.s0[i] == -1 and t >= self.life[i] and not self.rows[i][-1][1]:
            self.s0[i] = t
        if self.s0[i] >= 0:
            j, r = self.at(i, self.s0[i]), list(self.rows[i])
            if len(r) - j >= SPAN or any(x[1] for x in r[j:]):
                v = self.scene(i, self.s0[i])
                if v is not None:
                    self.visited[i].append(v)
                self.s0[i] = -2

    def newlife(self, i, s):
        self.life[i], self.visited[i], self.paid[i], self.s0[i] = s, [], 0, -1
        r = list(self.rows[i])
        self.s0[i] = next((x[0] for x in r[max(0, self.at(i, s)):] if not x[1]), -1)
        if self.s0[i] >= 0:
            self.start(i, r[-1][0])

    def final(self, i, f, cut):
        self.open[i].remove(f)
        k = self.kind(i, f["a"], f["b"], cut)
        over, k = k == "gameover", "death" if k == "gameover" else k
        if self.s0[i] >= 0:
            self.start(i, self.rows[i][-1][0])
        cur = f["b"] >= self.life[i]
        st = {"life": self.life[i], "visited": self.visited[i], "paid": self.paid[i]} if cur else self.old[i]
        paid, dist = False, None
        if st is not None and self.left and f["a"] >= st["life"]:
            g = self.gone(i, f["a"])
            if g is not None:
                st["visited"].append(g)
        if st is not None and k == "arrival" and f["b"] >= st["life"]:
            s = self.scene(i, f["b"])
            dist = None if s is None or not st["visited"] else round(float(min(1 - s @ u for u in st["visited"])), 4)
            if s is not None and all(1 - float(s @ u) > self.c for u in st["visited"]):
                st["visited"].append(s)
                if self.cap is None or st["paid"] < self.cap:
                    paid, st["paid"] = True, st["paid"] + 1
        if cur:
            self.paid[i] = st["paid"]
        self.events.append({"body": i, "a": int(f["a"]), "b": int(f["b"]), "kind": k, "paid": paid, "dist": dist, "life": int(st["life"]) if st else -1, "gameover": over and cur}
                           | ({"scene": s} if self.every and paid else {}))
        if k == "death" and cur:
            self.newlife(i, f["b"])

    def flush(self, i, cut):
        for f in sorted(self.open[i], key=lambda f: f["a"]):
            self.final(i, f, min(f["b"] + WIN, cut))

    def step(self, t, dark, lives, mt, first):
        for i in range(self.n):
            self.rows[i].append((t, bool(dark[i]), int(lives[i]) if not dark[i] else -1, mt[i]))
            if first[i]:
                self.old[i] = {"life": self.life[i], "visited": self.visited[i], "paid": self.paid[i]}
                self.newlife(i, t)
            if dark[i]:
                self.run0[i] = t if self.run0[i] < 0 else self.run0[i]
            elif self.run0[i] >= 0:
                a, self.run0[i] = self.run0[i], -1
                if t - a >= DARK:
                    self.flush(i, a)
                    self.open[i].append({"a": a, "b": t})
            for f in [f for f in self.open[i] if t >= f["b"] + WIN]:
                self.final(i, f, f["b"] + WIN)
            if self.s0[i] != -2:
                self.start(i, t)
            elif self.every and t % self.every == 0 and self.run0[i] < 0 and not self.open[i] and len(self.rows[i]) >= SETTLE:
                r = [self.rows[i][k] for k in range(-SETTLE, 0)]
                if not any(x[1] for x in r):
                    self.visited[i].append(mean(r, 0, SETTLE))
                    del self.visited[i][:-self.keep]
        out, self.events = self.events, []
        return out

    def sure(self, i, t):
        return min([f["a"] for f in self.open[i]] + ([self.run0[i]] if self.run0[i] >= 0 else []) + [t + 1])


class Goals:
    instant = True

    def __init__(self, owner, n, every=120, gap=30):
        self.o, self.n, self.every, self.gap, self.tok3 = owner, n, every, gap, None
        self.asked = np.full(n, -10 ** 9)

    def drop(self, i):
        self.asked[i] = -10 ** 9

    @torch.no_grad()
    def __call__(self, t, idle, free=None):
        o, out = self.o, [None] * self.n
        due = [i for i in range(self.n) if not o.dark[i] and (t - self.asked[i] >= self.every or (idle[i] and t - self.asked[i] >= self.gap))]
        if self.tok3 is None or not due:
            return out
        tok = self.tok3[due]
        if o.parent is not None:
            logits, off = o.parent(tok)
            logp = logits.log_softmax(1)
        else:
            logp, off = torch.zeros(len(due), 304, device=tok.device), None
        with o.qlock:
            q = o.q(tok)[0]
        s = logp + o.beta * q
        if o.parent is not None:
            p = s.softmax(1)
            on = p[:, :300].sum(1) >= p[:, 300:].sum(1)
            s = s.clone()
            s[on, 300:], s[~on, :300] = -1e9, -1e9
            k0 = hands_rule(logp)
        else:
            s = s + 1e-6 * torch.rand(s.shape, generator=o.gen, device="cpu").to(s.device)
            k0 = None
        k = s.argmax(1).cpu().numpy()
        top = logp.topk(TOP if o.parent is not None else 304, 1).indices.cpu().numpy()
        for j, i in enumerate(due):
            self.asked[i] = t
            kk, prop = int(k[j]), 1.0
            if o.learn and o.rng.random() < o.eps:
                kk = int(top[j, o.rng.integers(top.shape[1])])
            if o.learn:
                prop = (1 - o.eps) * (kk == int(k[j])) + o.eps * float(np.isin(kk, top[j])) / top.shape[1]
            if kk >= 300:
                out[i] = ("edge", hands.SIDES[kk - 300])
            elif off is not None:
                a, b = kk // 20, kk % 20
                out[i] = ("goal", float((b + off[j, 0, a, b]) * 16), float((a + off[j, 1, a, b]) * 16), None, -1)
            else:
                out[i] = ("goal", float((kk % 20 + o.rng.random()) * 16), float((kk // 20 + o.rng.random()) * 16), None, -1)
            o.decide(i, t, kk, prop, tok[j], int(k0[j]) if k0 is not None else None, float(q[j].max() - q[j].min()))
        return out


def hands_rule(logp):
    p = logp.softmax(1)
    on = p[:, :300].sum(1) >= p[:, 300:].sum(1)
    s = logp.clone()
    s[on, 300:], s[~on, :300] = -1e9, -1e9
    return s.argmax(1).cpu().numpy()


class Climb(land.Lander):
    def __init__(self, *args, parent=None, q=None, beta=1.0, tau=180.0, c=0.1252, cap=None, eps=0.1, shuffle=False, run=None, loss=1, lr=3e-4, sync=200, marks=(25, 75, 200, 600), resume=None, **kw):
        self.wait = 200
        super().__init__(*args, **kw)
        self.parent, self.beta, self.tau, self.eps, self.shuffle, self.loss_col = parent, beta, tau, eps if self.learn else 0.0, shuffle, loss
        self.parent = parent.to(self.dev).eval() if parent is not None else None
        self.q, self.qlock = q.to(self.dev).eval(), threading.Lock()
        self.qlive, self.qt = q.__class__(frames=3, w=96, drop=0.0).to(self.tdev), q.__class__(frames=3, w=96, drop=0.0).to(self.tdev).eval()
        self.qlive.load_state_dict(q.state_dict())
        self.qt.load_state_dict(q.state_dict())
        self.qopt, self.sync = torch.optim.AdamW(self.qlive.parameters(), lr, weight_decay=1e-4), sync
        self.sense, self.dark, self.want = Sense(self.n, c, cap), np.zeros(self.n, bool), np.zeros(self.n, bool)
        self.gen = torch.Generator().manual_seed(int(self.rng.integers(1 << 31)))
        self.pointer = Goals(self, self.n)
        self.dir = Path(run) / "climb" if run else None
        if self.dir is not None:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.plog = self.dir / "log.jsonl"
        self.tokf = open(self.dir / "tokens.bin", "ab") if self.dir is not None else None
        self.D = {k: [] for k in ("body", "t", "g", "prop", "next", "A", "died", "trunc", "settled", "k0", "A0", "died0")}
        self.cur, self.closed, self.fades = [None] * self.n, [collections.deque() for _ in range(self.n)], [collections.deque() for _ in range(self.n)]
        self.recent, self.pool, self.qsteps, self.qloss, self.probes, self.ok = collections.deque(), collections.deque(), 0, 0.0, [], []
        self.counts.update({"decisions": 0, "changed": 0})
        self.marks = [m for m in marks if m * 36000 / self.n > self.t]
        if resume is not None and self.dir is not None and (self.dir / "replay.npz").exists():
            z = np.load(self.dir / "replay.npz")
            self.D = {k: z[k].tolist() if k in z.files else [0] * len(z["t"]) for k in self.D}
            self.ok = [j for j in range(len(self.D["t"])) if self.D["settled"][j] and not self.D["trunc"][j] and (self.D["died"][j] or self.D["next"][j] >= 0) and self.D["body"][j] % self.held != self.held - 1]
            self.t = int(resume)
            self.tokf.truncate(len(self.D["t"]) * REC)
            self.marks = [m for m in marks if m * 36000 / self.n > self.t]

    def observe(self, tok, thumb, hud, pad, first):
        out = super().observe(tok, thumb, hud, pad, first)
        h = hud.cpu().numpy() if torch.is_tensor(hud) else np.asarray(hud)
        self.dark = h[:, 0] == -1
        mt = torch.as_tensor(tok).float().mean((1, 2)).cpu().numpy()
        first = np.asarray(first.cpu() if torch.is_tensor(first) else first, bool)
        for i in np.flatnonzero(first):
            self.shut(i, self.t, trunc=True)
        for e in self.sense.step(self.t, self.dark, h[:, self.loss_col], mt, first):
            self.fades[e["body"]].append(e)
            self.counts[e["kind"]] += 1
            self.counts["paid"] += e["paid"]
            if e["paid"]:
                self.outcome(e["body"], e["a"], True)
            if e["gameover"]:
                self.want[e["body"]] = True
                self.counts["gameovers"] += 1
            self.log({"kind": "fade", "fade_kind": e["kind"]} | {k: v for k, v in e.items() if k != "kind"} | {"t": self.t})
        self.settle_decisions()
        if self.learn and self.marks and self.t * self.n / 36000 >= self.marks[0] and self.dir is not None:
            self.save(self.dir / f"ckpt_{self.marks.pop(0)}h.pt")
            if not self.marks:
                (self.dir.parent / "STOP").touch()
        return out

    def decide(self, i, t, g, prop, tok3, k0, spread):
        self.shut(i, t)
        j = len(self.D["t"])
        if self.tokf is not None and self.learn:
            self.tokf.write(tok3.cpu().numpy().astype(np.int8).tobytes())
            self.tokf.flush()
        for k, v in (("body", i), ("t", t), ("g", g), ("prop", prop), ("next", -1), ("A", 0.0), ("died", False), ("trunc", False), ("settled", False), ("k0", -1 if k0 is None else k0), ("A0", 0.0), ("died0", False)):
            self.D[k].append(v)
        self.cur[i] = j
        self.counts["decisions"] += 1
        self.counts["changed"] += k0 is not None and g != k0
        self.counts["spread"] += spread
        if j < 50 or j % 500 == 0:
            self.log({"kind": "decision", "j": j, "body": i, "t": t, "g": g, "k0": k0, "prop": round(prop, 4), "q_spread": round(spread, 5), "tok": hashlib.sha1(tok3.cpu().numpy().tobytes()).hexdigest()[:16]})

    def shut(self, i, t, trunc=False):
        j = self.cur[i]
        if j is None:
            return
        self.cur[i] = None
        self.closed[i].append((j, t, trunc))

    def settle_decisions(self):
        for i in range(self.n):
            sure = self.sense.sure(i, self.t)
            while self.closed[i] and self.closed[i][0][1] <= sure:
                j, tn, trunc = self.closed[i].popleft()
                t0 = self.D["t"][j]
                while self.fades[i] and self.fades[i][0]["a"] < t0:
                    self.fades[i].popleft()
                ev = [e for e in self.fades[i] if e["a"] < tn]
                A, died = float(sum(e["paid"] for e in ev)), any(e["kind"] == "death" for e in ev)
                self.D["A0"][j], self.D["died0"][j] = A, died
                self.recent.append((self.t, A, died))
                while self.recent and self.recent[0][0] < self.t - MEMORY:
                    self.recent.popleft()
                if self.shuffle:
                    _, A, died = self.recent[int(self.rng.integers(len(self.recent)))]
                self.D["A"][j], self.D["died"][j], self.D["trunc"][j], self.D["settled"][j] = A, died, trunc, True
                self.D["next"][j] = self.cur[i] if self.cur[i] is not None and self.D["t"][self.cur[i]] == tn else next((k for k, _, _ in self.closed[i] if self.D["t"][k] == tn), -1)
                self.counts["settled"] += 1
                if not trunc and (died or self.D["next"][j] >= 0) and i % self.held != self.held - 1:
                    self.ok.append(j)
                if A > 0 and len(self.probes) < 8:
                    self.probes.append(j)
                    self.log({"kind": "probe", "j": j, "body": i, "t0": t0, "tn": tn, "A": A, "died": died, "g": self.D["g"][j], "k0": self.D["k0"][j], "prop": self.D["prop"][j], "next": self.D["next"][j], "events": ev})

    def relabel(self, t, y):
        self.pool.append((t, y))
        while self.pool and self.pool[0][0] < t - MEMORY:
            self.pool.popleft()
        return self.pool[int(self.rng.integers(len(self.pool)))][1] if self.shuffle else y

    def tokens(self, idx):
        fd = os.open(self.dir / "tokens.bin", os.O_RDONLY)
        try:
            return np.stack([np.frombuffer(os.pread(fd, REC, int(j) * REC), np.int8).reshape(3, 15, 20, 64) for j in idx])
        finally:
            os.close(fd)

    def update(self):
        busy = super().update()
        D, ok = self.D, self.ok
        if len(ok) < 256 or self.dir is None or self.qsteps >= len(ok) * RATIO / 128:
            return busy
        b = np.array([ok[k] for k in self.rng.integers(0, len(ok), 128)])
        nx = np.array([D["next"][j] if D["next"][j] >= 0 else j for j in b])
        s, s2 = torch.as_tensor(self.tokens(b), device=self.tdev), torch.as_tensor(self.tokens(nx), device=self.tdev)
        g, g2 = torch.as_tensor([D["g"][j] for j in b], device=self.tdev), torch.as_tensor([D["g"][j] for j in nx], device=self.tdev)
        A = torch.as_tensor([D["A"][j] for j in b], device=self.tdev, dtype=torch.float32)
        live = torch.as_tensor([not D["died"][j] for j in b], device=self.tdev, dtype=torch.float32)
        dt = torch.as_tensor([(D["t"][k] - D["t"][j]) / 10.0 for j, k in zip(b, nx)], device=self.tdev, dtype=torch.float32)
        with torch.no_grad():
            target = A + live * torch.exp(-dt / self.tau) * self.qt(s2)[0].gather(1, g2[:, None])[:, 0]
        q = self.qlive(s)[0].gather(1, g[:, None])[:, 0]
        loss = F.smooth_l1_loss(q, target)
        self.qopt.zero_grad()
        loss.backward()
        self.qopt.step()
        self.qsteps += 1
        self.qloss = 0.99 * self.qloss + 0.01 * float(loss.detach())
        if self.qsteps % 50 == 0:
            with self.qlock:
                self.q.load_state_dict(self.qlive.state_dict())
        if self.qsteps % self.sync == 0:
            self.qt.load_state_dict(self.qlive.state_dict())
        if self.qsteps % 1000 == 0 or self.qsteps in (1, 10, 100):
            row = {"kind": "qupdate", "steps": self.qsteps, "loss": round(self.qloss, 6), "target_mean": round(float(target.mean()), 5), "A_share": round(float((A > 0).float().mean()), 4), "n": len(ok)}
            if self.probes:
                with torch.no_grad():
                    nxp = [D["next"][j] if D["next"][j] >= 0 else j for j in self.probes]
                    qp = self.qlive(torch.as_tensor(self.tokens(self.probes), device=self.tdev))[0]
                    qn = self.qt(torch.as_tensor(self.tokens(nxp), device=self.tdev))[0]
                row["probes"] = [{"j": j, "g": D["g"][j], "q_g": round(float(qp[m, D["g"][j]]), 5), "argmax": int(qp[m].argmax()), "rank_g": int((qp[m] > qp[m, D["g"][j]]).sum()),
                                  "target": round(D["A"][j] + (0.0 if D["died"][j] else float(np.exp(-(D["t"][k] - D["t"][j]) / 10.0 / self.tau)) * float(qn[m, D["g"][k]])), 5)}
                                 for m, (j, k) in enumerate(zip(self.probes, nxp))]
            self.log(row)
        return True

    def stop(self):
        super().stop()
        if self.tokf is not None:
            self.tokf.close()
            np.savez(self.dir / "replay.npz", **{k: np.array(v) for k, v in self.D.items()})

    def save(self, path):
        with self.hlock, self.qlock:
            torch.save({"dyn": {k: v.detach().cpu() for k, v in self.dyn.state_dict().items()}, "foot": self.foot.state_dict(), "flow": self.flow.state_dict(),
                        "parent": None if self.parent is None else self.parent.state_dict(), "q": self.q.state_dict(), "land": self.land.state_dict(),
                        "beta": self.beta, "tau": self.tau, "c": self.sense.c, "cap": self.sense.cap, "weight": self.weight, "eps": 0.1, "learner": "climb",
                        "qsteps": self.qsteps, "steps": self.steps, "decisions": len(self.D["t"]), "t": self.t, "body_hours": round(self.t * self.n / 36000, 3), "shuffle": self.shuffle}, path)
        if self.dir is not None:
            np.savez(self.dir / "replay.npz", **{k: np.array(v) for k, v in self.D.items()})

    @torch.no_grad()
    def stats(self):
        c = self.counts
        d = max(c["decisions"], 1)
        out = super().stats() | {"learner": "climb", "decisions": c["decisions"], "changed_share": round(c["changed"] / d, 4), "q_spread": round(c["spread"] / d, 5), "settled": c["settled"],
                                 "fades_paid": c["paid"], "fades_death": c["death"], "fades_arrival": c["arrival"], "fades_unread": c["unread"], "gameovers": c["gameovers"], "qsteps": self.qsteps, "qloss": round(self.qloss, 6), "shuffle": self.shuffle}
        for k in ("decisions", "changed", "spread", "settled", "paid", "death", "arrival", "unread", "gameovers"):
            c[k] = 0
        return out


def qhead():
    q = Head(frames=3, w=96, drop=0.0)
    for m in (q.out, q.edge[-1]):
        torch.nn.init.zeros_(m.weight)
        torch.nn.init.zeros_(m.bias)
    return q


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, n, factors, device="cuda", goals=None, samples=256, eps=0.0, seed=0, learn=True, train_device=None, run=None, shuffle=False, hw=(240, 320), counters=None, hud_cols=None, **kw):
    resume = run is not None and Path(path).resolve().parent == Path(run).resolve()
    dev = torch.device(device)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    print(json.dumps({"climb_loaded": {str(path): sha(path)}, "shuffle": bool(shuffle), "learn": bool(learn), "beta": sd["beta"], "tau": sd["tau"], "c": sd["c"], "cap": sd["cap"], "weight": sd["weight"],
                      "parent": "head" if sd["parent"] is not None else "free"}), flush=True)
    dyn, foot, flow = Dyn(factors).to(dev).eval(), Foot().to(dev).eval(), Flow(factors).to(dev).eval()
    dyn.load_state_dict(grow(dyn.state_dict(), sd["dyn"]), strict=False)
    foot.load_state_dict(sd["foot"])
    flow.load_state_dict(sd["flow"])
    parent = None
    if sd["parent"] is not None:
        parent = Head().eval()
        parent.load_state_dict(sd["parent"])
    q = qhead()
    q.load_state_dict(sd["q"])
    lh = land.Head()
    lh.load_state_dict(sd["land"])
    loss = 1 if counters is None or hud_cols is None else hud_cols.index(next(k for k, v in counters.items() if v == "loss"))
    return Climb(dyn, foot, flow, hands.Free(n, seed), n, factors, dev, hw, samples, 0.0, land=lh, weight=sd["weight"], learn=learn, train_device=train_device, seed=seed,
                 parent=parent, q=q, beta=sd["beta"], tau=sd["tau"], c=sd["c"], cap=sd["cap"], eps=sd.get("eps", 0.1), shuffle=shuffle, run=run, loss=loss, resume=sd.get("t") if resume else None)
