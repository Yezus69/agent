import json
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.motor import CELL, decode

TEXT, STATE, FOLDS, WARPS = 256, 11, 5, (0.25, 0.5, 1.0, 1.5)


def features(foot3, fhist, target, tage, tok3):
    f = foot3[:, -1].float()
    rel = target.float() - f[:, :2]
    vel = (fhist[:, -1] - fhist[:, -6]).float() / 5
    g = F.avg_pool2d(decode(tok3[:, -1]).permute(0, 3, 1, 2), 5, 1, 2, count_include_pad=False)
    u = (target[:, 0] / CELL).long().clamp(0, g.shape[3] - 1)
    v = (target[:, 1] / CELL).long().clamp(0, g.shape[2] - 1)
    age = torch.as_tensor(tage, device=f.device).float()[:, None]
    return torch.cat([f[:, :2] / 100, f[:, 2:], rel / 100, rel.norm(dim=1, keepdim=True) / 100, age / 100, vel / 10, g[torch.arange(len(g), device=g.device), :, v, u]], 1)


def auc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, bool)
    if y.all() or not y.any():
        return float("nan")
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    r = np.empty(len(p))
    r[np.argsort(p, kind="stable")] = np.arange(1, len(p) + 1)
    r = (np.bincount(inv, r) / cnt)[inv]
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


class Ensemble(nn.Module):
    def __init__(self, m, d, h=64, narrow=1 + STATE, gen=None):
        super().__init__()
        w = lambda *k: nn.Parameter(torch.randn(*k, generator=gen) / k[-2] ** 0.5)
        self.w1, self.w2, self.w3, self.lin = w(m, narrow, h), w(m, h, h), w(m, h, 1), nn.Parameter(torch.zeros(m, d - narrow, 1))
        self.b1, self.b2, self.b3 = (nn.Parameter(torch.zeros(m, 1, k)) for k in (h, h, 1))
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))

    def forward(self, x):
        x = ((x - self.mu) / self.sd).expand(len(self.w1), -1, -1)
        a, b = x[..., :self.w1.shape[1]], x[..., self.w1.shape[1]:]
        a = F.silu(torch.baddbmm(self.b2, F.silu(torch.baddbmm(self.b1, a, self.w1)), self.w2))
        return (torch.baddbmm(self.b3, a, self.w3) + torch.bmm(b, self.lin))[..., 0]

    def shape(self):
        return len(self.w1), len(self.mu), self.w2.shape[1], self.w1.shape[1]

    def part(self, a, b):
        e = Ensemble(b - a, *self.shape()[1:])
        e.load_state_dict({k: v[a:b] if v.dim() == 3 else v for k, v in self.state_dict().items()})
        return e.to(self.mu.device).eval()


def boot(mask, g):
    out = torch.zeros(mask.shape)
    for m, row in enumerate(mask):
        idx = row.nonzero()[:, 0]
        if len(idx):
            out[m] = torch.bincount(idx[torch.randint(len(idx), (len(idx),), generator=g)], minlength=mask.shape[1]).float()
    return out


def fit(x, y, w, seed, dev, steps=300, net=None):
    x, y, w = x.to(dev), y.to(dev), w.to(dev)
    if net is None:
        net = Ensemble(len(y), x.shape[1], gen=torch.Generator().manual_seed(seed)).to(dev)
        net.mu.copy_(x.mean(0))
        net.sd.copy_(x.std(0).nan_to_num(1.0).clamp_min(1e-3))
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    for _ in range(steps):
        loss = ((F.binary_cross_entropy_with_logits(net(x), y, reduction="none") * w).sum(1) / w.sum(1).clamp_min(1)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def stop(q, w, fired, nxt):
    rule, c = q >= w, np.zeros_like(q)
    for t in range(len(nxt) - 1, -1, -1):
        j = nxt[t]
        if j >= 0:
            c[:, t] = np.where(rule[:, j], q[:, j], w[:, j] if fired[j] or nxt[j] == -2 else c[:, j])
    return c


def warp(pads, w, neutral):
    pads = np.asarray(pads)
    idle = ((pads[:, 0] == neutral) & ~pads[:, 1:].any(1)).astype(int) if len(pads) else np.zeros(0, int)
    edge, n = np.flatnonzero(np.diff(np.r_[0, idle, 0])), np.ones(len(pads), int)
    for a, b in zip(edge[::2], edge[1::2]):
        n[a:b], n[a] = 0, max(1, int(np.floor((b - a) * w + 0.5)))
    return np.repeat(pads, n, 0)


def thompson(counts, grid=8192):
    t = (np.arange(grid) + 0.5) / grid
    a, b = 1 + counts[:, :1], 1 + counts[:, 1:]
    lp = (a - 1) * np.log(t) + (b - 1) * np.log1p(-t)
    pdf = np.exp(lp - lp.max(1, keepdims=True))
    pdf /= pdf.sum(1, keepdims=True)
    cdf = np.cumsum(pdf, 1) - pdf / 2
    p = np.array([(pdf[k] * np.prod(np.delete(cdf, k, 0), 0)).sum() for k in range(len(counts))])
    return p / p.sum()


class Trigger:
    def __init__(self, n, run, dev, hazard=1 / 15, holdout=0.3, min_gap=30, seed=0, words=None, members=5, every=50, cap=20000, sweeps=4, sample=4096, warps=WARPS, wmin=8, neutral=12):
        self.n, self.run, self.dev, self.hazard, self.holdout, self.min_gap, self.words, self.members, self.every = n, Path(run), dev, hazard, holdout, min_gap, words, members, every
        self.cap, self.sweeps, self.sample, self.warps, self.wmin, self.neutral, self.beta = cap, sweeps, sample, tuple(warps), wmin, neutral, {}
        self.run.mkdir(parents=True, exist_ok=True)
        self.seed, self.rng = seed, np.random.default_rng(seed)
        self.arms, self.mode, self.opened, self.last, self.prev = [None] * n, [None] * n, np.full(n, -1), np.full(n, -10 ** 9), np.full(n, -1)
        self.vecs, self.pending, self.fired = {}, {}, []
        self.data = {"x": [], "y": [], "mode": [], "p": [], "fid": []}
        self.rows, self.base = {"x": [], "fired": [], "nxt": []}, 0
        self.head, self.gate, self.admitted, self.version, self.trial = None, {}, False, 0, [0, 0, 0, 0]
        self.fid, self.trained, self.fits, self.feats, self.row = 0, 0, 0, None, 0
        self.lock, self.wlock, self.job = threading.Lock(), threading.Lock(), None
        self.log = open(self.run / "trigger.jsonl", "a")

    def write(self, row, flush=False):
        with self.wlock:
            self.log.write(json.dumps(row) + "\n")
            if flush:
                self.log.flush()

    def vec(self, text):
        if text not in self.vecs:
            self.vecs[text] = torch.zeros(TEXT) if self.words is None else self.words.table[self.words.ids([text])[0]].float().cpu()
        return self.vecs[text]

    def arm(self, i, tick, key, pads, text, expect):
        if self.arms[i] is None or self.arms[i]["key"] != key:
            self.opened[i], self.mode[i], self.prev[i] = -1, None, -1
        self.arms[i] = {"key": key, "pads": np.asarray(pads), "text": text, "expect": expect, "tick": tick, "vec": self.vec(text)}
        self.write({"arm": int(i), "tick": int(tick), "key": key, "text": text, "expect": expect})

    def disarm(self, i, why):
        if self.arms[i] is not None:
            self.write({"disarm": int(i), "key": self.arms[i]["key"], "why": why})
        self.arms[i], self.opened[i], self.mode[i], self.prev[i] = None, -1, None, -1

    def armed(self, i):
        return self.arms[i] is not None

    def last_fired(self):
        return self.fired

    def variant(self, key):
        c = self.beta.get(key, np.zeros((len(self.warps), 2)))
        on = c.sum() >= self.wmin and self.rng.random() >= self.holdout
        p = thompson(c) if on else np.full(len(self.warps), 1 / len(self.warps))
        k = int(self.rng.choice(len(p), p=p))
        return k, p, "thompson" if on else "uniform"

    def step(self, tick, window, feats):
        live = np.asarray(window, bool) & np.array([a is not None for a in self.arms])
        for i in np.flatnonzero(~live & (self.opened >= 0)):
            if self.prev[i] >= self.base:
                self.rows["nxt"][self.prev[i] - self.base] = -1
            self.opened[i], self.mode[i], self.prev[i] = -1, None, -1
        if tick % 100 == 0:
            for f in [f for f, v in self.pending.items() if v[4] < tick - 3000]:
                del self.pending[f]
        fire, self.fired = np.zeros(self.n, bool), []
        idx = np.flatnonzero(live)
        if not len(idx):
            return fire
        for i in idx[self.opened[idx] < 0]:
            self.opened[i], self.mode[i] = tick, "head" if self.admitted and self.rng.random() >= self.holdout else "uniform"
        age = tick - self.opened[idx]
        x = torch.cat([torch.as_tensor(age, dtype=torch.float32)[:, None] / 30, feats[torch.as_tensor(idx, device=feats.device)].float().cpu(), torch.stack([self.arms[i]["vec"] for i in idx])], 1)
        gap = tick - self.last[idx] >= self.min_gap
        head, hm = self.head, np.array([self.mode[i] == "head" for i in idx]) & self.admitted
        p, member = np.full(len(idx), self.hazard) * gap, np.full(len(idx), -1)
        go = self.rng.random(len(idx)) < p
        if hm.any() and head is not None:
            with torch.no_grad():
                xh = x[hm].to(self.dev)
                above = (torch.sigmoid(head["q"](xh)) >= (head["tau"] if head["w"] is None else torch.sigmoid(head["w"](xh)))).cpu().numpy()
            member[hm] = self.rng.integers(len(above), size=hm.sum())
            p[hm] = above.mean(0) * gap[hm]
            go[hm] = above[member[hm], np.arange(hm.sum())] & gap[hm]
        if self.feats is None:
            self.feats = open(self.run / "trigger_feats.f32", "ab")
            self.row = self.feats.tell() // (4 * x.shape[1])
        self.feats.write(x.numpy().tobytes())
        for k, i in enumerate(idx):
            r = {"body": int(i), "tick": int(tick), "key": self.arms[i]["key"], "age": int(age[k]), "p_fire": float(p[k]), "fired": bool(go[k]), "mode": "head" if hm[k] else "uniform", "member": int(member[k]), "row": self.row + k}
            if go[k]:
                self.fid += 1
                r["fid"] = self.fid
                w, pw, wm = self.variant(self.arms[i]["key"])
                r |= {"w": self.warps[w], "p_w": float(pw[w]), "p_ws": [float(v) for v in pw], "wmode": wm}
                self.pending[self.fid] = (x[k], r["mode"], float(p[k]), self.version if self.admitted else -1, tick, self.arms[i]["key"], w)
                self.last[i], fire[i] = tick, True
                self.fired.append((int(i), self.fid, warp(self.arms[i]["pads"], self.warps[w], self.neutral)))
            self.write(r, k == len(idx) - 1)
        with self.lock:
            for k, i in enumerate(idx):
                a = self.base + len(self.rows["nxt"])
                if self.prev[i] >= self.base:
                    self.rows["nxt"][self.prev[i] - self.base] = a
                self.prev[i] = a
                for key, v in zip(("x", "fired", "nxt"), (x[k], bool(go[k]), -2)):
                    self.rows[key].append(v)
            if len(self.rows["nxt"]) > self.cap:
                cut = len(self.rows["nxt"]) - self.cap
                self.rows = {k: v[cut:] for k, v in self.rows.items()}
                self.base += cut
        self.row += len(idx)
        self.feats.flush()
        return fire

    def outcome(self, fid, yes, source):
        got = self.pending.pop(fid, None)
        self.write({"outcome": fid, "yes": bool(yes), "source": source}, True)
        if got is None:
            return
        x, mode, p, ver, _, key, w = got
        with self.lock:
            self.beta.setdefault(key, np.zeros((len(self.warps), 2)))[w, 0 if yes else 1] += 1
            for k, v in zip(("x", "y", "mode", "p", "fid"), (x, float(yes), mode, p, fid)):
                self.data[k].append(v)
            if self.admitted and ver == self.version:
                h = 0 if mode == "head" else 2
                self.trial[h], self.trial[h + 1] = self.trial[h] + bool(yes), self.trial[h + 1] + 1
                s_h, n_h, s_u, n_u = self.trial
                if n_h >= 20 and n_u >= 8 and s_h / n_h < s_u / n_u:
                    self.admitted = False
                    self.mode = ["uniform" if m == "head" else m for m in self.mode]
                    self.write({"revoke": self.version, "trial": list(self.trial)})
            due = len(self.data["y"]) - self.trained >= self.every and (self.job is None or not self.job.is_alive())
            if due:
                self.trained = len(self.data["y"])
        if due:
            self.job = threading.Thread(target=self.train, daemon=True)
            self.job.start()

    def train(self):
        with self.lock:
            d = {k: list(v) for k, v in self.data.items()}
            rx, fired, nxt, base = list(self.rows["x"]), np.array(self.rows["fired"]), np.array(self.rows["nxt"]), self.base
            self.fits += 1
            seed = self.seed * 1000 + self.fits
        if len(d["y"]) < 10:
            return None
        g, m, B = torch.Generator().manual_seed(seed), self.members, len(d["y"])
        x, y = torch.stack(d["x"]), torch.tensor(d["y"])
        uni, fold = torch.as_tensor(np.array(d["mode"]) == "uniform"), torch.as_tensor(np.array(d["fid"]) % FOLDS)
        use = torch.as_tensor(np.array(d["p"]) < 1)
        shuf = y.clone()
        shuf[use] = y[use][torch.randperm(int(use.sum()), generator=g)]
        out = torch.stack([use & (fold != k) for k in range(FOLDS) for _ in range(m)])
        net = fit(x, torch.cat([y.expand(FOLDS * m, -1), shuf.expand(FOLDS * m, -1), y.expand(m, -1)]), boot(torch.cat([out, out, use.expand(m, -1)]), g), seed, self.dev)
        with torch.no_grad():
            pr = torch.sigmoid(net(x.to(self.dev))).cpu().view(-1, m, B)[:2 * FOLDS].mean(1).view(2, FOLDS, B)
        oof = pr.gather(1, fold.expand(2, 1, B)).squeeze(1)
        a, b = (auc(o[uni].numpy(), y[uni].numpy()) for o in oof)
        tau = float((y[uni].sum() + 1) / (uni.sum() + 2))
        q, wait = net.part(2 * FOLDS * m, 2 * FOLDS * m + m), None
        nxt = np.where(nxt >= 0, nxt - base, nxt)
        rows = np.flatnonzero(~fired & (nxt != -2))
        if len(rows) >= 20:
            X = torch.stack(rx)
            rows = rows[torch.randperm(len(rows), generator=g)[:self.sample].numpy()]
            wt = boot(torch.ones(m, len(rows), dtype=torch.bool), g)
            with torch.no_grad():
                qx, wx = torch.sigmoid(q(X.to(self.dev))).cpu().numpy(), np.zeros((m, len(X)), np.float32)
            for k in range(self.sweeps):
                wait = fit(X[rows], torch.from_numpy(stop(qx, wx, fired, nxt)[:, rows]), wt, seed + 1, self.dev, 300 if wait is None else 100, wait)
                with torch.no_grad():
                    wx = torch.sigmoid(wait(X.to(self.dev))).cpu().numpy()
        pos = int(y[uni].sum())
        ok = bool(pos >= 10 and int(uni.sum()) - pos >= 10 and a >= max(0.6, b + 0.05))
        gate = {"labels": B, "train": int(use.sum()), "uniform": int(uni.sum()), "uniform_yes": pos, "auc": a, "auc_shuf": b, "tau": tau, "wait_rows": len(rows), "pass": ok}
        with self.lock:
            self.head, self.gate = {"q": q, "w": wait, "tau": tau}, gate
            if ok and not self.admitted:
                self.admitted, self.version, self.trial = True, self.version + 1, [0, 0, 0, 0]
            elif not ok and self.admitted:
                self.admitted = False
                self.mode = ["uniform" if v == "head" else v for v in self.mode]
            gate |= {"admitted": self.admitted, "version": self.version}
        self.write({"gate": gate}, True)
        return gate

    def stats(self):
        g = self.gate
        return {"trig_fired": self.fid, "trig_labels": len(self.data["y"]), "trig_rows": len(self.rows["nxt"]), "trig_admitted": self.admitted, "trig_auc": g.get("auc"), "trig_auc_shuf": g.get("auc_shuf"), "trig_trial": list(self.trial), "trig_w": {k: [round(float((1 + c[0]) / (2 + c.sum())), 2) for c in v] for k, v in self.beta.items()}}

    def save(self, path=None):
        with self.lock:
            h = self.head
            st = {"data": {k: torch.stack(v) if k == "x" and v else list(v) for k, v in self.data.items()}, "rows": {"x": torch.stack(self.rows["x"]) if self.rows["x"] else [], "fired": list(self.rows["fired"]), "nxt": list(self.rows["nxt"])}, "base": self.base,
                  "head": None if h is None else {k: None if h[k] is None else (h[k].shape(), h[k].state_dict()) for k in ("q", "w")} | {"tau": h["tau"]},
                  "gate": self.gate, "admitted": self.admitted, "version": self.version, "trial": list(self.trial), "fid": self.fid, "trained": self.trained, "fits": self.fits, "rng": self.rng.bit_generator.state,
                  "warps": list(self.warps), "beta": {k: v.tolist() for k, v in self.beta.items()}}
        p = Path(path) if path else self.run / "trigger.pt"
        torch.save(st, p.with_suffix(".tmp"))
        p.with_suffix(".tmp").replace(p)

    def load(self, path=None):
        p = Path(path) if path else self.run / "trigger.pt"
        if not p.exists():
            return False
        st = torch.load(p, weights_only=False)

        def net(v):
            if v is None:
                return None
            e = Ensemble(*v[0]).to(self.dev)
            e.load_state_dict(v[1])
            return e.eval()

        with self.lock:
            self.data = {k: list(torch.unbind(v)) if k == "x" and len(v) else list(v) for k, v in st["data"].items()}
            r = st["rows"]
            self.rows, self.base = {"x": list(torch.unbind(r["x"])) if len(r["x"]) else [], "fired": list(r["fired"]), "nxt": list(r["nxt"])}, st["base"]
            self.head = None if st["head"] is None else {"q": net(st["head"]["q"]), "w": net(st["head"]["w"]), "tau": st["head"]["tau"]}
            self.gate, self.admitted, self.version, self.trial, self.fid, self.trained, self.fits = st["gate"], st["admitted"], st["version"], st["trial"], st["fid"], st["trained"], st["fits"]
            self.rng.bit_generator.state = st["rng"]
            self.beta = {k: np.array(v) for k, v in st.get("beta", {}).items()} if st.get("warps", list(self.warps)) == list(self.warps) else {}
        return True

    def close(self):
        if self.job is not None:
            self.job.join()
        self.log.close()
        if self.feats is not None:
            self.feats.close()
