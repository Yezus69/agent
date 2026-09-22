import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

STICKS = np.array([22, 24, 14, 4, 2, 0, 10, 20])
WATER, TEXT = 0, 2


def pooled(patches, cls, hw, grid=(3, 4)):
    g = patches.float().view(len(patches), hw[0] // 16, hw[1] // 16, -1).permute(0, 3, 1, 2)
    return torch.cat([cls.float(), F.adaptive_avg_pool2d(g, grid).flatten(1)], 1)


def bilinear(z, UD, b, inter=None):
    n, zi = len(z), z if inter is None else z[:, inter]
    return torch.stack([torch.cat([z.new_ones(n, 1), z, UD[k:k + 1].expand(n, -1), (zi[:, :, None] * UD[k:k + 1].expand(n, -1)[:, None, :]).flatten(1)], 1) @ b for k in range(len(UD))], 1)


class QNet(torch.nn.Module):
    def __init__(self, nin, heads=3, nact=16, hid=128):
        super().__init__()
        self.inp = torch.nn.Linear(nin + nact, hid)
        self.gru = torch.nn.GRU(hid, hid, batch_first=False)
        self.out = torch.nn.Linear(hid, heads * nact)
        self.heads, self.nact = heads, nact

    def forward(self, x, prev, h=None):
        y, h = self.gru(torch.relu(self.inp(torch.cat([x, F.one_hot(prev, self.nact).float()], -1))), h)
        return self.out(y).unflatten(-1, (self.heads, self.nact)), h


def centred(lg, j, tau):
    return (lg[..., j, :] - lg[..., j, :].mean(-1, keepdim=True)) / tau[j]


class Body:
    def __init__(self, path, device):
        self.path, self.dev, self.stamp = Path(path), torch.device(device), {}
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.dev)
        self.t = t
        c = torch.load(self.path / "castle.pt", weights_only=False, map_location="cpu")
        self.fm, self.fs, self.head, self.UD = t(c["fm"]), t(c["fs"]), t(c["head"]), t(c["UD"])
        self.b, self.b_shuffle = t(c["b"]), t(c["b_shuffle"])
        self.inter, self.cands, self.spread = list(c["inter"]), np.asarray(c["cands"]), float(c["spread"])
        d = torch.load(self.path / "detectors.pt", weights_only=False, map_location="cpu")
        self.dm, self.ds, self.dW = t(d["m"]), t(d["s"]), t(d["W"])
        q = torch.load(self.path / "critic.pt", weights_only=False, map_location="cpu")
        self.mu, self.sd, self.tau = t(q["mu"]), t(q["sd"]), [float(v) for v in q["tau"]]
        self.critic = QNet(q["nin"], len(q["net"]["out.bias"]) // 16).to(self.dev).eval()
        self.critic.load_state_dict(q["net"])
        certs = {p.stem: torch.load(p, weights_only=False, map_location="cpu") for p in sorted((self.path / "certs").glob("*.pt"))}
        self.certs = {k: (t(v["w"]), float(v["b"]), t(v["mu"]), t(v["sd"])) for k, v in certs.items()}
        self.nouns, self.plan = {}, {"scenes": []}
        self.refresh()

    def refresh(self):
        changed = False
        for p in sorted((self.path / "nouns").glob("*.pt")):
            s = p.stat().st_mtime_ns
            if self.stamp.get(p.stem) != s:
                v = torch.load(p, weights_only=False, map_location="cpu")
                self.nouns[p.stem] = {k: self.t(v[k]) for k in ("fm", "fs", "head", "ym", "ys", "b", "bs", "UD")} | {"spread": float(v["spread"]), "text": v.get("text", p.stem)}
                self.stamp[p.stem], changed = s, True
        p = self.path / "plan.json"
        if p.exists() and self.stamp.get("plan.json") != p.stat().st_mtime_ns:
            self.plan, self.stamp["plan.json"], changed = json.loads(p.read_text()), p.stat().st_mtime_ns, True
        return changed

    def state(self, f, shuffle=False):
        zh = ((f - self.fm) / self.fs) @ self.head
        e = torch.cat([(f - self.dm) / self.ds, torch.ones(len(f), 1, device=self.dev)], 1) @ self.dW
        return torch.cat([zh, e, bilinear(zh, self.UD, self.b_shuffle if shuffle else self.b, self.inter)], 1)

    def cert(self, name, f):
        w, b, mu, sd = self.certs[name]
        return (((f[:, :768] - mu) / sd) @ w + b) > 0

    def noun(self, name, f):
        v = self.nouns[name]
        return torch.cat([(f - v["fm"]) / v["fs"], torch.ones(len(f), 1, device=self.dev)], 1) @ v["head"]


class Pursuit:
    def __init__(self, body, n, seed, lam=1.0, eps=0.1, shuffle=False):
        self.body, self.n, self.lam, self.eps, self.shuffle = body, n, lam, eps, shuffle
        dev = body.dev
        self.rng = np.random.default_rng([seed, 11])
        self.h = torch.zeros(1, n, 128, device=dev)
        self.prev = torch.zeros(n, dtype=torch.long, device=dev)
        self.pick = torch.zeros(n, dtype=torch.long, device=dev)
        self.since = np.full(n, 10)
        self.runs = {k: torch.zeros(n, device=dev) for k in body.certs}
        self.latched = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in self.runs}
        self.text = torch.zeros(n, dtype=torch.bool, device=dev)
        self.water = torch.zeros(n, dtype=torch.bool, device=dev)
        self.scene = [""] * n
        self.target = [""] * n

    def reset(self, done):
        if not done.any():
            return
        d = torch.as_tensor(done, device=self.body.dev)
        self.h[:, d] = 0
        self.prev[d], self.pick[d] = 0, 0
        self.since[done] = 10
        for k in self.runs:
            self.runs[k][d], self.latched[k][d] = 0, False

    @torch.no_grad()
    def act(self, f, live):
        b = self.body
        x = b.state(f, self.shuffle)
        text = torch.sigmoid(x[:, 64 + TEXT]) > .9
        water = b.cert("water", f) if "water" in b.certs else torch.sigmoid(x[:, 64 + WATER]) > .9
        event = ((text & ~self.text) | (water & ~self.water)).cpu().numpy()
        self.text, self.water = text, water
        decide = live & ((self.since >= 10) | event)
        info = {"x": x, "decide": decide}
        if decide.any():
            dm = torch.as_tensor(decide, device=b.dev)
            lg, h = b.critic(((x - b.mu) / b.sd)[None], self.prev[None], self.h)
            lg = lg[0]
            r6 = x[:, 69:85]
            logits = (r6 - r6.max(-1, keepdim=True).values) / (0.2 * b.spread) - centred(lg, 0, b.tau) + self.lam * centred(lg, 2, b.tau)
            logits = torch.where(text[:, None], centred(lg, 1, b.tau), logits)
            for k in self.runs:
                self.runs[k] = torch.where(dm, (self.runs[k] + 1) * b.cert(k, f), self.runs[k])
                self.latched[k] |= self.runs[k] >= 3
            for s in b.plan["scenes"]:
                if s.get("when") in self.latched and s.get("unless") in self.runs:
                    self.latched[s["when"]] &= self.runs[s["unless"]] < 3
            latched = {k: v.cpu().numpy() for k, v in self.latched.items()}
            plan = [(s["name"], s.get("when"), [x for x in s.get("nouns", []) if x in b.nouns]) for s in b.plan["scenes"]]
            used = sorted({k for _, _, ns in plan for k in ns})
            key = "bs" if self.shuffle else "b"
            Z = {k: b.noun(k, f) for k in used}
            Q = {k: bilinear(Z[k], b.nouns[k]["UD"], b.nouns[k][key]) for k in used}
            U = {k: torch.softmax((Z[k] * b.nouns[k]["ys"] + b.nouns[k]["ym"])[:, 4:], 1)[:, 2].cpu().numpy() for k in used}
            chosen = np.full(self.n, "", object)
            for i in np.flatnonzero(decide):
                for name, when, nouns in plan:
                    if when is None or (when in latched and latched[when][i]):
                        self.scene[i], self.target[i] = name, ""
                        for j, k in enumerate(nouns):
                            if j == 0 or U[k][i] < .5:
                                chosen[i] = self.target[i] = k
                        break
            critic = self.lam * centred(lg, 2, b.tau) - centred(lg, 0, b.tau) if b.plan.get("critic_in_scenes") else 0
            for k in used:
                m = torch.as_tensor(chosen == k, device=b.dev)
                if m.any():
                    steer = (Q[k] - Q[k].max(1, keepdim=True).values) / (0.2 * b.nouns[k]["spread"]) + critic
                    logits = torch.where(m[:, None], torch.where(text[:, None], centred(lg, 1, b.tau), steer) if b.plan.get("critic_in_scenes") else steer, logits)
            new = torch.multinomial(torch.softmax(logits, 1), 1)[:, 0]
            rnd = torch.as_tensor(self.rng.random(self.n) < self.eps, device=b.dev)
            new = torch.where(rnd, torch.as_tensor(self.rng.integers(0, len(b.cands), self.n), device=b.dev), new)
            self.pick = torch.where(dm, new, self.pick)
            self.prev = torch.where(dm, new, self.prev)
            self.h = torch.where(dm[None, :, None], h, self.h)
            self.since[decide] = 0
            info |= {"logits": logits, "pick": new}
        p = self.pick.cpu().numpy()
        pad = np.zeros((self.n, 4), np.int64)
        pad[:, 0] = STICKS[b.cands[p, 0]]
        btn = b.cands[p, 1]
        tap = (btn > 0) & (self.since < 3)
        pad[np.flatnonzero(tap), btn[tap]] = 1
        self.since += 1
        return pad, info
